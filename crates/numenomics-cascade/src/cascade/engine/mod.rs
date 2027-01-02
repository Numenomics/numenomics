//! **Cascade** — Two-Layer Posterior Inference Engine (`Layer-1 Black-Box Adaptive-WALNUTS` +
//! `Layer-2 Always-On White-Box Connector` + explicit [`OutputContract`] soundness split).
//!
//! ### Routing
//! - **Layer 2 (optional [`numenomics_ir::ModelGraph`] handle):**
//!   - **Pass 0 — Affine peeling:** peels leading invertible `u = A * z + b` maps before
//!     sampling so dense coordinate salts never obscure structural sparsity.
//!   - **Pass 1 — Structural hierarchical non-centering / funnel bijection:** compiles
//!     acyclic smooth `LocalTape` scale-location maps (single-parent hierarchies, Regularized
//!     Horseshoe, chained bivariate Cholesky LKJ) into a zero-alloc exact global diffeomorphism,
//!     with optional Stage-1 partial non-centering (`alpha_c`).
//!   - **Pass 2 — Certified conditional-Gaussian Schur & Woodbury collapse (Astra §2.1):**
//!     eliminates structurally certified log-quadratic blocks (diagonal/CPR Schur or `N < P <= 256`
//!     Woodbury regression) verified by `numenomics-kernels::v06_checkers` and metered probes,
//!     lifting core draws back via exact conditional Gaussian draws.
//!   - **Pass 3 — Normalized `F_β = LSE(β a)/β` intra-`logsumexp` scouting:** detects
//!     `log_sum_exp` / `log_mix` structures from the IR and logs scouting provenance.
//!   - Falls back 100% seamlessly to Layer-1 black-box whenever `model_graph` is `None`.
//! - **Layer 1 (Black-Box SOTA):**
//!   1. Phase-0 parallel multi-start scout + entropy-adjusted Laplace ELBO dead-trap pruning.
//!      Basins that are copies of each other under a signed permutation of the coordinates count
//!      as one; the draws are spread over the copies afterwards (`coordinate_symmetry`).
//!   2. Exact Gaussian fast path (`RowMhmc`), genuine equal-mass multimodal path
//!      (`FrozenStudentImh` / `MultiChartBridge` seeded directly with `scout.basins`), or
//!      continuous expanding-window `Adaptive-WALNUTS` with black-box `CondGaussianTransport`,
//!      `SubspaceFunnel` and `ChildFunnels`.
//! - **Explicit [`OutputContract`]:**
//!   - [`OutputContract::IndependentBatch`] (default): fresh MCMC / exact conditional draws;
//!     strictly forbids antithetic or RQMC mixing (`v06_output_contract_allows_rqmc(0) == 0`).
//!   - [`OutputContract::IntegralEstimate`]: frozen two-round digital-shift RQMC + antithetic
//!     estimation with replicate MCSE (`v06_output_contract_allows_rqmc(1) == 1`).

pub mod adaptive_walnuts;
pub mod basin_evidence;
mod basin_explorers;
pub mod bym2_transport;
pub mod child_funnels;
mod compiled_target;
pub mod cond_gaussian;
mod coordinate_symmetry;
pub mod elliptical_asis;
pub mod fisher_damping;
pub mod frozen_transport;
pub mod gp_collapse;
pub(crate) mod group_whitening;
pub mod integral_estimate;
pub mod neck_pencil;
mod pair_search;
pub mod quadratic_shear;
pub mod schur;
pub mod scout;
pub mod squeeze_rejection;
pub mod subspace_funnel;
pub mod sv_transport;
pub mod target_ess;
pub mod trace;
mod warmup_split;
pub mod whitebox;

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::MAX_DENSE_SPD_DIM;
use numenomics_core::oracle::{ExactNorm, NormGuard, NormalizationProvenance};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_ir::graph::{FactorGraph, FactorKind, SlotSource};
use numenomics_ir::planner::{self, CompiledModelPlan, PlannerConfig, Restorer};
use numenomics_ir::{CertifiedSchurBlock, ModelGraph, WoodburyLinearBlock};
use numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc;
use numenomics_kernels::v06_density_gate::{v06_gate_affordable, v06_remaining_evals};
use numenomics_kernels::v08_envelope::v06_row_exact_hessian_affordable;
use serde::{Deserialize, Serialize};

use crate::cascade::engine::adaptive_walnuts::{Stage1RecenterFn, run_adaptive_walnuts_mut};
use crate::cascade::engine::compiled_target::CompiledTarget;
use crate::cascade::engine::coordinate_symmetry::CoordinateSymmetry;
use crate::cascade::engine::gp_collapse::{GP_CERTIFY_PROBE_EVALS, GpCollapsedTarget};
use crate::cascade::engine::integral_estimate::output_contract_tag;
use crate::cascade::engine::schur::{MAX_WOODBURY_P_DIM, WoodburyCollapsedTarget};
use crate::cascade::engine::scout::{keeps_basin_for_unfold, run_parallel_scout, with_all_copies};
use crate::cascade::heavy_tail_probe::{
    probe_affine_radial_score, probe_affine_radial_score_at_radius,
};
use crate::cascade::multichart_tail::{ChartScale, StudentTComponent, StudentTMixture};
use crate::cascade::plan::{
    BudgetedTarget, CascadeKernel as PlanCascadeKernel, CascadeRunConfig as PlanRunConfig,
    Deadline, EvalBudget, LocalBudgetGuard, Stopwatch, run_cascade_with_seeded_basins_and_plan,
};
use crate::error::VNextError;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target};

pub use bym2_transport::{
    Bym2CalibratedParams, Bym2CalibrationOutcome, Bym2GuardedPulledTarget, MAX_PILOT_LOG_SIGMA_SD,
};
pub use elliptical_asis::{
    ESS_ASIS_CERT_PROBE_EVALS, ESS_ASIS_MAX_LATENT_DIM, ESS_ASIS_MAX_PHI_DIM,
    ESS_ASIS_MIN_LATENT_DIM, ESS_ASIS_MIN_WARMUP_RAM_ACCEPT, ESS_ASIS_POST_AUDIT_SPREAD_PER_CHAIN,
    ESS_ASIS_SHARPNESS_THRESHOLD, ESS_ASIS_SHARPNESS_THRESHOLD_X1000, ESS_MAX_SHRINK_ITERS,
    EssAsisConfig, EssAsisDeclineReason, EssAsisError, EssAsisOutput, EssAsisRunOutcome,
    EssAsisSpecModel, GaussianPriorLatentModel, WarmupSharpnessProbe,
    check_ess_asis_sharpness_gate_x1000, ess_asis_max_audit_evals_per_chain,
    ess_asis_sharpness_gate_admits, run_ess_asis, supports_output_request,
};
pub use fisher_damping::{FisherDampingConfig, WarmupDisagreementConfig};
pub use frozen_transport::{
    Adapting, AdaptingTransport, Frozen, FrozenDiffeomorphism, FrozenPullbackTarget,
    FrozenTransport, FrozenTransportCoords, TransportPipeline,
};
pub use integral_estimate::{
    ExactIntegralEstimate, FactorizedLeafLift, IntegralEstimateSummary,
    LOG_Z_MCSE_RELIABILITY_THRESHOLD, LeafBlockCandidates, LogZReliability,
    RelativeIntegralEstimate, TaggedIntegralEstimate, eval_factorized_leaf_lift,
    run_cross_fit_bridge_exact, run_cross_fit_bridge_exact_mapped, run_cross_fit_bridge_relative,
    run_cross_fit_bridge_relative_mapped,
};
pub use quadratic_shear::{
    MAX_QUADRATIC_SHEAR_DIM, QuadCrossTerm, QuadLinearTerm, QuadraticShearConfig,
    QuadraticShearDiagnostics, QuadraticShearTransport,
};
pub use schur::{SchurCollapseSpec, SchurCollapsedTarget};
pub use scout::{DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin, ScoutConfig, ScoutReport};
pub use squeeze_rejection::{
    CertifiedLogZEnclosure, CollapsedCoreSampleOutput, CollapsedNormalGroup,
    CollapsedNormalHierarchy, DEFAULT_SQUEEZE_BINS, GaussianLocationPrior, GroupSuffBounds,
    PiecewiseSqueezeEnvelope, RawSqueezeBin, ScalePrior1D, SqueezeError, SqueezeTelemetry,
};
pub use subspace_funnel::{FunnelBlock, SubspaceFunnel};
pub use sv_transport::SvTridiagPulledTarget;
pub use target_ess::{
    SamplerGateDiffCase, TargetEssConfig, TargetEssExtensionMode, TargetEssGateInput,
    TargetEssReceipt, TargetEssReceiptTag, TargetEssTopology, TargetEssTopologyPreference,
    check_target_ess_gate, classify_target_ess_receipt_tag, compute_pilot_sized_horizon,
    host_supports_avx2_fma, run_cascade_target_ess,
};
pub use trace::{Trace, TraceSink};
pub use whitebox::StructuralPulledTarget;

/// Upper dimension envelope for black-box dense `O(d^3)` funnel/transport discovery and
/// dense `O(d^2)`-per-step coordinate maps (`NeckPencil`, `ChildFunnels`, `SubspaceFunnel`).
///
/// Above this dimension, dense `d x d` Hessians, eigendecompositions, and per-leapfrog GEMVs
/// become orders of magnitude slower than sampling directly with a diagonal / low-rank metric.
pub const MAX_DENSE_TRANSPORT_DIM: usize = 512;

/// Caller-facing statistical output contract (Astra soundness guardrail).
///
/// - [`OutputContract::IndependentBatch`] (default): exact MCMC / independent batch draws.
///   Never mixes antithetic pairs or scrambled-QMC columns into an independent batch.
/// - [`OutputContract::IntegralEstimate`]: unlocks frozen two-round Owen/digital-shift RQMC +
///   antithetic variance reduction for expectations and log-evidence with replicate MCSE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputContract {
    /// Fresh MCMC / i.i.d. batch draws (default; strictly forbids antithetic/RQMC mixing).
    #[default]
    IndependentBatch,
    /// Expectation / log-evidence integral estimate contract (digital-shift RQMC + antithetics).
    IntegralEstimate,
}

/// Active production kernel chosen by Cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CascadeKernel {
    /// Layer-1 continuous expanding-window Adaptive-WALNUTS (Dense Fisher SPD / BdLr + Funnel).
    AdaptiveWalnuts,
    /// Exact Gaussian `ROW-MHMC` / Newton–Cholesky fast path.
    RowMhmc,
    /// Multi-chart residual bridge with DEO tempering for genuine equal-mass multimodality.
    MultiChartBridge,
    /// Frozen conservative Student-`t` mixture Independence-MH with periodic pi-invariant
    /// local rescue steps for certified elliptical heavy-tailed targets.
    FrozenStudentImh,
    /// Lean-backed 1D collapsed-core exact `TV = 0` piecewise squeeze rejection with
    /// certified zero-slack `[log Z_lb, log Z_ub]` evidence enclosures
    /// (`Cascade.Transforms.SqueezeRejection`, `CollapsedCore`, `CollapsedCoreEvidence`).
    SqueezeRejection1D,
    /// Layer-2 uncollapsed GP / GMRF Elliptical Slice Sampling + centered/non-centered ASIS
    /// interweaving with warmup-only Vihola RAM on `φ` and warmup-only `mean_f_lik_evals <= 7.5`
    /// sharpness gate (`NumenomicsPPL.V010EllipticalAsis`, `V010OmelyanSymplectic`).
    EssAsis,
    /// `v0.11.0` `W = 4` AVX2 lockstep MAMS superchains selected by the warmup-frozen
    /// `target_ess` auto-topology engine (`#392`, `NumenomicsPPL.V011TargetEssStopping`).
    LockstepW4Mams,
}

/// Inputs of [`run_cascade`] and [`run_cascade_with_model`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeConfig {
    /// Hard cap on target evaluations (`0` = uncapped default schedule).
    pub max_evals: usize,
    /// Optional wall-clock budget in seconds.
    pub max_seconds: Option<f64>,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Requested draws per chain `N`.
    pub draws_per_chain: usize,
    /// Optional caller-requested warmup transitions per chain (`None` = Cascade's default
    /// adaptive schedule: 640 unimodal / 768 multi-basin). When `Some(w)` is provided,
    /// Cascade targets `w.max(200)` base adaptation transitions per chain (subject to smooth
    /// early-warmup exit and capped disagreement guard extensions).
    pub warmup_steps: Option<usize>,
    /// Share of finite budgets allocated to warmup (clamped to `[0.10, 0.50]`).
    pub warmup_frac: f64,
    /// Root RNG seed.
    pub seed: u64,
    /// Run chains and scouts on Rayon workers (bit-identical to serial order).
    pub parallel_chains: bool,
    /// Run chains and scouts on Rayon workers once a lifted pure-Rust [`CompiledDensity`]
    /// certifies against `target`, even when `parallel_chains` is `false` (for example,
    /// non-`STAN_THREADS` BridgeStan `.so` oracles serialized by `ProcessGlobalLock`).
    ///
    /// Defaults to `false` to preserve strict serial execution for callers passing
    /// `parallel_chains: false, ..Default::default()`. Certification, post-sampling audit,
    /// and any black-box fallback always keep `parallel_chains` unchanged.
    pub parallel_chains_when_compiled: bool,
    /// Output contract (`IndependentBatch` default).
    pub output_contract: OutputContract,
    /// Look for funnels in the warmup draws and sample in coordinates that flatten them
    /// ([`SubspaceFunnel`]).
    pub enable_funnel: bool,
    /// Discover and freeze a volume-preserving strictly lower-triangular quadratic+linear ridge
    /// shear ([`QuadraticShearTransport`], backed by `Numenomics/pudding#183` `ShearTransport.lean`)
    /// during warmup when curved-ridge / antithetic-parity evidence clears the admission gate.
    pub enable_quadratic_shear: bool,
    /// Enable regularized dense Fisher SPD metric for `d <= max_dense_dim` when `n >= 8 * d`.
    pub allow_dense_metric: bool,
    /// Maximum dimension for regularized dense Fisher SPD metric (`0` forces `BdLr`).
    pub max_dense_dim: usize,
    /// Certified statistical Fisher shrinkage & generalized-eigenvalue spectral damping
    /// (`Cascade.Metrics.FisherDamping` in `pudding#152`).
    pub fisher_damping: FisherDampingConfig,
    /// Capped warmup disagreement guard (`rhat > 1.03 || scale_ratio > 1.5`) extending
    /// metric adaptation by at most `max_extra_windows` before freezing the final metric.
    pub warmup_disagreement_guard: WarmupDisagreementConfig,
    /// Symplectic integrator (`Leapfrog` or `OmelyanMn2`).
    pub use_omelyan_mn2: bool,
    /// Force a specific kernel instead of automatic routing.
    pub force_kernel: Option<CascadeKernel>,
    /// Enable Layer-2 Pass 0 leading affine peeling when `ModelGraph` supplies one.
    pub enable_whitebox_peel: bool,
    /// Enable Layer-2 Pass 1 structural hierarchical non-centering when `ModelGraph` supplies edges.
    pub enable_whitebox_funnel: bool,
    /// Enable zero-gradient Stage-1 group-effect whitening (smooth partial centering) on
    /// white-box funnel edges, gated by per-child and aggregate held-out validation.
    pub enable_group_whitening: bool,
    /// Enable Stage-0 / Layer-2 tridiagonal sparse-Gaussian transport for AR(1) stochastic
    /// volatility latents (`transport.sparse_gaussian`).
    pub enable_sv_transport: bool,
    /// Enable Stage-0 / Layer-2 Lean-backed `guarded` semi-BYM2 spatial transport
    /// (`transport.guarded_bym2`, gated by pilot `sd(log sigma) <= 0.25`).
    pub enable_bym2_transport: bool,
    /// Enable Layer-2 `ESS + ASIS` (`C3-A3`) for structurally detected uncollapsed GP / GMRF
    /// models (gated by warmup-only sharpness probe `mean_f_lik_evals <= 7.5`, failing closed
    /// to standard Cascade routing).
    pub enable_ess_asis: bool,
    /// Enable Layer-2 Pass 2 certified conditional-Gaussian Schur collapse over metered HVPs.
    pub enable_whitebox_schur: bool,
    /// Maximum CPR HVP colors admitted for metered BridgeStan Schur collapse (`1` = diagonal only).
    pub max_schur_hvp_colors: usize,
    /// Sample on the compiled density of a fully lifted [`ModelGraph`] when it reproduces
    /// `target` at probe points before the run and at released draws after it. The evaluation
    /// cap then limits compiled evaluations as well.
    pub enable_compiled_density: bool,
    /// Use the [`ModelGraph`] only if its compiled density has been certified against `target`.
    /// Otherwise the run is a black-box run, and [`CascadeDiagnostics::notes`] says why. For
    /// callers that cannot vouch that the graph and `target` describe the same model.
    pub require_certified_lift: bool,
    /// Look for signed permutations of the coordinates that preserve the density, such as those of
    /// the hidden units of a neural network. If there are any, warm up in one copy of the posterior
    /// and spread the draws over all of them.
    pub enable_symmetry: bool,
    /// Report scouting, routing and warmup internals to a sink (see [`trace`]).
    pub trace: Option<Trace>,
    /// Optional `v0.11.0` `target_ess` zero-bias adaptive-horizon & auto-topology configuration
    /// (`#392` Part 2). When `Some`, [`run_cascade_with_model`] executes the two-phase
    /// warmup-frozen engine instead of a fixed `draws_per_chain` run.
    pub target_ess: Option<TargetEssConfig>,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 1000,
            warmup_steps: None,
            warmup_frac: 0.30,
            seed: 0,
            parallel_chains: true,
            parallel_chains_when_compiled: false,
            output_contract: OutputContract::IndependentBatch,
            enable_funnel: true,
            enable_quadratic_shear: true,
            allow_dense_metric: true,
            max_dense_dim: 160,
            fisher_damping: FisherDampingConfig::default(),
            warmup_disagreement_guard: WarmupDisagreementConfig::default(),
            use_omelyan_mn2: false,
            force_kernel: None,
            enable_whitebox_peel: true,
            enable_whitebox_funnel: true,
            enable_group_whitening: true,
            enable_sv_transport: true,
            enable_bym2_transport: true,
            enable_ess_asis: true,
            enable_whitebox_schur: true,
            max_schur_hvp_colors: 4,
            enable_compiled_density: true,
            require_certified_lift: false,
            enable_symmetry: true,
            trace: None,
            target_ess: None,
        }
    }
}

/// Static multi-basin exploration eligibility tier for a continuous target of dimension `dim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BasinExplorationSchedule {
    /// Dimension `0` or above [`basin_explorers::MAX_MULTIMODAL_EXPLORED_DIM`] (`128`):
    /// Cascade never runs multi-basin exploration.
    Never,
    /// Dimension `1..=MAX_EXPLORED_DIM` (`80`): always eligible for multi-basin exploration
    /// whenever Phase-0 leaves multiple unresolved candidates.
    Unconditional,
    /// Dimension `(MAX_EXPLORED_DIM + 1)..=MAX_MULTIMODAL_EXPLORED_DIM` (`81..=128`):
    /// conditional at runtime on Phase-0 flagging multimodality (`scout.multimodal` or `>= 2`
    /// converged distinct basins); unimodal targets pay zero exploration overhead.
    ConditionalMultimodal,
}

/// Static white-box diffeomorphic transport family scheduled upfront by
/// [`run_cascade_with_model`] from a lifted [`ModelGraph`] and [`CascadeConfig`] before
/// warmup begins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticWhiteboxTransport {
    /// Pass-1 structural funnel non-centering + Stage-1 group whitening (`GroupWhitening`).
    GroupWhitening,
    /// Pass-0 leading affine peeling (`AffineWhitening`).
    AffineWhitening,
}

impl CascadeConfig {
    /// Effective parallel-chain flag given whether a pure-Rust `CompiledTarget` is active.
    ///
    /// Formalized in `pudding` (`Cascade.Bridges.CompiledParallelAffinity.v06SamplingParallel`).
    #[must_use]
    pub const fn effective_parallel_chains(&self, compiled_certified: bool) -> bool {
        if compiled_certified {
            self.parallel_chains || self.parallel_chains_when_compiled
        } else {
            self.parallel_chains
        }
    }

    /// Returns the static white-box transport family scheduled upfront by
    /// [`run_cascade_with_model`] for `mg`, or `None` when no static white-box transport applies.
    ///
    /// Mirrors the exact Pass-0 (`enable_whitebox_peel`) + Pass-1 (`enable_whitebox_funnel` +
    /// `enable_group_whitening`) eligibility gates used by `StructuralPulledTarget`.
    #[inline]
    #[must_use]
    pub fn planned_static_whitebox_transport(
        &self,
        mg: Option<&ModelGraph>,
    ) -> Option<StaticWhiteboxTransport> {
        let mg = mg?;
        let has_affine_peel = self.enable_whitebox_peel && mg.affine_peel.is_some();
        let has_funnel = self.enable_whitebox_funnel
            && !mg.funnel_edges.is_empty()
            && mg.funnel_edges.iter().any(|edge| {
                has_affine_peel
                    || !(edge.requires_affine_peel
                        || mg.requires_affine_peel
                        || mg.affine_peel.is_some())
            });
        if has_funnel && self.enable_group_whitening {
            Some(StaticWhiteboxTransport::GroupWhitening)
        } else if has_affine_peel {
            Some(StaticWhiteboxTransport::AffineWhitening)
        } else {
            None
        }
    }

    /// Returns `true` iff this configuration requests a `BridgeLogZ` / integral-estimate pass.
    #[inline]
    #[must_use]
    pub const fn schedules_bridge_log_z(&self) -> bool {
        matches!(self.output_contract, OutputContract::IntegralEstimate)
    }

    /// Static multi-basin exploration tier for a target of dimension `dim`.
    #[inline]
    #[must_use]
    pub const fn basin_exploration_schedule(dim: usize) -> BasinExplorationSchedule {
        if dim == 0 || dim > basin_explorers::MAX_MULTIMODAL_EXPLORED_DIM {
            BasinExplorationSchedule::Never
        } else if dim <= basin_explorers::MAX_EXPLORED_DIM {
            BasinExplorationSchedule::Unconditional
        } else {
            BasinExplorationSchedule::ConditionalMultimodal
        }
    }

    /// Shared production eligibility predicate for multi-basin exploration (`BasinEvidence`):
    /// `true` iff Cascade may schedule `BasinEvidence` on a continuous, uneliminated target of
    /// dimension `dim` (`1..=MAX_EXPLORED_DIM` unconditionally, and
    /// `(MAX_EXPLORED_DIM + 1)..=MAX_MULTIMODAL_EXPLORED_DIM` conditionally when Phase-0 flags
    /// multimodality).
    #[inline]
    #[must_use]
    pub const fn basin_exploration_eligible(dim: usize) -> bool {
        !matches!(
            Self::basin_exploration_schedule(dim),
            BasinExplorationSchedule::Never
        )
    }

    /// Runtime multi-basin exploration eligibility incorporating Phase-0 scout findings:
    /// - `1..=MAX_EXPLORED_DIM (80)`: always eligible.
    /// - `(MAX_EXPLORED_DIM + 1)..=MAX_MULTIMODAL_EXPLORED_DIM (128)`: eligible strictly when
    ///   Phase-0 flagged multimodality (`scout_multimodal` or `>= 2` distinct converged basins
    ///   across surviving and pruned clusters), keeping unimodal `81..=128`-D targets at zero
    ///   basin-exploration overhead.
    #[inline]
    #[must_use]
    pub fn basin_exploration_eligible_with_scout(
        dim: usize,
        scout_multimodal: bool,
        basins: &[DiscoveredBasin],
        pruned_basins: &[DiscoveredBasin],
    ) -> bool {
        match Self::basin_exploration_schedule(dim) {
            BasinExplorationSchedule::Never => false,
            BasinExplorationSchedule::Unconditional => true,
            BasinExplorationSchedule::ConditionalMultimodal => {
                let n_converged = basins.iter().filter(|b| b.converged).count()
                    + pruned_basins.iter().filter(|b| b.converged).count();
                scout_multimodal || n_converged >= 2
            }
        }
    }

    /// Returns `true` iff Cascade's multi-basin explorer may run `BasinEvidence` on this target
    /// (`1..=80` unconditionally, `81..=128` conditionally on Phase-0 multimodality; never `0` or
    /// `> 128`).
    #[inline]
    #[must_use]
    pub const fn schedules_basin_evidence(
        &self,
        dim: usize,
        eliminated: bool,
        has_discrete: bool,
    ) -> bool {
        !eliminated && !has_discrete && Self::basin_exploration_eligible(dim)
    }
}

/// Run diagnostics serialized into `numenomics-worker`'s JSON sidecar (backward-compatible
/// field names with `apin`'s `numenomics_adapter.py`, plus Layer-2 observability).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CascadeDiagnostics {
    /// Engine version tag.
    pub cascade_version: String,
    /// Output contract enforced.
    pub output_contract: OutputContract,
    /// Target dimension.
    pub dim: usize,
    /// Production kernel selected.
    pub kernel: Option<CascadeKernel>,
    /// True if a [`ModelGraph`] was supplied and at least one Layer-2 pass activated.
    pub whitebox_active: bool,
    /// Origin PPL of the [`ModelGraph`], if supplied.
    pub whitebox_source_ppl: Option<String>,
    /// MIR lifting level (`L0`, `L1`, `L2`), if supplied.
    pub whitebox_lift_level: Option<String>,
    /// True if Pass 0 leading affine peeling activated.
    pub whitebox_affine_peeled: bool,
    /// Number of Pass 1 structural non-centering funnel edges active.
    pub whitebox_funnel_edges: usize,
    /// Number of funnel children whitened by Stage-1 smooth partial centering (`0` if inactive).
    #[serde(default)]
    pub whitebox_group_whitened: usize,
    /// True if Layer-2 tridiagonal sparse-Gaussian SV transport (`transport.sparse_gaussian`)
    /// activated.
    #[serde(default)]
    pub whitebox_sv_transport_active: bool,
    /// True if Layer-2 Lean-backed `guarded` semi-BYM2 spatial transport
    /// (`transport.guarded_bym2`) activated.
    #[serde(default)]
    pub whitebox_bym2_transport_active: bool,
    /// Pilot estimate of `sd(log sigma)` observed during `guarded` semi-BYM2 calibration
    /// (whether active or declined by the `> 0.25` fallback gate).
    #[serde(default)]
    pub whitebox_bym2_pilot_log_sigma_sd: Option<f64>,
    /// True if Layer-2 `ESS + ASIS` (`C3-A3`) passed the warmup-only sharpness gate and
    /// produced the production draws.
    #[serde(default)]
    pub ess_asis_active: bool,
    /// Warmup-only sharpness probe `mean_f_lik_evals` observed during `ESS + ASIS` warmup
    /// (populated whether `EssAsis` was frozen for production or declined by `> 7.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ess_asis_warmup_mean_f_lik_evals: Option<f64>,
    /// True if Lean-backed 1D collapsed-core exact `TV = 0` squeeze rejection activated.
    #[serde(default)]
    pub squeeze_rejection_active: bool,
    /// Number of disjoint bins used by 1D squeeze rejection (`0` when inactive).
    #[serde(default)]
    pub squeeze_bins: usize,
    /// Fast squeeze acceptance rate (`n_squeeze_accepts / n_trials`) when active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub squeeze_accept_rate: Option<f64>,
    /// Certified zero-slack lower bound `log Z_lb <= log Z_full` (populated when exact
    /// normalization provenance holds and 1D squeeze rejection certified the evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_lb: Option<f64>,
    /// Certified zero-slack upper bound `log Z_full <= log Z_ub` (populated when exact
    /// normalization provenance holds and 1D squeeze rejection certified the evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_ub: Option<f64>,
    /// Number of coordinates eliminated by Pass 2 certified Schur collapse.
    pub whitebox_schur_eliminated: usize,
    /// Number of CPR HVP colors used by active Schur collapse (`0` if inactive).
    pub whitebox_schur_hvp_colors: usize,
    /// True if `log_sum_exp` / `log_mix` structure was detected from the IR.
    pub whitebox_has_log_sum_exp: bool,
    /// Number of hoistable linear predictors detected in the IR.
    pub whitebox_hoisted_linear_predictors: usize,
    /// True if the draws were sampled on the compiled density of the lifted model.
    #[serde(default)]
    pub compiled_density_active: bool,
    /// Evaluations of `total_evals` that called the caller's target.
    #[serde(default)]
    pub oracle_evals: u64,
    /// Distinct raw clusters found by Phase-0 scout.
    pub n_basins: usize,
    /// Surviving basins after dead-trap ELBO pruning.
    pub n_basins_effective: usize,
    /// Dead local traps pruned during Phase-0 scout.
    pub n_pruned_traps: usize,
    /// Warmup-only chain rescues performed.
    pub n_warmup_rescues: usize,
    /// Constant-Hessian fast path triggered.
    pub constant_hessian: bool,
    /// Number of child directions that the black-box [`SubspaceFunnel`] rescales.
    pub funnel_children: usize,
    /// Legacy field kept always-zero for JSON wire compatibility with `apin`.
    pub funnel_two_parent_children: usize,
    /// True if a black-box [`SubspaceFunnel`] is active.
    pub subspace_funnel_active: bool,
    /// True if a black-box [`cond_gaussian::CondGaussianTransport`] activated.
    #[serde(default)]
    pub cond_gaussian_active: bool,
    /// True if a black-box [`quadratic_shear::QuadraticShearTransport`] activated.
    #[serde(default)]
    pub quadratic_shear_active: bool,
    /// Number of children that a black-box [`child_funnels::ChildFunnels`] rescales, each by a
    /// scale of its own (`0` if inactive).
    #[serde(default)]
    pub child_funnels: usize,
    /// Number of warmup-only typical-set basin explorers run (0 when smooth/unimodal).
    pub n_basin_explorers: usize,
    /// Log of the number of signed permutations of the coordinates found to preserve the density.
    #[serde(default)]
    pub symmetry_ln_order: f64,
    /// Evaluations spent on finding them.
    #[serde(default)]
    pub symmetry_evals: u64,
    /// True if the draws were spread over the copies of the posterior that they imply.
    #[serde(default)]
    pub symmetry_spread: bool,
    /// Largest R-hat of functions that no symmetry changes. After the draws are spread, R-hat and
    /// ESS of a coordinate say little about whether the chains mixed.
    #[serde(default)]
    pub symmetry_rhat: f64,
    /// Whether dense Fisher SPD metric is active.
    pub metric_dense: bool,
    /// Active low-rank directions `k`.
    pub metric_rank: usize,
    /// Active disjoint SPD blocks.
    pub metric_num_blocks: usize,
    /// True if certified statistical Fisher shrinkage + generalized-eigenvalue spectral
    /// damping promoted the frozen metric (`Cascade.Metrics.FisherDamping`).
    #[serde(default)]
    pub fisher_damping_active: bool,
    /// Final Ledoit-Wolf shrinkage intensity `alpha in (0, 1]` applied to the empirical
    /// Fisher matrix (`0.0` when Fisher damping did not activate).
    #[serde(default)]
    pub fisher_shrinkage_alpha: f64,
    /// Number of extra capped warmup adaptation windows executed by the disagreement guard
    /// (`0` when chains agreed cleanly after base warmup).
    #[serde(default)]
    pub warmup_extra_windows: usize,
    /// Final cross-chain worst split-`R̂` observed at metric freeze (`None` when unavailable;
    /// `Some(f64::INFINITY)` if a chain had non-finite diagnostics).
    #[serde(default)]
    pub warmup_freeze_rhat: Option<f64>,
    /// Final cross-chain scale ratio observed at metric freeze (`None` when unavailable;
    /// `Some(f64::INFINITY)` if a chain had non-finite diagnostics).
    #[serde(default)]
    pub warmup_freeze_scale_ratio: Option<f64>,
    /// Whether WALNUTS micro-stepping is enabled in production.
    pub walnuts_active: bool,
    /// Bounded WALNUTS halving cap `k_max` (`<= 5`).
    pub walnuts_max_halvings: usize,
    /// Mean frozen production step size.
    pub step_size: f64,
    /// Production thinning stride (`1` when uncapped).
    pub thin: usize,
    /// Production divergences.
    pub n_divergent: u64,
    /// Production transitions that hit `max_tree_depth` without U-turning.
    #[serde(default)]
    pub n_max_treedepth: u64,
    /// Production WALNUTS reversibility rejects.
    pub n_walnuts_reversibility_rejects: u64,
    /// Evaluations spent in Phase 0: the scout and the search for symmetries.
    pub scout_evals: u64,
    /// Evaluations spent in warmup (scout + kernel warmup).
    pub warmup_evals: u64,
    /// Actual warmup / adaptation transitions executed per chain (`0` for direct non-MCMC /
    /// frozen-IMH / constant-Hessian routes that run no warmup chain steps).
    #[serde(default)]
    pub warmup_draws_per_chain: usize,
    /// Evaluations spent in kernel warmup only.
    pub kernel_warmup_evals: u64,
    /// Evaluations spent in production sampling.
    pub sampling_evals: u64,
    /// Total target evaluations (gradient-equivalent units; `1 HVP = 2`).
    pub total_evals: u64,
    /// Configured evaluation cap (`0` = uncapped).
    pub max_evals: u64,
    /// Warmup wall-clock seconds.
    pub warmup_seconds: f64,
    /// Kernel-warmup wall-clock seconds.
    pub kernel_warmup_seconds: f64,
    /// Sampling wall-clock seconds.
    pub sampling_seconds: f64,
    /// Total wall-clock seconds.
    pub total_seconds: f64,
    /// Chains returned.
    pub n_chains: usize,
    /// Draws per chain returned.
    pub draws_per_chain: usize,
    /// Requested draws per chain.
    pub requested_draws_per_chain: usize,
    /// Optional `v0.11.0` `target_ess` adaptive-horizon soundness & convergence receipt
    /// (populated when `CascadeConfig::target_ess` was enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ess_receipt: Option<TargetEssReceipt>,
    /// Free-form diagnostic notes.
    pub notes: Vec<String>,
}

/// Output of [`run_cascade`] and [`run_cascade_with_model`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeOutput {
    /// Draws `[C][N][D]` in original target coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (`None` for exact MCMC under `IndependentBatch`).
    pub log_weights: Option<Vec<f64>>,
    /// Frozen two-round RQMC + antithetic integral summary (populated ONLY under
    /// [`OutputContract::IntegralEstimate`], strictly `None` under `IndependentBatch`).
    pub integral_estimate: Option<IntegralEstimateSummary>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Reason for abstention if `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Detailed run diagnostics.
    pub diagnostics: CascadeDiagnostics,
}

impl CascadeOutput {
    /// Chains `C`.
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.chains.len()
    }

    /// Draws per chain `N`.
    #[must_use]
    pub fn draws_per_chain(&self) -> usize {
        self.chains.first().map_or(0, Vec::len)
    }

    /// Chain-major flat draws (`C * N * D`).
    #[must_use]
    pub fn flat_draws(&self) -> Vec<f64> {
        self.chains.iter().flatten().flatten().copied().collect()
    }
}

/// Select the highest-value certified Schur block within `max_colors` (must leave at least
/// 1 core coordinate, eliminate at least 4 coordinates, and eliminate at least half the model
/// dimension so the 2-grad-per-step Schur marginal strictly beats 1-grad non-centering).
///
/// When `max_colors == 1`, strictly restricts to 1-color diagonal blocks. When `max_colors >= 2`,
/// admits both symbolic block-arrowhead/sparse blocks (which evaluate `H_WW(u)` in 0 HVPs) and
/// non-symbolic blocks with `n_colors <= max_colors`, preferring zero-HVP symbolic blocks first
/// and then maximizing eliminated coordinates.
fn select_schur_block(mg: &ModelGraph, max_colors: usize) -> Option<&CertifiedSchurBlock> {
    if max_colors == 0 {
        return None;
    }
    mg.schur_blocks
        .iter()
        .filter(|b| {
            let b_dim = b.elim_coords.len();
            let dense_upper = b_dim.saturating_mul(b_dim + 1) / 2;
            let has_symbolic = b.diag_prec_exprs.is_some()
                || (b.sparse_prec_exprs.is_some() && b.support_pairs.len() < dense_upper);
            let color_ok = if max_colors == 1 {
                b.n_colors == 1
            } else if has_symbolic {
                true
            } else {
                b.n_colors <= max_colors
            };
            b.n_colors >= 1
                && color_ok
                && b_dim >= 4
                && b_dim * 2 >= mg.dim
                && !b.core_coords.is_empty()
                && b.prec_parent_core_indices.len() <= 4
        })
        .max_by_key(|b| {
            let has_symbolic = b.diag_prec_exprs.is_some() || b.sparse_prec_exprs.is_some();
            (
                usize::from(has_symbolic),
                b.elim_coords.len(),
                usize::from(b.is_diagonal),
                usize::MAX - b.n_colors,
            )
        })
}

/// Minimum observation count `N` at which Pass-1 [`StructuralPulledTarget`] + `group_whitening`
/// is statically preferred over Pass-2b [`WoodburyCollapsedTarget`] when Pass-1 `funnel_edges`
/// already covers every eliminated regression coordinate (`O(N^2 P + N^3)` dense BLAS per
/// Woodbury evaluation exceeds Pass-1 non-centering at larger `N`).
const WOODBURY_FUNNEL_PREFER_PASS1_MIN_N: usize = 32;

/// Purely static graph/dimension check: does Pass-1 `funnel_edges` (when enabled, valid in
/// the current peel frame, and compilable by [`numenomics_ir::FunnelMap::compile`]) already
/// cover every scale-varying eliminable coordinate of `block`?
///
/// Fixed-scale Gaussian coordinates (e.g. an intercept `alpha ~ N(0, 2^2)` whose
/// `prior_var_expr` has `deps.is_empty()`) carry no funnel geometry and require no funnel edge,
/// while requiring `covered_count > 0` ensures pure fixed-scale linear regressions still use
/// Woodbury. Verifying `FunnelMap::compile` matches `StructuralPulledTarget` (`whitebox.rs`)
/// so Woodbury is never skipped when non-triangular/invalid funnel edges would be dropped.
fn woodbury_elim_covered_by_pass1_funnels(
    mg: &ModelGraph,
    block: &WoodburyLinearBlock,
    enable_whitebox_funnel: bool,
    has_affine_peel: bool,
) -> bool {
    if !enable_whitebox_funnel || mg.funnel_edges.is_empty() {
        return false;
    }
    let active_edges: Vec<numenomics_ir::StructuralFunnelEdge> = mg
        .funnel_edges
        .iter()
        .filter(|edge| {
            has_affine_peel
                || !(edge.requires_affine_peel
                    || mg.requires_affine_peel
                    || mg.affine_peel.is_some())
        })
        .cloned()
        .collect();
    if active_edges.is_empty() {
        return false;
    }
    let mut covered = vec![false; mg.dim];
    for edge in &active_edges {
        if edge.child < mg.dim {
            covered[edge.child] = true;
        }
    }
    let mut covered_count = 0_usize;
    for (j, &coord) in block.elim_coords.iter().enumerate() {
        if coord >= mg.dim {
            return false;
        }
        if covered[coord] {
            covered_count += 1;
        } else {
            let has_fixed_prior_scale = block
                .prior_var_exprs
                .get(j)
                .is_some_and(|expr| expr.deps.is_empty());
            if !has_fixed_prior_scale {
                return false;
            }
        }
    }
    if covered_count == 0 {
        return false;
    }
    let alpha = vec![1.0; active_edges.len()];
    numenomics_ir::FunnelMap::compile(&active_edges, &alpha, mg.dim).is_ok()
}

/// Select the highest-value certified Woodbury low-rank regression block (`N < P <= 256`).
///
/// Purely static pre-sampling route gate (zero posterior-draw feedback): when Pass-1
/// `funnel_edges` is enabled and already covers all eliminable coordinates with
/// `n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N`, statically prefer Pass-1
/// [`StructuralPulledTarget`] + `group_whitening` over Pass-2b Woodbury collapse.
fn select_woodbury_block(
    mg: &ModelGraph,
    enable_whitebox_funnel: bool,
    has_affine_peel: bool,
) -> Option<&WoodburyLinearBlock> {
    mg.woodbury_blocks
        .iter()
        .filter(|b| {
            b.n_obs >= 1
                && b.n_obs < b.p_dim
                && b.p_dim >= 4
                && b.p_dim <= MAX_WOODBURY_P_DIM
                && b.elim_coords.len() == b.p_dim
                && !b.core_coords.is_empty()
                && !(b.n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N
                    && woodbury_elim_covered_by_pass1_funnels(
                        mg,
                        b,
                        enable_whitebox_funnel,
                        has_affine_peel,
                    ))
        })
        .max_by_key(|b| b.p_dim)
}

/// Target wrapper that checks `is_failed()` around every evaluation and immediately trips
/// `budget.abort()` on any fail-closed stationarity, recovery, or oracle fault so
/// `run_cascade_core` unwinds immediately instead of burning remaining warmup/production draws.
struct FailClosedTarget<'a, T: ?Sized, F> {
    inner: &'a T,
    budget: &'a EvalBudget,
    is_failed: F,
}

impl<'a, T: ?Sized, F> FailClosedTarget<'a, T, F> {
    fn new(inner: &'a T, budget: &'a EvalBudget, is_failed: F) -> Self {
        Self {
            inner,
            budget,
            is_failed,
        }
    }
}

impl<T: Target + ?Sized, F: Fn() -> bool + Send + Sync> Target for FailClosedTarget<'_, T, F> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            return f64::NEG_INFINITY;
        }
        let lp = self.inner.log_density(x);
        if (self.is_failed)() {
            self.budget.abort();
            return f64::NEG_INFINITY;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let lp = self.inner.log_density_grad(x, grad);
        if (self.is_failed)() {
            self.budget.abort();
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        lp
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if self.budget.is_aborted() || (self.is_failed)() {
            self.budget.abort();
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        let lp = self.inner.log_density_hvp(x, v, hvp_out)?;
        if (self.is_failed)() {
            self.budget.abort();
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        Some(lp)
    }

    fn normalization(&self) -> numenomics_core::oracle::NormalizationProvenance {
        self.inner.normalization()
    }

    fn param_names(&self) -> Vec<String> {
        self.inner.param_names()
    }
}

/// Maximum per-unit block size extracted from [`CoordinateSymmetry`] for `PlateShared` metrics.
const MAX_SYM_PLATE_BLOCK_DIM: usize = 128;

/// Decode a [`SignedPermutation`](crate::cascade::engine::coordinate_symmetry::SignedPermutation)
/// into `(source, negative)` via its action on `[1, 2, ..., dim]`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(crate) fn decode_signed_perm(
    g: &crate::cascade::engine::coordinate_symmetry::SignedPermutation,
    dim: usize,
) -> Option<(Vec<usize>, Vec<bool>)> {
    let probe: Vec<f64> = (1..=dim).map(|k| k as f64).collect();
    let img = g.apply(&probe);
    if img.len() != dim {
        return None;
    }
    let mut source = Vec::with_capacity(dim);
    let mut negative = Vec::with_capacity(dim);
    for &v in &img {
        let idx1 = v.abs().round() as usize;
        if idx1 == 0 || idx1 > dim {
            return None;
        }
        source.push(idx1 - 1);
        negative.push(v < 0.0);
    }
    Some((source, negative))
}

/// Find the minimal-support pure diagonal sign flip in `symmetry` negating coordinate `j`,
/// returning its sorted support `B` (`j in B`), or `None` if no pure sign flip negates `j`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn minimal_pure_sign_flip_support(
    symmetry: &CoordinateSymmetry,
    dim: usize,
    j: usize,
) -> Option<Vec<usize>> {
    let big = 4.0 * (dim as f64).sqrt().max(4.0);
    let mut x = Vec::with_capacity(dim);
    for i in 0..dim {
        let h = ((i.wrapping_mul(2_654_435_761) >> 16) & 1023) as f64 / 1024.0;
        x.push(1.0 + 3.0 * h);
    }
    let mut reference = x.clone();
    x[j] = big;
    reference[j] = -big;
    let g = symmetry.align(&x, &reference)?;
    let (source, negative) = decode_signed_perm(&g, dim)?;
    if !negative[j] || source.iter().enumerate().any(|(i, &s)| s != i) {
        return None;
    }
    let support: Vec<usize> = negative
        .iter()
        .enumerate()
        .filter_map(|(i, &neg)| neg.then_some(i))
        .collect();
    Some(support)
}

/// Extract the largest exchangeable signed-block family (`H >= 2` disjoint congruent blocks of
/// equal size `2 <= m <= 128`) from a [`CoordinateSymmetry`] group `S_H ⋉ (Z/2)^H`, with every
/// block aligned to the exact same internal coordinate order and uniform block sign.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(crate) fn select_symmetry_plate_blocks(
    symmetry: &CoordinateSymmetry,
    dim: usize,
) -> Option<Vec<Vec<usize>>> {
    if dim < 4 {
        return None;
    }
    let max_m = MAX_SYM_PLATE_BLOCK_DIM.min(MAX_DENSE_SPD_DIM);
    let mut owner = vec![usize::MAX; dim];
    let mut raw_blocks: Vec<Vec<usize>> = Vec::new();
    let mut overlapped = vec![false; dim];

    for j in 0..dim {
        if owner[j] != usize::MAX || overlapped[j] {
            continue;
        }
        let Some(support) = minimal_pure_sign_flip_support(symmetry, dim, j) else {
            continue;
        };
        if !(2..=max_m).contains(&support.len()) {
            continue;
        }
        if support
            .iter()
            .any(|&i| owner[i] != usize::MAX || overlapped[i])
        {
            for &i in &support {
                overlapped[i] = true;
            }
            continue;
        }
        let blk_id = raw_blocks.len();
        for &i in &support {
            owner[i] = blk_id;
        }
        raw_blocks.push(support);
    }

    let clean_blocks: Vec<Vec<usize>> = raw_blocks
        .into_iter()
        .filter(|blk| blk.iter().all(|&i| !overlapped[i]))
        .collect();
    if clean_blocks.len() < 2 {
        return None;
    }

    let mut orbit_p1: Vec<f64> = (0..dim)
        .map(|i| 2.0 + ((i as f64 + 1.0) * std::f64::consts::GOLDEN_RATIO).sin())
        .collect();
    let mut orbit_p2: Vec<f64> = (0..dim)
        .map(|i| 2.0 + ((i as f64 + 1.0) * core::f64::consts::E).cos())
        .collect();
    symmetry.symmetrize_diag(&mut orbit_p1);
    symmetry.symmetrize_diag(&mut orbit_p2);

    let n_blks = clean_blocks.len();
    let mut grouped = vec![false; n_blks];
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    let big = 4.0 * (dim as f64).sqrt().max(4.0);

    for a in 0..n_blks {
        if grouped[a] {
            continue;
        }
        grouped[a] = true;
        let base = &clean_blocks[a];
        let m = base.len();
        let mut group: Vec<Vec<usize>> = vec![base.clone()];
        let mut in_base = vec![usize::MAX; dim];
        for (pos, &idx) in base.iter().enumerate() {
            in_base[idx] = pos;
        }

        for b in (a + 1)..n_blks {
            if grouped[b] || clean_blocks[b].len() != m {
                continue;
            }
            let cand = &clean_blocks[b];
            let mut aligned: Option<Vec<usize>> = None;
            let mut x = vec![0.0_f64; dim];
            x[base[0]] = big;
            for sign in [1.0_f64, -1.0_f64] {
                let mut reference = vec![0.0_f64; dim];
                for &idx in cand {
                    reference[idx] = sign * big;
                }
                let Some(g) = symmetry.align(&x, &reference) else {
                    continue;
                };
                let Some((source, negative)) = decode_signed_perm(&g, dim) else {
                    continue;
                };
                let mut ordered = vec![usize::MAX; m];
                let mut block_neg: Option<bool> = None;
                let mut ok = true;
                for &dst in cand {
                    let src = source[dst];
                    let pos = in_base[src];
                    if pos == usize::MAX || ordered[pos] != usize::MAX {
                        ok = false;
                        break;
                    }
                    if let Some(prev_neg) = block_neg {
                        if prev_neg != negative[dst] {
                            ok = false;
                            break;
                        }
                    } else {
                        block_neg = Some(negative[dst]);
                    }
                    if (orbit_p1[dst] - orbit_p1[src]).abs() > 1e-10
                        || (orbit_p2[dst] - orbit_p2[src]).abs() > 1e-10
                    {
                        ok = false;
                        break;
                    }
                    ordered[pos] = dst;
                }
                if ok && ordered.iter().all(|&idx| idx != usize::MAX) {
                    aligned = Some(ordered);
                    break;
                }
            }
            if let Some(ordered) = aligned {
                grouped[b] = true;
                group.push(ordered);
            }
        }
        if group.len() >= 2 {
            // `base` is the minimal-support pure sign flip of `base[0]`; no strict non-empty
            // subset `S ⊂ base` can be a pure sign flip (otherwise either `S` or `base \ S`
            // would be a strictly smaller pure sign flip containing `base[0]`).
            let coverage = group.len() * m;
            if best.as_ref().is_none_or(|(c, _)| coverage > *c) {
                best = Some((coverage, group));
            }
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// Detect the largest uniform exchangeable plate (`K >= 2`, `4 <= m <= MAX_DENSE_SPD_DIM`)
/// from `ModelGraph` for plate-shared block metric adaptation (`I_K ⊗ B`).
fn select_uniform_plate_blocks(mg: &ModelGraph, dim: usize) -> Option<Vec<Vec<usize>>> {
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    for plate in mg.graph.plates() {
        let k = plate.local_vars.len();
        if k < 2 {
            continue;
        }
        let m = plate.local_vars[0].len();
        if !(4..=MAX_DENSE_SPD_DIM).contains(&m) {
            continue;
        }
        if plate.local_vars.iter().any(|inst| inst.len() != m) {
            continue;
        }
        let mut seen = vec![false; dim];
        let mut disjoint_and_valid = true;
        for inst in &plate.local_vars {
            for &idx in inst {
                if idx >= dim || seen[idx] {
                    disjoint_and_valid = false;
                    break;
                }
                seen[idx] = true;
            }
            if !disjoint_and_valid {
                break;
            }
        }
        if !disjoint_and_valid {
            continue;
        }
        let coverage = k * m;
        if best.as_ref().is_none_or(|(c, _)| coverage > *c) {
            best = Some((coverage, plate.local_vars.clone()));
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// Lift all core draws back into original coordinates using `lift_one`, reserving `lift_cost`
/// atomically against `max_lift_evals` before each lift. Refuses to return any partial batch
/// on reservation shortage, lift failure, or non-finite mapped draw.
fn lift_collapsed_chains<F>(
    label: &str,
    lift_one: F,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    max_lift_evals: u64,
    lift_cost: u64,
) -> Result<Vec<Vec<Vec<f64>>>, String>
where
    F: Fn(&[f64], &mut Substream) -> Option<Vec<f64>> + Sync,
{
    if core_chains.is_empty() {
        return Err(format!("Layer-2 {label} produced no core chains to lift"));
    }
    let lift_budget_left = AtomicU64::new(max_lift_evals);
    let lift_one_chain = |chain_idx: usize, ch: &Vec<Vec<f64>>| {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            chain_idx as u64,
            StreamTag::BackSample,
            0x5343_4855,
        );
        let mut out_ch = Vec::with_capacity(ch.len());
        let mut failed = 0_usize;
        let mut truncated = 0_usize;
        for u_core in ch {
            let reserved = if max_lift_evals == u64::MAX {
                true
            } else {
                loop {
                    let rem = lift_budget_left.load(Ordering::Relaxed);
                    let Some(next) = rem.checked_sub(lift_cost) else {
                        break false;
                    };
                    if lift_budget_left
                        .compare_exchange_weak(rem, next, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                    {
                        break true;
                    }
                }
            };
            if !reserved {
                truncated += 1;
                continue;
            }
            if let Some(full_u) = lift_one(u_core, &mut rng) {
                let draw = peeled.push_forward_draw(&full_u);
                if draw.iter().all(|v| v.is_finite()) {
                    out_ch.push(draw);
                } else {
                    failed += 1;
                }
            } else {
                failed += 1;
            }
        }
        (out_ch, ch.len(), failed, truncated)
    };
    let lifted: Vec<(Vec<Vec<f64>>, usize, usize, usize)> = if cfg.parallel_chains {
        par_map(core_chains.len(), |idx| {
            lift_one_chain(idx, &core_chains[idx])
        })
    } else {
        core_chains
            .iter()
            .enumerate()
            .map(|(idx, ch)| lift_one_chain(idx, ch))
            .collect()
    };
    let mut chains = Vec::with_capacity(lifted.len());
    let mut total_core_draws = 0_usize;
    let mut total_lift_failures = 0_usize;
    let mut total_budget_truncated = 0_usize;
    for (out_ch, n_core, failed, truncated) in lifted {
        total_core_draws += n_core;
        total_lift_failures += failed;
        total_budget_truncated += truncated;
        chains.push(out_ch);
    }
    if total_lift_failures > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift failed on {total_lift_failures} of {total_core_draws} draw(s); refusing to return biased truncated chains"
        ));
    }
    if total_budget_truncated > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift exhausted evaluation budget ({total_budget_truncated} of {total_core_draws} draw(s) unlifted); refusing to return truncated chains"
        ));
    }
    if chains.is_empty() || chains.iter().any(|ch| ch.len() < 2) {
        return Err(format!(
            "Layer-2 {label} produced fewer than 2 draws per chain"
        ));
    }
    Ok(chains)
}

/// Zero-overhead wrapper allowing immutable `&T` to flow through `run_cascade_core_mut` and
/// `run_adaptive_walnuts_mut`.
pub(super) struct RefTarget<'a, T: ?Sized>(pub(super) &'a T);

impl<T: Target + ?Sized> Target for RefTarget<'_, T> {
    #[inline]
    fn dim(&self) -> usize {
        self.0.dim()
    }
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
    #[inline]
    fn spawn_local_eval(&self) -> Option<Box<dyn crate::target::LocalTargetEval + '_>> {
        self.0.spawn_local_eval()
    }
    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        self.0.normalization()
    }
    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.0.param_names()
    }
}

/// Largest R-hat of the functions of the draws that no symmetry changes, zero without draws.
fn invariant_rhat(symmetry: &CoordinateSymmetry, chains: &[Vec<Vec<f64>>]) -> f64 {
    let invariants = symmetry.invariants();
    let n_chains = chains.len();
    let n_draws = chains.first().map_or(0, Vec::len);
    if invariants.is_empty()
        || n_chains == 0
        || n_draws < 4
        || chains.iter().any(|c| c.len() != n_draws)
    {
        let rhat = |f: &dyn Fn(&[f64]) -> f64| {
            let values: Vec<Vec<f64>> = (chains.iter())
                .map(|c| c.iter().map(|x| f(x)).collect())
                .collect();
            let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
            numenomics_diag::rhat::rank_split_rhat(&values).value
        };
        return invariants.iter().map(|f| rhat(&**f)).fold(0.0, f64::max);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, n_draws);
    let mut flat = Vec::with_capacity(n_chains * n_draws);
    let mut max_rhat = 0.0_f64;
    for inv in &invariants {
        flat.clear();
        for c in chains {
            for x in c {
                flat.push(inv(x));
            }
        }
        let rh = ws.compute_rhat_contiguous(&flat, n_chains, n_draws).value;
        max_rhat = max_rhat.max(rh);
    }
    max_rhat
}

/// Internal result returned by [`run_cascade_core`] / [`run_cascade_core_mut`], preserving any
/// permanently frozen warmup transport and its `z`-space production chains for frozen-coordinate
/// `BridgeLogZ` estimation.
struct CascadeCoreOutput {
    chains: Vec<Vec<Vec<f64>>>,
    log_weights: Option<Vec<f64>>,
    abstain_reason: Option<String>,
    diagnostics: CascadeDiagnostics,
    frozen_transport: Option<FrozenTransport>,
    frozen_z_chains: Option<FrozenTransportCoords>,
}

impl CascadeCoreOutput {
    fn aborted(abstain_reason: Option<String>, diagnostics: CascadeDiagnostics) -> Self {
        Self {
            chains: Vec::new(),
            log_weights: None,
            abstain_reason,
            diagnostics,
            frozen_transport: None,
            frozen_z_chains: None,
        }
    }

    fn into_tuple(
        self,
    ) -> (
        Vec<Vec<Vec<f64>>>,
        Option<Vec<f64>>,
        Option<String>,
        CascadeDiagnostics,
    ) {
        (
            self.chains,
            self.log_weights,
            self.abstain_reason,
            self.diagnostics,
        )
    }
}

/// Core Layer-1 execution on an already-prepared (possibly peeled / non-centered / Schur-collapsed)
/// target `work_target`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_cascade_core<T: Target + Sync>(
    work_target: &T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
    let mut wrapped = RefTarget(work_target);
    run_cascade_core_mut(
        &mut wrapped,
        cfg,
        budget,
        inner_counter,
        clock,
        None,
        None,
        diag,
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn run_cascade_core_mut<T: Target + Sync>(
    work_target: &mut T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
    if !cfg.parallel_chains {
        return crate::par::with_serial_execution(|| {
            run_cascade_core_mut_impl(
                work_target,
                cfg,
                budget,
                inner_counter,
                clock,
                plate_blocks,
                stage1_recenter,
                diag,
            )
        });
    }
    run_cascade_core_mut_impl(
        work_target,
        cfg,
        budget,
        inner_counter,
        clock,
        plate_blocks,
        stage1_recenter,
        diag,
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn run_cascade_core_mut_impl<T: Target + Sync>(
    work_target: &mut T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    mut diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
    // For a run that starts over.
    let blank = diag.clone();
    let d = work_target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let warmup_frac = cfg.warmup_frac.clamp(0.10, 0.50);

    let deadline = clock.deadline(cfg.max_seconds);
    let warm_deadline = clock.deadline(cfg.max_seconds.map(|s| s * warmup_frac));
    let budget_cap = budget.cap();
    let warm_stop = if budget_cap == u64::MAX {
        u64::MAX
    } else {
        ((budget_cap as f64) * warmup_frac)
            .round()
            .max(1.0)
            .min(budget_cap as f64) as u64
    };

    // Phase 0: Fast parallel multi-start basin scout + entropy-adjusted ELBO dead-trap pruning.
    let scout_budget_cap = if budget_cap == u64::MAX {
        0
    } else {
        warm_stop as usize
    };
    let scout_cfg = ScoutConfig::for_dim(d, scout_budget_cap, cfg.seed, cfg.parallel_chains);
    let scout_guard =
        BudgetedTarget::new(&*work_target, budget, warm_stop, u64::MAX, warm_deadline);
    let mut scout = run_parallel_scout(&scout_guard, scout_cfg);
    // `MultiChartBridge` jumps between basins, and needs a chart for each copy that is known:
    // basins with more copies hold more mass, which no spread of the draws makes up for
    // (`spread_restores_iff`).
    let mut charts = scout.basins.clone();

    // Check whether the single discovered basin is fixed at the origin under EVERY signed
    // permutation (`4 * ||m||^2 <= 1e-4 * min_k(s_k)^2`, certified by
    // `signedPerm_displacement_sq_le` in `CoordinateSymmetry.lean`). When so, no subgroup of
    // signed permutations can unfold any second basin copy, so trying `FrozenStudentImh` BEFORE
    // `CoordinateSymmetry::find` avoids seconds of Schreier-Sims work on high-D radially
    // symmetric heavy-tail targets while NEVER bypassing symmetry for off-origin modes.
    scout_guard.flush();
    if budget.is_aborted() {
        diag.scout_evals = budget.used();
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
    let scout_exhausted_pre_sym = scout_guard.exhausted();
    let has_pruned_traps = scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0;
    let imh_eligible_pre_sym = d <= 96
        && !scout.basins.is_empty()
        && match cfg.force_kernel {
            None => {
                !scout.constant_hessian
                    && (scout.basins[0].local_chol.is_some() || scout.basins[0].converged)
            }
            Some(CascadeKernel::FrozenStudentImh) => true,
            Some(_) => false,
        };
    let origin_fixed = scout.basins.first().is_some_and(mode_fixed_at_origin);
    let try_imh_first = numenomics_kernels::coordinate_symmetry::imh_before_symmetry_gate(
        u32::from(scout_exhausted_pre_sym),
        u32::from(scout.multimodal),
        u32::try_from(scout.basins.len()).unwrap_or(u32::MAX),
        u32::from(has_pruned_traps),
        u32::from(origin_fixed),
        u32::from(imh_eligible_pre_sym),
    ) == 1;

    let mut frozen_imh_plan: Option<FrozenImhPlan> = None;
    let mut imh_already_tried = false;
    if try_imh_first {
        imh_already_tried = true;
        let forced = cfg.force_kernel == Some(CascadeKernel::FrozenStudentImh);
        if let Some(plan) = try_admit_frozen_student_imh(
            &*work_target,
            scout.basins.as_slice(),
            None,
            budget,
            warm_stop,
            warm_deadline,
            cfg.seed,
            forced,
        ) {
            frozen_imh_plan = Some(plan);
        }
    }

    // Basins that are copies of each other under a symmetry of the density are one basin. Sampling
    // it and spreading the draws covers them all with equal weight, so nothing has to cross between
    // them. Skip symmetry discovery when an origin-fixed unimodal `FrozenStudentImh` plan has
    // already been admitted (`imh_skip_symmetry_invariant` in `CoordinateSymmetry.lean`).
    let symmetry = if frozen_imh_plan.is_none()
        && cfg.enable_symmetry
        && cfg.max_evals == 0
        && !scout.constant_hessian
    {
        scout_guard.flush();
        let before = budget.used();
        let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Coupled, 50_000);
        let basins: Vec<(&[f64], &[f64])> = (scout.basins.iter().chain(&scout.pruned))
            .map(|b| (&b.mode[..], &b.diag_scale[..]))
            .collect();
        let sym_deadline = warm_deadline.map(|wdl| {
            let rem = wdl.remaining();
            if rem <= 0.0 {
                wdl
            } else {
                let sym_budget = (rem * 0.25).min(2.0);
                clock.deadline_from_now(Some(sym_budget)).unwrap_or(wdl)
            }
        });
        let grad = |x: &[f64], g: &mut [f64]| scout_guard.log_density_grad(x, g);
        let found =
            CoordinateSymmetry::find_with_deadline(d, &basins, grad, &mut rng, sym_deadline);
        if let Some(symmetry) = &found {
            let log_density = |x: &[f64]| scout_guard.log_density(x);
            scout.fold_copies(symmetry, log_density);
            if scout.multimodal
                && let Some(all) =
                    with_all_copies(&scout.basins, symmetry, |x| scout_guard.log_density(x))
            {
                charts = all;
            }
            diag.symmetry_ln_order = symmetry.ln_order();
        }
        scout_guard.flush();
        diag.symmetry_evals = budget.used() - before;
        found
    } else {
        None
    };

    scout_guard.flush();
    if budget.is_aborted() {
        diag.scout_evals = budget.used();
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
    diag.scout_evals = budget.used();
    diag.n_basins = scout.n_raw_clusters;
    diag.n_basins_effective = scout.basins.len();
    diag.n_pruned_traps = scout.n_pruned_traps;
    diag.constant_hessian = scout.constant_hessian;
    if scout.n_pruned_traps > 0 {
        let scout_thresh = DEAD_TRAP_ELBO_GAP_NATS.max(0.35 * (d as f64));
        diag.notes.push(format!(
            "Phase-0 scout pruned {} dead local trap(s) (> {:.1} nats below dominant ELBO)",
            scout.n_pruned_traps, scout_thresh
        ));
    }

    // Route selection (respecting optional `force_kernel`).
    // Never trust multimodal or constant-Hessian probes if the scout guard exhausted its budget
    // or deadline (a refused midpoint call returns `-inf`, which would otherwise look like a
    // deep valley barrier).
    let scout_exhausted = scout_guard.exhausted();
    drop(scout_guard);
    let clean_equal_mass_multimodal = !scout_exhausted
        && scout.multimodal
        && d <= 96
        && !(scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0);
    // When `scout.multimodal` is true, `charts` is already unfolded over all symmetry copies;
    // otherwise pass `symmetry` into `try_admit_frozen_student_imh` so unfolding happens only
    // after the radial probe confirms an elliptical heavy tail (avoiding eager orbit scans on
    // unimodal symmetric non-Student-t targets).
    let imh_basins: &[DiscoveredBasin] = if scout.multimodal {
        charts.as_slice()
    } else {
        scout.basins.as_slice()
    };
    let imh_symmetry = if scout.multimodal {
        None
    } else {
        symmetry.as_ref()
    };
    let try_imh = !imh_already_tried
        && !scout_exhausted
        && d <= 96
        && !imh_basins.is_empty()
        && !has_pruned_traps
        && match cfg.force_kernel {
            None => {
                !scout.constant_hessian
                    && (imh_basins[0].local_chol.is_some() || imh_basins[0].converged)
            }
            Some(CascadeKernel::FrozenStudentImh) => true,
            Some(_) => false,
        };
    if try_imh {
        let forced = cfg.force_kernel == Some(CascadeKernel::FrozenStudentImh);
        if let Some(plan) = try_admit_frozen_student_imh(
            &*work_target,
            imh_basins,
            imh_symmetry,
            budget,
            warm_stop,
            warm_deadline,
            cfg.seed,
            forced,
        ) {
            frozen_imh_plan = Some(plan);
        }
    }
    if budget.is_aborted() {
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
    let attempted_imh = imh_already_tried || try_imh;
    // If IMH admission was declined (or chain initialization fails later) under a tight
    // evaluation cap and exhausted (or nearly exhausted) the original warmup window, recompute
    // `warm_stop` and `warm_deadline` cleanly from the remaining budget so fallback kernels never
    // abstain at initialization.
    let recompute_warm_window =
        |cur_warm_stop: u64, cur_warm_deadline: Option<Deadline>| -> (u64, Option<Deadline>) {
            if budget_cap != u64::MAX {
                let rem = budget.remaining();
                if rem > 0 && cur_warm_stop.saturating_sub(budget.used()) < 256 {
                    let new_warm_stop = budget.used().saturating_add(
                        ((rem as f64) * warmup_frac)
                            .round()
                            .max(1.0)
                            .min(rem as f64) as u64,
                    );
                    let new_warm_deadline = deadline.map(|dl| {
                        let rem_s = dl.remaining().max(0.05);
                        clock
                            .deadline(Some(clock.elapsed() + rem_s * warmup_frac))
                            .unwrap_or(dl)
                    });
                    return (new_warm_stop, new_warm_deadline);
                }
            }
            (cur_warm_stop, cur_warm_deadline)
        };
    let (mut warm_stop, mut warm_deadline) =
        if (attempted_imh || scout_exhausted) && frozen_imh_plan.is_none() {
            recompute_warm_window(warm_stop, warm_deadline)
        } else {
            (warm_stop, warm_deadline)
        };
    let row_warm_left = if budget_cap == u64::MAX {
        u64::MAX
    } else {
        warm_stop.saturating_sub(budget.used())
    };
    let mut selected = match cfg.force_kernel {
        Some(CascadeKernel::FrozenStudentImh) if frozen_imh_plan.is_some() => {
            CascadeKernel::FrozenStudentImh
        }
        Some(
            CascadeKernel::FrozenStudentImh
            | CascadeKernel::SqueezeRejection1D
            | CascadeKernel::EssAsis
            | CascadeKernel::LockstepW4Mams,
        ) => {
            if clean_equal_mass_multimodal {
                CascadeKernel::MultiChartBridge
            } else {
                CascadeKernel::AdaptiveWalnuts
            }
        }
        Some(k) => k,
        None if frozen_imh_plan.is_some() => CascadeKernel::FrozenStudentImh,
        None if !scout_exhausted
            && scout.constant_hessian
            && !scout.multimodal
            && v06_row_exact_hessian_affordable(d as u64, row_warm_left, 1024) == 1 =>
        {
            CascadeKernel::RowMhmc
        }
        None if clean_equal_mass_multimodal => CascadeKernel::MultiChartBridge,
        None => CascadeKernel::AdaptiveWalnuts,
    };

    trace::event(cfg.trace.as_ref(), "scout", || {
        serde_json::json!({
            "evals": scout.evals_used,
            "raw_clusters": scout.n_raw_clusters,
            "pruned_traps": scout.n_pruned_traps,
            "multimodal": scout.multimodal,
            "barrier_nats": scout.barrier_nats,
            "constant_hessian": scout.constant_hessian,
            "exhausted": scout_exhausted,
            "kernel": selected,
            "basins": scout.basins.iter().chain(&scout.pruned).map(|b| serde_json::json!({
                "mode": b.mode,
                "mode_lp": b.mode_lp,
                "elbo": b.elbo,
                "weight": b.weight,
                "hits": b.hit_count,
                "converged": b.converged,
                "scale_min": b.diag_scale.iter().copied().fold(f64::INFINITY, f64::min),
                "scale_max": b.diag_scale.iter().copied().fold(0.0, f64::max),
            })).collect::<Vec<_>>(),
        })
    });

    let imh_out = if selected == CascadeKernel::FrozenStudentImh {
        let plan = frozen_imh_plan.expect("FrozenStudentImh selected only when admitted");
        if let Some(res) = run_frozen_student_imh(
            &*work_target,
            &plan,
            cfg,
            budget,
            inner_counter,
            clock,
            deadline,
            &mut diag,
        ) {
            Some(res)
        } else {
            (warm_stop, warm_deadline) = recompute_warm_window(warm_stop, warm_deadline);
            selected = if clean_equal_mass_multimodal {
                CascadeKernel::MultiChartBridge
            } else {
                CascadeKernel::AdaptiveWalnuts
            };
            None
        }
    } else {
        None
    };

    let (
        mut chains,
        log_weights,
        abstain_reason,
        refuted,
        mut diag,
        frozen_transport,
        mut frozen_z_chains,
    ) = if let Some((chains, lw, abstain)) = imh_out {
        (chains, lw, abstain, false, diag, None, None)
    } else if matches!(
        selected,
        CascadeKernel::RowMhmc | CascadeKernel::MultiChartBridge
    ) {
        let pre_kernel_evals = budget.used();
        let rem_evals = if budget_cap == u64::MAX {
            0
        } else {
            let rem = budget.remaining();
            if rem == 0 {
                // Never forward `0` to `cascade::plan` when capped (`plan` treats `0` as uncapped).
                diag.kernel = Some(selected);
                diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_seconds = clock.elapsed();
                return CascadeCoreOutput::aborted(
                    Some("evaluation budget exhausted during Phase-0 scout".to_owned()),
                    diag,
                );
            }
            rem as usize
        };
        let rem_secs = deadline.map(|dl| dl.remaining().max(0.05));
        let plan_cfg = PlanRunConfig {
            max_evals: rem_evals,
            max_seconds: rem_secs,
            n_chains: c,
            draws_per_chain: n,
            warmup_frac,
            seed: cfg.seed,
            parallel_chains: cfg.parallel_chains,
            enable_cgtt: true,
            force_kernel: Some(match selected {
                CascadeKernel::RowMhmc => PlanCascadeKernel::RowMhmc,
                CascadeKernel::MultiChartBridge => PlanCascadeKernel::MultiChartBridge,
                CascadeKernel::AdaptiveWalnuts
                | CascadeKernel::FrozenStudentImh
                | CascadeKernel::SqueezeRejection1D
                | CascadeKernel::EssAsis
                | CascadeKernel::LockstepW4Mams => {
                    unreachable!()
                }
            }),
        };
        // Direct scout.basins -> MultiChartBridge / RowMhmc handoff (bypasses redundant `find_basins()`).
        // Only hand a single scout mode directly into `RowMhmc`'s exact-Hessian Gaussian fast path
        // when Phase-0 scouting actually certified `scout.constant_hessian`; forcing `RowMhmc` on a
        // non-Gaussian target (such as a narrow-mode + broad-background mixture) must NOT assume
        // exact global Gaussianity from the narrow central mode's local Hessian.
        let seeded = if selected == CascadeKernel::MultiChartBridge {
            charts.as_slice()
        } else if selected == CascadeKernel::RowMhmc
            && scout.constant_hessian
            && !scout.basins.is_empty()
        {
            &scout.basins[..1]
        } else {
            &[]
        };
        let (out, _plan) =
            run_cascade_with_seeded_basins_and_plan(&*work_target, &plan_cfg, seeded);
        // The kernel kept its own count; what follows must see what is left.
        budget.add(out.diagnostics.total_evals);
        diag.kernel = Some(selected);
        diag.step_size = out.diagnostics.step_size;
        diag.thin = out.diagnostics.thin;
        diag.n_divergent = out.diagnostics.n_divergent;
        diag.n_max_treedepth = out.diagnostics.n_max_treedepth;
        diag.n_walnuts_reversibility_rejects = out.diagnostics.n_walnuts_reversibility_rejects;
        diag.warmup_evals = inner_counter.map_or_else(
            || pre_kernel_evals + out.diagnostics.warmup_evals,
            |ic| {
                let total = ic.total();
                let frac = if out.diagnostics.total_evals > 0 {
                    (out.diagnostics.warmup_evals as f64) / (out.diagnostics.total_evals as f64)
                } else {
                    warmup_frac
                };
                ((total as f64) * frac).round().min(total as f64) as u64
            },
        );
        diag.kernel_warmup_evals = out.diagnostics.kernel_warmup_evals;
        diag.sampling_evals = out.diagnostics.sampling_evals;
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_seconds = clock.elapsed();
        diag.warmup_seconds = out.diagnostics.warmup_seconds;
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        diag.n_chains = out.diagnostics.n_chains;
        diag.draws_per_chain = out.diagnostics.draws_per_chain;
        diag.notes.extend(out.diagnostics.notes);
        (
            out.chains,
            out.log_weights,
            out.abstain_reason,
            false,
            diag,
            None,
            None,
        )
    } else {
        let sym_plate_blocks = if plate_blocks.is_none() {
            symmetry
                .as_ref()
                .and_then(|sym| select_symmetry_plate_blocks(sym, d))
        } else {
            None
        };
        let effective_plate_blocks = plate_blocks.or(sym_plate_blocks.as_deref());
        let aw = run_adaptive_walnuts_mut(
            work_target,
            cfg,
            &scout.basins,
            &scout.pruned,
            scout.multimodal,
            budget,
            inner_counter,
            clock,
            deadline,
            warm_deadline,
            warm_stop,
            effective_plate_blocks,
            stage1_recenter,
            symmetry.as_ref(),
            diag,
        );
        let refuted = aw.symmetry_refuted;
        (
            aw.chains,
            None,
            aw.abstain_reason,
            refuted,
            aw.diagnostics,
            aw.frozen_transport,
            aw.frozen_z_chains,
        )
    };

    if budget.is_aborted() {
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
        diag.total_seconds = clock.elapsed();
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        return CascadeCoreOutput::aborted(
            abstain_reason.or_else(|| Some("aborted by fail-closed target guard".to_owned())),
            diag,
        );
    }

    // Copies hold equal mass, whichever of them the chains visited.
    // `FrozenStudentImh` already constructs its proposal over the full unfolded orbit, so skip
    // post-production spreading for it.
    if let Some(symmetry) = symmetry
        .filter(|_| selected != CascadeKernel::FrozenStudentImh && (refuted || !chains.is_empty()))
    {
        let total = || inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        let before = total();
        // No deadline: a run that stopped at it still has to check its draws.
        let guard = BudgetedTarget::new(&*work_target, budget, u64::MAX, u64::MAX, None);
        let seed = adaptive_walnuts::mix(cfg.seed, 300, 0);
        diag.symmetry_rhat = invariant_rhat(&symmetry, &chains);
        diag.symmetry_spread =
            !refuted && symmetry.spread(&mut chains, seed, |x| guard.log_density(x));
        drop(guard);
        let note = format!(
            "Symmetry: e^{:.1} signed permutations of the coordinates preserve the density, found \
             with {} evaluations; {}. Largest R-hat of what they leave unchanged: {:.3}",
            diag.symmetry_ln_order,
            diag.symmetry_evals,
            if diag.symmetry_spread {
                "the draws are spread over all copies"
            } else {
                "not confirmed by the draws, so the run is repeated without it"
            },
            diag.symmetry_rhat
        );
        if !diag.symmetry_spread {
            // Nothing of the first run may shape the second, not even its seed: it was refuted
            // for what it drew. Its evaluations are counted, as part of the scout's.
            let cfg = CascadeConfig {
                enable_symmetry: false,
                seed: adaptive_walnuts::mix(cfg.seed, 301, 0),
                ..cfg.clone()
            };
            let mut diag = blank;
            diag.notes.push(note);
            return run_cascade_core_mut(
                work_target,
                &cfg,
                budget,
                inner_counter,
                clock,
                plate_blocks,
                stage1_recenter,
                diag,
            );
        }
        // Symmetry spread modified `chains` in `x`-space, so pull the spread draws back through
        // `T^{-1}` to keep `frozen_z_chains` strictly aligned with the spread `x`-chains.
        if let Some(ref tf) = frozen_transport {
            frozen_z_chains = if cfg.output_contract == OutputContract::IntegralEstimate {
                tf.pull_back_chains(&chains)
            } else {
                None
            };
        }
        diag.notes.push(note);
        let evals = total() - before;
        diag.total_evals += evals;
        diag.sampling_evals += evals;
        let seconds = clock.elapsed() - diag.total_seconds;
        diag.total_seconds += seconds;
        diag.sampling_seconds += seconds;
    }
    CascadeCoreOutput {
        chains,
        log_weights,
        abstain_reason,
        diagnostics: diag,
        frozen_transport,
        frozen_z_chains,
    }
}

/// Returns `true` iff `basin.mode` lies close enough to the origin that every signed permutation
/// `g ∈ B_d` maps `mode` within `1e-4` squared diagonal-scale units of `mode` (matching
/// `keeps_basin_for_unfold`), certified by `‖g(m) - m‖² ≤ 4 ‖m‖²` (`signedPerm_displacement_sq_le`
/// in `CoordinateSymmetry.lean`).
pub(super) fn mode_fixed_at_origin(basin: &DiscoveredBasin) -> bool {
    if basin.mode.is_empty() || basin.mode.len() != basin.diag_scale.len() {
        return false;
    }
    let mut min_scale = f64::INFINITY;
    let mut norm_sq = 0.0_f64;
    for (&m, &s) in basin.mode.iter().zip(&basin.diag_scale) {
        if !m.is_finite() || !s.is_finite() || s <= 0.0 {
            return false;
        }
        min_scale = min_scale.min(s);
        norm_sq += m * m;
    }
    let s_min = min_scale.max(1e-9);
    4.0 * norm_sq <= 1e-4 * s_min * s_min
}

/// Frozen Student-`t` IMH proposal and held-out pilot diagnostics admitted by
/// [`try_admit_frozen_student_imh`].
struct FrozenImhPlan {
    proposal: StudentTMixture,
    /// Per-mode Student-`t` Cholesky factors scaled by `2.38 / sqrt(d)` for state-independent
    /// mixture RWMH rescue steps.
    rescue_chols: Vec<Vec<f64>>,
    /// Normalized mixture weights corresponding to `rescue_chols`.
    rescue_weights: Vec<f64>,
    /// Fallback center if initial draws are non-finite.
    fallback_center: Vec<f64>,
    nu_hat: f64,
    nu_cons: f64,
    pilot_rel_ess: f64,
    pilot_imh_accept: f64,
    pilot_max_lw_excess: f64,
    pilot_k_hat: f64,
}

/// Maximum number of surviving basins individually probed by [`probe_affine_radial_score`].
const FROZEN_IMH_MAX_PROBED_BASINS: usize = 8;
/// Maximum normalized far-field gradient residual `||L^T (grad_pi - grad_q)|| / ||L^T grad_q||`
/// admitted for [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_GRAD_RESIDUAL: f64 = 0.25;
/// Maximum held-out pilot Pareto `k_hat` admitted for [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_PILOT_KHAT: f64 = 0.50;
/// Maximum held-out pilot max-to-mean weight ratio `max_w / mean_w` admitted for
/// [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_MAX_PILOT_W_RATIO: f64 = 5.0;
/// Held-out pilot size for admitting [`CascadeKernel::FrozenStudentImh`].
const FROZEN_IMH_PILOT_DRAWS: usize = 96;
/// Minimum held-out pilot IMH transitions required for admission (`16 - 1`).
const FROZEN_IMH_MIN_PILOT_TRIALS: u32 = 15;
/// Minimum cold IMH acceptance rate on the held-out pilot in milli-units (`700` = `0.70`).
const FROZEN_IMH_MIN_ACCEPT_MILLI: u32 = 700;
/// Minimum held-out relative ESS to admit `FrozenStudentImh`.
const FROZEN_IMH_MIN_REL_ESS: f64 = 0.35;
/// Fixed, state-independent stride for lightweight pi-invariant RWMH local rescue steps.
const FROZEN_IMH_RESCUE_STRIDE: usize = 16;
/// Maximum dimension for extending `FrozenStudentImh` to clean light-tailed multimodal mixtures.
const FROZEN_IMH_LIGHT_TAIL_MAX_DIM: usize = 16;
/// High degrees of freedom (`nu = 30.0`, near-Gaussian with safe polynomial tail dominance) used
/// for clean light-tailed multimodal mixture proposals.
const FROZEN_IMH_LIGHT_TAIL_NU: f64 = 30.0;

/// Deterministic `O(n log n)` empirical stationary IMH acceptance rate from held-out
/// unnormalized log-weights `lws`:
/// `A_hat = (1 / n) * sum_{k=0}^{n-1} (2 * (n - k) - 1) * w_(k)`
/// where `w_(0) <= ... <= w_(n-1)` are the sorted normalized weights (`sum w_k = 1`).
#[allow(clippy::cast_precision_loss)]
fn empirical_stationary_imh_accept(lws: &[f64]) -> f64 {
    let n = lws.len();
    if n == 0 {
        return 0.0;
    }
    let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !lw_max.is_finite() {
        return 0.0;
    }
    let mut w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
    let sum_w: f64 = w.iter().sum();
    if !(sum_w.is_finite() && sum_w > 0.0) {
        return 0.0;
    }
    for wi in &mut w {
        *wi /= sum_w;
    }
    w.sort_by(f64::total_cmp);
    let mut acc_sum = 0.0_f64;
    for (k, &wk) in w.iter().enumerate() {
        let mult = (2 * (n - k) - 1) as f64;
        acc_sum += mult * wk;
    }
    (acc_sum / (n as f64)).clamp(0.0, 1.0)
}

/// Probe elliptical heavy-tail geometry and run a held-out pilot to decide whether to admit
/// [`CascadeKernel::FrozenStudentImh`]. Uses dedicated RNG substreams so non-admitted routes remain
/// bit-identical.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn try_admit_frozen_student_imh(
    target: &dyn Target,
    basins: &[DiscoveredBasin],
    symmetry: Option<&CoordinateSymmetry>,
    budget: &EvalBudget,
    warm_stop: u64,
    warm_deadline: Option<Deadline>,
    seed: u64,
    forced: bool,
) -> Option<FrozenImhPlan> {
    let d = target.dim();
    if d == 0 || basins.is_empty() {
        return None;
    }
    let valid_basins = |src: &[DiscoveredBasin]| -> Vec<DiscoveredBasin> {
        src.iter()
            .filter(|b| {
                b.mode.len() == d
                    && b.diag_scale.len() == d
                    && b.mode.iter().all(|v| v.is_finite())
                    && b.diag_scale.iter().all(|v| v.is_finite() && *v > 0.0)
            })
            .cloned()
            .collect()
    };
    let valid = valid_basins(basins);
    if valid.is_empty() {
        return None;
    }

    let chol_for = |b: &DiscoveredBasin| -> (Vec<f64>, ChartScale) {
        let has_laplace = u32::from(b.local_chol.is_some());
        let factor_valid = u32::from(b.local_chol.as_ref().is_some_and(|l| {
            l.len() == d * d
                && l.iter().all(|v| v.is_finite())
                && (0..d).all(|i| l[i * d + i] > 0.0)
        }));
        if numenomics_kernels::heavy_tail::tail_geometry_is_laplace(has_laplace, factor_valid) == 1
        {
            (
                b.local_chol.as_ref().expect("checked").clone(),
                ChartScale::LaplacePrecision,
            )
        } else {
            let mut l = vec![0.0_f64; d * d];
            for i in 0..d {
                l[i * d + i] = b.diag_scale[i].max(1e-9);
            }
            (l, ChartScale::StudentScale)
        }
    };

    // 1. Scale-invariant two-radius affine radial score probe on every surviving basin
    //    (capped at `FROZEN_IMH_MAX_PROBED_BASINS`). Every probed basin gets its own
    //    `nu_cons_j`; if any surviving basin fails `probe_routed` (when not forced), decline
    //    `FrozenStudentImh` cleanly so hybrid heavy-tail + trap mixtures are never falsely
    //    admitted.
    let probe_guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
    let n_probe = valid.len().min(FROZEN_IMH_MAX_PROBED_BASINS);
    let mut probed_nu_hats = Vec::with_capacity(n_probe);
    let mut probed_nu_cons = Vec::with_capacity(n_probe);
    let mut light_tail_multimodal = false;
    for (j, b) in valid.iter().take(n_probe).enumerate() {
        let (chol_j, scale_j) = chol_for(b);
        let mut probe_rng =
            sampling::stream(seed, PhaseDomain::Pilot, 97, StreamTag::Proposal, j as u64);
        let mut probe =
            probe_affine_radial_score(&probe_guard, &b.mode, &chol_j, scale_j, &mut probe_rng);
        if probe_guard.exhausted() {
            return None;
        }
        // In a heterogeneous multimodal mixture (`valid.len() >= 2`), a narrower/lighter-tailed
        // basin's default outer radius `2 * r1` can cross into a broader/heavier-tailed neighbor,
        // causing `s(2 r1) <= s(r1)` (`random_hits < 3`). Retry once inside basin `j`'s Voronoi
        // cell (`2 * r1_voronoi <= 0.55 * nearest_neighbor_dist`) when not rejected by the
        // product-t guard.
        if !probe.is_elliptical_student_t && !probe.rejected_by_product_t_guard && valid.len() >= 2
        {
            let nearest_dist = valid
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != j)
                .map(|(_, other)| {
                    b.mode
                        .iter()
                        .zip(&other.mode)
                        .map(|(a, c)| (a - c).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .fold(f64::INFINITY, f64::min);
            let chol_rms = (chol_j.iter().map(|v| v * v).sum::<f64>() / (d as f64)).sqrt();
            let default_r1 = 3.0 * (d as f64).sqrt().max(2.0);
            let min_r1_for_dim = 1.5 * (d as f64).sqrt().max(2.0);
            if nearest_dist.is_finite() && chol_rms.is_finite() && chol_rms > 1e-12 {
                let r1_voronoi = (0.275 * nearest_dist / chol_rms).min(default_r1 * 0.75);
                if r1_voronoi >= min_r1_for_dim && r1_voronoi < default_r1 * 0.95 {
                    let mut retry_rng = sampling::stream(
                        seed,
                        PhaseDomain::Pilot,
                        95,
                        StreamTag::Proposal,
                        j as u64,
                    );
                    let retry = probe_affine_radial_score_at_radius(
                        &probe_guard,
                        &b.mode,
                        &chol_j,
                        scale_j,
                        Some(r1_voronoi),
                        &mut retry_rng,
                    );
                    if probe_guard.exhausted() {
                        return None;
                    }
                    if retry.is_elliptical_student_t {
                        probe = retry;
                    }
                }
            }
            // If 2 of 4 random directions passed at default_r1 (the other 2 obstructed by
            // neighboring modes in a multi-mode mixture), try one fresh direction draw.
            if !probe.is_elliptical_student_t && probe.random_hits == 2 {
                let mut retry_rng =
                    sampling::stream(seed, PhaseDomain::Pilot, 94, StreamTag::Proposal, j as u64);
                let retry = probe_affine_radial_score(
                    &probe_guard,
                    &b.mode,
                    &chol_j,
                    scale_j,
                    &mut retry_rng,
                );
                if probe_guard.exhausted() {
                    return None;
                }
                if retry.is_elliptical_student_t {
                    probe = retry;
                }
            }
        }
        let probe_routed = numenomics_kernels::heavy_tail::heavy_tail_route(
            u32::from(probe.is_elliptical_student_t),
            1,
            1,
            u32::from(probe_guard.exhausted()),
        ) == 1;
        if probe_guard.exhausted() {
            return None;
        }
        if !forced && !probe_routed {
            // Clean multimodal light-tailed mixtures (`d <= 16`) can still achieve
            // high-acceptance frozen IMH using a high-`nu` (`nu = 30.0`) mixture + 5% defensive
            // `nu = 3.0` component, gated by the per-basin whitened Gaussian gradient check,
            // far-shell dominance check, and 96-draw held-out pilot (`emp_stat_acc >= 0.70`,
            // `ess >= 0.35`, `k_hat <= 0.50`).
            //
            // When `CoordinateSymmetry` folded symmetric copies down to `valid.len() == 1`, check
            // whether `valid[0]` has a non-trivial symmetry orbit (`ln_copies > 1e-6`) before
            // declining, then unfold all symmetric copies in Step 1b with Cholesky-transformed
            // `local_chol` so the full mixture proposal is 100% measure-preserving & unbiased.
            let has_symmetric_orbit = j == 0
                && valid.len() == 1
                && d <= FROZEN_IMH_LIGHT_TAIL_MAX_DIM
                && !probe.is_heavy_tailed
                && !probe.rejected_by_product_t_guard
                && !mode_fixed_at_origin(&valid[0])
                && symmetry.is_some_and(|sym| {
                    sym.ln_copies(&valid[0].mode, |g| {
                        keeps_basin_for_unfold(g, &valid[0], &mut |x| probe_guard.log_density(x))
                    }) > 1e-6
                });
            if probe_guard.exhausted() {
                return None;
            }
            if j == 0
                && (valid.len() >= 2 || has_symmetric_orbit)
                && d <= FROZEN_IMH_LIGHT_TAIL_MAX_DIM
                && !probe.is_heavy_tailed
                && !probe.rejected_by_product_t_guard
            {
                light_tail_multimodal = true;
                break;
            }
            return None;
        }
        probed_nu_hats.push(probe.nu_hat.unwrap_or(3.0));
        probed_nu_cons.push(probe.nu_conservative.unwrap_or(3.0).clamp(0.5, 30.0));
    }
    let (nu_hat, min_nu_cons, mut valid_with_nu) = if light_tail_multimodal {
        let nu = FROZEN_IMH_LIGHT_TAIL_NU;
        let pairs: Vec<(DiscoveredBasin, f64)> = valid.into_iter().map(|b| (b, nu)).collect();
        (nu, nu, pairs)
    } else {
        let nu_hat = probed_nu_hats[0];
        let min_nu_cons = probed_nu_cons
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            .clamp(0.5, 30.0);
        let pairs: Vec<(DiscoveredBasin, f64)> = valid
            .into_iter()
            .enumerate()
            .map(|(j, b)| {
                let nu_j = probed_nu_cons.get(j).copied().unwrap_or(min_nu_cons);
                (b, nu_j)
            })
            .collect();
        (nu_hat, min_nu_cons, pairs)
    };

    // 1b. Only after the radial probe passes, unfold symmetry copies if any basin has a
    //     non-trivial orbit (`ln_copies > 1e-6`). Modes fixed at the origin have orbit size 1
    //     and skip unfolding with 0 extra target evaluations. Each symmetry copy inherits its
    //     parent basin's `nu_cons_j`.
    if let Some(sym) = symmetry {
        let all_fixed = valid_with_nu.iter().all(|(b, _)| {
            sym.ln_copies(&b.mode, |g| {
                keeps_basin_for_unfold(g, b, &mut |x| probe_guard.log_density(x))
            }) <= 1e-6
        });
        if probe_guard.exhausted() {
            return None;
        }
        if !all_fixed {
            let mut unfolded_with_nu = Vec::new();
            for (b, nu_j) in &valid_with_nu {
                let copies =
                    with_all_copies(std::slice::from_ref(b), sym, |x| probe_guard.log_density(x))?;
                if probe_guard.exhausted() {
                    return None;
                }
                for copy in valid_basins(&copies) {
                    unfolded_with_nu.push((copy, *nu_j));
                }
                if unfolded_with_nu.len() > 24 {
                    return None;
                }
            }
            if unfolded_with_nu.is_empty() {
                return None;
            }
            valid_with_nu = unfolded_with_nu;
        }
    }
    if light_tail_multimodal && valid_with_nu.len() < 2 {
        return None;
    }

    // 2. Build the frozen Student-t mixture proposal (plus small defensive component if multimodal).
    // If a basin lacked a certified Laplace factor during scout (e.g. d > 32 or multimodal with an
    // unconverged auxiliary cluster), compute its local Laplace Hessian on demand now that the
    // scale-free affine probe has confirmed an elliptical heavy tail.
    let mut mode_comps = Vec::with_capacity(valid_with_nu.len());
    let mut mode_laplace_masses: Vec<Option<f64>> = Vec::with_capacity(valid_with_nu.len());
    let mut mode_raw_elbos: Vec<f64> = Vec::with_capacity(valid_with_nu.len());
    for (b, nu_j) in &valid_with_nu {
        let (l, scale) = if b.local_chol.is_some() {
            chol_for(b)
        } else if d <= 96 && !probe_guard.exhausted() {
            let (_lap_mass, lap_chol, _) =
                scout::laplace_log_mass(&probe_guard, &b.mode, &b.diag_scale, b.mode_lp);
            if probe_guard.exhausted() {
                return None;
            }
            if let Some(lc) = lap_chol
                && numenomics_kernels::heavy_tail::tail_geometry_is_laplace(
                    1,
                    u32::from(
                        lc.len() == d * d
                            && lc.iter().all(|v| v.is_finite())
                            && (0..d).all(|i| lc[i * d + i] > 0.0),
                    ),
                ) == 1
            {
                (lc, ChartScale::LaplacePrecision)
            } else {
                chol_for(b)
            }
        } else {
            chol_for(b)
        };
        let comp_scale = if light_tail_multimodal {
            // For light-tailed targets, the Laplace factor `L_lap` is already the target's local
            // covariance factor (no `sqrt((nu + d) / nu)` inflation, which only applies to true
            // heavy-tailed Student-t mode Hessians).
            ChartScale::StudentScale
        } else {
            scale
        };
        let comp = StudentTComponent::from_scale(b.mode.clone(), l, *nu_j, comp_scale).ok()?;
        let lap_log_mass = (scale == ChartScale::LaplacePrecision && b.mode_lp.is_finite())
            .then(|| b.mode_lp - comp.log_density(&b.mode))
            .filter(|v| v.is_finite());
        mode_comps.push(comp);
        mode_laplace_masses.push(lap_log_mass);
        mode_raw_elbos.push(if b.elbo.is_finite() { b.elbo } else { 0.0 });
    }
    // Use a consistent log-weight basis across ALL basins (never mixing Laplace masses with ELBOs).
    let mode_log_weights: Vec<f64> = if mode_laplace_masses.iter().all(Option::is_some) {
        mode_laplace_masses
            .into_iter()
            .map(|m| m.expect("checked"))
            .collect()
    } else {
        mode_raw_elbos
    };
    let w_modes = crate::num::normalize_log_weights(&mode_log_weights);

    let basin_geom: Vec<(Vec<f64>, Vec<f64>)> = mode_comps
        .iter()
        .map(|c| (c.center.clone(), c.chol.clone()))
        .collect();
    let dom_comp_center = &basin_geom[0].0;
    let dom_comp_chol = &basin_geom[0].1;
    let rescue_scale = 2.38 / (d as f64).sqrt();
    let rescue_chols: Vec<Vec<f64>> = mode_comps
        .iter()
        .map(|c| c.chol.iter().map(|v| v * rescue_scale).collect())
        .collect();
    let rescue_weights = w_modes.clone();
    let fallback_center = valid_with_nu[0].0.mode.clone();

    let (proposal, grad_check_proposal) = if mode_comps.len() == 1 {
        let p = StudentTMixture::new(mode_comps, &[1.0]).ok()?;
        (p, None)
    } else {
        let mode_only = StudentTMixture::new(mode_comps.clone(), &w_modes).ok()?;
        // Compute ELBO-weighted mixture mean and 2x-inflated covariance for a small (5%)
        // defensive component so multimodal tails and weight discrepancies stay well-covered.
        let mut mean = vec![0.0_f64; d];
        for (c, &w) in mode_comps.iter().zip(&w_modes) {
            for (m, &v) in mean.iter_mut().zip(&c.center) {
                *m += w * v;
            }
        }
        let mut cov = vec![0.0_f64; d * d];
        for (c, &w) in mode_comps.iter().zip(&w_modes) {
            for i in 0..d {
                let di = c.center[i] - mean[i];
                for j in 0..d {
                    let dj = c.center[j] - mean[j];
                    let mut c_ij = 0.0_f64;
                    let k_end = i.min(j);
                    for k in 0..=k_end {
                        c_ij += c.chol[i * d + k] * c.chol[j * d + k];
                    }
                    cov[i * d + j] += w * (c_ij + di * dj);
                }
            }
        }
        for v in &mut cov {
            *v *= 2.0;
        }
        for i in 0..d {
            cov[i * d + i] += 1e-9;
        }
        numenomics_ir::linalg::cholesky_f64(&mut cov, d).ok()?;
        let def_comp = StudentTComponent::new(mean, cov, min_nu_cons.clamp(0.5, 3.0)).ok()?;
        let def_w = 0.05;
        let mut comps = Vec::with_capacity(mode_comps.len() + 1);
        comps.push(def_comp);
        comps.extend(mode_comps);
        let mut weights = Vec::with_capacity(comps.len());
        weights.push(def_w);
        weights.extend(w_modes.iter().map(|w| (w * (1.0 - def_w)).max(1e-6)));
        (StudentTMixture::new(comps, &weights).ok()?, Some(mode_only))
    };

    // 2b. Proposal Gradient Residual Gate (Fix A + far-shell checks): verify that the actual
    //     frozen mixture gradient matches the target gradient in the far field along 4 random
    //     directions and coordinate axes at `r_far`, plus 2 random directions at `4.0 * r_far`
    //     and 2 random directions at `16.0 * r_far`. Rejects low-D rotated product-t, Hadamard
    //     product-t, mixed-tail, and contaminated far-tail traps before the pilot ever runs.
    if !forced {
        let grad_ref = grad_check_proposal.as_ref().unwrap_or(&proposal);
        let r_far = 3.0 * (d as f64).sqrt().max(2.0);
        let mut grad_rng = sampling::stream(seed, PhaseDomain::Pilot, 96, StreamTag::Proposal, 0);
        let mut check_pts: Vec<(f64, Vec<f64>)> = Vec::with_capacity(8 + d.min(20));
        let mut push_rand_dir = |radius: f64| {
            let u = sampling::std_normal_vec(&mut grad_rng, d);
            let nrm = simd::dot(&u, &u).sqrt();
            if nrm.is_finite() && nrm > 0.0 {
                check_pts.push((radius, u.into_iter().map(|v| v / nrm).collect()));
            }
        };
        for _ in 0..4 {
            push_rand_dir(r_far);
        }
        for _ in 0..2 {
            push_rand_dir(4.0 * r_far);
        }
        for _ in 0..2 {
            push_rand_dir(16.0 * r_far);
        }
        let n_axes = if d <= 20 { d } else { 16 };
        for k in 0..n_axes {
            let idx = (k * d) / n_axes;
            let mut e = vec![0.0_f64; d];
            e[idx] = 1.0;
            check_pts.push((r_far, e));
        }

        if light_tail_multimodal {
            // 1. Per-basin whitened Gaussian gradient check: in each basin's own whitened chart
            // `x = m + L z`, an exact Gaussian mode satisfies `L^T grad log pi(x) = -z`, so
            // `||L^T grad log pi(x) + z|| / ||z|| <= 0.25`. Check shells `{1, 2, 3} * sqrt(d)`
            // along 6 random directions per basin (skipping points where another basin has higher
            // proposal density), rejecting banana, wide-core, or non-Gaussian secondary basins.
            let sqrt_d = (d as f64).sqrt();
            let mut shape_dirs: Vec<Vec<f64>> = Vec::with_capacity(6);
            for _ in 0..6 {
                let mut u = sampling::std_normal_vec(&mut grad_rng, d);
                let nrm = simd::dot(&u, &u).sqrt();
                if nrm > 1e-12 {
                    for v in &mut u {
                        *v /= nrm;
                    }
                    shape_dirs.push(u);
                }
            }
            let mut grad_pi = vec![0.0_f64; d];
            let mode_comps_ref = grad_ref.components();
            for (b_idx, (center, chol)) in basin_geom.iter().enumerate() {
                let mut basin_checked = 0_usize;
                for &shell_mult in &[1.0_f64, 2.0, 3.0] {
                    let r_shell = shell_mult * sqrt_d;
                    for unit in &shape_dirs {
                        if probe_guard.exhausted() {
                            return None;
                        }
                        let dir = crate::linalg::mul_lower(chol, d, unit);
                        let x: Vec<f64> = center
                            .iter()
                            .zip(dir)
                            .map(|(m, v)| m + r_shell * v)
                            .collect();
                        // Skip points owned by another basin (where mixture overlap bends grad).
                        if b_idx < mode_comps_ref.len() {
                            let self_lp = mode_comps_ref[b_idx].log_density(&x);
                            let owned_by_other = mode_comps_ref
                                .iter()
                                .enumerate()
                                .any(|(k, c)| k != b_idx && c.log_density(&x) + 3.0 > self_lp);
                            if owned_by_other {
                                continue;
                            }
                        }
                        let lp_pi = probe_guard.log_density_grad(&x, &mut grad_pi);
                        if probe_guard.exhausted() {
                            return None;
                        }
                        if !lp_pi.is_finite() || grad_pi.iter().any(|v| !v.is_finite()) {
                            return None;
                        }
                        let lt_g = crate::linalg::mul_lower_t(chol, d, &grad_pi);
                        let mut res_sq = 0.0_f64;
                        for j in 0..d {
                            let diff = lt_g[j] + r_shell * unit[j];
                            res_sq += diff * diff;
                        }
                        if !res_sq.is_finite() || (res_sq.sqrt() / r_shell) > 0.25 {
                            return None;
                        }
                        basin_checked += 1;
                    }
                }
                if basin_checked == 0 {
                    return None;
                }
            }

            // 2. Far-shell tail-dominance check on every basin: for high-`nu` (`nu = 30`) modes +
            // 5% defensive `nu = 3` component, the polynomial proposal strictly dominates faster-
            // than-polynomial targets in the far field (`lp_pi - lp_q <= mode_lw + 2.0`).
            let mode_lw = valid_with_nu
                .iter()
                .map(|(b, _)| b.mode_lp - proposal.log_density(&b.mode))
                .filter(|v| v.is_finite())
                .fold(f64::NEG_INFINITY, f64::max);
            if !mode_lw.is_finite() {
                return None;
            }
            for (center, chol) in &basin_geom {
                for (radius, unit) in &check_pts {
                    if probe_guard.exhausted() {
                        return None;
                    }
                    let dir = crate::linalg::mul_lower(chol, d, unit);
                    let x: Vec<f64> = center
                        .iter()
                        .zip(dir)
                        .map(|(m, v)| m + radius * v)
                        .collect();
                    let lp_pi = probe_guard.log_density(&x);
                    if probe_guard.exhausted() || lp_pi.is_nan() {
                        return None;
                    }
                    if lp_pi.is_finite() {
                        let lp_q = proposal.log_density(&x);
                        if !lp_q.is_finite() || (lp_pi - lp_q) > mode_lw + 2.0 {
                            return None;
                        }
                    }
                }
            }
        } else {
            let is_multimodal = grad_check_proposal.is_some();
            let mut inner_residuals: Vec<f64> = Vec::with_capacity(check_pts.len());
            let mut max_grad_residual = 0.0_f64;
            let mut valid_pts = 0_usize;
            let mut grad_pi = vec![0.0_f64; d];
            for (radius, unit) in &check_pts {
                if probe_guard.exhausted() {
                    return None;
                }
                let dir = crate::linalg::mul_lower(dom_comp_chol, d, unit);
                let x: Vec<f64> = dom_comp_center
                    .iter()
                    .zip(dir)
                    .map(|(m, v)| m + radius * v)
                    .collect();
                let lp_pi = probe_guard.log_density_grad(&x, &mut grad_pi);
                if probe_guard.exhausted() {
                    return None;
                }
                if !lp_pi.is_finite() || grad_pi.iter().any(|v| !v.is_finite()) {
                    return None;
                }
                let (lp_q, grad_q) = grad_ref.log_density_grad(&x);
                if !lp_q.is_finite() || grad_q.iter().any(|v| !v.is_finite()) {
                    continue;
                }
                let diff: Vec<f64> = grad_pi.iter().zip(&grad_q).map(|(a, b)| a - b).collect();
                let lt_diff = crate::linalg::mul_lower_t(dom_comp_chol, d, &diff);
                let lt_q = crate::linalg::mul_lower_t(dom_comp_chol, d, &grad_q);
                let num = simd::dot(&lt_diff, &lt_diff).sqrt();
                let den = simd::dot(&lt_q, &lt_q).sqrt();
                if !num.is_finite() || !den.is_finite() || den <= 1e-12 {
                    continue;
                }
                valid_pts += 1;
                let res = num / den;
                if is_multimodal && *radius <= r_far * 1.01 {
                    // On multimodal mixtures, individual inner-shell points can land near an
                    // inter-mode saddle where `||grad_q|| ~ 0`; gate the inner shell by its median
                    // residual while keeping the strict max gate on the true far shells (`4*r_far`,
                    // `16*r_far`).
                    inner_residuals.push(res);
                } else {
                    if res > max_grad_residual {
                        max_grad_residual = res;
                    }
                    if max_grad_residual > FROZEN_IMH_MAX_GRAD_RESIDUAL {
                        return None;
                    }
                }
            }
            if valid_pts < 4 {
                return None;
            }
            if is_multimodal && !inner_residuals.is_empty() {
                inner_residuals.sort_by(f64::total_cmp);
                let med = inner_residuals[inner_residuals.len() / 2];
                if !med.is_finite() || med > FROZEN_IMH_MAX_GRAD_RESIDUAL {
                    return None;
                }
            }
        }
    }

    probe_guard.flush();

    // 3. Held-out pilot gate (charged to warmup budget). Reserve warmup capacity so a declined
    //    pilot never starves fallback kernels under tight evaluation caps.
    if !forced
        && warm_stop != u64::MAX
        && warm_stop.saturating_sub(budget.used()) < (FROZEN_IMH_PILOT_DRAWS as u64 + 128)
    {
        return None;
    }
    let pilot_guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
    let mut pilot_rng = sampling::stream(seed, PhaseDomain::Pilot, 98, StreamTag::Proposal, 0);
    let mut lws = Vec::with_capacity(FROZEN_IMH_PILOT_DRAWS);
    let mut all_finite = true;
    for _ in 0..FROZEN_IMH_PILOT_DRAWS {
        let (x, lq) = proposal.sample_with_log_density(&mut pilot_rng);
        let lp = pilot_guard.log_density(&x);
        if !lp.is_finite() || !lq.is_finite() {
            all_finite = false;
            if pilot_guard.exhausted() {
                break;
            }
            continue;
        }
        lws.push(lp - lq);
    }
    if pilot_guard.exhausted() || lws.len() < 16 {
        return None;
    }
    if !forced && !all_finite {
        return None;
    }

    let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let log_mean_w = numenomics_core::special::log_sum_exp(&lws) - (lws.len() as f64).ln();
    let pilot_max_lw_excess = lw_max - log_mean_w;
    let pilot_max_w_ratio = pilot_max_lw_excess.exp();
    let raw_w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    let sum_w2: f64 = raw_w.iter().map(|w| w * w).sum::<f64>().max(1e-300);
    let pilot_rel_ess = (sum_w * sum_w / sum_w2) / (lws.len() as f64);
    let pilot_k_hat = if lws.len() >= 25 {
        numenomics_diag::psis::compute_hz_psis(
            &lws,
            numenomics_diag::psis::TiedWeightsPolicy::Undefined,
        )
        .k_hat
        .unwrap_or(f64::INFINITY)
    } else {
        0.0
    };

    // Deterministic O(n log n) empirical stationary IMH acceptance rate on the held-out pilot
    // draws (0 extra target evals, zero Monte Carlo jitter).
    let pilot_imh_accept = empirical_stationary_imh_accept(&lws);
    let emp_acc_milli = (pilot_imh_accept.clamp(0.0, 1.0) * 1000.0).floor() as u32;
    let imh_acc_admitted = numenomics_kernels::heavy_tail::imh_admit(
        emp_acc_milli,
        1000,
        FROZEN_IMH_MIN_PILOT_TRIALS,
        FROZEN_IMH_MIN_ACCEPT_MILLI,
        u32::from(pilot_guard.exhausted()),
    ) == 1;
    if !forced
        && (!imh_acc_admitted
            || pilot_rel_ess < FROZEN_IMH_MIN_REL_ESS
            || !pilot_max_w_ratio.is_finite()
            || pilot_max_w_ratio > FROZEN_IMH_MAX_PILOT_W_RATIO
            || (lws.len() >= 25
                && (!pilot_k_hat.is_finite() || pilot_k_hat > FROZEN_IMH_MAX_PILOT_KHAT)))
    {
        return None;
    }

    Some(FrozenImhPlan {
        proposal,
        rescue_chols,
        rescue_weights,
        fallback_center,
        nu_hat,
        nu_cons: min_nu_cons,
        pilot_rel_ess,
        pilot_imh_accept,
        pilot_max_lw_excess,
        pilot_k_hat,
    })
}

/// Per-chain output for [`run_frozen_student_imh`].
struct ImhChainRun {
    draws: Vec<Vec<f64>>,
    prop_lws: Vec<f64>,
    imh_acc: usize,
    imh_try: usize,
    rw_acc: usize,
    rw_try: usize,
    init_failed: bool,
}

/// Frozen pilot-calibrated thinning stride for [`CascadeKernel::FrozenStudentImh`]
/// (`CrossFitBridgeAndImhThin.lean`: `markov_pow_invariant`, `imh_thinned_iat_le_two`,
/// `imh_thinned_iat_le_five_fourths`).
///
/// Computed strictly from held-out Round-1 pilot diagnostics (`pilot_imh_accept`,
/// `pilot_rel_ess`, `pilot_max_lw_excess`) BEFORE production sampling starts, preserving
/// exact `pi`-invariance.
#[allow(clippy::cast_precision_loss)]
fn frozen_imh_thinning_stride(
    pilot_imh_accept: f64,
    pilot_rel_ess: f64,
    pilot_max_lw_excess: f64,
    n_draws: usize,
    per_chain_evals: u64,
) -> usize {
    let acc = pilot_imh_accept.clamp(0.01, 1.0);
    let rho_avg = (1.0 - acc).clamp(0.0, 0.99);
    // Bulk mixing (`imh_thinned_iat_le_five_fourths`): keep `thin = 1` when `rho_avg <= 1/9`,
    // otherwise choose `k` with `rho_avg^k <= 1/32` (`<= 1/9`, giving `IAT <= 33/31 <= 5/4`
    // and near-i.i.d. `ESS >= 0.94 * N`).
    let thin_from_acc = if rho_avg <= 1.0 / 9.0 {
        1_usize
    } else {
        ((1.0_f64 / 32.0_f64).ln() / rho_avg.ln()).ceil().max(1.0) as usize
    };
    // Tail persistence (`imh_thinned_iat_le_two`): Mengersen-Tweedie spectral rate
    // `rho_tail = 1 - 1/M` where `M = exp(pilot_max_lw_excess)`; target `rho_tail^k <= 1/3`
    // => tail `IAT <= 2`.
    let thin_from_tail = if pilot_max_lw_excess.is_finite() && pilot_max_lw_excess > 0.0 {
        let inv_m = (-pilot_max_lw_excess).exp().clamp(0.05, 1.0);
        let rho_tail = (1.0 - inv_m).clamp(0.0, 0.95);
        if rho_tail <= 1.0 / 3.0 {
            1_usize
        } else {
            ((1.0_f64 / 3.0_f64).ln() / rho_tail.ln()).ceil().max(1.0) as usize
        }
    } else {
        1_usize
    };
    let thin_from_ess = if pilot_rel_ess.is_finite() && pilot_rel_ess > 0.0 && pilot_rel_ess < 0.85
    {
        (1.0 / pilot_rel_ess).ceil().max(1.0) as usize
    } else {
        1_usize
    };
    let desired = thin_from_acc
        .max(thin_from_tail)
        .max(thin_from_ess)
        .clamp(1, 8);
    if per_chain_evals == u64::MAX {
        desired
    } else {
        let usable = per_chain_evals.saturating_sub(32);
        let max_affordable = (usable / (n_draws.max(1) as u64)).max(1) as usize;
        desired.min(max_affordable).max(1)
    }
}

/// Production [`CascadeKernel::FrozenStudentImh`] sampler: cached IMH transitions (1 `log_density`
/// eval and 0 gradients per step, with frozen pilot-calibrated thinning) interleaved with a
/// strictly state-independent fixed-schedule mixture-of-basins symmetric RWMH rescue step every
/// `FROZEN_IMH_RESCUE_STRIDE` internal steps. Returns `None` if any chain fails to find a finite
/// initial point so the caller can fall back cleanly to `MultiChartBridge` / `AdaptiveWalnuts`.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn run_frozen_student_imh<T: Target + Sync>(
    target: &T,
    plan: &FrozenImhPlan,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    diag: &mut CascadeDiagnostics,
) -> Option<(Vec<Vec<Vec<f64>>>, Option<Vec<f64>>, Option<String>)> {
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let warmup_evals_end = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let warmup_secs = clock.elapsed();
    let cap = budget.cap();
    let per_chain_evals = if cap == u64::MAX {
        u64::MAX
    } else {
        budget.remaining() / (c as u64)
    };
    let thin = frozen_imh_thinning_stride(
        plan.pilot_imh_accept,
        plan.pilot_rel_ess,
        plan.pilot_max_lw_excess,
        n,
        per_chain_evals,
    );
    let target_burnin = 16_usize.saturating_mul(thin).min(128);
    let burnin_steps = if per_chain_evals == u64::MAX {
        target_burnin
    } else {
        let avail_for_burnin = per_chain_evals
            .saturating_sub(16)
            .saturating_sub((n as u64).saturating_mul(thin as u64));
        let min_burnin = 16_usize.min((per_chain_evals.saturating_sub(3) / 2) as usize);
        target_burnin.min(avail_for_burnin as usize).max(min_burnin)
    };
    let run_one_chain = |c_idx: usize| -> ImhChainRun {
        let guard = LocalBudgetGuard::new(target, budget, cap, per_chain_evals, deadline);
        let mut local_eval = target.spawn_local_eval();
        let mut eval_lp = |pt: &[f64]| -> f64 {
            if !guard.take() {
                return f64::NEG_INFINITY;
            }
            if let Some(ev) = local_eval.as_deref_mut() {
                ev.log_density(pt)
            } else {
                target.log_density(pt)
            }
        };
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            c_idx as u64,
            StreamTag::Proposal,
            0,
        );
        let mut chain_evals = 0_u64;
        let chain_done = |used: u64| guard.exhausted() || used >= per_chain_evals;

        // Initialize chain state `(x, lp_cur, lq_cur)` with reusable per-chain scratch buffers
        // (zero inner-loop heap allocations for proposals and RWMH rescue moves).
        let mut x = plan.fallback_center.clone();
        let mut x_prop = vec![0.0_f64; d];
        let mut z_buf = vec![0.0_f64; d];
        let mut delta_buf = vec![0.0_f64; d];
        let mut lp_cur = f64::NEG_INFINITY;
        let mut lq_cur = f64::NEG_INFINITY;
        for _ in 0..16 {
            if chain_done(chain_evals) {
                break;
            }
            let lq = plan
                .proposal
                .sample_with_log_density_into(&mut rng, &mut x_prop);
            let lp = eval_lp(&x_prop);
            chain_evals += 1;
            if lp.is_finite() && lq.is_finite() {
                core::mem::swap(&mut x, &mut x_prop);
                lp_cur = lp;
                lq_cur = lq;
                break;
            }
        }
        if !lp_cur.is_finite() && !chain_done(chain_evals) {
            lp_cur = eval_lp(&x);
            chain_evals += 1;
            lq_cur = plan.proposal.log_density(&x);
        }
        if !lp_cur.is_finite() || !lq_cur.is_finite() || guard.exhausted() {
            return ImhChainRun {
                draws: Vec::new(),
                prop_lws: Vec::new(),
                imh_acc: 0,
                imh_try: 0,
                rw_acc: 0,
                rw_try: 0,
                init_failed: true,
            };
        }

        // Tiny burn-in so chains start well into the stationary regime.
        for _ in 0..burnin_steps {
            if chain_done(chain_evals) {
                break;
            }
            let lq_prop = plan
                .proposal
                .sample_with_log_density_into(&mut rng, &mut x_prop);
            let lp_prop = eval_lp(&x_prop);
            chain_evals += 1;
            if !lp_prop.is_finite() || !lq_prop.is_finite() {
                continue;
            }
            let log_alpha = (lp_prop - lq_prop) - (lp_cur - lq_cur);
            if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                core::mem::swap(&mut x, &mut x_prop);
                lp_cur = lp_prop;
                lq_cur = lq_prop;
            }
        }

        let mut draws = Vec::with_capacity(n);
        let mut prop_lws = Vec::with_capacity(n.saturating_mul(thin));
        let (mut imh_acc, mut imh_try) = (0_usize, 0_usize);
        let (mut rw_acc, mut rw_try) = (0_usize, 0_usize);
        'draw_loop: for draw_idx in 0..n {
            for sub in 0..thin {
                if chain_done(chain_evals) {
                    break 'draw_loop;
                }
                // Run the strictly state-independent periodic RWMH rescue step on `sub == 0`
                // every `FROZEN_IMH_RESCUE_STRIDE` draws so when `thin >= 2` it is always
                // followed by `thin - 1` global IMH transitions before recording `draws`.
                if sub == 0
                    && numenomics_kernels::heavy_tail::rescue_due(
                        (draw_idx + 1) as u32,
                        FROZEN_IMH_RESCUE_STRIDE as u32,
                    ) == 1
                {
                    // Strictly state-independent mixture-of-basins symmetric RWMH rescue step
                    // (pi-invariant, 1 log_density eval, 0 gradients).
                    rw_try += 1;
                    let rescue_idx = if plan.rescue_chols.len() <= 1 {
                        0
                    } else {
                        let u = rng.uniform_f64();
                        let mut cdf = 0.0_f64;
                        let mut chosen = plan.rescue_chols.len() - 1;
                        for (k, &w) in plan.rescue_weights.iter().enumerate() {
                            cdf += w;
                            if u < cdf {
                                chosen = k;
                                break;
                            }
                        }
                        chosen
                    };
                    rng.fill_normal_f64(&mut z_buf);
                    crate::linalg::mul_lower_into(
                        &plan.rescue_chols[rescue_idx],
                        d,
                        &z_buf,
                        &mut delta_buf,
                    );
                    for i in 0..d {
                        x_prop[i] = x[i] + delta_buf[i];
                    }
                    let lp_prop = eval_lp(&x_prop);
                    chain_evals += 1;
                    if guard.exhausted() {
                        break 'draw_loop;
                    }
                    if lp_prop.is_finite() {
                        let log_alpha = lp_prop - lp_cur;
                        if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                            let lq_prop = plan.proposal.log_density(&x_prop);
                            if lq_prop.is_finite() {
                                core::mem::swap(&mut x, &mut x_prop);
                                lp_cur = lp_prop;
                                lq_cur = lq_prop;
                                rw_acc += 1;
                            }
                        }
                    }
                } else {
                    // Cached Student-t IMH transition (1 log_density eval, 0 gradients).
                    imh_try += 1;
                    let lq_prop = plan
                        .proposal
                        .sample_with_log_density_into(&mut rng, &mut x_prop);
                    let lp_prop = eval_lp(&x_prop);
                    chain_evals += 1;
                    if guard.exhausted() {
                        break 'draw_loop;
                    }
                    if lp_prop.is_finite() && lq_prop.is_finite() {
                        let lw_prop = lp_prop - lq_prop;
                        prop_lws.push(lw_prop);
                        let log_alpha = lw_prop - (lp_cur - lq_cur);
                        if log_alpha >= 0.0 || rng.uniform_f64().ln() < log_alpha {
                            core::mem::swap(&mut x, &mut x_prop);
                            lp_cur = lp_prop;
                            lq_cur = lq_prop;
                            imh_acc += 1;
                        }
                    }
                }
            }
            draws.push(x.clone());
        }
        ImhChainRun {
            draws,
            prop_lws,
            imh_acc,
            imh_try,
            rw_acc,
            rw_try,
            init_failed: false,
        }
    };
    let chain_results = if cfg.parallel_chains {
        par_map(c, run_one_chain)
    } else {
        (0..c).map(run_one_chain).collect()
    };

    if chain_results.iter().any(|r| r.init_failed) {
        diag.notes.push(
            "FrozenStudentImh: chain failed to find a finite initial point; falling back"
                .to_owned(),
        );
        return None;
    }

    let min_draws = chain_results
        .iter()
        .map(|r| r.draws.len())
        .min()
        .unwrap_or(0);

    // Zero-cost diagnostic Pareto-k_hat over all independent IMH proposals (strictly diagnostic;
    // never rejects post-production, avoiding selection bias and short-run PSIS floor rejections).
    let prop_lws: Vec<f64> = chain_results
        .iter()
        .flat_map(|r| r.prop_lws.iter().copied())
        .collect();
    let prod_k_hat = if prop_lws.len() >= 25 {
        numenomics_diag::psis::compute_hz_psis(
            &prop_lws,
            numenomics_diag::psis::TiedWeightsPolicy::Undefined,
        )
        .k_hat
        .unwrap_or(f64::NAN)
    } else {
        f64::NAN
    };

    let total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let total_secs = clock.elapsed();

    diag.kernel = Some(CascadeKernel::FrozenStudentImh);
    diag.thin = thin;
    diag.step_size = 2.38 / (d as f64).sqrt();
    diag.warmup_evals = warmup_evals_end;
    diag.kernel_warmup_evals = warmup_evals_end.saturating_sub(diag.scout_evals);
    diag.sampling_evals = total_evals.saturating_sub(warmup_evals_end);
    diag.total_evals = total_evals;
    diag.warmup_seconds = warmup_secs;
    diag.kernel_warmup_seconds = warmup_secs;
    diag.sampling_seconds = (total_secs - warmup_secs).max(0.0);
    diag.total_seconds = total_secs;

    let tot_imh_acc: usize = chain_results.iter().map(|r| r.imh_acc).sum();
    let tot_imh_try: usize = chain_results.iter().map(|r| r.imh_try).sum();
    let tot_rw_acc: usize = chain_results.iter().map(|r| r.rw_acc).sum();
    let tot_rw_try: usize = chain_results.iter().map(|r| r.rw_try).sum();
    let prod_imh_acc = if tot_imh_try > 0 {
        tot_imh_acc as f64 / tot_imh_try as f64
    } else {
        0.0
    };
    let prod_rw_acc = if tot_rw_try > 0 {
        tot_rw_acc as f64 / tot_rw_try as f64
    } else {
        0.0
    };
    diag.notes.push(format!(
        "FrozenStudentImh: nu_hat={:.2}, nu_cons={:.2}, pilot_ess={:.2}, pilot_acc={:.2}, \
         pilot_k_hat={:.2}, max_lw_excess={:.2}, prod_imh_acc={:.3}, prod_rw_acc={:.3}, \
         prod_k_hat={:.2}",
        plan.nu_hat,
        plan.nu_cons,
        plan.pilot_rel_ess,
        plan.pilot_imh_accept,
        plan.pilot_k_hat,
        plan.pilot_max_lw_excess,
        prod_imh_acc,
        prod_rw_acc,
        prod_k_hat
    ));

    if min_draws < 2 {
        diag.n_chains = 0;
        diag.draws_per_chain = 0;
        return Some((
            Vec::new(),
            None,
            Some("FrozenStudentImh: budget exhausted before 2 draws per chain completed".into()),
        ));
    }

    let chains: Vec<Vec<Vec<f64>>> = chain_results
        .into_iter()
        .map(|mut r| {
            r.draws.truncate(min_draws);
            r.draws
        })
        .collect();
    diag.n_chains = chains.len();
    diag.draws_per_chain = min_draws;
    Some((chains, None, None))
}

/// Opt-out kill switch for Stage-0 exact `GaussianMarginal` collapse in Cascade
/// (`NUMENOMICS_CASCADE_STAGE0_COLLAPSE=0` or legacy `NUMENOMICS_V06_STAGE0_COLLAPSE=0` disables it).
fn stage0_gaussian_collapse_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        for var in [
            "NUMENOMICS_CASCADE_STAGE0_COLLAPSE",
            "NUMENOMICS_V06_STAGE0_COLLAPSE",
        ] {
            if let Ok(v) = std::env::var(var) {
                let trimmed = v.trim();
                if trimmed == "0"
                    || trimmed.eq_ignore_ascii_case("false")
                    || trimmed.eq_ignore_ascii_case("off")
                {
                    return false;
                }
            }
        }
    }
    true
}

fn sv_transport_env_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("NUMENOMICS_CASCADE_SV_TRANSPORT") {
            let trimmed = v.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return false;
            }
        }
    }
    true
}

fn bym2_transport_env_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(v) = std::env::var("NUMENOMICS_CASCADE_BYM2_TRANSPORT") {
            let trimmed = v.trim();
            if trimmed == "0"
                || trimmed.eq_ignore_ascii_case("false")
                || trimmed.eq_ignore_ascii_case("off")
            {
                return false;
            }
        }
    }
    true
}

thread_local! {
    static STAGE0_DENSITY_SCRATCH: std::cell::RefCell<numenomics_ir::DensityScratch> =
        std::cell::RefCell::new(numenomics_ir::DensityScratch::default());
}

#[inline]
fn with_stage0_density_scratch<R>(f: impl FnOnce(&mut numenomics_ir::DensityScratch) -> R) -> R {
    STAGE0_DENSITY_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            return f(&mut sc);
        }
        let mut fallback = numenomics_ir::DensityScratch::default();
        f(&mut fallback)
    })
}

/// Zero-overhead [`Target`] adapter over the reduced marginal [`FactorGraph`] produced by
/// Stage-0 exact `GaussianMarginal` elimination.
struct Stage0ReducedTarget<'a> {
    graph: &'a FactorGraph,
    compiled_non_gm: Option<(numenomics_ir::CompiledDensity, Vec<usize>)>,
}

impl<'a> Stage0ReducedTarget<'a> {
    fn new(graph: &'a FactorGraph) -> Self {
        let gm_indices: Vec<usize> = graph
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
            .collect();
        let compiled_non_gm = numenomics_ir::CompiledDensity::compile_non_gaussian_marginals(graph)
            .ok()
            .map(|cd| (cd, gm_indices));
        Self {
            graph,
            compiled_non_gm,
        }
    }
}

impl Target for Stage0ReducedTarget<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.graph.dim()
    }

    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        if let Some((cd, gm_indices)) = &self.compiled_non_gm {
            let fast = with_stage0_density_scratch(|sc| {
                cd.eval_log_density_with_gaussian_marginals(self.graph, gm_indices, x, sc)
            });
            if let Some(lp) = fast {
                return lp;
            }
        }
        self.graph.eval_log_density(x).unwrap_or(f64::NEG_INFINITY)
    }

    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some((cd, gm_indices)) = &self.compiled_non_gm {
            let fast = with_stage0_density_scratch(|sc| {
                cd.eval_log_density_grad_with_gaussian_marginals(
                    self.graph, gm_indices, x, grad, sc,
                )
            });
            if let Some(lp) = fast {
                return lp;
            }
        }
        match self.graph.eval_log_density_grad(x, grad) {
            Ok(lp) if lp.is_finite() => lp,
            _ => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        }
    }

    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        if self.graph.has_opaque() {
            NormalizationProvenance::Unknown
        } else {
            NormalizationProvenance::Exact
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.graph.coord_names()
    }
}

struct Stage0SlotSource<'a> {
    slots: &'a [f64],
}

impl SlotSource<f64> for Stage0SlotSource<'_> {
    #[inline]
    fn slot(&self, s: usize) -> f64 {
        self.slots[s]
    }
    #[inline]
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Exact conditional back-sampling through `plan` using the graph's immutable precompiled
/// `GaussianMarginal` fast samplers (`SpectralTwoGroup` `O(d^2)`, `BlockArrowhead`
/// `O(J b^3 + H^3)`, `HoistedMultiGroup`), preserving retained unconstrained coordinates
/// bit-for-bit directly (no `constrain -> unconstrain` round-trip).
fn back_sample_stage0_draw(
    plan: &CompiledModelPlan,
    theta: &[f64],
    rng: &mut Substream,
) -> Option<Vec<f64>> {
    let mut th = theta.to_vec();
    for (k, pass) in plan.passes.iter().enumerate().rev() {
        let g_out = &plan.graphs[k + 1];
        let g_in = &plan.graphs[k];
        if g_out.n_discrete() != 0 || g_in.n_discrete() != 0 {
            let (full, _) = plan.back_sampler().sample(theta, &[], rng).ok()?;
            return Some(full);
        }
        let (slots_out, _) = g_out.constrain_generic::<f64>(&th, &[]).ok()?;
        let mut slots_in = vec![0.0; g_in.n_slots()];
        for &(o, i) in &pass.slot_map {
            slots_in[i] = slots_out[o];
        }
        let src = Stage0SlotSource { slots: &slots_out };
        for r in &pass.restorers {
            match r {
                Restorer::Gaussian { factor, in_slots } => {
                    let w = g_out.sample_gaussian_conditional(*factor, &src, rng).ok()?;
                    for (k2, &s) in in_slots.iter().enumerate() {
                        slots_in[s] = w[k2];
                    }
                }
                Restorer::Substitution { in_slot, expr } => {
                    slots_in[*in_slot] = expr.eval_f64(&|s| slots_out[s]);
                }
                Restorer::Discrete { .. } | Restorer::Ordinal { .. } => {
                    let (full, _) = plan.back_sampler().sample(theta, &[], rng).ok()?;
                    return Some(full);
                }
            }
        }
        th = planner::restore_pass_unconstrained(pass, g_out, g_in, &th, &slots_in).ok()?;
    }
    Some(th)
}

/// Verify the exact Bayes-rule Gaussian marginalization identity at reduced point `r`:
/// `log p_full(r, w_mean(r)) == log p_red(r) + log p_cond(w_mean(r) | r)`.
#[allow(clippy::cast_precision_loss)]
fn verify_stage0_bayes_identity(
    plan: &CompiledModelPlan,
    mg_graph: &FactorGraph,
    r: &[f64],
    lp_red: f64,
) -> bool {
    let mut th = r.to_vec();
    let mut cond_log_p = 0.0_f64;
    for (k, pass) in plan.passes.iter().enumerate().rev() {
        let g_out = &plan.graphs[k + 1];
        let g_in = &plan.graphs[k];
        let Ok((slots_out, _)) = g_out.constrain_generic::<f64>(&th, &[]) else {
            return false;
        };
        let mut slots_in = vec![0.0; g_in.n_slots()];
        for &(o, i) in &pass.slot_map {
            slots_in[i] = slots_out[o];
        }
        let src = Stage0SlotSource { slots: &slots_out };
        for restorer in &pass.restorers {
            match restorer {
                Restorer::Gaussian { factor, in_slots } => {
                    let FactorKind::GaussianMarginal(spec) = &g_out.factors()[*factor].kind else {
                        return false;
                    };
                    let Ok((mean, l)) = planner::gaussian::conditional(spec, &src) else {
                        return false;
                    };
                    let d_b = spec.dim;
                    let mut log_det_l = 0.0;
                    for i in 0..d_b {
                        let lii = l[i * d_b + i];
                        if !(lii > 0.0) || !lii.is_finite() {
                            return false;
                        }
                        log_det_l += lii.ln();
                    }
                    cond_log_p += log_det_l - (d_b as f64) * numenomics_core::special::HALF_LN_2PI;
                    for (k2, &s) in in_slots.iter().enumerate() {
                        slots_in[s] = mean[k2];
                    }
                }
                Restorer::Substitution { in_slot, expr } => {
                    slots_in[*in_slot] = expr.eval_f64(&|s| slots_out[s]);
                }
                Restorer::Discrete { .. } | Restorer::Ordinal { .. } => return false,
            }
        }
        let Ok(next_th) = planner::restore_pass_unconstrained(pass, g_out, g_in, &th, &slots_in)
        else {
            return false;
        };
        th = next_th;
    }
    let Ok(lp_full) = mg_graph.eval_log_density(&th) else {
        return false;
    };
    let expected_full = lp_red + cond_log_p;
    lp_full.is_finite()
        && expected_full.is_finite()
        && (lp_full - expected_full).abs() <= 1e-5 * (1.0 + lp_full.abs().max(expected_full.abs()))
}

/// Outcome of a Stage-0 exact `GaussianMarginal` collapse attempt, accounting for every
/// evaluation spent and any deadline expiration on all exit paths.
enum Stage0Outcome {
    /// Stage-0 succeeded and returned full-space draws (`out.diagnostics.total_evals` already
    /// includes all Stage-0 setup probes and reduced-core evaluations).
    Completed(Box<CascadeOutput>),
    /// Stage-0 declined or aborted; caller MUST deduct `spent_evals` from the remaining budget
    /// (and abstain immediately if `deadline_expired` is true or the finite budget is exhausted).
    Declined {
        spent_evals: u64,
        notes: Vec<String>,
        deadline_expired: bool,
    },
}

/// Attempt Stage-0 exact `GaussianMarginal` collapse strictly after `CompiledTarget::certify`.
///
/// Enforces direct provenance (`mg.compiled_density_from_graph(peeled_compiled)`), multi-point
/// value + gradient parity with an absolute offset-subtracted error budget, Bayes-rule
/// reduced+conditional verification, strict `EvalBudget` accounting across setup probes and
/// reduced core, deadline enforcement before planning/core and during back-sampling, and
/// bit-exact preservation of retained unconstrained coordinates.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn try_run_stage0_gaussian_collapse(
    compiled: &CompiledTarget<'_>,
    mg: &ModelGraph,
    cfg: &CascadeConfig,
    clock: Stopwatch,
    peeled_compiled: bool,
) -> Stage0Outcome {
    let decline =
        |spent_evals: u64, note: String, deadline_expired: bool| Stage0Outcome::Declined {
            spent_evals,
            notes: vec![note],
            deadline_expired,
        };

    if !stage0_gaussian_collapse_enabled() {
        return decline(
            0,
            "Stage-0 declined: disabled by NUMENOMICS_CASCADE_STAGE0_COLLAPSE / NUMENOMICS_V06_STAGE0_COLLAPSE"
                .to_owned(),
            false,
        );
    }
    if !cfg.enable_whitebox_schur {
        return decline(
            0,
            "Stage-0 declined: enable_whitebox_schur is false".to_owned(),
            false,
        );
    }
    if let Some(kernel) = cfg.force_kernel
        && kernel != CascadeKernel::SqueezeRejection1D
    {
        return decline(
            0,
            format!("Stage-0 declined: force_kernel {kernel:?} is set"),
            false,
        );
    }
    let full_dim = mg.dim;
    if full_dim < 5 {
        return decline(0, format!("Stage-0 declined: dim={full_dim} < 5"), false);
    }
    if mg.graph.dim() != full_dim {
        return decline(
            0,
            format!(
                "Stage-0 declined: graph dim {} != model dim {full_dim}",
                mg.graph.dim()
            ),
            false,
        );
    }
    if mg.graph.has_opaque() {
        let mut n_opaque = 0usize;
        let mut first_opaque = "";
        for f in mg.graph.factors() {
            match &f.kind {
                FactorKind::OpaqueLeaf(spec) => {
                    if n_opaque == 0 {
                        first_opaque = &spec.name;
                    }
                    n_opaque += 1;
                }
                FactorKind::CompiledOpaque(spec) => {
                    if n_opaque == 0 {
                        first_opaque = &spec.name;
                    }
                    n_opaque += 1;
                }
                _ => {}
            }
        }
        return decline(
            0,
            format!(
                "Stage-0 declined: graph has {n_opaque} opaque factor(s) (lift_level={:?}, first={first_opaque:?})",
                mg.lift_level
            ),
            false,
        );
    }
    if mg.graph.factors().is_empty() {
        return decline(
            0,
            "Stage-0 declined: graph has no factors".to_owned(),
            false,
        );
    }
    if mg.graph.n_discrete() != 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: graph has {} discrete coordinate(s)",
                mg.graph.n_discrete()
            ),
            false,
        );
    }
    // Bind graph coordinates to the certified compiled target's coordinate frame.
    let peel_for_unmap = if mg.requires_affine_peel || mg.affine_peel.is_some() {
        if !peeled_compiled {
            return decline(
                0,
                "Stage-0 declined: model requires affine peel but compiled density is unpeeled"
                    .to_owned(),
                false,
            );
        }
        mg.affine_peel.as_ref()
    } else {
        None
    };

    // Provenance gate: Stage-0 collapses `mg.graph`, while the release audit verifies `compiled`
    // against the oracle. Decline unless `compiled` was compiled directly from `mg.graph`
    // (never collapse a structural graph that may diverge from a separately supplied source density).
    if !mg.compiled_density_from_graph(peeled_compiled) {
        return decline(
            0,
            "Stage-0 declined: compiled density was not built directly from ModelGraph::graph"
                .to_owned(),
            false,
        );
    }

    let deadline = clock.deadline(cfg.max_seconds);
    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            0,
            "Stage-0 skipped: wall-clock deadline expired before planning".to_owned(),
            true,
        );
    }

    // Compile Stage-0 Gaussian pass only. Keep `hoist_sufficient_statistics: false` so
    // `hoist_pass` does not split repeated-cell Normal factors into hundreds of leftover `#ss`
    // Expression factors; `gaussian.rs`'s pre-hoisted fast paths already hoist all `Normal`
    // and `LinearGaussian` sufficient statistics directly into O(1) per-group constants.
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = match planner::compile(&mg.graph, &pcfg) {
        Ok(plan) => plan,
        Err(err) => {
            return decline(
                0,
                format!("Stage-0 declined: planner::compile failed: {err}"),
                false,
            );
        }
    };
    let red = plan.reduced();
    let red_dim = red.dim();
    let elim_dim = full_dim.saturating_sub(red_dim);
    if red_dim == 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: reduced dim is 0 (dim={full_dim}->0, elim={elim_dim}; fully Gaussian)"
            ),
            false,
        );
    }
    if elim_dim < 4 {
        return decline(
            0,
            format!("Stage-0 declined: eliminated dim {elim_dim} < 4 (dim={full_dim}->{red_dim})"),
            false,
        );
    }
    if red.n_discrete() != 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: reduced graph has {} discrete coordinate(s) (dim={full_dim}->{red_dim})",
                red.n_discrete()
            ),
            false,
        );
    }

    // Require at least one GaussianMarginal block. Confirm every eliminated GaussianMarginal
    // uses a pre-hoisted fast path BEFORE falling back to iterative Stage-0 WALNUTS (prevents
    // naive-collapse wall-clock regressions); 1D collapsed-core exact squeeze rejection only
    // invokes conditional back-sampling once per accepted draw and does not need a tight-loop
    // NUTS fast path.
    let mut n_gauss_blocks = 0usize;
    let mut fast_path_tags: Vec<&'static str> = Vec::new();
    let mut unhoisted_block: Option<(usize, usize)> = None;
    for f in red.factors() {
        if let FactorKind::GaussianMarginal(spec) = &f.kind {
            n_gauss_blocks += 1;
            if let Some(kind) = planner::gaussian::fast_path_kind(spec) {
                if !fast_path_tags.contains(&kind) {
                    fast_path_tags.push(kind);
                }
            } else if unhoisted_block.is_none() {
                unhoisted_block = Some((n_gauss_blocks, spec.dim));
            }
        }
    }
    if n_gauss_blocks == 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: planner emitted 0 GaussianMarginal blocks (dim={full_dim}->{red_dim}, elim={elim_dim})"
            ),
            false,
        );
    }
    let stage0_collapsed_core = if red_dim == 1 || red_dim == 2 {
        squeeze_rejection::extract_collapsed_core_from_factor_graph(&mg.graph, red)
    } else {
        None
    };
    if stage0_collapsed_core.is_none()
        && let Some((blk_num, blk_dim)) = unhoisted_block
    {
        return decline(
            0,
            format!(
                "Stage-0 declined: GaussianMarginal block #{blk_num} (dim={full_dim}->{red_dim}, elim={elim_dim}, block_dim={blk_dim}) has no pre-hoisted fast path"
            ),
            false,
        );
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            0,
            "Stage-0 skipped: wall-clock deadline expired after planning".to_owned(),
            true,
        );
    }

    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let budget = EvalBudget::new(cap);

    // Soundness check 1 (metered against `budget`, 0 oracle evals): verify `mg.graph` agrees
    // with the already-certified `compiled` target in BOTH log-density (absolute offset-subtracted
    // error budget, never scaled by `|offset|`) AND gradient at 4 deterministic probe points.
    let mut probe_rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 0x5330);
    let probe_scales = [0.0_f64, 0.25, 0.75, 1.25];
    let mut lp_g0 = 0.0_f64;
    let mut lp_c0 = 0.0_f64;
    let mut oracle_diff_min = f64::INFINITY;
    let mut oracle_diff_max = f64::NEG_INFINITY;
    let mut grad_g = vec![0.0; full_dim];
    let mut grad_c = vec![0.0; full_dim];
    for (pi, &scale) in probe_scales.iter().enumerate() {
        if deadline.is_some_and(|dl| dl.passed()) {
            return decline(
                budget.used(),
                "Stage-0 declined: deadline expired during parity probes".to_owned(),
                true,
            );
        }
        // Charge 2 evaluations (one on `mg.graph`, one on `compiled`).
        if budget.remaining() < 2 {
            return decline(
                budget.used(),
                "Stage-0 declined: evaluation budget exhausted during parity probes".to_owned(),
                false,
            );
        }
        budget.add(2);
        let x: Vec<f64> = if scale == 0.0 {
            vec![0.0; full_dim]
        } else {
            (0..full_dim)
                .map(|_| scale * probe_rng.normal_f64())
                .collect()
        };
        let Ok(lp_g) = mg.graph.eval_log_density_grad(&x, &mut grad_g) else {
            return decline(
                budget.used(),
                "Stage-0 declined: ModelGraph::graph evaluation failed".to_owned(),
                false,
            );
        };
        let lp_c = compiled.log_density_grad(&x, &mut grad_c);
        if !lp_g.is_finite()
            || !lp_c.is_finite()
            || !simd::all_finite(&grad_g)
            || !simd::all_finite(&grad_c)
        {
            return decline(
                budget.used(),
                "Stage-0 declined: non-finite density or gradient at parity probe".to_owned(),
                false,
            );
        }
        let mut max_grad_diff = 0.0_f64;
        let mut max_grad_norm = 0.0_f64;
        for (&gg, &gc) in grad_g.iter().zip(&grad_c) {
            max_grad_diff = max_grad_diff.max((gg - gc).abs());
            max_grad_norm = max_grad_norm.max(gc.abs());
        }
        if max_grad_diff > 1e-6 * (1.0 + max_grad_norm) {
            return decline(
                budget.used(),
                format!(
                    "Stage-0 declined: ModelGraph::graph gradient mismatch {max_grad_diff:.3e}"
                ),
                false,
            );
        }
        let probe_diff = lp_c - lp_g;
        oracle_diff_min = oracle_diff_min.min(probe_diff);
        oracle_diff_max = oracle_diff_max.max(probe_diff);
        if pi == 0 {
            lp_g0 = lp_g;
            lp_c0 = lp_c;
        } else {
            // Absolute offset-subtracted discrepancy (never scaled by `|lp_g0 - lp_c0|`).
            let val_diff = ((lp_g - lp_g0) - (lp_c - lp_c0)).abs();
            if val_diff > 1e-5 {
                return decline(
                    budget.used(),
                    format!(
                        "Stage-0 declined: ModelGraph::graph offset-subtracted log-density mismatch {val_diff:.3e}"
                    ),
                    false,
                );
            }
        }
    }

    // Soundness check 2 (also warms the immutable `FactorGraph` fast-path cache once before
    // parallel chains): verify `plan.reduced()` evaluates cleanly AND satisfies the exact
    // Bayes-rule marginal + conditional identity against `mg.graph` at 2 probe points.
    let r0 = vec![0.0; red_dim];
    let r1: Vec<f64> = (0..red_dim)
        .map(|_| 0.25 * probe_rng.normal_f64())
        .collect();
    let mut r_grad = vec![0.0; red_dim];
    for r in [&r0, &r1] {
        if deadline.is_some_and(|dl| dl.passed()) {
            return decline(
                budget.used(),
                "Stage-0 declined: deadline expired during reduced probes".to_owned(),
                true,
            );
        }
        // Charge 2 evaluations (reduced graph grad + full graph Bayes check).
        if budget.remaining() < 2 {
            return decline(
                budget.used(),
                "Stage-0 declined: evaluation budget exhausted during reduced probes".to_owned(),
                false,
            );
        }
        budget.add(2);
        let Ok(lp) = red.eval_log_density_grad(r, &mut r_grad) else {
            return decline(
                budget.used(),
                "Stage-0 declined: reduced graph evaluation failed".to_owned(),
                false,
            );
        };
        if !lp.is_finite() || !simd::all_finite(&r_grad) {
            return decline(
                budget.used(),
                "Stage-0 declined: non-finite reduced density or gradient".to_owned(),
                false,
            );
        }
        if !verify_stage0_bayes_identity(&plan, &mg.graph, r, lp) {
            return decline(
                budget.used(),
                "Stage-0 declined: reduced marginal + conditional density failed Bayes check"
                    .to_owned(),
                false,
            );
        }
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            budget.used(),
            "Stage-0 declined: deadline expired before reduced sampling".to_owned(),
            true,
        );
    }
    if cap != u64::MAX && budget.remaining() == 0 {
        return decline(
            budget.used(),
            "Stage-0 declined: evaluation budget exhausted before reduced sampling".to_owned(),
            false,
        );
    }

    let n_req = cfg.draws_per_chain.max(2);
    let mut diag = CascadeDiagnostics {
        cascade_version: "0.8.0".to_owned(),
        output_contract: cfg.output_contract,
        dim: full_dim,
        whitebox_active: true,
        whitebox_source_ppl: Some(mg.source_ppl.clone()),
        whitebox_lift_level: Some(format!("{:?}", mg.lift_level)),
        whitebox_affine_peeled: peeled_compiled,
        whitebox_schur_eliminated: elim_dim,
        whitebox_has_log_sum_exp: mg.has_log_sum_exp,
        whitebox_hoisted_linear_predictors: mg.hoisted_linear_predictors,
        max_evals: cfg.max_evals as u64,
        requested_draws_per_chain: n_req,
        ..CascadeDiagnostics::default()
    };

    // Lean-backed 1D collapsed-core exact `TV = 0` squeeze rejection (`SqueezeRejection.lean`,
    // `CollapsedCore.lean`, `CollapsedCoreEvidence.lean`): triggers purely structurally when
    // Stage-0 collapses `mg.graph` to `red_dim == 1` (`log_tau`) or `red_dim == 2` (`mu, log_tau`)
    // and the exact 4-point zero-offset marginal/Bayes identity holds against `plan.reduced()`.
    // Stores `(enclosure, shifted_lb, shifted_ub, shifted_hat, exact_norm)` when certified.
    let mut stage0_squeeze_enclosure: Option<(
        CertifiedLogZEnclosure,
        Option<(f64, f64, f64)>,
        bool,
    )> = None;
    let (red_chains, log_weights, abstain_reason, mut diag) = if let Some(core) =
        stage0_collapsed_core.as_ref()
        && budget.remaining() >= 4
    {
        let probes: [(f64, f64); 4] = [(0.0, -1.5), (1.25, 0.0), (-0.75, 1.0), (0.5, 2.0)];
        let mut probe_ok = true;
        let mut q_probe = vec![0.0_f64; red_dim];
        for &(mu_z, lt) in &probes {
            budget.add(1);
            let mu_val = core.mu_red_idx.map(|(mu_idx, m0, s_mu)| {
                let v = m0 + mu_z * s_mu;
                q_probe[mu_idx] = v;
                v
            });
            q_probe[core.tau_red_idx] = lt;
            let Ok(actual) = red.eval_log_density(&q_probe) else {
                probe_ok = false;
                break;
            };
            let expected =
                core.hierarchy.expected_unconstrained_logp(mu_val, lt) + core.graph_log_offset;
            if !actual.is_finite()
                || !expected.is_finite()
                || (actual - expected).abs() > 1e-11 * (1.0 + actual.abs())
            {
                probe_ok = false;
                break;
            }
        }
        if probe_ok {
            let n_chains_req = cfg.n_chains.max(1);
            let remaining_cap = (cap != u64::MAX).then(|| budget.remaining());
            let sample_res: Result<
                (Vec<Vec<Vec<f64>>>, CertifiedLogZEnclosure, SqueezeTelemetry),
                SqueezeError,
            > = if let Some((mu_idx, _, _)) = core.mu_red_idx {
                core.hierarchy
                    .sample_exact_budgeted(
                        DEFAULT_SQUEEZE_BINS,
                        n_chains_req,
                        n_req,
                        cfg.seed,
                        cfg.parallel_chains,
                        remaining_cap,
                    )
                    .map(|so| {
                        let r_chains = so
                            .draws
                            .into_iter()
                            .map(|ch| {
                                ch.into_iter()
                                    .map(|(mu_opt, lt)| {
                                        let mut q = vec![0.0_f64; red_dim];
                                        q[mu_idx] = mu_opt.unwrap_or(0.0);
                                        q[core.tau_red_idx] = lt;
                                        q
                                    })
                                    .collect()
                            })
                            .collect();
                        (r_chains, so.enclosure, so.telemetry)
                    })
            } else {
                let min_setup = (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90);
                if let Some(rem) = remaining_cap
                    && rem < min_setup
                {
                    Err(SqueezeError::BudgetExceeded {
                        max_evals: rem,
                        used_evals: 0,
                    })
                } else {
                    core.hierarchy
                        .build_adaptive_envelope(DEFAULT_SQUEEZE_BINS)
                        .and_then(|env| {
                            let setup_evals = env.setup_evals();
                            let rem_sample = match remaining_cap {
                                Some(rem) if setup_evals > rem => {
                                    return Err(SqueezeError::BudgetExceeded {
                                        max_evals: rem,
                                        used_evals: setup_evals,
                                    });
                                }
                                Some(rem) => Some(rem - setup_evals),
                                None => None,
                            };
                            let (u_chains, tel) = env
                                .sample_chains_budgeted(
                                    &|u| core.hierarchy.ell(u),
                                    n_chains_req,
                                    n_req,
                                    cfg.seed,
                                    cfg.parallel_chains,
                                    rem_sample,
                                )
                                .map_err(|e| match e {
                                    SqueezeError::BudgetExceeded { used_evals, .. } => {
                                        SqueezeError::BudgetExceeded {
                                            max_evals: remaining_cap.unwrap_or(0),
                                            used_evals: setup_evals.saturating_add(used_evals),
                                        }
                                    }
                                    other => other,
                                })?;
                            let s = core.hierarchy.tangent_scale();
                            let mut r_chains = Vec::with_capacity(n_chains_req);
                            for ch in u_chains {
                                let mut r_ch = Vec::with_capacity(ch.len());
                                for u in ch {
                                    let lt = (s * u.tan()).ln();
                                    if !lt.is_finite() {
                                        return Err(SqueezeError::NonFiniteTarget {
                                            x: u,
                                            value: lt,
                                        });
                                    }
                                    r_ch.push(vec![lt]);
                                }
                                r_chains.push(r_ch);
                            }
                            Ok((r_chains, env.enclosure(), tel))
                        })
                }
            };
            match sample_res {
                Ok((r_chains, enc, tel)) => {
                    budget.add(tel.setup_evals.saturating_add(tel.n_full_evals));
                    let exact_norm = compiled.normalization() == NormalizationProvenance::Exact;
                    // Account for both `graph_log_offset` (e.g. untruncated Cauchy on Positive)
                    // and `compiled.offset()` (constant shift `oracle_u - graph_u`). Note that
                    // when affine peeling is active, `CompiledTarget` ALREADY evaluates the
                    // oracle in `u`-space as `lp_z - log|det A|` (`compiled_target.rs:405,433`),
                    // so `compiled.offset()` and the parity-probe differences `lp_c - lp_g`
                    // already carry `-log|det A|`: do NOT subtract `peel.log_abs_det_a` again.
                    let c_off = compiled.offset();
                    let shifted_evidence = if c_off.is_finite()
                        && oracle_diff_min.is_finite()
                        && oracle_diff_max.is_finite()
                    {
                        let raw_dn = oracle_diff_min.min(c_off);
                        let raw_up = oracle_diff_max.max(c_off);
                        let zero_shift =
                            core.graph_log_offset == 0.0 && raw_dn == 0.0 && raw_up == 0.0;
                        let (lb, ub, hat) = if zero_shift {
                            let hat = enc
                                .log_z_point
                                .unwrap_or(0.5 * (enc.log_z_lb + enc.log_z_ub));
                            (enc.log_z_lb, enc.log_z_ub, hat)
                        } else {
                            let off_dn = numenomics_ir::interval::next_down_n(
                                core.graph_log_offset + raw_dn,
                                8,
                            );
                            let off_up = numenomics_ir::interval::next_up_n(
                                core.graph_log_offset + raw_up,
                                8,
                            );
                            let off_mid = core.graph_log_offset + c_off;
                            let lb = (enc.log_z_lb + off_dn).next_down();
                            let ub = (enc.log_z_ub + off_up).next_up();
                            let hat = enc
                                .log_z_point
                                .map_or(0.5 * (lb + ub), |p| (p + off_mid).clamp(lb, ub));
                            (lb, ub, hat)
                        };
                        (lb.is_finite() && ub.is_finite() && hat.is_finite() && lb <= ub)
                            .then_some((lb, ub, hat))
                    } else {
                        None
                    };

                    diag.kernel = Some(CascadeKernel::SqueezeRejection1D);
                    diag.squeeze_rejection_active = true;
                    diag.squeeze_bins = enc.n_bins;
                    diag.squeeze_accept_rate = Some(tel.squeeze_accept_rate);
                    if exact_norm && let Some((lb, ub, _)) = shifted_evidence {
                        diag.log_z_lb = Some(lb);
                        diag.log_z_ub = Some(ub);
                    }
                    diag.n_divergent = 0;
                    diag.warmup_evals = tel.setup_evals;
                    diag.sampling_evals = tel.n_full_evals;
                    diag.total_evals = budget.used();
                    let note = if exact_norm && let Some((lb, ub, _)) = shifted_evidence {
                        format!(
                            "Stage-0 1D collapsed-core exact TV=0 squeeze rejection active: dim={}->{}->1 elim={} bins={} squeeze_acc={:.4} setup_evals={} full_evals={} logZ_enclosure=[{lb:.6}, {ub:.6}]",
                            full_dim,
                            red_dim,
                            elim_dim,
                            enc.n_bins,
                            tel.squeeze_accept_rate,
                            tel.setup_evals,
                            tel.n_full_evals,
                        )
                    } else {
                        format!(
                            "Stage-0 1D collapsed-core exact TV=0 squeeze rejection active: dim={}->{}->1 elim={} bins={} squeeze_acc={:.4} setup_evals={} full_evals={}",
                            full_dim,
                            red_dim,
                            elim_dim,
                            enc.n_bins,
                            tel.squeeze_accept_rate,
                            tel.setup_evals,
                            tel.n_full_evals,
                        )
                    };
                    diag.notes.push(note);
                    stage0_squeeze_enclosure = Some((enc, shifted_evidence, exact_norm));
                    (r_chains, None, None, diag)
                }
                Err(err) => {
                    if let SqueezeError::BudgetExceeded { used_evals, .. } = err {
                        budget.add(used_evals);
                    }
                    if cfg.output_contract != OutputContract::IndependentBatch
                        || cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D)
                        || unhoisted_block.is_some()
                    {
                        return decline(
                            budget.used(),
                            format!("Stage-0 1D squeeze rejection failed closed: {err}"),
                            false,
                        );
                    }
                    diag.notes.push(format!(
                        "Stage-0 1D squeeze rejection declined ({err}); falling back to Stage-0 core"
                    ));
                    diag.notes.push(format!(
                        "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
                        full_dim,
                        red_dim,
                        elim_dim,
                        n_gauss_blocks,
                        fast_path_tags.join(",")
                    ));
                    let reduced_target = Stage0ReducedTarget::new(red);
                    run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
                }
            }
        } else {
            if cfg.output_contract != OutputContract::IndependentBatch
                || cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D)
                || unhoisted_block.is_some()
            {
                return decline(
                    budget.used(),
                    "Stage-0 declined: 1D collapsed-core Bayes-identity probe mismatch".to_owned(),
                    false,
                );
            }
            diag.notes.push(format!(
                "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
                full_dim,
                red_dim,
                elim_dim,
                n_gauss_blocks,
                fast_path_tags.join(",")
            ));
            let reduced_target = Stage0ReducedTarget::new(red);
            run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
        }
    } else {
        if cfg.output_contract != OutputContract::IndependentBatch {
            return decline(
                budget.used(),
                format!(
                    "Stage-0 declined: output_contract {:?} != IndependentBatch",
                    cfg.output_contract
                ),
                false,
            );
        }
        if cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D) {
            return decline(
                budget.used(),
                "Stage-0 declined: force_kernel SqueezeRejection1D not structurally applicable"
                    .to_owned(),
                false,
            );
        }
        diag.notes.push(format!(
            "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
            full_dim,
            red_dim,
            elim_dim,
            n_gauss_blocks,
            fast_path_tags.join(",")
        ));
        let reduced_target = Stage0ReducedTarget::new(red);
        run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
    };
    let spent_so_far = budget.used().max(diag.total_evals);
    if abstain_reason.is_some() || red_chains.is_empty() || red_chains.iter().any(|ch| ch.len() < 2)
    {
        let expired = deadline.is_some_and(|dl| dl.passed());
        return decline(
            spent_so_far,
            format!(
                "Stage-0 reduced sampling did not complete: {}",
                abstain_reason.unwrap_or_else(|| "insufficient reduced draws".to_owned())
            ),
            expired,
        );
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            spent_so_far,
            "Stage-0 abstained: wall-clock deadline expired before back-sampling".to_owned(),
            true,
        );
    }

    // Parallel deterministic exact conditional back-sampling (one Rayon task per chain,
    // per-draw Philox substreams -> bit-identical serial vs parallel with minimal scheduling
    // overhead), checking the wall-clock deadline on every draw so restoration cannot overrun.
    let n_chains = red_chains.len();
    let deadline_hit = core::sync::atomic::AtomicBool::new(false);
    let lift_chain = |ci: usize| -> Option<Vec<Vec<f64>>> {
        let ch = &red_chains[ci];
        let mut out_ch = Vec::with_capacity(ch.len());
        let mut u_diff = if peel_for_unmap.is_some() {
            vec![0.0; full_dim]
        } else {
            Vec::new()
        };
        for (di, red_draw) in ch.iter().enumerate() {
            if deadline_hit.load(core::sync::atomic::Ordering::Relaxed)
                || deadline.is_some_and(|dl| dl.passed())
            {
                deadline_hit.store(true, core::sync::atomic::Ordering::Relaxed);
                return None;
            }
            let mut rng = sampling::stream(
                cfg.seed,
                PhaseDomain::Production,
                ci as u64,
                StreamTag::BackSample,
                0x5354_4730_u64.wrapping_add(di as u64),
            );
            let u_full = back_sample_stage0_draw(&plan, red_draw, &mut rng)?;
            let z_full = if let Some(peel) = peel_for_unmap {
                for c in 0..full_dim {
                    u_diff[c] = u_full[c] - peel.shift_b[c];
                }
                let mut z = vec![0.0; full_dim];
                simd::gemv_row_major(&peel.matrix_a_inv, full_dim, full_dim, &u_diff, &mut z);
                z
            } else {
                u_full
            };
            if z_full.len() != full_dim || !simd::all_finite(&z_full) {
                return None;
            }
            out_ch.push(z_full);
        }
        Some(out_ch)
    };

    let lifted_chains: Vec<Option<Vec<Vec<f64>>>> = if cfg.parallel_chains {
        par_map(n_chains, lift_chain)
    } else {
        (0..n_chains).map(lift_chain).collect()
    };

    if deadline_hit.load(core::sync::atomic::Ordering::Relaxed) {
        return decline(
            spent_so_far,
            "Stage-0 abstained: wall-clock deadline expired during conditional back-sampling"
                .to_owned(),
            true,
        );
    }

    let mut full_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_chains);
    for ch_opt in lifted_chains {
        let Some(ch) = ch_opt else {
            return decline(
                spent_so_far,
                "Stage-0 declined: conditional back-sampling failed".to_owned(),
                false,
            );
        };
        full_chains.push(ch);
    }

    diag.dim = full_dim;
    diag.total_evals = spent_so_far;
    diag.total_seconds = clock.elapsed();
    diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
    diag.n_chains = full_chains.len();
    diag.draws_per_chain = full_chains.first().map_or(0, Vec::len);

    let integral_estimate = if cfg.output_contract == OutputContract::IntegralEstimate
        && let Some((_enc, Some((log_z_lb, log_z_ub, log_z_hat)), exact_norm)) =
            stage0_squeeze_enclosure
    {
        let total_n = full_chains.iter().map(Vec::len).sum::<usize>();
        let nf = total_n.max(1) as f64;
        let mut mean_estimate = vec![0.0_f64; full_dim];
        let mut second_moment_estimate = vec![0.0_f64; full_dim];
        for ch in &full_chains {
            for draw in ch {
                for j in 0..full_dim {
                    mean_estimate[j] += draw[j];
                    second_moment_estimate[j] += draw[j] * draw[j];
                }
            }
        }
        let mut mean_mcse = vec![0.0_f64; full_dim];
        for j in 0..full_dim {
            mean_estimate[j] /= nf;
            second_moment_estimate[j] /= nf;
            let var = (second_moment_estimate[j] - mean_estimate[j] * mean_estimate[j]).max(0.0);
            mean_mcse[j] = (var / nf).sqrt();
        }
        let log_z_mcse = 0.5 * (log_z_ub - log_z_lb).max(0.0);
        let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);
        Some(IntegralEstimateSummary {
            normalization_provenance: compiled.normalization(),
            is_absolute_evidence: exact_norm,
            log_z_reliability,
            absolute_log_z_hat: (exact_norm && log_z_reliability.is_reliable())
                .then_some(log_z_hat),
            log_z_lb: exact_norm.then_some(log_z_lb),
            log_z_ub: exact_norm.then_some(log_z_ub),
            log_z_hat,
            log_z_mcse,
            mean_estimate,
            mean_mcse,
            second_moment_estimate,
            kish_ess: nf,
            psis_khat: 0.0,
            defensive_alpha: 0.0,
            n_replicates: full_chains.len(),
            points_per_replicate: full_chains.first().map_or(0, Vec::len),
            total_evals: spent_so_far,
        })
    } else {
        None
    };

    Stage0Outcome::Completed(Box::new(CascadeOutput {
        chains: full_chains,
        log_weights,
        integral_estimate,
        abstained: false,
        abstain_reason: None,
        diagnostics: diag,
    }))
}

/// Run Cascade Layer-1 Black-Box inference on `target` (equivalent to
/// [`run_cascade_with_model`] with `model_graph = None`).
pub fn run_cascade<T: Target + Sync>(target: &T, cfg: &CascadeConfig) -> CascadeOutput {
    run_cascade_with_model(target, None, cfg)
}

/// Run Cascade Two-Layer inference on `target` with an optional PPL-agnostic
/// [`ModelGraph`] handle.
///
/// Whenever `model_graph` is `Some`, strictly certified Layer-2 structural passes activate
/// automatically (Pass 0 affine peeling, Pass 1 structural non-centering, Pass 2 certified
/// conditional-Gaussian Schur / Woodbury / uncollapsed-GP collapse when enabled, Pass 3
/// `log_sum_exp` scouting metadata) while keeping 100% of evaluations metered through `target`.
/// When `model_graph` is `None`, falls back seamlessly to Layer-1 black-box `Adaptive-WALNUTS`.
///
/// A fully lifted model is sampled on its compiled density
/// ([`CascadeConfig::enable_compiled_density`]); `target` then only certifies and audits it.
pub fn run_cascade_with_model<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
) -> CascadeOutput {
    if let Some(te_cfg) = cfg.target_ess.as_ref() {
        return target_ess::run_cascade_target_ess(target, model_graph, cfg, te_cfg);
    }
    let clock = Stopwatch::start();
    let target: &dyn Target = target;
    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    // Each check evaluates both densities.
    let reserve = (CompiledTarget::max_checks(cfg.n_chains.max(1)) as u64).saturating_mul(2);
    let affordable = v06_gate_affordable(cap, reserve) == 1;
    let eligible_mg = model_graph
        .filter(|mg| cfg.enable_compiled_density && affordable && mg.dim == target.dim());

    // The configuration for a run after `spent` evaluations; `None` if nothing is left.
    let remaining_cfg = |spent: u64| -> Option<CascadeConfig> {
        let max_evals = match (cfg.max_evals, v06_remaining_evals(cap, spent)) {
            (0, _) => 0,
            (_, 0) => return None,
            (_, left) => usize::try_from(left).unwrap_or(usize::MAX),
        };
        Some(CascadeConfig {
            max_evals,
            ..cfg.clone()
        })
    };

    let Some(mg) = eligible_mg else {
        let trusted_mg = model_graph.filter(|_| !cfg.require_certified_lift);
        let mut out = run_on_target(&target, trusted_mg, cfg, clock, false);
        out.diagnostics.oracle_evals = out.diagnostics.total_evals;
        if let Some(mg) = model_graph.filter(|_| cfg.require_certified_lift) {
            out.diagnostics.notes.push(if mg.dim == target.dim() {
                "Lifted model not used: the compiled density is disabled, or the evaluation budget cannot pay for its checks".to_owned()
            } else {
                format!(
                    "Lifted model not used: its dimension {} is not {}",
                    mg.dim,
                    target.dim()
                )
            });
        }
        return out;
    };

    // Build candidate compiled targets: when Pass 0 affine peeling is enabled and available,
    // prefer the peeled `u`-space `CompiledDensity` (eliminating all 4 `A` / `A^{-1}` matvecs
    // per evaluation), falling back cleanly to `z`-space `CompiledDensity` or raw oracle if
    // compilation or certification fails.
    let mut prior_checks = 0_u64;
    let mut prior_check_evals = 0_u64;
    let mut prior_hvp_evals = 0_u64;
    let mut prior_notes: Vec<String> = Vec::new();
    let mut certified: Option<(CompiledTarget<'_>, bool)> = None;
    let mut compile_err: Option<String> = None;

    if cfg.enable_whitebox_peel
        && let Some(peel) = mg
            .affine_peel
            .as_ref()
            .filter(|p| p.dim == target.dim() && p.log_abs_det_a.is_finite())
        && let Some(peeled_res) = mg.compile_peeled_density()
    {
        match peeled_res {
            Ok(peeled_density) => {
                let mut compiled = CompiledTarget::new_peeled(target, peeled_density, peel.clone());
                match compiled.certify(cfg.seed) {
                    Ok(()) => certified = Some((compiled, true)),
                    Err(e) => {
                        prior_checks += compiled.checks();
                        prior_check_evals += compiled.check_evals();
                        prior_hvp_evals += compiled.hvp_evals();
                        prior_notes.push(format!("Peeled compiled density not used: {e}"));
                    }
                }
            }
            Err(e) => {
                prior_notes.push(format!("Peeled compiled density not compiled: {e}"));
            }
        }
    }

    if certified.is_none()
        && v06_gate_affordable(v06_remaining_evals(cap, prior_check_evals), reserve) == 1
    {
        match mg.compile_density() {
            Ok(density) => {
                let mut compiled = CompiledTarget::new(target, density);
                match compiled.certify(cfg.seed) {
                    Ok(()) => certified = Some((compiled, false)),
                    Err(e) => {
                        prior_checks += compiled.checks();
                        prior_check_evals += compiled.check_evals();
                        prior_hvp_evals += compiled.hvp_evals();
                        prior_notes.push(format!("Compiled density not used: {e}"));
                    }
                }
            }
            Err(e) => compile_err = Some(e),
        }
    }

    let Some((mut compiled, peeled_compiled)) = certified else {
        // If any certification ran and failed, the lift contradicted the oracle, so do not
        // trust the graph's structural certificates either. If nothing failed certification
        // (only compilation was unsupported, e.g. opaque `scan_all` or `mv_normal`), under
        // `require_certified_lift` retain ONLY:
        // 1. pure global diffeomorphism transports (`global_transport_only_clone`, wrapping the
        //    exact oracle target without replacing its density), or
        // 2. a compiler-verified `ess_asis_gp` spec (`compiler_verified_ess_asis_only_clone`,
        //    strictly requiring `EssAsisProvenance::CompilerVerified` structural provenance).
        let uncompiled_certified_mg = if prior_checks == 0 && cfg.require_certified_lift {
            let transport_mg = if (cfg.enable_sv_transport && sv_transport_env_enabled())
                || (cfg.enable_bym2_transport && bym2_transport_env_enabled())
            {
                model_graph.and_then(ModelGraph::global_transport_only_clone)
            } else {
                None
            };
            transport_mg.or_else(|| {
                if cfg.enable_ess_asis {
                    model_graph.and_then(ModelGraph::compiler_verified_ess_asis_only_clone)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let rerun_mg = if prior_checks > 0 {
            None
        } else if cfg.require_certified_lift {
            uncompiled_certified_mg.as_ref()
        } else {
            model_graph
        };
        let rerun_cfg = remaining_cfg(prior_check_evals);
        let mut out = if let Some(left) = rerun_cfg.as_ref() {
            run_on_target(&target, rerun_mg, left, clock, false)
        } else {
            run_on_target(&target, rerun_mg, cfg, clock, false)
        };
        let diag = &mut out.diagnostics;
        diag.oracle_evals = diag.total_evals + prior_checks + prior_hvp_evals;
        diag.total_evals += prior_check_evals;
        diag.max_evals = cfg.max_evals as u64;
        diag.notes.extend(prior_notes);
        if let Some(e) = compile_err {
            diag.notes.push(format!("Compiled density not used: {e}"));
        }
        return out;
    };

    let mut discarded = None;
    let rejected = match remaining_cfg(prior_check_evals.saturating_add(reserve)) {
        Some(mut checked_cfg) => {
            checked_cfg.parallel_chains = cfg.effective_parallel_chains(true);
            let mut out = match try_run_stage0_gaussian_collapse(
                &compiled,
                mg,
                &checked_cfg,
                clock,
                peeled_compiled,
            ) {
                Stage0Outcome::Completed(stage0_out) => *stage0_out,
                Stage0Outcome::Declined {
                    spent_evals,
                    notes,
                    deadline_expired,
                } => {
                    prior_notes.extend(notes);
                    if deadline_expired {
                        let diag = CascadeDiagnostics {
                            cascade_version: "0.8.0".to_owned(),
                            output_contract: cfg.output_contract,
                            dim: target.dim(),
                            max_evals: cfg.max_evals as u64,
                            total_evals: spent_evals,
                            requested_draws_per_chain: cfg.draws_per_chain.max(2),
                            ..CascadeDiagnostics::default()
                        };
                        CascadeOutput {
                            chains: Vec::new(),
                            log_weights: None,
                            integral_estimate: None,
                            abstained: true,
                            abstain_reason: Some(
                                "wall-clock deadline expired during Stage-0 collapse".to_owned(),
                            ),
                            diagnostics: diag,
                        }
                    } else if let Some(mut fb_cfg) = remaining_cfg(
                        prior_check_evals
                            .saturating_add(reserve)
                            .saturating_add(spent_evals),
                    ) {
                        fb_cfg.parallel_chains = cfg.effective_parallel_chains(true);
                        // Under strict lift certification, never activate `mg.graph`-derived
                        // structural transforms (`funnel_edges`, `schur_blocks`, `woodbury_blocks`,
                        // `uncollapsed_gp`) unless `mg.graph` itself compiles and agrees with the
                        // certified target. When `compiled` came from an independent source lift
                        // (e.g., Stan MIR `lift_density_peeled` chosen over `graph` by the
                        // `MAX_NODES_PER_FACTOR` size heuristic), cross-check
                        // `CompiledDensity::compile(&mg.graph)` against the already-certified
                        // `compiled` target (0 oracle evals) before withholding transforms.
                        let has_graph_transforms = !mg.funnel_edges.is_empty()
                            || !mg.schur_blocks.is_empty()
                            || !mg.woodbury_blocks.is_empty()
                            || mg.uncollapsed_gp.is_some();
                        let graph_certified_against_compiled = cfg.require_certified_lift
                            && !mg.compiled_density_from_graph(peeled_compiled)
                            && has_graph_transforms
                            && peeled_compiled == mg.requires_affine_peel
                            && !mg.graph.factors().is_empty()
                            && !mg.graph.has_opaque()
                            && numenomics_ir::CompiledDensity::compile(&mg.graph).is_ok_and(
                                |graph_density| {
                                    let mut cross = CompiledTarget::new(&compiled, graph_density);
                                    cross.certify(cfg.seed).is_ok()
                                },
                            );
                        let peel_only_mg;
                        let run_mg = if cfg.require_certified_lift
                            && !mg.compiled_density_from_graph(peeled_compiled)
                            && !graph_certified_against_compiled
                        {
                            prior_notes.push(
                                "Graph-derived structural transforms withheld: certified density did not compile directly from ModelGraph::graph"
                                    .to_owned(),
                            );
                            if peeled_compiled {
                                peel_only_mg = mg.peel_only_clone();
                                Some(&peel_only_mg)
                            } else {
                                None
                            }
                        } else {
                            model_graph
                        };
                        let mut fb_out =
                            run_on_target(&compiled, run_mg, &fb_cfg, clock, peeled_compiled);
                        fb_out.diagnostics.total_evals =
                            fb_out.diagnostics.total_evals.saturating_add(spent_evals);
                        fb_out
                    } else {
                        let diag = CascadeDiagnostics {
                            cascade_version: "0.8.0".to_owned(),
                            output_contract: cfg.output_contract,
                            dim: target.dim(),
                            max_evals: cfg.max_evals as u64,
                            total_evals: spent_evals,
                            requested_draws_per_chain: cfg.draws_per_chain.max(2),
                            ..CascadeDiagnostics::default()
                        };
                        CascadeOutput {
                            chains: Vec::new(),
                            log_weights: None,
                            integral_estimate: None,
                            abstained: true,
                            abstain_reason: Some(
                                "evaluation budget exhausted during Stage-0 collapse".to_owned(),
                            ),
                            diagnostics: diag,
                        }
                    }
                }
            };
            // Without draws there is nothing to audit or release.
            let audit = if out.chains.iter().all(Vec::is_empty) {
                Ok(())
            } else {
                compiled.audit(&out.chains, out.diagnostics.whitebox_schur_eliminated > 0)
            };
            match audit {
                Ok(()) => {
                    let diag = &mut out.diagnostics;
                    diag.compiled_density_active = true;
                    diag.oracle_evals =
                        prior_checks + prior_hvp_evals + compiled.checks() + compiled.hvp_evals();
                    diag.total_evals += prior_check_evals + compiled.check_evals();
                    diag.max_evals = cfg.max_evals as u64;
                    diag.total_seconds = clock.elapsed();
                    diag.notes.extend(prior_notes);
                    if compiled.overruled() > 0 {
                        diag.notes.push(format!(
                            "The target's gradient contradicts finite differences of its own \
                             log-density at {} compared points; the compiled gradient agrees \
                             with them",
                            compiled.overruled()
                        ));
                    }
                    return out;
                }
                Err(e) => {
                    discarded = Some(out);
                    format!("Compiled density discarded after sampling: {e}")
                }
            }
        }
        None => "Compiled density not used: no evaluations left".to_owned(),
    };
    // The lift is wrong somewhere, so the certificates of the graph are not to be trusted either.
    let sampled = discarded.as_ref().map_or(0, |o| o.diagnostics.total_evals);
    let spent = prior_check_evals + sampled + compiled.check_evals();
    let mut out = match (remaining_cfg(spent), discarded) {
        (None, Some(mut out)) => {
            out.chains.clear();
            out.log_weights = None;
            out.integral_estimate = None;
            out.abstained = true;
            out.abstain_reason = Some(format!("{rejected}; no evaluations left to repeat the run"));
            out.diagnostics.total_evals = 0;
            out
        }
        // An affordable budget is never used up by certification alone.
        (left, _) => run_on_target(&target, None, left.as_ref().unwrap_or(cfg), clock, false),
    };
    let diag = &mut out.diagnostics;
    diag.oracle_evals = diag.total_evals
        + prior_checks
        + prior_hvp_evals
        + compiled.checks()
        + compiled.hvp_evals();
    diag.total_evals += spent;
    diag.max_evals = cfg.max_evals as u64;
    diag.notes.extend(prior_notes);
    diag.notes.push(rejected);
    out
}

/// Bind a Layer-2 collapse certificate to its coordinate frame: if the certificate (or
/// [`ModelGraph`]) requires affine peeling and peeling was disabled or rejected at runtime,
/// invalidate the post-peel certificate.
fn collapsed_cert_valid(
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    mg: &ModelGraph,
    block_requires_affine_peel: bool,
) -> bool {
    peeled.has_affine_peel()
        || !(block_requires_affine_peel || mg.requires_affine_peel || mg.affine_peel.is_some())
}

/// Core evaluation cap for a Layer-2 collapsed sampler after reserving setup probes, draw
/// lifting, and (under [`OutputContract::IntegralEstimate`]) integral-estimation evaluations.
fn collapsed_core_cap(
    cfg: &CascadeConfig,
    probe_evals_used: u64,
    lift_reserve: u64,
    evals_per_core: u64,
) -> u64 {
    if cfg.max_evals == 0 {
        u64::MAX
    } else {
        let avail = (cfg.max_evals as u64)
            .saturating_sub(probe_evals_used)
            .saturating_sub(lift_reserve);
        let ie_reserve = if cfg.output_contract == OutputContract::IntegralEstimate {
            (avail / 5).min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
        } else {
            0
        };
        avail.saturating_sub(ie_reserve) / evals_per_core.max(1)
    }
}

/// Format an `IntegralEstimate` diagnostic note with an optional coordinate-frame tag.
fn format_integral_estimate_note(tag: Option<&str>, summary: &IntegralEstimateSummary) -> String {
    match tag {
        Some(t) => format!(
            "IntegralEstimate ({t}) RQMC+antithetic: logZ={:.3}±{:.3} abs={} status={:?} kish={:.1} khat={:.3} alpha={:.3}",
            summary.log_z_hat,
            summary.log_z_mcse,
            summary.is_absolute_evidence,
            summary.log_z_reliability,
            summary.kish_ess,
            summary.psis_khat,
            summary.defensive_alpha
        ),
        None => format!(
            "IntegralEstimate RQMC+antithetic: logZ={:.3}±{:.3} abs={} status={:?} kish={:.1} khat={:.3} alpha={:.3}",
            summary.log_z_hat,
            summary.log_z_mcse,
            summary.is_absolute_evidence,
            summary.log_z_reliability,
            summary.kish_ess,
            summary.psis_khat,
            summary.defensive_alpha
        ),
    }
}

/// Run every layer on `target`, timed from `clock`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_on_target<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
    clock: Stopwatch,
    peel_already_applied: bool,
) -> CascadeOutput {
    let d = target.dim();
    let n = cfg.draws_per_chain.max(2);

    let mut diag = CascadeDiagnostics {
        cascade_version: "0.8.0".to_owned(),
        output_contract: cfg.output_contract,
        dim: d,
        max_evals: cfg.max_evals as u64,
        requested_draws_per_chain: n,
        ..CascadeDiagnostics::default()
    };

    if d == 0 {
        return CascadeOutput {
            chains: Vec::new(),
            log_weights: None,
            integral_estimate: None,
            abstained: true,
            abstain_reason: Some("zero-dimensional target".to_owned()),
            diagnostics: diag,
        };
    }

    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let budget = EvalBudget::new(cap);

    // Inspect optional ModelGraph for Layer-2 white-box structural passes.
    if let Some(mg) = model_graph
        && mg.dim == d
    {
        diag.whitebox_source_ppl = Some(mg.source_ppl.clone());
        diag.whitebox_lift_level = Some(format!("{:?}", mg.lift_level));
        diag.whitebox_has_log_sum_exp = mg.has_log_sum_exp;
        diag.whitebox_hoisted_linear_predictors = mg.hoisted_linear_predictors;

        // Pass 2 candidate: certified conditional-Gaussian Schur collapse using exact unit-step
        // gradient secant + setup-verified symbolic diagonal precision (2 metered grads/step,
        // zero BridgeStan FD-HVP overhead!).
        let inner_counter = EvalCounter::new();
        let peeled_for_schur = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            target,
            mg,
            cfg.enable_whitebox_peel,
            false,
            peel_already_applied,
        );
        if cfg.enable_whitebox_schur
            && let Some(block) = select_schur_block(mg, cfg.max_schur_hvp_colors)
        {
            if !collapsed_cert_valid(&peeled_for_schur, mg, block.requires_affine_peel) {
                diag.notes.push(
                    "Layer-2 Schur certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else if let Some(spec) = SchurCollapseSpec::new(
                d,
                block.elim_coords.clone(),
                block.core_coords.clone(),
                block.support_pairs.clone(),
                block.cpr_colors.clone(),
                block.n_colors,
                block.prec_parent_core_indices.clone(),
                1,
                0,
            ) {
                // Count EVERY inner call against `inner_counter` so `diag.total_evals` matches
                // `libapin_meter.so` 1:1 with zero undercounting!
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                let mut schur = SchurCollapsedTarget::new_exact_secant(&counted_peeled, spec);
                // Check budget affordability BEFORE spending all metered setup probe evaluations
                // so tiny caps (`max_evals = 1..7`) are never exceeded during Schur setup.
                let has_sym_exprs =
                    block.diag_prec_exprs.is_some() || block.sparse_prec_exprs.is_some();
                let probe_cost: u64 = if has_sym_exprs {
                    SchurCollapsedTarget::<T>::symbolic_diag_probe_cost(block.elim_coords.len())
                } else {
                    0
                };
                let min_lift_cost: u64 = if has_sym_exprs {
                    1
                } else {
                    1 + (block.n_colors as u64)
                };
                let min_lift_reserve = (cfg.n_chains.max(1) as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(min_lift_cost);
                let can_afford_setup = cfg.max_evals == 0
                    || (cfg.max_evals as u64)
                        >= probe_cost
                            .saturating_add(min_lift_reserve)
                            .saturating_add(2);
                let mut sym_active = false;
                let mut sym_probe_failed = false;
                if can_afford_setup {
                    if let Some(exprs) = block.diag_prec_exprs.clone() {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = schur.try_enable_symbolic_diag_prec(exprs);
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        sym_active = verified && !probe_faulted;
                        sym_probe_failed = !sym_active;
                    } else if let Some(entries) = block.sparse_prec_exprs.clone() {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) =
                            schur.try_enable_symbolic_sparse_prec(entries);
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        sym_active = verified && !probe_faulted;
                        sym_probe_failed = !sym_active;
                    }
                }
                if !can_afford_setup {
                    diag.notes.push(
                        "Layer-2 Schur skipped before setup probes: insufficient evaluation budget"
                            .to_owned(),
                    );
                } else if sym_probe_failed {
                    diag.notes.push(
                        "Layer-2 Schur skipped: symbolic precision probe failed; refusing unreliable secant route"
                            .to_owned(),
                    );
                }
                // Commit to Schur when setup was affordable and either:
                // 1. Exact symbolic (diagonal or block-arrowhead sparse) precision verified (2 grads/step), OR
                // 2. No symbolic probe failed and either precision is constant (`prec_parents == 0`) or
                //    a low-color block (`n_colors <= max_schur_hvp_colors`) eliminates enough coordinates
                //    to justify exact-secant HVP recovery.
                let probe_evals_used = inner_counter.total();
                let allow_nonsym_hvp = !sym_probe_failed
                    && (block.prec_parent_core_indices.is_empty()
                        || (block.n_colors <= cfg.max_schur_hvp_colors
                            && block.prec_parent_core_indices.len() <= 1
                            && block.elim_coords.len() >= 2 * block.n_colors));
                if can_afford_setup && (sym_active || allow_nonsym_hvp) {
                    let evals_per_core: u64 = if sym_active {
                        2
                    } else {
                        let colors = block.n_colors as u64;
                        let parents = block.prec_parent_core_indices.len() as u64;
                        2 + colors + 2 * parents * (1 + colors)
                    };
                    let lift_cost = schur.lift_draw_eval_cost();
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let schur_cap =
                        collapsed_core_cap(cfg, probe_evals_used, lift_reserve, evals_per_core);
                    if schur_cap >= 1 {
                        let schur_budget = EvalBudget::new(schur_cap);
                        let mut schur_diag = diag.clone();
                        schur_diag.whitebox_active = true;
                        schur_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                        schur_diag.whitebox_schur_eliminated = block.elim_coords.len();
                        schur_diag.whitebox_schur_hvp_colors = block.n_colors;
                        schur_diag.notes.push(format!(
                            "Layer-2 Schur collapse active: elim={} core={} colors={} sym_diag={} sym_sparse={} peeled={}",
                            block.elim_coords.len(),
                            block.core_coords.len(),
                            block.n_colors,
                            schur.has_symbolic_diag_prec(),
                            schur.has_symbolic_sparse_prec(),
                            peeled_for_schur.has_affine_peel()
                        ));

                        let pre_schur_faults = inner_counter.n_faults();
                        let guarded_schur = FailClosedTarget::new(&schur, &schur_budget, || {
                            schur.stationarity_failures() > 0
                                || schur.recovery_failures() > 0
                                || inner_counter.n_faults() > pre_schur_faults
                        });
                        let (core_chains, log_weights, abstain_reason, mut schur_diag) =
                            run_cascade_core(
                                &guarded_schur,
                                cfg,
                                &schur_budget,
                                Some(&inner_counter),
                                clock,
                                schur_diag,
                            )
                            .into_tuple();
                        let core_faults = inner_counter.n_faults().saturating_sub(pre_schur_faults);
                        if schur.stationarity_failures() > 0
                            || schur.recovery_failures() > 0
                            || core_faults > 0
                        {
                            diag.notes.push(format!(
                                "Layer-2 Schur aborted after {} stationarity, {} recovery, and {} oracle fault(s); falling back",
                                schur.stationarity_failures(),
                                schur.recovery_failures(),
                                core_faults
                            ));
                        } else {
                            let mut chains = Vec::new();
                            let mut effective_abstain_reason = abstain_reason;
                            if effective_abstain_reason.is_none() {
                                let max_lift_evals = if cfg.max_evals == 0 {
                                    u64::MAX
                                } else {
                                    (cfg.max_evals as u64).saturating_sub(inner_counter.total())
                                };
                                match lift_collapsed_chains(
                                    "Schur",
                                    |u_core, rng| schur.lift_draw(u_core, rng),
                                    &peeled_for_schur,
                                    &core_chains,
                                    cfg,
                                    max_lift_evals,
                                    lift_cost,
                                ) {
                                    Ok(lifted) => chains = lifted,
                                    Err(msg) => {
                                        schur_diag.notes.push(msg.clone());
                                        effective_abstain_reason = Some(msg);
                                    }
                                }
                            }
                            let mut abstained = effective_abstain_reason.is_some()
                                || chains.is_empty()
                                || chains.iter().any(|ch| ch.len() < 2);
                            let mut integral_estimate = if abstained {
                                None
                            } else {
                                let ie_rem_inner = if cfg.max_evals == 0 {
                                    u64::MAX
                                } else {
                                    (cfg.max_evals as u64).saturating_sub(inner_counter.total())
                                };
                                maybe_run_collapsed_integral_estimate(
                                    &schur,
                                    "schur",
                                    &schur.spec().elim_coords,
                                    |u_core| schur.conditional_full_moments(u_core),
                                    &peeled_for_schur,
                                    &core_chains,
                                    cfg,
                                    ie_rem_inner,
                                    evals_per_core.saturating_add(lift_cost),
                                    &mut schur_diag,
                                )
                                .0
                            };
                            // Also guard against silent zero-weighting if a secant/recovery,
                            // stationarity, or Counted oracle fault occurred during lifting or
                            // RQMC integral estimation.
                            let post_faults =
                                inner_counter.n_faults().saturating_sub(pre_schur_faults);
                            if !abstained
                                && (schur.stationarity_failures() > 0
                                    || schur.recovery_failures() > 0
                                    || post_faults > 0)
                            {
                                let msg = format!(
                                    "Layer-2 Schur aborted after {} stationarity, {} recovery, and {} oracle fault(s) during post-sampling stage",
                                    schur.stationarity_failures(),
                                    schur.recovery_failures(),
                                    post_faults
                                );
                                schur_diag.notes.push(msg.clone());
                                effective_abstain_reason = Some(msg);
                                chains.clear();
                                integral_estimate = None;
                                abstained = true;
                            } else if let Some(ref summary) = integral_estimate {
                                schur_diag.notes.push(format_integral_estimate_note(
                                    Some(&format!("Schur orig-coord {d}D")),
                                    summary,
                                ));
                            }
                            let true_total_evals = inner_counter.total();
                            schur_diag.warmup_evals = schur_diag.warmup_evals.min(true_total_evals);
                            schur_diag.total_evals = true_total_evals;
                            schur_diag.sampling_evals =
                                true_total_evals.saturating_sub(schur_diag.warmup_evals);
                            schur_diag.total_seconds = clock.elapsed();
                            schur_diag.sampling_seconds =
                                (schur_diag.total_seconds - schur_diag.warmup_seconds).max(0.0);
                            schur_diag.n_chains = chains.len();
                            schur_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                            return CascadeOutput {
                                chains,
                                log_weights: if abstained { None } else { log_weights },
                                integral_estimate,
                                abstained,
                                abstain_reason: effective_abstain_reason,
                                diagnostics: schur_diag,
                            };
                        }
                    } else {
                        diag.notes.push(
                            "Layer-2 Schur skipped: insufficient remaining budget after probe & lift reserve"
                                .to_owned(),
                        );
                    }
                }
            }
        }

        // Pass 2b candidate: certified Woodbury low-rank regression collapse (`N < P <= 256`)
        // when no 1-color diagonal Schur block already activated and Pass-1 `funnel_edges` does
        // not already cover an `N >= 32` block statically.
        let woodbury_block = if cfg.enable_whitebox_schur {
            let selected = select_woodbury_block(
                mg,
                cfg.enable_whitebox_funnel,
                peeled_for_schur.has_affine_peel(),
            );
            if selected.is_none()
                && cfg.enable_whitebox_funnel
                && mg.woodbury_blocks.iter().any(|b| {
                    b.n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N
                        && b.n_obs < b.p_dim
                        && b.p_dim >= 4
                        && b.p_dim <= MAX_WOODBURY_P_DIM
                        && b.elim_coords.len() == b.p_dim
                        && !b.core_coords.is_empty()
                        && woodbury_elim_covered_by_pass1_funnels(
                            mg,
                            b,
                            true,
                            peeled_for_schur.has_affine_peel(),
                        )
                })
            {
                diag.notes.push(
                    "Layer-2 Woodbury statically deferred to Pass-1 StructuralPulledTarget + group_whitening (N >= 32 with full funnel_edges coverage)"
                        .to_owned(),
                );
            }
            selected
        } else {
            None
        };
        if let Some(wb) = woodbury_block {
            if !collapsed_cert_valid(&peeled_for_schur, mg, wb.requires_affine_peel) {
                diag.notes.push(
                    "Layer-2 Woodbury certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else {
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                if let Some(wb_target) =
                    WoodburyCollapsedTarget::from_model_block(&counted_peeled, d, wb)
                {
                    let probe_cost = SchurCollapsedTarget::<T>::symbolic_diag_probe_cost(wb.p_dim);
                    let lift_cost: u64 = 1;
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let spent_before = inner_counter.total();
                    let can_afford_setup = cfg.max_evals == 0
                        || (cfg.max_evals as u64)
                            >= spent_before
                                .saturating_add(probe_cost)
                                .saturating_add(lift_reserve)
                                .saturating_add(2);
                    if !can_afford_setup {
                        diag.notes.push(
                            "Layer-2 Woodbury skipped before setup probes: insufficient evaluation budget"
                                .to_owned(),
                        );
                    } else {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = wb_target.try_verify_probes();
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        if !verified || probe_faulted {
                            diag.notes.push(
                                "Layer-2 Woodbury skipped: precision probe verification failed; falling back"
                                    .to_owned(),
                            );
                        } else {
                            let evals_per_core: u64 = 2;
                            let probe_evals_used = inner_counter.total();
                            let wb_cap = collapsed_core_cap(
                                cfg,
                                probe_evals_used,
                                lift_reserve,
                                evals_per_core,
                            );
                            if wb_cap >= 1 {
                                let wb_budget = EvalBudget::new(wb_cap);
                                let mut wb_diag = diag.clone();
                                wb_diag.whitebox_active = true;
                                wb_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                                wb_diag.whitebox_schur_eliminated = wb.p_dim;
                                wb_diag.whitebox_schur_hvp_colors = 0;
                                wb_diag.notes.push(format!(
                                    "Layer-2 Woodbury collapse active: n={} p={} core={} peeled={}",
                                    wb.n_obs,
                                    wb.p_dim,
                                    wb.core_coords.len(),
                                    peeled_for_schur.has_affine_peel()
                                ));

                                let pre_wb_faults = inner_counter.n_faults();
                                let guarded_wb =
                                    FailClosedTarget::new(&wb_target, &wb_budget, || {
                                        wb_target.stationarity_failures() > 0
                                            || wb_target.recovery_failures() > 0
                                            || inner_counter.n_faults() > pre_wb_faults
                                    });
                                let (core_chains, log_weights, abstain_reason, mut wb_diag) =
                                    run_cascade_core(
                                        &guarded_wb,
                                        cfg,
                                        &wb_budget,
                                        Some(&inner_counter),
                                        clock,
                                        wb_diag,
                                    )
                                    .into_tuple();
                                let core_faults =
                                    inner_counter.n_faults().saturating_sub(pre_wb_faults);
                                if wb_target.stationarity_failures() > 0
                                    || wb_target.recovery_failures() > 0
                                    || core_faults > 0
                                {
                                    diag.notes.push(format!(
                                        "Layer-2 Woodbury aborted after {} stationarity, {} recovery, and {} oracle fault(s); falling back",
                                        wb_target.stationarity_failures(),
                                        wb_target.recovery_failures(),
                                        core_faults
                                    ));
                                } else {
                                    let mut chains = Vec::new();
                                    let mut effective_abstain_reason = abstain_reason;
                                    if effective_abstain_reason.is_none() {
                                        let max_lift_evals = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(inner_counter.total())
                                        };
                                        match lift_collapsed_chains(
                                            "Woodbury",
                                            |u_core, rng| wb_target.lift_draw(u_core, rng),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            max_lift_evals,
                                            lift_cost,
                                        ) {
                                            Ok(lifted) => chains = lifted,
                                            Err(msg) => {
                                                wb_diag.notes.push(msg.clone());
                                                effective_abstain_reason = Some(msg);
                                            }
                                        }
                                    }
                                    let mut abstained = effective_abstain_reason.is_some()
                                        || chains.is_empty()
                                        || chains.iter().any(|ch| ch.len() < 2);
                                    let mut integral_estimate = if abstained {
                                        None
                                    } else {
                                        let ie_rem_inner = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(inner_counter.total())
                                        };
                                        maybe_run_collapsed_integral_estimate(
                                            &wb_target,
                                            "woodbury",
                                            &wb_target.spec().elim_coords,
                                            |u_core| wb_target.conditional_full_moments(u_core),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            ie_rem_inner,
                                            evals_per_core.saturating_add(lift_cost),
                                            &mut wb_diag,
                                        )
                                        .0
                                    };
                                    let post_faults =
                                        inner_counter.n_faults().saturating_sub(pre_wb_faults);
                                    if !abstained
                                        && (wb_target.stationarity_failures() > 0
                                            || wb_target.recovery_failures() > 0
                                            || post_faults > 0)
                                    {
                                        let msg = format!(
                                            "Layer-2 Woodbury aborted after {} stationarity, {} recovery, and {} oracle fault(s) during post-sampling stage",
                                            wb_target.stationarity_failures(),
                                            wb_target.recovery_failures(),
                                            post_faults
                                        );
                                        wb_diag.notes.push(msg.clone());
                                        effective_abstain_reason = Some(msg);
                                        chains.clear();
                                        integral_estimate = None;
                                        abstained = true;
                                    } else if let Some(ref summary) = integral_estimate {
                                        wb_diag.notes.push(format_integral_estimate_note(
                                            Some(&format!("Woodbury orig-coord {d}D")),
                                            summary,
                                        ));
                                    }
                                    let true_total_evals = inner_counter.total();
                                    wb_diag.warmup_evals =
                                        wb_diag.warmup_evals.min(true_total_evals);
                                    wb_diag.total_evals = true_total_evals;
                                    wb_diag.sampling_evals =
                                        true_total_evals.saturating_sub(wb_diag.warmup_evals);
                                    wb_diag.total_seconds = clock.elapsed();
                                    wb_diag.sampling_seconds =
                                        (wb_diag.total_seconds - wb_diag.warmup_seconds).max(0.0);
                                    wb_diag.n_chains = chains.len();
                                    wb_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                                    return CascadeOutput {
                                        chains,
                                        log_weights: if abstained { None } else { log_weights },
                                        integral_estimate,
                                        abstained,
                                        abstain_reason: effective_abstain_reason,
                                        diagnostics: wb_diag,
                                    };
                                }
                            } else {
                                diag.notes.push(
                                    "Layer-2 Woodbury skipped: insufficient remaining budget after probe & lift reserve"
                                        .to_owned(),
                                );
                            }
                        }
                    }
                }
            }
        }

        // Pass 2c candidate: exact uncollapsed-GP marginal collapse (`z_gp ~ std_normal`,
        // `f = alpha * (chol(R) * z_gp)`, `y | f ~ Normal(mu + f, sigma)`), certified against
        // `inner` via 4 joint-identity & gradient probes before sampling.
        if cfg.enable_whitebox_schur
            && let Some(gp_spec) = mg.uncollapsed_gp.as_ref()
        {
            if !collapsed_cert_valid(&peeled_for_schur, mg, gp_spec.requires_affine_peel) {
                diag.notes.push(
                    "Layer-2 Uncollapsed-GP certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else {
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                if let Some(mut gp_target) =
                    GpCollapsedTarget::from_model_spec(&counted_peeled, d, gp_spec)
                {
                    let probe_cost = GP_CERTIFY_PROBE_EVALS;
                    let lift_cost: u64 = 1;
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let spent_before = inner_counter.total();
                    let can_afford_setup = cfg.max_evals == 0
                        || (cfg.max_evals as u64)
                            >= spent_before
                                .saturating_add(probe_cost)
                                .saturating_add(lift_reserve)
                                .saturating_add(2);
                    if !can_afford_setup {
                        diag.notes.push(
                            "Layer-2 Uncollapsed-GP skipped before setup probes: insufficient evaluation budget"
                                .to_owned(),
                        );
                    } else {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = gp_target.certify_against_inner();
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        if !verified || probe_faulted {
                            diag.notes.push(
                                "Layer-2 Uncollapsed-GP skipped: joint-identity certification probe failed; falling back"
                                    .to_owned(),
                            );
                        } else {
                            let probe_evals_used = inner_counter.total();
                            let gp_cap = collapsed_core_cap(cfg, probe_evals_used, lift_reserve, 1);
                            if gp_cap >= 1 {
                                let gp_budget = EvalBudget::new(gp_cap);
                                let mut gp_diag = diag.clone();
                                gp_diag.whitebox_active = true;
                                gp_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                                gp_diag.whitebox_schur_eliminated = gp_spec.n_obs;
                                gp_diag.whitebox_schur_hvp_colors = 0;
                                gp_diag.notes.push(format!(
                                    "Layer-2 Uncollapsed-GP collapse active: n_obs={} core={} peeled={}",
                                    gp_spec.n_obs,
                                    gp_spec.core_coords.len(),
                                    peeled_for_schur.has_affine_peel()
                                ));

                                let guarded_gp =
                                    FailClosedTarget::new(&gp_target, &gp_budget, || {
                                        gp_target.recovery_failures() > 0
                                    });
                                let (core_chains, log_weights, abstain_reason, mut gp_diag) =
                                    run_cascade_core(
                                        &guarded_gp,
                                        cfg,
                                        &gp_budget,
                                        None,
                                        clock,
                                        gp_diag,
                                    )
                                    .into_tuple();
                                let marginal_evals = gp_budget.used();
                                if gp_target.recovery_failures() > 0 {
                                    diag.notes.push(format!(
                                        "Layer-2 Uncollapsed-GP aborted after {} recovery failure(s); falling back",
                                        gp_target.recovery_failures()
                                    ));
                                } else {
                                    let mut chains = Vec::new();
                                    let mut effective_abstain_reason = abstain_reason;
                                    let mut lift_evals_used = 0_u64;
                                    if effective_abstain_reason.is_none() {
                                        let max_lift_evals = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(probe_evals_used)
                                                .saturating_sub(marginal_evals)
                                        };
                                        match lift_collapsed_chains(
                                            "Uncollapsed-GP",
                                            |u_core, rng| gp_target.lift_draw(u_core, rng),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            max_lift_evals,
                                            lift_cost,
                                        ) {
                                            Ok(lifted) => {
                                                lift_evals_used = lifted
                                                    .iter()
                                                    .map(|ch| ch.len() as u64)
                                                    .sum::<u64>()
                                                    .saturating_mul(lift_cost);
                                                chains = lifted;
                                            }
                                            Err(msg) => {
                                                gp_diag.notes.push(msg.clone());
                                                effective_abstain_reason = Some(msg);
                                            }
                                        }
                                    }
                                    let abstained = effective_abstain_reason.is_some()
                                        || chains.is_empty()
                                        || chains.iter().any(|ch| ch.len() < 2);
                                    let mut ie_evals_used = 0_u64;
                                    let integral_estimate = if abstained {
                                        None
                                    } else {
                                        let ie_rem = if cfg.max_evals == 0 {
                                            DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(probe_evals_used)
                                                .saturating_sub(marginal_evals)
                                                .saturating_sub(lift_evals_used)
                                        };
                                        let (ie, used) = maybe_run_collapsed_integral_estimate(
                                            &gp_target,
                                            "uncollapsed-GP",
                                            &gp_target.spec().elim_coords,
                                            |u_core| gp_target.conditional_full_moments(u_core),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            ie_rem,
                                            1,
                                            &mut gp_diag,
                                        );
                                        ie_evals_used = used;
                                        ie
                                    };
                                    if let Some(ref summary) = integral_estimate {
                                        gp_diag.notes.push(format_integral_estimate_note(
                                            Some(&format!("Uncollapsed-GP orig-coord {d}D")),
                                            summary,
                                        ));
                                    }
                                    let true_total_evals = probe_evals_used
                                        .saturating_add(marginal_evals)
                                        .saturating_add(lift_evals_used)
                                        .saturating_add(ie_evals_used);
                                    gp_diag.warmup_evals = gp_diag
                                        .warmup_evals
                                        .saturating_add(probe_evals_used)
                                        .min(true_total_evals);
                                    gp_diag.total_evals = true_total_evals;
                                    gp_diag.sampling_evals =
                                        true_total_evals.saturating_sub(gp_diag.warmup_evals);
                                    gp_diag.total_seconds = clock.elapsed();
                                    gp_diag.sampling_seconds =
                                        (gp_diag.total_seconds - gp_diag.warmup_seconds).max(0.0);
                                    gp_diag.n_chains = chains.len();
                                    gp_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                                    return CascadeOutput {
                                        chains,
                                        log_weights: if abstained { None } else { log_weights },
                                        integral_estimate,
                                        abstained,
                                        abstain_reason: effective_abstain_reason,
                                        diagnostics: gp_diag,
                                    };
                                }
                            } else {
                                diag.notes.push(
                                    "Layer-2 Uncollapsed-GP skipped: insufficient remaining budget after probe & lift reserve"
                                        .to_owned(),
                                );
                            }
                        }
                    }
                }
            }
        }

        // Charge any probe/aborted-Schur inner evals against the shared outer budget.
        let spent_in_schur = inner_counter.total();
        if spent_in_schur > 0 {
            budget.add(spent_in_schur);
        }

        // Pass 2d candidate: Layer-2 `ESS + ASIS` (`C3-A3`) for compiler-verified
        // uncollapsed latent-Gaussian GP / GMRF blocks (standard adaptive ESS + centered/
        // non-centered ASIS + warmup-only Vihola RAM on `φ`, gated strictly in warmup by
        // `mean_f_lik_evals <= 7.5` per `NumenomicsPPL.V010EllipticalAsis` &
        // `V010OmelyanSymplectic`; fails closed cleanly to standard Cascade routing).
        if cfg.enable_ess_asis
            && cfg.force_kernel.is_none_or(|k| k == CascadeKernel::EssAsis)
            && mg.ess_asis_gp().is_some()
        {
            match whitebox::select_ess_asis_gp(mg, peeled_for_schur.has_affine_peel(), false) {
                Ok(ea_spec) => {
                    let probe_cost = ESS_ASIS_CERT_PROBE_EVALS;
                    let n_chains = cfg.n_chains.max(1);
                    let n_warmup = cfg.warmup_steps.unwrap_or(600).max(100);
                    let ea_defaults = EssAsisConfig::default();
                    let dep_lik_phi = ea_spec.likelihood().depends_on_phi();
                    let audit_reserve = (n_chains as u64)
                        .saturating_mul(ess_asis_max_audit_evals_per_chain(d, n) as u64);
                    // Realistic expected cost per sweep per chain:
                    // ~4 ESS contractions per `f | φ` step + centered `φ | f` MH
                    // (1 Cholesky + optional likelihood) + non-centered `φ | ε` MH
                    // (1 Cholesky + 1 likelihood).
                    const EXPECTED_ESS_CONTRACTIONS_PER_STEP: u64 = 4;
                    let phi_c_cost_per_step = 1_u64 + u64::from(dep_lik_phi);
                    let phi_nc_cost_per_step = 2_u64;
                    let expected_evals_per_sweep = (ea_defaults.n_sub_sweeps.max(1) as u64)
                        .saturating_mul(
                            (ea_defaults.n_f_steps.max(1) as u64)
                                .saturating_mul(EXPECTED_ESS_CONTRACTIONS_PER_STEP)
                                .saturating_add(
                                    (ea_defaults.n_phi_centered_steps as u64)
                                        .saturating_mul(phi_c_cost_per_step),
                                )
                                .saturating_add(
                                    (ea_defaults.n_phi_noncentered_steps as u64)
                                        .saturating_mul(phi_nc_cost_per_step),
                                ),
                        );
                    let expected_ess_evals = (n_chains as u64).saturating_mul(
                        2_u64.saturating_add(
                            ((n_warmup.saturating_add(n)) as u64)
                                .saturating_mul(expected_evals_per_sweep),
                        ),
                    );
                    let min_required = probe_cost
                        .saturating_add(audit_reserve)
                        .saturating_add(expected_ess_evals);
                    let can_afford = cfg.max_evals == 0 || budget.remaining() >= min_required;
                    if !can_afford {
                        diag.notes.push(format!(
                            "Layer-2 ESS+ASIS skipped before certification: insufficient evaluation budget (remaining={}, expected_required={min_required})",
                            budget.remaining(),
                        ));
                    } else {
                        let ea_counter = EvalCounter::new();
                        let counted_peeled = Counted::new(&peeled_for_schur, &ea_counter);
                        if let Some(ea_model) =
                            EssAsisSpecModel::from_model_spec(&counted_peeled, d, ea_spec)
                        {
                            let (verified, probe_evals, cert_anchor) =
                                ea_model.certify_against_inner_with_anchor();
                            let cert_spent = ea_counter.total().max(probe_evals);
                            if cert_spent > 0 {
                                budget.add(cert_spent);
                            }
                            if let Some(anchor) =
                                cert_anchor.filter(|_| verified && ea_counter.n_faults() == 0)
                            {
                                let rem_for_ess = (cfg.max_evals > 0)
                                    .then(|| budget.remaining().saturating_sub(audit_reserve));
                                let ea_cfg = EssAsisConfig {
                                    n_chains,
                                    n_warmup,
                                    n_draws: n,
                                    seed: cfg.seed,
                                    parallel_chains: cfg.parallel_chains,
                                    max_evals: rem_for_ess,
                                    deadline: clock.deadline(cfg.max_seconds),
                                    ..ea_defaults
                                };
                                let prior_evals = budget.used();
                                let t_warm_start = clock.elapsed();
                                match run_ess_asis(&ea_model, &ea_cfg) {
                                    EssAsisRunOutcome::Sampled(ea_out) => {
                                        budget.add(ea_out.n_forward_evals);
                                        // Post-sampling oracle audit on released draws (including
                                        // extreme `||f||_inf` tail draws) before releasing chains.
                                        let pre_audit_counter = ea_counter.total();
                                        let pre_audit_faults = ea_counter.n_faults();
                                        let (audit_ok, audit_evals) = ea_model
                                            .audit_chains_against_inner(&ea_out.chains, anchor);
                                        let audit_spent = ea_counter
                                            .total()
                                            .saturating_sub(pre_audit_counter)
                                            .max(audit_evals);
                                        if audit_spent > 0 {
                                            budget.add(audit_spent);
                                        }
                                        if !audit_ok || ea_counter.n_faults() > pre_audit_faults {
                                            let mut ea_diag = diag.clone();
                                            ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                            ea_diag.whitebox_active = true;
                                            ea_diag.whitebox_affine_peeled =
                                                peeled_for_schur.has_affine_peel();
                                            ea_diag.ess_asis_active = true;
                                            ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(ea_out.warmup_probe.warmup_mean_f_lik_evals);
                                            ea_diag.warmup_draws_per_chain =
                                                ea_out.warmup_draws_per_chain;
                                            let warm_evals = prior_evals
                                                .saturating_add(ea_out.warmup_cholesky_evals)
                                                .saturating_add(ea_out.warmup_lik_evals);
                                            let total_evals = budget.used();
                                            ea_diag.warmup_evals = warm_evals;
                                            ea_diag.kernel_warmup_evals = ea_out
                                                .warmup_cholesky_evals
                                                .saturating_add(ea_out.warmup_lik_evals);
                                            ea_diag.sampling_evals =
                                                total_evals.saturating_sub(warm_evals);
                                            ea_diag.total_evals = total_evals;
                                            ea_diag.total_seconds = clock.elapsed();
                                            ea_diag.notes.push(
                                                "Layer-2 ESS+ASIS post-sampling oracle audit failed: sampled chains contradicted target density; discarding draws and abstaining"
                                                    .to_owned(),
                                            );
                                            return CascadeOutput {
                                                chains: Vec::new(),
                                                log_weights: None,
                                                integral_estimate: None,
                                                abstained: true,
                                                abstain_reason: Some(
                                                    "Layer-2 ESS+ASIS post-sampling oracle audit failed"
                                                        .to_owned(),
                                                ),
                                                diagnostics: ea_diag,
                                            };
                                        }

                                        let chains =
                                            peeled_for_schur.push_forward_chains(ea_out.chains);
                                        let mut ea_diag = diag.clone();
                                        ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                        ea_diag.whitebox_active = true;
                                        ea_diag.whitebox_affine_peeled =
                                            peeled_for_schur.has_affine_peel();
                                        ea_diag.ess_asis_active = true;
                                        ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                            Some(ea_out.warmup_probe.warmup_mean_f_lik_evals);
                                        ea_diag.warmup_draws_per_chain =
                                            ea_out.warmup_draws_per_chain;
                                        ea_diag.n_divergent = 0;
                                        ea_diag.n_max_treedepth = 0;
                                        ea_diag.log_z_lb = None;
                                        ea_diag.log_z_ub = None;
                                        let warm_evals = prior_evals
                                            .saturating_add(ea_out.warmup_cholesky_evals)
                                            .saturating_add(ea_out.warmup_lik_evals);
                                        let total_evals = budget.used();
                                        ea_diag.warmup_evals = warm_evals;
                                        ea_diag.kernel_warmup_evals = ea_out
                                            .warmup_cholesky_evals
                                            .saturating_add(ea_out.warmup_lik_evals);
                                        ea_diag.sampling_evals =
                                            total_evals.saturating_sub(warm_evals);
                                        ea_diag.total_evals = total_evals;
                                        let elapsed = clock.elapsed();
                                        let total_steps =
                                            (ea_out.warmup_draws_per_chain + n).max(1) as f64;
                                        let warm_share =
                                            (ea_out.warmup_draws_per_chain as f64) / total_steps;
                                        ea_diag.warmup_seconds =
                                            t_warm_start + (elapsed - t_warm_start) * warm_share;
                                        ea_diag.kernel_warmup_seconds =
                                            (elapsed - t_warm_start) * warm_share;
                                        ea_diag.total_seconds = elapsed;
                                        ea_diag.sampling_seconds =
                                            (elapsed - ea_diag.warmup_seconds).max(0.0);
                                        ea_diag.n_chains = chains.len();
                                        ea_diag.draws_per_chain =
                                            chains.first().map_or(0, Vec::len);
                                        ea_diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS (C3-A3) active: dim_phi={} dim_f={} warmup_mean_f_lik_evals={:.3} (<= {:.1}) prod_mean_f_lik_evals={:.3} acc_c={:.2} acc_nc={:.2} decided_in_warmup={}",
                                            ea_spec.phi_coords().len(),
                                            ea_spec.n_latent(),
                                            ea_out.warmup_probe.warmup_mean_f_lik_evals,
                                            ea_out.warmup_probe.threshold,
                                            ea_out.prod_mean_f_lik_evals,
                                            ea_out.phi_c_accept_rate,
                                            ea_out.phi_nc_accept_rate,
                                            ea_out.warmup_probe.decided_in_warmup,
                                        ));
                                        // Never claim direct closed-form exact `log_z` from
                                        // `EssAsis`; delegate honestly when `IntegralEstimate` is
                                        // requested (which verifies `ExactNorm` on `target`).
                                        let ie_rem = if cfg.max_evals == 0 {
                                            DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                                        } else {
                                            budget.remaining()
                                        };
                                        let integral_estimate = maybe_run_integral_estimate(
                                            target,
                                            &chains,
                                            cfg,
                                            ie_rem,
                                            &mut ea_diag,
                                        );
                                        ea_diag.total_seconds = clock.elapsed();
                                        return CascadeOutput {
                                            chains,
                                            log_weights: None,
                                            integral_estimate,
                                            abstained: false,
                                            abstain_reason: None,
                                            diagnostics: ea_diag,
                                        };
                                    }
                                    EssAsisRunOutcome::DeclinedInWarmup {
                                        reason,
                                        warmup_probe,
                                        warmup_evals,
                                        warmup_draws_per_chain,
                                    } => {
                                        if warmup_probe.warmup_mean_f_lik_evals.is_finite() {
                                            diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(warmup_probe.warmup_mean_f_lik_evals);
                                        }
                                        if warmup_evals > 0 {
                                            budget.add(warmup_evals);
                                        }
                                        let budget_or_deadline_gone = reason
                                            == EssAsisDeclineReason::BudgetOrDeadlineExhausted
                                            && ((cfg.max_evals > 0 && budget.remaining() == 0)
                                                || clock
                                                    .deadline(cfg.max_seconds)
                                                    .is_some_and(|dl| dl.passed()));
                                        if budget_or_deadline_gone {
                                            diag.kernel = Some(CascadeKernel::EssAsis);
                                            diag.warmup_draws_per_chain = warmup_draws_per_chain;
                                            diag.warmup_evals = budget.used();
                                            diag.kernel_warmup_evals = warmup_evals;
                                            diag.total_evals = budget.used();
                                            diag.total_seconds = clock.elapsed();
                                            diag.notes.push(format!(
                                                "Layer-2 ESS+ASIS aborted in warmup (decided_in_warmup={}): {reason}",
                                                warmup_probe.decided_in_warmup
                                            ));
                                            return CascadeOutput {
                                                chains: Vec::new(),
                                                log_weights: None,
                                                integral_estimate: None,
                                                abstained: true,
                                                abstain_reason: Some(format!(
                                                    "Layer-2 ESS+ASIS warmup aborted: {reason}"
                                                )),
                                                diagnostics: diag,
                                            };
                                        }
                                        diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS declined in warmup (decided_in_warmup={}, falling back to standard Cascade routing): {reason}",
                                            warmup_probe.decided_in_warmup
                                        ));
                                    }
                                    EssAsisRunOutcome::ProductionFailed {
                                        reason,
                                        warmup_probe,
                                        warmup_evals,
                                        prod_evals,
                                        warmup_draws_per_chain,
                                    } => {
                                        // Warmup passed and froze the `EssAsis` route; NEVER
                                        // silently discard production chains and re-route to
                                        // another kernel (would introduce trajectory-conditioned
                                        // selection bias). Abstain explicitly with full accounting.
                                        let total_ea_evals =
                                            warmup_evals.saturating_add(prod_evals);
                                        if total_ea_evals > 0 {
                                            budget.add(total_ea_evals);
                                        }
                                        let mut ea_diag = diag.clone();
                                        ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                        ea_diag.whitebox_active = true;
                                        ea_diag.whitebox_affine_peeled =
                                            peeled_for_schur.has_affine_peel();
                                        ea_diag.ess_asis_active = true;
                                        if warmup_probe.warmup_mean_f_lik_evals.is_finite() {
                                            ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(warmup_probe.warmup_mean_f_lik_evals);
                                        }
                                        ea_diag.warmup_draws_per_chain = warmup_draws_per_chain;
                                        ea_diag.warmup_evals =
                                            prior_evals.saturating_add(warmup_evals);
                                        ea_diag.kernel_warmup_evals = warmup_evals;
                                        ea_diag.sampling_evals = prod_evals;
                                        ea_diag.total_evals = budget.used();
                                        ea_diag.total_seconds = clock.elapsed();
                                        ea_diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS aborted in production (route frozen in warmup, refusing to re-route): {reason}"
                                        ));
                                        return CascadeOutput {
                                            chains: Vec::new(),
                                            log_weights: None,
                                            integral_estimate: None,
                                            abstained: true,
                                            abstain_reason: Some(format!(
                                                "Layer-2 ESS+ASIS production failure: {reason}"
                                            )),
                                            diagnostics: ea_diag,
                                        };
                                    }
                                }
                            } else {
                                diag.notes.push(format!(
                                    "Layer-2 ESS+ASIS declined: {} (falling back to standard Cascade routing)",
                                    EssAsisDeclineReason::CertificationProbeFailed
                                ));
                            }
                        }
                    }
                }
                Err(reason) => {
                    diag.notes
                        .push(format!("Layer-2 ESS+ASIS structurally excluded: {reason}"));
                }
            }
        }

        // Stage-0 / Layer-2 Tridiagonal Sparse-Gaussian Transport (`transport.sparse_gaussian`)
        // for stationary AR(1) stochastic-volatility latents (`map_backSolve_joint` +
        // `svPrecision_posDef`).
        if cfg.enable_sv_transport
            && sv_transport_env_enabled()
            && !peel_already_applied
            && let Some(sv_spec) = mg.sv_tridiag_transport.as_ref()
            && !sv_spec.requires_affine_peel
            && let Some(sv_pulled) = SvTridiagPulledTarget::try_new(target, sv_spec.clone())
        {
            diag.whitebox_active = true;
            diag.whitebox_sv_transport_active = true;
            diag.notes.push(format!(
                "Layer-2 {} active: ppl={} T={} param={:?} cert={}",
                sv_pulled.certificate().rule_id,
                mg.source_ppl,
                sv_pulled.n_steps(),
                sv_spec.parameterization,
                sv_pulled.certificate().theorem,
            ));
            let core = run_cascade_core(&sv_pulled, cfg, &budget, None, clock, diag);
            let mut diag = core.diagnostics;
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = maybe_run_mapped_with_frozen_transport(
                &sv_pulled,
                |u| sv_pulled.push_forward_draw(u),
                &core.chains,
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
                cfg,
                ie_rem,
                &mut diag,
            );
            let chains = sv_pulled.push_forward_chains(core.chains);
            let abstained = core.abstain_reason.is_some() || chains.is_empty();
            return CascadeOutput {
                chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }

        // Stage-0 / Layer-2 Lean-Backed `guarded` Semi-BYM2 Spatial Transport
        // (`transport.guarded_bym2`: `GuardedRoot`, `GuardedTransport`, `PriorWarps`),
        // cleanly gated by pilot `sd(log sigma) <= 0.25`.
        if cfg.enable_bym2_transport
            && bym2_transport_env_enabled()
            && !peel_already_applied
            && let Some(bym2_spec) = mg.bym2_guarded_transport.as_ref()
            && !bym2_spec.requires_affine_peel
            && (cfg.max_evals == 0 || budget.remaining() > 100)
        {
            match Bym2GuardedPulledTarget::try_calibrate_and_new(
                target,
                bym2_spec.clone(),
                MAX_PILOT_LOG_SIGMA_SD,
            ) {
                Bym2CalibrationOutcome::Active {
                    target: bym2_pulled,
                    pilot_evals,
                } => {
                    if pilot_evals > 0 {
                        budget.add(pilot_evals);
                    }
                    diag.whitebox_active = true;
                    diag.whitebox_bym2_transport_active = true;
                    diag.whitebox_bym2_pilot_log_sigma_sd = bym2_pulled.pilot_log_sigma_sd();
                    diag.notes.push(format!(
                        "Layer-2 {} active: ppl={} N={} beta_warp={} pilot_sd={:?} pilot_evals={} theorem={}",
                        bym2_pulled.rule_id(),
                        mg.source_ppl,
                        bym2_pulled.n_nodes(),
                        bym2_pulled.beta_warp_active(),
                        bym2_pulled.pilot_log_sigma_sd(),
                        pilot_evals,
                        bym2_pulled.theorem(),
                    ));
                    let core =
                        run_cascade_core(bym2_pulled.as_ref(), cfg, &budget, None, clock, diag);
                    let mut diag = core.diagnostics;
                    let ie_rem = if cfg.max_evals == 0 {
                        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                    } else {
                        budget.remaining()
                    };
                    let integral_estimate = maybe_run_mapped_with_frozen_transport(
                        bym2_pulled.as_ref(),
                        |u| bym2_pulled.push_forward_draw(u),
                        &core.chains,
                        core.frozen_transport.as_ref(),
                        core.frozen_z_chains.as_ref(),
                        cfg,
                        ie_rem,
                        &mut diag,
                    );
                    let chains = bym2_pulled.push_forward_chains(core.chains);
                    let abstained = core.abstain_reason.is_some() || chains.is_empty();
                    return CascadeOutput {
                        chains,
                        log_weights: core.log_weights,
                        integral_estimate,
                        abstained,
                        abstain_reason: core.abstain_reason,
                        diagnostics: diag,
                    };
                }
                Bym2CalibrationOutcome::Declined {
                    pilot_evals,
                    reason,
                    pilot_log_sigma_sd,
                } => {
                    if pilot_evals > 0 {
                        budget.add(pilot_evals);
                    }
                    diag.whitebox_bym2_pilot_log_sigma_sd = pilot_log_sigma_sd;
                    diag.notes.push(format!(
                        "Layer-2 transport.guarded_bym2 declined (fallback to baseline, pilot_evals={pilot_evals}): {reason}"
                    ));
                }
            }
        }

        // Pass 0 (Affine Peel) + Pass 1 (Structural Hierarchical Non-Centering / Funnel Bijection).
        let mut pulled = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            target,
            mg,
            cfg.enable_whitebox_peel,
            cfg.enable_whitebox_funnel,
            peel_already_applied,
        );
        let uniform_plates = if pulled.has_affine_peel() || !mg.requires_affine_peel {
            select_uniform_plate_blocks(mg, d)
        } else {
            None
        };
        if !pulled.is_identity() {
            diag.whitebox_active = true;
            diag.whitebox_affine_peeled = pulled.has_affine_peel();
            diag.whitebox_funnel_edges = pulled.n_funnel_edges();
            diag.notes.push(format!(
                "Layer-2 white-box active: ppl={} level={:?} peeled={} funnel_edges={} lse={}",
                mg.source_ppl,
                mg.lift_level,
                pulled.has_affine_peel(),
                pulled.n_funnel_edges(),
                mg.has_log_sum_exp
            ));
            let recenter: Option<Stage1RecenterFn<StructuralPulledTarget<'_, T>>> =
                if cfg.enable_group_whitening && pulled.n_funnel_edges() > 0 {
                    Some(group_whitening::whiten_groups)
                } else {
                    None
                };
            let core = run_cascade_core_mut(
                &mut pulled,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                recenter,
                diag,
            );
            let mut diag = core.diagnostics;
            diag.whitebox_group_whitened = pulled.n_whitened_children();
            if diag.whitebox_group_whitened > 0 {
                diag.notes.push(format!(
                    "Layer-2 white-box group whitening active: {}/{} children partially centered",
                    diag.whitebox_group_whitened,
                    pulled.n_funnel_edges()
                ));
            }
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = maybe_run_mapped_with_frozen_transport(
                &pulled,
                |v| pulled.push_forward_draw(v),
                &core.chains,
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
                cfg,
                ie_rem,
                &mut diag,
            );
            let chains = pulled.push_forward_chains(core.chains);
            let abstained = core.abstain_reason.is_some() || chains.is_empty();
            return CascadeOutput {
                chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }
        debug_assert!(
            !peel_already_applied,
            "peeled compiled target must always be wrapped by StructuralPulledTarget"
        );
        if uniform_plates.is_some() {
            let mut wrapped = RefTarget(target);
            let core = run_cascade_core_mut(
                &mut wrapped,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                None,
                diag,
            );
            let mut diag = core.diagnostics;
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = if let (Some(tf), Some(z_chains)) = (
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
            ) {
                maybe_run_frozen_transport_integral_estimate(
                    target, tf, z_chains, cfg, ie_rem, &mut diag,
                )
            } else {
                maybe_run_integral_estimate(target, &core.chains, cfg, ie_rem, &mut diag)
            };
            let abstained = core.abstain_reason.is_some() || core.chains.is_empty();
            return CascadeOutput {
                chains: core.chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }
    }

    // Layer-1 Black-Box fallback (no ModelGraph or no certified white-box passes).
    // When Adaptive-WALNUTS fitted and froze a warmup transport, evaluate `BridgeLogZ` in those
    // frozen `z`-coordinates via `FrozenPullbackTarget` (preserving exact `log Z` via mandatory
    // `+ log|det J_T(z)|` while dramatically cutting bridge variance on warped geometries).
    let core = run_cascade_core(target, cfg, &budget, None, clock, diag);
    let mut diag = core.diagnostics;
    let ie_rem = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        budget.remaining()
    };
    let integral_estimate = if let (Some(tf), Some(z_chains)) = (
        core.frozen_transport.as_ref(),
        core.frozen_z_chains.as_ref(),
    ) {
        maybe_run_frozen_transport_integral_estimate(target, tf, z_chains, cfg, ie_rem, &mut diag)
    } else {
        maybe_run_integral_estimate(target, &core.chains, cfg, ie_rem, &mut diag)
    };
    let abstained = core.abstain_reason.is_some() || core.chains.is_empty();
    CascadeOutput {
        chains: core.chains,
        log_weights: core.log_weights,
        integral_estimate,
        abstained,
        abstain_reason: core.abstain_reason,
        diagnostics: diag,
    }
}

/// Default maximum evaluation budget allocated to post-sampling cross-fitted bridge evidence.
const DEFAULT_INTEGRAL_ESTIMATE_BUDGET: u64 = 8_192;

/// Run frozen cross-fitted optimal bridge sampling + digital-shift RQMC integral estimation
/// strictly when `OutputContract::IntegralEstimate` is requested (gated by Anneal-verified
/// `v06_output_contract_allows_rqmc`).
fn maybe_run_integral_estimate<T: Target + Sync>(
    target: &T,
    chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let total_draws: usize = chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact(
            exact_guard,
            chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative(
            NormGuard::up_to_constant(&counted),
            chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes
                .push(format_integral_estimate_note(None, &summary));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` in permanently frozen transport `z`-coordinates via
/// [`FrozenPullbackTarget`] (`log p_Z(z) = log p(T(z)) + log|det J_T(z)|`), preserving exact
/// `log Z` while mapping moments back to original `x = T(z)` coordinates.
fn maybe_run_frozen_transport_integral_estimate<T: Target + Sync, F: FrozenDiffeomorphism>(
    target: &T,
    transport: &F,
    z_chains: &FrozenTransportCoords,
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    if z_chains.total_draws() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => {
            let pulled = FrozenPullbackTarget::from_norm_guard(exact_guard, transport);
            pulled
                .run_cross_fit_bridge_exact(z_chains, cfg.output_contract, cfg.seed, ie_budget)
                .map(ExactIntegralEstimate::into_summary)
        }
        Err(_) => {
            let pulled = FrozenPullbackTarget::new(&counted, transport);
            pulled
                .run_cross_fit_bridge_relative(z_chains, cfg.output_contract, cfg.seed, ie_budget)
                .map(RelativeIntegralEstimate::into_summary)
        }
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes.push(format_integral_estimate_note(
                Some("frozen-transport"),
                &summary,
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` on an outer diffeomorphism-wrapped target, composing any inner frozen
/// black-box transport `T_bb` (`z -> u`) when `Adaptive-WALNUTS` fitted one on top of the outer
/// white-box target (`u -> x`).
#[allow(clippy::too_many_arguments)]
fn maybe_run_mapped_with_frozen_transport<T: Target + Sync>(
    outer_pulled: &T,
    push_forward_outer: impl Fn(&[f64]) -> Vec<f64> + Sync,
    u_chains: &[Vec<Vec<f64>>],
    inner_transport: Option<&FrozenTransport>,
    inner_z_chains: Option<&FrozenTransportCoords>,
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    let Some((tf, z_chains)) = inner_transport.zip(inner_z_chains) else {
        return maybe_run_mapped_target_integral_estimate(
            outer_pulled,
            push_forward_outer,
            u_chains,
            cfg,
            rem_budget,
            diag,
        );
    };
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    if z_chains.total_draws() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let orig_dim = outer_pulled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(outer_pulled, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => {
            let composed = FrozenPullbackTarget::from_norm_guard(exact_guard, tf);
            composed
                .run_cross_fit_bridge_exact_with_moment_map(
                    z_chains,
                    cfg.output_contract,
                    cfg.seed,
                    ie_budget,
                    orig_dim,
                    |u| {
                        let x = push_forward_outer(u);
                        let m2 = x.iter().map(|v| v * v).collect();
                        Ok((x, m2))
                    },
                )
                .map(ExactIntegralEstimate::into_summary)
        }
        Err(_) => {
            let composed = FrozenPullbackTarget::new(&counted, tf);
            composed
                .run_cross_fit_bridge_relative_with_moment_map(
                    z_chains,
                    cfg.output_contract,
                    cfg.seed,
                    ie_budget,
                    orig_dim,
                    |u| {
                        let x = push_forward_outer(u);
                        let m2 = x.iter().map(|v| v * v).collect();
                        Ok((x, m2))
                    },
                )
                .map(RelativeIntegralEstimate::into_summary)
        }
    };
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes.push(format_integral_estimate_note(
                Some("orig-coord+frozen-transport"),
                &summary,
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` on any diffeomorphism-wrapped target, mapping moments back into
/// original coordinates via `push_forward`.
fn maybe_run_mapped_target_integral_estimate<T: Target + Sync>(
    pulled: &T,
    push_forward: impl Fn(&[f64]) -> Vec<f64> + Sync,
    v_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    diag: &mut CascadeDiagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let total_draws: usize = v_chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        rem_budget.min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let orig_dim = pulled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(pulled, &counter);
    let result = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact_mapped(
            exact_guard,
            v_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            orig_dim,
            |v| {
                let z = push_forward(v);
                let m2 = z.iter().map(|x| x * x).collect();
                Ok((z, m2))
            },
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(&counted),
            v_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            orig_dim,
            |v| {
                let z = push_forward(v);
                let m2 = z.iter().map(|x| x * x).collect();
                Ok((z, m2))
            },
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
            diag.notes
                .push(format_integral_estimate_note(Some("orig-coord"), &summary));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Push Rao-Blackwellized conditional moments `(E[u | u_core], Cov(u_elim | u_core))` back through
/// an optional leading affine peel into original `z`-coordinates `(E[z | u_core], E[z_j^2 | u_core])`.
fn push_forward_conditional_moments(
    mean_u: Vec<f64>,
    cov_elim: &[f64],
    elim_coords: &[usize],
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
) -> (Vec<f64>, Vec<f64>) {
    let d = mean_u.len();
    let b = elim_coords.len();
    if let Some(peel) = peeled.affine_peel() {
        let mut mean_z = vec![0.0_f64; d];
        let mut m2_z = vec![0.0_f64; d];
        for r in 0..d {
            let row_off = r * d;
            let mut m = 0.0_f64;
            for col in 0..d {
                m += peel.matrix_a_inv[row_off + col] * (mean_u[col] - peel.shift_b[col]);
            }
            let mut var_r = 0.0_f64;
            for i in 0..b {
                let ai = peel.matrix_a_inv[row_off + elim_coords[i]];
                if ai == 0.0 {
                    continue;
                }
                for j in 0..b {
                    let aj = peel.matrix_a_inv[row_off + elim_coords[j]];
                    var_r += ai * cov_elim[i * b + j] * aj;
                }
            }
            mean_z[r] = m;
            m2_z[r] = m * m + var_r;
        }
        (mean_z, m2_z)
    } else {
        let mut m2_u: Vec<f64> = mean_u.iter().map(|m| m * m).collect();
        for i in 0..b {
            m2_u[elim_coords[i]] += cov_elim[i * b + i];
        }
        (mean_u, m2_u)
    }
}

/// Run `IntegralEstimate` under any Layer-2 conditional-Gaussian collapse (Schur, Woodbury, or
/// uncollapsed-GP) using exact Rao-Blackwellized conditional moments `E[z | u_core]` and
/// `E[z_j^2 | u_core]` in full original `D`-dimensional coordinates.
///
/// Returns `(summary, core_evals_used)`.
#[allow(clippy::too_many_arguments)]
fn maybe_run_collapsed_integral_estimate<T, F>(
    collapsed: &T,
    label: &str,
    elim_coords: &[usize],
    conditional_moments: F,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &CascadeConfig,
    rem_budget: u64,
    inner_per_eval: u64,
    diag: &mut CascadeDiagnostics,
) -> (Option<IntegralEstimateSummary>, u64)
where
    T: Target + Sync,
    F: Fn(&[f64]) -> Option<(Vec<f64>, Vec<f64>)> + Sync,
{
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return (None, 0);
    }
    let total_draws: usize = core_chains.iter().map(Vec::len).sum();
    if total_draws < 8 {
        return (None, 0);
    }
    let ie_budget = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        (rem_budget / inner_per_eval.max(1)).min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return (None, 0);
    }
    let d = peeled.dim();
    let counter = EvalCounter::new();
    let counted = Counted::new(collapsed, &counter);
    let res = match NormGuard::<_, ExactNorm>::try_exact(&counted) {
        Ok(exact_guard) => run_cross_fit_bridge_exact_mapped(
            exact_guard,
            core_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            d,
            |u_core| {
                let (mean_u, cov_elim) = conditional_moments(u_core).ok_or_else(|| {
                    VNextError::Numerical(format!("{label} conditional moments failed"))
                })?;
                Ok(push_forward_conditional_moments(
                    mean_u,
                    &cov_elim,
                    elim_coords,
                    peeled,
                ))
            },
        )
        .map(ExactIntegralEstimate::into_summary),
        Err(_) => run_cross_fit_bridge_relative_mapped(
            NormGuard::up_to_constant(&counted),
            core_chains,
            cfg.output_contract,
            cfg.seed,
            ie_budget,
            d,
            |u_core| {
                let (mean_u, cov_elim) = conditional_moments(u_core).ok_or_else(|| {
                    VNextError::Numerical(format!("{label} conditional moments failed"))
                })?;
                Ok(push_forward_conditional_moments(
                    mean_u,
                    &cov_elim,
                    elim_coords,
                    peeled,
                ))
            },
        )
        .map(RelativeIntegralEstimate::into_summary),
    };
    let used = counter.total();
    match res {
        Ok(summary) => (Some(summary), used),
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            (None, used)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::oracle::NormalizationProvenance;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

    struct CorrelatedGaussian {
        dim: usize,
    }

    impl Target for CorrelatedGaussian {
        fn dim(&self) -> usize {
            self.dim
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut lp = 0.0;
            for j in 0..self.dim {
                let s = if j == 0 { 0.25 } else { 1.0 + 0.2 * (j as f64) };
                let inv_v = 1.0 / (s * s);
                lp -= 0.5 * x[j] * x[j] * inv_v;
                grad[j] = -x[j] * inv_v;
            }
            lp
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    struct SymmetricBimodal {
        dim: usize,
        shift: f64,
    }

    impl Target for SymmetricBimodal {
        fn dim(&self) -> usize {
            self.dim
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let d0_p = x[0] - self.shift;
            let d0_m = x[0] + self.shift;
            let mut rest = 0.0;
            for j in 1..self.dim {
                rest -= 0.5 * x[j] * x[j];
                grad[j] = -x[j];
            }
            let lp_p = -0.5 * d0_p * d0_p;
            let lp_m = -0.5 * d0_m * d0_m;
            let m = lp_p.max(lp_m);
            let wp = (lp_p - m).exp();
            let wm = (lp_m - m).exp();
            let denom = wp + wm;
            grad[0] = (-d0_p * wp - d0_m * wm) / denom;
            m + denom.ln() + rest
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    struct RosenbrockBanana;

    impl Target for RosenbrockBanana {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 4];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let a = x[0];
            let b = x[1] - 0.5 * (a * a - 1.0);
            let lp = -0.5 * a * a - 2.0 * b * b - 0.5 * x[2] * x[2] - 0.5 * x[3] * x[3];
            grad[0] = -a + 4.0 * b * a;
            grad[1] = -4.0 * b;
            grad[2] = -x[2];
            grad[3] = -x[3];
            lp
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    struct CenteredFunnel {
        k: usize,
    }

    impl Target for CenteredFunnel {
        fn dim(&self) -> usize {
            1 + self.k
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let log_tau = x[0];
            let inv_s2 = (-2.0 * log_tau).exp();
            let mut lp = -0.5 * log_tau * log_tau;
            let mut sum_sq = 0.0;
            for j in 1..=self.k {
                sum_sq += x[j] * x[j];
                lp -= 0.5 * x[j] * x[j] * inv_s2 + log_tau;
                grad[j] = -x[j] * inv_s2;
            }
            grad[0] = -log_tau + sum_sq * inv_s2 - (self.k as f64);
            lp
        }
    }

    #[test]
    fn v06_routes_gaussian_to_row_mhmc_cleanly() {
        let target = CorrelatedGaussian { dim: 6 };
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 42,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::RowMhmc));
        assert!(out.diagnostics.constant_hessian);
        assert!(out.integral_estimate.is_none());
        assert_eq!(out.n_chains(), 2);
        assert_eq!(out.draws_per_chain(), 80);
        assert!(out.log_weights.is_none());
    }

    /// Equal mixture of Gaussians `N(m_k, diag s_k^2)`.
    struct GaussianMixture(Vec<(Vec<f64>, Vec<f64>)>);

    impl Target for GaussianMixture {
        fn dim(&self) -> usize {
            self.0[0].0.len()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; x.len()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let logs: Vec<f64> = self
                .0
                .iter()
                .map(|(m, s)| {
                    let z = x.iter().zip(m).zip(s).map(|((x, m), s)| (x - m) / s);
                    -0.5 * z.map(|z| z * z).sum::<f64>() - s.iter().map(|s| s.ln()).sum::<f64>()
                })
                .collect();
            let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logs.iter().map(|l| (l - top).exp()).sum();
            grad.fill(0.0);
            for ((m, s), l) in self.0.iter().zip(&logs) {
                let share = (l - top).exp() / total;
                for i in 0..x.len() {
                    grad[i] -= share * (x[i] - m[i]) / (s[i] * s[i]);
                }
            }
            top + total.ln()
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    fn run_mixture(parts: &[(&[f64], &[f64])], enable_symmetry: bool) -> CascadeOutput {
        let parts = parts.iter().map(|(m, s)| (m.to_vec(), s.to_vec()));
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            enable_symmetry,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&GaussianMixture(parts.collect()), &cfg);
        assert!(!out.abstained);
        out
    }

    /// Share of each chain where `hit` holds.
    fn shares(out: &CascadeOutput, hit: impl Fn(&[f64]) -> bool) -> Vec<f64> {
        let share = |c: &Vec<Vec<f64>>| c.iter().filter(|x| hit(x)).count() as f64 / c.len() as f64;
        out.chains.iter().map(share).collect()
    }

    #[test]
    fn v06_samples_one_of_two_mirrored_basins_and_spreads_the_draws() {
        let target = SymmetricBimodal { dim: 4, shift: 5.0 };
        let base_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        // Default routing unfolds the symmetric orbit into `FrozenStudentImh` on clean low-D
        // light-tailed symmetric mixtures while preserving exact 50/50 mode balance.
        let imh_out = run_cascade(&target, &base_cfg);
        assert!(!imh_out.abstained);
        assert_eq!(
            imh_out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh)
        );
        assert_eq!(imh_out.diagnostics.n_basins_effective, 1);
        for share in shares(&imh_out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        // When `AdaptiveWalnuts` is selected, it samples one folded copy and spreads draws.
        let aw_cfg = CascadeConfig {
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..base_cfg.clone()
        };
        let out = run_cascade(&target, &aw_cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
        assert_eq!(out.diagnostics.n_basins_effective, 1);
        assert!(out.diagnostics.symmetry_spread);
        for share in shares(&out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        // Without symmetry, the basins are two.
        let cfg = CascadeConfig {
            enable_symmetry: false,
            ..base_cfg
        };
        let out = run_cascade(&target, &cfg);
        assert!(matches!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh | CascadeKernel::MultiChartBridge)
        ));
        assert!(out.diagnostics.n_basins_effective >= 2);
    }

    /// Two components with a location and a scale each, as in a mixture model: exchanging the
    /// labels exchanges the coordinates in pairs.
    #[test]
    fn v06_covers_both_labellings_of_a_mixture() {
        let parts: [(&[f64], &[f64]); 2] = [
            (&[-4.0, 4.0, 1.0, 2.5], &[0.4, 0.6, 0.2, 0.3]),
            (&[4.0, -4.0, 2.5, 1.0], &[0.6, 0.4, 0.3, 0.2]),
        ];
        // Default routing unfolds the symmetric orbit into `FrozenStudentImh` with exact balance.
        let out = run_mixture(&parts, true);
        assert!(matches!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh | CascadeKernel::AdaptiveWalnuts)
        ));
        for share in shares(&out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        // A labelling is exchanged as a whole.
        let whole = |x: &[f64]| (x[0] > 0.0) == (x[1] < 0.0) && (x[0] > 0.0) == (x[2] > x[3]);
        assert!(shares(&out, whole).iter().all(|&s| s > 0.99));

        // Explicit `AdaptiveWalnuts` path also covers both labellings via symmetry spreading.
        let aw_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            enable_symmetry: true,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let aw_parts = parts
            .iter()
            .map(|&(m, s)| (m.to_vec(), s.to_vec()))
            .collect();
        let aw_out = run_cascade(&GaussianMixture(aw_parts), &aw_cfg);
        assert!(!aw_out.abstained);
        assert_eq!(
            aw_out.diagnostics.kernel,
            Some(CascadeKernel::AdaptiveWalnuts)
        );
        assert!(aw_out.diagnostics.symmetry_spread);
        for share in shares(&aw_out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        assert!(shares(&aw_out, whole).iter().all(|&s| s > 0.99));
    }

    #[test]
    fn v06_keeps_basins_that_no_symmetry_relates() {
        let parts: [(&[f64], &[f64]); 2] = [
            (&[5.0, 1.0, 0.0], &[1.0, 0.8, 1.2]),
            (&[-5.0, -1.0, 2.0], &[0.8, 1.2, 1.0]),
        ];
        let with = run_mixture(&parts, true);
        assert!(matches!(
            with.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh | CascadeKernel::MultiChartBridge)
        ));
        assert_eq!(with.diagnostics.n_basins_effective, 2);
        assert!(!with.diagnostics.symmetry_spread);
        assert_eq!(with.chains, run_mixture(&parts, false).chains);
    }

    /// A basin of its own mirror image, and one that has another. Two thirds of the mass lie in
    /// the pair, although the draws may come from one of its copies only.
    #[test]
    fn v06_weighs_basins_with_all_their_copies() {
        for seed in [1, 2, 7] {
            let parts = [[0.0, -7.0], [6.0, 4.0], [-6.0, 4.0]];
            let parts = parts.iter().map(|m| (m.to_vec(), vec![0.7; 2])).collect();
            let cfg = CascadeConfig {
                n_chains: 2,
                draws_per_chain: 500,
                seed,
                parallel_chains: false,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&GaussianMixture(parts), &cfg);
            assert!(out.diagnostics.symmetry_ln_order > 0.0);
            assert!(
                out.diagnostics.symmetry_spread
                    || out.diagnostics.kernel == Some(CascadeKernel::FrozenStudentImh)
            );
            let (up, right) = (shares(&out, |x| x[1] > 0.0), shares(&out, |x| x[0] > 3.0));
            for (up, right) in up.iter().zip(&right) {
                assert!((up - 2.0 / 3.0).abs() < 0.07, "{seed}: {up}");
                assert!((right - 1.0 / 3.0).abs() < 0.07, "{seed}: {right}");
            }
        }
    }

    /// A tilt that hides near the mirror axis, and a constant of a size that would hide it anywhere.
    #[test]
    fn v06_ignores_the_additive_constant() {
        struct Tilted(f64);
        impl Target for Tilted {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.log_density_grad(x, &mut [0.0])
            }
            fn log_density_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
                let (a, t) = (x[0], (1e6 * x[0].powi(3)).tanh());
                g[0] = -a.powi(3) + 4.0 * a + 3e6 * a * a * (1.0 - t * t);
                -0.25 * (a * a - 4.0).powi(2) + t + self.0
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }
        for constant in [0.0, -1e9] {
            let cfg = CascadeConfig {
                n_chains: 2,
                draws_per_chain: 400,
                seed: 7,
                parallel_chains: false,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&Tilted(constant), &cfg);
            assert!(!out.diagnostics.symmetry_spread);
            // e / (e + 1/e)
            for share in shares(&out, |x| x[0] > 0.0) {
                assert!((share - 0.88).abs() < 0.06, "{constant}: {share}");
            }
        }
    }

    /// Even in the first coordinate up to 2.5, but not beyond, which a few points miss.
    struct AlmostEven;

    impl Target for AlmostEven {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.log_density_grad(x, &mut [0.0; 2])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let past = (x[0] - 2.5).max(0.0);
            let r = (1.0 + x[0] * x[0]).sqrt();
            grad[0] = -x[0] / r - 6.0 * past * past;
            grad[1] = 1.0 - x[1];
            -r - 0.5 * (x[1] - 1.0).powi(2) - 2.0 * past.powi(3)
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    #[test]
    fn v06_repeats_the_run_if_the_draws_refute_a_symmetry() {
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&AlmostEven, &cfg);
        let note = |s: &str| out.diagnostics.notes.iter().any(|n| n.contains(s));
        assert!(note("repeated without it"), "{:?}", out.diagnostics.notes);
        assert!(!out.abstained && !out.diagnostics.symmetry_spread);
        assert!(out.diagnostics.symmetry_ln_order == 0.0 && out.diagnostics.symmetry_evals == 0);
        assert_eq!(out.draws_per_chain(), 400);
        let (low, high) = (|x: &[f64]| x[0] < -3.0, |x: &[f64]| x[0] > 3.0);
        let total = |v: Vec<f64>| v.iter().sum::<f64>();
        assert!(total(shares(&out, low)) > total(shares(&out, high)));
    }

    /// Two kinds of basin, each with a mirror image: neither kind may be lost.
    #[test]
    fn v06_folds_only_the_copies() {
        let out = run_mixture(
            &[
                (&[6.0, 0.0], &[1.0, 1.0]),
                (&[-6.0, 0.0], &[1.0, 1.0]),
                (&[6.0, 9.0], &[1.0, 1.0]),
                (&[-6.0, 9.0], &[1.0, 1.0]),
            ],
            true,
        );
        assert_eq!(out.diagnostics.n_basins_effective, 2);
        let chain_mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
        for hit in [|x: &[f64]| x[0] > 0.0, |x: &[f64]| x[1] > 4.5] {
            let share = chain_mean(shares(&out, hit));
            assert!((share - 0.5).abs() < 0.12, "{share}");
        }
    }

    #[test]
    fn v06_runs_adaptive_walnuts_on_curved_banana_with_zero_divergences() {
        let target = RosenbrockBanana;
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 120,
            seed: 19,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
        assert_eq!(
            out.diagnostics.output_contract,
            OutputContract::IndependentBatch
        );
        assert!(out.log_weights.is_none());
        assert!(out.integral_estimate.is_none());
        assert_eq!(out.diagnostics.n_divergent, 0);
        assert_eq!(out.n_chains(), 2);
        assert_eq!(out.draws_per_chain(), 120);
        assert!(out.flat_draws().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn v06_whitebox_flattens_centered_funnel_and_supports_integral_estimate_contract() {
        let target = CenteredFunnel { k: 4 };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let lt = g.var(blk, 0);
        g.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt),
        )
        .unwrap();
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(mg.funnel_edges.len(), 4);

        let cfg_schur = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out_schur = run_cascade_with_model(&target, Some(&mg), &cfg_schur);
        assert!(!out_schur.abstained);
        assert!(out_schur.diagnostics.whitebox_active);
        assert_eq!(out_schur.diagnostics.whitebox_schur_eliminated, 4);
        assert_eq!(out_schur.diagnostics.n_divergent, 0);
        let ie_schur = out_schur
            .integral_estimate
            .as_ref()
            .expect("IntegralEstimate summary must be populated under Schur");
        assert!(ie_schur.log_z_hat.is_finite());
        assert!(ie_schur.log_z_mcse.is_finite() && ie_schur.log_z_mcse >= 0.0);
        assert!(ie_schur.kish_ess > 50.0);
        // Astra P1.5: 5D Schur IntegralEstimate MUST return 5D original-coordinate moments!
        assert_eq!(ie_schur.mean_estimate.len(), 5);
        assert_eq!(ie_schur.second_moment_estimate.len(), 5);
        // Astra P1.6: CenteredFunnel has Unknown normalization provenance.
        assert_eq!(
            ie_schur.normalization_provenance,
            NormalizationProvenance::Unknown
        );
        assert!(!ie_schur.is_absolute_evidence);
        assert!(ie_schur.absolute_log_z_hat.is_none());

        let cfg = CascadeConfig {
            enable_whitebox_schur: false,
            ..cfg_schur
        };
        let out = run_cascade_with_model(&target, Some(&mg), &cfg);
        assert!(!out.abstained);
        assert!(out.diagnostics.whitebox_active);
        assert_eq!(out.diagnostics.whitebox_funnel_edges, 4);
        assert_eq!(out.diagnostics.n_divergent, 0);
        let ie = out
            .integral_estimate
            .as_ref()
            .expect("IntegralEstimate summary must be populated");
        assert!(ie.log_z_hat.is_finite());
        assert!(ie.log_z_mcse.is_finite() && ie.log_z_mcse >= 0.0);
        assert!(ie.kish_ess > 50.0);
        assert_eq!(ie.mean_estimate.len(), 5);
    }

    #[test]
    fn adversarial_disabled_affine_peel_invalidates_post_peel_schur_certificate() {
        // Astra P0.2: With `enable_whitebox_peel = false`, a ModelGraph whose Schur block
        // requires affine peeling MUST NOT apply that post-peel certificate to raw `z` coords.
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let u0 = g.var(blk, 0);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        for j in 1..5 {
            g.add_factor(
                format!("p{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), u0.clone().exp()],
            )
            .unwrap();
        }
        let mut mg = ModelGraph::from_factor_graph("test", g);
        // Construct a swapped-coordinate affine peel (`u = P z`, swapping 0 and 4).
        let mut mat = vec![0.0; 25];
        let perm = [4, 1, 2, 3, 0];
        for (r, &c) in perm.iter().enumerate() {
            mat[r * 5 + c] = 1.0;
        }
        mg.affine_peel = Some(numenomics_ir::AffinePeel {
            dim: 5,
            matrix_a: mat.clone(),
            matrix_a_inv: mat,
            shift_b: vec![0.0; 5],
            log_abs_det_a: 0.0,
            peeled_var: "u".to_owned(),
        });
        mg.requires_affine_peel = true;
        for b in &mut mg.schur_blocks {
            b.requires_affine_peel = true;
        }
        for e in &mut mg.funnel_edges {
            e.requires_affine_peel = true;
        }

        // Swapped-coordinate funnel target: z[4] is the scale parent in raw z coordinates.
        struct SwappedFunnel;
        impl Target for SwappedFunnel {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, z: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(z, &mut g)
            }
            fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
                let lt = z[4];
                let inv_s2 = (-2.0 * lt).exp();
                let mut lp = -0.5 * lt * lt;
                let mut glt = -lt;
                for &j in &[1, 2, 3, 0] {
                    lp -= 0.5 * z[j] * z[j] * inv_s2 + lt;
                    glt += z[j] * z[j] * inv_s2 - 1.0;
                    grad[j] = -z[j] * inv_s2;
                }
                grad[4] = glt;
                lp
            }
        }

        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 5,
            parallel_chains: false,
            enable_whitebox_peel: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&SwappedFunnel, Some(&mg), &cfg);
        assert!(
            !out.diagnostics.whitebox_active,
            "post-peel Schur/funnel must be invalidated when affine peel is disabled"
        );
        assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
        assert_eq!(out.diagnostics.whitebox_funnel_edges, 0);
    }

    #[test]
    fn adversarial_dplr_low_dim_no_panic_with_dense_disabled() {
        // Astra P1.8: DPLR must never panic for d = 2..=8 with `allow_dense_metric = false`.
        for dim in 2..=8 {
            let target = CorrelatedGaussian { dim };
            let cfg = CascadeConfig {
                n_chains: 2,
                draws_per_chain: 60,
                seed: 100 + dim as u64,
                parallel_chains: false,
                allow_dense_metric: false,
                force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            assert!(!out.abstained, "d={dim} unexpectedly abstained");
            assert_eq!(out.diagnostics.kernel, Some(CascadeKernel::AdaptiveWalnuts));
        }
    }

    #[test]
    fn adversarial_forced_row_mhmc_respects_hard_max_evals() {
        // Helium #1 P1-3: forced ROW-MHMC with small max_evals must NEVER forward 0 to v0.5.
        for cap in [32usize, 512, 1000] {
            let target = CorrelatedGaussian { dim: 6 };
            let cfg = CascadeConfig {
                max_evals: cap,
                n_chains: 2,
                draws_per_chain: 80,
                seed: 23,
                parallel_chains: false,
                force_kernel: Some(CascadeKernel::RowMhmc),
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            assert!(
                out.diagnostics.total_evals <= cap as u64,
                "cap={cap}: total_evals={} exceeded hard cap",
                out.diagnostics.total_evals
            );
        }
    }

    #[test]
    fn adversarial_schur_lift_failure_abstains_instead_of_dropping_draws() {
        use core::sync::atomic::AtomicUsize;

        let base = CenteredFunnel { k: 4 };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let lt = g.var(blk, 0);
        g.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt),
        )
        .unwrap();
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        // Baseline run establishes the exact total evaluation count (including the 40 final lifts).
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IndependentBatch,
            // The fault is injected by call number on the target itself, so the sampler has to
            // run on it; a compiled density would replace nearly all of those calls.
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let ib_ok = run_cascade_with_model(&base, Some(&mg), &cfg);
        assert!(!ib_ok.abstained);
        assert_eq!(ib_ok.diagnostics.whitebox_schur_eliminated, 4);
        assert_eq!(ib_ok.n_chains(), 2);
        assert_eq!(ib_ok.draws_per_chain(), 20);
        let ib_total = ib_ok.diagnostics.total_evals as usize;
        assert!(ib_total > 40);

        // Wrapper that fails strictly during the production Schur lift phase (leaving >= 2 draws
        // per chain if failed lifts were silently dropped).
        struct FailLiftAt {
            inner: CenteredFunnel,
            calls: AtomicUsize,
            fail_call: usize,
        }
        impl Target for FailLiftAt {
            fn dim(&self) -> usize {
                self.inner.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.log_density(x)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let idx = self.calls.fetch_add(1, Ordering::Relaxed);
                if idx == self.fail_call {
                    grad.fill(f64::NAN);
                    return f64::NEG_INFINITY;
                }
                self.inner.log_density_grad(x, grad)
            }
        }

        // Fail 10th-from-last call (strictly inside the 40-draw lift loop).
        let failing = FailLiftAt {
            inner: CenteredFunnel { k: 4 },
            calls: AtomicUsize::new(0),
            fail_call: ib_total - 10,
        };
        let fail_out = run_cascade_with_model(&failing, Some(&mg), &cfg);
        assert!(
            fail_out.abstained,
            "lift failure must abstain rather than silently dropping a draw"
        );
        assert!(
            fail_out
                .abstain_reason
                .as_deref()
                .is_some_and(|r| r.contains("conditional lift failed")),
            "unexpected abstain_reason: {:?}",
            fail_out.abstain_reason
        );
        assert_eq!(fail_out.chains.len(), 0);
        assert_eq!(fail_out.diagnostics.n_chains, 0);
        assert_eq!(fail_out.diagnostics.draws_per_chain, 0);
        assert!(fail_out.integral_estimate.is_none());
    }

    #[test]
    fn adversarial_huge_mean_shift_never_silently_truncates_core_marginal() {
        // Astra follow-up finding #1: u ~ N(0, 1), w_i | u ~ N(2^33 * u^2, 1), i = 1..=4.
        // The true marginal on u is standard normal. Previously, failed symbolic verification
        // still admitted ExactSecant (0 precision parents), and the secant guard returned -inf
        // without incrementing stationarity_failures, silently truncating |u| <= 0.22897.
        struct HugeQuadraticMeanShift;
        impl HugeQuadraticMeanShift {
            const SCALE: f64 = (1_u64 << 33) as f64;
        }
        impl Target for HugeQuadraticMeanShift {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let mu = Self::SCALE * u * u;
                let dmu = 2.0 * Self::SCALE * u;
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 1..5 {
                    let r = x[i] - mu;
                    lp -= 0.5 * r * r;
                    gu += r * dmu;
                    grad[i] = -r;
                }
                grad[0] = gu;
                lp
            }
        }

        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let u0 = g.var(blk, 0);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        let mu = Expr::c(HugeQuadraticMeanShift::SCALE) * u0.clone() * u0;
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), mu.clone(), Expr::c(1.0)],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(mg.schur_blocks.len(), 1);
        assert_eq!(mg.schur_blocks[0].prec_parent_core_indices.len(), 0);

        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 11,
            parallel_chains: false,
            // Keep Schur on the target; its values are too large to certify a lift.
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&HugeQuadraticMeanShift, Some(&mg), &cfg);
        assert_eq!(
            out.diagnostics.whitebox_schur_eliminated, 0,
            "failed symbolic probe must refuse to admit the unreliable secant route"
        );
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.contains("refusing unreliable secant route")),
            "expected refusal note, got: {:?}",
            out.diagnostics.notes
        );

        // Even when `diag_prec_exprs` is absent (no setup probe), a runtime secant rejection
        // MUST record recovery_failures and abort Schur rather than silently truncating |u|.
        let mut mg_no_sym = mg;
        mg_no_sym.schur_blocks[0].diag_prec_exprs = None;
        let out_no_sym = run_cascade_with_model(&HugeQuadraticMeanShift, Some(&mg_no_sym), &cfg);
        assert_eq!(
            out_no_sym.diagnostics.whitebox_schur_eliminated, 0,
            "runtime secant recovery failure must abort Schur rather than silently truncating"
        );
        assert!(
            out_no_sym
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("Layer-2 Schur aborted after")),
            "expected recovery-failure fallback note, got: {:?}",
            out_no_sym.diagnostics.notes
        );
    }

    #[test]
    fn adversarial_symbolic_precision_overflow_never_silently_truncates() {
        // Astra re-audit blocker: u ~ N(0, 1), w_i | u ~ N(0, exp(s(u))^2), i = 1..=4 with
        // s(u) = -400 / (1 + exp(10 * (u + shift))). Tests both:
        //   - `raw_nan_grad = true`: `grad[i] = -w * inv_var` gives `0.0 * inf = NaN`, caught by
        //     `Counted::log_density_grad` via `inner_counter.n_faults()`.
        //   - `raw_nan_grad = false`: zero-guarded `grad[i] = 0.0` at `w = 0`, caught directly
        //     by `eval_symbolic_diag_fast` via `schur.recovery_failures()`.
        struct SymbolicOverflowTarget {
            shift: f64,
            slope: f64,
            raw_nan_grad: bool,
        }
        impl SymbolicOverflowTarget {
            fn log_std_and_deriv(&self, u: f64) -> (f64, f64) {
                let z = self.slope * (u + self.shift);
                let ez = z.exp();
                let denom = 1.0 + ez;
                let s = -400.0 / denom;
                let ds = if ez.is_finite() {
                    400.0 * self.slope * ez / (denom * denom)
                } else {
                    0.0
                };
                (s, ds)
            }
        }
        impl Target for SymbolicOverflowTarget {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let (s, ds) = self.log_std_and_deriv(u);
                let inv_var = (-2.0 * s).exp();
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 1..5 {
                    let w = x[i];
                    let q = if w == 0.0 { 0.0 } else { w * w * inv_var };
                    lp += -0.5 * q - s;
                    gu += (q - 1.0) * ds;
                    grad[i] = if !self.raw_nan_grad && w == 0.0 {
                        0.0
                    } else {
                        -w * inv_var
                    };
                }
                grad[0] = gu;
                lp
            }
        }

        let build_mg = |shift: f64, slope: f64| {
            let mut g = FactorGraph::new();
            let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
            let u0 = g.var(blk, 0);
            g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
                .unwrap();
            let z = Expr::c(slope) * (u0 + Expr::c(shift));
            let s = Expr::c(-400.0) / (Expr::c(1.0) + Expr::exp(z));
            let sigma = Expr::exp(s);
            for j in 1..=4 {
                g.add_factor(
                    format!("child_{j}"),
                    FactorKind::Normal,
                    &[g.var(blk, j), Expr::c(0.0), sigma.clone()],
                )
                .unwrap();
            }
            let mg = ModelGraph::from_factor_graph("sym_overflow", g);
            assert_eq!(mg.schur_blocks.len(), 1);
            assert!(mg.schur_blocks[0].diag_prec_exprs.is_some());
            mg
        };

        // Case 1 (shift = 1.0, slope = 10.0, exact Astra reproducer): overflow occurs around
        // u < -1.20627. Must abort Schur for BOTH raw `0*inf=NaN` gradients (Counted fault)
        // and zero-guarded gradients (symbolic recovery failure) under both output contracts.
        let mg_core = build_mg(1.0, 10.0);
        for raw_nan_grad in [true, false] {
            let target_core = SymbolicOverflowTarget {
                shift: 1.0,
                slope: 10.0,
                raw_nan_grad,
            };
            for contract in [
                OutputContract::IndependentBatch,
                OutputContract::IntegralEstimate,
            ] {
                let cfg = CascadeConfig {
                    n_chains: 2,
                    draws_per_chain: 100,
                    seed: 11,
                    parallel_chains: false,
                    output_contract: contract,
                    // Keep Schur on the target; its values are too large to certify a lift.
                    enable_compiled_density: false,
                    ..CascadeConfig::default()
                };
                let out = run_cascade_with_model(&target_core, Some(&mg_core), &cfg);
                assert_eq!(
                    out.diagnostics.whitebox_schur_eliminated, 0,
                    "symbolic precision overflow (raw_nan_grad={raw_nan_grad}, {contract:?}) must abort Schur"
                );
                assert!(
                    out.diagnostics
                        .notes
                        .iter()
                        .any(|n| n.contains("Layer-2 Schur aborted after")),
                    "expected Schur abort note (raw_nan_grad={raw_nan_grad}, {contract:?}), got: {:?}",
                    out.diagnostics.notes
                );
            }
        }

        // Case 2: Deterministically inject a Counted oracle NaN-gradient fault strictly during
        // the post-sampling IntegralEstimate stage (after core sampling and conditional lifts
        // have succeeded with Schur active). Verify that the post-estimation guard abstains,
        // clears chains and integral_estimate, and omits the misleading logZ success note.
        struct DelayedFaultTarget {
            inner: CenteredFunnel,
            calls: AtomicU64,
            fault_at: u64,
        }
        impl Target for DelayedFaultTarget {
            fn dim(&self) -> usize {
                self.inner.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.inner.log_density(x)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                let lp = self.inner.log_density_grad(x, grad);
                if n == self.fault_at {
                    grad[1] = f64::NAN;
                }
                lp
            }
        }
        let mut g_ie = FactorGraph::new();
        let blk_ie = g_ie
            .add_block("u", VarType::Continuous, &[5], false)
            .unwrap();
        let lt_ie = g_ie.var(blk_ie, 0);
        g_ie.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt_ie),
        )
        .unwrap();
        for j in 1..=4 {
            g_ie.add_factor(
                format!("x_{j}"),
                FactorKind::Normal,
                &[g_ie.var(blk_ie, j), Expr::c(0.0), Expr::exp(lt_ie.clone())],
            )
            .unwrap();
        }
        let mg_ie = ModelGraph::from_factor_graph("delayed_fault_funnel", g_ie);
        let baseline_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IndependentBatch,
            // The fault is injected by call number on the target itself, so the sampler has to
            // run on it; a compiled density would replace nearly all of those calls.
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let baseline_out = run_cascade_with_model(
            &DelayedFaultTarget {
                inner: CenteredFunnel { k: 4 },
                calls: AtomicU64::new(0),
                fault_at: u64::MAX,
            },
            Some(&mg_ie),
            &baseline_cfg,
        );
        assert_eq!(baseline_out.diagnostics.whitebox_schur_eliminated, 4);
        assert!(!baseline_out.abstained);

        let ie_cfg = CascadeConfig {
            output_contract: OutputContract::IntegralEstimate,
            ..baseline_cfg
        };
        let out_ie = run_cascade_with_model(
            &DelayedFaultTarget {
                inner: CenteredFunnel { k: 4 },
                calls: AtomicU64::new(0),
                fault_at: baseline_out.diagnostics.total_evals + 5,
            },
            Some(&mg_ie),
            &ie_cfg,
        );
        assert_eq!(
            out_ie.diagnostics.whitebox_schur_eliminated, 4,
            "delayed fault must trigger during integral-estimation stage with Schur active (notes={:?})",
            out_ie.diagnostics.notes
        );
        assert!(
            out_ie.abstained,
            "integral-stage symbolic overflow must abstain rather than return biased logZ"
        );
        assert!(out_ie.integral_estimate.is_none());
        assert_eq!(out_ie.chains.len(), 0);
        assert!(
            !out_ie
                .diagnostics
                .notes
                .iter()
                .any(|n| n.starts_with("IntegralEstimate (Schur orig-coord")),
            "discarded integral estimate must not leave a misleading success note: {:?}",
            out_ie.diagnostics.notes
        );
        assert!(
            out_ie
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("during post-sampling stage")),
            "expected post-sampling abort note, got: {:?}",
            out_ie.diagnostics.notes
        );
    }

    #[test]
    fn adversarial_exhausted_scout_never_fabricates_multimodal_valley() {
        // Astra regression probe #3: 32D isotropic Gaussian with variance 1e6, seed 42,
        // max_evals = 7. Refused midpoint evaluations from an exhausted BudgetedTarget
        // must never be interpreted as deep multimodal valleys.
        struct WideGaussian32D;
        impl Target for WideGaussian32D {
            fn dim(&self) -> usize {
                32
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * 1e-6 * x.iter().map(|v| v * v).sum::<f64>()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let mut sum_sq = 0.0;
                for (g, &v) in grad.iter_mut().zip(x.iter()) {
                    sum_sq += v * v;
                    *g = -1e-6 * v;
                }
                -0.5 * 1e-6 * sum_sq
            }
        }
        let cfg = CascadeConfig {
            max_evals: 7,
            n_chains: 2,
            draws_per_chain: 4,
            seed: 42,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&WideGaussian32D, &cfg);
        assert_ne!(
            out.diagnostics.kernel,
            Some(CascadeKernel::MultiChartBridge),
            "exhausted scout budget must never fabricate a multimodal barrier"
        );
        assert!(
            out.diagnostics.total_evals <= 7,
            "total_evals={} exceeded cap 7",
            out.diagnostics.total_evals
        );
    }

    #[test]
    fn adversarial_schur_tiny_max_evals_never_exceeds_cap() {
        // Astra follow-up finding #3: setup probes must check affordability before calling target.
        let target = CenteredFunnel { k: 4 };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let lt = g.var(blk, 0);
        g.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt),
        )
        .unwrap();
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        for cap in [1_usize, 2, 3] {
            let counter = EvalCounter::new();
            let counted = Counted::new(&target, &counter);
            let cfg = CascadeConfig {
                max_evals: cap,
                n_chains: 2,
                draws_per_chain: 20,
                seed: 11,
                parallel_chains: false,
                ..CascadeConfig::default()
            };
            let out = run_cascade_with_model(&counted, Some(&mg), &cfg);
            assert!(
                counter.total() <= cap as u64,
                "cap={cap}: independent counter saw {} evals",
                counter.total()
            );
            assert!(
                out.diagnostics.total_evals <= cap as u64,
                "cap={cap}: diagnostics reported {} evals",
                out.diagnostics.total_evals
            );
        }
    }

    /// The integral estimate gets only what the scout and the v0.5 kernel left over.
    #[test]
    fn integral_estimate_after_a_v05_kernel_stays_within_the_budget() {
        let value = |x: &[f64]| -0.5 * x.iter().map(|x| x * x).sum::<f64>();
        let target = crate::target::FnTarget::new(4, value, move |x: &[f64], grad: &mut [f64]| {
            grad.iter_mut().zip(x).for_each(|(g, x)| *g = -x);
            value(x)
        });
        for kernel in [CascadeKernel::RowMhmc, CascadeKernel::MultiChartBridge] {
            let counter = EvalCounter::new();
            let cfg = CascadeConfig {
                max_evals: 10_000,
                n_chains: 2,
                draws_per_chain: 100_000,
                seed: 5,
                force_kernel: Some(kernel),
                output_contract: OutputContract::IntegralEstimate,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&Counted::new(&target, &counter), &cfg);
            assert!(counter.total() <= 10_000, "{kernel:?}: {}", counter.total());
            assert_eq!(out.diagnostics.total_evals, counter.total(), "{kernel:?}");
        }
    }

    #[test]
    fn adversarial_parallel_schur_lift_one_reservation_short_abstains_whole_batch() {
        let base = CenteredFunnel { k: 4 };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let lt = g.var(blk, 0);
        g.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt),
        )
        .unwrap();
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        let peeled = StructuralPulledTarget::from_model_graph(&base, &mg, false, false);
        let spec = SchurCollapseSpec::new(
            5,
            vec![1, 2, 3, 4],
            vec![0],
            (0..4).map(|i| (i, i)).collect(),
            vec![0; 4],
            1,
            vec![0],
            1,
            0,
        )
        .expect("valid spec");
        let mut schur = SchurCollapsedTarget::new_exact_secant(&base, spec);
        let exprs = (0..4)
            .map(|_| {
                numenomics_ir::CompiledScalarExpr::from_expr(&(Expr::c(-2.0) * Expr::Slot(0)).exp())
            })
            .collect();
        let (ok, _) = schur.try_enable_symbolic_diag_prec(exprs);
        assert!(ok);
        assert_eq!(schur.lift_draw_eval_cost(), 1);

        let core_chains: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|c| {
                (0..20)
                    .map(|i| vec![0.05 * ((c + i) as f64 - 10.0)])
                    .collect()
            })
            .collect();
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 20,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        };
        // 80 draws at cost 1 each, with only 79 reservations available across 4 threads.
        let res = lift_collapsed_chains(
            "Schur",
            |u_core, rng| schur.lift_draw(u_core, rng),
            &peeled,
            &core_chains,
            &cfg,
            79,
            1,
        );
        let err = res.expect_err("one-reservation-short parallel lift must abstain whole batch");
        assert!(
            err.contains("exhausted evaluation budget"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn frozen_student_imh_routes_and_samples_4d_t15_and_10d_t3_efficiently() {
        use crate::target::FnTarget;
        for &(d, nu_true) in &[(4usize, 1.5f64), (10usize, 3.0f64)] {
            let target = FnTarget::new(
                d,
                move |x: &[f64]| {
                    let r2: f64 = x.iter().map(|v| v * v).sum();
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                },
                move |x: &[f64], g: &mut [f64]| {
                    let r2: f64 = x.iter().map(|v| v * v).sum();
                    let factor = -(nu_true + d as f64) / (nu_true + r2);
                    for (gi, &xi) in g.iter_mut().zip(x) {
                        *gi = factor * xi;
                    }
                    -0.5 * (nu_true + d as f64) * (r2 / nu_true).ln_1p()
                },
            );
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 1000,
                seed: 123,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            assert!(
                !out.abstained,
                "d={d}, nu={nu_true} abstained: {:?}",
                out.abstain_reason
            );
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::FrozenStudentImh),
                "d={d}, nu={nu_true} should route to FrozenStudentImh, got {:?}, notes={:?}",
                out.diagnostics.kernel,
                out.diagnostics.notes
            );
            assert!(
                out.diagnostics.total_evals < 15_000,
                "d={d}, nu={nu_true} should use < 15k evals for 4x1000 draws, used {}",
                out.diagnostics.total_evals
            );
            let mut xs0: Vec<f64> = out.chains.iter().flatten().map(|x| x[0]).collect();
            let n_tot = xs0.len() as f64;
            xs0.sort_by(f64::total_cmp);
            let median0 = xs0[xs0.len() / 2];
            assert!(
                median0.abs() < 0.15,
                "d={d}, nu={nu_true}: expected median0 ~ 0, got {median0}"
            );
            if nu_true > 2.0 {
                let mean0: f64 = xs0.iter().sum::<f64>() / n_tot;
                assert!(
                    mean0.abs() < 0.25,
                    "d={d}, nu={nu_true}: expected mean0 ~ 0, got {mean0}"
                );
                let var0: f64 = xs0.iter().map(|&x| (x - mean0).powi(2)).sum::<f64>() / n_tot;
                let exact_var = nu_true / (nu_true - 2.0);
                assert!(
                    (var0 - exact_var).abs() < 0.75,
                    "d={d}, nu={nu_true}: expected var0 ~ {exact_var}, got {var0}"
                );
            }
        }
    }

    #[test]
    fn frozen_student_imh_routes_and_balances_three_mode_t3_mixture() {
        use crate::target::FnTarget;
        let d = 3_usize;
        let nu = 3.0_f64;
        let centers = [
            [-5.0_f64, 0.0, 0.0],
            [5.0_f64, 0.0, 0.0],
            [0.0_f64, 5.0, 0.0],
        ];
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let mut lps = [0.0; 3];
                for (k, c) in centers.iter().enumerate() {
                    let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                    lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
                }
                numenomics_core::special::log_sum_exp(&lps)
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lps = [0.0; 3];
                let mut r2s = [0.0; 3];
                for (k, c) in centers.iter().enumerate() {
                    let r2: f64 = x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum();
                    r2s[k] = r2;
                    lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
                }
                let m = numenomics_core::special::log_sum_exp(&lps);
                g.fill(0.0);
                for (k, c) in centers.iter().enumerate() {
                    let w = (lps[k] - m).exp();
                    let factor = -w * (nu + d as f64) / (nu + r2s[k]);
                    for j in 0..d {
                        g[j] += factor * (x[j] - c[j]);
                    }
                }
                m
            },
        );
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 99,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "3-mode t_3 abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "3-mode t_3 should route to FrozenStudentImh, got {:?}, notes={:?}",
            out.diagnostics.kernel,
            out.diagnostics.notes
        );
        let mut counts = [0_usize; 3];
        for draw in out.chains.iter().flatten() {
            let best = centers
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da: f64 = draw.iter().zip(*a).map(|(x, c)| (x - c).powi(2)).sum();
                    let db: f64 = draw.iter().zip(*b).map(|(x, c)| (x - c).powi(2)).sum();
                    da.total_cmp(&db)
                })
                .unwrap()
                .0;
            counts[best] += 1;
        }
        let total = counts.iter().sum::<usize>() as f64;
        for (k, &cnt) in counts.iter().enumerate() {
            let frac = cnt as f64 / total;
            assert!(
                (frac - 1.0 / 3.0).abs() < 0.08,
                "mode {k} fraction {frac:.3} not balanced around 0.333 (counts={counts:?})"
            );
        }
    }

    #[test]
    fn frozen_student_imh_zero_false_routes_on_traps() {
        use crate::target::FnTarget;
        let base_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 42,
            ..CascadeConfig::default()
        };

        // 1. Axis-aligned Product-t_3 (4D)
        let d = 4_usize;
        let nu = 3.0_f64;
        let prod_t = FnTarget::new(
            d,
            move |x: &[f64]| {
                x.iter()
                    .map(|&xi| -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p())
                    .sum()
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (gi, &xi) in g.iter_mut().zip(x) {
                    lp += -0.5 * (nu + 1.0) * (xi * xi / nu).ln_1p();
                    *gi = -(nu + 1.0) * xi / (nu + xi * xi);
                }
                lp
            },
        );
        let out_prod = run_cascade(&prod_t, &base_cfg);
        assert_ne!(
            out_prod.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "product-t_3 must NOT route to FrozenStudentImh"
        );

        // 2. Rotated Product-t_3 (4D, Hadamard orthogonal rotation H = 0.5 * [[1,1,1,1], ...])
        let h_mat: [[f64; 4]; 4] = [
            [0.5, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, 0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5, 0.5],
        ];
        let rot_prod_t = FnTarget::new(
            4,
            move |x: &[f64]| {
                let mut lp = 0.0;
                for row in &h_mat {
                    let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                    lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
                }
                lp
            },
            move |x: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                let mut gy = [0.0; 4];
                for (i, row) in h_mat.iter().enumerate() {
                    let y: f64 = row.iter().zip(x).map(|(a, b)| a * b).sum();
                    lp += -0.5 * (nu + 1.0) * (y * y / nu).ln_1p();
                    gy[i] = -(nu + 1.0) * y / (nu + y * y);
                }
                g.fill(0.0);
                for (i, row) in h_mat.iter().enumerate() {
                    for j in 0..4 {
                        g[j] += row[j] * gy[i];
                    }
                }
                lp
            },
        );
        let out_rot = run_cascade(&rot_prod_t, &base_cfg);
        assert_ne!(
            out_rot.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "rotated product-t_3 must NOT route to FrozenStudentImh"
        );

        // 3. Hyperbolic (exponential tail, 4D)
        let hyp = FnTarget::new(
            4,
            |x: &[f64]| -(1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt(),
            |x: &[f64], g: &mut [f64]| {
                let s = (1.0 + x.iter().map(|v| v * v).sum::<f64>()).sqrt();
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi / s;
                }
                -s
            },
        );
        let out_hyp = run_cascade(&hyp, &base_cfg);
        assert_ne!(
            out_hyp.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "hyperbolic target must NOT route to FrozenStudentImh"
        );

        // 4. Gaussian (4D)
        let gauss = FnTarget::new(
            4,
            |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
            |x: &[f64], g: &mut [f64]| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            },
        );
        let out_gauss = run_cascade(&gauss, &base_cfg);
        assert_eq!(
            out_gauss.diagnostics.kernel,
            Some(CascadeKernel::RowMhmc),
            "Gaussian must route to RowMhmc"
        );

        // 5. Neal's funnel (5D)
        let funnel = CenteredFunnel { k: 4 };
        let out_funnel = run_cascade(&funnel, &base_cfg);
        assert_eq!(
            out_funnel.diagnostics.kernel,
            Some(CascadeKernel::AdaptiveWalnuts),
            "Neal's funnel must route to AdaptiveWalnuts"
        );
    }

    #[test]
    fn empirical_stationary_imh_accept_matches_quadratic() {
        let lws = [-3.2_f64, -0.5, 1.1, 0.0, -1.7, 2.4, -0.1, 0.8, -2.0];
        let fast = empirical_stationary_imh_accept(&lws);
        let lw_max = lws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lws.iter().map(|lw| (lw - lw_max).exp()).collect();
        let sum_w: f64 = w.iter().sum();
        let mut quad = 0.0_f64;
        for &wi in &w {
            for &wj in &w {
                quad += wi.min(wj);
            }
        }
        let exact = quad / ((w.len() as f64) * sum_w);
        assert!(
            (fast - exact).abs() < 1e-12,
            "O(n log n)={fast} != O(n^2)={exact}"
        );
        // Equal weights => acceptance rate 1.0
        assert!((empirical_stationary_imh_accept(&[0.0; 16]) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn frozen_student_imh_routes_light_tail_multimodal_mixtures_and_keeps_unimodal_gaussian_on_row_mhmc()
     {
        use crate::target::FnTarget;

        // 1. 2D & 10D asymmetric bimodal Gaussian mixtures should route to FrozenStudentImh at
        //    < 6k evals with accurate mode weights and IQR.
        for &(d, w0_true) in &[(2_usize, 0.30_f64), (10_usize, 0.35_f64)] {
            let w1_true = 1.0 - w0_true;
            let lw0 = w0_true.ln();
            let lw1 = w1_true.ln();
            let shift = 4.0_f64;
            let target = FnTarget::new(
                d,
                move |x: &[f64]| {
                    let rest: f64 = x[1..].iter().map(|v| v * v).sum();
                    let lp0 = lw0 - 0.5 * ((x[0] + shift).powi(2) + rest);
                    let lp1 = lw1 - 0.5 * ((x[0] - shift).powi(2) + rest);
                    numenomics_core::special::log_sum_exp(&[lp0, lp1])
                },
                move |x: &[f64], g: &mut [f64]| {
                    let rest: f64 = x[1..].iter().map(|v| v * v).sum();
                    let lp0 = lw0 - 0.5 * ((x[0] + shift).powi(2) + rest);
                    let lp1 = lw1 - 0.5 * ((x[0] - shift).powi(2) + rest);
                    let m = numenomics_core::special::log_sum_exp(&[lp0, lp1]);
                    let r0 = (lp0 - m).exp();
                    let r1 = (lp1 - m).exp();
                    g[0] = -r0 * (x[0] + shift) - r1 * (x[0] - shift);
                    for j in 1..d {
                        g[j] = -x[j];
                    }
                    m
                },
            );
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 500,
                seed: 77,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            assert!(
                !out.abstained,
                "d={d} bimodal Gaussian abstained: {:?}",
                out.abstain_reason
            );
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::FrozenStudentImh),
                "d={d} bimodal Gaussian should route to FrozenStudentImh, got {:?}, notes={:?}",
                out.diagnostics.kernel,
                out.diagnostics.notes
            );
            assert!(
                out.diagnostics.total_evals < 6_000,
                "d={d} bimodal Gaussian should use < 6k evals for 4x500 draws, used {}",
                out.diagnostics.total_evals
            );
            let draws: Vec<&Vec<f64>> = out.chains.iter().flatten().collect();
            let frac_left = draws.iter().filter(|x| x[0] < 0.0).count() as f64 / draws.len() as f64;
            assert!(
                (frac_left - w0_true).abs() < 0.06,
                "d={d}: expected left mode weight ~{w0_true:.2}, got {frac_left:.3}"
            );
            // Coordinate 1 is N(0, 1) with exact IQR = 2 * Phi^{-1}(0.75) ≈ 1.349.
            let mut x1: Vec<f64> = draws.iter().map(|x| x[1]).collect();
            x1.sort_by(f64::total_cmp);
            let iqr1 = x1[(3 * x1.len()) / 4] - x1[x1.len() / 4];
            assert!(
                (iqr1 - 1.349).abs() < 0.20,
                "d={d}: expected coordinate 1 IQR ~ 1.349, got {iqr1:.3}"
            );
        }

        // 2. Unimodal 2D & 10D Gaussians must still route to RowMhmc (unchanged).
        for d in [2_usize, 10_usize] {
            let gauss = FnTarget::new(
                d,
                |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>(),
                |x: &[f64], g: &mut [f64]| {
                    for (gi, &xi) in g.iter_mut().zip(x) {
                        *gi = -xi;
                    }
                    -0.5 * x.iter().map(|v| v * v).sum::<f64>()
                },
            );
            let cfg = CascadeConfig {
                n_chains: 2,
                draws_per_chain: 100,
                seed: 42,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&gauss, &cfg);
            assert!(!out.abstained);
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::RowMhmc),
                "d={d} unimodal Gaussian must still route to RowMhmc, got {:?}",
                out.diagnostics.kernel
            );
        }
    }

    #[test]
    fn v06_mode_fixed_at_origin_scale_invariant() {
        let mk = |mode: Vec<f64>, diag_scale: Vec<f64>| DiscoveredBasin {
            mode,
            mode_lp: 0.0,
            diag_scale,
            local_chol: None,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 1,
            converged: true,
        };
        assert!(mode_fixed_at_origin(&mk(vec![0.0; 4], vec![1.0; 4])));
        assert!(mode_fixed_at_origin(&mk(
            vec![1e-4, -1e-4, 0.0, 2e-4],
            vec![1.0; 4]
        )));
        // Off-origin unit-scale mode must NOT be treated as origin-fixed.
        assert!(!mode_fixed_at_origin(&mk(
            vec![0.5, 0.0, 0.0, 0.0],
            vec![1.0; 4]
        )));
        // Tiny-scale off-origin mode (20 standard deviations from origin) must NOT pass.
        assert!(!mode_fixed_at_origin(&mk(vec![0.002], vec![1e-4])));
        // Non-finite or empty basin must return false.
        assert!(!mode_fixed_at_origin(&mk(vec![f64::NAN], vec![1.0])));
        assert!(!mode_fixed_at_origin(&mk(vec![], vec![])));
    }

    #[test]
    fn multicolor_arrowhead_select_e2e_parity_and_budget_cap() {
        // Packed 6D `few_group`-style hierarchical Normal:
        // u[0]=mu, u[1]=log_tau, u[2..6]=theta[0..4].
        struct FewGroupE2e {
            y_bar: [f64; 4],
            n_j: [f64; 4],
            sigma_y: f64,
            sigma_mu: f64,
            sigma_tau: f64,
        }
        impl Target for FewGroupE2e {
            fn dim(&self) -> usize {
                6
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 6];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let mu = x[0];
                let log_tau = x[1];
                let tau = log_tau.exp();
                let inv_tau2 = (-2.0 * log_tau).exp();
                let p_mu = 1.0 / (self.sigma_mu * self.sigma_mu);
                let inv_sy2 = 1.0 / (self.sigma_y * self.sigma_y);
                let mut lp =
                    -0.5 * p_mu * mu * mu - 0.5 * (tau / self.sigma_tau).powi(2) - 3.0 * log_tau;
                let mut g_mu = -p_mu * mu;
                let mut g_lt = -(tau / self.sigma_tau).powi(2) - 3.0;
                for j in 0..4 {
                    let th = x[2 + j];
                    let d = th - mu;
                    let r = th - self.y_bar[j];
                    let pj = self.n_j[j] * inv_sy2;
                    lp += -0.5 * d * d * inv_tau2 - 0.5 * pj * r * r;
                    g_mu += d * inv_tau2;
                    g_lt += d * d * inv_tau2;
                    grad[2 + j] = -d * inv_tau2 - pj * r;
                }
                grad[0] = g_mu;
                grad[1] = g_lt;
                lp
            }
        }

        let target = FewGroupE2e {
            y_bar: [1.4, -0.6, 0.9, 2.3],
            n_j: [4.0, 7.0, 5.0, 3.0],
            sigma_y: 0.8,
            sigma_mu: 5.0,
            sigma_tau: 2.0,
        };
        let mut g = FactorGraph::new();
        let u = g.add_block("u", VarType::Continuous, &[6], false).unwrap();
        let mu = g.var(u, 0);
        let log_tau = g.var(u, 1);
        let inv_tau2 = (Expr::c(-2.0) * log_tau.clone()).exp();
        let inv_sy2 = 1.0 / (target.sigma_y * target.sigma_y);
        let mut expr = Expr::c(-0.5 / (target.sigma_mu * target.sigma_mu)) * mu.clone().square()
            + Expr::c(-0.5 / (target.sigma_tau * target.sigma_tau))
                * (Expr::c(2.0) * log_tau.clone()).exp()
            - Expr::c(3.0) * log_tau;
        for j in 0..4 {
            let th = g.var(u, 2 + j);
            expr = expr
                + Expr::c(-0.5) * (th.clone() - mu.clone()).square() * inv_tau2.clone()
                + Expr::c(-0.5 * target.n_j[j] * inv_sy2)
                    * (th - Expr::c(target.y_bar[j])).square();
        }
        g.add_factor("all", FactorKind::Expression, &[expr])
            .unwrap();
        let mg = ModelGraph::from_factor_graph("manual", g);

        // 1. Sub-block monotonicity: `max_schur_hvp_colors = 1` selects 1-color `theta[0..4]`
        //    (never `None`), while `>= 2` selects the 5D arrowhead `[mu, theta[0..4]]`.
        let blk1 = select_schur_block(&mg, 1).expect("1-color sub-block must not be shadowed");
        assert_eq!(blk1.elim_coords, vec![2, 3, 4, 5]);
        assert!(blk1.is_diagonal);
        assert_eq!(blk1.n_colors, 1);
        let blk4 = select_schur_block(&mg, 4).expect("multi-color arrowhead must be admitted");
        assert_eq!(blk4.elim_coords, vec![0, 2, 3, 4, 5]);
        assert_eq!(blk4.core_coords, vec![1]);
        assert!(blk4.sparse_prec_exprs.is_some());

        // 2. E2E parity: collapsed 5D arrowhead vs uncollapsed ground truth.
        let cfg_col = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 400,
            seed: 17,
            parallel_chains: false,
            enable_compiled_density: false,
            ..CascadeConfig::default()
        };
        let out_col = run_cascade_with_model(&target, Some(&mg), &cfg_col);
        assert!(
            !out_col.abstained,
            "collapsed abstained: {:?}",
            out_col.abstain_reason
        );
        assert_eq!(out_col.diagnostics.whitebox_schur_eliminated, 5);
        assert!(
            out_col
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("sym_sparse=true")),
            "expected sym_sparse=true note, got: {:?}",
            out_col.diagnostics.notes
        );

        let cfg_ref = CascadeConfig {
            enable_whitebox_schur: false,
            ..cfg_col.clone()
        };
        let out_ref = run_cascade_with_model(&target, Some(&mg), &cfg_ref);
        assert!(!out_ref.abstained);
        assert_eq!(out_ref.diagnostics.whitebox_schur_eliminated, 0);
        assert!(
            out_col.diagnostics.total_evals < out_ref.diagnostics.total_evals,
            "collapsed evals ({}) should be lower than uncollapsed ({})",
            out_col.diagnostics.total_evals,
            out_ref.diagnostics.total_evals
        );

        // Verify accurate posterior means, SDs, and R-hat < 1.05 across all 6 coordinates.
        let col_flat = out_col.flat_draws();
        let ref_flat = out_ref.flat_draws();
        let n_tot = (cfg_col.n_chains * cfg_col.draws_per_chain) as f64;
        for coord in 0..6 {
            let per_chain: Vec<Vec<f64>> = out_col
                .chains
                .iter()
                .map(|ch| ch.iter().map(|draw| draw[coord]).collect())
                .collect();
            let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
            let rhat = numenomics_diag::rhat::rank_split_rhat(&refs).value;
            assert!(
                rhat < 1.05,
                "coord {coord}: collapsed R-hat {rhat:.3} >= 1.05"
            );
            let mean_c: f64 = (0..col_flat.len() / 6)
                .map(|k| col_flat[k * 6 + coord])
                .sum::<f64>()
                / n_tot;
            let mean_r: f64 = (0..ref_flat.len() / 6)
                .map(|k| ref_flat[k * 6 + coord])
                .sum::<f64>()
                / n_tot;
            let sd_c = ((0..col_flat.len() / 6)
                .map(|k| (col_flat[k * 6 + coord] - mean_c).powi(2))
                .sum::<f64>()
                / n_tot)
                .sqrt();
            let sd_r = ((0..ref_flat.len() / 6)
                .map(|k| (ref_flat[k * 6 + coord] - mean_r).powi(2))
                .sum::<f64>()
                / n_tot)
                .sqrt();
            assert!(
                (mean_c - mean_r).abs() < 0.25 * sd_r.max(0.1),
                "coord {coord}: mean parity failed (col={mean_c:.3} vs ref={mean_r:.3}, sd_r={sd_r:.3})"
            );
            assert!(
                (sd_c - sd_r).abs() < 0.25 * sd_r.max(0.1),
                "coord {coord}: sd parity failed (col={sd_c:.3} vs ref={sd_r:.3})"
            );
        }

        // 3. Strict budget caps (tiny cap and moderate cap) must never be exceeded.
        for cap in [7_u64, 250_u64] {
            let cfg_cap = CascadeConfig {
                max_evals: cap as usize,
                n_chains: 2,
                draws_per_chain: 50,
                seed: 23,
                parallel_chains: false,
                enable_compiled_density: false,
                ..CascadeConfig::default()
            };
            let out_cap = run_cascade_with_model(&target, Some(&mg), &cfg_cap);
            assert!(
                out_cap.diagnostics.total_evals <= cap,
                "cap={cap}: total_evals={} exceeded budget",
                out_cap.diagnostics.total_evals
            );
        }
    }

    #[test]
    fn canonical_cascade_api_and_diagnostics_are_clean() {
        let target = RosenbrockBanana;
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 99,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let out: CascadeOutput = run_cascade(&target, &cfg);
        let model_out: CascadeOutput = run_cascade_with_model(&target, None, &cfg);

        assert_eq!(out.chains, model_out.chains);
        assert_eq!(out.diagnostics.cascade_version, "0.8.0");
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.starts_with("Adaptive-WALNUTS:")),
            "expected unversioned Adaptive-WALNUTS diagnostic note, got {:?}",
            out.diagnostics.notes
        );
        assert!(
            out.diagnostics
                .notes
                .iter()
                .all(|n| !n.contains("v0.7 ") && !n.contains("v0.6 ")),
            "stale version prefix leaked into diagnostic notes: {:?}",
            out.diagnostics.notes
        );
    }

    #[test]
    fn frozen_imh_thinning_stride_matches_lean_iat_bounds() {
        // High acceptance (`rho_avg <= 1/9`), high rel_ess, small M (`rho_tail <= 1/3`) -> thin = 1.
        assert_eq!(
            frozen_imh_thinning_stride(0.92, 0.95, 0.25, 500, 100_000),
            1
        );
        // Slightly below 0.89 (`rho_avg = 0.15`, `0.15^2 <= 1/32`) -> thin = 2.
        assert_eq!(
            frozen_imh_thinning_stride(0.85, 0.90, 0.40, 500, 100_000),
            2
        );
        // Moderate acceptance (`rho_avg = 0.20`, `0.20^3 <= 1/32`) -> thin = 3.
        assert_eq!(
            frozen_imh_thinning_stride(0.80, 0.85, 0.40, 500, 100_000),
            3
        );
        // Heavy tail stickiness (`M = exp(1.25) = 3.49`, `rho_tail = 0.713`, `0.713^4 <= 1/3`) -> thin = 4.
        assert_eq!(
            frozen_imh_thinning_stride(0.85, 0.90, 1.25, 500, 100_000),
            4
        );
        // Low acceptance (`rho_avg = 0.60`, `0.60^7 <= 1/32`) -> thin = 7.
        assert_eq!(
            frozen_imh_thinning_stride(0.40, 0.30, 0.50, 500, 100_000),
            7
        );
        // Tight evaluation budget caps thinning cleanly without starving draws.
        assert_eq!(frozen_imh_thinning_stride(0.40, 0.30, 1.50, 500, 600), 1);
        assert_eq!(frozen_imh_thinning_stride(0.40, 0.30, 1.50, 500, 1_100), 2);
    }

    #[test]
    fn frozen_student_imh_10d_mixture_achieves_high_ess_within_low_eval_budget() {
        use numenomics_core::special::{lgamma, log_sum_exp};
        use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;

        // Exact `student_t_mix_10d` frontier target: D=10, K=3, nu=3, sigma=0.85,
        // weights [0.45, 0.35, 0.20].
        struct StudentTMix10D {
            mus: [[f64; 10]; 3],
            log_w: [f64; 3],
            nu: f64,
            inv_var: f64,
            log_norm: f64,
        }

        impl StudentTMix10D {
            fn new() -> Self {
                let d = 10.0_f64;
                let nu = 3.0_f64;
                let sigma = 0.85_f64;
                let inv_var = 1.0 / (sigma * sigma);
                let log_norm = lgamma(0.5 * (nu + d))
                    - lgamma(0.5 * nu)
                    - 0.5 * d * (nu * std::f64::consts::PI).ln()
                    - d * sigma.ln();
                let mut m0 = [0.0; 10];
                m0[0] = -3.0;
                m0[1] = -3.0;
                let mut m1 = [0.0; 10];
                m1[0] = 3.0;
                m1[1] = 3.0;
                let mut m2 = [0.0; 10];
                m2[2] = 3.5;
                m2[3] = -3.5;
                Self {
                    mus: [m0, m1, m2],
                    log_w: [0.45_f64.ln(), 0.35_f64.ln(), 0.20_f64.ln()],
                    nu,
                    inv_var,
                    log_norm,
                }
            }
        }

        impl Target for StudentTMix10D {
            fn dim(&self) -> usize {
                10
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut terms = [0.0_f64; 3];
                for k in 0..3 {
                    let q: f64 = x
                        .iter()
                        .zip(&self.mus[k])
                        .map(|(xi, mi)| (xi - mi) * (xi - mi) * self.inv_var)
                        .sum();
                    terms[k] = self.log_w[k] + self.log_norm
                        - 0.5 * (self.nu + 10.0) * (q / self.nu).ln_1p();
                }
                log_sum_exp(&terms)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let mut terms = [0.0_f64; 3];
                let mut q_vals = [0.0_f64; 3];
                for k in 0..3 {
                    let q: f64 = x
                        .iter()
                        .zip(&self.mus[k])
                        .map(|(xi, mi)| (xi - mi) * (xi - mi) * self.inv_var)
                        .sum();
                    q_vals[k] = q;
                    terms[k] = self.log_w[k] + self.log_norm
                        - 0.5 * (self.nu + 10.0) * (q / self.nu).ln_1p();
                }
                let lse = log_sum_exp(&terms);
                grad.fill(0.0);
                for k in 0..3 {
                    let resp = (terms[k] - lse).exp();
                    let factor = -resp * (self.nu + 10.0) / (self.nu + q_vals[k]) * self.inv_var;
                    for j in 0..10 {
                        grad[j] += factor * (x[j] - self.mus[k][j]);
                    }
                }
                lse
            }
        }

        let target = StudentTMix10D::new();
        for seed in 1_u64..=5 {
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 500,
                max_evals: 500_000,
                seed,
                parallel_chains: true,
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            assert!(
                !out.abstained,
                "seed={seed} abstained: {:?}",
                out.abstain_reason
            );
            assert_eq!(
                out.diagnostics.kernel,
                Some(CascadeKernel::FrozenStudentImh),
                "seed={seed} unexpected kernel {:?}",
                out.diagnostics.kernel
            );
            assert!(
                out.diagnostics.total_evals < 25_000,
                "seed={seed} total_evals={} too high",
                out.diagnostics.total_evals
            );
            let mut min_ess = f64::INFINITY;
            let mut max_rhat = 0.0_f64;
            for j in 0..10 {
                let series: Vec<Vec<f64>> = out
                    .chains
                    .iter()
                    .map(|ch| ch.iter().map(|d| d[j]).collect())
                    .collect();
                let refs: Vec<&[f64]> = series.iter().map(Vec::as_slice).collect();
                let (rhat_res, ess) = rank_split_rhat_and_bulk_ess(&refs);
                min_ess = min_ess.min(ess);
                max_rhat = max_rhat.max(rhat_res.value);
            }
            assert!(
                min_ess > 1_500.0,
                "seed={seed} thin={} min_ess={min_ess:.1} (expected > 1500)",
                out.diagnostics.thin
            );
            assert!(
                max_rhat < 1.03,
                "seed={seed} thin={} max_rhat={max_rhat:.4}",
                out.diagnostics.thin
            );
            // Verify all three mixture components match expected proportions [0.45, 0.35, 0.20].
            let mut counts = [0_usize; 3];
            let mut total = 0_usize;
            for ch in &out.chains {
                for x in ch {
                    let best_k = (0..3)
                        .min_by(|&a, &b| {
                            let da: f64 = x
                                .iter()
                                .zip(&target.mus[a])
                                .map(|(xi, mi)| (xi - mi).powi(2))
                                .sum();
                            let db: f64 = x
                                .iter()
                                .zip(&target.mus[b])
                                .map(|(xi, mi)| (xi - mi).powi(2))
                                .sum();
                            da.total_cmp(&db)
                        })
                        .unwrap();
                    counts[best_k] += 1;
                    total += 1;
                }
            }
            let expected = [0.45, 0.35, 0.20];
            for k in 0..3 {
                let frac = (counts[k] as f64) / (total as f64);
                assert!(
                    (frac - expected[k]).abs() < 0.05,
                    "seed={seed} mode {k} frac={frac:.3} expected={}",
                    expected[k]
                );
            }
        }
    }

    /// P1 #3 regression: in `run_frozen_student_imh`, delaying one chain before its
    /// `BudgetedTarget` guard drops MUST NOT starve a sibling chain out of its
    /// `per_chain_evals` allocation (which would truncate both chains).
    #[cfg(feature = "parallel")]
    #[test]
    fn frozen_student_imh_delayed_guard_drop_cannot_starve_sibling_chain() {
        use std::sync::{Condvar, Mutex};
        use std::time::Duration;

        // 2 chains, cap = 1000 -> `per_chain_evals = 500`, `draws_per_chain = 480`,
        // `burnin_steps = 16`, `thin = 1` -> each chain needs 1 + 16 + 480 = 497 evals <= 500.
        const TARGET_EVALS_PER_CHAIN: usize = 497;

        struct StaggeredGaussian {
            state: Mutex<(Option<std::thread::ThreadId>, usize, usize)>,
            cv: Condvar,
        }

        impl Target for StaggeredGaussian {
            fn dim(&self) -> usize {
                2
            }

            fn log_density(&self, x: &[f64]) -> f64 {
                let tid = std::thread::current().id();
                let mut guard = self.state.lock().unwrap();
                let is_first = match guard.0 {
                    Some(first) => first == tid,
                    None => {
                        guard.0 = Some(tid);
                        true
                    }
                };
                if is_first {
                    guard.1 += 1;
                    let c0 = guard.1;
                    if c0 == TARGET_EVALS_PER_CHAIN {
                        // Wake Chain B while Chain A's `BudgetedTarget` guard is still live,
                        // and hold Chain A here until Chain B finishes its allocation.
                        self.cv.notify_all();
                        let _ =
                            self.cv
                                .wait_timeout_while(guard, Duration::from_millis(500), |st| {
                                    st.2 < TARGET_EVALS_PER_CHAIN
                                });
                    }
                } else {
                    // Wait until Chain A has consumed all 497 evals and is holding its guard live.
                    let (mut g, _) = self
                        .cv
                        .wait_timeout_while(guard, Duration::from_millis(500), |st| {
                            st.1 < TARGET_EVALS_PER_CHAIN
                        })
                        .unwrap();
                    g.2 += 1;
                    if g.2 >= TARGET_EVALS_PER_CHAIN {
                        self.cv.notify_all();
                    }
                }
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            }

            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            }
        }

        let target = StaggeredGaussian {
            state: Mutex::new((None, 0, 0)),
            cv: Condvar::new(),
        };
        let d = 2;
        let chol = vec![1.0, 0.0, 0.0, 1.0];
        let comp = StudentTComponent::from_scale(
            vec![0.0; d],
            chol.clone(),
            30.0,
            ChartScale::StudentScale,
        )
        .expect("student-t component");
        let proposal = StudentTMixture::new(vec![comp], &[1.0]).expect("student-t mixture");
        let plan = FrozenImhPlan {
            proposal,
            rescue_chols: vec![chol],
            rescue_weights: vec![1.0],
            fallback_center: vec![0.0; d],
            nu_hat: 30.0,
            nu_cons: 30.0,
            pilot_rel_ess: 0.99,
            pilot_imh_accept: 0.99,
            pilot_max_lw_excess: 1.0,
            pilot_k_hat: 0.0,
        };
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 480,
            parallel_chains: true,
            seed: 42,
            ..CascadeConfig::default()
        };
        let budget = EvalBudget::new(1_000);
        let mut diag = CascadeDiagnostics::default();
        let (chains, _lw, abstain) = run_frozen_student_imh(
            &target,
            &plan,
            &cfg,
            &budget,
            None,
            Stopwatch::start(),
            None,
            &mut diag,
        )
        .expect("FrozenStudentImh should succeed");
        assert!(abstain.is_none(), "unexpected abstain: {abstain:?}");
        assert_eq!(chains.len(), 2);
        assert_eq!(
            diag.draws_per_chain, 480,
            "sibling chain was starved of its per_chain_evals allocation"
        );
        assert!(budget.used() <= 1_000);
    }

    #[test]
    fn p0_3_stage0_parity_probe_rejects_perturbation_under_1e8_offset() {
        use numenomics_ir::CompiledDensity;
        use numenomics_ir::graph::{
            Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind,
        };
        use numenomics_ir::schema::{SupportConstraint, VarType};

        let build = |y_shift: f64| {
            let mut g = FactorGraph::new();
            let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
            let sy = g.add_block("sy", pos.clone(), &[], false).unwrap();
            let sw = g.add_block("sw", pos, &[], false).unwrap();
            let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
            g.add_factor(
                "sy_p",
                FactorKind::Normal,
                &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
            g.add_factor(
                "sw_p",
                FactorKind::Normal,
                &[g.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
            for k in 0..5 {
                g.add_factor(
                    format!("w_p[{k}]"),
                    FactorKind::Normal,
                    &[g.var(w, k), Expr::c(0.0), g.var(sw, 0)],
                )
                .unwrap();
            }
            let mut args: Vec<Expr> = (0..5).map(|k| g.var(w, k)).collect();
            args.push(g.var(sy, 0));
            let mut design = vec![0.0; 15 * 5];
            for r in 0..15 {
                design[r * 5 + (r % 5)] = 1.0;
            }
            g.add_factor(
                "y",
                FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
                    y: vec![0.5 + y_shift; 15],
                    design,
                    n: 15,
                    p: 5,
                    offset: OffsetKind::None,
                    noise: NoiseKind::SharedSigma,
                    hoisted: None,
                })),
                &args,
            )
            .unwrap();
            g
        };

        struct OffsetGraphTarget {
            g: FactorGraph,
            offset: f64,
        }
        impl Target for OffsetGraphTarget {
            fn dim(&self) -> usize {
                self.g.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.g.eval_log_density(x).unwrap() + self.offset
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.g.eval_log_density_grad(x, grad).unwrap() + self.offset
            }
        }

        // Oracle and `compiled` correspond to `g_good + 1e8`, while `mg.graph` is `g_bad`
        // (differing by ~5 log-density units on top of the 1e8 offset — which the old
        // `1e-4 * (1 + 1e8) = 10_000` tolerance would have silently accepted!).
        let g_good = build(0.0);
        let g_bad = build(1.0);
        let oracle = OffsetGraphTarget {
            g: g_good.clone(),
            offset: 1.0e8,
        };
        let mut compiled = CompiledTarget::new(&oracle, CompiledDensity::compile(&g_good).unwrap());
        compiled.certify(7).unwrap();
        let mg = ModelGraph::from_factor_graph("test", g_bad);
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let outcome =
            try_run_stage0_gaussian_collapse(&compiled, &mg, &cfg, Stopwatch::start(), false);
        match outcome {
            Stage0Outcome::Declined {
                spent_evals, notes, ..
            } => {
                assert!(
                    spent_evals > 0,
                    "parity probes must be accounted in spent_evals"
                );
                assert!(
                    notes.iter().any(|n| n.contains("mismatch")),
                    "expected mismatch decline note, got {notes:?}"
                );
            }
            Stage0Outcome::Completed(_) => {
                panic!("Stage-0 MUST reject perturbed graph even under 1e8 constant offset!");
            }
        }
    }

    #[test]
    fn p1_9_stage0_backsample_helper_preserves_bounded_coord_bit_exact() {
        use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
        use numenomics_ir::planner::{PlannerConfig, compile};
        use numenomics_ir::schema::{SupportConstraint, VarType};

        let mut g = FactorGraph::new();
        let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
        let unit = VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 });
        let sy = g.add_block("sy", pos.clone(), &[], false).unwrap();
        let sw = g.add_block("sw", pos, &[], false).unwrap();
        let p = g.add_block("p", unit, &[], false).unwrap();
        let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
        g.add_factor(
            "sy_p",
            FactorKind::Normal,
            &[g.var(sy, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "sw_p",
            FactorKind::Normal,
            &[g.var(sw, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            "p_p",
            FactorKind::Beta,
            &[g.var(p, 0), Expr::c(2.0), Expr::c(2.0)],
        )
        .unwrap();
        for k in 0..5 {
            g.add_factor(
                format!("wp[{k}]"),
                FactorKind::Normal,
                &[g.var(w, k), g.var(p, 0), g.var(sw, 0)],
            )
            .unwrap();
            g.add_factor(
                format!("y[{k}]"),
                FactorKind::Normal,
                &[Expr::c(0.3), g.var(w, k), g.var(sy, 0)],
            )
            .unwrap();
        }
        let plan = compile(
            &g,
            &PlannerConfig {
                apply_wall_charts: false,
                hoist_sufficient_statistics: false,
                contract_discrete: false,
                integrate_cutpoints: false,
                eliminate_gaussian: true,
                ..PlannerConfig::default()
            },
        )
        .unwrap();
        let mut rng = sampling::stream(11, PhaseDomain::Production, 0, StreamTag::BackSample, 0);
        let red_theta = [-0.1_f64, 0.2_f64, 35.0_f64];
        let full = back_sample_stage0_draw(&plan, &red_theta, &mut rng)
            .expect("Stage-0 back-sampling must succeed at Bounded unconstrained 35.0");
        assert_eq!(full[2].to_bits(), 35.0_f64.to_bits());
    }

    #[test]
    fn immediate_fail_closed_abort_on_recovery_failure_minimizes_wasted_evals() {
        use std::sync::atomic::{AtomicU64, Ordering};

        // Synthetic target that fails closed (`recovery_failures > 0`) after 40 evaluations.
        // Without immediate abort, `run_cascade_core` would burn full warmup + 4 * 500 draws
        // (> 10,000 evaluations) only to discard them. With `FailClosedTarget` + `EvalBudget::abort`,
        // `run_cascade_core` must stop immediately near the failure threshold while failing closed.
        struct DelayedRecoveryFailureTarget {
            calls: AtomicU64,
            recovery_failures: AtomicU64,
            fail_at: u64,
        }
        impl Target for DelayedRecoveryFailureTarget {
            fn dim(&self) -> usize {
                4
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let c = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if c >= self.fail_at {
                    self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                    return f64::NEG_INFINITY;
                }
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let c = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if c >= self.fail_at {
                    self.recovery_failures.fetch_add(1, Ordering::Relaxed);
                    grad.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                let mut lp = 0.0;
                for (xi, gi) in x.iter().zip(grad.iter_mut()) {
                    lp -= 0.5 * xi * xi;
                    *gi = -xi;
                }
                lp
            }
        }

        let inner = DelayedRecoveryFailureTarget {
            calls: AtomicU64::new(0),
            recovery_failures: AtomicU64::new(0),
            fail_at: 40,
        };
        let budget = EvalBudget::new(u64::MAX);
        let guarded = FailClosedTarget::new(&inner, &budget, || {
            inner.recovery_failures.load(Ordering::Relaxed) > 0
        });
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 42,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let diag = CascadeDiagnostics {
            dim: 4,
            ..CascadeDiagnostics::default()
        };
        let (chains, lw, abstain_reason, _out_diag) =
            run_cascade_core(&guarded, &cfg, &budget, None, Stopwatch::start(), diag).into_tuple();

        assert!(
            budget.is_aborted(),
            "EvalBudget abort latch must be tripped"
        );
        assert!(
            inner.recovery_failures.load(Ordering::Relaxed) > 0,
            "recovery failure must have been observed"
        );
        assert!(
            chains.is_empty(),
            "aborted run must fail closed with empty chains"
        );
        assert!(lw.is_none());
        assert!(
            abstain_reason.is_some(),
            "aborted run must report an abstain reason"
        );
        let total_calls = inner.calls.load(Ordering::Relaxed);
        assert!(
            total_calls <= 60,
            "expected immediate fail-closed abort near fail_at=40 (<= 60 calls), burned {total_calls}"
        );
    }

    #[test]
    fn static_woodbury_vs_pass1_route_gate_respects_n32_and_funnel_coverage() {
        use numenomics_ir::graph::{Expr, FactorGraph};
        use numenomics_ir::model_graph::{CompiledScalarExpr, StructuralFunnelEdge};

        let c_one = CompiledScalarExpr::from_expr(&Expr::c(1.0));
        let c_zero = CompiledScalarExpr::from_expr(&Expr::c(0.0));
        let make_mg = |n_obs: usize,
                       p_dim: usize,
                       cover_all: bool,
                       edge_requires_peel: bool,
                       with_fixed_intercept: bool| {
            let dim = p_dim + 2;
            let elim_coords: Vec<usize> = (0..p_dim).collect();
            let core_coords = vec![p_dim, p_dim + 1];
            let scale_expr = CompiledScalarExpr::from_expr(&Expr::exp(Expr::slot(p_dim)));
            let prior_var_exprs: Vec<CompiledScalarExpr> = (0..p_dim)
                .map(|j| {
                    if with_fixed_intercept && j == 0 {
                        c_one.clone()
                    } else {
                        scale_expr.clone()
                    }
                })
                .collect();
            let block = WoodburyLinearBlock {
                elim_coords,
                core_coords,
                n_obs,
                p_dim,
                design_x: vec![0.1; n_obs * p_dim],
                prior_var_exprs,
                obs_var_exprs: vec![c_one.clone()],
                requires_affine_peel: false,
            };
            let start_edge = usize::from(with_fixed_intercept);
            let end_edge = if cover_all { p_dim } else { p_dim - 1 };
            let funnel_edges: Vec<StructuralFunnelEdge> = (start_edge..end_edge)
                .map(|j| StructuralFunnelEdge {
                    child: j,
                    parents: vec![p_dim],
                    loc_expr: None,
                    log_scale_expr: c_zero.clone(),
                    requires_affine_peel: edge_requires_peel,
                })
                .collect();
            let mut mg = ModelGraph::from_factor_graph("test", FactorGraph::new());
            mg.dim = dim;
            mg.funnel_edges = funnel_edges;
            mg.woodbury_blocks = vec![block];
            mg
        };

        // N >= 32 with full Pass-1 funnel_edges coverage -> statically prefer Pass-1 (None).
        let mg_n32 = make_mg(32, 120, true, false, false);
        assert!(
            select_woodbury_block(&mg_n32, true, false).is_none(),
            "N=32 with full funnel coverage must defer Woodbury to Pass-1"
        );
        // Horseshoe regime: N=80, P=121 (1 fixed-scale intercept + 120 funnel-covered slopes).
        let mg_hs = make_mg(80, 121, true, false, true);
        assert!(
            select_woodbury_block(&mg_hs, true, false).is_none(),
            "N=80 horseshoe (fixed intercept + 120 funnel-covered slopes) must defer Woodbury to Pass-1"
        );

        // Small N (< 32) -> Woodbury still selected even with full funnel coverage.
        let mg_n31 = make_mg(31, 121, true, false, true);
        assert!(
            select_woodbury_block(&mg_n31, true, false).is_some(),
            "N=31 (< 32) must still select Woodbury"
        );
        let mg_n10 = make_mg(10, 120, true, false, false);
        assert!(
            select_woodbury_block(&mg_n10, true, false).is_some(),
            "N=10 (< 32) must still select Woodbury"
        );

        // N >= 32 with incomplete coverage of scale-varying coordinates -> Woodbury still selected.
        let mg_partial = make_mg(80, 120, false, false, false);
        assert!(
            select_woodbury_block(&mg_partial, true, false).is_some(),
            "partial funnel coverage must still select Woodbury"
        );

        // N >= 32 with Pass-1 funnel disabled -> Woodbury still selected.
        assert!(
            select_woodbury_block(&mg_hs, false, false).is_some(),
            "disabled Pass-1 funnel must still select Woodbury"
        );

        // N >= 32 where funnel edges require affine peel that is unavailable -> Woodbury selected;
        // once peel is available -> deferred to Pass-1.
        let mg_peel_edges = make_mg(80, 121, true, true, true);
        assert!(
            select_woodbury_block(&mg_peel_edges, true, false).is_some(),
            "inactive peel-dependent funnel edges must not suppress Woodbury"
        );
        assert!(
            select_woodbury_block(&mg_peel_edges, true, true).is_none(),
            "active peel-dependent funnel edges must defer N=80 Woodbury to Pass-1"
        );

        // Non-triangular / cyclic funnel_edges that fail `FunnelMap::compile` must NOT skip
        // Woodbury (matching `StructuralPulledTarget`, which drops all edges on compile failure).
        let mut mg_cyclic = make_mg(80, 120, true, false, false);
        mg_cyclic.funnel_edges[0].parents = vec![1];
        mg_cyclic.funnel_edges[0].log_scale_expr = CompiledScalarExpr::from_expr(&Expr::slot(1));
        mg_cyclic.funnel_edges[1].parents = vec![0];
        mg_cyclic.funnel_edges[1].log_scale_expr = CompiledScalarExpr::from_expr(&Expr::slot(0));
        assert!(
            select_woodbury_block(&mg_cyclic, true, false).is_some(),
            "cyclic funnel_edges failing FunnelMap::compile must keep Woodbury eligible"
        );
    }

    #[test]
    fn stage0_all_decline_gates_emit_explicit_reasons() {
        use numenomics_ir::CompiledDensity;
        use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, OpaqueLeafSpec};
        use numenomics_ir::schema::{SupportConstraint, VarType};

        struct GraphTarget(FactorGraph);
        impl Target for GraphTarget {
            fn dim(&self) -> usize {
                self.0.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.0.eval_log_density(x).unwrap()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.0.eval_log_density_grad(x, grad).unwrap()
            }
        }

        let assert_declined_with = |outcome: Stage0Outcome, needle: &str, ctx: &str| match outcome {
            Stage0Outcome::Declined { notes, .. } => {
                assert!(
                    !notes.is_empty(),
                    "{ctx}: Stage-0 declined silently with empty notes"
                );
                assert!(
                    notes.iter().any(|n| n.contains(needle)),
                    "{ctx}: expected note containing {needle:?}, got {notes:?}"
                );
            }
            Stage0Outcome::Completed(_) => {
                panic!("{ctx}: expected Stage-0 to decline with {needle:?}, but it completed");
            }
        };

        // Build a valid 6D hierarchical Gaussian graph (dim=6: sigma + 5 Gaussian coords).
        let build_valid_6d = || {
            let mut g = FactorGraph::new();
            let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
            let s = g.add_block("s", pos, &[], false).unwrap();
            let w = g.add_block("w", VarType::Continuous, &[5], false).unwrap();
            g.add_factor("sp", FactorKind::Exponential, &[g.var(s, 0), Expr::c(1.0)])
                .unwrap();
            for k in 0..5 {
                g.add_factor(
                    format!("wp[{k}]"),
                    FactorKind::Normal,
                    &[g.var(w, k), Expr::c(0.0), g.var(s, 0)],
                )
                .unwrap();
                g.add_factor(
                    format!("y[{k}]"),
                    FactorKind::Normal,
                    &[Expr::c(0.2 * k as f64), g.var(w, k), Expr::c(1.0)],
                )
                .unwrap();
            }
            g
        };

        let g6 = build_valid_6d();
        let t6 = GraphTarget(g6.clone());
        let mut c6 = CompiledTarget::new(&t6, CompiledDensity::compile(&g6).unwrap());
        c6.certify(3).unwrap();
        let mg6 = ModelGraph::from_factor_graph("test", g6);
        let base_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 3,
            parallel_chains: false,
            ..CascadeConfig::default()
        };

        // 1a. Config gate: enable_whitebox_schur = false
        let mut cfg_no_schur = base_cfg.clone();
        cfg_no_schur.enable_whitebox_schur = false;
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_no_schur, Stopwatch::start(), false),
            "enable_whitebox_schur is false",
            "enable_whitebox_schur=false",
        );

        // 1b. Config gate: output_contract != IndependentBatch declines on Stage-0 models
        // that are NOT certified 1D collapsed-core squeeze-rejection models (e.g. LogNormal scale
        // prior), while certified 1D collapsed-core models (`g6` with Exponential prior) complete
        // cleanly under IntegralEstimate via SqueezeRejection1D.
        let mut g6_non_squeeze = FactorGraph::new();
        {
            let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
            let s = g6_non_squeeze.add_block("s", pos, &[], false).unwrap();
            let w = g6_non_squeeze
                .add_block("w", VarType::Continuous, &[5], false)
                .unwrap();
            g6_non_squeeze
                .add_factor(
                    "sp",
                    FactorKind::LogNormal,
                    &[g6_non_squeeze.var(s, 0), Expr::c(0.0), Expr::c(1.0)],
                )
                .unwrap();
            for k in 0..5 {
                g6_non_squeeze
                    .add_factor(
                        format!("wp[{k}]"),
                        FactorKind::Normal,
                        &[
                            g6_non_squeeze.var(w, k),
                            Expr::c(0.0),
                            g6_non_squeeze.var(s, 0),
                        ],
                    )
                    .unwrap();
                g6_non_squeeze
                    .add_factor(
                        format!("y[{k}]"),
                        FactorKind::Normal,
                        &[
                            Expr::c(0.2 * k as f64),
                            g6_non_squeeze.var(w, k),
                            Expr::c(1.0),
                        ],
                    )
                    .unwrap();
            }
        }
        let t6_ns = GraphTarget(g6_non_squeeze.clone());
        let mut c6_ns =
            CompiledTarget::new(&t6_ns, CompiledDensity::compile(&g6_non_squeeze).unwrap());
        c6_ns.certify(3).unwrap();
        let mg6_ns = ModelGraph::from_factor_graph("test", g6_non_squeeze);
        let mut cfg_contract = base_cfg.clone();
        cfg_contract.output_contract = OutputContract::IntegralEstimate;
        assert_declined_with(
            try_run_stage0_gaussian_collapse(
                &c6_ns,
                &mg6_ns,
                &cfg_contract,
                Stopwatch::start(),
                false,
            ),
            "output_contract",
            "non-IndependentBatch contract on non-squeeze Stage-0 model",
        );
        // Meanwhile `g6` (Exponential scale prior) is a certified 1D collapsed core and completes
        // cleanly under IntegralEstimate via SqueezeRejection1D!
        match try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_contract, Stopwatch::start(), false)
        {
            Stage0Outcome::Completed(out) => {
                assert_eq!(
                    out.diagnostics.kernel,
                    Some(CascadeKernel::SqueezeRejection1D)
                );
                assert!(out.integral_estimate.is_some());
            }
            Stage0Outcome::Declined { notes, .. } => {
                panic!(
                    "expected 1D collapsed-core g6 to complete under IntegralEstimate: {notes:?}"
                )
            }
        }

        // 1c. Config gate: force_kernel is set
        let mut cfg_forced = base_cfg.clone();
        cfg_forced.force_kernel = Some(CascadeKernel::AdaptiveWalnuts);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg6, &cfg_forced, Stopwatch::start(), false),
            "force_kernel",
            "force_kernel set",
        );

        // 2a. Graph gate: dim < 5
        let mut g_small = FactorGraph::new();
        let x_small = g_small
            .add_block("x", VarType::Continuous, &[3], false)
            .unwrap();
        for k in 0..3 {
            g_small
                .add_factor(
                    format!("p[{k}]"),
                    FactorKind::StdNormal,
                    &[g_small.var(x_small, k)],
                )
                .unwrap();
        }
        let mg_small = ModelGraph::from_factor_graph("test", g_small);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_small, &base_cfg, Stopwatch::start(), false),
            "dim=3 < 5",
            "dim < 5",
        );

        // 2b. Graph gate: empty factors
        let mut g_empty = FactorGraph::new();
        g_empty
            .add_block("x", VarType::Continuous, &[6], false)
            .unwrap();
        let mg_empty = ModelGraph::from_factor_graph("test", g_empty);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_empty, &base_cfg, Stopwatch::start(), false),
            "graph has no factors",
            "empty factors",
        );

        // 2c. Graph gate: discrete coordinates
        let mut g_disc = build_valid_6d();
        let cat = g_disc
            .add_block("cat", VarType::Categorical { k: 3 }, &[], false)
            .unwrap();
        g_disc
            .add_factor("cat_p", FactorKind::Expression, &[g_disc.var(cat, 0)])
            .unwrap();
        let mg_disc = ModelGraph::from_factor_graph("test", g_disc);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_disc, &base_cfg, Stopwatch::start(), false),
            "discrete coordinate(s)",
            "discrete coordinate",
        );

        // 2d. Graph gate: opaque factor present (includes count + first opaque name)
        let mut g_opaque = build_valid_6d();
        g_opaque
            .add_factor(
                "opaque_test",
                FactorKind::OpaqueLeaf(OpaqueLeafSpec {
                    name: "custom_unsupported_dist".to_owned(),
                    handle: None,
                }),
                &[Expr::Slot(0)],
            )
            .unwrap();
        let mg_opaque = ModelGraph::from_factor_graph("test", g_opaque);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_opaque, &base_cfg, Stopwatch::start(), false),
            "custom_unsupported_dist",
            "opaque leaf",
        );

        // 3. Affine peel mismatch gate
        let mut mg_peel = mg6.clone();
        mg_peel.requires_affine_peel = true;
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_peel, &base_cfg, Stopwatch::start(), false),
            "requires affine peel",
            "affine peel mismatch",
        );

        // 4a. Fully Gaussian model -> red_dim == 0
        let mut g_all_gauss = FactorGraph::new();
        let w_all = g_all_gauss
            .add_block("w", VarType::Continuous, &[6], false)
            .unwrap();
        for k in 0..6 {
            g_all_gauss
                .add_factor(
                    format!("p[{k}]"),
                    FactorKind::StdNormal,
                    &[g_all_gauss.var(w_all, k)],
                )
                .unwrap();
        }
        let mg_all_gauss = ModelGraph::from_factor_graph("test", g_all_gauss);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(
                &c6,
                &mg_all_gauss,
                &base_cfg,
                Stopwatch::start(),
                false,
            ),
            "reduced dim is 0",
            "fully Gaussian red_dim==0",
        );

        // 4b. Negative control: eliminated dim < 4 (all non-Gaussian Cauchy priors, dim=6 -> elim=0)
        let mut g_cauchy = FactorGraph::new();
        let u = g_cauchy
            .add_block("u", VarType::Continuous, &[6], false)
            .unwrap();
        for k in 0..6 {
            g_cauchy
                .add_factor(
                    format!("c[{k}]"),
                    FactorKind::Cauchy,
                    &[g_cauchy.var(u, k), Expr::c(0.0), Expr::c(1.0)],
                )
                .unwrap();
        }
        let mg_cauchy = ModelGraph::from_factor_graph("test", g_cauchy);
        assert_declined_with(
            try_run_stage0_gaussian_collapse(&c6, &mg_cauchy, &base_cfg, Stopwatch::start(), false),
            "eliminated dim 0 < 4",
            "non-Gaussian elim_dim < 4",
        );

        // 5. Missing pre-hoisted fast path (keep-dependent dense 25-clique on eliminated coords:
        //    compiles cleanly with `CompiledDensity`, planner discovers `GaussianMarginal`, but
        //    inconsistent per-coord keep-dependent scales reject `HoistedMultiGroup` and a
        //    25-clique exceeds `DynamicBlockArrowhead`'s `b_j <= 8, H <= 16` bound, so
        //    `fast_path_kind` returns None).
        let mut g_keep_dep = FactorGraph::new();
        let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
        let lam = g_keep_dep.add_block("lam", pos, &[], false).unwrap();
        let z = g_keep_dep
            .add_block("z", VarType::Continuous, &[25], false)
            .unwrap();
        g_keep_dep
            .add_factor(
                "lam_p",
                FactorKind::LogNormal,
                &[g_keep_dep.var(lam, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        for k in 0..25 {
            g_keep_dep
                .add_factor(
                    format!("zp[{k}]"),
                    FactorKind::StdNormal,
                    &[g_keep_dep.var(z, k)],
                )
                .unwrap();
        }
        let mut lin1 = g_keep_dep.var(lam, 0) * g_keep_dep.var(z, 0);
        let mut lin2 = g_keep_dep.var(z, 0);
        for k in 1..25 {
            lin1 = lin1 + g_keep_dep.var(z, k);
            lin2 = lin2 + g_keep_dep.var(lam, 0) * g_keep_dep.var(z, k);
        }
        g_keep_dep
            .add_factor(
                "y1",
                FactorKind::Normal,
                &[Expr::c(0.5), lin1, Expr::c(1.0)],
            )
            .unwrap();
        g_keep_dep
            .add_factor(
                "y2",
                FactorKind::Normal,
                &[Expr::c(-0.3), lin2, Expr::c(1.0)],
            )
            .unwrap();
        let mg_keep_dep = ModelGraph::from_factor_graph("test", g_keep_dep);
        let t_keep = GraphTarget(mg_keep_dep.graph.clone());
        let mut c_keep = CompiledTarget::new(
            &t_keep,
            CompiledDensity::compile(&mg_keep_dep.graph).unwrap(),
        );
        c_keep.certify(3).unwrap();
        assert_declined_with(
            try_run_stage0_gaussian_collapse(
                &c_keep,
                &mg_keep_dep,
                &base_cfg,
                Stopwatch::start(),
                false,
            ),
            "has no pre-hoisted fast path",
            "keep-dependent design missing fast path",
        );

        // 6. End-to-end check: run_cascade_with_model surfaces Stage-0 decline reason in
        //    `out.diagnostics.notes` on a negative-control model.
        let e2e_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            max_evals: 20_000,
            seed: 5,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade_with_model(&t_keep, Some(&mg_keep_dep), &e2e_cfg);
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.contains("Stage-0 declined:")
                    && n.contains("has no pre-hoisted fast path")),
            "expected Stage-0 decline reason in diagnostics.notes, got {:?}",
            out.diagnostics.notes
        );
    }

    #[test]
    fn symmetry_spread_repulls_frozen_z_chains_with_exact_roundtrip() {
        use numenomics_core::special::HALF_LN_2PI;

        struct SymmetricNealFunnel10D;
        impl Target for SymmetricNealFunnel10D {
            fn dim(&self) -> usize {
                10
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let v = x[0];
                let lp_v = -HALF_LN_2PI - 3.0_f64.ln() - 0.5 * (v / 3.0).powi(2);
                let inv_var = (-v).exp();
                let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
                let lp_x = -9.0 * HALF_LN_2PI - 4.5 * v - 0.5 * sq * inv_var;
                lp_v + lp_x
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let v = x[0];
                let inv_var = (-v).exp();
                let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
                grad[0] = -v / 9.0 - 4.5 + 0.5 * sq * inv_var;
                for j in 1..10 {
                    grad[j] = -x[j] * inv_var;
                }
                self.log_density(x)
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Exact
            }
        }

        let target = SymmetricNealFunnel10D;
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 80,
            seed: 11,
            parallel_chains: true,
            enable_symmetry: true,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let budget = EvalBudget::new(u64::MAX);
        let diag = CascadeDiagnostics {
            dim: target.dim(),
            output_contract: cfg.output_contract,
            requested_draws_per_chain: cfg.draws_per_chain,
            ..CascadeDiagnostics::default()
        };
        let core = run_cascade_core(&target, &cfg, &budget, None, Stopwatch::start(), diag);
        assert!(
            core.abstain_reason.is_none(),
            "abstained: {:?}",
            core.abstain_reason
        );
        assert!(
            core.diagnostics.symmetry_spread,
            "expected CoordinateSymmetry::spread to fire on symmetric 10D Neal funnel"
        );
        let tf = core
            .frozen_transport
            .as_ref()
            .expect("expected active frozen transport on 10D Neal funnel");
        assert!(!tf.is_identity());
        let z_coords = core
            .frozen_z_chains
            .as_ref()
            .expect("expected T^-1 re-pulled frozen_z_chains after symmetry spread");
        assert_eq!(z_coords.transport_id(), Some(tf.transport_id()));
        assert_eq!(z_coords.as_chains().len(), core.chains.len());

        // Verify every spread x-draw matches T(z) to numerical precision.
        let mut max_rel_err = 0.0_f64;
        for (x_ch, z_ch) in core.chains.iter().zip(z_coords.as_chains()) {
            assert_eq!(x_ch.len(), z_ch.len());
            for (x, z) in x_ch.iter().zip(z_ch) {
                let x_hat = tf.push_forward_draw(z);
                for (&xi, &xhi) in x.iter().zip(&x_hat) {
                    let rel = (xhi - xi).abs() / (1.0 + xi.abs());
                    max_rel_err = max_rel_err.max(rel);
                }
            }
        }
        assert!(
            max_rel_err < 1e-9,
            "symmetry-spread T^-1 re-pull mismatch: max_rel_err={max_rel_err:.3e}"
        );
    }

    #[test]
    fn symmetric_bimodal_2d_admits_frozen_student_imh_with_unbiased_moments() {
        // M1_exact_bimodal_2d: 0.5 N((-3.5, -3.5), I_2) + 0.5 N((+3.5, +3.5), I_2).
        // CoordinateSymmetry folds both modes into a single orbit representative; FrozenStudentImh
        // must unfold the symmetric orbit before checking `valid.len() >= 2` and sample both modes
        // with exact unbiased moments (`E[x_j] = 0`, `Var(x_j) = 3.5^2 + 1 = 13.25`).
        let mu = 3.5_f64;
        let target = crate::target::FnTarget::new(
            2,
            move |x: &[f64]| {
                let d1 = -0.5 * ((x[0] - mu).powi(2) + (x[1] - mu).powi(2));
                let d2 = -0.5 * ((x[0] + mu).powi(2) + (x[1] + mu).powi(2));
                let m = d1.max(d2);
                m + ((d1 - m).exp() + (d2 - m).exp()).ln() - core::f64::consts::LN_2
            },
            move |x: &[f64], g: &mut [f64]| {
                let d1 = -0.5 * ((x[0] - mu).powi(2) + (x[1] - mu).powi(2));
                let d2 = -0.5 * ((x[0] + mu).powi(2) + (x[1] + mu).powi(2));
                let m = d1.max(d2);
                let e1 = (d1 - m).exp();
                let e2 = (d2 - m).exp();
                let s = e1 + e2;
                let w1 = e1 / s;
                let w2 = e2 / s;
                g[0] = -w1 * (x[0] - mu) - w2 * (x[0] + mu);
                g[1] = -w1 * (x[1] - mu) - w2 * (x[1] + mu);
                m + s.ln() - core::f64::consts::LN_2
            },
        );
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 101,
            parallel_chains: true,
            enable_symmetry: true,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "symmetric bimodal 2D abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::FrozenStudentImh),
            "expected FrozenStudentImh on symmetric bimodal 2D, got {:?} (notes: {:?})",
            out.diagnostics.kernel,
            out.diagnostics.notes
        );
        let all_x0: Vec<f64> = out
            .chains
            .iter()
            .flat_map(|ch| ch.iter().map(|x| x[0]))
            .collect();
        let n = all_x0.len() as f64;
        let mean0 = all_x0.iter().sum::<f64>() / n;
        let var0 = all_x0.iter().map(|v| (v - mean0).powi(2)).sum::<f64>() / n;
        let pos_frac = all_x0.iter().filter(|&&v| v > 0.0).count() as f64 / n;
        assert!(mean0.abs() < 0.35, "mean0={mean0} far from 0");
        assert!((var0 - 13.25).abs() < 1.2, "var0={var0} far from 13.25");
        assert!(
            (pos_frac - 0.5).abs() < 0.06,
            "pos_frac={pos_frac} far from 0.5"
        );
    }

    #[test]
    fn stage0_reduced_target_gwide_standardized_residual_parity_and_invalid_sigma() {
        use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
        use numenomics_ir::planner::{PlannerConfig, compile as plan_compile};
        use numenomics_ir::schema::VarType;

        // End-to-end Stage0ReducedTarget regression for Astra Medium Final Gate Shard 1 P1:
        // verifies exact value and gradient parity against the reference FactorGraph across
        // overflow (`1e154`, `1.4e154`, `1e200`) and underflow (`1e-200`) scales, plus
        // fail-closed `-inf` rejection on invalid `sigma` (`<= 0`, `NaN`, `+inf`).
        let cases: &[(f64, f64, &str)] = &[
            (2e154, 1e154, "astra_1e154"),
            (2.8e154, 1.4e154, "overflow_1_4e154"),
            (2e200, 1e200, "overflow_1e200"),
            (2e-200, 1e-200, "underflow_1e_200"),
        ];

        for &(y_wide, sigma0, label) in cases {
            let mut fg = FactorGraph::new();
            fg.add_block("b", VarType::Continuous, &[5], false).unwrap();
            fg.add_block("log_sigma", VarType::Continuous, &[], false)
                .unwrap();
            fg.add_block("z", VarType::Continuous, &[], false).unwrap();
            for i in 0..5 {
                fg.add_factor(
                    format!("b_prior_{i}"),
                    FactorKind::StdNormal,
                    &[Expr::slot(i)],
                )
                .unwrap();
                fg.add_factor(
                    format!("bern_{i}"),
                    FactorKind::BernoulliLogit { y: true },
                    &[Expr::slot(i)],
                )
                .unwrap();
            }
            fg.add_factor(
                "log_sigma_prior",
                FactorKind::Normal,
                &[Expr::slot(5), Expr::c(sigma0.ln()), Expr::c(1.0)],
            )
            .unwrap();
            fg.add_factor("z_prior", FactorKind::StdNormal, &[Expr::slot(6)])
                .unwrap();
            let sigma = Expr::slot(5).exp();
            let sum_b =
                Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
            fg.add_factor(
                "obs_wide",
                FactorKind::Normal,
                &[Expr::c(y_wide), sum_b, sigma.clone()],
            )
            .unwrap();
            fg.add_factor(
                "obs_b0",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(0), sigma.clone()],
            )
            .unwrap();
            fg.add_factor(
                "obs_z",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(6), sigma],
            )
            .unwrap();

            let plan = plan_compile(&fg, &PlannerConfig::default()).expect("stage0 plan");
            let red = plan.reduced();
            assert_eq!(red.dim(), 6, "{label}: expected 6 remaining coords");
            let target = Stage0ReducedTarget::new(red);
            assert!(
                target.compiled_non_gm.is_some(),
                "{label}: expected compiled Stage-0 non-GM fast path"
            );

            let theta = [0.0, 0.0, 0.0, 0.0, 0.0, sigma0.ln()];
            let mut g_ref = [0.0; 6];
            let lp_ref = red.eval_log_density_grad(&theta, &mut g_ref).expect("ref");

            let lp_val = target.log_density(&theta);
            let mut g_got = [f64::NAN; 6];
            let lp_grad = target.log_density_grad(&theta, &mut g_got);

            assert!(
                lp_val.is_finite() && lp_grad.is_finite(),
                "{label}: Stage0ReducedTarget returned non-finite ({lp_val}, {lp_grad})"
            );
            assert!(
                (lp_val - lp_ref).abs() <= 1e-11 * lp_ref.abs().max(1.0),
                "{label}: log_density mismatch got={lp_val} vs ref={lp_ref}"
            );
            assert!(
                (lp_grad - lp_ref).abs() <= 1e-11 * lp_ref.abs().max(1.0),
                "{label}: log_density_grad lp mismatch got={lp_grad} vs ref={lp_ref}"
            );
            for j in 0..6 {
                let scale = g_ref[j].abs().max(1.0);
                assert!(
                    (g_got[j] - g_ref[j]).abs() <= 1e-10 * scale,
                    "{label}: grad[{j}] mismatch got={:e} vs ref={:e}",
                    g_got[j],
                    g_ref[j]
                );
            }
            if label == "astra_1e154" {
                assert!(
                    (lp_grad - (-1_077.530_495_664_890_9)).abs() < 1e-9,
                    "astra_1e154 lp={lp_grad}"
                );
                for (j, &gj) in g_got[..5].iter().enumerate() {
                    assert!((gj - 0.5).abs() < 1e-12, "astra_1e154 grad[{j}]={gj}");
                }
                assert!(
                    (g_got[5] - 1.0).abs() < 1e-12,
                    "astra_1e154 grad[5]={}",
                    g_got[5]
                );
            }
        }

        // Invalid sigma (`<= 0`, `NaN`, `+inf`) fail-closed check through Stage0ReducedTarget.
        let mut fg_bad = FactorGraph::new();
        fg_bad
            .add_block("b", VarType::Continuous, &[5], false)
            .unwrap();
        fg_bad
            .add_block("sigma", VarType::Continuous, &[], false)
            .unwrap();
        fg_bad
            .add_block("z", VarType::Continuous, &[], false)
            .unwrap();
        for i in 0..5 {
            fg_bad
                .add_factor(format!("bp_{i}"), FactorKind::StdNormal, &[Expr::slot(i)])
                .unwrap();
            fg_bad
                .add_factor(
                    format!("bern_{i}"),
                    FactorKind::BernoulliLogit { y: true },
                    &[Expr::slot(i)],
                )
                .unwrap();
        }
        fg_bad
            .add_factor("zp", FactorKind::StdNormal, &[Expr::slot(6)])
            .unwrap();
        let sum_b = Expr::slot(0) + Expr::slot(1) + Expr::slot(2) + Expr::slot(3) + Expr::slot(4);
        fg_bad
            .add_factor(
                "wide",
                FactorKind::Normal,
                &[Expr::c(1.0), sum_b, Expr::slot(5)],
            )
            .unwrap();
        fg_bad
            .add_factor(
                "obs_b0",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(0), Expr::slot(5)],
            )
            .unwrap();
        fg_bad
            .add_factor(
                "obs_z",
                FactorKind::Normal,
                &[Expr::c(0.0), Expr::slot(6), Expr::slot(5)],
            )
            .unwrap();
        let plan_bad = plan_compile(&fg_bad, &PlannerConfig::default()).expect("plan bad");
        let target_bad = Stage0ReducedTarget::new(plan_bad.reduced());
        for bad_sigma in [0.0_f64, -1.0, f64::NAN, f64::INFINITY] {
            let theta = [0.0, 0.0, 0.0, 0.0, 0.0, bad_sigma];
            assert_eq!(
                target_bad.log_density(&theta),
                f64::NEG_INFINITY,
                "Stage0ReducedTarget must reject sigma={bad_sigma}"
            );
            let mut g = [42.0; 6];
            assert_eq!(
                target_bad.log_density_grad(&theta, &mut g),
                f64::NEG_INFINITY,
                "Stage0ReducedTarget grad must reject sigma={bad_sigma}"
            );
            assert_eq!(g, [0.0; 6]);
        }
    }
}
