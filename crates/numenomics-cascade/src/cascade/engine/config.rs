//! Public configuration and scheduling types for the Cascade engine.

use numenomics_ir::ModelGraph;
use serde::{Deserialize, Serialize};

use super::basin_explorers;
use super::fisher_damping::{FisherDampingConfig, WarmupDisagreementConfig};
use super::scout::DiscoveredBasin;
use super::target_ess::TargetEssConfig;
use super::trace::Trace;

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
