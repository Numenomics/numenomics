//! Declarative `inference-plan/v3` and `contract-program/v3` wire schemas matching
//! `Numenomics/pudding`'s Lean 4 `plan_validator` CLI byte-for-byte.
//!
//! **Zero runtime cost**: these types are constructed only when the user explicitly
//! invokes `--plan-json` / `numenomics plan` or during offline CI differential checks.
//! Never imported or executed on the sampling hot path.

use numenomics_core::oracle::NormalizationProvenance;
use serde::{Deserialize, Serialize};

/// Exact `Numenomics/pudding` commit SHA pinned by this schema and CI gate.
pub const PINNED_PUDDING_COMMIT: &str = "7693f8fb54c0c33fd9b522668e22d3805ab8a59d";

/// Schema identifier accepted by `plan_validator check-plan` and `check-rewrite`.
pub const INFERENCE_PLAN_V3_SCHEMA: &str = "inference-plan/v3";

/// Schema identifier accepted by `plan_validator check-contract`.
pub const CONTRACT_PROGRAM_V3_SCHEMA: &str = "contract-program/v3";

/// Normalization provenance wire tag mirroring `numenomics_core::norm::{ExactNorm, UpToConstant}`
/// (`#361`) and `NumenomicsPlan.NormTag` in `pudding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanNormTag {
    /// Normalizing constant is structurally certified exact (unlocks absolute `log Z`).
    ExactNorm,
    /// Density is known only up to an additive log-constant (relative `log Z` / MCMC only).
    UpToConstant,
}

impl PlanNormTag {
    /// Converts a runtime [`NormalizationProvenance`] audit result into the closed
    /// `inference-plan/v3` wire tag.
    #[must_use]
    pub const fn from_provenance(provenance: &NormalizationProvenance) -> Self {
        match provenance {
            NormalizationProvenance::Exact => Self::ExactNorm,
            NormalizationProvenance::Unnormalized
            | NormalizationProvenance::KnownRelative { .. }
            | NormalizationProvenance::Unknown => Self::UpToConstant,
        }
    }

    /// Returns the corresponding evidence estimand label for human/JSON metadata.
    #[must_use]
    pub const fn evidence_mode(self) -> &'static str {
        match self {
            Self::ExactNorm => "AbsoluteEvidence",
            Self::UpToConstant => "RelativeLogZ",
        }
    }
}

/// Closed enum of transport families backed by proved measure-change theorems in `pudding`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TransportFamily {
    /// `Cascade.Transforms.GroupWhitening.map_run`.
    GroupWhitening,
    /// `Cascade.Pullback.pullback_generic` (`det S != 0`).
    AffineWhitening,
    /// `Cascade.Transforms.Shear` (`det = 1`, exact forward-substitution inverse).
    QuadraticShear,
}

/// Closed enum of elimination pass tags in `inference-plan/v3`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanElimPass {
    /// Continuous Gaussian block-diagonal (`LogQuad`) elimination.
    LogQuad,
    /// Continuous dense RBF GP marginalization (`NumenomicsPPL.denseGp_sound`).
    DenseGp,
    /// Discrete HMM forward-algorithm marginalization (`NumenomicsPPL.HmmMarginal`).
    Hmm,
    /// Continuous dynamic sparse Gaussian / Schur block elimination.
    Schur,
}

/// Variable support kind declared on `PlanNode::Eliminate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanVarSupport {
    /// Unconstrained real coordinate (`(-∞, ∞)`).
    Real,
    /// Constrained/bounded real coordinate (e.g., positive, unit interval, simplex).
    Bounded,
    /// Finite discrete coordinate (e.g., HMM state).
    Discrete,
}

/// Sampler transition kernel tag on `PlanNode::Sample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanSamplerKernel {
    /// Fixed-length HMC.
    Hmc,
    /// Adaptive WALNUTS / NUTS micro-stepped sampler.
    AdaptiveWalnuts,
    /// Metropolis-Adjusted Microcanonical Sampler (MAMS).
    Mams,
}

/// Basin-evidence upper-bet mode (`NumenomicsPlan.BasinMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanBasinMode {
    /// Conservative production default (`min_k` across chains, exponent `1`).
    One,
    /// `K`-chain product `upperBetIndepChains` with burn-in bias budget `η >= 0`.
    IndepChains,
    /// Research-only mode (rejected by production `plan_validator check-plan`).
    GuardedIndepChains,
    /// Outside proved coverage (rejected by `plan_validator check-plan`).
    BulkEss,
}

/// Basin-evidence pilot/production fitting scheme (`NumenomicsPlan.FitScheme`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlanFitScheme {
    /// Pilot chains discarded before frozen production draw collection.
    PilotFrozen,
    /// Same-chain half split (rejected by `plan_validator check-plan`).
    SameChainHalfSplit,
}

/// One node in an `inference-plan/v3` DAG (`#[serde(tag = "op", deny_unknown_fields)]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum PlanNode {
    /// Base unnormalized density target.
    Target {
        /// Stable model / target identifier.
        name: String,
        /// Full base parameter dimension (`dim >= 1`).
        dim: usize,
        /// Normalization provenance tag (`ExactNorm` vs `UpToConstant`).
        norm: PlanNormTag,
    },
    /// Certified variable elimination (`measure` -> `kept_dim` kept prefix).
    Eliminate {
        /// Parent measure node index.
        measure: usize,
        /// Number of retained coordinates (`0 < kept_dim < measure.dim`).
        kept_dim: usize,
        /// Elimination pass family tag.
        pass: PlanElimPass,
        /// Support kind for each coordinate of `measure` (kept prefix first, eliminated suffix last).
        var_supports: Vec<PlanVarSupport>,
        /// Cross-coordinate support bound references for each coordinate of `measure`.
        support_deps: Vec<Vec<usize>>,
    },
    /// Fits a diffeomorphic transport map on `measure`.
    FitTransport {
        /// Target measure node index.
        measure: usize,
        /// Proved transport family.
        family: TransportFamily,
        /// Must be `true` (frozen after warmup) before `Pullback`.
        frozen: bool,
    },
    /// Pulls `measure` back through a frozen `transport` with Jacobian `log_det`.
    Pullback {
        /// Measure node index.
        measure: usize,
        /// Transport node index.
        transport: usize,
        /// Must be `true` to preserve exact normalizing constant.
        log_det: bool,
    },
    /// Draws `n_chains` chains from `measure` using `kernel`.
    Sample {
        /// Measure node index.
        measure: usize,
        /// Number of independent Markov chains (`n_chains >= 1`).
        n_chains: usize,
        /// Sampler transition kernel.
        kernel: PlanSamplerKernel,
    },
    /// Pushes `draws` forward through `transport` back to the parent measure's space.
    PushForward {
        /// Draws node index.
        draws: usize,
        /// Transport node index.
        transport: usize,
    },
    /// Bridge-sampling marginal-likelihood (`log Z`) estimator.
    BridgeLogZ {
        /// Measure node index (must match law of `draws`).
        measure: usize,
        /// Draws node index.
        draws: usize,
        /// Requested normalization level (`ExactNorm` requires an `ExactNorm` root target).
        norm: PlanNormTag,
    },
    /// Basin-evidence e-value upper bound on un-eliminated targets.
    BasinEvidence {
        /// Measure node index (must match law of `draws` and not be eliminated).
        measure: usize,
        /// Draws node index.
        draws: usize,
        /// Basin-evidence upper-bet mode (`One` or `IndepChains` in production).
        mode: PlanBasinMode,
        /// Pilot fitting scheme (`PilotFrozen` in production).
        fit_scheme: PlanFitScheme,
    },
}

/// One replay-verified compiler rewrite witness recorded inside the opaque `schedule` block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanRewriteWitness {
    /// Fixed compiler pass index (`1`, `3`, `4`, or `5`).
    pub pass: u8,
    /// Canonical rewrite rule identifier.
    pub rule: String,
    /// Fully qualified Lean 4 theorem name in `pudding`.
    pub theorem: String,
    /// Eliminated/rewritten target label.
    pub target: String,
    /// Hex-encoded SHA-256 digest of the replayed `RewriteCertificate`.
    pub cert_digest: String,
    /// Hex-encoded SHA-256 digest of the pre-rewrite density.
    pub pre_hash: String,
    /// Hex-encoded SHA-256 digest of the post-rewrite density.
    pub post_hash: String,
}

/// Structured compiler metadata emitted in the opaque `schedule` block of `inference-plan/v3`.
///
/// `plan_validator check-plan` validates the root schema strictly (`schema`, `nodes`, `outputs`,
/// `schedule`) while treating `schedule` as an opaque JSON object. Recording the unified RFC
/// epistemic partition (`status`, `proved_if_assumptions_hold`, `assumed`,
/// `claimed_by_optimizer`), rewrite witnesses, and `#361` normalization provenance here keeps
/// every emitted JSON document **directly pipeable** into `plan_validator check-plan` with zero
/// wrapper unwrapping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanScheduleMetadata {
    /// Unified RFC status vocabulary (`"ACCEPTED"` when all compile certificates replayed;
    /// never `"VERIFIED"`).
    pub status: String,
    /// Pinned `Numenomics/pudding` commit SHA defining the schema and Lean theorems.
    pub pudding_commit: String,
    /// Compiled model name.
    pub model: String,
    /// Hex-encoded SHA-256 content hash of the originating Level-1 `Model`.
    pub model_hash: String,
    /// Optimization pass stack level (`0..=7`).
    pub optimize: u8,
    /// Engine label (e.g., `"cascade"`, `"nuts"`).
    pub engine: String,
    /// Full parameter coordinate count before structural elimination.
    pub original_dim: usize,
    /// Sampling coordinate count after structural elimination.
    pub reduced_dim: usize,
    /// Number of replay-verified compiler rewrite certificates.
    pub certificates_verified: usize,
    /// Closed `#361` normalization tag (`ExactNorm` vs `UpToConstant`).
    pub norm_tag: PlanNormTag,
    /// Human-readable `#361` provenance audit label (`Exact`, `Unnormalized`, `KnownRelative`, `Unknown`).
    pub normalization_provenance: String,
    /// Evidence mode unlocked by `norm_tag` (`"AbsoluteEvidence"` vs `"RelativeLogZ"`).
    pub evidence_mode: String,
    /// Concrete replay-verified rewrite witnesses from Passes 1/3/4/5.
    pub rewrite_witnesses: Vec<PlanRewriteWitness>,
    /// Claims proved by Lean 4 / replay-verified certificates under the listed assumptions.
    pub proved_if_assumptions_hold: Vec<String>,
    /// Explicit assumptions outside the formal proof chain.
    pub assumed: Vec<String>,
    /// Optimizer/schedule/runtime metadata outside `check-plan`'s formal scope.
    pub claimed_by_optimizer: Vec<String>,
}

/// Complete `inference-plan/v3` JSON document directly accepted by `plan_validator check-plan`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeclarativeInferencePlan {
    /// Must equal [`INFERENCE_PLAN_V3_SCHEMA`] (`"inference-plan/v3"`).
    pub schema: String,
    /// Topologically ordered 8-op inference plan DAG.
    pub nodes: Vec<PlanNode>,
    /// Terminal output node indices.
    pub outputs: Vec<usize>,
    /// Opaque compiler schedule & epistemic metadata block.
    pub schedule: PlanScheduleMetadata,
}

/// Single-file rewrite pair `{ "before": ..., "after": ... }` accepted by
/// `plan_validator check-rewrite`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewritePlanPair {
    /// Pre-rewrite baseline plan.
    pub before: DeclarativeInferencePlan,
    /// Post-rewrite optimized plan.
    pub after: DeclarativeInferencePlan,
}

/// One imperative statement in a `contract-program/v3` trace (`#[serde(tag = "stmt")]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stmt", deny_unknown_fields)]
pub enum ContractStmt {
    /// Declares a base target measure variable.
    DeclareTarget {
        /// Fresh SSA output variable name.
        out: String,
        /// Target name.
        name: String,
        /// Base parameter dimension.
        dim: usize,
        /// Normalization tag (`ExactNorm` vs `UpToConstant`).
        norm: PlanNormTag,
    },
    /// Runs an elimination pass on a bound measure variable.
    RunEliminate {
        /// Fresh SSA output variable name.
        out: String,
        /// Input measure variable name.
        measure: String,
        /// Number of retained coordinates.
        kept_dim: usize,
        /// Elimination pass tag.
        pass: PlanElimPass,
        /// Coordinate support declarations.
        var_supports: Vec<PlanVarSupport>,
        /// Coordinate support bound dependencies.
        support_deps: Vec<Vec<usize>>,
    },
    /// Fits an initially unfrozen transport on `measure`.
    FitTransport {
        /// Fresh SSA transport variable name.
        out: String,
        /// Measure variable name.
        measure: String,
        /// Transport family.
        family: TransportFamily,
    },
    /// Freezes a previously fitted transport before pullback/production use.
    FreezeTransport {
        /// Transport variable name.
        transport: String,
    },
    /// Pulls `measure` back through a frozen `transport`.
    RunPullback {
        /// Fresh SSA output measure variable name.
        out: String,
        /// Input measure variable name.
        measure: String,
        /// Frozen transport variable name.
        transport: String,
        /// Must be `true` to include Jacobian log-determinant.
        log_det: bool,
    },
    /// Draws Markov chains from `measure`.
    RunSample {
        /// Fresh SSA draws variable name.
        out: String,
        /// Measure variable name.
        measure: String,
        /// Number of chains (`>= 1`).
        n_chains: usize,
        /// Sampler transition kernel.
        kernel: PlanSamplerKernel,
        /// Whether interior leapfrog log-prob evaluation is elided (HMC only).
        elide_interior_lp: bool,
        /// Must be `false` (state-dependent guards are rejected).
        state_dependent_guard: bool,
    },
    /// Pushes `draws` forward through `transport`.
    RunPushForward {
        /// Fresh SSA draws variable name.
        out: String,
        /// Draws variable name.
        draws: String,
        /// Transport variable name.
        transport: String,
    },
    /// Estimates bridge `log Z` from `measure` and `draws`.
    RunBridgeLogZ {
        /// Measure variable name.
        measure: String,
        /// Draws variable name.
        draws: String,
        /// Requested normalization level.
        norm: PlanNormTag,
    },
    /// Computes basin-evidence upper bound on un-eliminated `measure` and `draws`.
    RunBasinEvidence {
        /// Measure variable name.
        measure: String,
        /// Draws variable name.
        draws: String,
        /// Production basin mode (`One` or `IndepChains`).
        mode: PlanBasinMode,
        /// Pilot fitting scheme (`PilotFrozen`).
        fit_scheme: PlanFitScheme,
    },
    /// Allocates a live slice `[offset, offset + len)` in the flat `ScratchArena`.
    AllocSlice {
        /// Fresh SSA slice name.
        name: String,
        /// Starting element offset.
        offset: usize,
        /// Slice length.
        len: usize,
    },
    /// Executes a kernel reading initialized `reads` and writing disjoint `writes`.
    KernelWrite {
        /// Initialized live slices read by the kernel.
        reads: Vec<String>,
        /// Pairwise disjoint live slices written by the kernel (disjoint from `reads`).
        writes: Vec<String>,
    },
    /// Frees a live arena slice.
    FreeSlice {
        /// Live slice name to release.
        name: String,
    },
}

/// Complete `contract-program/v3` JSON document accepted by `plan_validator check-contract`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContractProgram {
    /// Must equal [`CONTRACT_PROGRAM_V3_SCHEMA`] (`"contract-program/v3"`).
    pub schema: String,
    /// Total element capacity of the flat `ScratchArena`.
    pub arena_size: usize,
    /// Ordered imperative contract statements.
    pub stmts: Vec<ContractStmt>,
}
