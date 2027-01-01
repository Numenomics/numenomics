//! Declarative `inference-plan/v3` and `contract-program/v3` wire schemas matching
//! `Numenomics/pudding`'s Lean 4 `plan_validator` CLI byte-for-byte.
//!
//! **Zero runtime cost**: these types are constructed only when the user explicitly
//! invokes `--plan-json` / `numenomics plan` or during offline CI differential checks.
//! Never imported or executed on the sampling hot path.

use numenomics_core::oracle::NormalizationProvenance;
use serde::{Deserialize, Serialize};

/// Exact `Numenomics/pudding` commit SHA pinned by this schema and CI gate.
pub const PINNED_PUDDING_COMMIT: &str = "8c71b251326b3822e9315233c6a683b9f505a550";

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
#[serde(deny_unknown_fields)]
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
/// `schedule`) while treating `schedule` as an opaque JSON object. Recording the proposed status
/// (`"UNVALIDATED"` until externally checked by `plan_validator`), compiler certificate replay
/// outcome (`compiler_cert_replay`), constrained/unconstrained dimensions, rewrite witnesses,
/// and `#361` normalization provenance here keeps every emitted JSON document **directly
/// pipeable** into `plan_validator check-plan` without claiming external validator acceptance
/// before `plan_validator` runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanScheduleMetadata {
    /// Plan validation status prior to `plan_validator` (`"UNVALIDATED"` for emitted plans;
    /// `"ACCEPTED"` / `"REJECTED"` is produced exclusively by `plan_validator` receipts, and
    /// `"VERIFIED"` is never emitted).
    pub status: String,
    /// Outcome of local Rust compiler certificate replay (`"PASSED"` or `"NO_REWRITES"`).
    pub compiler_cert_replay: String,
    /// Pinned `Numenomics/pudding` commit SHA defining the schema and Lean theorems.
    pub pudding_commit: String,
    /// Compiled model name.
    pub model: String,
    /// Hex-encoded SHA-256 content hash of the originating Level-1 `Model`.
    pub model_hash: String,
    /// Optimization pass stack level (`0..=7`).
    pub optimize: u8,
    /// Engine label (`"cascade"` or `"nuts"`).
    pub engine: String,
    /// Production output contract (`"IndependentBatch"` or `"IntegralEstimate"`).
    pub output_contract: String,
    /// Full constrained parameter coordinate count before structural elimination.
    pub original_constrained_dim: usize,
    /// Constrained parameter coordinate count after structural elimination (before Pass 6 bijectors).
    pub reduced_constrained_dim: usize,
    /// Sampling-space coordinate count before structural elimination (accounting for Pass 6 bijectors).
    pub original_dim: usize,
    /// Sampling-space coordinate count after structural elimination & Pass 6 bijectors
    /// (matches production `try_count_reduced_coords`).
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
    /// Claims proved by compiler replay-verified certificates / `#361` audit under the listed assumptions.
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeOwned;
    use serde_json::Value;

    fn assert_roundtrip_and_rejects_unknown_field<T>(value: &T, label: &str)
    where
        T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let mut serialized = serde_json::to_value(value).expect("serialize wire value");
        let parsed: T = serde_json::from_value(serialized.clone())
            .unwrap_or_else(|e| panic!("{label}: valid wire value failed roundtrip: {e}"));
        assert_eq!(&parsed, value, "{label}: roundtrip mismatch");

        let obj = serialized
            .as_object_mut()
            .unwrap_or_else(|| panic!("{label}: expected JSON object"));
        obj.insert("__unknown_extra_field".to_owned(), Value::Bool(true));
        let err = serde_json::from_value::<T>(serialized).expect_err(&format!(
            "{label}: MUST reject unknown field `__unknown_extra_field`"
        ));
        assert!(
            err.to_string().contains("unknown field"),
            "{label}: expected `unknown field` error, got `{err}`"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn all_plan_v3_and_contract_v3_wire_types_reject_unknown_fields() {
        let plan_nodes = vec![
            PlanNode::Target {
                name: "m".to_owned(),
                dim: 3,
                norm: PlanNormTag::ExactNorm,
            },
            PlanNode::Eliminate {
                measure: 0,
                kept_dim: 1,
                pass: PlanElimPass::LogQuad,
                var_supports: vec![
                    PlanVarSupport::Real,
                    PlanVarSupport::Real,
                    PlanVarSupport::Real,
                ],
                support_deps: vec![vec![], vec![], vec![]],
            },
            PlanNode::FitTransport {
                measure: 1,
                family: TransportFamily::GroupWhitening,
                frozen: true,
            },
            PlanNode::Pullback {
                measure: 1,
                transport: 2,
                log_det: true,
            },
            PlanNode::Sample {
                measure: 3,
                n_chains: 4,
                kernel: PlanSamplerKernel::AdaptiveWalnuts,
            },
            PlanNode::PushForward {
                draws: 4,
                transport: 2,
            },
            PlanNode::BridgeLogZ {
                measure: 1,
                draws: 5,
                norm: PlanNormTag::ExactNorm,
            },
            PlanNode::BasinEvidence {
                measure: 0,
                draws: 5,
                mode: PlanBasinMode::One,
                fit_scheme: PlanFitScheme::PilotFrozen,
            },
        ];
        for (i, node) in plan_nodes.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(node, &format!("PlanNode[{i}]"));
        }

        let witness = PlanRewriteWitness {
            pass: 4,
            rule: "logquad_block_diag".to_owned(),
            theorem: "NumenomicsPPL.logQuad_blockDiag_sound".to_owned(),
            target: "theta".to_owned(),
            cert_digest: "deadbeef".to_owned(),
            pre_hash: "1111".to_owned(),
            post_hash: "2222".to_owned(),
        };
        assert_roundtrip_and_rejects_unknown_field(&witness, "PlanRewriteWitness");

        let schedule = PlanScheduleMetadata {
            status: "UNVALIDATED".to_owned(),
            compiler_cert_replay: "PASSED".to_owned(),
            pudding_commit: PINNED_PUDDING_COMMIT.to_owned(),
            model: "m".to_owned(),
            model_hash: "abcd".to_owned(),
            optimize: 6,
            engine: "cascade".to_owned(),
            output_contract: "IndependentBatch".to_owned(),
            original_constrained_dim: 3,
            reduced_constrained_dim: 1,
            original_dim: 3,
            reduced_dim: 1,
            certificates_verified: 1,
            norm_tag: PlanNormTag::ExactNorm,
            normalization_provenance: "Exact".to_owned(),
            evidence_mode: "AbsoluteEvidence".to_owned(),
            rewrite_witnesses: vec![witness],
            proved_if_assumptions_hold: vec!["claim".to_owned()],
            assumed: vec!["assumption".to_owned()],
            claimed_by_optimizer: vec!["schedule".to_owned()],
        };
        assert_roundtrip_and_rejects_unknown_field(&schedule, "PlanScheduleMetadata");

        let plan = DeclarativeInferencePlan {
            schema: INFERENCE_PLAN_V3_SCHEMA.to_owned(),
            nodes: plan_nodes,
            outputs: vec![5],
            schedule,
        };
        assert_roundtrip_and_rejects_unknown_field(&plan, "DeclarativeInferencePlan");

        let pair = RewritePlanPair {
            before: plan.clone(),
            after: plan,
        };
        assert_roundtrip_and_rejects_unknown_field(&pair, "RewritePlanPair");

        let stmts = vec![
            ContractStmt::DeclareTarget {
                out: "t0".to_owned(),
                name: "m".to_owned(),
                dim: 3,
                norm: PlanNormTag::ExactNorm,
            },
            ContractStmt::RunEliminate {
                out: "m1".to_owned(),
                measure: "t0".to_owned(),
                kept_dim: 1,
                pass: PlanElimPass::LogQuad,
                var_supports: vec![
                    PlanVarSupport::Real,
                    PlanVarSupport::Real,
                    PlanVarSupport::Real,
                ],
                support_deps: vec![vec![], vec![], vec![]],
            },
            ContractStmt::FitTransport {
                out: "tr0".to_owned(),
                measure: "m1".to_owned(),
                family: TransportFamily::AffineWhitening,
            },
            ContractStmt::FreezeTransport {
                transport: "tr0".to_owned(),
            },
            ContractStmt::RunPullback {
                out: "m2".to_owned(),
                measure: "m1".to_owned(),
                transport: "tr0".to_owned(),
                log_det: true,
            },
            ContractStmt::RunSample {
                out: "d0".to_owned(),
                measure: "m2".to_owned(),
                n_chains: 4,
                kernel: PlanSamplerKernel::Hmc,
                elide_interior_lp: true,
                state_dependent_guard: false,
            },
            ContractStmt::RunPushForward {
                out: "d1".to_owned(),
                draws: "d0".to_owned(),
                transport: "tr0".to_owned(),
            },
            ContractStmt::RunBridgeLogZ {
                measure: "m1".to_owned(),
                draws: "d1".to_owned(),
                norm: PlanNormTag::ExactNorm,
            },
            ContractStmt::RunBasinEvidence {
                measure: "t0".to_owned(),
                draws: "d1".to_owned(),
                mode: PlanBasinMode::One,
                fit_scheme: PlanFitScheme::PilotFrozen,
            },
            ContractStmt::AllocSlice {
                name: "q_buf".to_owned(),
                offset: 0,
                len: 1,
            },
            ContractStmt::KernelWrite {
                reads: vec![],
                writes: vec!["q_buf".to_owned()],
            },
            ContractStmt::FreeSlice {
                name: "q_buf".to_owned(),
            },
        ];
        for (i, stmt) in stmts.iter().enumerate() {
            assert_roundtrip_and_rejects_unknown_field(stmt, &format!("ContractStmt[{i}]"));
        }
        assert_roundtrip_and_rejects_unknown_field(
            &ContractProgram {
                schema: CONTRACT_PROGRAM_V3_SCHEMA.to_owned(),
                arena_size: 2,
                stmts,
            },
            "ContractProgram",
        );
    }
}
