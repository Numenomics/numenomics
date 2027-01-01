//! Type-paired `InferenceResult`, `ResultPayload`, and column-major draw archives.
//!
//! Each `ResultPayload` variant embeds its matched diagnostic struct directly, making
//! impossible pairings (such as `WeightedParticles` + `ChainDiagnostics`) unrepresentable
//! at compile time. `InferenceResult` fields are private behind checked constructors and
//! read-only getters.

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cert::{CrownOsVerifier, GuaranteeLevel};
use crate::plan::{DeviceProfile, ExecutionPrecision};

/// Error returned when constructing an archive or [`InferenceResult`] with inconsistent invariants.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ResultError {
    /// Buffer length did not match `n_draws * n_chains * n_params` (or particle count).
    #[error("buffer length mismatch: expected {expected}, got {actual}")]
    BufferLengthMismatch {
        /// Expected number of elements.
        expected: usize,
        /// Actual number of elements.
        actual: usize,
    },
    /// `GuaranteeLevel` is incompatible with the paired `ResultPayload`.
    #[error("guarantee/payload mismatch: {detail}")]
    GuaranteePayloadMismatch {
        /// Human-readable explanation.
        detail: String,
    },
}

/// Execution provenance metadata stamped onto every [`InferenceResult`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunProvenance {
    /// Inference method name.
    pub method_name: String,
    /// Target Oracle name.
    pub oracle_name: String,
    /// Hardware device profile used.
    pub device_profile: DeviceProfile,
    /// Floating-point execution precision used.
    pub execution_precision: ExecutionPrecision,
    /// RNG algorithm specification (e.g. `"Philox-4x32-10"`).
    pub rng_spec: String,
    /// Root seed passed to the RNG.
    pub root_seed: u64,
    /// Whether execution was bound to a host interpreter GIL (e.g. Python callback).
    pub gil_bound: bool,
    /// Optional structured provenance notes (e.g. reparameterization passes, attestations).
    pub notes: Vec<String>,
}

/// Canonical column-major `[n_draws, n_chains, n_params]` draw storage backed by `Arc<[f64]>`.
///
/// Layout index: `draw + chain * n_draws + param * n_draws * n_chains`.
/// Ready for read-only zero-copy FFI views (`WRITEABLE = False` in `NumPy`,
/// `NumenomicsReadOnlyArray` in Julia) and single-copy `posterior::draws_array` in R.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainDrawsArchive {
    n_draws: usize,
    n_chains: usize,
    n_params: usize,
    param_names: Vec<String>,
    draws_unconstrained: Arc<[f64]>,
    draws_constrained: Option<Arc<[f64]>>,
}

impl ChainDrawsArchive {
    /// Construct a validated column-major `[n_draws, n_chains, n_params]` draw archive.
    ///
    /// # Errors
    /// Returns [`ResultError::BufferLengthMismatch`] if the buffer length does not equal
    /// `n_draws * n_chains * n_params`.
    pub fn new(
        n_draws: usize,
        n_chains: usize,
        n_params: usize,
        param_names: Vec<String>,
        draws_unconstrained: Arc<[f64]>,
        draws_constrained: Option<Arc<[f64]>>,
    ) -> Result<Self, ResultError> {
        let expected = n_draws
            .checked_mul(n_chains)
            .and_then(|v| v.checked_mul(n_params))
            .ok_or(ResultError::BufferLengthMismatch {
                expected: usize::MAX,
                actual: draws_unconstrained.len(),
            })?;
        if draws_unconstrained.len() != expected {
            return Err(ResultError::BufferLengthMismatch {
                expected,
                actual: draws_unconstrained.len(),
            });
        }
        Ok(Self {
            n_draws,
            n_chains,
            n_params,
            param_names,
            draws_unconstrained,
            draws_constrained,
        })
    }

    /// Number of post-warmup draws per chain.
    #[must_use]
    pub const fn n_draws(&self) -> usize {
        self.n_draws
    }

    /// Number of Markov chains.
    #[must_use]
    pub const fn n_chains(&self) -> usize {
        self.n_chains
    }

    /// Number of unconstrained parameters.
    #[must_use]
    pub const fn n_params(&self) -> usize {
        self.n_params
    }

    /// Optional parameter names.
    #[must_use]
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Read-only view of the column-major unconstrained draw buffer.
    #[must_use]
    pub fn draws_unconstrained(&self) -> &[f64] {
        &self.draws_unconstrained
    }

    /// Shared `Arc<[f64]>` handle for read-only FFI view export.
    #[must_use]
    pub fn draws_unconstrained_arc(&self) -> Arc<[f64]> {
        Arc::clone(&self.draws_unconstrained)
    }

    /// Optional read-only view of the constrained draw buffer.
    #[must_use]
    pub fn draws_constrained(&self) -> Option<&[f64]> {
        self.draws_constrained.as_deref()
    }

    /// Read a single element `(draw, chain, param)` in column-major order.
    #[must_use]
    pub fn get(&self, draw: usize, chain: usize, param: usize) -> Option<f64> {
        if draw >= self.n_draws || chain >= self.n_chains || param >= self.n_params {
            return None;
        }
        let idx = draw + chain * self.n_draws + param * self.n_draws * self.n_chains;
        self.draws_unconstrained.get(idx).copied()
    }
}

/// Classification of split-Rhat computation outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RhatStatus {
    /// Finite rank-normalized split-Rhat computed normally.
    Finite,
    /// Chains are constant at distinct values (`value == f64::INFINITY`).
    DivergentConstantChains,
    /// All chains are constant at the identical value (`value == f64::NAN`).
    UndefinedIdenticalConstants,
    /// Insufficient draws or chains to compute split-Rhat.
    InsufficientDraws,
}

/// MCMC chain convergence and sampling diagnostics (ONLY paired with `ResultPayload::ChainDraws`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChainDiagnostics {
    /// Uncapped scale-invariant rank-normalized split-Rhat per parameter.
    pub split_rank_rhat: Vec<f64>,
    /// Per-parameter split-Rhat status.
    pub rhat_status: Vec<RhatStatus>,
    /// Bulk effective sample size per parameter.
    pub ess_bulk: Vec<f64>,
    /// Tail effective sample size per parameter.
    pub ess_tail: Vec<f64>,
    /// Monte Carlo standard error per parameter.
    pub mcse: Vec<f64>,
    /// Energy Bayesian Fraction of Missing Information per chain.
    pub e_bfmi: Vec<f64>,
    /// Total divergent transitions.
    pub n_divergent: u64,
}

/// Honest Pareto tail-index diagnostic quality tier (Paper 14 / Vehtari et al. 2024).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TailIndexQuality {
    /// `k < 0.5`: finite variance; importance sampling is reliable.
    Good,
    /// `0.5 <= k < 0.7`: infinite variance; usable with caution / warning.
    WarnInfiniteVar,
    /// `k >= 0.7` (or undefined/failed): unreliable importance weights.
    Fail,
}

/// Outcome of tail-index estimation, preserving Paper 08's undefined tied-weight index
/// separately from Paper 14's explicit numerical sentinel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum TailIndexOutcome {
    /// Standard finite fitted tail index `k_hat`.
    Finite(f64),
    /// All importance weights (or tail exceedances) are tied — undefined (Paper 08 policy).
    TiedWeightsUndefined,
    /// All importance weights are tied — explicit numerical sentinel (Paper 14 policy).
    TiedWeightsSentinel(f64),
}

/// Importance-weighted particle archive (Papers 01, 04, 05, 08, 12 tractable, 13).
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedParticlesArchive {
    /// Number of particles `S`.
    pub n_particles: usize,
    /// Parameter dimension `D`.
    pub n_params: usize,
    /// Flat `[n_particles, n_params]` particle positions.
    pub particles: Arc<[f64]>,
    /// Raw unnormalized log importance weights of length `n_particles`.
    pub log_weights: Arc<[f64]>,
    /// Optional log marginal likelihood estimate `log Z_hat`.
    pub log_evidence_est: Option<f64>,
}

/// Importance-sampling diagnostics (ONLY paired with `ResultPayload::WeightedParticles`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImportanceDiagnostics {
    /// Primary Pareto tail index outcome.
    pub tail_index: TailIndexOutcome,
    /// Fitted log-spacing moment ratio `k_hat_gmr` (Paper 14).
    pub k_hat_gmr: Option<f64>,
    /// Second-order drift-adjusted `k_hat_2nd`.
    pub k_hat_2nd: Option<f64>,
    /// Heuristic conservative `k_hat_safe`.
    pub k_hat_safe: Option<f64>,
    /// Fisher-information buffered `k_hat_fisher`.
    pub k_hat_fisher: Option<f64>,
    /// Nested inner-tail drift estimate.
    pub tail_drift: Option<f64>,
    /// Quality tier under honest `< 0.5 / 0.5..0.7 / >= 0.7` thresholds.
    pub quality: TailIndexQuality,
    /// Kish importance-sampling effective sample size.
    pub ess_is: f64,
    /// Number of upper-tail order statistics `M` used for GPD fit.
    pub tail_len: usize,
}

/// Explicit completion status for Paper 10 coupled chains (forbids silently dropping unfinished pairs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompletionStatus {
    /// Every coupled pair met within the step budget.
    AllMet,
    /// One or more pairs hit the step cap and must be resumed or reported as censored.
    CensoredWithResumableState {
        /// Count of coupled pairs that did not meet before the step cap.
        unfinished_pairs: usize,
    },
}

/// Resumable state for a Paper 10 coupled pair that hit `max_steps` before coalescing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResumablePairState {
    /// Zero-based replicate index.
    pub replicate_id: u32,
    /// Current state of the leading chain `X_s`.
    pub x: Vec<f64>,
    /// Current state of the lagging chain `Y_{s - lag}`.
    pub y: Vec<f64>,
    /// Coupled step index `s` reached before censoring.
    pub step: usize,
    /// Partial Glynn–Rhee streaming sum accumulated up to `step`.
    pub partial_estimate: f64,
    /// Next `Philox-4x32-10` substream step index to resume from.
    pub next_substream_step: u64,
}

/// Lagged coupled-chain signed replicate archive (Paper 10).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SignedReplicateArchive {
    /// Identifier of the target observable `h(theta)`.
    pub observable_id: String,
    /// Coupling lag `L`.
    pub lag: usize,
    /// Averaging window start `k`.
    pub window_start: usize,
    /// Averaging window end `m`.
    pub window_end: usize,
    /// Signed Glynn–Rhee replicate values (`f64::NAN` for censored pairs).
    pub replicates: Vec<f64>,
    /// Meeting time `tau_r` for each replicate (`None` if censored).
    pub meeting_times: Vec<Option<u64>>,
    /// Explicit completion / censoring status.
    pub completion_status: CompletionStatus,
    /// Resumable states for any censored pairs that hit `max_steps` without coalescing.
    #[serde(default)]
    pub resumable_states: Vec<ResumablePairState>,
}

/// Diagnostics for signed unbiased coupled-chain estimates (Paper 10).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnbiasedDiagnostics {
    /// Unbiased mean across signed replicates (`None` whenever any replicate is censored).
    pub estimate_mean: Option<f64>,
    /// Standard error across replicates (`None` whenever any replicate is censored or `n < 2`).
    pub replicate_se: Option<f64>,
    /// Maximum observed meeting time across met pairs.
    pub max_meeting_time: Option<u64>,
    /// Number of censored (unfinished) pairs.
    pub n_censored: usize,
    /// `true` iff `n_censored == 0`.
    pub all_met: bool,
}

/// Diagnostics paired with `ResultPayload::CertifiedBound` (Papers 05, 09).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertificateDiagnostics {
    /// Verifier identifier (or `"unverified"` if `GuaranteeLevel::Uncertified`).
    pub verifier_id: String,
    /// Verified residual or outward-rounding margin.
    pub residual_margin: f64,
    /// Domain partition coverage ratio (1.0 for complete coverage).
    pub coverage_ratio: f64,
}

/// Multi-target FEP model graph relative evidence archive (Paper 06).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelGraphEvidenceArchive {
    /// Identifier of the reference vertex (log-evidence = 0.0).
    pub reference_vertex: String,
    /// Ordered vertex identifiers.
    pub vertex_ids: Vec<String>,
    /// Relative log-evidences for each vertex.
    pub relative_log_evidences: Vec<f64>,
    /// Flattened `V x V` shared-draw covariance matrix.
    pub covariance_flat: Vec<f64>,
}

/// Diagnostics paired with `ResultPayload::ModelGraphEvidence`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelGraphDiagnostics {
    /// Maximum cycle-closure residual across graph cycles.
    pub max_cycle_residual: f64,
    /// Number of evaluated bridge edges.
    pub edge_count: usize,
}

/// Structured audit / calibration / refusal verdict archive (Papers 03, 12, 13).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditVerdictArchive {
    /// Whether the audit passed.
    pub passed: bool,
    /// Human-readable verdict summary.
    pub summary: String,
    /// Structured refusal / failure reasons.
    pub refusal_reasons: Vec<String>,
}

/// Diagnostics paired with `ResultPayload::AuditVerdict`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditDiagnostics {
    /// Number of audit checks executed.
    pub checks_run: usize,
    /// Number of audit checks failed.
    pub checks_failed: usize,
}

/// Strictly type-paired payload + diagnostics variants.
///
/// Impossible combinations (e.g. `WeightedParticles` + `ChainDiagnostics`) are
/// unrepresentable at compile time.
#[derive(Clone, Debug, PartialEq)]
pub enum ResultPayload {
    /// Standard MCMC draws (NUTS, HMC, Papers 02, 07, 11).
    ChainDraws {
        /// Column-major `[n_draws, n_chains, n_params]` draw archive.
        data: ChainDrawsArchive,
        /// Paired chain diagnostics.
        diagnostics: ChainDiagnostics,
    },
    /// Importance-weighted particle clouds & evidence (Papers 01, 04, 05, 08, 12 tractable, 13).
    WeightedParticles {
        /// Particle positions and raw log-weights.
        data: WeightedParticlesArchive,
        /// Paired Paper 14 importance diagnostics.
        diagnostics: ImportanceDiagnostics,
    },
    /// Lagged coupled-chain signed replicates (Paper 10).
    SignedUnbiasedEstimate {
        /// Signed replicate values and meeting times.
        data: SignedReplicateArchive,
        /// Paired unbiased coupling diagnostics.
        diagnostics: UnbiasedDiagnostics,
    },
    /// Independently verifiable moment/mass bounds (Papers 05, 09).
    CertifiedBound {
        /// Lower bound endpoint.
        lower: f64,
        /// Upper bound endpoint.
        upper: f64,
        /// Paired certificate diagnostics.
        diagnostics: CertificateDiagnostics,
    },
    /// Multi-target relative log-evidences and shared-draw covariance (Paper 06).
    ModelGraphEvidence {
        /// Graph evidence archive.
        data: ModelGraphEvidenceArchive,
        /// Paired cycle-closure diagnostics.
        diagnostics: ModelGraphDiagnostics,
    },
    /// Structured verification, calibration, or refusal verdicts (Papers 03, 12, 13).
    AuditVerdict {
        /// Verdict archive.
        data: AuditVerdictArchive,
        /// Paired audit diagnostics.
        diagnostics: AuditDiagnostics,
    },
}

/// Private-field canonical inference result.
///
/// Constructible ONLY via [`InferenceResult::new`], which enforces payload/guarantee
/// consistency; exposes read-only getters (`provenance()`, `guarantee()`, `payload()`).
#[derive(Clone, Debug, PartialEq)]
pub struct InferenceResult {
    provenance: RunProvenance,
    guarantee: GuaranteeLevel,
    payload: ResultPayload,
}

impl InferenceResult {
    /// Checked constructor enforcing `GuaranteeLevel` × `ResultPayload` invariants.
    ///
    /// # Errors
    /// Returns [`ResultError::GuaranteePayloadMismatch`] if `GuaranteeLevel::Certified`
    /// is paired with a non-certifiable payload or with endpoints tighter than the
    /// verified certificate's bounds.
    pub fn new(
        provenance: RunProvenance,
        guarantee: GuaranteeLevel,
        payload: ResultPayload,
    ) -> Result<Self, ResultError> {
        if let GuaranteeLevel::Certified(ref cert) = guarantee {
            if !cert.verified_lower().is_finite()
                || !cert.verified_upper().is_finite()
                || cert.verified_lower() > cert.verified_upper()
            {
                return Err(ResultError::GuaranteePayloadMismatch {
                    detail: "verified certificate has non-finite or inverted endpoints".to_owned(),
                });
            }
            match &payload {
                ResultPayload::CertifiedBound {
                    lower,
                    upper,
                    diagnostics,
                } => {
                    if !lower.is_finite() || !upper.is_finite() || *lower > *upper {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: format!(
                                "CertifiedBound endpoints [{lower}, {upper}] must be finite with lower <= upper"
                            ),
                        });
                    }
                    if *lower > cert.verified_lower() || *upper < cert.verified_upper() {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: format!(
                                "CertifiedBound [{lower}, {upper}] does not enclose verified [{}, {}]",
                                cert.verified_lower(),
                                cert.verified_upper()
                            ),
                        });
                    }
                    if diagnostics.verifier_id != cert.verifier_id() {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: format!(
                                "CertificateDiagnostics verifier_id '{}' does not match certificate '{}'",
                                diagnostics.verifier_id,
                                cert.verifier_id()
                            ),
                        });
                    }
                }
                ResultPayload::WeightedParticles { data, .. } => {
                    if cert.verifier_id() != CrownOsVerifier::VERIFIER_ID {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: format!(
                                "WeightedParticles may only pair with a {} certificate, got '{}'",
                                CrownOsVerifier::VERIFIER_ID,
                                cert.verifier_id()
                            ),
                        });
                    }
                    let Some(log_z) = data.log_evidence_est else {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: "WeightedParticles with GuaranteeLevel::Certified requires finite log_evidence_est matching the verified mass bounds".to_owned(),
                        });
                    };
                    let z = log_z.exp();
                    if !log_z.is_finite()
                        || !z.is_finite()
                        || z < cert.verified_lower()
                        || z > cert.verified_upper()
                    {
                        return Err(ResultError::GuaranteePayloadMismatch {
                            detail: format!(
                                "WeightedParticles evidence exp({log_z}) = {z} does not lie within verified [{}, {}]",
                                cert.verified_lower(),
                                cert.verified_upper()
                            ),
                        });
                    }
                }
                ResultPayload::ChainDraws { .. }
                | ResultPayload::SignedUnbiasedEstimate { .. }
                | ResultPayload::ModelGraphEvidence { .. }
                | ResultPayload::AuditVerdict { .. } => {
                    return Err(ResultError::GuaranteePayloadMismatch {
                        detail: "GuaranteeLevel::Certified is only valid for CertifiedBound or matching CROWN-OS* WeightedParticles"
                            .to_owned(),
                    });
                }
            }
        }
        Ok(Self {
            provenance,
            guarantee,
            payload,
        })
    }

    /// Read-only access to execution provenance.
    #[must_use]
    pub const fn provenance(&self) -> &RunProvenance {
        &self.provenance
    }

    /// Read-only access to epistemic guarantee level.
    #[must_use]
    pub const fn guarantee(&self) -> &GuaranteeLevel {
        &self.guarantee
    }

    /// Read-only access to the type-paired result payload and diagnostics.
    #[must_use]
    pub const fn payload(&self) -> &ResultPayload {
        &self.payload
    }
}
