//! Thread-affinity-safe, capability-stratified Oracle hierarchy.
//!
//! Separates caller-thread evaluation (`DensityOracle`, `SimulatorOracle`) from
//! multi-thread worker evaluation (`SyncOracle`, `SyncSimulatorOracle`), and
//! provides `dyn`-compatible erased evaluators with zero associated types and
//! zero `const`-generic trait-object methods.

use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::rng::Substream;

pub use crate::norm::{
    AbsoluteEvidence, ExactNorm, ExactNormalized, ExactProof, HasNormalization, NormGuard, NormTag,
    NormalizationError, RelativeLogZ, TaggedLogZ, UpToConstant,
};

/// Declares which OS threads may legally invoke an Oracle's evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionAffinity {
    /// MUST execute strictly on the OS thread that created/registered the Oracle.
    /// Mandatory for R callbacks, default Julia `@cfunction` callbacks, unverified
    /// Python callbacks, and WASM.
    CallerThreadOnly,
    /// May execute on another OS thread only under strict mutual exclusion
    /// (e.g., opt-in process-global Stan AD lock for non-`STAN_THREADS` `BridgeStan`).
    /// NEVER valid for independent parallel dispatch.
    AnyThreadSerialized,
    /// Truly thread-safe across independent concurrent OS worker threads.
    /// Independent parallel dispatch requires BOTH `ExecutionAffinity::ConcurrentWorkers`
    /// AND implementing `SyncOracle` (or `SyncSimulatorOracle`).
    ConcurrentWorkers,
}

/// Declares the mathematical provenance of an Oracle's derivatives (gradient / Hessian / HVP).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DerivativeSource {
    /// Exact algorithmic differentiation (e.g. Stan `BRIDGESTAN_AD_HESSIAN=true`, JAX, `num-dual`).
    ExactAd,
    /// Finite-difference numerical approximation (e.g. default `BridgeStan` Hessian).
    FiniteDifference,
    /// Hand-coded closed-form analytical derivatives.
    Analytical,
    /// Frozen surrogate / approximate derivative model (e.g. Paper 11 draft oracle).
    Surrogate,
}

/// Bitmask declaring the stratified mathematical capabilities supported by an Oracle.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CapabilitySet(u64);

impl CapabilitySet {
    /// Empty capability set.
    pub const NONE: Self = Self(0);
    /// Tier 0: scalar `log_density`.
    pub const LOG_DENSITY: Self = Self(1 << 0);
    /// Tier 0 optional: unconstrained -> constrained transform.
    pub const CONSTRAIN: Self = Self(1 << 1);
    /// Tier 1: gradient `log_density_grad`.
    pub const GRAD: Self = Self(1 << 2);
    /// Tier 2a: Hessian-vector product `log_density_hvp`.
    pub const HVP: Self = Self(1 << 3);
    /// Tier 2a: full dense Hessian `log_density_hessian`.
    pub const HESSIAN: Self = Self(1 << 4);
    /// Tier 2a: 3rd/4th-order derivative probes.
    pub const HIGHER_ORDER_DERIV: Self = Self(1 << 5);
    /// Tier 2b: batched scalar `log_density_batch` (no exact grad required; Paper 11).
    pub const BATCH_LOG_DENSITY: Self = Self(1 << 6);
    /// Tier 2b: batched gradient `log_density_grad_batch`.
    pub const BATCH_GRAD: Self = Self(1 << 7);
    /// Tier 2c: deterministic low-precision force evaluation (Paper 02).
    pub const MIXED_PRECISION: Self = Self(1 << 8);
    /// Tier 2c: frozen surrogate draft oracle (Paper 11).
    pub const DRAFT_ORACLE: Self = Self(1 << 9);
    /// Tier 3a: 4th-order affine ray Taylor jet (Paper 01).
    pub const TAYLOR_JET_AFFINE: Self = Self(1 << 10);
    /// Tier 3a: 4th-order curved Taylor path jet (Paper 01).
    pub const TAYLOR_PATH_JET: Self = Self(1 << 11);
    /// Tier 3b: split prior + likelihood evaluation (Paper 13).
    pub const SPLIT_PRIOR_LIK: Self = Self(1 << 12);
    /// Tier 3b: pointwise observation log-likelihoods.
    pub const POINTWISE_LOG_LIK: Self = Self(1 << 13);
    /// Tier 3b: pointwise observation scores.
    pub const POINTWISE_SCORES: Self = Self(1 << 14);
    /// Tier 3b: pointwise observation curvatures / leverages (HC2).
    pub const POINTWISE_CURVATURE: Self = Self(1 << 15);
    /// Tier 4a: white-box DAG IR (Paper 07).
    pub const WHITEBOX_DAG: Self = Self(1 << 16);
    /// Tier 4a: CROWN-OS* box-bound problem (Paper 05).
    pub const BOX_BOUND_PROBLEM: Self = Self(1 << 17);
    /// Tier 4a: Stein-SOS polynomial moment problem (Paper 09).
    pub const POLYNOMIAL_MOMENT_PROBLEM: Self = Self(1 << 18);
    /// Tier 4b: FEP multi-target model graph (Paper 06).
    pub const MODEL_GRAPH: Self = Self(1 << 19);
    /// Tier 4c: likelihood-free simulator (`sample_prior`, `simulate_data`).
    pub const SIMULATOR: Self = Self(1 << 20);
    /// Tier 4c: conditionable on observed data (`condition_on`).
    pub const CONDITIONABLE: Self = Self(1 << 21);
    /// Tier 4c: tractable generative simulator implementing both density and simulator.
    pub const TRACTABLE_SIMULATOR: Self = Self(1 << 22);

    /// Return the raw bitmask.
    #[must_use]
    pub const fn bits(self) -> u64 {
        self.0
    }

    /// Construct from raw bits.
    #[must_use]
    pub const fn from_bits_truncate(bits: u64) -> Self {
        Self(bits)
    }

    /// Union of two capability sets.
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Intersection of two capability sets.
    #[must_use]
    pub const fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Capabilities in `self` that are not in `other`.
    #[must_use]
    pub const fn difference(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns `true` if `self` contains all bits in `other`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if no capability bits are set.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for CapabilitySet {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for CapabilitySet {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for CapabilitySet {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        self.intersection(rhs)
    }
}

impl BitAndAssign for CapabilitySet {
    fn bitand_assign(&mut self, rhs: Self) {
        self.0 &= rhs.0;
    }
}

/// Dominating reference measure for a density Oracle.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReferenceMeasure {
    /// Standard Lebesgue measure on `R^d`.
    Lebesgue,
    /// Discrete counting measure (rejected by continuous Euclidean samplers).
    Counting,
    /// Product of continuous and discrete measures.
    ProductMixed,
    /// Custom user-declared reference measure.
    Custom {
        /// Human-readable description of the measure.
        description: String,
    },
}

/// Coordinate space in which an Oracle's parameters `theta` live.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoordinateSpace {
    /// Unconstrained `R^d` Euclidean coordinates.
    UnconstrainedEuclidean,
    /// Direct constrained parameter space.
    ConstrainedDirect,
    /// Explicitly named transformed coordinate space.
    Transformed {
        /// Identifier of the coordinate transform.
        transform_id: String,
    },
}

/// Epistemic provenance of the normalizing constant of a log-density Oracle.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NormalizationProvenance {
    /// All normalizing constants verified/known (analytic closed-form or attested).
    Exact,
    /// Normalized up to a shared additive log-constant matching another Oracle with `ref_id`.
    KnownRelative {
        /// Shared reference identifier for relative evidence comparisons.
        ref_id: String,
    },
    /// Normalizing constants intentionally omitted (e.g., `BridgeStan` `propto = true`).
    Unnormalized,
    /// Normalization provenance unknown or unverified (default for black-box callbacks).
    Unknown,
}

/// Full measure, coordinate, Jacobian, and normalization provenance for a density Oracle.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DensitySemantics {
    /// Dominating reference measure.
    pub reference_measure: ReferenceMeasure,
    /// Parameter coordinate space.
    pub coordinate_space: CoordinateSpace,
    /// Provenance of the log-normalizing constant.
    pub normalization: NormalizationProvenance,
    /// `true` if the unconstrained change-of-variables `log|det J|` is included.
    pub includes_jacobian: bool,
}

impl DensitySemantics {
    /// Convenience constructor for standard exact Lebesgue unconstrained densities.
    #[must_use]
    pub const fn exact_lebesgue() -> Self {
        Self {
            reference_measure: ReferenceMeasure::Lebesgue,
            coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
            normalization: NormalizationProvenance::Exact,
            includes_jacobian: true,
        }
    }

    /// Convenience constructor for unnormalized Lebesgue unconstrained densities.
    #[must_use]
    pub const fn unnormalized_lebesgue() -> Self {
        Self {
            reference_measure: ReferenceMeasure::Lebesgue,
            coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
            normalization: NormalizationProvenance::Unnormalized,
            includes_jacobian: true,
        }
    }
}

/// Dimensional and conditioning semantics for a simulator Oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SimulatorSemantics {
    /// Parameter dimension.
    pub param_dim: usize,
    /// Simulated data dimension.
    pub data_dim: usize,
    /// Whether `condition_on(y_obs)` is supported.
    pub supports_conditioning: bool,
}

/// Distinguishes density targets, likelihood-free simulators, and tractable generative models.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OracleKind {
    /// Density-only target.
    Density(DensitySemantics),
    /// Likelihood-free simulator (Paper 12 / SBI). Carries NO `DensitySemantics`.
    SimulatorOnly(SimulatorSemantics),
    /// Tractable generative model implementing both density and simulator contracts.
    TractableSimulator {
        /// Density semantics.
        density: DensitySemantics,
        /// Simulator semantics.
        simulator: SimulatorSemantics,
    },
}

impl OracleKind {
    /// Return the `DensitySemantics` if this Oracle supports density evaluation.
    #[must_use]
    pub const fn density_semantics(&self) -> Option<&DensitySemantics> {
        match self {
            Self::Density(d) | Self::TractableSimulator { density: d, .. } => Some(d),
            Self::SimulatorOnly(_) => None,
        }
    }

    /// Return the `SimulatorSemantics` if this Oracle supports simulation.
    #[must_use]
    pub const fn simulator_semantics(&self) -> Option<&SimulatorSemantics> {
        match self {
            Self::SimulatorOnly(s) | Self::TractableSimulator { simulator: s, .. } => Some(s),
            Self::Density(_) => None,
        }
    }

    /// Returns `true` if this Oracle is a pure likelihood-free simulator.
    #[must_use]
    pub const fn is_simulator_only(&self) -> bool {
        matches!(self, Self::SimulatorOnly(_))
    }
}

/// Complete self-description of an Oracle used by bound plan validation and provenance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OracleDescriptor {
    /// Human-readable model/target name.
    pub name: String,
    /// Parameter dimension (unconstrained dimension for density targets).
    pub dim: usize,
    /// Density vs simulator kind and semantics.
    pub kind: OracleKind,
    /// Thread-affinity contract.
    pub affinity: ExecutionAffinity,
    /// Advertised mathematical capabilities.
    pub capabilities: CapabilitySet,
    /// Provenance of gradients, if `GRAD` is supported.
    pub grad_source: Option<DerivativeSource>,
    /// Provenance of Hessian/HVP, if `HESSIAN` or `HVP` is supported.
    pub hessian_source: Option<DerivativeSource>,
    /// Optional parameter names (empty if unnamed).
    pub param_names: Vec<String>,
}

/// Outcome of a single density/derivative evaluation distinguishing finite values
/// from mathematically valid outside-support (`-inf`) points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EvalOutcome<T> {
    /// Finite valid evaluation.
    Finite(T),
    /// Point lies outside target support (`log_density == -inf`).
    /// Valid zero-density rejection in MH / zero importance weight; not a fault.
    OutsideSupport,
}

/// 4-way classification of evaluation-level failures/rejections.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum EvalError {
    /// Point lies outside target support (`log_density == -inf`).
    #[error("evaluation outside target support")]
    OutsideSupport,
    /// Recoverable model domain rejection (e.g., Stan `reject()`, non-PD Cholesky).
    #[error("model domain error: {message}")]
    DomainError {
        /// Diagnostic message from the target.
        message: String,
    },
    /// Numerical fault: `NaN` or `+inf` returned by target or derivative.
    #[error("non-finite numerical output: {detail}")]
    NonFiniteOutput {
        /// Diagnostic detail.
        detail: String,
    },
    /// Fatal backend, IPC, host-runtime exception, or non-recoverable runtime error.
    #[error("backend failure: {message}")]
    BackendFailure {
        /// Failure detail.
        message: String,
    },
}

/// Comprehensive error type for Oracle registration, affinity enforcement, and evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum OracleError {
    /// Recoverable model domain rejection (e.g., Stan `reject()`, non-PD Cholesky).
    #[error("model domain error: {message}")]
    DomainError {
        /// Diagnostic message.
        message: String,
    },
    /// Numerical fault: `NaN` or `+inf` returned by target or derivative.
    #[error("non-finite numerical output ({detail})")]
    NonFiniteOutput {
        /// Diagnostic detail.
        detail: String,
    },
    /// Invoking a capability not advertised by the Oracle.
    #[error("unsupported capability: {0:?}")]
    UnsupportedCapability(CapabilitySet),
    /// Registration-time FFI vtable error: null vtable, truncated `struct_size`, unsupported
    /// `abi_version`, or a null function pointer for a required hook or advertised capability.
    #[error("malformed FFI oracle vtable: {detail}")]
    MalformedVTable {
        /// Diagnostic detail.
        detail: String,
    },
    /// Registration-time `retain_context` callback failed before handle construction.
    #[error("context retain failed with status {status}")]
    RetainFailed {
        /// Non-zero status returned by `retain_context`.
        status: i32,
    },
    /// Runtime thread-affinity violation (evaluating or releasing a `CallerThreadOnly`
    /// Oracle from an OS thread other than its registered owner thread).
    #[error("wrong thread / affinity violation: {detail}")]
    WrongThread {
        /// Diagnostic detail.
        detail: String,
    },
    /// Fatal backend, IPC, host-runtime exception, or non-recoverable runtime error.
    #[error("backend failure: {message}")]
    BackendFailure {
        /// Diagnostic detail.
        message: String,
    },
    /// Execution cancelled cooperatively by caller, timeout, or host interrupt.
    #[error("execution cancelled")]
    Cancelled,
    /// Input or output slice length did not match the Oracle's declared dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length provided.
        actual: usize,
    },
    /// Wrapped 4-way evaluation error.
    #[error(transparent)]
    Eval(#[from] EvalError),
}

/// 4th-order Taylor jet coefficients using the **Taylor series (factorial) convention**:
///
/// `c[k] = (1 / k!) * (d^k / dt^k)|_{t=0} f(gamma(t))` for `k in 0..=4`.
///
/// That is, `f(gamma(t)) = c[0] + c[1]*t + c[2]*t^2 + c[3]*t^3 + c[4]*t^4 + O(t^5)`.
/// Use [`jet4_from_derivatives`] and [`jet4_to_derivatives`] to convert to/from raw derivatives.
pub type Jet4 = [f64; 5];

/// Convert raw directional derivatives `[f, f', f'', f''', f'''']` to factorial [`Jet4`] coefficients.
#[inline]
#[must_use]
pub fn jet4_from_derivatives(derivs: [f64; 5]) -> Jet4 {
    [
        derivs[0],
        derivs[1],
        derivs[2] * 0.5,
        derivs[3] / 6.0,
        derivs[4] / 24.0,
    ]
}

/// Convert factorial [`Jet4`] coefficients back to raw directional derivatives `[f, f', f'', f''', f'''']`.
#[inline]
#[must_use]
pub fn jet4_to_derivatives(jet: Jet4) -> [f64; 5] {
    [jet[0], jet[1], jet[2] * 2.0, jet[3] * 6.0, jet[4] * 24.0]
}

/// Curved 4th-order Taylor path `gamma(t) = sum_{k=0}^4 coeffs[k] * t^k` in `R^d`
/// using the Taylor series (factorial) convention for each coordinate.
#[derive(Clone, Copy, Debug)]
pub struct TaylorPath4<'a> {
    /// Slices `[gamma_0, gamma_1, gamma_2, gamma_3, gamma_4]`, each of length `dim`.
    pub coeffs: [&'a [f64]; 5],
}

/// Minimal base handle common to all density and simulator Oracles (`!Send`, `!Sync` permitted).
///
/// Intentionally does **NOT** require `log_density` so likelihood-free Paper 12 / SBI
/// targets never have to fabricate a fake density function.
pub trait LocalOracle {
    /// Return the self-description of this Oracle.
    fn descriptor(&self) -> OracleDescriptor;
}

/// Caller-thread density target handle (`!Send`, `!Sync` permitted).
///
/// Local evaluators may borrow the model or caller slices directly without `Arc` or locking.
pub trait DensityOracle: LocalOracle {
    /// Per-call evaluator borrowing `&self`.
    type Evaluator<'a>: DensityEvaluator
    where
        Self: 'a;

    /// Acquire a caller-thread mutable evaluator owning reusable scratch buffers.
    ///
    /// # Errors
    /// Returns [`OracleError`] if evaluator creation or thread-affinity checks fail.
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError>;
}

/// Multi-thread worker-capable density target handle (`Send + Sync`).
///
/// Independent parallel dispatch requires BOTH `SyncOracle` AND
/// `ExecutionAffinity::ConcurrentWorkers`.
pub trait SyncOracle: DensityOracle + Send + Sync {
    /// Independent owned evaluator safe to send to a worker thread.
    type WorkerEvaluator: DensityEvaluator + Send + 'static;

    /// Spawn an independent per-worker evaluator.
    ///
    /// # Errors
    /// Returns [`OracleError`] if worker initialization fails.
    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError>;
}

/// Likelihood-free simulator target handle (Paper 12 / SBI).
///
/// NEVER requires `log_density`.
pub trait SimulatorOracle: LocalOracle {
    /// Per-call simulator borrowing `&self`.
    type Simulator<'a>: SimulatorEvaluator
    where
        Self: 'a;

    /// Result of conditioning on observed data `y_obs`.
    type Conditioned;

    /// Acquire a caller-thread mutable simulator.
    ///
    /// # Errors
    /// Returns [`OracleError`] if simulator creation fails.
    fn acquire_simulator(&self) -> Result<Self::Simulator<'_>, OracleError>;

    /// Condition the generative model on observed data `y_obs`.
    ///
    /// # Errors
    /// Returns [`OracleError`] if conditioning is unsupported or data dimensions mismatch.
    fn condition_on(&self, y_obs: &[f64]) -> Result<Self::Conditioned, OracleError>;
}

/// Multi-thread worker-capable simulator handle (`Send + Sync`).
pub trait SyncSimulatorOracle: SimulatorOracle + Send + Sync {
    /// Independent owned simulator safe to send to a worker thread.
    type WorkerSimulator: SimulatorEvaluator + Send + 'static;

    /// Spawn an independent per-worker simulator.
    ///
    /// # Errors
    /// Returns [`OracleError`] if worker initialization fails.
    fn spawn_worker_simulator(&self) -> Result<Self::WorkerSimulator, OracleError>;
}

/// Tractable generative target implementing BOTH `DensityOracle` and `SimulatorOracle`
/// whose `condition_on(y_sim)` yields a fresh `DensityOracle` (Paper 12 tractable mode & SBC).
pub trait TractableSimulatorOracle: DensityOracle + SimulatorOracle
where
    Self::Conditioned: DensityOracle,
{
}

/// Tier 0 density evaluator trait. Need NOT be `Send`.
pub trait DensityEvaluator {
    /// Unconstrained parameter dimension.
    fn dim(&self) -> usize;

    /// Evaluate the log-density at `theta`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on domain rejection, non-finite output, dimension mismatch,
    /// thread-affinity violation, or backend failure.
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError>;

    /// Optional unconstrained -> constrained transform for result materialization.
    ///
    /// # Errors
    /// Defaults to [`OracleError::UnsupportedCapability(CapabilitySet::CONSTRAIN)`].
    fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        let _ = (theta_unc, include_tp, include_gq, substream, out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::CONSTRAIN))
    }
}

/// Tier 1 gradient evaluator trait.
pub trait GradEvaluator: DensityEvaluator {
    /// Evaluate log-density and write its gradient into `grad_out`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure or dimension mismatch.
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError>;

    /// Fast-path gradient evaluation where the caller guarantees `theta` is already finite and
    /// will check finiteness of `grad_out` before consuming it (e.g., fused into the closing
    /// symplectic momentum kick). Defaults to [`Self::log_density_grad`].
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure or dimension mismatch.
    #[inline]
    fn log_density_grad_checked_caller(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.log_density_grad(theta, grad_out)
    }
}

/// Tier 2a Hessian-vector product evaluator trait.
pub trait HvpEvaluator: GradEvaluator {
    /// Evaluate log-density and Hessian-vector product `H(theta) * v` into `hvp_out`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure or dimension mismatch.
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError>;
}

/// Tier 2a full dense Hessian evaluator trait.
pub trait HessianEvaluator: GradEvaluator {
    /// Evaluate log-density, gradient (`grad_out`), and row-major `dim x dim` Hessian (`hessian_out`).
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure or dimension mismatch.
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError>;
}

/// Tier 2b batched scalar log-density evaluator trait (no exact gradient required; Paper 11).
pub trait BatchLogDensityEvaluator: DensityEvaluator {
    /// Evaluate `n_states` packed parameter vectors (`states_flat.len() == n_states * dim`)
    /// and write outcomes into `lps_out` (`lps_out.len() == n_states`).
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or evaluation failure.
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError>;
}

/// Tier 3a 4th-order Taylor jet evaluator trait (Paper 01).
///
/// Output [`Jet4`] uses the **Taylor series (factorial) convention**:
/// `out[k] = (1 / k!) * (d^k / dt^k)|_{t=0} log_density(gamma(t))` for `k = 0..=4`.
pub trait TaylorJet4Evaluator: DensityEvaluator {
    /// Evaluate the 4th-order Taylor jet along the affine ray `gamma(t) = theta + t * dir`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure or dimension mismatch.
    fn log_density_jet4_affine(
        &mut self,
        theta: &[f64],
        dir: &[f64],
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError>;

    /// Evaluate the 4th-order Taylor jet along a curved Taylor path
    /// `gamma(t) = sum_{k=0}^4 path.coeffs[k] * t^k`.
    ///
    /// # Errors
    /// Defaults to [`OracleError::UnsupportedCapability(CapabilitySet::TAYLOR_PATH_JET)`].
    fn log_density_jet4_path(
        &mut self,
        path: &TaylorPath4<'_>,
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError> {
        let _ = (path, out);
        Err(OracleError::UnsupportedCapability(
            CapabilitySet::TAYLOR_PATH_JET,
        ))
    }
}

/// Tier 4c generative simulator evaluator trait (NO `log_density`).
pub trait SimulatorEvaluator {
    /// Parameter dimension.
    fn param_dim(&self) -> usize;

    /// Data dimension.
    fn data_dim(&self) -> usize;

    /// Sample `theta ~ prior` using `substream`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or backend failure.
    fn sample_prior(
        &mut self,
        substream: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError>;

    /// Simulate `y ~ p(y | theta)` using `substream`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on dimension mismatch or backend failure.
    fn simulate_data(
        &mut self,
        theta: &[f64],
        substream: &mut Substream,
        y_out: &mut [f64],
    ) -> Result<(), OracleError>;
}

/// `dyn`-compatible erased density evaluator with ZERO associated types and ZERO
/// `const`-generic methods. Used by dynamic registries, `ModelGraph`, and FFI adapters.
pub trait ErasedDensityEvaluator {
    /// Unconstrained parameter dimension.
    fn dim(&self) -> usize;

    /// Capabilities actually supported by this erased evaluator.
    fn capabilities(&self) -> CapabilitySet;

    /// Tier 0 scalar log-density.
    ///
    /// # Errors
    /// Returns [`OracleError`] on evaluation failure.
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError>;

    /// Optional constrain transform.
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(CONSTRAIN)`.
    fn constrain(
        &mut self,
        theta_unc: &[f64],
        include_tp: bool,
        include_gq: bool,
        substream: Option<&mut Substream>,
        out: &mut [f64],
    ) -> Result<(), OracleError> {
        let _ = (theta_unc, include_tp, include_gq, substream, out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::CONSTRAIN))
    }

    /// Tier 1 gradient.
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(GRAD)`.
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let _ = (theta, grad_out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::GRAD))
    }

    /// Tier 2a Hessian-vector product.
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(HVP)`.
    fn log_density_hvp(
        &mut self,
        theta: &[f64],
        v: &[f64],
        hvp_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let _ = (theta, v, hvp_out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::HVP))
    }

    /// Tier 2a dense Hessian.
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(HESSIAN)`.
    fn log_density_hessian(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
        hessian_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let _ = (theta, grad_out, hessian_out);
        Err(OracleError::UnsupportedCapability(CapabilitySet::HESSIAN))
    }

    /// Tier 2b batched scalar log-density.
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(BATCH_LOG_DENSITY)`.
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        let _ = (states_flat, n_states, lps_out);
        Err(OracleError::UnsupportedCapability(
            CapabilitySet::BATCH_LOG_DENSITY,
        ))
    }

    /// Tier 3a affine 4th-order Taylor jet (factorial convention).
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(TAYLOR_JET_AFFINE)`.
    fn log_density_jet4_affine(
        &mut self,
        theta: &[f64],
        dir: &[f64],
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError> {
        let _ = (theta, dir, out);
        Err(OracleError::UnsupportedCapability(
            CapabilitySet::TAYLOR_JET_AFFINE,
        ))
    }

    /// Tier 3a curved-path 4th-order Taylor jet (factorial convention).
    ///
    /// # Errors
    /// Defaults to `UnsupportedCapability(TAYLOR_PATH_JET)`.
    fn log_density_jet4_path(
        &mut self,
        path: &TaylorPath4<'_>,
        out: &mut Jet4,
    ) -> Result<EvalOutcome<()>, OracleError> {
        let _ = (path, out);
        Err(OracleError::UnsupportedCapability(
            CapabilitySet::TAYLOR_PATH_JET,
        ))
    }
}

/// `dyn`-compatible erased simulator evaluator (NO `log_density`).
pub trait ErasedSimulatorEvaluator {
    /// Parameter dimension.
    fn param_dim(&self) -> usize;

    /// Data dimension.
    fn data_dim(&self) -> usize;

    /// Sample `theta ~ prior`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on failure.
    fn sample_prior(
        &mut self,
        substream: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError>;

    /// Simulate `y ~ p(y | theta)`.
    ///
    /// # Errors
    /// Returns [`OracleError`] on failure.
    fn simulate_data(
        &mut self,
        theta: &[f64],
        substream: &mut Substream,
        y_out: &mut [f64],
    ) -> Result<(), OracleError>;
}

// Compile-time assertion that both erased evaluator traits are `dyn`-compatible.
const _: fn(&dyn ErasedDensityEvaluator, &dyn ErasedSimulatorEvaluator) = |_, _| {};
