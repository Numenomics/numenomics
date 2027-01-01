//! Non-bypassable bound plan validation (`PreparedRun` / `PreparedParallelRun`).
//!
//! Validation lives in pure-Rust `numenomics-core` (portable to `wasm32`) so Rust, FFI/Julia, Python, R,
//! and browser WASM callers all pass through the exact same gate. There is no split
//! `execute(&ValidatedPlan, separate_oracle)` API: `PreparedRun` binds `&'o O`,
//! `ExecutionDevice`, and method config `M` privately.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::oracle::{
    CapabilitySet, CoordinateSpace, DensityOracle, ExactNorm, ExecutionAffinity, LocalOracle,
    NormGuard, NormalizationError, NormalizationProvenance, OracleDescriptor, OracleKind,
    ReferenceMeasure, SimulatorOracle, SyncOracle,
};

/// Low-precision draft arithmetic format for mixed-precision verification methods.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LowPrecision {
    /// IEEE-754 / Brain Floating Point 16-bit (requires probed hardware BF16 or software emulation).
    Bf16,
    /// IEEE-754 32-bit float.
    Fp32,
}

/// Governs floating-point arithmetic during execution.
///
/// Strictly decoupled from [`crate::cert::GuaranteeLevel`]: `Fp64` never by itself
/// certifies mathematical bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionPrecision {
    /// All state, gradients, accept/reject ratios, and linear algebra in IEEE-754 `f64`.
    Fp64,
    /// Deterministic low-precision draft forces/lookahead with IEEE-754 `f64` state,
    /// reverse tier/guard checks, and MH / prefix verification.
    MixedDraftFp64Verify {
        /// Low-precision format used for the draft stage.
        draft: LowPrecision,
    },
    /// Explicitly approximate `f32` compute (e.g., amortized neural training or demos).
    Fp32Approx,
}

/// Hardware execution target profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeviceProfile {
    /// Native CPU execution (caller thread or parallel worker pool).
    Cpu,
    /// Browser WebAssembly (`wasm32-unknown-unknown` with `std`).
    Wasm,
    /// Vendor-neutral Vulkan GPU (`wgpu` + `Backends::VULKAN`) with probed shader capabilities.
    GpuVulkan {
        /// Whether the Vulkan adapter advertises `wgpu::Features::SHADER_F64`.
        supports_shader_f64: bool,
        /// Whether the Vulkan adapter advertises native hardware BF16 compute support.
        supports_bf16: bool,
    },
    /// Browser WebGPU (`WGSL`) GPU target (never supports `f64`).
    GpuWebGpu,
}

/// Individually probed floating-point capabilities of an [`ExecutionDevice`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TargetCapabilities {
    /// Whether native IEEE-754 `f64` arithmetic is supported.
    pub supports_fp64: bool,
    /// Whether native hardware `bf16` arithmetic is supported.
    pub supports_native_bf16: bool,
    /// Whether IEEE-754 `f32` arithmetic is supported.
    pub supports_fp32: bool,
}

impl TargetCapabilities {
    /// Derive hardware capabilities from a [`DeviceProfile`].
    #[must_use]
    pub const fn from_profile(profile: DeviceProfile) -> Self {
        match profile {
            DeviceProfile::Cpu | DeviceProfile::Wasm => Self {
                supports_fp64: true,
                supports_native_bf16: false,
                supports_fp32: true,
            },
            DeviceProfile::GpuVulkan {
                supports_shader_f64,
                supports_bf16,
            } => Self {
                supports_fp64: supports_shader_f64,
                supports_native_bf16: supports_bf16,
                supports_fp32: true,
            },
            DeviceProfile::GpuWebGpu => Self {
                supports_fp64: false,
                supports_native_bf16: false,
                supports_fp32: true,
            },
        }
    }
}

/// Probed execution device handle bound into [`PreparedRun`] / [`PreparedParallelRun`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExecutionDevice {
    /// Target device profile.
    pub profile: DeviceProfile,
    /// Individually probed floating-point capabilities.
    pub capabilities: TargetCapabilities,
}

impl ExecutionDevice {
    /// Construct a probed device from its [`DeviceProfile`].
    #[must_use]
    pub const fn from_profile(profile: DeviceProfile) -> Self {
        Self {
            profile,
            capabilities: TargetCapabilities::from_profile(profile),
        }
    }

    /// Standard CPU device.
    #[must_use]
    pub const fn cpu() -> Self {
        Self::from_profile(DeviceProfile::Cpu)
    }

    /// Standard browser WASM device.
    #[must_use]
    pub const fn wasm() -> Self {
        Self::from_profile(DeviceProfile::Wasm)
    }

    /// Vendor-neutral Vulkan GPU device with probed `SHADER_F64` and `bf16` support.
    #[must_use]
    pub const fn gpu_vulkan(supports_shader_f64: bool, supports_bf16: bool) -> Self {
        Self::from_profile(DeviceProfile::GpuVulkan {
            supports_shader_f64,
            supports_bf16,
        })
    }

    /// Browser WebGPU / WGSL device (`supports_fp64 == false`).
    #[must_use]
    pub const fn gpu_webgpu() -> Self {
        Self::from_profile(DeviceProfile::GpuWebGpu)
    }
}

/// Requested statistical output kind, governing measure and normalization validation gates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputRequest {
    /// Unweighted posterior Markov chain draws (NUTS, HMC, Papers 02, 07, 11).
    PosteriorDraws,
    /// Self-normalized or importance-weighted particle clouds (Papers 01, 04, 08, 13).
    WeightedImportance,
    /// Absolute marginal likelihood `Z` / `log Z` (requires `NormalizationProvenance::Exact`).
    AbsoluteEvidence,
    /// Relative log-evidence across a multi-model graph (`Exact` or `KnownRelative`).
    RelativeEvidence,
    /// Unbiased signed expectation estimate (Paper 10).
    UnbiasedExpectation,
    /// Certified polynomial moment or mass bound (Papers 05, 09).
    CertifiedMomentBound,
    /// Likelihood-free simulated / amortized posterior draws (Paper 12 / SBI).
    SimulatedDraws,
}

/// Error returned when an [`InferencePlan`] fails any validation gate against an Oracle or device.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlanValidationError {
    /// A density/evidence plan was prepared against a pure `SimulatorOnly` Oracle.
    #[error("density oracle required, but target is SimulatorOnly")]
    DensityOracleRequired,
    /// A simulator plan was prepared against a density-only Oracle.
    #[error("simulator oracle required, but target does not support simulation")]
    SimulatorOracleRequired,
    /// Oracle lacks one or more capabilities required by the plan.
    #[error("missing required capability: required={required:?}, actual={actual:?}")]
    MissingCapability {
        /// Required capability bitmask.
        required: CapabilitySet,
        /// Capabilities advertised by the Oracle.
        actual: CapabilitySet,
    },
    /// Parallel preparation attempted on an Oracle without `ExecutionAffinity::ConcurrentWorkers`.
    #[error("thread affinity violation: required={required:?}, actual={actual:?}")]
    AffinityViolation {
        /// Required affinity (`ConcurrentWorkers`).
        required: ExecutionAffinity,
        /// Actual Oracle affinity.
        actual: ExecutionAffinity,
    },
    /// Continuous Euclidean method attempted on an incompatible reference measure (e.g. `Counting`).
    #[error("incompatible reference measure: required={required:?}, actual={actual:?}")]
    IncompatibleReferenceMeasure {
        /// Required reference measure.
        required: ReferenceMeasure,
        /// Actual Oracle reference measure.
        actual: ReferenceMeasure,
    },
    /// Coordinate space, Jacobian, or normalization provenance is incompatible with the output request.
    #[error("incompatible density semantics: {detail}")]
    IncompatibleDensitySemantics {
        /// Human-readable explanation.
        detail: String,
    },
    /// `ExecutionPrecision::Fp64` (or `f64` verification) requested on a device without `f64` support.
    #[error("FP64 execution is unsupported on device {device:?}")]
    Fp64UnsupportedOnDevice {
        /// Device that rejected FP64.
        device: DeviceProfile,
    },
    /// Native hardware `bf16` requested on a device that does not advertise BF16 support.
    #[error("native hardware BF16 is unsupported on device {device:?}")]
    Bf16UnsupportedOnDevice {
        /// Device that rejected native BF16.
        device: DeviceProfile,
    },
    /// Mixed precision mode is unsupported on the target device.
    #[error("mixed precision with draft {draft:?} is unsupported on device {device:?}")]
    MixedPrecisionUnsupportedOnDevice {
        /// Target device.
        device: DeviceProfile,
        /// Requested draft precision.
        draft: LowPrecision,
    },
    /// Invalid numerical plan configuration (e.g. zero chains or zero draws).
    #[error("invalid plan parameter: {detail}")]
    InvalidPlanParameter {
        /// Human-readable explanation.
        detail: String,
    },
}

/// Declarative inference plan validated and bound to an Oracle + device via
/// [`InferencePlan::prepare`], [`InferencePlan::prepare_parallel`], or
/// [`InferencePlan::prepare_simulator`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferencePlan {
    /// Human-readable method name (e.g. `"NUTS"`, `"HZ-IS"`, `"Stein-SOS"`, `"SBI"`).
    pub method_name: String,
    /// Requested output kind.
    pub output_request: OutputRequest,
    /// Required Oracle capabilities.
    pub required_capabilities: CapabilitySet,
    /// Requested floating-point execution precision.
    pub execution_precision: ExecutionPrecision,
    /// Whether the method requires `ReferenceMeasure::Lebesgue`.
    pub requires_continuous_lebesgue: bool,
    /// Whether the method requires `CoordinateSpace::UnconstrainedEuclidean` + `includes_jacobian == true`.
    pub requires_unconstrained_jacobian: bool,
    /// Number of chains / independent replicates.
    pub n_chains: usize,
    /// Number of warmup / pilot steps.
    pub n_warmup: usize,
    /// Number of production draws / particles.
    pub n_draws: usize,
    /// Root seed for `Philox-4x32-10`.
    pub seed: u64,
}

impl InferencePlan {
    /// Standard continuous Euclidean NUTS plan (`Fp64`, `LOG_DENSITY | GRAD`, `Lebesgue`).
    #[must_use]
    pub fn nuts(n_chains: usize, n_warmup: usize, n_draws: usize, seed: u64) -> Self {
        Self {
            method_name: "NUTS".to_owned(),
            output_request: OutputRequest::PosteriorDraws,
            required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains,
            n_warmup,
            n_draws,
            seed,
        }
    }

    /// Weighted importance sampling plan (`Fp64`, `LOG_DENSITY`).
    #[must_use]
    pub fn weighted_importance(n_draws: usize, seed: u64) -> Self {
        Self {
            method_name: "WeightedImportance".to_owned(),
            output_request: OutputRequest::WeightedImportance,
            required_capabilities: CapabilitySet::LOG_DENSITY,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains: 1,
            n_warmup: 0,
            n_draws,
            seed,
        }
    }

    /// Absolute marginal likelihood / evidence estimation plan (requires `NormalizationProvenance::Exact`).
    #[must_use]
    pub fn absolute_evidence(n_draws: usize, seed: u64) -> Self {
        Self {
            method_name: "AbsoluteEvidence".to_owned(),
            output_request: OutputRequest::AbsoluteEvidence,
            required_capabilities: CapabilitySet::LOG_DENSITY,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: true,
            n_chains: 1,
            n_warmup: 0,
            n_draws,
            seed,
        }
    }

    /// Likelihood-free simulation-based inference plan (Paper 12 / SBI).
    #[must_use]
    pub fn sbi(n_draws: usize, seed: u64) -> Self {
        Self {
            method_name: "SBI".to_owned(),
            output_request: OutputRequest::SimulatedDraws,
            required_capabilities: CapabilitySet::SIMULATOR,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: false,
            requires_unconstrained_jacobian: false,
            n_chains: 1,
            n_warmup: 0,
            n_draws,
            seed,
        }
    }

    /// Certified Stein-SOS polynomial moment bound plan (Paper 09).
    /// Does NOT require `NormalizationProvenance::Exact`.
    #[must_use]
    pub fn stein_sos(seed: u64) -> Self {
        Self {
            method_name: "Stein-SOS".to_owned(),
            output_request: OutputRequest::CertifiedMomentBound,
            required_capabilities: CapabilitySet::POLYNOMIAL_MOMENT_PROBLEM,
            execution_precision: ExecutionPrecision::Fp64,
            requires_continuous_lebesgue: true,
            requires_unconstrained_jacobian: false,
            n_chains: 1,
            n_warmup: 0,
            n_draws: 1,
            seed,
        }
    }

    /// Override `execution_precision` using builder style.
    #[must_use]
    pub const fn with_precision(mut self, precision: ExecutionPrecision) -> Self {
        self.execution_precision = precision;
        self
    }

    /// Dry-run compatibility check for UI/CLI diagnostics.
    ///
    /// Returns `()` and produces NO executable token; callers must still bind via
    /// [`Self::prepare`], [`Self::prepare_parallel`], or [`Self::prepare_simulator`].
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] on the first violated gate.
    pub fn check_compatibility(
        &self,
        descriptor: &OracleDescriptor,
        device: &ExecutionDevice,
    ) -> Result<(), PlanValidationError> {
        self.validate_common(descriptor, *device)
    }

    /// Validate and bind this plan to a caller-thread `DensityOracle` and `ExecutionDevice`.
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if any problem-kind, capability, measure,
    /// density-semantics, or device-precision gate fails.
    pub fn prepare<'o, O: DensityOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedRun<'o, O, Self>, PlanValidationError> {
        let descriptor = oracle.descriptor();
        if descriptor.kind.is_simulator_only() {
            return Err(PlanValidationError::DensityOracleRequired);
        }
        self.validate_common(&descriptor, *device)?;
        Ok(PreparedRun {
            oracle,
            device: *device,
            method: self.clone(),
        })
    }

    /// Validate and bind this plan for independent parallel worker execution.
    ///
    /// Enforces BOTH `O: SyncOracle` (compile-time) AND
    /// `oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers` (runtime).
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if affinity is not `ConcurrentWorkers` or any
    /// validation gate fails.
    pub fn prepare_parallel<'o, O: SyncOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedParallelRun<'o, O, Self>, PlanValidationError> {
        let descriptor = oracle.descriptor();
        if descriptor.kind.is_simulator_only() {
            return Err(PlanValidationError::DensityOracleRequired);
        }
        if descriptor.affinity != ExecutionAffinity::ConcurrentWorkers {
            return Err(PlanValidationError::AffinityViolation {
                required: ExecutionAffinity::ConcurrentWorkers,
                actual: descriptor.affinity,
            });
        }
        self.validate_common(&descriptor, *device)?;
        Ok(PreparedParallelRun {
            oracle,
            device: *device,
            method: self.clone(),
        })
    }

    /// Validate and bind a likelihood-free simulator plan to a `SimulatorOracle`.
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if the plan is not a simulator output request,
    /// lacks simulator capabilities, or fails device precision checks.
    pub fn prepare_simulator<'o, O: SimulatorOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedRun<'o, O, Self>, PlanValidationError> {
        let descriptor = oracle.descriptor();
        if descriptor.kind.simulator_semantics().is_none() {
            return Err(PlanValidationError::SimulatorOracleRequired);
        }
        self.validate_common(&descriptor, *device)?;
        Ok(PreparedRun {
            oracle,
            device: *device,
            method: self.clone(),
        })
    }

    fn validate_common(
        &self,
        descriptor: &OracleDescriptor,
        device: ExecutionDevice,
    ) -> Result<(), PlanValidationError> {
        if self.n_chains == 0 || self.n_draws == 0 {
            return Err(PlanValidationError::InvalidPlanParameter {
                detail: "n_chains and n_draws must both be >= 1".to_owned(),
            });
        }
        let total_draw_bytes = self
            .n_chains
            .checked_mul(self.n_draws)
            .and_then(|v| v.checked_mul(descriptor.dim))
            .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()));
        if total_draw_bytes.is_none_or(|bytes| isize::try_from(bytes).is_err()) {
            return Err(PlanValidationError::InvalidPlanParameter {
                detail: format!(
                    "draw buffer size overflows addressable memory (n_chains={}, n_draws={}, dim={})",
                    self.n_chains, self.n_draws, descriptor.dim
                ),
            });
        }

        // 1. Problem kind gate
        match self.output_request {
            OutputRequest::SimulatedDraws => {
                if descriptor.kind.simulator_semantics().is_none() {
                    return Err(PlanValidationError::SimulatorOracleRequired);
                }
            }
            OutputRequest::PosteriorDraws
            | OutputRequest::WeightedImportance
            | OutputRequest::AbsoluteEvidence
            | OutputRequest::RelativeEvidence
            | OutputRequest::UnbiasedExpectation
            | OutputRequest::CertifiedMomentBound => {
                if descriptor.kind.is_simulator_only() {
                    return Err(PlanValidationError::DensityOracleRequired);
                }
            }
        }

        // 2. Capability gate
        if !descriptor.capabilities.contains(self.required_capabilities) {
            return Err(PlanValidationError::MissingCapability {
                required: self.required_capabilities,
                actual: descriptor.capabilities,
            });
        }

        // 3. Reference measure, coordinate space, Jacobian, and normalization gates
        if let Some(semantics) = descriptor.kind.density_semantics() {
            if self.requires_continuous_lebesgue
                && semantics.reference_measure != ReferenceMeasure::Lebesgue
            {
                return Err(PlanValidationError::IncompatibleReferenceMeasure {
                    required: ReferenceMeasure::Lebesgue,
                    actual: semantics.reference_measure.clone(),
                });
            }

            if self.requires_unconstrained_jacobian {
                if semantics.coordinate_space != CoordinateSpace::UnconstrainedEuclidean {
                    return Err(PlanValidationError::IncompatibleDensitySemantics {
                        detail: format!(
                            "requires UnconstrainedEuclidean coordinate space, got {:?}",
                            semantics.coordinate_space
                        ),
                    });
                }
                if !semantics.includes_jacobian {
                    return Err(PlanValidationError::IncompatibleDensitySemantics {
                        detail: "requires includes_jacobian == true".to_owned(),
                    });
                }
            }

            match self.output_request {
                OutputRequest::AbsoluteEvidence => {
                    if let Err(err) = NormGuard::<_, ExactNorm>::try_exact(descriptor) {
                        return Err(PlanValidationError::IncompatibleDensitySemantics {
                            detail: format!(
                                "AbsoluteEvidence requires NormalizationProvenance::Exact ({err})"
                            ),
                        });
                    }
                }
                OutputRequest::RelativeEvidence => {
                    if !matches!(
                        semantics.normalization,
                        NormalizationProvenance::Exact
                            | NormalizationProvenance::KnownRelative { .. }
                    ) {
                        return Err(PlanValidationError::IncompatibleDensitySemantics {
                            detail: format!(
                                "RelativeEvidence requires Exact or KnownRelative normalization, got {:?}",
                                semantics.normalization
                            ),
                        });
                    }
                }
                OutputRequest::PosteriorDraws
                | OutputRequest::WeightedImportance
                | OutputRequest::UnbiasedExpectation
                | OutputRequest::CertifiedMomentBound
                | OutputRequest::SimulatedDraws => {}
            }
        } else if !matches!(self.output_request, OutputRequest::SimulatedDraws) {
            return Err(PlanValidationError::DensityOracleRequired);
        }

        // 4. Execution precision × probed device capabilities gate
        validate_precision_on_device(self.execution_precision, device)?;

        Ok(())
    }
}

fn validate_precision_on_device(
    precision: ExecutionPrecision,
    device: ExecutionDevice,
) -> Result<(), PlanValidationError> {
    match precision {
        ExecutionPrecision::Fp64 => match device.profile {
            DeviceProfile::GpuWebGpu => {
                return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                    device: device.profile,
                });
            }
            DeviceProfile::GpuVulkan {
                supports_shader_f64,
                ..
            } => {
                if !supports_shader_f64 || !device.capabilities.supports_fp64 {
                    return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                        device: device.profile,
                    });
                }
            }
            DeviceProfile::Cpu | DeviceProfile::Wasm => {
                if !device.capabilities.supports_fp64 {
                    return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                        device: device.profile,
                    });
                }
            }
        },
        ExecutionPrecision::MixedDraftFp64Verify { draft } => match device.profile {
            DeviceProfile::Cpu | DeviceProfile::Wasm => {
                // Emulated deterministic bf16/fp32 draft + native f64 verify is allowed.
                if !device.capabilities.supports_fp64 {
                    return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                        device: device.profile,
                    });
                }
            }
            DeviceProfile::GpuVulkan {
                supports_shader_f64,
                supports_bf16,
            } => {
                if !supports_shader_f64 || !device.capabilities.supports_fp64 {
                    return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                        device: device.profile,
                    });
                }
                if draft == LowPrecision::Bf16
                    && (!supports_bf16 || !device.capabilities.supports_native_bf16)
                {
                    return Err(PlanValidationError::Bf16UnsupportedOnDevice {
                        device: device.profile,
                    });
                }
            }
            DeviceProfile::GpuWebGpu => {
                if draft == LowPrecision::Bf16 {
                    return Err(PlanValidationError::MixedPrecisionUnsupportedOnDevice {
                        device: device.profile,
                        draft,
                    });
                }
                // Pure WebGPU lacks f64 for on-device verify.
                return Err(PlanValidationError::Fp64UnsupportedOnDevice {
                    device: device.profile,
                });
            }
        },
        ExecutionPrecision::Fp32Approx => {
            // Supported on all targets.
        }
    }
    Ok(())
}

/// Sealed proof token attesting that a bound Oracle + device passed all NUTS validation gates
/// (`DensityOracle`, `ReferenceMeasure::Lebesgue`, `UnconstrainedEuclidean` + `includes_jacobian`,
/// `CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD`, and device precision checks).
///
/// Constructible ONLY via [`PreparedRun`] or [`PreparedParallelRun`]; prevents any unvalidated
/// public bypass of `prepare` or self-declared requirement forgery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NutsExecutionToken(());

/// Typed NUTS plan specification that unconditionally enforces
/// `ReferenceMeasure::Lebesgue`, `CoordinateSpace::UnconstrainedEuclidean`,
/// `includes_jacobian == true`, and `CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD`.
///
/// Unlike a raw [`InferencePlan`] with mutable requirement flags, callers cannot forge
/// requirements to run NUTS on `ReferenceMeasure::Counting` or gradient-free oracles.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NutsPlan {
    /// Requested floating-point execution precision.
    pub execution_precision: ExecutionPrecision,
    /// Number of Markov chains (`>= 1`).
    pub n_chains: usize,
    /// Number of warmup transitions.
    pub n_warmup: usize,
    /// Number of post-warmup production draws (`>= 1`).
    pub n_draws: usize,
    /// Root seed for `Philox-4x32-10`.
    pub seed: u64,
}

impl NutsPlan {
    /// Construct a standard `Fp64` typed NUTS plan.
    #[must_use]
    pub const fn new(n_chains: usize, n_warmup: usize, n_draws: usize, seed: u64) -> Self {
        Self {
            execution_precision: ExecutionPrecision::Fp64,
            n_chains,
            n_warmup,
            n_draws,
            seed,
        }
    }

    /// Override `execution_precision` using builder style.
    #[must_use]
    pub const fn with_precision(mut self, precision: ExecutionPrecision) -> Self {
        self.execution_precision = precision;
        self
    }

    /// Convert into the equivalent canonical [`InferencePlan`].
    #[must_use]
    pub fn to_inference_plan(&self) -> InferencePlan {
        InferencePlan::nuts(self.n_chains, self.n_warmup, self.n_draws, self.seed)
            .with_precision(self.execution_precision)
    }

    /// Validate and bind this typed NUTS plan to a caller-thread `DensityOracle` and `ExecutionDevice`.
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if any NUTS measure, coordinate, Jacobian, capability,
    /// or device-precision gate fails.
    pub fn prepare<'o, O: DensityOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedRun<'o, O, Self>, PlanValidationError> {
        let plan = self.to_inference_plan();
        let descriptor = oracle.descriptor();
        validate_nuts_oracle_descriptor(&descriptor)?;
        plan.validate_common(&descriptor, *device)?;
        Ok(PreparedRun {
            oracle,
            device: *device,
            method: self.clone(),
        })
    }

    /// Validate and bind this typed NUTS plan for parallel execution on a `SyncOracle`.
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if affinity is not `ConcurrentWorkers` or any NUTS
    /// validation gate fails.
    pub fn prepare_parallel<'o, O: SyncOracle + ?Sized>(
        &self,
        oracle: &'o O,
        device: &ExecutionDevice,
    ) -> Result<PreparedParallelRun<'o, O, Self>, PlanValidationError> {
        let plan = self.to_inference_plan();
        let descriptor = oracle.descriptor();
        validate_nuts_oracle_descriptor(&descriptor)?;
        if descriptor.affinity != ExecutionAffinity::ConcurrentWorkers {
            return Err(PlanValidationError::AffinityViolation {
                required: ExecutionAffinity::ConcurrentWorkers,
                actual: descriptor.affinity,
            });
        }
        plan.validate_common(&descriptor, *device)?;
        Ok(PreparedParallelRun {
            oracle,
            device: *device,
            method: self.clone(),
        })
    }
}

fn validate_nuts_oracle_descriptor(
    descriptor: &OracleDescriptor,
) -> Result<(), PlanValidationError> {
    if descriptor.kind.is_simulator_only() {
        return Err(PlanValidationError::DensityOracleRequired);
    }
    let required = CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD;
    if !descriptor.capabilities.contains(required) {
        return Err(PlanValidationError::MissingCapability {
            required,
            actual: descriptor.capabilities,
        });
    }
    let Some(semantics) = descriptor.kind.density_semantics() else {
        return Err(PlanValidationError::DensityOracleRequired);
    };
    if semantics.reference_measure != ReferenceMeasure::Lebesgue {
        return Err(PlanValidationError::IncompatibleReferenceMeasure {
            required: ReferenceMeasure::Lebesgue,
            actual: semantics.reference_measure.clone(),
        });
    }
    if semantics.coordinate_space != CoordinateSpace::UnconstrainedEuclidean {
        return Err(PlanValidationError::IncompatibleDensitySemantics {
            detail: format!(
                "NUTS requires UnconstrainedEuclidean coordinate space, got {:?}",
                semantics.coordinate_space
            ),
        });
    }
    if !semantics.includes_jacobian {
        return Err(PlanValidationError::IncompatibleDensitySemantics {
            detail: "NUTS requires includes_jacobian == true".to_owned(),
        });
    }
    Ok(())
}

/// Opaque, private-field bound plan for caller-thread / local execution.
///
/// Binds the actual validated oracle handle `&'o O`, probed [`ExecutionDevice`],
/// and method configuration `M`. Constructible ONLY via [`InferencePlan::prepare`]
/// or [`InferencePlan::prepare_simulator`].
pub struct PreparedRun<'o, O: LocalOracle + ?Sized, M> {
    oracle: &'o O,
    device: ExecutionDevice,
    method: M,
}

impl<O: LocalOracle + ?Sized, M: core::fmt::Debug> core::fmt::Debug for PreparedRun<'_, O, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedRun")
            .field("oracle", &self.oracle.descriptor())
            .field("device", &self.device)
            .field("method", &self.method)
            .finish()
    }
}

impl<'o, O: LocalOracle + ?Sized, M> PreparedRun<'o, O, M> {
    /// Borrow the bound, validated Oracle.
    #[must_use]
    pub const fn oracle(&self) -> &'o O {
        self.oracle
    }

    /// Borrow the bound, probed execution device.
    #[must_use]
    pub const fn device(&self) -> &ExecutionDevice {
        &self.device
    }

    /// Borrow the validated method configuration.
    #[must_use]
    pub const fn method(&self) -> &M {
        &self.method
    }
}

impl<O: LocalOracle + ?Sized> PreparedRun<'_, O, NutsPlan> {
    /// Mint a sealed [`NutsExecutionToken`] from this typed, validated NUTS run.
    #[must_use]
    pub const fn nuts_token(&self) -> NutsExecutionToken {
        NutsExecutionToken(())
    }
}

impl<'o, O: LocalOracle + ?Sized> PreparedRun<'o, O, InferencePlan> {
    /// Verify that the bound Oracle unconditionally satisfies NUTS requirements (`Lebesgue`,
    /// `UnconstrainedEuclidean` + `includes_jacobian`, `LOG_DENSITY | GRAD`) and mint a
    /// sealed [`NutsExecutionToken`].
    ///
    /// Prevents callers from forging self-declared requirements on `InferencePlan` to run NUTS
    /// on `ReferenceMeasure::Counting` or gradient-free oracles.
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if the bound Oracle violates any NUTS requirement.
    pub fn try_nuts_token(&self) -> Result<NutsExecutionToken, PlanValidationError> {
        let descriptor = self.oracle.descriptor();
        validate_nuts_oracle_descriptor(&descriptor)?;
        Ok(NutsExecutionToken(()))
    }

    /// Validate once at the runtime boundary that the bound Oracle reports
    /// [`NormalizationProvenance::Exact`], returning a zero-cost [`NormGuard<'o, O, ExactNorm>`]
    /// compile-time proof for absolute-evidence paths.
    ///
    /// # Errors
    /// Returns [`NormalizationError`] if the Oracle has no density semantics or its
    /// normalization provenance is not [`NormalizationProvenance::Exact`].
    pub fn try_exact_norm(&self) -> Result<NormGuard<'o, O, ExactNorm>, NormalizationError> {
        NormGuard::<_, ExactNorm>::try_exact_oracle(self.oracle)
    }
}

/// Opaque, private-field bound plan for independent parallel worker execution.
///
/// Constructible ONLY via [`InferencePlan::prepare_parallel`] when BOTH:
/// (1) `O: SyncOracle`, AND
/// (2) `oracle.descriptor().affinity == ExecutionAffinity::ConcurrentWorkers`.
pub struct PreparedParallelRun<'o, O: SyncOracle + ?Sized, M> {
    oracle: &'o O,
    device: ExecutionDevice,
    method: M,
}

impl<O: SyncOracle + ?Sized, M: core::fmt::Debug> core::fmt::Debug
    for PreparedParallelRun<'_, O, M>
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PreparedParallelRun")
            .field("oracle", &self.oracle.descriptor())
            .field("device", &self.device)
            .field("method", &self.method)
            .finish()
    }
}

impl<'o, O: SyncOracle + ?Sized, M> PreparedParallelRun<'o, O, M> {
    /// Borrow the bound, validated `SyncOracle`.
    #[must_use]
    pub const fn oracle(&self) -> &'o O {
        self.oracle
    }

    /// Borrow the bound, probed execution device.
    #[must_use]
    pub const fn device(&self) -> &ExecutionDevice {
        &self.device
    }

    /// Borrow the validated method configuration.
    #[must_use]
    pub const fn method(&self) -> &M {
        &self.method
    }
}

impl<O: SyncOracle + ?Sized> PreparedParallelRun<'_, O, NutsPlan> {
    /// Mint a sealed [`NutsExecutionToken`] from this typed, validated parallel NUTS run.
    #[must_use]
    pub const fn nuts_token(&self) -> NutsExecutionToken {
        NutsExecutionToken(())
    }
}

impl<'o, O: SyncOracle + ?Sized> PreparedParallelRun<'o, O, InferencePlan> {
    /// Verify that the bound `SyncOracle` unconditionally satisfies NUTS requirements (`Lebesgue`,
    /// `UnconstrainedEuclidean` + `includes_jacobian`, `LOG_DENSITY | GRAD`) and mint a
    /// sealed [`NutsExecutionToken`].
    ///
    /// # Errors
    /// Returns [`PlanValidationError`] if the bound Oracle violates any NUTS requirement.
    pub fn try_nuts_token(&self) -> Result<NutsExecutionToken, PlanValidationError> {
        let descriptor = self.oracle.descriptor();
        validate_nuts_oracle_descriptor(&descriptor)?;
        Ok(NutsExecutionToken(()))
    }

    /// Validate once at the runtime boundary that the bound `SyncOracle` reports
    /// [`NormalizationProvenance::Exact`], returning a zero-cost [`NormGuard<'o, O, ExactNorm>`]
    /// compile-time proof for absolute-evidence paths.
    ///
    /// # Errors
    /// Returns [`NormalizationError`] if the Oracle has no density semantics or its
    /// normalization provenance is not [`NormalizationProvenance::Exact`].
    pub fn try_exact_norm(&self) -> Result<NormGuard<'o, O, ExactNorm>, NormalizationError> {
        NormGuard::<_, ExactNorm>::try_exact_oracle(self.oracle)
    }
}

/// Helper alias for checking whether an [`OracleKind`] supports density evaluation.
#[must_use]
pub const fn is_density_kind(kind: &OracleKind) -> bool {
    !kind.is_simulator_only()
}
