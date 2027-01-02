use std::sync::Arc;

use numenomics_core::cert::{
    CertificateVerifier, CrownOsCell, CrownOsProofArtifact, CrownOsTargetSpec, CrownOsVerifier,
    GuaranteeLevel, ProofInputs, ProofKind, QuadraticLogTarget, SteinSosProofArtifact,
    SteinSosSideProof, SteinSosTargetSpec, SteinSosVerifier, UncertifiedReason,
    UnverifiedProofArtifact, VerificationTarget, verify_proof_artifact,
};
use numenomics_core::golden::{
    CorrelatedGaussian, NealsFunnel, Rosenbrock2D, StandardNormal, StudentT,
};
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, CoordinateSpace, DensityEvaluator, DensityOracle,
    DensitySemantics, DerivativeSource, EvalOutcome, ExecutionAffinity, GradEvaluator,
    HessianEvaluator, HvpEvaluator, Jet4, LocalOracle, NormalizationProvenance, OracleDescriptor,
    OracleError, OracleKind, ReferenceMeasure, SimulatorEvaluator, SimulatorOracle,
    SimulatorSemantics, SyncOracle, TaylorJet4Evaluator, jet4_from_derivatives,
    jet4_to_derivatives,
};
use numenomics_core::plan::{
    DeviceProfile, ExecutionDevice, ExecutionPrecision, InferencePlan, LowPrecision, NutsPlan,
    PlanValidationError, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{
    CertificateDiagnostics, ChainDiagnostics, ChainDrawsArchive, ImportanceDiagnostics,
    InferenceResult, ResultError, ResultPayload, RhatStatus, RunProvenance, TailIndexOutcome,
    TailIndexQuality, WeightedParticlesArchive,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, RNG_SPEC_ID, Substream};

// ============================================================================
// 1. Borrowed-slice local oracle compile-pass & execution fixture (ZERO E0521!)
// ============================================================================

struct BorrowedSliceGaussian<'d> {
    mean: &'d [f64],
}

struct BorrowedSliceGaussianEval<'a> {
    mean: &'a [f64],
}

impl LocalOracle for BorrowedSliceGaussian<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "BorrowedSliceGaussian".to_owned(),
            dim: self.mean.len(),
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::CallerThreadOnly,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: vec![],
        }
    }
}

impl DensityOracle for BorrowedSliceGaussian<'_> {
    type Evaluator<'a>
        = BorrowedSliceGaussianEval<'a>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(BorrowedSliceGaussianEval { mean: self.mean })
    }
}

impl DensityEvaluator for BorrowedSliceGaussianEval<'_> {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let sq: f64 = theta
            .iter()
            .zip(self.mean.iter())
            .map(|(x, m)| (x - m) * (x - m))
            .sum();
        Ok(EvalOutcome::Finite(-0.5 * sq))
    }
}

impl GradEvaluator for BorrowedSliceGaussianEval<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut sq = 0.0;
        for ((g, &x), &m) in grad_out.iter_mut().zip(theta.iter()).zip(self.mean.iter()) {
            let d = x - m;
            *g = -d;
            sq += d * d;
        }
        Ok(EvalOutcome::Finite(-0.5 * sq))
    }
}

/// Concrete-lifetime local kernel (NO HRTB -> ZERO E0521 on borrowed-slice oracles).
#[allow(clippy::needless_pass_by_value)]
fn run_local_grad_step<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    theta: &[f64],
) -> Result<(f64, Vec<f64>), OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let mut eval = run.oracle().acquire_evaluator()?;
    let mut grad = vec![0.0; eval.dim()];
    let EvalOutcome::Finite(lp) = eval.log_density_grad(theta, &mut grad)? else {
        return Err(OracleError::DomainError {
            message: "outside support".to_owned(),
        });
    };
    Ok((lp, grad))
}

/// Reborrow variant `'o: 'run` for multi-phase execution on `&'run PreparedRun<'o, O, M>`.
fn run_local_grad_step_borrowed<'o, 'run, O>(
    run: &'run PreparedRun<'o, O, InferencePlan>,
    theta: &[f64],
) -> Result<(f64, Vec<f64>), OracleError>
where
    'o: 'run,
    O: DensityOracle,
    O::Evaluator<'run>: GradEvaluator,
{
    let mut eval = run.oracle().acquire_evaluator()?;
    let mut grad = vec![0.0; eval.dim()];
    let EvalOutcome::Finite(lp) = eval.log_density_grad(theta, &mut grad)? else {
        return Err(OracleError::DomainError {
            message: "outside support".to_owned(),
        });
    };
    Ok((lp, grad))
}

/// Parallel worker kernel bounding `O::WorkerEvaluator: GradEvaluator`.
#[allow(clippy::needless_pass_by_value)]
fn run_parallel_grad_step<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    theta: &[f64],
) -> Result<(f64, Vec<f64>), OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let mut eval = run.oracle().spawn_worker_evaluator()?;
    let mut grad = vec![0.0; eval.dim()];
    let EvalOutcome::Finite(lp) = eval.log_density_grad(theta, &mut grad)? else {
        return Err(OracleError::DomainError {
            message: "outside support".to_owned(),
        });
    };
    Ok((lp, grad))
}

#[test]
fn borrowed_slice_local_oracle_compiles_and_runs_without_e0521() {
    let local_mean = vec![1.0, -2.0, 3.5];
    let oracle = BorrowedSliceGaussian { mean: &local_mean };
    let plan = InferencePlan::nuts(2, 100, 200, 42);
    let device = ExecutionDevice::cpu();

    let prepared = plan.prepare(&oracle, &device).expect("local prepare");
    let (lp1, g1) = run_local_grad_step_borrowed(&prepared, &[2.0, -2.0, 3.5]).unwrap();
    assert!((lp1 - (-0.5)).abs() < 1e-12);
    assert_eq!(g1, vec![-1.0, 0.0, 0.0]);

    let (lp2, g2) = run_local_grad_step(prepared, &[1.0, -2.0, 3.5]).unwrap();
    assert!(lp2.abs() < 1e-12);
    assert_eq!(g2, vec![0.0, 0.0, 0.0]);
}

#[test]
fn sync_oracle_parallel_prepare_and_worker_eval() {
    let target = StandardNormal::new(3);
    let plan = InferencePlan::nuts(4, 100, 200, 7);
    let prepared = plan
        .prepare_parallel(&target, &ExecutionDevice::cpu())
        .expect("parallel prepare");
    let (lp, grad) = run_parallel_grad_step(prepared, &[1.0, -1.0, 0.0]).unwrap();
    assert!(lp.is_finite());
    assert_eq!(grad, vec![-1.0, 1.0, 0.0]);
}

// ============================================================================
// 2. Non-bypassable Plan Validation Gates
// ============================================================================

struct CustomDescriptorOracle {
    desc: OracleDescriptor,
}

struct DummyEval(usize);

impl LocalOracle for CustomDescriptorOracle {
    fn descriptor(&self) -> OracleDescriptor {
        self.desc.clone()
    }
}

impl DensityOracle for CustomDescriptorOracle {
    type Evaluator<'a> = DummyEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(DummyEval(self.desc.dim))
    }
}

impl SyncOracle for CustomDescriptorOracle {
    type WorkerEvaluator = DummyEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(DummyEval(self.desc.dim))
    }
}

impl DensityEvaluator for DummyEval {
    fn dim(&self) -> usize {
        self.0
    }

    fn log_density(&mut self, _theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        Ok(EvalOutcome::Finite(0.0))
    }
}

struct PureSimulatorOracle;
struct PureSimEval;

impl LocalOracle for PureSimulatorOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "PureSim".to_owned(),
            dim: 2,
            kind: OracleKind::SimulatorOnly(SimulatorSemantics {
                param_dim: 2,
                data_dim: 4,
                supports_conditioning: true,
            }),
            affinity: ExecutionAffinity::CallerThreadOnly,
            capabilities: CapabilitySet::SIMULATOR | CapabilitySet::CONDITIONABLE,
            grad_source: None,
            hessian_source: None,
            param_names: vec![],
        }
    }
}

impl SimulatorOracle for PureSimulatorOracle {
    type Simulator<'a> = PureSimEval;
    type Conditioned = Vec<f64>;

    fn acquire_simulator(&self) -> Result<Self::Simulator<'_>, OracleError> {
        Ok(PureSimEval)
    }

    fn condition_on(&self, y_obs: &[f64]) -> Result<Self::Conditioned, OracleError> {
        Ok(y_obs.to_vec())
    }
}

impl SimulatorEvaluator for PureSimEval {
    fn param_dim(&self) -> usize {
        2
    }

    fn data_dim(&self) -> usize {
        4
    }

    fn sample_prior(
        &mut self,
        substream: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        substream.fill_normal_f64(theta_out);
        Ok(())
    }

    fn simulate_data(
        &mut self,
        theta: &[f64],
        substream: &mut Substream,
        y_out: &mut [f64],
    ) -> Result<(), OracleError> {
        for (i, y) in y_out.iter_mut().enumerate() {
            *y = theta[i % theta.len()] + substream.normal_f64();
        }
        Ok(())
    }
}

#[test]
fn plan_rejects_fp64_on_gpu_webgpu_even_if_spoofed() {
    let target = StandardNormal::new(2);
    let plan = InferencePlan::nuts(2, 50, 100, 1);
    let mut webgpu = ExecutionDevice::gpu_webgpu();
    let err = plan.prepare(&target, &webgpu).unwrap_err();
    assert_eq!(
        err,
        PlanValidationError::Fp64UnsupportedOnDevice {
            device: DeviceProfile::GpuWebGpu
        }
    );

    // Spoofing mutable capabilities flag cannot bypass WebGPU FP64 rejection.
    webgpu.capabilities.supports_fp64 = true;
    let err_spoofed = plan.prepare(&target, &webgpu).unwrap_err();
    assert_eq!(
        err_spoofed,
        PlanValidationError::Fp64UnsupportedOnDevice {
            device: DeviceProfile::GpuWebGpu
        }
    );
}

#[test]
fn plan_enforces_vulkan_shader_f64_and_bf16_unbypassably() {
    let target = StandardNormal::new(2);
    let fp64_plan = InferencePlan::nuts(2, 50, 100, 1);
    let bf16_plan = InferencePlan::nuts(2, 50, 100, 1).with_precision(
        ExecutionPrecision::MixedDraftFp64Verify {
            draft: LowPrecision::Bf16,
        },
    );

    // Vulkan without SHADER_F64 rejects FP64 even if capabilities.supports_fp64 is spoofed.
    let mut vk_no_f64 = ExecutionDevice::gpu_vulkan(false, false);
    vk_no_f64.capabilities.supports_fp64 = true;
    assert_eq!(
        fp64_plan.prepare(&target, &vk_no_f64).unwrap_err(),
        PlanValidationError::Fp64UnsupportedOnDevice {
            device: DeviceProfile::GpuVulkan {
                supports_shader_f64: false,
                supports_bf16: false,
            }
        }
    );

    // Vulkan with SHADER_F64 but without BF16 accepts FP64 and rejects BF16 even if spoofed.
    let mut vk_f64_no_bf16 = ExecutionDevice::gpu_vulkan(true, false);
    assert!(fp64_plan.prepare(&target, &vk_f64_no_bf16).is_ok());
    vk_f64_no_bf16.capabilities.supports_native_bf16 = true;
    assert_eq!(
        bf16_plan.prepare(&target, &vk_f64_no_bf16).unwrap_err(),
        PlanValidationError::Bf16UnsupportedOnDevice {
            device: DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                supports_bf16: false,
            }
        }
    );

    // Vulkan with both SHADER_F64 and BF16 accepts both.
    let vk_full = ExecutionDevice::gpu_vulkan(true, true);
    assert!(fp64_plan.prepare(&target, &vk_full).is_ok());
    assert!(bf16_plan.prepare(&target, &vk_full).is_ok());
}

#[test]
fn plan_rejects_counting_measure_on_nuts() {
    let discrete = CustomDescriptorOracle {
        desc: OracleDescriptor {
            name: "DiscretePoisson".to_owned(),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics {
                reference_measure: ReferenceMeasure::Counting,
                coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
                normalization: NormalizationProvenance::Exact,
                includes_jacobian: true,
            }),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: vec![],
        },
    };
    let plan = InferencePlan::nuts(2, 10, 20, 1);
    let err = plan
        .prepare(&discrete, &ExecutionDevice::cpu())
        .unwrap_err();
    assert_eq!(
        err,
        PlanValidationError::IncompatibleReferenceMeasure {
            required: ReferenceMeasure::Lebesgue,
            actual: ReferenceMeasure::Counting,
        }
    );
}

#[test]
fn plan_rejects_absolute_evidence_on_unknown_and_unnormalized() {
    let plan = InferencePlan::absolute_evidence(100, 1);

    for norm in [
        NormalizationProvenance::Unknown,
        NormalizationProvenance::Unnormalized,
    ] {
        let oracle = CustomDescriptorOracle {
            desc: OracleDescriptor {
                name: "UnnormTarget".to_owned(),
                dim: 2,
                kind: OracleKind::Density(DensitySemantics {
                    reference_measure: ReferenceMeasure::Lebesgue,
                    coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
                    normalization: norm,
                    includes_jacobian: true,
                }),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY,
                grad_source: None,
                hessian_source: None,
                param_names: vec![],
            },
        };
        let err = plan.prepare(&oracle, &ExecutionDevice::cpu()).unwrap_err();
        assert!(matches!(
            err,
            PlanValidationError::IncompatibleDensitySemantics { .. }
        ));
    }

    // Exact normalization succeeds!
    assert!(
        plan.prepare(&StandardNormal::new(2), &ExecutionDevice::cpu())
            .is_ok()
    );
}

#[test]
fn plan_rejects_density_on_simulator_only_and_accepts_sbi() {
    let sim = PureSimulatorOracle;
    let nuts = InferencePlan::nuts(2, 10, 20, 1);
    let err = nuts
        .check_compatibility(&sim.descriptor(), &ExecutionDevice::cpu())
        .unwrap_err();
    assert_eq!(err, PlanValidationError::DensityOracleRequired);

    let sbi = InferencePlan::sbi(100, 42);
    let prepared = sbi
        .prepare_simulator(&sim, &ExecutionDevice::cpu())
        .expect("sbi prepare");
    let mut s = prepared.oracle().acquire_simulator().unwrap();
    let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
    let mut theta = [0.0; 2];
    let mut y = [0.0; 4];
    s.sample_prior(&mut rng, &mut theta).unwrap();
    s.simulate_data(&theta, &mut rng, &mut y).unwrap();
    assert!(y.iter().all(|v| v.is_finite()));
}

#[test]
fn prepare_parallel_rejects_caller_thread_only_and_serialized() {
    let plan = InferencePlan::nuts(4, 10, 20, 1);
    for affinity in [
        ExecutionAffinity::CallerThreadOnly,
        ExecutionAffinity::AnyThreadSerialized,
    ] {
        let oracle = CustomDescriptorOracle {
            desc: OracleDescriptor {
                name: "NonConcurrent".to_owned(),
                dim: 2,
                kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
                affinity,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
                grad_source: Some(DerivativeSource::Analytical),
                hessian_source: None,
                param_names: vec![],
            },
        };
        let err = plan
            .prepare_parallel(&oracle, &ExecutionDevice::cpu())
            .unwrap_err();
        assert_eq!(
            err,
            PlanValidationError::AffinityViolation {
                required: ExecutionAffinity::ConcurrentWorkers,
                actual: affinity,
            }
        );
    }
}

// ============================================================================
// 3. Philox-4x32-10 Reference Test Vectors & PhaseDomain Independence
// ============================================================================

#[test]
fn philox4x32_10_salmon_2011_reference_vectors() {
    // Random123 kat_vectors for philox4x32_10:
    // 1. All zeros
    assert_eq!(
        Philox4x32::block([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    // 2. All 0xffffffff
    assert_eq!(
        Philox4x32::block([0xffff_ffff; 4], [0xffff_ffff; 2]),
        [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
    );
    // 3. Digits of pi
    assert_eq!(
        Philox4x32::block(
            [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
            [0xa409_3822, 0x299f_31d0]
        ),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );
}

#[test]
fn philox_substreams_are_deterministic_and_independent_across_phases() {
    let phases = [
        PhaseDomain::Pilot,
        PhaseDomain::Production,
        PhaseDomain::Resampling,
        PhaseDomain::CoupledPair,
        PhaseDomain::StanModelConstruction,
        PhaseDomain::StanGeneratedQuantities,
        PhaseDomain::Reconstruction,
    ];
    let mut first_words = Vec::new();
    for &phase in &phases {
        let mut s1 = Substream::new(12345, phase, 0, 0);
        let mut s2 = Substream::new(12345, phase, 0, 0);
        let w1 = s1.next_u64();
        let w2 = s2.next_u64();
        assert_eq!(w1, w2, "same address must be bit-identical");
        first_words.push(w1);
    }
    // All phase domains produce distinct outputs.
    for i in 0..first_words.len() {
        for j in (i + 1)..first_words.len() {
            assert_ne!(first_words[i], first_words[j]);
        }
    }

    // Check open-interval uniforms and standard normal moments.
    let mut rng = Substream::new(99, PhaseDomain::Production, 1, 0);
    let n = 10_000;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for _ in 0..n {
        let u = rng.uniform_f64();
        assert!(u > 0.0 && u < 1.0);
        let z = rng.normal_f64();
        assert!(z.is_finite());
        sum += z;
        sum_sq += z * z;
    }
    let mean = sum / f64::from(n);
    let var = sum_sq / f64::from(n) - mean * mean;
    assert!(mean.abs() < 0.05, "normal mean={mean}");
    assert!((var - 1.0).abs() < 0.08, "normal var={var}");
}

// ============================================================================
// 4. Sealed Certificate Verifiers (CROWN-OS* & Stein-SOS)
// ============================================================================

/// Compactly-supported constant log-density target for testing `CrownOsVerifier` partition and
/// tamper checks independently of `QuadraticLogTarget`'s Gaussian exterior tail bound.
#[derive(Debug)]
struct ConstantBoxTarget {
    digest: [u8; 32],
    dim: usize,
    log_val: f64,
    exterior_tail: f64,
}

impl numenomics_core::cert::IntervalBoundTarget for ConstantBoxTarget {
    fn target_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64> {
        if x.len() == self.dim && x.iter().all(|v| v.is_finite()) {
            Some(self.log_val)
        } else {
            None
        }
    }

    fn log_target_interval(
        &self,
        cell_lower: &[f64],
        cell_upper: &[f64],
    ) -> Option<numenomics_core::cert::Interval> {
        if cell_lower.len() == self.dim && cell_upper.len() == self.dim {
            Some(numenomics_core::cert::Interval::point(self.log_val))
        } else {
            None
        }
    }

    fn exterior_tail_upper_bound(
        &self,
        _domain_lower: &[f64],
        _domain_upper: &[f64],
    ) -> Option<f64> {
        Some(self.exterior_tail)
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn crown_os_verifier_mints_valid_and_rejects_tampered() {
    let digest = [0xAB_u8; 32];
    // Constant log_target(x) = 0.0 => exp(log_target(x)) = 1.0 on [0, 1]^2, exact mass = 1.0.
    let model = Arc::new(ConstantBoxTarget {
        digest,
        dim: 2,
        log_val: 0.0,
        exterior_tail: 0.04,
    });
    let target = CrownOsTargetSpec {
        domain_lower: vec![0.0, 0.0],
        domain_upper: vec![1.0, 1.0],
        target: model,
    };

    // Split [0, 1]^2 into two disjoint halves: [0, 0.5] x [0, 1] and [0.5, 1] x [0, 1].
    // Affine upper bound log_target(x) <= 0.0 on each cell => exp(0) * 0.5 = 0.5, mass upper 0.52.
    let valid_artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.9,
        claimed_upper: 1.15,
        proof_kind: ProofKind::CrownOs,
        proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
            domain_lower: vec![0.0, 0.0],
            domain_upper: vec![1.0, 1.0],
            cells: vec![
                CrownOsCell {
                    lower: vec![0.0, 0.0],
                    upper: vec![0.5, 1.0],
                    linear_slope: vec![0.0, 0.0],
                    linear_intercept: 1e-9,
                    claimed_cell_mass_upper: 0.52,
                },
                CrownOsCell {
                    lower: vec![0.5, 0.0],
                    upper: vec![1.0, 1.0],
                    linear_slope: vec![0.0, 0.0],
                    linear_intercept: 1e-9,
                    claimed_cell_mass_upper: 0.52,
                },
            ],
            exterior_tail_ceiling: 0.05,
            transcendental_error_envelope: 1e-6,
        }),
    };

    // JSON round-trip yields UnverifiedProofArtifact, then verify_proof_artifact mints VerifiedCertificate.
    let json = serde_json::to_string(&valid_artifact).unwrap();
    let roundtrip: UnverifiedProofArtifact = serde_json::from_str(&json).unwrap();
    let cert = verify_proof_artifact(&roundtrip, &VerificationTarget::CrownOs(&target))
        .expect("valid CROWN-OS* artifact should mint VerifiedCertificate");
    assert_eq!(cert.verifier_id(), CrownOsVerifier::VERIFIER_ID);
    assert!(cert.verified_lower() >= 0.99 && cert.verified_lower() <= 1.0);
    assert!(cert.verified_upper() <= 1.15);

    // Tamper 1: drop second cell -> UncoveredDomainPartition
    let mut uncovered = valid_artifact.clone();
    if let ProofInputs::CrownOs(ref mut p) = uncovered.proof_inputs {
        p.cells.pop();
    }
    let err = verify_proof_artifact(&uncovered, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::UncoveredDomainPartition);

    // Tamper 2: understate claimed_upper -> BoundViolation
    let mut understated = valid_artifact.clone();
    understated.claimed_upper = 0.95;
    let err =
        verify_proof_artifact(&understated, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Tamper 3: overlapping cells -> OverlappingOrInvalidCell
    let mut overlapping = valid_artifact.clone();
    if let ProofInputs::CrownOs(ref mut p) = overlapping.proof_inputs {
        p.cells[1].lower[0] = 0.25;
    }
    let err =
        verify_proof_artifact(&overlapping, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // Tamper 4: cell with wrong dimension (1D cell in 2D domain) -> OverlappingOrInvalidCell (no panic!)
    let mut bad_dim = valid_artifact.clone();
    if let ProofInputs::CrownOs(ref mut p) = bad_dim.proof_inputs {
        p.cells[0].lower = vec![0.0];
        p.cells[0].upper = vec![0.5];
        p.cells[0].linear_slope = vec![0.0];
    }
    let err = verify_proof_artifact(&bad_dim, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::OverlappingOrInvalidCell);

    // Tamper 5: forged affine bound that understates log_target(x) = 0.0 -> BoundViolation
    let mut forged_affine = valid_artifact.clone();
    if let ProofInputs::CrownOs(ref mut p) = forged_affine.proof_inputs {
        p.cells[0].linear_intercept = -0.1;
    }
    let err =
        verify_proof_artifact(&forged_affine, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Tamper 6: exterior_tail_ceiling < target's exterior_tail_bound (0.04) -> BoundViolation
    let mut forged_tail = valid_artifact.clone();
    if let ProofInputs::CrownOs(ref mut p) = forged_tail.proof_inputs {
        p.exterior_tail_ceiling = 0.01;
    }
    let err =
        verify_proof_artifact(&forged_tail, &VerificationTarget::CrownOs(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Tamper 7: wrong target digest -> TargetDigestMismatch
    let mut bad_digest = valid_artifact;
    bad_digest.target_digest = [0x00_u8; 32];
    assert_eq!(
        CrownOsVerifier.verify(&bad_digest, &target),
        GuaranteeLevel::Uncertified {
            reason: UncertifiedReason::TargetDigestMismatch
        }
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn crown_os_quadratic_tail_bound_subnormal_q_and_log_space_mass_regressions() {
    use numenomics_core::cert::IntervalBoundTarget;

    // Regression 1 (P0): QuadraticLogTarget on [-0.1, 0.1] MUST compute a genuine box-bound
    // Gaussian tail ceiling and NEVER certify [0.199, 0.210] for true integral sqrt(2*pi) = 2.50663!
    let digest = [0x51_u8; 32];
    let gauss = Arc::new(QuadraticLogTarget {
        target_digest: digest,
        const_term: 0.0,
        linear: vec![0.0],
        quad_prec: vec![1.0],
        exterior_tail_bound: 0.01,
    });
    let tail_small = gauss
        .exterior_tail_upper_bound(&[-0.1], &[0.1])
        .expect("tail bound on [-0.1, 0.1] should be Some");
    assert!(
        tail_small > 2.3,
        "exterior tail on [-0.1, 0.1] must enclose true tail ~2.307, got {tail_small}"
    );
    // Box not containing mode 0.0 -> infinite exterior tail!
    let tail_off_mode = gauss
        .exterior_tail_upper_bound(&[1.0], &[2.0])
        .expect("off-mode box should return Some(INFINITY)");
    assert!(tail_off_mode.is_infinite());

    let forged_small_box = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.199,
        claimed_upper: 0.210,
        proof_kind: ProofKind::CrownOs,
        proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
            domain_lower: vec![-0.1],
            domain_upper: vec![0.1],
            cells: vec![CrownOsCell {
                lower: vec![-0.1],
                upper: vec![0.1],
                linear_slope: vec![0.0],
                linear_intercept: 1e-6,
                claimed_cell_mass_upper: 0.2001,
            }],
            exterior_tail_ceiling: 0.01,
            transcendental_error_envelope: 1e-9,
        }),
    };
    let spec_small = CrownOsTargetSpec {
        domain_lower: vec![-0.1],
        domain_upper: vec![0.1],
        target: gauss,
    };
    let err = verify_proof_artifact(&forged_small_box, &VerificationTarget::CrownOs(&spec_small))
        .unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Regression 2 (P0): Subnormal q = 2^-1074 at x = 1e154 must NOT round 0.5*q to 0 before enclosing!
    let q_subnormal = f64::from_bits(1); // 2^-1074
    let subnormal_target = QuadraticLogTarget {
        target_digest: [0x52; 32],
        const_term: 0.0,
        linear: vec![0.0],
        quad_prec: vec![q_subnormal],
        exterior_tail_bound: 0.0,
    };
    let x = 1e154_f64;
    let iv = subnormal_target
        .log_target_interval(&[x], &[x])
        .expect("subnormal quadratic interval should be finite");
    // True value: -0.5 * 2^-1074 * 1e308 ≈ -2.4703282292062327e-16
    let true_log_term = -2.470_328_229_206_232_7e-16_f64;
    assert!(
        iv.lo <= true_log_term && iv.hi >= true_log_term,
        "interval [{}, {}] failed to enclose true log term {true_log_term}",
        iv.lo,
        iv.hi
    );

    // Regression 3 (P2): Log-space cell mass handles high log-density (720) on tiny width (e^-100).
    let log_space_digest = [0x53; 32];
    let hi_density = Arc::new(ConstantBoxTarget {
        digest: log_space_digest,
        dim: 1,
        log_val: 720.0,
        exterior_tail: 0.0,
    });
    let width = (-100.0_f64).exp();
    let true_mass = 620.0_f64.exp();
    let hi_spec = CrownOsTargetSpec {
        domain_lower: vec![0.0],
        domain_upper: vec![width],
        target: hi_density,
    };
    let hi_artifact = UnverifiedProofArtifact {
        target_digest: log_space_digest,
        claimed_lower: true_mass * 0.99,
        claimed_upper: true_mass * 1.01,
        proof_kind: ProofKind::CrownOs,
        proof_inputs: ProofInputs::CrownOs(CrownOsProofArtifact {
            domain_lower: vec![0.0],
            domain_upper: vec![width],
            cells: vec![CrownOsCell {
                lower: vec![0.0],
                upper: vec![width],
                linear_slope: vec![0.0],
                linear_intercept: 720.0 + 1e-9,
                claimed_cell_mass_upper: true_mass * 1.005,
            }],
            exterior_tail_ceiling: 0.0,
            transcendental_error_envelope: 0.0,
        }),
    };
    let cert = verify_proof_artifact(&hi_artifact, &VerificationTarget::CrownOs(&hi_spec))
        .expect("log-space cell mass should certify exp(720) * exp(-100) without overflow");
    assert!(cert.verified_lower() <= true_mass && true_mass <= cert.verified_upper());
}

#[test]
fn stein_sos_verifier_mints_valid_and_rejects_tampered() {
    let digest = [0xCD_u8; 32];
    // Standard normal Stein operator: (A g)(x) = 1 * g'(x) + (-x) * g(x).
    // Observable: h(x) = x^2 (true E[X^2] = 1.0).
    // Lower identity: h(x) - 0.75 = A(-0.75 x) + (0.5 x)^2
    // Upper identity: 1.25 - h(x) = A(1.25 x) + (0.5 x)^2
    let target = SteinSosTargetSpec {
        target_digest: digest,
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![],
    };

    let valid_artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.70,
        claimed_upper: 1.30,
        proof_kind: ProofKind::SteinSos,
        proof_inputs: ProofInputs::SteinSos(SteinSosProofArtifact {
            lower_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, -0.75],
                gram_dim: 2,
                gram_cholesky_lower: vec![0.0, 0.0, 0.0, 0.5],
            },
            upper_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, 1.25],
                gram_dim: 2,
                gram_cholesky_lower: vec![0.0, 0.0, 0.0, 0.5],
            },
            tolerance: 1e-12,
        }),
    };

    let cert = verify_proof_artifact(&valid_artifact, &VerificationTarget::SteinSos(&target))
        .expect("valid Stein-SOS proof should mint VerifiedCertificate");
    assert_eq!(cert.verifier_id(), SteinSosVerifier::VERIFIER_ID);
    assert_eq!(cert.residual_margin(), 0.0);
    assert!(cert.verified_lower() <= 0.75 && cert.verified_lower() >= 0.749_999_999);
    assert!(cert.verified_upper() >= 1.25 && cert.verified_upper() <= 1.250_000_001);

    // Soundness check: the SAME polynomial proof CANNOT certify a disjoint interval [2.0, 3.0]!
    let mut disjoint_claim = valid_artifact.clone();
    disjoint_claim.claimed_lower = 2.0;
    disjoint_claim.claimed_upper = 3.0;
    let err =
        verify_proof_artifact(&disjoint_claim, &VerificationTarget::SteinSos(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Nor can it certify a tighter interval [0.8, 1.2] inside [0.75, 1.25]!
    let mut tighter_claim = valid_artifact.clone();
    tighter_claim.claimed_lower = 0.8;
    tighter_claim.claimed_upper = 1.2;
    let err =
        verify_proof_artifact(&tighter_claim, &VerificationTarget::SteinSos(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::BoundViolation);

    // Tamper 1: perturb a single Gram entry by 1e-6 -> ResidualExceedsMargin
    let mut perturbed = valid_artifact.clone();
    if let ProofInputs::SteinSos(ref mut p) = perturbed.proof_inputs {
        p.lower_proof.gram_cholesky_lower[3] += 1e-6;
    }
    let err =
        verify_proof_artifact(&perturbed, &VerificationTarget::SteinSos(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::ResidualExceedsMargin);

    // Tamper 2: negative diagonal in L (non-PSD factor) -> NonPsdGramMatrix
    let mut bad_psd = valid_artifact.clone();
    if let ProofInputs::SteinSos(ref mut p) = bad_psd.proof_inputs {
        p.lower_proof.gram_cholesky_lower[0] = -1.0;
    }
    let err = verify_proof_artifact(&bad_psd, &VerificationTarget::SteinSos(&target)).unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::NonPsdGramMatrix);

    // Tamper 3: non-zero upper triangle in L -> NonPsdGramMatrix
    let mut non_tri = valid_artifact;
    if let ProofInputs::SteinSos(ref mut p) = non_tri.proof_inputs {
        p.upper_proof.gram_cholesky_lower[1] = 0.5;
    }
    assert_eq!(
        SteinSosVerifier.verify(&non_tri, &target),
        GuaranteeLevel::Uncertified {
            reason: UncertifiedReason::NonPsdGramMatrix
        }
    );
}

#[test]
fn stein_sos_verifier_rejects_unnormalizable_stein_operators() {
    let digest = [0xCE_u8; 32];
    // Astra's exact P0 counterexample: p_1(x) = 1, p_0(x) = +x => p(x) = exp(+x^2/2) (divergent!).
    // Algebraic identity: h(x) - (-1) = x^2 + 1 = A(x) holds identically, yet E[x^2] = -1 is impossible!
    let bad_target = SteinSosTargetSpec {
        target_digest: digest,
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![],
    };
    let forged_artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: -1.1,
        claimed_upper: -0.9,
        proof_kind: ProofKind::SteinSos,
        proof_inputs: ProofInputs::SteinSos(SteinSosProofArtifact {
            lower_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, 1.0],
                gram_dim: 1,
                gram_cholesky_lower: vec![0.0],
            },
            upper_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, -1.0],
                gram_dim: 1,
                gram_cholesky_lower: vec![0.0],
            },
            tolerance: 1e-12,
        }),
    };
    let err = verify_proof_artifact(&forged_artifact, &VerificationTarget::SteinSos(&bad_target))
        .unwrap_err();
    assert_eq!(err.reason, UncertifiedReason::UnnormalizableSteinOperator);

    // Even-degree p_0(x) = -x^2 => V(x) = x^3/3 diverges to -inf as x -> -inf -> rejected!
    let mut even_deg = bad_target.clone();
    even_deg.stein_p0 = vec![0.0, 0.0, -1.0];
    assert_eq!(
        SteinSosVerifier.verify(&forged_artifact, &even_deg),
        GuaranteeLevel::Uncertified {
            reason: UncertifiedReason::UnnormalizableSteinOperator
        }
    );

    // Non-constant p_1(x) = 1 + x -> rejected!
    let mut non_const_p1 = bad_target;
    non_const_p1.stein_p0 = vec![0.0, -1.0];
    non_const_p1.stein_p1 = vec![1.0, 1.0];
    assert_eq!(
        SteinSosVerifier.verify(&forged_artifact, &non_const_p1),
        GuaranteeLevel::Uncertified {
            reason: UncertifiedReason::UnnormalizableSteinOperator
        }
    );
}

#[test]
fn interval_mul_nan_propagation_and_quadratic_overflow_regression() {
    use numenomics_core::cert::{Interval, IntervalBoundTarget};

    let inf_times_zero = Interval {
        lo: 1.0,
        hi: f64::INFINITY,
    }
    .mul(Interval::point(0.0));
    assert!(
        inf_times_zero.lo.is_nan() && inf_times_zero.hi.is_nan(),
        "Interval::mul must propagate NaN to both endpoints, got {inf_times_zero:?}"
    );

    let nan_sq = Interval {
        lo: f64::NAN,
        hi: 2.0,
    }
    .sq();
    assert!(
        nan_sq.lo.is_nan() && nan_sq.hi.is_nan(),
        "Interval::sq must propagate NaN to both endpoints, got {nan_sq:?}"
    );

    let nan_add = Interval {
        lo: f64::NAN,
        hi: 1.0,
    }
    .add(Interval::point(1.0));
    assert!(nan_add.lo.is_nan() && nan_add.hi.is_nan());

    let nan_sub = Interval::point(f64::INFINITY).sub(Interval::point(f64::INFINITY));
    assert!(nan_sub.lo.is_nan() && nan_sub.hi.is_nan());

    let quad = QuadraticLogTarget {
        target_digest: [0x55_u8; 32],
        const_term: 0.0,
        linear: vec![f64::MAX],
        quad_prec: vec![1.0],
        exterior_tail_bound: 0.0,
    };
    assert!(
        quad.log_target_minus_affine_upper(&[0.0], &[1.0], &[-f64::MAX], 0.0)
            .is_none(),
        "overflowing b - a at x = 0 on [0.0, 1.0] must return None"
    );
    assert!(
        quad.log_target_minus_affine_upper(&[-1.0], &[0.0], &[-f64::MAX], 0.0)
            .is_none(),
        "overflowing b - a at x = 0 on [-1.0, 0.0] must return None"
    );
}

#[test]
fn stein_sos_canonical_digest_and_abs_moment_bounds_validation() {
    let base = SteinSosTargetSpec {
        target_digest: [0_u8; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![1.0, 2.0],
    };
    let d1 = base.canonical_digest();
    assert_eq!(
        d1,
        base.canonical_digest(),
        "canonical_digest must be deterministic"
    );

    // Normalizes -0.0 to +0.0 across all slices.
    let neg_zero = SteinSosTargetSpec {
        target_digest: [0xFF_u8; 32],
        observable_poly: vec![-0.0, -0.0, 1.0],
        stein_p0: vec![-0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![1.0, 2.0],
    };
    assert_eq!(
        d1,
        neg_zero.canonical_digest(),
        "canonical_digest must normalize -0.0 to +0.0"
    );

    // Changing abs_moment_bounds must change canonical_digest.
    let mut changed_bounds = base.clone();
    changed_bounds.abs_moment_bounds = vec![1.0, 2.5];
    assert_ne!(d1, changed_bounds.canonical_digest());

    let mut empty_bounds = base;
    empty_bounds.abs_moment_bounds.clear();
    assert_ne!(d1, empty_bounds.canonical_digest());

    // Valid exact-zero-residual artifact must still be rejected upfront if abs_moment_bounds
    // contains NaN, infinity, or a negative entry.
    let digest = [0xCF_u8; 32];
    let artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.70,
        claimed_upper: 1.30,
        proof_kind: ProofKind::SteinSos,
        proof_inputs: ProofInputs::SteinSos(SteinSosProofArtifact {
            lower_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, -0.75],
                gram_dim: 2,
                gram_cholesky_lower: vec![0.0, 0.0, 0.0, 0.5],
            },
            upper_proof: SteinSosSideProof {
                g_coeffs: vec![0.0, 1.25],
                gram_dim: 2,
                gram_cholesky_lower: vec![0.0, 0.0, 0.0, 0.5],
            },
            tolerance: 1e-12,
        }),
    };

    for bad_bounds in [vec![f64::NAN], vec![-1.0], vec![1.0, f64::INFINITY]] {
        let bad_target = SteinSosTargetSpec {
            target_digest: digest,
            observable_poly: vec![0.0, 0.0, 1.0],
            stein_p0: vec![0.0, -1.0],
            stein_p1: vec![1.0],
            abs_moment_bounds: bad_bounds,
        };
        let err = SteinSosVerifier
            .verify_result(&artifact, &bad_target)
            .unwrap_err();
        assert_eq!(err.reason, UncertifiedReason::NonFiniteInput);
    }
}

// ============================================================================
// 5. Type-paired InferenceResult & Column-major ChainDrawsArchive
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn inference_result_enforces_guarantee_and_archive_layout() {
    // 2 draws x 2 chains x 2 params = 8 elements in column-major order.
    let buf: Arc<[f64]> = Arc::from([1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
    let archive = ChainDrawsArchive::new(2, 2, 2, vec!["a".into(), "b".into()], buf, None).unwrap();
    assert_eq!(archive.get(0, 0, 0), Some(1.0));
    assert_eq!(archive.get(1, 0, 0), Some(2.0));
    assert_eq!(archive.get(0, 1, 0), Some(3.0));
    assert_eq!(archive.get(1, 1, 1), Some(40.0));

    // Wrong length rejected.
    let bad = ChainDrawsArchive::new(2, 2, 2, vec![], Arc::from([1.0, 2.0]), None);
    assert!(matches!(bad, Err(ResultError::BufferLengthMismatch { .. })));

    // Mint a real VerifiedCertificate and verify InferenceResult rejects pairing it with ChainDraws,
    // NaN/non-finite endpoints, or unrelated WeightedParticles.
    let digest = [1_u8; 32];
    let target = SteinSosTargetSpec {
        target_digest: digest,
        observable_poly: vec![1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![],
    };
    let artifact = UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.9,
        claimed_upper: 1.1,
        proof_kind: ProofKind::SteinSos,
        proof_inputs: ProofInputs::SteinSos(SteinSosProofArtifact {
            lower_proof: SteinSosSideProof {
                g_coeffs: vec![0.0],
                gram_dim: 1,
                gram_cholesky_lower: vec![0.0],
            },
            upper_proof: SteinSosSideProof {
                g_coeffs: vec![0.0],
                gram_dim: 1,
                gram_cholesky_lower: vec![0.0],
            },
            tolerance: 1e-12,
        }),
    };
    let cert = verify_proof_artifact(&artifact, &VerificationTarget::SteinSos(&target)).unwrap();

    let prov = RunProvenance {
        method_name: "Stein-SOS".to_owned(),
        oracle_name: "Test".to_owned(),
        device_profile: DeviceProfile::Cpu,
        execution_precision: ExecutionPrecision::Fp64,
        rng_spec: RNG_SPEC_ID.to_owned(),
        root_seed: 1,
        gil_bound: false,
        notes: vec![],
    };

    // Certified + CertifiedBound enclosing [verified_lower, verified_upper] succeeds.
    let ok_res = InferenceResult::new(
        prov.clone(),
        GuaranteeLevel::Certified(Box::new(cert.clone())),
        ResultPayload::CertifiedBound {
            lower: 0.9,
            upper: 1.1,
            diagnostics: CertificateDiagnostics {
                verifier_id: cert.verifier_id().to_owned(),
                residual_margin: 0.0,
                coverage_ratio: 1.0,
            },
        },
    );
    assert!(ok_res.is_ok());

    // Certified + CertifiedBound with NaN endpoint is rejected!
    let nan_res = InferenceResult::new(
        prov.clone(),
        GuaranteeLevel::Certified(Box::new(cert.clone())),
        ResultPayload::CertifiedBound {
            lower: f64::NAN,
            upper: 1.1,
            diagnostics: CertificateDiagnostics {
                verifier_id: cert.verifier_id().to_owned(),
                residual_margin: 0.0,
                coverage_ratio: 1.0,
            },
        },
    );
    assert!(matches!(
        nan_res,
        Err(ResultError::GuaranteePayloadMismatch { .. })
    ));

    // Certified (SteinSos) + unrelated WeightedParticles is rejected!
    let wp_res = InferenceResult::new(
        prov.clone(),
        GuaranteeLevel::Certified(Box::new(cert.clone())),
        ResultPayload::WeightedParticles {
            data: WeightedParticlesArchive {
                n_particles: 1,
                n_params: 1,
                particles: Arc::from([0.0]),
                log_weights: Arc::from([0.0]),
                log_evidence_est: Some(0.0),
            },
            diagnostics: ImportanceDiagnostics {
                tail_index: TailIndexOutcome::TiedWeightsUndefined,
                k_hat_gmr: None,
                k_hat_2nd: None,
                k_hat_safe: None,
                k_hat_fisher: None,
                tail_drift: None,
                quality: TailIndexQuality::Good,
                ess_is: 1.0,
                tail_len: 0,
            },
        },
    );
    assert!(matches!(
        wp_res,
        Err(ResultError::GuaranteePayloadMismatch { .. })
    ));

    // Certified + ChainDraws is rejected!
    let bad_res = InferenceResult::new(
        prov,
        GuaranteeLevel::Certified(Box::new(cert)),
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics: ChainDiagnostics {
                split_rank_rhat: vec![1.0, 1.0],
                rhat_status: vec![RhatStatus::Finite, RhatStatus::Finite],
                ess_bulk: vec![100.0, 100.0],
                ess_tail: vec![100.0, 100.0],
                mcse: vec![0.01, 0.01],
                e_bfmi: vec![1.0, 1.0],
                n_divergent: 0,
            },
        },
    );
    assert!(matches!(
        bad_res,
        Err(ResultError::GuaranteePayloadMismatch { .. })
    ));
}

#[test]
fn nuts_plan_and_token_prevent_counting_measure_forgery() {
    let discrete = CustomDescriptorOracle {
        desc: OracleDescriptor {
            name: "DiscreteCounting".to_owned(),
            dim: 2,
            kind: OracleKind::Density(DensitySemantics {
                reference_measure: ReferenceMeasure::Counting,
                coordinate_space: CoordinateSpace::UnconstrainedEuclidean,
                normalization: NormalizationProvenance::Exact,
                includes_jacobian: true,
            }),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: vec![],
        },
    };
    let cpu = ExecutionDevice::cpu();

    // Typed NutsPlan unconditionally rejects ReferenceMeasure::Counting.
    let typed = NutsPlan::new(2, 10, 10, 7);
    let err = typed.prepare(&discrete, &cpu).unwrap_err();
    assert!(matches!(
        err,
        PlanValidationError::IncompatibleReferenceMeasure { .. }
            | PlanValidationError::MissingCapability { .. }
    ));

    // Even if a caller forges an InferencePlan with requires_continuous_lebesgue = false,
    // PreparedRun::try_nuts_token() rejects it!
    let mut forged = InferencePlan::nuts(2, 10, 10, 7);
    forged.requires_continuous_lebesgue = false;
    forged.requires_unconstrained_jacobian = false;
    forged.required_capabilities = CapabilitySet::LOG_DENSITY;
    let prepared_forged = forged
        .prepare(&discrete, &cpu)
        .expect("forged generic plan prepares");
    assert!(prepared_forged.try_nuts_token().is_err());
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn uniform_f64_is_strictly_open_unit_interval() {
    const SCALE: f64 = 1.0 / ((1_u64 << 52) as f64);
    let mut rng = Substream::new(999, PhaseDomain::Production, 0, 0);
    for _ in 0..10_000 {
        let u = rng.uniform_f64();
        assert!(u > 0.0 && u < 1.0, "uniform_f64 out of (0, 1): {u}");
    }
    let lo = (0.0 + 0.5) * SCALE;
    let hi = ((((1_u64 << 52) - 1) as f64) + 0.5) * SCALE;
    assert!(lo > 0.0 && lo < 1.0);
    assert!(
        hi > 0.0 && hi < 1.0,
        "max 52-bit value rounded to 1.0: {hi}"
    );
}

// ============================================================================
// 6. Golden Targets & Jet4 Factorial Convention
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn golden_targets_gradients_and_jets_match_finite_differences() {
    let eps = 1e-6;

    // StandardNormal: grad, hvp, hessian, batch, jet4
    let sn = StandardNormal::new(2);
    let mut ev = sn.acquire_evaluator().unwrap();
    let theta = [1.5, -0.5];
    let mut g = [0.0; 2];
    let mut h = [0.0; 4];
    let mut hvp = [0.0; 2];
    let EvalOutcome::Finite(lp) = ev.log_density_hessian(&theta, &mut g, &mut h).unwrap() else {
        panic!("expected finite");
    };
    assert!(lp.is_finite());
    assert_eq!(g, [-1.5, 0.5]);
    assert_eq!(h, [-1.0, 0.0, 0.0, -1.0]);
    ev.log_density_hvp(&theta, &[2.0, -3.0], &mut hvp).unwrap();
    assert_eq!(hvp, [-2.0, 3.0]);

    let mut jet: Jet4 = [0.0; 5];
    ev.log_density_jet4_affine(&theta, &[1.0, 2.0], &mut jet)
        .unwrap();
    assert!((jet[0] - lp).abs() < 1e-12);
    assert!((jet[1] - (-0.5)).abs() < 1e-12); // -(1.5*1 + (-0.5)*2) = -0.5
    assert!((jet[2] - (-2.5)).abs() < 1e-12); // -0.5 * (1^2 + 2^2) = -2.5
    let raw = jet4_to_derivatives(jet);
    assert!((raw[2] - (-5.0)).abs() < 1e-12);
    assert_eq!(jet4_from_derivatives(raw), jet);

    let mut batch_out = [EvalOutcome::OutsideSupport; 2];
    ev.log_density_batch(&[1.5, -0.5, 0.0, 0.0], 2, &mut batch_out)
        .unwrap();
    assert_eq!(batch_out[0], EvalOutcome::Finite(lp));

    // CorrelatedGaussian
    let cg = CorrelatedGaussian::bivariate([0.5, -0.5], 0.7).unwrap();
    let mut cge = cg.acquire_evaluator().unwrap();
    let mut cg_g = [0.0; 2];
    cge.log_density_grad(&[1.0, 0.2], &mut cg_g).unwrap();
    for j in 0..2 {
        let mut tp = [1.0, 0.2];
        let mut tm = [1.0, 0.2];
        tp[j] += eps;
        tm[j] -= eps;
        let EvalOutcome::Finite(fp) = cge.log_density(&tp).unwrap() else {
            panic!();
        };
        let EvalOutcome::Finite(fm) = cge.log_density(&tm).unwrap() else {
            panic!();
        };
        let fd = (fp - fm) / (2.0 * eps);
        assert!((cg_g[j] - fd).abs() < 1e-7);
    }

    // StudentT (df = 6.0 and df = 2.5)
    for df in [6.0, 2.5] {
        let st = StudentT::new(2, df).unwrap();
        let mut ste = st.acquire_evaluator().unwrap();
        let mut st_g = [0.0; 2];
        ste.log_density_grad(&[1.2, -0.8], &mut st_g).unwrap();
        for j in 0..2 {
            let mut tp = [1.2, -0.8];
            let mut tm = [1.2, -0.8];
            tp[j] += eps;
            tm[j] -= eps;
            let EvalOutcome::Finite(fp) = ste.log_density(&tp).unwrap() else {
                panic!();
            };
            let EvalOutcome::Finite(fm) = ste.log_density(&tm).unwrap() else {
                panic!();
            };
            let fd = (fp - fm) / (2.0 * eps);
            assert!((st_g[j] - fd).abs() < 1e-7);
        }
    }

    // Rosenbrock2D
    let rb = Rosenbrock2D::default();
    let mut rbe = rb.acquire_evaluator().unwrap();
    let mut rb_g = [0.0; 2];
    rbe.log_density_grad(&[0.7, 0.6], &mut rb_g).unwrap();
    for j in 0..2 {
        let mut tp = [0.7, 0.6];
        let mut tm = [0.7, 0.6];
        tp[j] += eps;
        tm[j] -= eps;
        let EvalOutcome::Finite(fp) = rbe.log_density(&tp).unwrap() else {
            panic!();
        };
        let EvalOutcome::Finite(fm) = rbe.log_density(&tm).unwrap() else {
            panic!();
        };
        let fd = (fp - fm) / (2.0 * eps);
        assert!((rb_g[j] - fd).abs() < 1e-6);
    }

    // NealsFunnel
    let nf = NealsFunnel::new(4).unwrap();
    let mut nfe = nf.acquire_evaluator().unwrap();
    let pt = [-0.5, 0.3, -0.2, 0.7];
    let mut nf_g = [0.0; 4];
    nfe.log_density_grad(&pt, &mut nf_g).unwrap();
    for j in 0..4 {
        let mut tp = pt;
        let mut tm = pt;
        tp[j] += eps;
        tm[j] -= eps;
        let EvalOutcome::Finite(fp) = nfe.log_density(&tp).unwrap() else {
            panic!();
        };
        let EvalOutcome::Finite(fm) = nfe.log_density(&tm).unwrap() else {
            panic!();
        };
        let fd = (fp - fm) / (2.0 * eps);
        assert!((nf_g[j] - fd).abs() < 1e-6);
    }
}

// ============================================================================
// Order Statistics & Cholesky Contracts (also run under Miri)
// ============================================================================

#[allow(clippy::float_cmp)]
mod order_and_cholesky {
    //! The contracts of [`numenomics_core::stats`] and of the Cholesky factorization in
    //! [`numenomics_core::simd`]. Also runs under Miri.

    use numenomics_core::simd::{cholesky_in_place, cholesky_packed_in_place, dot};
    use numenomics_core::stats::{lower_median, median, median_pair, quantile_sorted};

    const INF: f64 = f64::INFINITY;
    const NAN: f64 = f64::NAN;

    /// A fixed sequence of values in `[-1, 1)` without a pattern.
    fn values(n: usize, seed: u32) -> Vec<f64> {
        let mut state = seed;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(state) / f64::from(1_u32 << 31) - 1.0
        };
        (0..n).map(|_| next()).collect()
    }

    #[test]
    fn medians_match_the_sorted_slice() {
        for n in 1..20 {
            // Rounding to eighths makes ties.
            for scale in [1.0, 8.0] {
                let v: Vec<f64> = (values(n, 7).iter())
                    .map(|x| {
                        if scale == 1.0 {
                            *x
                        } else {
                            (x * scale).round()
                        }
                    })
                    .collect();
                let mut sorted = v.clone();
                sorted.sort_by(f64::total_cmp);
                let (lo, hi) = (sorted[(n - 1) / 2], sorted[n / 2]);
                assert_eq!(median_pair(&mut v.clone()), Some((lo, hi)));
                assert_eq!(median(&mut v.clone()), Some(f64::midpoint(lo, hi)));
                assert_eq!(lower_median(&mut v.clone()), Some(lo));
                assert_eq!(quantile_sorted(&sorted, 0.5), f64::midpoint(lo, hi));
            }
        }
    }

    #[test]
    fn median_edges() {
        assert_eq!(median(&mut []), None);
        assert_eq!(median(&mut [1.0, NAN, 2.0]), None);
        assert_eq!(lower_median(&mut [NAN]), None);
        assert_eq!(median(&mut [INF, 1.0, -INF]), Some(1.0));
        assert_eq!(median(&mut [INF, 1.0]), Some(INF));
        assert_eq!(lower_median(&mut [INF, 1.0]), Some(1.0));
        assert_eq!(median(&mut [f64::MAX, f64::MAX]), Some(f64::MAX));
        assert!(median(&mut [-INF, INF]).is_some_and(f64::is_nan));
    }

    #[test]
    fn quantile_edges() {
        assert!(quantile_sorted(&[], 0.5).is_nan());
        assert!(quantile_sorted(&[1.0, 2.0], NAN).is_nan());
        let v = [-INF, 0.0, 1.0, 3.0, INF];
        for (p, want) in [
            (-1.0, -INF),
            (0.0, -INF),
            (0.25, 0.0),
            (0.375, 0.5),
            (0.5, 1.0),
            (0.75, 3.0),
            (1.0, INF),
            (2.0, INF),
        ] {
            assert_eq!(quantile_sorted(&v, p), want, "{p}");
        }
        assert_eq!(quantile_sorted(&[4.0], 0.3), 4.0);
        assert_eq!(quantile_sorted(&[INF, INF], 0.3), INF);
    }

    /// `B B^T + I / 10` in row-major order.
    fn positive_definite(n: usize) -> Vec<f64> {
        let b = values(n * n, 11);
        let row = |i: usize| &b[i * n..(i + 1) * n];
        (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                dot(row(i), row(j)) + if i == j { 0.1 } else { 0.0 }
            })
            .collect()
    }

    fn pack(a: &[f64], n: usize) -> Vec<f64> {
        (0..n).flat_map(|i| a[i * n..=i * n + i].to_vec()).collect()
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn cholesky_reproduces_the_matrix_in_both_layouts() {
        for n in [0, 1, 2, 3, 7, 8, 9, 12, 17] {
            let a = positive_definite(n);
            let mut l = a.clone();
            // The strict upper triangle is not read.
            for i in 0..n {
                l[i * n + i + 1..(i + 1) * n].fill(NAN);
            }
            cholesky_in_place(&mut l, n).expect("positive definite");
            for i in 0..n {
                assert!(l[i * n + i] > 0.0);
                assert!(l[i * n + i + 1..(i + 1) * n].iter().all(|&x| x == 0.0));
                for j in 0..=i {
                    let (r, s) = (&l[i * n..=i * n + j], &l[j * n..=j * n + j]);
                    let product: f64 = r.iter().zip(s).map(|(x, y)| x * y).sum();
                    let size: f64 = r.iter().zip(s).map(|(x, y)| (x * y).abs()).sum();
                    let error = (product - a[i * n + j]).abs();
                    let bound = 2.0 * (n + 1) as f64 * f64::EPSILON * size;
                    assert!(
                        error <= bound,
                        "n {n} ({i}, {j}): {error:e} exceeds {bound:e}"
                    );
                }
            }
            let mut packed = pack(&a, n);
            cholesky_packed_in_place(&mut packed, n).expect("positive definite");
            assert_eq!(packed, pack(&l, n), "n {n}");
        }
    }

    #[test]
    fn cholesky_rejects_what_is_not_positive_definite() {
        for n in [1, 4, 9] {
            let spd = positive_definite(n);
            for bad in 0..n {
                for value in [-1.0, 0.0, NAN, INF, -INF] {
                    let mut a = spd.clone();
                    a[bad * n + bad] = value;
                    let mut packed = pack(&a, n);
                    let row = cholesky_in_place(&mut a, n).expect_err("bad pivot").0;
                    assert_eq!(row, bad, "n {n}: {value}");
                    let row = cholesky_packed_in_place(&mut packed, n)
                        .expect_err("bad pivot")
                        .0;
                    assert_eq!(row, bad, "n {n}: {value}");
                    if bad > 0 && !value.is_finite() {
                        let mut a = spd.clone();
                        a[bad * n] = value;
                        let row = cholesky_in_place(&mut a, n).expect_err("bad entry").0;
                        assert_eq!(row, bad, "n {n}: {value} below the diagonal");
                    }
                }
            }
        }
    }
}
