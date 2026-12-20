//! Integration tests for Layer 2c (`numenomics-gpu`):
//! - Device probing, ADR-0002 precision guards, IEEE-754 BF16 rounding, and batched working buffers
//! - Paper 02: Reversible Spatial-JIT Krylov–Magnus Mixed-Precision HMC
//! - Paper 11: Speculative Parallel-in-Time Exact HMC (bit-for-bit pathwise equivalence & telemetry)

use std::sync::Arc;

use numenomics_core::golden::{CorrelatedGaussian, StandardNormal, StudentT};
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics,
    EvalOutcome, ExecutionAffinity, LocalOracle, OracleDescriptor, OracleError, OracleKind,
};
use numenomics_core::plan::{DeviceProfile, ExecutionDevice, LowPrecision};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_gpu::device::{
    BatchedDeviceBuffer, Bf16Mode, BufferDtype, DeviceKernelTarget, GpuError, PrecisionPolicy,
    VULKAN_WORKGROUP_SIZE, VulkanDeviceLimits, bf16_bits_to_f64, f64_to_bf16_bits,
    probe_best_available_device, probe_device, round_f64_to_bf16_f64, validate_precision_contract,
    validate_vulkan_buffer_limits, validate_vulkan_launch_shape,
};
use numenomics_gpu::spatial_jit_km::{
    SpatialJitKmConfig, SpatialJitKmError, SpatialTier, anchor_log_density_ratio,
    run_spatial_jit_km, spatial_jit_km_step,
};
use numenomics_gpu::speculative_hmc::{
    SpeculativeHmcConfig, SpeculativeHmcError, run_sequential_surrogate_hmc, run_speculative_hmc,
    run_speculative_hmc_coupled,
};

// ============================================================================
// 1. Device Probing, ADR-0002 Precision Guards & IEEE-754 BF16 Rounding Tests
// ============================================================================

#[test]
fn webgpu_hard_rejects_fp64_and_mixed_fp64_verify() {
    let mut webgpu = probe_device(DeviceProfile::GpuWebGpu);
    assert!(!webgpu.capabilities.supports_fp64);
    assert!(!webgpu.capabilities.supports_native_bf16);
    assert!(webgpu.capabilities.supports_fp32);

    assert_eq!(
        validate_precision_contract(&webgpu, PrecisionPolicy::fp64()),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );
    assert_eq!(
        validate_precision_contract(&webgpu, PrecisionPolicy::mixed_bf16_native()),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );
    assert_eq!(
        validate_precision_contract(&webgpu, PrecisionPolicy::mixed_bf16_emulated()),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );
    assert_eq!(
        validate_precision_contract(&webgpu, PrecisionPolicy::mixed_fp32()),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );
    assert!(validate_precision_contract(&webgpu, PrecisionPolicy::fp32_approx()).is_ok());

    // Spoofing mutable capabilities flag cannot bypass WebGPU FP64 rejection.
    webgpu.capabilities.supports_fp64 = true;
    assert_eq!(
        validate_precision_contract(&webgpu, PrecisionPolicy::fp64()),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );

    // Working buffer also enforces precision guard on GpuWebGpu.
    assert_eq!(
        BatchedDeviceBuffer::new(ExecutionDevice::gpu_webgpu(), 8, 4, BufferDtype::Fp64),
        Err(GpuError::Fp64UnsupportedOnWebGpu)
    );
    assert!(
        BatchedDeviceBuffer::new(ExecutionDevice::gpu_webgpu(), 8, 4, BufferDtype::Fp32).is_ok()
    );
    assert_eq!(
        DeviceKernelTarget::WebGpuDraftOnly
            .execution_device()
            .profile,
        DeviceProfile::GpuWebGpu
    );
}

#[test]
fn vulkan_enforces_shader_f64_and_native_bf16_unbypassably() {
    // Vulkan without SHADER_F64 rejects FP64 & mixed verify (even if spoofed).
    let mut vk_no_f64 = ExecutionDevice::gpu_vulkan(false, false);
    assert!(!vk_no_f64.capabilities.supports_fp64);
    assert!(!vk_no_f64.capabilities.supports_native_bf16);
    assert_eq!(
        validate_precision_contract(&vk_no_f64, PrecisionPolicy::fp64()),
        Err(GpuError::Fp64UnsupportedOnVulkan)
    );
    assert_eq!(
        validate_precision_contract(&vk_no_f64, PrecisionPolicy::mixed_fp32()),
        Err(GpuError::Fp64UnsupportedOnVulkan)
    );
    assert!(validate_precision_contract(&vk_no_f64, PrecisionPolicy::fp32_approx()).is_ok());
    vk_no_f64.capabilities.supports_fp64 = true;
    assert_eq!(
        validate_precision_contract(&vk_no_f64, PrecisionPolicy::fp64()),
        Err(GpuError::Fp64UnsupportedOnVulkan)
    );

    // Vulkan with SHADER_F64 but without native BF16 accepts FP64 & software-emulated BF16,
    // and hard-rejects native BF16 (even if spoofed).
    let mut vk_f64 = ExecutionDevice::gpu_vulkan(true, false);
    assert!(vk_f64.capabilities.supports_fp64);
    assert!(!vk_f64.capabilities.supports_native_bf16);
    assert_eq!(
        validate_precision_contract(&vk_f64, PrecisionPolicy::mixed_bf16_native()),
        Err(GpuError::NativeBf16Unavailable {
            device: DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                supports_bf16: false,
            }
        })
    );
    assert!(validate_precision_contract(&vk_f64, PrecisionPolicy::mixed_bf16_emulated()).is_ok());
    assert!(validate_precision_contract(&vk_f64, PrecisionPolicy::mixed_fp32()).is_ok());
    assert!(validate_precision_contract(&vk_f64, PrecisionPolicy::fp64()).is_ok());
    vk_f64.capabilities.supports_native_bf16 = true;
    assert_eq!(
        validate_precision_contract(&vk_f64, PrecisionPolicy::mixed_bf16_native()),
        Err(GpuError::NativeBf16Unavailable {
            device: DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                supports_bf16: false,
            }
        })
    );

    // Vulkan with both SHADER_F64 and native BF16 accepts native BF16 and FP64.
    let vk_full = ExecutionDevice::gpu_vulkan(true, true);
    assert!(vk_full.capabilities.supports_fp64);
    assert!(vk_full.capabilities.supports_native_bf16);
    assert!(validate_precision_contract(&vk_full, PrecisionPolicy::mixed_bf16_native()).is_ok());
    assert!(validate_precision_contract(&vk_full, PrecisionPolicy::fp64()).is_ok());
    assert_eq!(
        DeviceKernelTarget::VulkanCompute {
            adapter_index: 0,
            supports_shader_f64: true,
            supports_bf16: false,
        }
        .execution_device()
        .profile,
        DeviceProfile::GpuVulkan {
            supports_shader_f64: true,
            supports_bf16: false,
        }
    );
}

#[test]
fn bf16_round_to_nearest_even_is_bit_exact() {
    // Exact representable values round-trip identically.
    for &x in &[0.0_f64, -0.0, 1.0, -1.0, 2.5, -0.125, 1024.0] {
        assert_eq!(round_f64_to_bf16_f64(x).to_bits(), x.to_bits());
    }

    // Halfway tie-to-even at 1.0: ULP of bf16 in [1, 2) is 2^-7, half-ULP is 2^-8.
    let ulp = 2.0_f64.powi(-7);
    let half_ulp = 2.0_f64.powi(-8);

    // 1.0 has even LSB (0): 1.0 + half_ulp ties to even -> 1.0.
    assert_eq!(
        round_f64_to_bf16_f64(1.0 + half_ulp).to_bits(),
        1.0_f64.to_bits()
    );
    // Strictly above half_ulp (even by 1 f64 ULP = 2^-52, avoiding f32 double-rounding!): rounds up to 1.0 + ulp.
    assert_eq!(
        round_f64_to_bf16_f64(1.0 + half_ulp + 2.0_f64.powi(-52)).to_bits(),
        (1.0 + ulp).to_bits()
    );
    // 1.0 + ulp has odd LSB (1): 1.0 + ulp + half_ulp ties to even -> 1.0 + 2 * ulp.
    assert_eq!(
        round_f64_to_bf16_f64(1.0 + ulp + half_ulp).to_bits(),
        (1.0 + 2.0 * ulp).to_bits()
    );

    // Subnormal boundary: smallest bf16 subnormal is 2^-133; half is 2^-134.
    let min_sub = 2.0_f64.powi(-133);
    let half_sub = 2.0_f64.powi(-134);
    assert_eq!(round_f64_to_bf16_f64(half_sub).to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        round_f64_to_bf16_f64(half_sub * (1.0 + 2.0_f64.powi(-52))).to_bits(),
        min_sub.to_bits()
    );

    // Overflow, infinity, NaN, and bit roundtrip.
    assert!(round_f64_to_bf16_f64(1e300).is_infinite());
    assert!(round_f64_to_bf16_f64(-1e300).is_infinite());
    assert!(round_f64_to_bf16_f64(f64::NAN).is_nan());
    assert_eq!(f64_to_bf16_bits(1.0), 0x3F80);
    assert_eq!(bf16_bits_to_f64(0x3F80).to_bits(), 1.0_f64.to_bits());

    // BatchedDeviceBuffer EmulatedBf16 matches round_f64_to_bf16_f64 bit-for-bit.
    let mut buf = BatchedDeviceBuffer::new(ExecutionDevice::cpu(), 2, 3, BufferDtype::EmulatedBf16)
        .expect("emulated bf16 buffer");
    let row = [1.0 + half_ulp, 1.0 + ulp + half_ulp, -core::f64::consts::PI];
    buf.write_row_f64(1, &row).expect("write row");
    let mut out = [0.0; 3];
    buf.read_row_f64(1, &mut out).expect("read row");
    for i in 0..3 {
        assert_eq!(out[i].to_bits(), round_f64_to_bf16_f64(row[i]).to_bits());
    }
}

// ============================================================================
// 2. Paper 02: Spatial-JIT Krylov–Magnus Mixed-Precision HMC Tests
// ============================================================================

#[test]
fn paper02_guard_boundary_involution_rejection() {
    // Use a 1D target with spatially varying curvature:
    // U(q) = 0.5 * q^2 + 0.5 * q^4  =>  H_U(q) = 1 + 6 * q^2.
    // At q = 1.0, curvature is 7.0 (> tau_1 = 3.0), so forward step skips Tier 1 and enters Tier 2.
    // With momentum pushing toward q = 0 (where curvature is 1.0 <= tau_1 = 3.0), the flipped
    // endpoint w = (q', -p') is admitted into Tier 1 (reverse_tier == Tier1FastMixed != Tier2MidFp64),
    // which MUST trigger immediate reverse-tier involution rejection!
    struct Quartic1D;
    struct Quartic1DEval;

    impl LocalOracle for Quartic1D {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: "Quartic1D".to_owned(),
                dim: 1,
                kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::HVP,
                grad_source: None,
                hessian_source: None,
                param_names: vec!["q".to_owned()],
            }
        }
    }
    impl DensityOracle for Quartic1D {
        type Evaluator<'a> = Quartic1DEval;
        fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
            Ok(Quartic1DEval)
        }
    }
    impl DensityEvaluator for Quartic1DEval {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            Ok(EvalOutcome::Finite(-0.5 * q * q - 0.5 * q * q * q * q))
        }
    }
    impl numenomics_core::oracle::GradEvaluator for Quartic1DEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            grad_out[0] = -(q + 2.0 * q * q * q);
            self.log_density(theta)
        }
    }
    impl numenomics_core::oracle::HvpEvaluator for Quartic1DEval {
        fn log_density_hvp(
            &mut self,
            theta: &[f64],
            v: &[f64],
            hvp_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            // d^2/dq^2 log_density = -(1 + 6 q^2)
            hvp_out[0] = -(1.0 + 6.0 * q * q) * v[0];
            self.log_density(theta)
        }
    }

    let oracle = Quartic1D;
    let mut eval = oracle.acquire_evaluator().expect("evaluator");
    let cfg = SpatialJitKmConfig {
        draft_precision: LowPrecision::Bf16,
        bf16_mode: Bf16Mode::SoftwareEmulation,
        h_fast: 0.05,
        n_fast: 1,
        h_mid: 0.15,
        n_mid: 4,
        tau_1: 3.0,
        tau_2: 50.0,
        delta_h_1: 1.0,
        delta_h_2: 5.0,
        ..SpatialJitKmConfig::default()
    };

    // Start at q = 0.8 (curvature = 1 + 6*0.64 = 4.84 > tau_1 = 3.0) with p = -1.5 moving into |q| < 0.5.
    let q = [0.8];
    let p = [-1.5];
    let s = [1.0];
    let mut sub = Substream::new(7, PhaseDomain::Production, 0, 0);
    let outcome = spatial_jit_km_step(&mut eval, &q, &p, &s, &cfg, &mut sub).expect("step");

    assert_eq!(outcome.forward_tier, SpatialTier::Tier2MidFp64);
    assert_eq!(outcome.reverse_tier, SpatialTier::Tier1FastMixed);
    assert!(!outcome.reverse_tier_matched);
    assert!(outcome.log_accept_ratio.is_infinite() && outcome.log_accept_ratio.is_sign_negative());
    assert!(!outcome.accepted);
    assert_eq!(outcome.q_next, q);
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn paper02_auxiliary_anchor_ratio_nonzero_and_stationarity_on_correlated_gaussian() {
    let target = CorrelatedGaussian::bivariate([1.0, -0.5], 0.7).expect("bivariate gaussian");
    let device = ExecutionDevice::cpu();

    // 1. Verify auxiliary-anchor proposal-density ratio is strictly non-zero in Tier 3.
    let tier3_cfg = SpatialJitKmConfig {
        tau_1: 0.0,
        tau_2: 0.0, // force Tier 3 Krylov-Magnus
        h_stiff: 0.2,
        n_stiff: 4,
        krylov_rank: 2,
        anchor_sigma: 0.8,
        ..SpatialJitKmConfig::default()
    };
    {
        let mut eval = target.acquire_evaluator().expect("eval");
        let mut sub = Substream::new(99, PhaseDomain::Production, 0, 0);
        let outcome = spatial_jit_km_step(
            &mut eval,
            &[1.0, -0.5],
            &[1.2, -0.7],
            &[1.0, 1.0],
            &tier3_cfg,
            &mut sub,
        )
        .expect("tier3 step");
        assert_eq!(outcome.forward_tier, SpatialTier::Tier3StiffKrylovMagnus);
        assert!(outcome.reverse_tier_matched);
        assert!(
            outcome.log_anchor_ratio.is_finite() && outcome.log_anchor_ratio.abs() > 1e-6,
            "expected non-zero auxiliary anchor ratio, got {}",
            outcome.log_anchor_ratio
        );
        // Direct helper sanity check.
        let r_direct = anchor_log_density_ratio(
            &[1.2, -0.6],
            &[1.0, -0.5],
            &[1.2, -0.7],
            &[1.4, -0.8],
            &[0.3, -0.2],
            &[1.0, 1.0],
            0.4,
            0.8,
        );
        assert!(r_direct.is_finite() && r_direct.abs() > 1e-6);
    }

    // 2. Precision guard rejection when running Spatial-JIT KM on Vulkan without native BF16.
    let vk_no_bf16 = ExecutionDevice::gpu_vulkan(true, false);
    let native_bf16_cfg = SpatialJitKmConfig {
        bf16_mode: Bf16Mode::NativeHardware,
        ..SpatialJitKmConfig::default()
    };
    let err = run_spatial_jit_km(&target, &vk_no_bf16, &native_bf16_cfg).unwrap_err();
    assert!(matches!(
        err,
        SpatialJitKmError::Gpu(GpuError::NativeBf16Unavailable {
            device: DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                supports_bf16: false,
            }
        })
    ));

    // 3. Exact-start stationarity & convergence on CorrelatedGaussian with bf16-force / fp64-state.
    // Exact draws from N([1.0, -0.5], [[1, 0.7], [0.7, 1]]):
    // x0 = 1.0 + z0, x1 = -0.5 + 0.7 * z0 + sqrt(1 - 0.49) * z1.
    let mut init_sub = Substream::new(2026, PhaseDomain::Pilot, 0, 0);
    let sqrt_cond = (1.0 - 0.7_f64 * 0.7).sqrt();
    let initial_positions: Vec<Vec<f64>> = (0..4)
        .map(|_| {
            let z0 = init_sub.normal_f64();
            let z1 = init_sub.normal_f64();
            vec![1.0 + z0, -0.5 + 0.7 * z0 + sqrt_cond * z1]
        })
        .collect();

    let cfg = SpatialJitKmConfig {
        n_chains: 4,
        n_warmup: 50,
        n_draws: 500,
        seed: 1234,
        draft_precision: LowPrecision::Bf16,
        bf16_mode: Bf16Mode::SoftwareEmulation,
        h_fast: 0.18,
        n_fast: 5,
        h_mid: 0.12,
        n_mid: 5,
        h_stiff: 0.18,
        n_stiff: 4,
        krylov_rank: 2,
        tau_1: 12.0,
        tau_2: 60.0,
        delta_h_1: 0.8,
        delta_h_2: 2.0,
        anchor_sigma: 0.8,
        ou_rho: 0.0,
        inv_mass_sqrt: None,
        strict_tier1_reverse_check: true,
        initial_positions: Some(initial_positions),
    };

    let output = run_spatial_jit_km(&target, &device, &cfg).expect("spatial jit km run");
    assert!(output.telemetry.tier1_steps > 0);
    assert!(output.telemetry.accepted_steps > 0);

    let ResultPayload::ChainDraws { data, diagnostics } = output.result.payload() else {
        panic!("expected ChainDraws payload");
    };

    // Check Rhat < 1.05 and healthy ESS (zero stuck chains).
    for (p, &rhat) in diagnostics.split_rank_rhat.iter().enumerate() {
        assert!(rhat < 1.05, "param {p} rhat={rhat} >= 1.05");
        assert!(
            diagnostics.ess_bulk[p] > 100.0,
            "param {p} ess_bulk={} too low",
            diagnostics.ess_bulk[p]
        );
    }

    // Check posterior mean and variance recovery.
    let n_total = (data.n_draws() * data.n_chains()) as f64;
    let mut means = [0.0; 2];
    for (p, mean_slot) in means.iter_mut().enumerate() {
        let mut sum = 0.0;
        for c in 0..data.n_chains() {
            for d in 0..data.n_draws() {
                sum += data.get(d, c, p).expect("draw");
            }
        }
        *mean_slot = sum / n_total;
    }
    let mut vars = [0.0; 2];
    for (p, var_slot) in vars.iter_mut().enumerate() {
        let mut sq = 0.0;
        for c in 0..data.n_chains() {
            for d in 0..data.n_draws() {
                let diff = data.get(d, c, p).expect("draw") - means[p];
                sq += diff * diff;
            }
        }
        *var_slot = sq / (n_total - 1.0);
    }

    assert!(
        (means[0] - 1.0).abs() < 0.15,
        "mean[0]={} far from 1.0",
        means[0]
    );
    assert!(
        (means[1] - (-0.5)).abs() < 0.15,
        "mean[1]={} far from -0.5",
        means[1]
    );
    assert!(
        (vars[0] - 1.0).abs() < 0.20,
        "var[0]={} far from 1.0",
        vars[0]
    );
    assert!(
        (vars[1] - 1.0).abs() < 0.20,
        "var[1]={} far from 1.0",
        vars[1]
    );
}

// ============================================================================
// 3. Paper 11: Speculative Parallel-in-Time Exact HMC Tests
// ============================================================================

/// Scalar-only batched target wrapper advertising ONLY `LOG_DENSITY | BATCH_LOG_DENSITY`
/// and intentionally NOT implementing `GradEvaluator` — proves Paper 11 needs zero exact gradients!
struct ScalarOnlyBatchOracle<O> {
    inner: O,
}

struct ScalarOnlyBatchEval<E> {
    inner: E,
}

impl<O: LocalOracle> LocalOracle for ScalarOnlyBatchOracle<O> {
    fn descriptor(&self) -> OracleDescriptor {
        let mut desc = self.inner.descriptor();
        desc.name = format!("ScalarOnly({})", desc.name);
        desc.capabilities = CapabilitySet::LOG_DENSITY | CapabilitySet::BATCH_LOG_DENSITY;
        desc.grad_source = None;
        desc.hessian_source = None;
        desc
    }
}

impl<O: DensityOracle> DensityOracle for ScalarOnlyBatchOracle<O> {
    type Evaluator<'a>
        = ScalarOnlyBatchEval<O::Evaluator<'a>>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ScalarOnlyBatchEval {
            inner: self.inner.acquire_evaluator()?,
        })
    }
}

impl<E: DensityEvaluator> DensityEvaluator for ScalarOnlyBatchEval<E> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        self.inner.log_density(theta)
    }
}

impl<E: DensityEvaluator> BatchLogDensityEvaluator for ScalarOnlyBatchEval<E> {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        let dim = self.inner.dim();
        if states_flat.len() != n_states * dim {
            return Err(OracleError::DimensionMismatch {
                expected: n_states * dim,
                actual: states_flat.len(),
            });
        }
        if lps_out.len() != n_states {
            return Err(OracleError::DimensionMismatch {
                expected: n_states,
                actual: lps_out.len(),
            });
        }
        for i in 0..n_states {
            let row = &states_flat[i * dim..(i + 1) * dim];
            lps_out[i] = self.inner.log_density(row)?;
        }
        Ok(())
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn paper11_bit_for_bit_pathwise_equivalence_correlated_gaussian_and_student_t6() {
    let device = ExecutionDevice::cpu();

    // --- Target 1: CorrelatedGaussian wrapped as scalar-only (NO GradEvaluator!) ---
    let gauss = ScalarOnlyBatchOracle {
        inner: CorrelatedGaussian::bivariate([1.0, -0.5], 0.75).expect("bivariate"),
    };
    assert!(
        !gauss
            .descriptor()
            .capabilities
            .contains(CapabilitySet::GRAD)
    );
    assert!(
        gauss
            .descriptor()
            .capabilities
            .contains(CapabilitySet::LOG_DENSITY | CapabilitySet::BATCH_LOG_DENSITY)
    );

    // Intentionally imperfect surrogate gradient (wrong mean & ignores correlation) -> guarantees frequent disagreements!
    let imperfect_gauss_grad = |q: &[f64], grad_out: &mut [f64]| {
        grad_out[0] = -0.55 * q[0];
        grad_out[1] = -0.55 * q[1];
    };
    let imperfect_gauss_lp = |q: &[f64]| -> f64 { -0.275 * (q[0] * q[0] + q[1] * q[1]) };

    let cfg = SpeculativeHmcConfig {
        n_chains: 3,
        n_warmup: 30,
        n_draws: 120,
        lookahead_k: 8,
        step_size: 0.25,
        n_leapfrog: 5,
        seed: 202_611,
        mass_diag: None,
        initial_positions: None,
    };

    let spec = run_speculative_hmc(&gauss, &device, &cfg, imperfect_gauss_grad)
        .expect("speculative hmc on gaussian");
    let seq = run_sequential_surrogate_hmc(&gauss, &device, &cfg, imperfect_gauss_grad)
        .expect("sequential surrogate hmc on gaussian");
    let coupled = run_speculative_hmc_coupled(
        &gauss,
        &device,
        &cfg,
        imperfect_gauss_grad,
        imperfect_gauss_lp,
    )
    .expect("coupled speculative hmc on gaussian");

    // Must have real disagreements so prefix invalidation & re-drafting are exercised!
    assert!(
        spec.telemetry.total_disagreements > 5,
        "expected frequent disagreements, got {}",
        spec.telemetry.total_disagreements
    );
    assert!(coupled.telemetry.total_disagreements > 0);
    assert!(spec.telemetry.n_batches < seq.telemetry.n_batches);

    // Verify Paper 11 prefix-survival telemetry.
    assert_eq!(spec.telemetry.prefix_survival.planned_steps_per_unit, 8);
    assert!((spec.telemetry.prefix_survival.prefix_survival[0] - 1.0).abs() < 1e-12);
    assert!(
        spec.telemetry.prefix_survival.mean_prefix_survival > 0.0
            && spec.telemetry.prefix_survival.mean_prefix_survival <= 1.0
    );

    // Assert 100% BIT-FOR-BIT pathwise equivalence on every single committed draw!
    let (
        ResultPayload::ChainDraws {
            data: spec_data, ..
        },
        ResultPayload::ChainDraws { data: seq_data, .. },
        ResultPayload::ChainDraws {
            data: coupled_data, ..
        },
    ) = (
        spec.result.payload(),
        seq.result.payload(),
        coupled.result.payload(),
    )
    else {
        panic!("expected ChainDraws payloads");
    };

    assert_eq!(
        spec_data.draws_unconstrained().len(),
        seq_data.draws_unconstrained().len()
    );
    for (idx, (&a, &b)) in spec_data
        .draws_unconstrained()
        .iter()
        .zip(seq_data.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "CorrelatedGaussian draw mismatch at flat index {idx}: spec={a} vs seq={b}"
        );
    }
    for (idx, (&a, &b)) in coupled_data
        .draws_unconstrained()
        .iter()
        .zip(seq_data.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "CorrelatedGaussian coupled draw mismatch at flat index {idx}: coupled={a} vs seq={b}"
        );
    }

    // --- Target 2: StudentT(df=6) wrapped as scalar-only (NO GradEvaluator!) ---
    let student_t6 = ScalarOnlyBatchOracle {
        inner: StudentT::new(3, 6.0).expect("student t6"),
    };
    let imperfect_t_grad = |q: &[f64], grad_out: &mut [f64]| {
        // Imperfect quadratic surrogate ignoring heavy Student-t tails.
        for (g, &x) in grad_out.iter_mut().zip(q.iter()) {
            *g = -0.85 * x;
        }
    };

    let spec_t = run_speculative_hmc(&student_t6, &device, &cfg, imperfect_t_grad)
        .expect("speculative hmc on student-t6");
    let seq_t = run_sequential_surrogate_hmc(&student_t6, &device, &cfg, imperfect_t_grad)
        .expect("sequential surrogate hmc on student-t6");

    assert!(
        spec_t.telemetry.total_disagreements > 5,
        "expected disagreements on StudentT(6), got {}",
        spec_t.telemetry.total_disagreements
    );

    let (
        ResultPayload::ChainDraws {
            data: spec_t_data, ..
        },
        ResultPayload::ChainDraws {
            data: seq_t_data, ..
        },
    ) = (spec_t.result.payload(), seq_t.result.payload())
    else {
        panic!("expected ChainDraws payloads");
    };

    for (idx, (&a, &b)) in spec_t_data
        .draws_unconstrained()
        .iter()
        .zip(seq_t_data.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "StudentT(6) draw mismatch at flat index {idx}: spec={a} vs seq={b}"
        );
    }
}

#[test]
fn paper11_rejects_webgpu_and_non_f64_vulkan_for_exact_fp64_verification() {
    let target = StandardNormal::new(2);
    let webgpu = ExecutionDevice::gpu_webgpu();
    let cfg = SpeculativeHmcConfig::default();
    let err = run_speculative_hmc(&target, &webgpu, &cfg, |q, g| {
        for (dst, &x) in g.iter_mut().zip(q.iter()) {
            *dst = -x;
        }
    })
    .unwrap_err();
    assert!(matches!(
        err,
        SpeculativeHmcError::Gpu(GpuError::Fp64UnsupportedOnWebGpu)
    ));

    let vk_no_f64 = ExecutionDevice::gpu_vulkan(false, false);
    let err_vk = run_speculative_hmc(&target, &vk_no_f64, &cfg, |q, g| {
        for (dst, &x) in g.iter_mut().zip(q.iter()) {
            *dst = -x;
        }
    })
    .unwrap_err();
    assert!(matches!(
        err_vk,
        SpeculativeHmcError::Gpu(GpuError::Fp64UnsupportedOnVulkan)
    ));
}

// ============================================================================
// 4. Phase 2 Review P0 & P1 Regression Tests
// ============================================================================

/// Uniform target on `[0, 1]` shifted by a constant `log_shift` inside support.
struct ShiftedUniform01 {
    log_shift: f64,
}

struct ShiftedUniform01Eval {
    log_shift: f64,
}

impl LocalOracle for ShiftedUniform01 {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "ShiftedUniform01".to_owned(),
            dim: 1,
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::BATCH_LOG_DENSITY,
            grad_source: None,
            hessian_source: None,
            param_names: vec!["x".to_owned()],
        }
    }
}

impl DensityOracle for ShiftedUniform01 {
    type Evaluator<'a> = ShiftedUniform01Eval;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ShiftedUniform01Eval {
            log_shift: self.log_shift,
        })
    }
}

impl DensityEvaluator for ShiftedUniform01Eval {
    fn dim(&self) -> usize {
        1
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let x = theta[0];
        if (0.0..=1.0).contains(&x) {
            Ok(EvalOutcome::Finite(self.log_shift))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl BatchLogDensityEvaluator for ShiftedUniform01Eval {
    fn log_density_batch(
        &mut self,
        states_flat: &[f64],
        n_states: usize,
        lps_out: &mut [EvalOutcome<f64>],
    ) -> Result<(), OracleError> {
        for i in 0..n_states {
            lps_out[i] = self.log_density(&states_flat[i..=i])?;
        }
        Ok(())
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn paper11_constant_log_density_shift_preserves_stationary_mean() {
    // Astra P0 regression test: Uniform([0, 1]) with frozen surrogate force 4.0,
    // shifting target log-density from 0 to -2^60 MUST produce identical stationary law
    // (and identical draws) rather than rounding away the kinetic correction.
    let device = ExecutionDevice::cpu();
    let cfg = SpeculativeHmcConfig {
        n_chains: 1,
        n_warmup: 200,
        n_draws: 20_000,
        lookahead_k: 4,
        step_size: 0.15,
        n_leapfrog: 3,
        seed: 202_600,
        mass_diag: None,
        initial_positions: Some(vec![vec![0.5]]),
    };
    let surr_grad = |_q: &[f64], g: &mut [f64]| {
        g[0] = 4.0;
    };

    let unshifted = ShiftedUniform01 { log_shift: 0.0 };
    let shifted = ShiftedUniform01 {
        log_shift: -(2.0_f64.powi(60)),
    };

    let spec_0 = run_speculative_hmc(&unshifted, &device, &cfg, surr_grad).expect("spec 0");
    let spec_s = run_speculative_hmc(&shifted, &device, &cfg, surr_grad).expect("spec shifted");
    let seq_s =
        run_sequential_surrogate_hmc(&shifted, &device, &cfg, surr_grad).expect("seq shifted");

    let (
        ResultPayload::ChainDraws { data: d0, .. },
        ResultPayload::ChainDraws { data: ds, .. },
        ResultPayload::ChainDraws { data: dseq, .. },
    ) = (
        spec_0.result.payload(),
        spec_s.result.payload(),
        seq_s.result.payload(),
    )
    else {
        panic!("expected ChainDraws");
    };

    for (idx, (&a, &b)) in d0
        .draws_unconstrained()
        .iter()
        .zip(ds.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "shifted draw diverged from unshifted at index {idx}: {a} vs {b}"
        );
    }
    for (idx, (&a, &b)) in ds
        .draws_unconstrained()
        .iter()
        .zip(dseq.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "speculative shifted draw diverged from sequential at index {idx}: {a} vs {b}"
        );
    }

    let mean: f64 = ds.draws_unconstrained().iter().sum::<f64>() / (cfg.n_draws as f64);
    assert!(
        (mean - 0.5).abs() < 0.03,
        "shifted uniform stationary mean={mean} drifted far from 0.5"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn paper11_unreachable_suffix_error_does_not_abort_valid_run() {
    // Oracle that fails the batch call when `n_states > 1` (simulating an unreachable
    // speculative suffix row hitting a numerical/domain error), while succeeding on
    // every reachable single-row evaluation.
    struct SuffixFailingBatchOracle {
        batch_calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    struct SuffixFailingBatchEval {
        batch_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl LocalOracle for SuffixFailingBatchOracle {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: "SuffixFailingBatch".to_owned(),
                dim: 1,
                kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::BATCH_LOG_DENSITY,
                grad_source: None,
                hessian_source: None,
                param_names: vec!["x".to_owned()],
            }
        }
    }
    impl DensityOracle for SuffixFailingBatchOracle {
        type Evaluator<'a> = SuffixFailingBatchEval;
        fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
            Ok(SuffixFailingBatchEval {
                batch_calls: Arc::clone(&self.batch_calls),
            })
        }
    }
    impl DensityEvaluator for SuffixFailingBatchEval {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let x = theta[0];
            if (-1.0..=1.0).contains(&x) {
                Ok(EvalOutcome::Finite(-0.5 * x * x))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }
    impl BatchLogDensityEvaluator for SuffixFailingBatchEval {
        fn log_density_batch(
            &mut self,
            states_flat: &[f64],
            n_states: usize,
            lps_out: &mut [EvalOutcome<f64>],
        ) -> Result<(), OracleError> {
            self.batch_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // Simulate a speculative suffix row past row 0 triggering a hard oracle error.
            if n_states > 1 && states_flat[1..n_states].iter().any(|&x| x.abs() > 1.0) {
                return Err(OracleError::DomainError {
                    message: "unreachable suffix domain error".to_owned(),
                });
            }
            for i in 0..n_states {
                lps_out[i] = self.log_density(&states_flat[i..=i])?;
            }
            Ok(())
        }
    }

    let batch_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let oracle = SuffixFailingBatchOracle {
        batch_calls: Arc::clone(&batch_calls),
    };
    let device = ExecutionDevice::cpu();
    let cfg = SpeculativeHmcConfig {
        n_chains: 2,
        n_warmup: 5,
        n_draws: 30,
        lookahead_k: 6,
        step_size: 0.4,
        n_leapfrog: 4,
        seed: 77,
        mass_diag: None,
        initial_positions: Some(vec![vec![0.0], vec![0.2]]),
    };
    let surr_grad = |_q: &[f64], g: &mut [f64]| {
        // Strong drift guarantees suffix rows quickly leave [-1, 1].
        g[0] = 3.5;
    };

    let spec = run_speculative_hmc(&oracle, &device, &cfg, surr_grad)
        .expect("unreachable suffix error must not abort speculative run");
    let spec_batch_calls = batch_calls.load(std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        spec.telemetry.n_batches, spec_batch_calls,
        "n_batches must count both the failed batch call and every singleton fallback call"
    );
    assert!(
        spec.telemetry.n_batches > spec.telemetry.total_committed_steps,
        "expected fallback singleton calls to push n_batches ({}) above committed steps ({})",
        spec.telemetry.n_batches,
        spec.telemetry.total_committed_steps
    );
    let expected_mean =
        f64::from(u32::try_from(spec.telemetry.total_committed_steps).expect("fits u32"))
            / f64::from(u32::try_from(spec.telemetry.n_batches).expect("fits u32"));
    assert!((spec.telemetry.mean_committed_per_batch - expected_mean).abs() < 1e-12);
    let seq =
        run_sequential_surrogate_hmc(&oracle, &device, &cfg, surr_grad).expect("sequential run");

    let (
        ResultPayload::ChainDraws { data: spec_d, .. },
        ResultPayload::ChainDraws { data: seq_d, .. },
    ) = (spec.result.payload(), seq.result.payload())
    else {
        panic!("expected ChainDraws");
    };
    for (i, (&a, &b)) in spec_d
        .draws_unconstrained()
        .iter()
        .zip(seq_d.draws_unconstrained().iter())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "mismatch at {i}");
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn paper11_telemetry_short_window_allocation_and_divergence_tracking() {
    let target = StandardNormal::new(1);
    let device = ExecutionDevice::cpu();
    let exact_grad = |q: &[f64], g: &mut [f64]| {
        g[0] = -q[0];
    };

    // 1. Short 1-draw run with huge lookahead_k must truncate BEFORE allocation and NOT fabricate.
    let huge_k_cfg = SpeculativeHmcConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: 1,
        lookahead_k: 1_000_000_000,
        step_size: 0.05,
        n_leapfrog: 2,
        seed: 1,
        mass_diag: None,
        initial_positions: Some(vec![vec![0.0]]),
    };
    let out_short = run_speculative_hmc(&target, &device, &huge_k_cfg, exact_grad)
        .expect("short run with huge lookahead_k must not over-allocate");
    assert_eq!(
        out_short.telemetry.prefix_survival.planned_steps_per_unit,
        1
    );
    assert_eq!(out_short.telemetry.prefix_survival.n_units, 1);

    // 2. Short terminal batch scored against its actual window (not full K=8).
    let terminal_cfg = SpeculativeHmcConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: 10,
        lookahead_k: 8,
        step_size: 0.001, // tiny step -> ~100% acceptance, 0 disagreements
        n_leapfrog: 1,
        seed: 2,
        mass_diag: None,
        initial_positions: Some(vec![vec![0.0]]),
    };
    let out_term = run_speculative_hmc(&target, &device, &terminal_cfg, exact_grad)
        .expect("terminal batch run");
    assert_eq!(out_term.telemetry.total_disagreements, 0);
    assert!(
        (out_term.telemetry.prefix_survival.full_completion_rate - 1.0).abs() < 1e-12,
        "short terminal batch should not be penalized against full K: got {}",
        out_term.telemetry.prefix_survival.full_completion_rate
    );
    assert!(
        (out_term.telemetry.prefix_survival.mean_prefix_survival - 1.0).abs() < 1e-12,
        "expected mean_prefix_survival=1.0, got {}",
        out_term.telemetry.prefix_survival.mean_prefix_survival
    );

    // 3. Single batch spanning warmup + all production draws must NOT fabricate a 1-step obs.
    let straddle_cfg = SpeculativeHmcConfig {
        n_chains: 1,
        n_warmup: 5,
        n_draws: 2,
        lookahead_k: 8,
        step_size: 0.001,
        n_leapfrog: 1,
        seed: 3,
        mass_diag: None,
        initial_positions: Some(vec![vec![0.0]]),
    };
    let out_straddle = run_speculative_hmc(&target, &device, &straddle_cfg, exact_grad)
        .expect("straddle batch run");
    assert_eq!(
        out_straddle
            .telemetry
            .prefix_survival
            .planned_steps_per_unit,
        2
    );
    assert_eq!(out_straddle.telemetry.prefix_survival.n_units, 1);

    // 4. Divergence tracking: unstable huge step triggers |delta_h| > 1000 -> n_divergent > 0.
    let div_cfg = SpeculativeHmcConfig {
        n_chains: 1,
        n_warmup: 0,
        n_draws: 20,
        lookahead_k: 4,
        step_size: 50.0,
        n_leapfrog: 6,
        seed: 9,
        mass_diag: None,
        initial_positions: Some(vec![vec![1.0]]),
    };
    let out_div_spec =
        run_speculative_hmc(&target, &device, &div_cfg, exact_grad).expect("div spec");
    let out_div_seq =
        run_sequential_surrogate_hmc(&target, &device, &div_cfg, exact_grad).expect("div seq");
    let (
        ResultPayload::ChainDraws {
            diagnostics: spec_diag,
            ..
        },
        ResultPayload::ChainDraws {
            diagnostics: seq_diag,
            ..
        },
    ) = (out_div_spec.result.payload(), out_div_seq.result.payload())
    else {
        panic!("expected ChainDraws");
    };
    assert!(
        spec_diag.n_divergent > 0,
        "expected divergent transitions to be tracked, got 0"
    );
    assert_eq!(spec_diag.n_divergent, seq_diag.n_divergent);
}

#[test]
fn paper02_tier2_reverse_escalation_to_tier3_is_rejected() {
    // Astra P0 exact counterexample:
    // StandardNormal(1), q=0.1, p=0.3, h_mid=0.5, n_mid=4, tau_1=0, tau_2=2,
    // delta_h_2=0.0014184486865996826.
    // Forward step is admitted to Tier 2, but reverse check on (q', -p') exceeds delta_h_2
    // and escalates to Tier 3 -> MUST be strictly rejected!
    let target = StandardNormal::new(1);
    let mut eval = target.acquire_evaluator().expect("eval");
    let cfg = SpatialJitKmConfig {
        h_mid: 0.5,
        n_mid: 4,
        tau_1: 0.0,
        tau_2: 2.0,
        delta_h_2: 0.001_418_448_686_599_682_6,
        ..SpatialJitKmConfig::default()
    };
    let q = [0.1];
    let p = [0.3];
    let s = [1.0];
    let mut sub = Substream::new(123, PhaseDomain::Production, 0, 0);
    let outcome = spatial_jit_km_step(&mut eval, &q, &p, &s, &cfg, &mut sub).expect("step");

    assert_eq!(outcome.forward_tier, SpatialTier::Tier2MidFp64);
    assert_eq!(outcome.reverse_tier, SpatialTier::Tier3StiffKrylovMagnus);
    assert!(!outcome.reverse_tier_matched);
    assert!(!outcome.accepted);
    assert!(outcome.log_accept_ratio.is_infinite() && outcome.log_accept_ratio.is_sign_negative());
    assert_eq!(outcome.q_next, q);
}

#[test]
#[allow(clippy::too_many_lines)]
fn paper02_initial_state_validation_slice_checks_and_honest_bf16_provenance() {
    // 1. Outside-support initial position must return an explicit error before recording draws.
    struct BoundedNormal;
    struct BoundedNormalEval;

    impl LocalOracle for BoundedNormal {
        fn descriptor(&self) -> OracleDescriptor {
            OracleDescriptor {
                name: "BoundedNormal".to_owned(),
                dim: 1,
                kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
                affinity: ExecutionAffinity::ConcurrentWorkers,
                capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD | CapabilitySet::HVP,
                grad_source: None,
                hessian_source: None,
                param_names: vec!["q".to_owned()],
            }
        }
    }
    impl DensityOracle for BoundedNormal {
        type Evaluator<'a> = BoundedNormalEval;
        fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
            Ok(BoundedNormalEval)
        }
    }
    impl DensityEvaluator for BoundedNormalEval {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            if q.abs() <= 1.0 {
                Ok(EvalOutcome::Finite(-0.5 * q * q))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }
    impl numenomics_core::oracle::GradEvaluator for BoundedNormalEval {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            if q.abs() <= 1.0 {
                grad_out[0] = -q;
                Ok(EvalOutcome::Finite(-0.5 * q * q))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }
    impl numenomics_core::oracle::HvpEvaluator for BoundedNormalEval {
        fn log_density_hvp(
            &mut self,
            theta: &[f64],
            v: &[f64],
            hvp_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let q = theta[0];
            if q.abs() <= 1.0 {
                hvp_out[0] = -v[0];
                Ok(EvalOutcome::Finite(-0.5 * q * q))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }

    let device = ExecutionDevice::cpu();
    let bad_init_cfg = SpatialJitKmConfig {
        n_chains: 1,
        n_warmup: 2,
        n_draws: 5,
        initial_positions: Some(vec![vec![5.0]]), // outside [-1, 1]
        ..SpatialJitKmConfig::default()
    };
    let err = run_spatial_jit_km(&BoundedNormal, &device, &bad_init_cfg).unwrap_err();
    assert!(matches!(
        err,
        SpatialJitKmError::InitialStateOutsideSupport { chain_id: 0 }
    ));

    // 2. Public step entry point must reject mismatched `p.len()` / `s.len()` instead of panicking.
    let target = StandardNormal::new(2);
    let mut eval = target.acquire_evaluator().expect("eval");
    let cfg = SpatialJitKmConfig::default();
    let mut sub = Substream::new(1, PhaseDomain::Production, 0, 0);
    assert!(matches!(
        spatial_jit_km_step(&mut eval, &[0.0, 0.0], &[0.0], &[1.0, 1.0], &cfg, &mut sub),
        Err(OracleError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        spatial_jit_km_step(&mut eval, &[0.0, 0.0], &[0.0, 0.0], &[1.0], &cfg, &mut sub),
        Err(OracleError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));

    // 3. Honest BF16 provenance: even when requested with `NativeHardware` on a BF16-capable
    // Vulkan device, `spatial_jit_km.rs` uses the software rounding helper and MUST record `SoftwareEmulation`.
    let vk_full = ExecutionDevice::gpu_vulkan(true, true);
    let native_cfg = SpatialJitKmConfig {
        n_chains: 1,
        n_warmup: 2,
        n_draws: 5,
        draft_precision: LowPrecision::Bf16,
        bf16_mode: Bf16Mode::NativeHardware,
        ..SpatialJitKmConfig::default()
    };
    let out = run_spatial_jit_km(&target, &vk_full, &native_cfg).expect("vulkan full run");
    let notes = out.result.provenance().notes.join(" ");
    assert!(
        notes.contains("bf16_mode=SoftwareEmulation"),
        "expected honest SoftwareEmulation provenance, got: {notes}"
    );
    assert!(
        !notes.contains("NativeHardware"),
        "must not falsely stamp NativeHardware when rounding in software: {notes}"
    );
}

#[test]
fn vulkan_checked_launch_dims_and_buffer_limits() {
    // Checked Vulkan launch shape conversions (u32 bounds + 64-bit product > i32::MAX).
    assert_eq!(
        validate_vulkan_launch_shape(0, 4, 0),
        Err(GpuError::ZeroSizedBuffer {
            batch_size: 0,
            dim: 4
        })
    );
    assert!(matches!(
        validate_vulkan_launch_shape((u32::MAX as usize) + 1, 1, (u32::MAX as usize) + 1),
        Err(GpuError::LaunchDimensionOverflow { .. })
    ));
    assert!(matches!(
        validate_vulkan_launch_shape(1, (u32::MAX as usize) + 1, (u32::MAX as usize) + 1),
        Err(GpuError::LaunchDimensionOverflow { .. })
    ));
    // Product 100_000 * 30_000 = 3_000_000_000 exceeds signed i32::MAX (2_147_483_647)
    // but fits cleanly in u64 offsets with both dims <= u32::MAX.
    assert_eq!(
        validate_vulkan_launch_shape(100_000, 30_000, 3_000_000_000),
        Ok((100_000, 30_000, 3_000_000_000_u64))
    );
    assert_eq!(
        validate_vulkan_launch_shape(10, 4, 39),
        Err(GpuError::ShapeMismatch {
            expected: 40,
            actual: 39
        })
    );

    // Checked Vulkan buffer, storage binding, and workgroup limits.
    let default_limits = VulkanDeviceLimits::wgpu_default();
    // 262_144 * 64 * 8 = 134_217_728 == 128 MiB (exact max_storage_buffer_binding_size boundary)
    assert_eq!(
        validate_vulkan_buffer_limits(262_144, 64, 8, default_limits),
        Ok((134_217_728, 2_097_152, 4_096))
    );
    // Astra/Sol's 262_144 * 65 FP64 case: 136_314_880 bytes > 128 MiB max_storage_buffer_binding_size
    // (even though <= 256 MiB max_buffer_size) must return InvalidLaunchShape instead of panicking.
    let binding_err = validate_vulkan_buffer_limits(262_144, 65, 8, default_limits).unwrap_err();
    assert!(
        matches!(binding_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_storage_buffer_binding_size")),
        "expected storage binding limit error, got: {binding_err:?}"
    );
    // Input exceeding max_buffer_size (256 MiB).
    let buf_err = validate_vulkan_buffer_limits(262_144, 129, 8, default_limits).unwrap_err();
    assert!(
        matches!(buf_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_buffer_size")),
        "expected max_buffer_size error, got: {buf_err:?}"
    );
    // Workgroup count exceeding max_compute_workgroups_per_dimension (65_535 * 64 + 1).
    let max_batch = 65_535 * VULKAN_WORKGROUP_SIZE;
    assert!(validate_vulkan_buffer_limits(max_batch, 1, 4, default_limits).is_ok());
    let wg_err = validate_vulkan_buffer_limits(max_batch + 1, 1, 4, default_limits).unwrap_err();
    assert!(
        matches!(wg_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_compute_workgroups_per_dimension")),
        "expected workgroup limit error, got: {wg_err:?}"
    );
    // Output buffer exceeding tight output limits.
    let tight_limits = VulkanDeviceLimits {
        max_buffer_size: 1024,
        max_storage_buffer_binding_size: 512,
        max_compute_workgroups_per_dimension: 65_535,
    };
    let out_err = validate_vulkan_buffer_limits(65, 1, 8, tight_limits).unwrap_err();
    assert!(matches!(out_err, GpuError::InvalidLaunchShape(_)));

    // `probe_best_available_device` never panics and always supports default FP64 execution
    // (returns either a SHADER_F64-capable Vulkan device or CPU fallback).
    let best = probe_best_available_device();
    assert!(matches!(
        best.profile,
        DeviceProfile::Cpu
            | DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                ..
            }
    ));
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_default_adapter_selection_prefers_hardware_shader_f64() {
    use numenomics_gpu::device::vulkan::{VulkanAdapterInfo, select_default_vulkan_adapter};

    let make = |idx: usize, device_type: &str, f64_ok: bool| VulkanAdapterInfo {
        adapter_index: idx,
        name: format!("adapter-{idx}-{device_type}"),
        vendor: 0x1002,
        device_id: u32::try_from(idx).unwrap_or(0),
        device_type: device_type.to_owned(),
        driver: "test".to_owned(),
        driver_info: "1.0".to_owned(),
        supports_shader_f64: f64_ok,
        supports_bf16: false,
    };

    // Prefers discrete GPU over software CPU when both support SHADER_F64.
    let adapters = vec![make(0, "Cpu", true), make(1, "DiscreteGpu", true)];
    assert_eq!(
        select_default_vulkan_adapter(&adapters).map(|a| a.adapter_index),
        Some(1)
    );

    // Prefers discrete GPU over integrated GPU when both support SHADER_F64.
    let adapters = vec![make(0, "IntegratedGpu", true), make(1, "DiscreteGpu", true)];
    assert_eq!(
        select_default_vulkan_adapter(&adapters).map(|a| a.adapter_index),
        Some(1)
    );

    // Falls back to software CPU adapter if it is the only one supporting SHADER_F64.
    let adapters = vec![make(0, "DiscreteGpu", false), make(1, "Cpu", true)];
    assert_eq!(
        select_default_vulkan_adapter(&adapters).map(|a| a.adapter_index),
        Some(1)
    );

    // Returns None when NO adapter supports SHADER_F64 (so `probe_vulkan_device()` falls back to CPU).
    let adapters = vec![
        make(0, "DiscreteGpu", false),
        make(1, "IntegratedGpu", false),
    ];
    assert_eq!(select_default_vulkan_adapter(&adapters), None);
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_adapter_probing_and_compute_pipeline_roundtrip() {
    use numenomics_gpu::device::vulkan::{
        enumerate_vulkan_adapters, launch_batched_gaussian_logp_f32,
        launch_batched_gaussian_logp_f64, probe_vulkan_adapter, probe_vulkan_adapter_by_index,
        probe_vulkan_device,
    };

    let adapters = enumerate_vulkan_adapters().expect("vulkan adapter enumeration must not fail");
    println!(
        "enumerated Vulkan adapters ({}): {adapters:?}",
        adapters.len()
    );
    if adapters.is_empty() {
        // Headless CI without a Vulkan ICD must return a clean VulkanUnavailable error,
        // and `probe_vulkan_device()` must fall back cleanly to CPU.
        assert_eq!(probe_vulkan_device(), ExecutionDevice::cpu());
        let err = probe_vulkan_adapter().unwrap_err();
        assert!(matches!(err, GpuError::VulkanUnavailable { .. }));
        let err_idx = probe_vulkan_adapter_by_index(0).unwrap_err();
        assert!(matches!(err_idx, GpuError::VulkanUnavailable { .. }));
        let err_f32 = launch_batched_gaussian_logp_f32(0, &[0.0, 1.0], 1, 2).unwrap_err();
        assert!(matches!(err_f32, GpuError::VulkanUnavailable { .. }));
        return;
    }

    let info = probe_vulkan_adapter_by_index(0).expect("adapter 0");
    assert_eq!(info.adapter_index, 0);
    let default_dev = probe_vulkan_device();
    assert!(matches!(
        default_dev.profile,
        DeviceProfile::Cpu
            | DeviceProfile::GpuVulkan {
                supports_shader_f64: true,
                ..
            }
    ));

    // Verify f32 batched Gaussian log-density kernel against analytical values.
    let states_f32 = [0.0_f32, 0.0, 1.0, -2.0, 0.5, 0.5];
    let out_f32 =
        launch_batched_gaussian_logp_f32(0, &states_f32, 3, 2).expect("vulkan f32 compute");
    println!("vulkan f32 gaussian_logp output: {out_f32:?}");
    assert_eq!(out_f32.len(), 3);
    let half_ln_2pi = 0.5_f64 * (2.0 * core::f64::consts::PI).ln();
    for (i, row) in states_f32.as_chunks::<2>().0.iter().enumerate() {
        let sq = f64::from(row[0]) * f64::from(row[0]) + f64::from(row[1]) * f64::from(row[1]);
        let expected = -2.0 * half_ln_2pi - 0.5 * sq;
        assert!(
            (f64::from(out_f32[i]) - expected).abs() < 1e-5,
            "f32 row {i}: got {}, expected {expected}",
            out_f32[i]
        );
    }

    // Verify f64 path: either executes accurately with SHADER_F64 or hard-rejects cleanly.
    let states_f64 = [0.0_f64, 0.0, 1.0, -2.0, 0.5, 0.5];
    if info.supports_shader_f64 {
        let out_f64 =
            launch_batched_gaussian_logp_f64(0, &states_f64, 3, 2).expect("vulkan f64 compute");
        println!("vulkan f64 gaussian_logp output: {out_f64:?}");
        assert_eq!(out_f64.len(), 3);
        for (i, row) in states_f64.as_chunks::<2>().0.iter().enumerate() {
            let sq = row[0] * row[0] + row[1] * row[1];
            let expected = -2.0 * half_ln_2pi - 0.5 * sq;
            assert!(
                (out_f64[i] - expected).abs() < 1e-12,
                "f64 row {i}: got {}, expected {expected}",
                out_f64[i]
            );
        }
    } else {
        let err = launch_batched_gaussian_logp_f64(0, &states_f64, 3, 2).unwrap_err();
        assert_eq!(err, GpuError::Fp64UnsupportedOnVulkan);
    }
}

// ============================================================================
// 5. Vulkan Probe Report, Coalesced Reduction Limits & Batched GPU Cascade Tests
// ============================================================================

#[test]
fn probe_vulkan_adapter_report_never_panics_and_reports_vulkan_backend() {
    use numenomics_gpu::device::{
        VulkanProbeReport, probe_vulkan_adapter, validate_coalesced_reduction_launch,
    };

    let report: VulkanProbeReport = probe_vulkan_adapter();
    assert_eq!(report.backend, "Vulkan");
    if report.vulkan_available {
        assert_ne!(report.adapter_name, "");
        assert!(report.max_buffer_size > 0);
    } else {
        assert!(!report.shader_f64);
        assert_eq!(report.max_buffer_size, 0);
        assert_eq!(report.device_type, "None");
    }

    // Coalesced reduction launch dimension validation (<= 65535 per workgroup axis).
    let limits = VulkanDeviceLimits::wgpu_default();
    assert_eq!(
        validate_coalesced_reduction_launch(1024, 64, 8, limits),
        Ok((1024 * 64 * 8, 1024 * 8, 1024))
    );
    let too_many_wg = validate_coalesced_reduction_launch(65_536, 4, 8, limits).unwrap_err();
    assert!(
        matches!(too_many_wg, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_compute_workgroups_per_dimension")),
        "expected coalesced workgroup axis limit error, got: {too_many_wg:?}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn vulkan_cascade_reproduces_exact_gaussian_posterior_and_single_readback_hmc() {
    use numenomics_gpu::cascade_vulkan::{
        DefensiveProposal, VulkanCascadeConfig, VulkanCascadeEngine, VulkanCascadeTarget,
        eval_defensive_log_density_cpu, eval_target_log_density_and_grad_cpu,
    };

    let dim = 8;
    let mean = vec![1.5, -0.75, 0.25, 2.0, -1.0, 0.5, -0.25, 1.0];
    let inv_diag_var = vec![1.0, 2.0, 0.5, 4.0, 1.0, 2.0, 1.5, 0.8];
    let target = VulkanCascadeTarget::Gaussian {
        mean: mean.clone(),
        inv_diag_var: inv_diag_var.clone(),
    };
    let proposal = DefensiveProposal::single_isotropic(mean.clone(), 1.2).expect("proposal");

    let cfg = VulkanCascadeConfig {
        n_particles: 4096,
        n_chains: 16,
        n_hmc_steps: 4,
        n_leapfrog: 8,
        step_size: 0.12,
        seed: 2026,
        prefer_vulkan: true,
        adapter_index: None,
    };
    let engine = VulkanCascadeEngine::new(cfg.clone()).expect("engine");
    let res = engine.run_cascade(&target, &proposal).expect("cascade run");

    assert_eq!(res.n_particles, 4096);
    assert_eq!(res.dim, dim);
    if engine.is_vulkan_active() {
        assert_eq!(res.hmc_stage_readbacks, cfg.n_hmc_steps);
    } else {
        assert_eq!(res.hmc_stage_readbacks, 0);
    }
    assert!(
        res.hmc_accept_rate > 0.70,
        "expected high HMC acceptance rate on Gaussian, got {}",
        res.hmc_accept_rate
    );
    // Exact normalized Gaussian has log Z = 0.0.
    assert!(
        res.log_evidence.abs() < 0.08,
        "expected log_evidence ~ 0.0, got {}",
        res.log_evidence
    );
    assert!(
        res.ess > 400.0,
        "expected healthy ESS on 8D Gaussian, got {}",
        res.ess
    );
    for j in 0..dim {
        let true_var = 1.0 / inv_diag_var[j];
        assert!(
            (res.posterior_mean[j] - mean[j]).abs() < 0.12,
            "dim {j}: mean {} vs true {}",
            res.posterior_mean[j],
            mean[j]
        );
        assert!(
            (res.posterior_var[j] - true_var).abs() < 0.25 * true_var + 0.08,
            "dim {j}: var {} vs true {true_var}",
            res.posterior_var[j]
        );
    }

    // Deterministic reproducibility check.
    let res2 = engine
        .run_cascade(&target, &proposal)
        .expect("second cascade run");
    assert_eq!(res.log_evidence.to_bits(), res2.log_evidence.to_bits());
    assert_eq!(res.posterior_mean, res2.posterior_mean);

    // If a live Vulkan SHADER_F64 ICD is present on this host, verify <= 1e-12 parity with CPU FP64!
    if engine.is_vulkan_active() {
        let particles = engine
            .generate_defensive_proposals(&proposal)
            .expect("proposals");
        let vk_logq = engine
            .eval_defensive_log_density(&proposal, &particles)
            .expect("vk logq");
        let cpu_logq = eval_defensive_log_density_cpu(
            &proposal,
            particles.as_f64_slice().expect("f64"),
            particles.batch_size(),
        )
        .expect("cpu logq");
        for (i, (&a, &b)) in vk_logq.iter().zip(cpu_logq.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12,
                "defensive logq parity mismatch at {i}: vk={a}, cpu={b}"
            );
        }

        let (vk_lp, vk_grad) = engine
            .eval_target_log_density_and_grad(&target, &particles)
            .expect("vk target");
        let (cpu_lp, cpu_grad) = eval_target_log_density_and_grad_cpu(
            &target,
            particles.as_f64_slice().expect("f64"),
            particles.batch_size(),
        )
        .expect("cpu target");
        for (i, (&a, &b)) in vk_lp.iter().zip(cpu_lp.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12,
                "gaussian lp parity mismatch at {i}: vk={a}, cpu={b}"
            );
        }
        for (i, (&a, &b)) in vk_grad.iter().zip(cpu_grad.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-12,
                "gaussian grad parity mismatch at {i}: vk={a}, cpu={b}"
            );
        }
    }
}

#[test]
fn vulkan_cascade_reproduces_bimodal_64d_posterior() {
    use numenomics_gpu::cascade_vulkan::{
        DefensiveProposal, DefensiveProposalChart, VulkanCascadeConfig, VulkanCascadeEngine,
        VulkanCascadeTarget,
    };

    let dim = 64;
    let mut mode_a = vec![0.0_f64; dim];
    let mut mode_b = vec![0.0_f64; dim];
    mode_a[0] = 2.0;
    mode_b[0] = -2.0;
    let sigma = 0.5_f64;

    let target = VulkanCascadeTarget::BimodalMixture {
        mode_a: mode_a.clone(),
        mode_b: mode_b.clone(),
        sigma_a: sigma,
        sigma_b: sigma,
        weight_a: 0.5,
    };
    let proposal = DefensiveProposal::new(vec![
        DefensiveProposalChart {
            weight: 0.5,
            center: mode_a,
            diag_scale: vec![sigma; dim],
            chol_lower: None,
        },
        DefensiveProposalChart {
            weight: 0.5,
            center: mode_b,
            diag_scale: vec![sigma; dim],
            chol_lower: None,
        },
    ])
    .expect("two-chart proposal");

    let cfg = VulkanCascadeConfig {
        n_particles: 4096,
        n_chains: 12,
        n_hmc_steps: 3,
        n_leapfrog: 6,
        step_size: 0.08,
        seed: 777,
        prefer_vulkan: true,
        adapter_index: None,
    };
    let engine = VulkanCascadeEngine::new(cfg).expect("engine");
    let res = engine
        .run_cascade(&target, &proposal)
        .expect("bimodal 64D cascade");

    assert_eq!(res.dim, 64);
    assert_eq!(
        res.hmc_stage_readbacks,
        if engine.is_vulkan_active() { 3 } else { 0 }
    );
    assert!(
        res.log_evidence.abs() < 0.12,
        "expected bimodal 64D log_evidence ~ 0.0, got {}",
        res.log_evidence
    );
    assert!(
        res.ess > 500.0,
        "expected high ESS on 64D bimodal mixture, got {}",
        res.ess
    );
    // Symmetric mixture mean is 0 along all 64 dimensions; variance on dim 0 is 2^2 + 0.5^2 = 4.25.
    assert!(
        res.posterior_mean[0].abs() < 0.25,
        "expected bimodal dim 0 mean ~ 0.0, got {}",
        res.posterior_mean[0]
    );
    assert!(
        (res.posterior_var[0] - 4.25).abs() < 0.35,
        "expected bimodal dim 0 var ~ 4.25, got {}",
        res.posterior_var[0]
    );
    for j in 1..dim {
        assert!(
            res.posterior_mean[j].abs() < 0.15,
            "dim {j} mean {} too far from 0",
            res.posterior_mean[j]
        );
        assert!(
            (res.posterior_var[j] - 0.25).abs() < 0.12,
            "dim {j} var {} too far from 0.25",
            res.posterior_var[j]
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn vulkan_cascade_reproduces_blr_and_affine_posteriors_with_exact_gradients() {
    use numenomics_gpu::cascade_vulkan::{
        DefensiveProposal, VulkanCascadeConfig, VulkanCascadeEngine, VulkanCascadeTarget,
        eval_target_log_density_and_grad_cpu,
    };

    // Synthetic 3D Bayesian Logistic Regression dataset with clear separation.
    let dim = 3;
    let n_obs = 24;
    let true_beta = [1.2_f64, -0.9, 0.7];
    let mut rng = Substream::new(9001, PhaseDomain::Pilot, 0, 0);
    let mut x_flat = Vec::with_capacity(n_obs * dim);
    let mut y = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        let mut eta = 0.0;
        for &tb in &true_beta {
            let xij = rng.normal_f64();
            x_flat.push(xij);
            eta += xij * tb;
        }
        let prob = 1.0 / (1.0 + (-eta).exp());
        y.push(if rng.uniform_f64() < prob { 1.0 } else { 0.0 });
    }

    let blr = VulkanCascadeTarget::BayesianLogisticRegression {
        x_flat,
        y,
        n_obs,
        dim,
        prior_precision: 0.5,
    };

    // Verify analytical BLR gradient against central finite differences.
    let test_pt = [0.4_f64, -0.3, 0.2];
    let (_lp0, grad0) = eval_target_log_density_and_grad_cpu(&blr, &test_pt, 1).expect("blr eval");
    let eps = 1e-6;
    for j in 0..dim {
        let mut p_plus = test_pt;
        let mut p_minus = test_pt;
        p_plus[j] += eps;
        p_minus[j] -= eps;
        let (lp_plus, _) = eval_target_log_density_and_grad_cpu(&blr, &p_plus, 1).expect("plus");
        let (lp_minus, _) = eval_target_log_density_and_grad_cpu(&blr, &p_minus, 1).expect("minus");
        let fd = (lp_plus[0] - lp_minus[0]) / (2.0 * eps);
        assert!(
            (grad0[j] - fd).abs() < 1e-7,
            "BLR grad[{j}]={} vs fd={fd}",
            grad0[j]
        );
    }

    let proposal = DefensiveProposal::single_isotropic(vec![0.0; dim], 1.5).expect("proposal");
    let cfg = VulkanCascadeConfig {
        n_particles: 4096,
        n_chains: 12,
        n_hmc_steps: 4,
        n_leapfrog: 8,
        step_size: 0.1,
        seed: 31415,
        prefer_vulkan: true,
        adapter_index: None,
    };
    let engine = VulkanCascadeEngine::new(cfg).expect("engine");
    let res = engine.run_cascade(&blr, &proposal).expect("blr cascade");

    assert!(res.log_evidence.is_finite());
    assert!(res.ess > 50.0, "expected BLR ESS > 50, got {}", res.ess);
    assert_eq!(
        res.hmc_stage_readbacks,
        if engine.is_vulkan_active() { 4 } else { 0 }
    );
    assert!(
        res.hmc_accept_rate > 0.65,
        "expected BLR HMC accept rate > 0.65, got {}",
        res.hmc_accept_rate
    );
    // Posterior mean should recover the signs of true_beta = [+1.2, -0.9, +0.7].
    assert!(
        res.posterior_mean[0] > 0.0,
        "expected beta[0] > 0, got {}",
        res.posterior_mean[0]
    );
    assert!(
        res.posterior_mean[1] < 0.0,
        "expected beta[1] < 0, got {}",
        res.posterior_mean[1]
    );
    assert!(
        res.posterior_mean[2] > 0.0,
        "expected beta[2] > 0, got {}",
        res.posterior_mean[2]
    );

    // Also verify AffineGaussian gradient against central finite differences.
    let affine = VulkanCascadeTarget::AffineGaussian {
        mean: vec![0.5, -0.5],
        precision_chol_lower: vec![2.0, 0.0, 0.6, 1.5],
        dim: 2,
    };
    let pt2 = [1.1_f64, -0.2];
    let (_alp, agrad) = eval_target_log_density_and_grad_cpu(&affine, &pt2, 1).expect("affine");
    for j in 0..2 {
        let mut pp = pt2;
        let mut pm = pt2;
        pp[j] += eps;
        pm[j] -= eps;
        let (lpp, _) = eval_target_log_density_and_grad_cpu(&affine, &pp, 1).expect("pp");
        let (lpm, _) = eval_target_log_density_and_grad_cpu(&affine, &pm, 1).expect("pm");
        let fd = (lpp[0] - lpm[0]) / (2.0 * eps);
        assert!(
            (agrad[j] - fd).abs() < 1e-7,
            "Affine grad[{j}]={} vs fd={fd}",
            agrad[j]
        );
    }
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn vulkan_cascade_cholesky_chart_solves_correlated_64d_blr() {
    use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
    use numenomics_gpu::cascade_vulkan::{
        DefensiveProposal, DefensiveProposalChart, VulkanCascadeConfig, VulkanCascadeEngine,
        VulkanCascadeTarget, eval_defensive_log_density_cpu,
    };

    // Helper: dense lower-triangular Cholesky factorization of SPD matrix A (row-major [d*d]).
    fn cholesky_lower(a: &[f64], d: usize) -> Vec<f64> {
        let mut l = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut sum = a[i * d + j];
                for k in 0..j {
                    sum -= l[i * d + k] * l[j * d + k];
                }
                if i == j {
                    assert!(sum > 0.0, "matrix not SPD at diag {i}: sum={sum}");
                    l[i * d + j] = sum.sqrt();
                } else {
                    l[i * d + j] = sum / l[j * d + j];
                }
            }
        }
        l
    }

    // Helper: solve (L L^T) x = b given lower-triangular L.
    fn cholesky_solve(chol: &[f64], rhs: &[f64], dim: usize) -> Vec<f64> {
        let mut fwd = vec![0.0_f64; dim];
        for i in 0..dim {
            let mut acc = rhs[i];
            for j in 0..i {
                acc -= chol[i * dim + j] * fwd[j];
            }
            fwd[i] = acc / chol[i * dim + i];
        }
        let mut sol = vec![0.0_f64; dim];
        for i in (0..dim).rev() {
            let mut acc = fwd[i];
            for j in (i + 1)..dim {
                acc -= chol[j * dim + i] * sol[j];
            }
            sol[i] = acc / chol[i * dim + i];
        }
        sol
    }

    // Helper: invert lower-triangular L -> L_inv, then compute Sigma = L_inv^T * L_inv and its
    // lower-triangular Cholesky factor L_cov so L_cov * L_cov^T = (L * L^T)^{-1}.
    fn precision_chol_to_cov_chol(l_prec: &[f64], d: usize) -> Vec<f64> {
        let mut l_inv = vec![0.0_f64; d * d];
        for j in 0..d {
            l_inv[j * d + j] = 1.0 / l_prec[j * d + j];
            for i in (j + 1)..d {
                let mut s = 0.0;
                for k in j..i {
                    s += l_prec[i * d + k] * l_inv[k * d + j];
                }
                l_inv[i * d + j] = -s / l_prec[i * d + i];
            }
        }
        let mut cov = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut s = 0.0;
                let k_start = i.max(j);
                for k in k_start..d {
                    s += l_inv[k * d + i] * l_inv[k * d + j];
                }
                cov[i * d + j] = s;
                cov[j * d + i] = s;
            }
        }
        cholesky_lower(&cov, d)
    }

    // 1. Construct correlated 64D Bayesian Logistic Regression (equicorrelated rho = 0.7).
    let dim = 64_usize;
    let n_obs = 1024_usize;
    let rho = 0.7_f64;
    let sqrt_rho = rho.sqrt();
    let sqrt_one_minus_rho = (1.0 - rho).sqrt();
    let prior_precision = 2.0_f64;

    let mut rng = Substream::new(20_260_503, PhaseDomain::Pilot, 0, 0);
    let true_beta: Vec<f64> = (0..dim)
        .map(|j| if j % 2 == 0 { 0.15 } else { -0.15 })
        .collect();
    let mut x_flat = Vec::with_capacity(n_obs * dim);
    let mut y = Vec::with_capacity(n_obs);
    for _ in 0..n_obs {
        let common = rng.normal_f64();
        let mut eta = 0.0;
        for &tb in &true_beta {
            let xij = sqrt_rho * common + sqrt_one_minus_rho * rng.normal_f64();
            x_flat.push(xij);
            eta += xij * tb;
        }
        let prob = 1.0 / (1.0 + (-eta).exp());
        y.push(if rng.uniform_f64() < prob { 1.0 } else { 0.0 });
    }

    // 2. Compute exact Laplace approximation (beta_map, L_cov) via Newton-Raphson.
    let mut beta_map = vec![0.0_f64; dim];
    let mut neg_hess = vec![0.0_f64; dim * dim];
    for _ in 0..12 {
        let mut grad = vec![0.0_f64; dim];
        for j in 0..dim {
            grad[j] = -prior_precision * beta_map[j];
        }
        neg_hess.fill(0.0);
        for j in 0..dim {
            neg_hess[j * dim + j] = prior_precision;
        }
        for n in 0..n_obs {
            let row = &x_flat[n * dim..(n + 1) * dim];
            let mut eta = 0.0;
            for j in 0..dim {
                eta += row[j] * beta_map[j];
            }
            let p = 1.0 / (1.0 + (-eta).exp());
            let w = p * (1.0 - p);
            let resid = y[n] - p;
            for i in 0..dim {
                grad[i] += resid * row[i];
                let wi = w * row[i];
                let off = i * dim;
                for j in 0..=i {
                    neg_hess[off + j] += wi * row[j];
                }
            }
        }
        for i in 0..dim {
            for j in 0..i {
                neg_hess[j * dim + i] = neg_hess[i * dim + j];
            }
        }
        let l_prec = cholesky_lower(&neg_hess, dim);
        let step = cholesky_solve(&l_prec, &grad, dim);
        let max_step = step.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        for j in 0..dim {
            beta_map[j] += step[j];
        }
        if max_step < 1e-11 {
            break;
        }
    }
    let l_prec = cholesky_lower(&neg_hess, dim);
    let l_cov = precision_chol_to_cov_chol(&l_prec, dim);

    let blr = VulkanCascadeTarget::BayesianLogisticRegression {
        x_flat,
        y,
        n_obs,
        dim,
        prior_precision,
    };

    let proposal = DefensiveProposal::new(vec![DefensiveProposalChart {
        weight: 1.0,
        center: beta_map.clone(),
        diag_scale: Vec::new(),
        chol_lower: Some(l_cov),
    }])
    .expect("Laplace-Cholesky proposal");
    assert!(proposal.has_cholesky());
    assert!(proposal.chol_lower_inv(0).is_some());

    let cfg = VulkanCascadeConfig {
        n_particles: 16_384,
        n_chains: 0,
        n_hmc_steps: 0,
        n_leapfrog: 0,
        step_size: 0.1,
        seed: 20_260_503,
        prefer_vulkan: true,
        adapter_index: None,
    };
    let engine = VulkanCascadeEngine::new(cfg).expect("engine");
    let res = engine
        .run_cascade(&blr, &proposal)
        .expect("64D BLR cascade");

    let psis = compute_hz_psis(&res.log_weights, TiedWeightsPolicy::Undefined);
    let k_hat = psis.k_hat.expect("finite PSIS k_hat");

    assert!(
        k_hat < 0.5,
        "expected Laplace-Cholesky 64D correlated BLR k_hat < 0.5, got {k_hat} (backend={})",
        res.backend_used
    );
    assert!(
        res.ess > 6_000.0,
        "expected Laplace-Cholesky 64D correlated BLR ESS > 6000 / 16384, got {} (backend={})",
        res.ess,
        res.backend_used
    );
    assert!(res.log_evidence.is_finite());

    // If Vulkan SHADER_F64 is active on this host, verify <= 1e-11 parity against CPU FP64!
    if engine.is_vulkan_active() {
        let particles = engine
            .generate_defensive_proposals(&proposal)
            .expect("proposals");
        let vk_logq = engine
            .eval_defensive_log_density(&proposal, &particles)
            .expect("vk cholesky logq");
        let cpu_logq = eval_defensive_log_density_cpu(
            &proposal,
            particles.as_f64_slice().expect("f64"),
            particles.batch_size(),
        )
        .expect("cpu cholesky logq");
        for (i, (&a, &b)) in vk_logq.iter().zip(cpu_logq.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-11,
                "Cholesky defensive logq parity mismatch at {i}: vk={a}, cpu={b}"
            );
        }
    }
}

#[test]
fn vulkan_cascade_default_n_hmc_steps_is_zero_and_affine_cpu_readbacks_zero() {
    use numenomics_gpu::cascade_vulkan::{
        DefensiveProposal, VulkanCascadeConfig, VulkanCascadeEngine, VulkanCascadeTarget,
    };

    let default_cfg = VulkanCascadeConfig::default();
    assert_eq!(default_cfg.n_hmc_steps, 0);

    let affine = VulkanCascadeTarget::AffineGaussian {
        mean: vec![0.2, -0.3],
        precision_chol_lower: vec![1.0, 0.0, -0.5, 1.2],
        dim: 2,
    };
    assert!(!affine.supports_vulkan_kernel());

    let proposal = DefensiveProposal::single_isotropic(vec![0.2, -0.3], 1.2).expect("proposal");
    let cfg = VulkanCascadeConfig {
        n_particles: 128,
        n_chains: 4,
        n_hmc_steps: 2,
        n_leapfrog: 4,
        step_size: 0.15,
        seed: 99,
        prefer_vulkan: true,
        adapter_index: None,
    };
    let engine = VulkanCascadeEngine::new(cfg).expect("engine");
    let res = engine.run_cascade(&affine, &proposal).expect("affine run");
    assert_eq!(res.hmc_stage_readbacks, 0);
    assert_ne!(res.backend_used, "Vulkan(SHADER_F64)");
}

#[cfg(feature = "vulkan")]
#[test]
fn all_wgsl_shaders_parse_validate_and_compile_to_spirv() {
    use wgpu::naga::back::spv;
    use wgpu::naga::front::wgsl;
    use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

    let mut shaders = Vec::new();
    shaders.extend_from_slice(numenomics_gpu::device::vulkan::wgsl_shader_sources());
    shaders.extend_from_slice(numenomics_gpu::cascade_vulkan::wgsl_shader_sources());
    assert_eq!(shaders.len(), 10, "expected all 10 WGSL shaders");

    for (name, src, requires_f64) in shaders {
        let module = wgsl::parse_str(src).unwrap_or_else(|err| {
            panic!("WGSL parse failed for {name}: {}", err.emit_to_string(src))
        });
        let caps = if requires_f64 {
            Capabilities::FLOAT64
        } else {
            Capabilities::empty()
        };
        let info = Validator::new(ValidationFlags::all(), caps)
            .validate(&module)
            .unwrap_or_else(|err| panic!("Naga validation failed for {name}: {err:?}"));
        let spv_options = spv::Options {
            lang_version: (1, 3),
            flags: spv::WriterFlags::ADJUST_COORDINATE_SPACE | spv::WriterFlags::FORCE_POINT_SIZE,
            zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
            ..spv::Options::default()
        };
        let words = spv::write_vec(&module, &info, &spv_options, None)
            .unwrap_or_else(|err| panic!("SPIR-V codegen failed for {name}: {err:?}"));
        assert!(
            !words.is_empty(),
            "SPIR-V output was empty for shader {name}"
        );
        // Static SPIR-V structural check (runs even without external spirv-val):
        // forbid Workgroup/Function-scoped OpTypeArray (Naga gfx-rs/wgpu#7696 ArrayStride bug).
        let mut cursor = 5_usize; // skip 5-word SPIR-V header
        let mut array_stride_ids = std::collections::HashSet::new();
        let mut ptr_to_array_in_bad_class = Vec::new();
        while cursor < words.len() {
            let hdr = words[cursor];
            let wc = (hdr >> 16) as usize;
            let op = (hdr & 0xffff) as u16;
            assert!(
                wc >= 1 && cursor + wc <= words.len(),
                "malformed SPIR-V instruction in {name}"
            );
            // OpDecorate = 71, Decoration::ArrayStride = 6
            if op == 71 && wc >= 4 && words[cursor + 2] == 6 {
                array_stride_ids.insert(words[cursor + 1]);
            }
            // OpTypePointer = 32: [id, storage_class, pointee_type]
            // StorageClass::Workgroup = 4, StorageClass::Function = 7
            if op == 32 && wc >= 4 && (words[cursor + 2] == 4 || words[cursor + 2] == 7) {
                ptr_to_array_in_bad_class.push((words[cursor + 2], words[cursor + 3]));
            }
            cursor += wc;
        }
        for (sc, pointee) in ptr_to_array_in_bad_class {
            assert!(
                !array_stride_ids.contains(&pointee),
                "shader {name} emits forbidden ArrayStride on storage class {sc} (type id {pointee})"
            );
        }
        match std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                use std::io::Write;
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                child
                    .stdin
                    .take()
                    .expect("stdin")
                    .write_all(&bytes)
                    .expect("write spirv");
                let out = child.wait_with_output().expect("wait spirv-val");
                assert!(
                    out.status.success(),
                    "spirv-val --target-env vulkan1.3 failed for {name}:\nstdout: {}\nstderr: {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr),
                );
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => panic!("failed to spawn spirv-val for {name}: {err}"),
        }
    }
}
