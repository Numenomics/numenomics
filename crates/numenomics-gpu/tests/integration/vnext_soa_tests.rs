//! Comprehensive verification suite for Cascade vNext GPU-native `SoA` backend (`vnext_soa`).

use core::f64::consts::{E, PI};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use numenomics_core::plan::ExecutionDevice;
use numenomics_gpu::device::{BatchedDeviceBuffer, BufferDtype};
use numenomics_gpu::vnext_soa::{
    AnisotropicGaussianTarget, BimodalGaussianTarget, BlockCsirSoaConfig, CheesHmcSoaConfig,
    DEFAULT_WARP_ALIGN, DoubleFloat, ForcePrecisionMode, RosenbrockTarget, ScratchSlotPool,
    SoaParticleBuffer, TemperedSmcSoaConfig, VnextKernelChoice, allow_f32_forces,
    estimate_f32_roundoff_energy_err, measure_free_width_curve, optimal_csir_candidates,
    run_batched_block_csir_soa, run_persistent_chees_hmc_soa, run_waste_free_tempered_smc_soa,
    select_force_precision_from_pilot, select_kernel_by_wall_clock, u32_to_open_uniform_f32,
    validate_vnext_wgsl_shaders,
};

// ============================================================================
// 1. SoA Alignment, Coalesced Indexing & AoS Round-Trip Parity
// ============================================================================

#[test]
fn soa_layout_alignment_and_aos_roundtrip_parity() {
    let dim = 7;
    let n_particles = 50; // non-multiple of 32 and 64
    let mut aos = Vec::with_capacity(n_particles * dim);
    for p in 0..n_particles {
        for d in 0..dim {
            #[allow(clippy::cast_precision_loss)]
            aos.push((p as f64) * 100.0 + (d as f64) + 0.25);
        }
    }

    for &align in &[DEFAULT_WARP_ALIGN, 64_usize] {
        let soa = SoaParticleBuffer::from_aos(&aos, n_particles, dim, align)
            .expect("from_aos should succeed");
        assert_eq!(soa.dim(), dim);
        assert_eq!(soa.n_particles(), n_particles);
        assert_eq!(soa.warp_align(), align);
        assert_eq!(soa.stride() % align, 0);
        assert!(soa.stride() >= n_particles);

        // Verify coalesced indexing: adjacent particles are contiguous for each coord.
        for d in 0..dim {
            let slice = soa.coord_slice(d);
            assert_eq!(slice.len(), n_particles);
            for p in 0..n_particles {
                assert_eq!(soa.index(d, p), d * soa.stride() + p);
                assert!((soa.get(d, p) - aos[p * dim + d]).abs() < 1e-15);
                assert!((slice[p] - aos[p * dim + d]).abs() < 1e-15);
            }
        }

        // Exact AoS round-trip parity.
        let roundtrip = soa.to_aos();
        assert_eq!(roundtrip, aos);

        // Round-trip through v0.2 BatchedDeviceBuffer.
        let dev = ExecutionDevice::cpu();
        let batched: BatchedDeviceBuffer = soa
            .to_batched_device_buffer(dev)
            .expect("to_batched_device_buffer should succeed");
        assert_eq!(batched.dtype(), BufferDtype::Fp64);
        let soa2 = SoaParticleBuffer::from_batched_device_buffer(&batched, align)
            .expect("from_batched_device_buffer should succeed");
        assert_eq!(soa2.to_aos(), aos);
    }
}

// ============================================================================
// 2. Lock-Free ScratchSlotPool Multi-Thread Stress Test
// ============================================================================

#[test]
fn lock_free_scratch_pool_concurrent_stress_zero_deadlocks() {
    let pool = Arc::new(ScratchSlotPool::new(8, |slot_id| vec![slot_id; 64]));
    let n_threads = 16;
    let iters_per_thread = 120;
    let overflow_count = Arc::new(AtomicUsize::new(0));

    let handles: Vec<_> = (0..n_threads)
        .map(|tid| {
            let pool = Arc::clone(&pool);
            let overflow_count = Arc::clone(&overflow_count);
            thread::spawn(move || {
                for iter in 0..iters_per_thread {
                    let mut guard = pool.acquire_or_overflow(|| {
                        overflow_count.fetch_add(1, Ordering::Relaxed);
                        vec![9999; 64]
                    });
                    // Exclusive mutation while holding zero pool locks across simulated GPU wait.
                    let stamp = tid * 10_000 + iter;
                    guard[0] = stamp;
                    if iter % 15 == 0 {
                        thread::sleep(Duration::from_micros(50));
                    }
                    assert_eq!(
                        guard[0], stamp,
                        "exclusive slot ownership violated under concurrency"
                    );
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let stats = pool.stats();
    assert_eq!(stats.in_flight, 0, "all slots must be released after join");
    assert!(
        stats.peak_in_flight >= 2,
        "expected concurrent slot occupancy >= 2 (got {})",
        stats.peak_in_flight
    );
    assert!(
        stats.peak_in_flight <= stats.capacity,
        "peak_in_flight {} exceeded capacity {}",
        stats.peak_in_flight,
        stats.capacity
    );
    assert_eq!(
        stats.total_checkouts + overflow_count.load(Ordering::Relaxed),
        n_threads * iters_per_thread
    );
}

// ============================================================================
// 3. WGSL Validation, Dekker Double-Float Accuracy & §4 Roundoff Gate
// ============================================================================

#[test]
fn double_float_split_near_overflow() {
    let edge = (f32::MAX / 4097.0).to_bits();
    for x in [
        f32::from_bits(edge - 1),
        f32::from_bits(edge),
        f32::from_bits(edge + 1),
        f32::MAX,
        -f32::MAX,
    ] {
        for y in [0.0, 1.0, -0.812_345, 1e-35] {
            let a = DoubleFloat::from_f32(x);
            let b = DoubleFloat::from_f32(y);
            let expected = f64::from(x) * f64::from(y);
            assert_eq!((a * b).to_f64(), expected);
            assert_eq!((b * a).to_f64(), expected);
        }
    }
}

#[test]
fn wgsl_shaders_validate_and_dekker_double_float_matches_f64() {
    let report = validate_vnext_wgsl_shaders().expect("all 3 WGSL mega-kernels must validate");
    println!("WGSL validation report: {report:?}");
    assert!(report.static_checks_passed);
    assert_eq!(report.entry_points.len(), 4);

    // Dekker double-float arithmetic accuracy <= 1e-14 relative error vs f64.
    let pairs: &[(f64, f64)] = &[
        (1.234_567_890_123_456, 9.876_543_210_987_654),
        (1e6 + 0.123_456_789, -1e6 + 0.987_654_321),
        (PI, E),
        (-42.195_312_5, 0.000_732_421_875),
    ];

    for &(a, b) in pairs {
        let da = DoubleFloat::from_f64(a);
        let db = DoubleFloat::from_f64(b);

        let add_exact = a + b;
        let add_df = (da + db).to_f64();
        let add_rel = (add_df - add_exact).abs() / (a.abs() + b.abs()).max(1.0);
        assert!(
            add_rel <= 1e-14,
            "DoubleFloat add rel err {add_rel} > 1e-14 for ({a}, {b})"
        );

        let diff_exact = a - b;
        let diff_df = (da - db).to_f64();
        let diff_rel = (diff_df - diff_exact).abs() / (a.abs() + b.abs()).max(1.0);
        assert!(
            diff_rel <= 1e-14,
            "DoubleFloat sub rel err {diff_rel} > 1e-14 for ({a}, {b})"
        );

        let mul_exact = a * b;
        let mul_df = (da * db).to_f64();
        let mul_rel = (mul_df - mul_exact).abs() / mul_exact.abs().max(1.0);
        assert!(
            mul_rel <= 1e-14,
            "DoubleFloat mul rel err {mul_rel} > 1e-14 for ({a}, {b})"
        );

        let div_exact = a / b;
        let div_df = (da / db).to_f64();
        let div_rel = (div_df - div_exact).abs() / div_exact.abs().max(1.0);
        assert!(
            div_rel <= 1e-13,
            "DoubleFloat div rel err {div_rel} > 1e-13 for ({a}, {b})"
        );
    }

    // §4 zero-magic-number roundoff gate checks.
    let err_small = estimate_f32_roundoff_energy_err(20, 8, 0.1, 5.0);
    assert!(allow_f32_forces(err_small, 1e-2));
    assert!(!allow_f32_forces(err_small, 1e-9));
    assert!(!allow_f32_forces(f64::NAN, 1e-2));
    assert!(!allow_f32_forces(1e-5, 0.0));
}

// ============================================================================
// 4. Persistent Multi-Step ChEES-HMC: Ill-Conditioned Gaussian & 20D Rosenbrock
// ============================================================================

#[test]
fn persistent_chees_hmc_recovers_ill_conditioned_gaussian_fp64_and_mixed_f32() {
    let dim = 10;
    let n_particles = 512;
    // Condition number = 100 (std ranges from 0.1 to 1.0, var from 0.01 to 1.0).
    #[allow(clippy::cast_precision_loss)]
    let mean: Vec<f64> = (0..dim).map(|j| -2.0 + 0.5 * (j as f64)).collect();
    let vars: Vec<f64> = (0..dim)
        .map(|j| {
            #[allow(clippy::cast_precision_loss)]
            let t = (j as f64) / ((dim - 1) as f64);
            0.01 * (100.0_f64).powf(t)
        })
        .collect();
    let inv_var: Vec<f64> = vars.iter().map(|&v| 1.0 / v).collect();
    let target = AnisotropicGaussianTarget {
        mean: mean.clone(),
        inv_var,
    };

    for &mode in &[
        ForcePrecisionMode::Fp64,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        ForcePrecisionMode::Auto {
            integrator_err_budget: 0.05,
        },
    ] {
        let mut q = SoaParticleBuffer::with_default_align(dim, n_particles).expect("alloc q");
        let mut p = SoaParticleBuffer::with_default_align(dim, n_particles).expect("alloc p");
        // Start slightly offset from true mean.
        for (d, &mu_d) in mean.iter().enumerate() {
            for idx in 0..n_particles {
                q.set(d, idx, mu_d + 0.25);
            }
        }

        let cfg = CheesHmcSoaConfig {
            n_steps: 120,
            n_leapfrog: 10,
            step_size: 0.22,
            momentum_persistence: 0.2,
            halton_jitter: true,
            inv_mass_diag: vars.clone(), // preconditioned diagonal metric
            force_precision: mode,
            seed: 777,
            step_offset: 0,
        };
        let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("ChEES-HMC should succeed");

        assert!(
            res.accept_rate > 0.70,
            "mode {mode:?}: expected accept_rate > 0.70, got {}",
            res.accept_rate
        );
        if matches!(mode, ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh) {
            assert!(res.used_f32_forces);
        }

        for d in 0..dim {
            let std_d = vars[d].sqrt();
            let mean_err = (res.final_means[d] - mean[d]).abs() / std_d;
            assert!(
                mean_err < 0.20,
                "mode {mode:?} dim {d}: standardized mean error {mean_err:.3} too large (got {}, true {})",
                res.final_means[d],
                mean[d]
            );
            let var_ratio = res.final_vars[d] / vars[d];
            assert!(
                (0.75..1.25).contains(&var_ratio),
                "mode {mode:?} dim {d}: variance ratio {var_ratio:.3} out of [0.75, 1.25]"
            );
        }
    }
}

#[test]
fn persistent_chees_hmc_recovers_20d_rosenbrock_exact_moments() {
    let target = RosenbrockTarget {
        dim: 20,
        a: 1.0,
        b: 10.0,
    };
    let n_particles = 512;
    let exact_means = target.exact_means();
    let exact_vars = target.exact_vars();

    for &mode in &[
        ForcePrecisionMode::Fp64,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
    ] {
        let mut q =
            SoaParticleBuffer::with_default_align(target.dim, n_particles).expect("alloc q");
        let mut p =
            SoaParticleBuffer::with_default_align(target.dim, n_particles).expect("alloc p");
        // Initialize near the mode (1, 1, ..., 1).
        for d in 0..target.dim {
            for idx in 0..n_particles {
                q.set(d, idx, 1.0);
            }
        }

        let cfg = CheesHmcSoaConfig {
            n_steps: 220,
            n_leapfrog: 12,
            step_size: 0.06,
            momentum_persistence: 0.3,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: mode,
            seed: 2026,
            step_offset: 0,
        };
        let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("20D Rosenbrock ChEES-HMC should succeed");

        assert!(
            res.accept_rate > 0.65,
            "20D Rosenbrock ({mode:?}) accept_rate {} too low",
            res.accept_rate
        );

        // Average across the 10 identical pairs for tight low-variance moment verification,
        // and also verify every individual coordinate is within reasonable MC tolerance.
        let mut even_mean_avg = 0.0;
        let mut odd_mean_avg = 0.0;
        let mut even_var_avg = 0.0;
        let mut odd_var_avg = 0.0;
        for pair in 0..10 {
            let e = 2 * pair;
            let o = 2 * pair + 1;
            even_mean_avg += res.final_means[e];
            odd_mean_avg += res.final_means[o];
            even_var_avg += res.final_vars[e];
            odd_var_avg += res.final_vars[o];
            assert!(
                (res.final_means[e] - exact_means[e]).abs() < 0.20,
                "coord {e} mean {} vs {}",
                res.final_means[e],
                exact_means[e]
            );
            assert!(
                (res.final_means[o] - exact_means[o]).abs() < 0.35,
                "coord {o} mean {} vs {}",
                res.final_means[o],
                exact_means[o]
            );
        }
        even_mean_avg /= 10.0;
        odd_mean_avg /= 10.0;
        even_var_avg /= 10.0;
        odd_var_avg /= 10.0;

        assert!(
            (even_mean_avg - exact_means[0]).abs() < 0.08,
            "20D Rosenbrock ({mode:?}) E[x_even]={even_mean_avg:.4} vs {}",
            exact_means[0]
        );
        assert!(
            (odd_mean_avg - exact_means[1]).abs() < 0.15,
            "20D Rosenbrock ({mode:?}) E[x_odd]={odd_mean_avg:.4} vs {}",
            exact_means[1]
        );
        assert!(
            (even_var_avg - exact_vars[0]).abs() < 0.12,
            "20D Rosenbrock ({mode:?}) Var[x_even]={even_var_avg:.4} vs {}",
            exact_vars[0]
        );
        assert!(
            (odd_var_avg - exact_vars[1]).abs() < 0.45,
            "20D Rosenbrock ({mode:?}) Var[x_odd]={odd_var_avg:.4} vs {}",
            exact_vars[1]
        );
    }
}

// ============================================================================
// 5. Waste-Free Tempered SMC: Exact log Z & Mode Weights on Bimodal Target
// ============================================================================

#[test]
fn waste_free_tempered_smc_recovers_exact_log_z_and_bimodal_weights() {
    let dim = 4;
    let true_weight_a = 0.30;
    let target = BimodalGaussianTarget {
        mode_a: vec![-2.5; dim],
        mode_b: vec![2.5; dim],
        sigma_a: 0.7,
        sigma_b: 0.7,
        weight_a: true_weight_a,
    };

    // Run 12 independent seeds to estimate SE of log Z_hat and verify |log Z_hat - 0| <= 2.5 SE
    // and unbiased bimodal weight recovery within ±0.05.
    let n_reps = 12_u64;
    let n_reps_f = f64::from(u32::try_from(n_reps).expect("small"));
    let mut log_zs = Vec::new();
    let mut mode_a_fracs = Vec::new();

    for rep in 0..n_reps {
        let cfg = TemperedSmcSoaConfig {
            n_particles: 2048,
            n_ancestors: 512, // waste-free: P = 4 chain length per ancestor
            n_leapfrog: 8,
            step_size: 0.25,
            cess_target_fraction: 0.85,
            max_stages: 40,
            prior_mean: vec![0.0; dim],
            prior_std: vec![2.5; dim],
            seed: 5000 + rep * 137,
        };
        let res = run_waste_free_tempered_smc_soa(&target, &cfg)
            .expect("Waste-Free Tempered SMC should succeed");
        assert!(
            (res.betas.last().copied().unwrap_or(0.0) - 1.0).abs() < 1e-9,
            "SMC must reach beta = 1.0"
        );
        assert!(
            res.betas.len() >= 3,
            "expected adaptive multi-stage tempering"
        );
        log_zs.push(res.log_z_hat);

        // Classify particles into mode A (sum_d x_d < 0) vs mode B (sum_d x_d >= 0).
        let n = res.particles.n_particles();
        let mut count_a = 0_usize;
        for p in 0..n {
            let s: f64 = (0..dim).map(|d| res.particles.get(d, p)).sum();
            if s < 0.0 {
                count_a += 1;
            }
        }
        #[allow(clippy::cast_precision_loss)]
        mode_a_fracs.push((count_a as f64) / (n as f64));
    }

    let mean_log_z = log_zs.iter().sum::<f64>() / n_reps_f;
    let var_log_z = log_zs
        .iter()
        .map(|&z| (z - mean_log_z).powi(2))
        .sum::<f64>()
        / (n_reps_f - 1.0);
    let se_log_z = (var_log_z / n_reps_f).sqrt().max(0.03);
    assert!(
        mean_log_z.abs() <= 2.5 * se_log_z + 0.08,
        "log Z_hat={mean_log_z:.4} (SE={se_log_z:.4}) deviated from exact 0.0"
    );

    let mean_weight_a = mode_a_fracs.iter().sum::<f64>() / n_reps_f;
    assert!(
        (mean_weight_a - true_weight_a).abs() < 0.05,
        "recovered mode A weight {mean_weight_a:.4} vs exact {true_weight_a}"
    );
}

// ============================================================================
// 6. Batched Plate Block Conditional SIR (N = 100 Independent Blocks)
// ============================================================================

#[test]
fn batched_block_csir_recovers_exact_moments_and_unbiased_z_across_100_blocks() {
    let n_blocks = 100;
    let block_dim = 2;
    let n_candidates = 128;

    // Exact per-block Gaussian targets N(true_mu_i, diag(true_var_i)) with known log Z_i = 0.0,
    // evaluated against slightly shifted & overdispersed Gaussian proposals.
    let mut true_means = Vec::with_capacity(n_blocks * block_dim);
    let mut true_vars = Vec::with_capacity(n_blocks * block_dim);
    let mut prop_means = Vec::with_capacity(n_blocks * block_dim);
    let mut prop_stds = Vec::with_capacity(n_blocks * block_dim);

    for i in 0..n_blocks {
        #[allow(clippy::cast_precision_loss)]
        let fi = i as f64;
        for d in 0..block_dim {
            #[allow(clippy::cast_precision_loss)]
            let fd = d as f64;
            let mu = -1.5 + 0.03 * fi + 0.4 * fd;
            let var = 0.25 + 0.15 * fd;
            true_means.push(mu);
            true_vars.push(var);
            prop_means.push(mu + 0.20); // shifted proposal
            prop_stds.push((var * 1.8).sqrt()); // heavier proposal
        }
    }

    let cfg = BlockCsirSoaConfig {
        n_blocks,
        n_candidates,
        block_dim,
        proposal_means: prop_means,
        proposal_stds: prop_stds,
        seed: 909,
        step_idx: 0,
    };

    let half_ln_2pi = numenomics_core::special::HALF_LN_2PI;
    let eval_logp = |block_i: usize, flat_idx: usize, proposals: &SoaParticleBuffer| -> f64 {
        let mut lp = 0.0;
        for d in 0..block_dim {
            let idx = block_i * block_dim + d;
            let mu = true_means[idx];
            let var = true_vars[idx];
            let diff = proposals.get(d, flat_idx) - mu;
            lp -= 0.5 * (diff * diff) / var + 0.5 * var.ln() + half_ln_2pi;
        }
        lp
    };

    // 1. Fresh SIR (unbiased Z_hat_i = 1.0, log Z_i = 0.0).
    let res = run_batched_block_csir_soa(&cfg, None, eval_logp)
        .expect("Batched Block SIR should succeed");
    assert_eq!(res.block_log_z.len(), n_blocks);
    assert_eq!(res.selected_indices.len(), n_blocks);

    // Verify unbiasedness of Z_hat averaged over all 100 independent blocks: E[Z_hat] = 1.0.
    let mean_z_hat: f64 = res.block_log_z.iter().map(|&lz| lz.exp()).sum::<f64>() / 100.0;
    assert!(
        (mean_z_hat - 1.0).abs() < 0.05,
        "mean Z_hat across 100 blocks = {mean_z_hat:.4} (expected 1.0)"
    );

    // Verify Rao-Blackwellized posterior moments across all 100 blocks.
    let mut sum_abs_mu_err = 0.0;
    let mut sum_rel_var_err = 0.0;
    for i in 0..n_blocks {
        assert!(res.block_ess[i] > 30.0, "block {i} ESS too low");
        for d in 0..block_dim {
            let idx = i * block_dim + d;
            sum_abs_mu_err += (res.rb_means.get(d, i) - true_means[idx]).abs();
            sum_rel_var_err += (res.rb_vars.get(d, i) - true_vars[idx]).abs() / true_vars[idx];
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let total_elems = (n_blocks * block_dim) as f64;
    let avg_mu_err = sum_abs_mu_err / total_elems;
    let avg_rel_var_err = sum_rel_var_err / total_elems;
    assert!(
        avg_mu_err < 0.08,
        "average RB mean error {avg_mu_err:.4} too large"
    );
    assert!(
        avg_rel_var_err < 0.20,
        "average RB rel var error {avg_rel_var_err:.4} too large"
    );

    // 2. Conditional SIR with conditioning state k = 0 preserves invariance & valid draws.
    let cond_res = run_batched_block_csir_soa(&cfg, Some(&res.resampled_draws), eval_logp)
        .expect("Conditional SIR should succeed");
    assert_eq!(cond_res.resampled_draws.n_particles(), n_blocks);
    assert!(cond_res.block_ess.iter().all(|&e| e > 25.0));

    // 3. §4 Square-Root Allocation Law sanity check.
    let k_star = optimal_csir_candidates(0.5, 100.0, 10, 0.25);
    assert!((10..=20).contains(&k_star), "unexpected K* = {k_star}");
}

// ============================================================================
// 7. Device Free-Width Profiler & Zero-Magic-Number Kernel Selector
// ============================================================================

#[test]
fn free_width_profiler_returns_valid_curve_and_finite_optimal_width() {
    let dim = 32;
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0; dim],
        inv_var: vec![1.0; dim],
    };
    let mem_budget = 8 * 1024 * 1024; // 8 MiB
    let profile = measure_free_width_curve(&target, mem_budget, 2048, 8)
        .expect("free-width sweep should succeed");

    assert!(profile.points.len() >= 6);
    assert!(profile.optimal_width >= 1 && profile.optimal_width <= 2048);
    assert!(profile.peak_throughput.is_finite() && profile.peak_throughput > 0.0);

    // Verify strictly increasing batch sizes and memory budget compliance.
    for w in profile.points.windows(2) {
        assert!(w[1].batch_size > w[0].batch_size);
        assert!(w[0].memory_bytes <= mem_budget);
        assert!(w[1].memory_bytes <= mem_budget);
        assert!(w[0].cost_secs > 0.0 && w[0].throughput.is_finite());
    }

    // Verify §4 wall-clock kernel selector: narrow width -> PooledNuts, wide width -> CheesHmc.
    let narrow = select_kernel_by_wall_clock(4, 4, 1e-4, 0.01, 0.20, 400.0, 16.0, 0.05, 16.0, 0.10);
    assert_eq!(narrow, VnextKernelChoice::PooledNuts);

    let wide = select_kernel_by_wall_clock(256, 4, 2e-4, 0.02, 0.80, 400.0, 16.0, 0.05, 64.0, 0.08);
    assert_eq!(wide, VnextKernelChoice::CheesHmc);
}

// ============================================================================
// 8. S19: Conditional Block CSIR Unbiased Evidence (Exclude Stationary Slot 0)
// ============================================================================

#[test]
fn s19_conditional_block_csir_excludes_incumbent_from_evidence_estimate() {
    // High-chi2 proposal vs N(0, 1) target with exact Z = 1.0:
    // If slot 0 (stationary incumbent x_0 ~ N(0, 1)) were erroneously included in Z_hat,
    // E[w_0] = 1 + chi2(pi || q) >> 1 would bias Z_hat strongly upward for small K = 4!
    let n_blocks = 2000;
    let block_dim = 1;
    let n_candidates = 4; // Small K amplifies any incumbent inclusion bias!

    // Target: N(0, 1), Proposal: N(1.2, 1.4^2) (shifted so chi2(pi || q) is large).
    let prop_mu = 1.2_f64;
    let prop_sd = 1.4_f64;
    let cfg = BlockCsirSoaConfig {
        n_blocks,
        n_candidates,
        block_dim,
        proposal_means: vec![prop_mu; n_blocks],
        proposal_stds: vec![prop_sd; n_blocks],
        seed: 1919,
        step_idx: 0,
    };
    let half_ln_2pi = numenomics_core::special::HALF_LN_2PI;
    let eval_logp = |_block_i: usize, flat_idx: usize, proposals: &SoaParticleBuffer| -> f64 {
        let x = proposals.get(0, flat_idx);
        -0.5 * x * x - half_ln_2pi
    };

    // Construct an incumbent buffer with huge target weight (stationary draws concentrated at 0).
    let mut incumbent = SoaParticleBuffer::with_default_align(1, n_blocks).expect("incumbent");
    for i in 0..n_blocks {
        // Put incumbent right at the target mode x = 0 where w_0 = p(0)/q(0) ~ 2.02 >> 1.0!
        // With K = 4, including slot 0 would shift E[Z_hat] to (2.02 + 3*1.0)/4 = 1.255!
        incumbent.set(0, i, 0.0);
    }

    let cond = run_batched_block_csir_soa(&cfg, Some(&incumbent), eval_logp)
        .expect("Conditional CSIR should succeed");
    #[allow(clippy::cast_precision_loss)]
    let mean_z_hat: f64 =
        cond.block_log_z.iter().map(|&lz| lz.exp()).sum::<f64>() / (n_blocks as f64);
    assert!(
        (mean_z_hat - 1.0).abs() < 0.06,
        "S19: conditional CSIR mean Z_hat={mean_z_hat:.4} is biased (expected ~1.0; incumbent-contaminated would be ~1.25)"
    );
}

// ============================================================================
// 9. S18: Real Vulkan/Lavapipe WGSL Device Execution Parity Against CPU SoA
// ============================================================================

#[cfg(feature = "vulkan")]
#[test]
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::cast_possible_truncation
)]
fn s18_wgpu_device_execution_parity_against_cpu_soa() {
    use numenomics_gpu::vnext_soa::run_batched_block_csir_wgpu_reduction;

    let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
    if !report.wgpu_compiled {
        assert!(
            std::env::var_os("NUMENOMICS_REQUIRE_VULKAN").is_none(),
            "S18: expected Vulkan/Lavapipe adapter to compile WGSL shaders (got {})",
            report.adapter_name
        );
        eprintln!(
            "S18: skipping live Vulkan device parity test (no Vulkan/Lavapipe adapter available: {})",
            report.adapter_name
        );
        return;
    }

    // 1. Anisotropic Gaussian: compare real Vulkan device execution (MixedFp32ForcesDoubleFloatMh)
    //    against CPU Fp64 reference.
    let gauss = AnisotropicGaussianTarget {
        mean: vec![-1.0, 0.5, 2.0, -0.25],
        inv_var: vec![1.0, 2.0, 0.5, 4.0],
    };
    let n_particles = 256;
    let mut q_gpu = SoaParticleBuffer::with_default_align(4, n_particles).expect("q_gpu");
    let mut p_gpu = SoaParticleBuffer::with_default_align(4, n_particles).expect("p_gpu");
    let mut q_cpu = q_gpu.clone();
    let mut p_cpu = p_gpu.clone();

    let cfg_gpu = CheesHmcSoaConfig {
        n_steps: 160,
        n_leapfrog: 8,
        step_size: 0.12,
        momentum_persistence: 0.25,
        halton_jitter: true,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 1818,
        step_offset: 0,
    };
    let cfg_cpu = CheesHmcSoaConfig {
        force_precision: ForcePrecisionMode::Fp64,
        ..cfg_gpu.clone()
    };

    let res_gpu = run_persistent_chees_hmc_soa(&gauss, &mut q_gpu, &mut p_gpu, &cfg_gpu)
        .expect("GPU Gaussian HMC");
    let res_cpu = run_persistent_chees_hmc_soa(&gauss, &mut q_cpu, &mut p_cpu, &cfg_cpu)
        .expect("CPU Gaussian HMC");

    assert!(
        res_gpu.executed_on_device,
        "S18: expected real wgpu device execution on Vulkan/Lavapipe"
    );
    assert!(!res_cpu.executed_on_device);
    assert!(
        (res_gpu.accept_rate - res_cpu.accept_rate).abs() < 0.05,
        "S18 Gaussian accept_rate parity: gpu={}, cpu={}",
        res_gpu.accept_rate,
        res_cpu.accept_rate
    );
    for d in 0..4 {
        let sd = (1.0 / gauss.inv_var[d]).sqrt();
        assert!(
            (res_gpu.final_means[d] - gauss.mean[d]).abs() < 0.25 * sd,
            "S18 GPU Gaussian dim {d} mean {} vs {}",
            res_gpu.final_means[d],
            gauss.mean[d]
        );
        assert!(
            (res_gpu.final_means[d] - res_cpu.final_means[d]).abs() < 0.30 * sd,
            "S18 GPU vs CPU Gaussian dim {d}: gpu={}, cpu={}",
            res_gpu.final_means[d],
            res_cpu.final_means[d]
        );
    }

    // 2. Coupled-pair Rosenbrock: prove target-kind dispatch executes on real Vulkan device!
    let rosen = RosenbrockTarget {
        dim: 4,
        a: 1.0,
        b: 10.0,
    };
    let mut rq = SoaParticleBuffer::with_default_align(4, 256).expect("rq");
    let mut rp = SoaParticleBuffer::with_default_align(4, 256).expect("rp");
    for d in 0..4 {
        for idx in 0..256 {
            rq.set(d, idx, 1.0);
        }
    }
    let rosen_cfg = CheesHmcSoaConfig {
        n_steps: 180,
        n_leapfrog: 10,
        step_size: 0.06,
        momentum_persistence: 0.3,
        halton_jitter: true,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 1819,
        step_offset: 0,
    };
    let rosen_res = run_persistent_chees_hmc_soa(&rosen, &mut rq, &mut rp, &rosen_cfg)
        .expect("GPU Rosenbrock HMC");
    assert!(rosen_res.executed_on_device);
    assert!(rosen_res.accept_rate > 0.65);
    let exact_m = rosen.exact_means();
    assert!((rosen_res.final_means[0] - exact_m[0]).abs() < 0.20);
    assert!((rosen_res.final_means[1] - exact_m[1]).abs() < 0.35);

    // 3. WGSL BATCHED_BLOCK_CSIR_SOA_WGSL real device execution parity (conditional vs unconditional):
    let n_blocks = 8;
    let k = 4;
    let mut props = SoaParticleBuffer::with_default_align(1, n_blocks * k).expect("props");
    let mut lw = vec![0.0_f64; n_blocks * k];
    for b in 0..n_blocks {
        // Slot 0 has huge weight (log_w = 5.0), fresh slots 1..4 have log_w = 0.0.
        lw[b * k] = 5.0;
        props.set(0, b * k, 10.0);
        for j in 1..k {
            lw[b * k + j] = 0.0;
            props.set(0, b * k + j, 1.0);
        }
    }
    let uniforms = vec![0.5_f64; n_blocks];
    let (gpu_log_z_cond, gpu_sel_cond, _gpu_rb_cond) =
        run_batched_block_csir_wgpu_reduction(&props, &lw, &uniforms, n_blocks, k, true)
            .expect("WGSL conditional CSIR reduction");
    let (gpu_log_z_uncond, _gpu_sel_uncond, _gpu_rb_uncond) =
        run_batched_block_csir_wgpu_reduction(&props, &lw, &uniforms, n_blocks, k, false)
            .expect("WGSL unconditional CSIR reduction");

    for b in 0..n_blocks {
        // Conditional log Z averages only slots 1..4 (all log_w = 0.0) => log Z = 0.0!
        assert!(
            gpu_log_z_cond[b].abs() < 1e-5,
            "S19 WGSL conditional log_z[{b}]={} expected 0.0",
            gpu_log_z_cond[b]
        );
        // Unconditional log Z includes slot 0 (exp(5) + 3) / 4 => ln((exp(5)+3)/4) ~ 3.6337
        let expected_uncond = (((5.0_f64).exp() + 3.0) / 4.0).ln() as f32;
        assert!(
            (gpu_log_z_uncond[b] - expected_uncond).abs() < 1e-4,
            "S19 WGSL unconditional log_z[{b}]={} expected {expected_uncond}",
            gpu_log_z_uncond[b]
        );
        // Categorical resampling still uses all K candidates (slot 0 dominates with exp(5) >> 3).
        assert_eq!(gpu_sel_cond[b], 0);
    }

    // 4. S24: Conditional WGSL CSIR with all -inf fresh candidates must return -inf (not NaN)
    //    and transition validly to slot 0 (incumbent).
    let mut props_inf = SoaParticleBuffer::with_default_align(1, 3).expect("props_inf");
    props_inf.set(0, 0, 7.5);
    props_inf.set(0, 1, -2.0);
    props_inf.set(0, 2, 3.0);
    let lw_inf = vec![0.0_f64, f64::NEG_INFINITY, f64::NEG_INFINITY];
    let (lz_inf, sel_inf, rb_inf) =
        run_batched_block_csir_wgpu_reduction(&props_inf, &lw_inf, &[0.5], 1, 3, true)
            .expect("WGSL all-neg-inf conditional CSIR");
    assert!(
        lz_inf[0].is_infinite() && lz_inf[0].is_sign_negative(),
        "S24: all -inf fresh weights must yield -inf log_z, got {}",
        lz_inf[0]
    );
    assert_eq!(sel_inf[0], 0);
    assert!((rb_inf[0] - 7.5_f32).abs() < 1e-5);

    // 5. S26: step_offset 0 vs (1u64 << 32) must use distinct GPU Philox streams.
    let mut q_off0 = SoaParticleBuffer::with_default_align(4, 64).expect("q_off0");
    let mut p_off0 = SoaParticleBuffer::with_default_align(4, 64).expect("p_off0");
    let mut q_off_hi = q_off0.clone();
    let mut p_off_hi = p_off0.clone();
    let cfg_off0 = CheesHmcSoaConfig {
        n_steps: 12,
        n_leapfrog: 4,
        step_size: 0.15,
        momentum_persistence: 0.0,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 2626,
        step_offset: 0,
    };
    let cfg_off_hi = CheesHmcSoaConfig {
        step_offset: 1_u64 << 32,
        ..cfg_off0.clone()
    };
    let r0 = run_persistent_chees_hmc_soa(&gauss, &mut q_off0, &mut p_off0, &cfg_off0)
        .expect("offset 0");
    let rhi = run_persistent_chees_hmc_soa(&gauss, &mut q_off_hi, &mut p_off_hi, &cfg_off_hi)
        .expect("offset 2^32");
    assert!(r0.executed_on_device && rhi.executed_on_device);
    let max_diff = q_off0
        .raw_slice()
        .iter()
        .zip(q_off_hi.raw_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1e-3,
        "S26: step_offset 0 and 2^32 must not collide on GPU (max_diff={max_diff})"
    );
}

#[test]
fn s18_large_offset_gaussian_preserves_precision() {
    // N(10^8, 1): adjacent f32 values at 10^8 are 8.0 apart, so f32 state quantization
    // would stall ordinary leapfrog drifts; runner must fall back to f64 precision.
    let target = AnisotropicGaussianTarget {
        mean: vec![1e8],
        inv_var: vec![1.0],
    };
    for mode in [
        ForcePrecisionMode::Auto {
            integrator_err_budget: 0.05,
        },
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
    ] {
        let n_particles = 128;
        let mut q = SoaParticleBuffer::with_default_align(1, n_particles).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(1, n_particles).expect("p");
        for i in 0..n_particles {
            q.set(0, i, 1e8 + 0.25);
        }
        let cfg = CheesHmcSoaConfig {
            n_steps: 120,
            n_leapfrog: 6,
            step_size: 0.2,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: mode,
            seed: 1808,
            step_offset: 0,
        };
        let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).expect("N(1e8, 1)");
        assert!(
            !res.executed_on_device,
            "S18: N(1e8, 1) must fall back off f32 WGSL state path"
        );
        assert!(res.accept_rate > 0.8);
        assert!(
            (res.final_means[0] - 1e8).abs() < 0.25,
            "S18: N(1e8, 1) mean={} (expected ~1e8)",
            res.final_means[0]
        );
        assert!(
            (res.final_vars[0] - 1.0).abs() < 0.35,
            "S18: N(1e8, 1) var={} (expected ~1.0; stalled f32 would be ~0)",
            res.final_vars[0]
        );
    }
}

struct TightGaussNoSpec {
    sigma: f64,
    evals: std::sync::atomic::AtomicUsize,
}

impl TightGaussNoSpec {
    fn new(sigma: f64) -> Self {
        Self {
            sigma,
            evals: std::sync::atomic::AtomicUsize::new(0),
        }
    }
    fn reset_evals(&self) {
        self.evals.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    fn evals(&self) -> usize {
        self.evals.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl numenomics_gpu::vnext_soa::SoaTarget for TightGaussNoSpec {
    fn dim(&self) -> usize {
        1
    }
    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        self.evals
            .fetch_add(q.n_particles(), std::sync::atomic::Ordering::Relaxed);
        let iv = 1.0 / (self.sigma * self.sigma);
        let qs = q.coord_slice(0);
        let gs = grad_out.coord_slice_mut(0);
        for p in 0..q.n_particles() {
            logp_out[p] = -0.5 * iv * qs[p] * qs[p];
            gs[p] = -iv * qs[p];
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    fn eval_grad_f32_soa(&self, q: &SoaParticleBuffer, grad_f32_out: &mut [f32]) {
        self.evals
            .fetch_add(q.n_particles(), std::sync::atomic::Ordering::Relaxed);
        let iv = 1.0 / (self.sigma * self.sigma);
        let qs = q.coord_slice(0);
        for p in 0..q.n_particles() {
            grad_f32_out[p] = (-iv * qs[p]) as f32;
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn s18_extreme_scale_gaussian_falls_back_to_f64_forces() {
    // S18 (R3): sigma = 1e-40 (inv_var = 1e80), q0 = 1e-40, step_size = 1e-40.
    // Force magnitude is 1e40 (overflows f32 to infinity), so explicit mixed precision
    // stays off f32-state WGSL and substitutes exact f64 forces per position instead of
    // rejecting every proposal.
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0],
        inv_var: vec![1e80],
    };
    let n_particles = 64;
    let mut q = SoaParticleBuffer::with_default_align(1, n_particles).expect("q");
    let mut p = SoaParticleBuffer::with_default_align(1, n_particles).expect("p");
    for i in 0..n_particles {
        q.set(0, i, 1e-40);
    }
    let cfg = CheesHmcSoaConfig {
        n_steps: 40,
        n_leapfrog: 4,
        step_size: 1e-40,
        momentum_persistence: 0.0,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 1840,
        step_offset: 0,
    };
    let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).expect("sigma=1e-40");
    assert!(!res.executed_on_device);
    assert!(res.used_f32_forces);
    assert!(
        res.accept_rate > 0.8,
        "S18 (R3): extreme-scale Gaussian accept_rate={} (f32 force overflow gave 0)",
        res.accept_rate
    );

    // S32 (R5) + S38: sigma = step_size = 1e-39 with an instrumented SoaTarget whose initial
    // force fits f32 at q = 0 but overflows f32 mid-trajectory. Both forward and reversed legs
    // must use the exact same fixed mixed-precision force map (independent of initial q), and
    // `total_grad_evals` must exactly equal the instrumented rollout evaluation count.
    let tight = TightGaussNoSpec::new(1e-39);
    let mut qt = SoaParticleBuffer::with_default_align(1, 1).expect("qt");
    let mut pt = SoaParticleBuffer::with_default_align(1, 1).expect("pt");
    qt.set(0, 0, 0.0);
    pt.set(0, 0, 0.0);
    let cfg_t = CheesHmcSoaConfig {
        n_steps: 20,
        n_leapfrog: 4,
        step_size: 1e-39,
        momentum_persistence: 0.0,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 3232,
        step_offset: 0,
    };
    tight.reset_evals();
    let res_t = run_persistent_chees_hmc_soa(&tight, &mut qt, &mut pt, &cfg_t).expect("1e-39");
    assert!(res_t.used_f32_forces);
    assert!(res_t.accept_rate > 0.8);
    // Subtract the 1 initial setup eval_soa before the step loop:
    assert_eq!(
        res_t.total_grad_evals,
        tight.evals() - 1,
        "S35/S38: total_grad_evals must match exact instrumented rollout count incl. fallbacks"
    );
    assert!(
        res_t.total_grad_evals > 20 * 6,
        "S38: overflow fallbacks must have fired and been counted"
    );

    // Direct forward/reverse symplectic reversibility check on `sigma = step_size = 1e-39`:
    // both legs MUST exercise mixed precision (`fwd.used_f32_forces && bwd.used_f32_forces`)
    // even though forward starts at q=0 (f32 force 0) and backward starts at q~1e-39 (f32 overflow).
    let mut qr = SoaParticleBuffer::with_default_align(1, 1).expect("qr");
    let mut pr = SoaParticleBuffer::with_default_align(1, 1).expect("pr");
    qr.set(0, 0, 0.0);
    pr.set(0, 0, 1.0);
    let rev_cfg = CheesHmcSoaConfig {
        n_steps: 1,
        n_leapfrog: 4,
        step_size: 1e-39,
        momentum_persistence: 1.0 - 1e-14,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 3233,
        step_offset: 0,
    };
    let fwd = run_persistent_chees_hmc_soa(&tight, &mut qr, &mut pr, &rev_cfg).expect("fwd");
    assert!(fwd.used_f32_forces, "S32: forward leg uses mixed precision");
    assert!((fwd.accept_rate - 1.0).abs() < 1e-12);
    assert!(qr.get(0, 0).abs() > 1e-40, "forward step must move");
    // Reverse momentum and run one step back: must return to starting state (0.0, -1.0).
    pr.set(0, 0, -pr.get(0, 0));
    let bwd = run_persistent_chees_hmc_soa(&tight, &mut qr, &mut pr, &rev_cfg).expect("bwd");
    assert!(
        bwd.used_f32_forces,
        "S32: backward leg must also use mixed precision (independent of starting q)"
    );
    assert!((bwd.accept_rate - 1.0).abs() < 1e-12);
    assert!(
        qr.get(0, 0).abs() < 1e-44,
        "S32: reversed move must return near q=0, got {}",
        qr.get(0, 0)
    );
    assert!(
        (pr.get(0, 0) + 1.0).abs() < 1e-5,
        "S32: reversed momentum must return near -1, got {}",
        pr.get(0, 0)
    );

    // Miri-found overflow guards: huge dimensions & cost ratios never panic or wrap.
    assert!(SoaParticleBuffer::new(1 << 31, 1 << 30, 32).is_err());
    assert_eq!(optimal_csir_candidates(0.0, 1e40, 1, 1.0), usize::MAX);
}

// ============================================================================
// Issue #185: Auto Precision Detailed Balance, Substream Isolation,
//             23-bit Open Uniform, Inv-Mass Validation & Divergence Reporting
// ============================================================================

#[test]
fn issue_185_auto_precision_reversibility_across_precision_boundary() {
    // 1D N(0, 1): gradient magnitude |g(q)| = |q|.
    // Set integrator_err_budget so the f32/f64 Auto gate sits right around |q| ~ 1.0,
    // ensuring a single leapfrog rollout crosses the precision boundary from f32 to f64.
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0],
        inv_var: vec![1.0],
    };
    let eps = 0.25;
    let n_leapfrog = 6;
    let budget = estimate_f32_roundoff_energy_err(1, n_leapfrog, eps, 1.0) / 0.1;

    let mut q = SoaParticleBuffer::with_default_align(1, 2).expect("q");
    let mut p = SoaParticleBuffer::with_default_align(1, 2).expect("p");
    // Particle 0 starts inside f32 region (|q| = 0.2) with positive momentum pushing across |q| > 1.
    // Particle 1 starts far in f64 region (|q| = 5.0) to verify zero cross-particle coupling!
    q.set(0, 0, 0.2);
    p.set(0, 0, 2.2);
    q.set(0, 1, 5.0);
    p.set(0, 1, -0.5);

    let rev_cfg = CheesHmcSoaConfig {
        n_steps: 1,
        n_leapfrog,
        step_size: eps,
        momentum_persistence: 1.0 - 1e-15,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::Auto {
            integrator_err_budget: budget,
        },
        seed: 18501,
        step_offset: 0,
    };
    let fwd = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &rev_cfg).expect("fwd");
    assert!(
        fwd.used_f32_forces,
        "particle 0 must have exercised f32 kicks inside |q| < 1"
    );
    assert!(
        q.get(0, 0).abs() > 1.0,
        "particle 0 must cross the Auto precision boundary |q|=1, got {}",
        q.get(0, 0)
    );
    // Reverse momenta and run exact reverse leg.
    for idx in 0..2 {
        p.set(0, idx, -p.get(0, idx));
    }
    let _bwd = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &rev_cfg).expect("bwd");
    assert!(
        (q.get(0, 0) - 0.2).abs() < 1e-6,
        "reversibility across Auto boundary failed for particle 0: q={}",
        q.get(0, 0)
    );
    assert!(
        (p.get(0, 0) + 2.2).abs() < 1e-6,
        "momentum reversibility across Auto boundary failed for particle 0: p={}",
        p.get(0, 0)
    );
}

#[test]
fn issue_185_auto_precision_zero_boundary_flux_and_partition_invariance() {
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0],
        inv_var: vec![1.0],
    };
    let n_particles = 256;
    let eps = 0.2;
    let n_leapfrog = 5;
    // Place the Auto f32/f64 boundary right inside the N(0, 1) bulk at |q| ~ 0.8.
    let budget = estimate_f32_roundoff_energy_err(1, n_leapfrog, eps, 0.8) / 0.1;

    // 1. Partition invariance: 1 x 8 steps vs 8 x 1 steps must be 100% bit-identical!
    let mut q_one = SoaParticleBuffer::with_default_align(1, n_particles).expect("q_one");
    let mut p_one = SoaParticleBuffer::with_default_align(1, n_particles).expect("p_one");
    let mut rng =
        numenomics_core::rng::Substream::new(18502, numenomics_core::rng::PhaseDomain::Pilot, 0, 0);
    for idx in 0..n_particles {
        q_one.set(0, idx, rng.normal_f64());
        p_one.set(0, idx, rng.normal_f64());
    }
    let mut q_split = q_one.clone();
    let mut p_split = p_one.clone();

    let cfg_one = CheesHmcSoaConfig {
        n_steps: 8,
        n_leapfrog,
        step_size: eps,
        momentum_persistence: 0.5,
        halton_jitter: true,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::Auto {
            integrator_err_budget: budget,
        },
        seed: 18503,
        step_offset: 0,
    };
    let r_one =
        run_persistent_chees_hmc_soa(&target, &mut q_one, &mut p_one, &cfg_one).expect("1x8 run");
    for s in 0..8_u64 {
        let cfg_step = CheesHmcSoaConfig {
            n_steps: 1,
            step_offset: s,
            ..cfg_one.clone()
        };
        let _ = run_persistent_chees_hmc_soa(&target, &mut q_split, &mut p_split, &cfg_step)
            .expect("1-step run");
    }
    assert_eq!(
        q_one.to_aos(),
        q_split.to_aos(),
        "Auto precision must be bit-identical under 1xN vs Nx1 partitioning"
    );
    assert_eq!(p_one.to_aos(), p_split.to_aos());
    assert_eq!(r_one.n_divergent, 0);

    // 2. Stationary boundary flux check from exact N(0, 1) draws across the |q|=0.8 boundary.
    let cfg_flux = CheesHmcSoaConfig {
        n_steps: 80,
        ..cfg_one
    };
    let res =
        run_persistent_chees_hmc_soa(&target, &mut q_one, &mut p_one, &cfg_flux).expect("flux run");
    assert!(res.used_f32_forces);
    assert_eq!(res.n_divergent, 0);
    assert!(
        res.final_means[0].abs() < 0.2,
        "stationary Auto mean drift across boundary: {}",
        res.final_means[0]
    );
    assert!(
        (res.final_vars[0] - 1.0).abs() < 0.25,
        "stationary Auto var drift across boundary: {}",
        res.final_vars[0]
    );

    // 3. Pilot precision selector returns frozen Fp64 or MixedFp32ForcesDoubleFloatMh.
    let frozen = select_force_precision_from_pilot(&target, &q_one, &cfg_flux, 0.05)
        .expect("pilot selector");
    assert!(matches!(
        frozen,
        ForcePrecisionMode::Fp64 | ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh
    ));
}

#[test]
fn issue_185_open_uniform_inv_mass_validation_and_divergences() {
    // 1. 23-bit midpoint open uniform strictly in (0, 1) for all extreme u32 values.
    for w in [0_u32, 1, 511, 512, u32::MAX - 512, u32::MAX - 511, u32::MAX] {
        let u = u32_to_open_uniform_f32(w);
        assert!(u > 0.0_f32 && u < 1.0_f32, "w={w} u={u}");
    }

    // 2. Non-finite / non-positive / subnormal inv_mass_diag rejected cleanly.
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0],
        inv_var: vec![1.0],
    };
    for bad_im in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1e-320,
    ] {
        let mut q = SoaParticleBuffer::with_default_align(1, 4).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(1, 4).expect("p");
        let cfg = CheesHmcSoaConfig {
            n_steps: 2,
            n_leapfrog: 2,
            step_size: 0.1,
            inv_mass_diag: vec![bad_im],
            ..CheesHmcSoaConfig::default()
        };
        assert!(
            run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).is_err(),
            "expected error for invalid inv_mass_diag={bad_im}"
        );
    }

    // 3. Deliberate energy blowup reports non-zero n_divergent.
    let stiff = AnisotropicGaussianTarget {
        mean: vec![0.0],
        inv_var: vec![1e12],
    };
    let mut q = SoaParticleBuffer::with_default_align(1, 16).expect("q");
    let mut p = SoaParticleBuffer::with_default_align(1, 16).expect("p");
    for i in 0..16 {
        q.set(0, i, 1.0);
        p.set(0, i, 1.0);
    }
    let blowup_cfg = CheesHmcSoaConfig {
        n_steps: 4,
        n_leapfrog: 4,
        step_size: 1.0,
        momentum_persistence: 0.0,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::Fp64,
        seed: 18504,
        step_offset: 0,
    };
    let res =
        run_persistent_chees_hmc_soa(&stiff, &mut q, &mut p, &blowup_cfg).expect("blowup run");
    assert!(
        res.n_divergent > 0,
        "expected non-zero n_divergent on stiff blowup target, got 0"
    );
}

#[test]
fn issue_185_mixed_mode_is_particle_local_and_wgsl_tracks_divergences() {
    // 1. MixedFp32ForcesDoubleFloatMh must NEVER switch backend/kernel based on another
    //    particle's state: moving particle 1 to an extreme coordinate (1e9) must leave
    //    particle 0's trajectory bit-identical.
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0, 0.0],
        inv_var: vec![1.0, 1.0],
    };
    let mut q_a = SoaParticleBuffer::with_default_align(2, 4).expect("q_a");
    let mut p_a = SoaParticleBuffer::with_default_align(2, 4).expect("p_a");
    for pid in 0_u32..4 {
        let idx = pid as usize;
        let k = f64::from(pid + 1);
        q_a.set(0, idx, 0.25 * k);
        q_a.set(1, idx, -0.3 * k);
        p_a.set(0, idx, 0.1 * k);
        p_a.set(1, idx, -0.2 * k);
    }
    let mut q_b = q_a.clone();
    let mut p_b = p_a.clone();
    // Perturb particle 1 to extreme magnitude that would previously flip `max_q` > f32 tol,
    // with aligned positive momentum so leapfrog energy increases (`H1 - H0 >> 1000`).
    q_b.set(0, 1, 1e9);
    q_b.set(1, 1, -1e9);
    p_b.set(0, 1, 1e9);
    p_b.set(1, 1, -1e9);

    let cfg = CheesHmcSoaConfig {
        n_steps: 6,
        n_leapfrog: 4,
        step_size: 0.15,
        momentum_persistence: 0.4,
        halton_jitter: true,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 18509,
        step_offset: 0,
    };
    let res_a = run_persistent_chees_hmc_soa(&target, &mut q_a, &mut p_a, &cfg).expect("run a");
    let res_b = run_persistent_chees_hmc_soa(&target, &mut q_b, &mut p_b, &cfg).expect("run b");
    assert_eq!(
        res_a.executed_on_device, res_b.executed_on_device,
        "Mixed backend dispatch must be invariant to particle state"
    );
    assert_eq!(q_a.get(0, 0).to_bits(), q_b.get(0, 0).to_bits());
    assert_eq!(q_a.get(1, 0).to_bits(), q_b.get(1, 0).to_bits());
    assert_eq!(p_a.get(0, 0).to_bits(), p_b.get(0, 0).to_bits());
    assert_eq!(p_a.get(1, 0).to_bits(), p_b.get(1, 0).to_bits());
    assert_eq!(res_a.accept_counts[0], res_b.accept_counts[0]);
    // Particle 1 at 1e9 blows up energy / diverges; particle 0 stays clean.
    assert!(
        res_b.n_divergent > 0,
        "expected non-zero n_divergent for extreme particle 1 in Mixed mode (device={})",
        res_b.executed_on_device
    );

    // 2. Verify WGSL source includes symmetric divergence guard and dual-section stats writeout.
    let wgsl = numenomics_gpu::vnext_soa::PERSISTENT_CHEES_HMC_SOA_WGSL;
    assert!(wgsl.contains("var divergent: u32 = 0u;"));
    assert!(wgsl.contains("!(abs(delta_h) <= 1000.0f)"));
    assert!(!wgsl.contains("(delta_h > 1000.0f)"));
    assert!(wgsl.contains("accept_counts[params.n_particles + pid] = divergent;"));
    assert_eq!(numenomics_gpu::vnext_soa::MH_ACCEPT_COUNTER_LANE, u32::MAX);
}

#[cfg(feature = "vulkan")]
#[test]
fn issue_185_vulkan_device_reports_divergences_on_unstable_step_size() {
    if numenomics_gpu::device::vulkan::probe_vulkan_adapter().is_err() {
        return;
    }
    let target = AnisotropicGaussianTarget {
        mean: vec![0.0, 0.0],
        inv_var: vec![1.0, 1.0],
    };
    let mut q = SoaParticleBuffer::with_default_align(2, 32).expect("q");
    let mut p = SoaParticleBuffer::with_default_align(2, 32).expect("p");
    for pid in 0..32 {
        q.set(0, pid, 2.0);
        q.set(1, pid, -2.0);
        p.set(0, pid, 2.0);
        p.set(1, pid, -2.0);
    }
    // Step size = 3.0 > 2.0 exceeds the leapfrog stability limit for N(0, 1),
    // causing exponential energy blowup on the real Vulkan WGSL kernel.
    let cfg = CheesHmcSoaConfig {
        n_steps: 4,
        n_leapfrog: 8,
        step_size: 3.0,
        momentum_persistence: 0.0,
        halton_jitter: false,
        inv_mass_diag: Vec::new(),
        force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
        seed: 18510,
        step_offset: 0,
    };
    let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).expect("vulkan blowup");
    assert!(res.executed_on_device, "expected real Vulkan execution");
    assert!(
        res.n_divergent > 0,
        "Vulkan WGSL kernel must report non-zero n_divergent on unstable leapfrog blowup"
    );
}

// ============================================================================
// Issue #320: WGSL Dekker Double-Float (df_*) Runtime Shader Probe & Guard
//             (Jeannerod & Zimmermann ARITH 2025 / WGSL §15.7)
// ============================================================================

#[test]
fn issue_320_dekker_df_probe_shares_exact_wgsl_defs_and_fails_closed_on_lost_lo() {
    use numenomics_gpu::device::GpuError;
    use numenomics_gpu::vnext_soa::{
        DEKKER_DF_PROBE_WGSL, DfProbeOp, DfProbeReport, PERSISTENT_CHEES_HMC_SOA_WGSL,
        WGSL_DEKKER_DF_DEFS, default_dekker_df_probe_cases, evaluate_dekker_df_probe_outputs,
        f32_ulp_distance,
    };

    // 1. Zero copy-paste drift: production mega-kernel and probe shader share verbatim df_* defs.
    assert!(
        PERSISTENT_CHEES_HMC_SOA_WGSL.contains(WGSL_DEKKER_DF_DEFS),
        "PERSISTENT_CHEES_HMC_SOA_WGSL must embed WGSL_DEKKER_DF_DEFS verbatim"
    );
    assert!(
        DEKKER_DF_PROBE_WGSL.contains(WGSL_DEKKER_DF_DEFS),
        "DEKKER_DF_PROBE_WGSL must embed WGSL_DEKKER_DF_DEFS verbatim"
    );

    // 2. ULP distance helper sanity checks (including signed zero and subnormal crossing).
    assert_eq!(f32_ulp_distance(0.0, -0.0), Some(0));
    assert_eq!(f32_ulp_distance(1.0, 1.0_f32.next_up()), Some(1));
    assert_eq!(f32_ulp_distance(-1.0, (-1.0_f32).next_up()), Some(1));
    let min_sub = f32::from_bits(1);
    assert_eq!(f32_ulp_distance(-min_sub, min_sub), Some(2));
    assert_eq!(f32_ulp_distance(f32::NAN, 0.0), None);
    assert_eq!(f32_ulp_distance(f32::INFINITY, f32::NEG_INFINITY), None);
    assert_eq!(f32_ulp_distance(f32::INFINITY, f32::INFINITY), Some(0));

    // 3. Adversarial corpus covers every df_* op and produces non-zero error terms `lo`.
    let cases = default_dekker_df_probe_cases();
    assert!(cases.len() >= 30);
    for op in [
        DfProbeOp::QuickTwoSum,
        DfProbeOp::TwoSum,
        DfProbeOp::TwoProd,
        DfProbeOp::Add,
        DfProbeOp::Sub,
        DfProbeOp::Mul,
        DfProbeOp::Lt,
    ] {
        assert!(
            cases.iter().any(|c| c.op == op),
            "probe corpus missing op {op:?}"
        );
    }
    let cpu_refs: Vec<DoubleFloat> = cases
        .iter()
        .map(numenomics_gpu::vnext_soa::DfProbeCase::eval_cpu_reference)
        .collect();
    let nonzero_lo_count = cpu_refs.iter().filter(|r| r.lo != 0.0).count();
    assert!(
        nonzero_lo_count >= 15,
        "expected >= 15 adversarial cases with non-zero Dekker error term lo (got {nonzero_lo_count})"
    );

    // 4. Exact reference outputs certify safe and bit-exact.
    let ok_report = evaluate_dekker_df_probe_outputs("CPU-Reference", "CPU", &cases, &cpu_refs);
    assert!(ok_report.all_passed);
    assert!(ok_report.all_bit_exact);
    assert!(ok_report.is_safe_for_df_mh());
    assert!(ok_report.require_safe_for_df_mh().is_ok());
    assert_eq!(ok_report.max_ulps_hi, 0);
    assert_eq!(ok_report.max_ulps_lo, 0);
    assert_eq!(ok_report.failures.len(), 0);

    // 5. Simulated WGSL §15.7 reassociating compiler dropping Dekker `lo` -> 0.0 must fail closed.
    let dropped_lo_outputs: Vec<DoubleFloat> = cpu_refs
        .iter()
        .map(|r| DoubleFloat { hi: r.hi, lo: 0.0 })
        .collect();
    let bad_report = evaluate_dekker_df_probe_outputs(
        "Simulated-Reassociating-GPU",
        "Vulkan (Simulated)",
        &cases,
        &dropped_lo_outputs,
    );
    assert!(!bad_report.all_passed);
    assert!(!bad_report.is_safe_for_df_mh());
    assert_eq!(bad_report.failures.len(), nonzero_lo_count);
    let err = bad_report.require_safe_for_df_mh().unwrap_err();
    assert!(
        matches!(
            err,
            GpuError::DekkerDfPrecisionLost {
                ref adapter_name,
                ref detail,
            } if adapter_name == "Simulated-Reassociating-GPU" && detail.contains("dropped to 0.0")
        ),
        "expected DekkerDfPrecisionLost guard error, got: {err:?}"
    );

    // 6. Probe execution failure also fails closed.
    let exec_fail = DfProbeReport::probe_execution_failed("BrokenGPU", "Vulkan", "pipeline error");
    assert!(!exec_fail.is_safe_for_df_mh());
    assert!(matches!(
        exec_fail.require_safe_for_df_mh(),
        Err(GpuError::DekkerDfPrecisionLost { .. })
    ));
}

#[test]
fn issue_320_dekker_df_probe_validates_buffer_binding_and_workgroup_limits() {
    use numenomics_gpu::device::{GpuError, VulkanDeviceLimits};
    use numenomics_gpu::vnext_soa::validate_dekker_df_probe_limits;

    let default_limits = VulkanDeviceLimits::wgpu_default();
    assert_eq!(
        validate_dekker_df_probe_limits(64, default_limits),
        Ok((64 * 32, 64 * 8, 1))
    );
    assert!(matches!(
        validate_dekker_df_probe_limits(0, default_limits),
        Err(GpuError::InvalidLaunchShape(_))
    ));
    let tight_buf = VulkanDeviceLimits {
        max_buffer_size: 1024,
        max_storage_buffer_binding_size: 4096,
        max_compute_workgroups_per_dimension: 65_535,
    };
    let buf_err = validate_dekker_df_probe_limits(33, tight_buf).unwrap_err();
    assert!(
        matches!(buf_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_buffer_size")),
        "expected max_buffer_size error, got: {buf_err:?}"
    );
    let tight_binding = VulkanDeviceLimits {
        max_buffer_size: 4096,
        max_storage_buffer_binding_size: 1024,
        max_compute_workgroups_per_dimension: 65_535,
    };
    let bind_err = validate_dekker_df_probe_limits(33, tight_binding).unwrap_err();
    assert!(
        matches!(bind_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_storage_buffer_binding_size")),
        "expected max_storage_buffer_binding_size error, got: {bind_err:?}"
    );
    let tight_wg = VulkanDeviceLimits {
        max_buffer_size: 256 * 1024 * 1024,
        max_storage_buffer_binding_size: 128 * 1024 * 1024,
        max_compute_workgroups_per_dimension: 2,
    };
    let wg_err = validate_dekker_df_probe_limits(129, tight_wg).unwrap_err();
    assert!(
        matches!(wg_err, GpuError::InvalidLaunchShape(ref msg) if msg.contains("max_compute_workgroups_per_dimension")),
        "expected workgroup limit error, got: {wg_err:?}"
    );
}

#[cfg(feature = "vulkan")]
#[test]
fn issue_320_wgsl_dekker_df_shader_probe_on_all_available_adapters() {
    use numenomics_gpu::vnext_soa::{
        default_vulkan_dekker_df_probe_report, probe_all_vulkan_adapters_dekker_df_precision,
    };

    let reports = probe_all_vulkan_adapters_dekker_df_precision()
        .expect("WGSL Dekker df_* probe enumeration must not error");
    if reports.is_empty() {
        assert!(
            std::env::var_os("NUMENOMICS_REQUIRE_VULKAN").is_none(),
            "Issue #320: expected at least one Vulkan/wgpu adapter when NUMENOMICS_REQUIRE_VULKAN is set"
        );
        eprintln!(
            "Issue #320: skipping live WGSL df_* shader probe (zero Vulkan adapters available on host)"
        );
        return;
    }

    for report in &reports {
        println!(
            "Issue #320 WGSL df_* probe report: adapter={:?}, backend={:?}, cases={}, all_passed={}, all_bit_exact={}, max_ulps_hi={}, max_ulps_lo={}, failures={}",
            report.adapter_name,
            report.backend,
            report.cases_tested,
            report.all_passed,
            report.all_bit_exact,
            report.max_ulps_hi,
            report.max_ulps_lo,
            report.failures.len()
        );
        assert!(
            report.all_passed && report.is_safe_for_df_mh(),
            "WGSL Dekker df_* probe failed on adapter {:?} ({:?}): {:?}",
            report.adapter_name,
            report.backend,
            report.failures
        );
        assert!(report.require_safe_for_df_mh().is_ok());
        assert_eq!(report.max_ulps_hi, 0);
        assert!(report.max_ulps_lo <= 1);
    }

    let cached = default_vulkan_dekker_df_probe_report()
        .expect("default Vulkan runtime should cache a Dekker DF probe report");
    assert!(
        cached.is_safe_for_df_mh(),
        "default Vulkan adapter {:?} failed cached Dekker DF guard: {:?}",
        cached.adapter_name,
        cached.failures
    );
}
