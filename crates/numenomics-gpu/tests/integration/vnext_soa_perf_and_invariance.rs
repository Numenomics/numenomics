//! Bit-exactness, bad-condition stress tests, edge-shape coverage, and `#[ignore]`
//! micro-benchmark harness for the parallelized CPU `SoA` runtime in `numenomics_gpu::vnext_soa`.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use numenomics_gpu::vnext_soa::{
    AnisotropicGaussianTarget, BatchedSoaTarget, BimodalGaussianTarget, CheesHmcSoaConfig,
    ForcePrecisionMode, RosenbrockTarget, RowMhmcSoaConfig, ScalarAsBatchedTarget,
    SoaParticleBuffer, SoaTarget, TemperedSmcSoaConfig, run_persistent_chees_hmc_soa,
    run_row_mhmc_soa_batched, run_waste_free_tempered_smc_soa,
};

fn fnv1a_f64_slice(vals: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn make_anisotropic_gaussian(d: usize) -> AnisotropicGaussianTarget {
    let mean: Vec<f64> = (0..d).map(|j| -0.5 + 0.03 * (j as f64)).collect();
    let inv_var: Vec<f64> = (0..d).map(|j| 0.5 + 1.5 * ((j % 7) as f64) / 6.0).collect();
    AnisotropicGaussianTarget { mean, inv_var }
}

fn init_soa(d: usize, n: usize, seed_offset: f64) -> SoaParticleBuffer {
    let mut q = SoaParticleBuffer::with_default_align(d, n).expect("soa");
    for coord in 0..d {
        let s = q.coord_slice_mut(coord);
        for (p, slot) in s.iter_mut().enumerate() {
            *slot = seed_offset + 0.01 * (((p * 17 + coord * 31) % 97) as f64 - 48.0);
        }
    }
    q
}

fn assert_bit_exact_slices(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    let mut max_diff = 0.0_f64;
    for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.to_bits() != y.to_bits() {
            max_diff = max_diff.max((x - y).abs());
            panic!(
                "{label}: bit mismatch at index {idx}: {x} ({:#018x}) vs {y} ({:#018x}), diff={max_diff:e}",
                x.to_bits(),
                y.to_bits()
            );
        }
    }
}

struct CountingBatchedOracle<T: SoaTarget + Send + Sync> {
    inner: T,
    calls: AtomicU64,
    bad_n_active: AtomicUsize,
}

impl<T: SoaTarget + Send + Sync> CountingBatchedOracle<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            calls: AtomicU64::new(0),
            bad_n_active: AtomicUsize::new(0),
        }
    }
}

impl<T: SoaTarget + Send + Sync> BatchedSoaTarget for CountingBatchedOracle<T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn eval_grad_batch_soa(
        &self,
        q: &SoaParticleBuffer,
        n_active: usize,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        if n_active != q.n_particles() {
            self.bad_n_active.fetch_add(1, Ordering::Relaxed);
        }
        ScalarAsBatchedTarget(&self.inner).eval_grad_batch_soa(q, n_active, logp_out, grad_out);
    }
}

/// Adversarial target returning `-inf` or `NaN` log-density (and optionally `NaN`/`inf`
/// gradients) whenever any coordinate exits `[-bound, bound]` or matches a poisoned lane.
struct SupportBoundaryTarget {
    dim: usize,
    bound: f64,
    emit_nan: bool,
}

impl SoaTarget for SupportBoundaryTarget {
    fn dim(&self) -> usize {
        self.dim
    }

    fn eval_soa(
        &self,
        q: &SoaParticleBuffer,
        logp_out: &mut [f64],
        grad_out: &mut SoaParticleBuffer,
    ) {
        let n = q.n_particles();
        for (p, lp_slot) in logp_out.iter_mut().enumerate().take(n) {
            let mut outside = false;
            let mut sq = 0.0;
            for coord in 0..self.dim {
                let x = q.get(coord, p);
                if !x.is_finite() || x.abs() > self.bound {
                    outside = true;
                }
                sq += x * x;
            }
            if outside {
                *lp_slot = if self.emit_nan {
                    f64::NAN
                } else {
                    f64::NEG_INFINITY
                };
                for coord in 0..self.dim {
                    grad_out.set(
                        coord,
                        p,
                        if self.emit_nan {
                            f64::NAN
                        } else {
                            f64::INFINITY
                        },
                    );
                }
            } else {
                *lp_slot = -0.5 * sq;
                for coord in 0..self.dim {
                    grad_out.set(coord, p, -q.get(coord, p));
                }
            }
        }
    }
}

// ============================================================================
// 1. Bit-Exactness (`max_diff == 0.0`) Between 1-Thread and Multi-Thread Pools
// ============================================================================

#[test]
fn row_mhmc_bit_exact_serial_vs_multithread() {
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    for &(c, d, l, steps) in &[(64_usize, 32_usize, 8_usize, 10_usize), (65, 17, 6, 8)] {
        let target = make_anisotropic_gaussian(d);
        let batched = ScalarAsBatchedTarget(&target);
        let q0 = init_soa(d, c, 0.15);
        let p0 = SoaParticleBuffer::with_default_align(d, c).expect("p0");
        let cfg = RowMhmcSoaConfig {
            n_steps: steps,
            window_len: l,
            step_size: 0.22,
            eta: 0.5,
            inv_mass_diag: (0..d).map(|j| 0.7 + 0.1 * ((j % 5) as f64)).collect(),
            seed: 202_608,
            step_offset: 3,
        };

        let (mut q1, mut p1) = (q0.clone(), p0.clone());
        let out1 = pool1
            .install(|| run_row_mhmc_soa_batched(&batched, &mut q1, &mut p1, &cfg))
            .expect("serial row-mhmc");

        let (mut q4, mut p4) = (q0.clone(), p0.clone());
        let out4 = pool4
            .install(|| run_row_mhmc_soa_batched(&batched, &mut q4, &mut p4, &cfg))
            .expect("parallel row-mhmc");

        assert_eq!(out1.batch_eval_calls, out4.batch_eval_calls);
        assert_eq!(out1.move_rate.to_bits(), out4.move_rate.to_bits());
        assert_bit_exact_slices("row_mhmc q", q1.raw_slice(), q4.raw_slice());
        assert_bit_exact_slices("row_mhmc p", p1.raw_slice(), p4.raw_slice());
        for ch in 0..c {
            for s in 0..steps {
                assert_bit_exact_slices(
                    &format!("row_mhmc chain[{ch}][{s}]"),
                    &out1.chains[ch][s],
                    &out4.chains[ch][s],
                );
            }
        }
    }
}

#[test]
fn chees_hmc_bit_exact_serial_vs_multithread_all_targets() {
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    // 1. AnisotropicGaussianTarget (triggers chunked single-fork path when N*D*steps*L >= 131072)
    {
        let (n, d) = (130, 32);
        let target = make_anisotropic_gaussian(d);
        let q0 = init_soa(d, n, 0.2);
        let p0 = SoaParticleBuffer::with_default_align(d, n).expect("p0");
        let cfg = CheesHmcSoaConfig {
            n_steps: 12,
            n_leapfrog: 6,
            step_size: 0.12,
            momentum_persistence: 0.25,
            halton_jitter: true,
            inv_mass_diag: (0..d).map(|j| 0.8 + 0.05 * (j as f64)).collect(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 9911,
            step_offset: 7,
        };
        let (mut q1, mut p1) = (q0.clone(), p0.clone());
        let r1 = pool1
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q1, &mut p1, &cfg))
            .expect("serial hmc");
        let (mut q4, mut p4) = (q0.clone(), p0.clone());
        let r4 = pool4
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q4, &mut p4, &cfg))
            .expect("parallel hmc");

        assert_eq!(r1.accept_counts, r4.accept_counts);
        assert_eq!(r1.total_grad_evals, r4.total_grad_evals);
        assert_eq!(r1.accept_rate.to_bits(), r4.accept_rate.to_bits());
        assert_bit_exact_slices("chees gauss q", q1.raw_slice(), q4.raw_slice());
        assert_bit_exact_slices("chees gauss p", p1.raw_slice(), p4.raw_slice());
    }

    // 2. RosenbrockTarget
    {
        let (n, d) = (96, 20);
        let target = RosenbrockTarget {
            dim: d,
            a: 1.0,
            b: 10.0,
        };
        let q0 = init_soa(d, n, 1.0);
        let p0 = SoaParticleBuffer::with_default_align(d, n).expect("p0");
        let cfg = CheesHmcSoaConfig {
            n_steps: 16,
            n_leapfrog: 8,
            step_size: 0.05,
            momentum_persistence: 0.3,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 4242,
            step_offset: 0,
        };
        let (mut q1, mut p1) = (q0.clone(), p0.clone());
        let r1 = pool1
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q1, &mut p1, &cfg))
            .expect("serial rosenbrock");
        let (mut q4, mut p4) = (q0.clone(), p0.clone());
        let r4 = pool4
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q4, &mut p4, &cfg))
            .expect("parallel rosenbrock");

        assert_eq!(r1.accept_counts, r4.accept_counts);
        assert_bit_exact_slices("chees rosenbrock q", q1.raw_slice(), q4.raw_slice());
        assert_bit_exact_slices("chees rosenbrock p", p1.raw_slice(), p4.raw_slice());
    }

    // 3. BimodalGaussianTarget
    {
        let (n, d) = (128, 32);
        let target = BimodalGaussianTarget {
            mode_a: vec![-1.5; d],
            mode_b: vec![1.5; d],
            sigma_a: 0.8,
            sigma_b: 0.9,
            weight_a: 0.35,
        };
        let q0 = init_soa(d, n, 0.0);
        let p0 = SoaParticleBuffer::with_default_align(d, n).expect("p0");
        let cfg = CheesHmcSoaConfig {
            n_steps: 10,
            n_leapfrog: 6,
            step_size: 0.1,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 7373,
            step_offset: 2,
        };
        let (mut q1, mut p1) = (q0.clone(), p0.clone());
        let r1 = pool1
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q1, &mut p1, &cfg))
            .expect("serial bimodal");
        let (mut q4, mut p4) = (q0.clone(), p0.clone());
        let r4 = pool4
            .install(|| run_persistent_chees_hmc_soa(&target, &mut q4, &mut p4, &cfg))
            .expect("parallel bimodal");

        assert_eq!(r1.accept_counts, r4.accept_counts);
        assert_bit_exact_slices("chees bimodal q", q1.raw_slice(), q4.raw_slice());
        assert_bit_exact_slices("chees bimodal p", p1.raw_slice(), p4.raw_slice());
    }
}

#[test]
fn waste_free_smc_bit_exact_serial_vs_multithread_and_carryover_oracle() {
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("1-thread pool");
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("4-thread pool");

    let d = 16;
    let target = BimodalGaussianTarget {
        mode_a: vec![-1.2; d],
        mode_b: vec![1.2; d],
        sigma_a: 0.8,
        sigma_b: 0.8,
        weight_a: 0.4,
    };

    for &(n, m) in &[(256_usize, 64_usize), (128, 128)] {
        let cfg = TemperedSmcSoaConfig {
            n_particles: n,
            n_ancestors: m,
            n_leapfrog: 6,
            step_size: 0.15,
            cess_target_fraction: 0.85,
            max_stages: 8,
            prior_mean: vec![0.0; d],
            prior_std: vec![2.0; d],
            seed: 5511,
        };
        let r1 = pool1
            .install(|| run_waste_free_tempered_smc_soa(&target, &cfg))
            .expect("serial smc");
        let r4 = pool4
            .install(|| run_waste_free_tempered_smc_soa(&target, &cfg))
            .expect("parallel smc");

        assert_eq!(r1.log_z_hat.to_bits(), r4.log_z_hat.to_bits());
        assert_eq!(r1.mean_accept_rate.to_bits(), r4.mean_accept_rate.to_bits());
        assert_bit_exact_slices(
            "smc particles",
            r1.particles.raw_slice(),
            r4.particles.raw_slice(),
        );
    }

    // Verify carry-over multi-step HMC equals naive 1-step-at-a-time re-evaluating HMC bit-for-bit.
    let gauss = make_anisotropic_gaussian(12);
    let q0 = init_soa(12, 64, 0.25);
    let p0 = SoaParticleBuffer::with_default_align(12, 64).expect("p0");
    let k_steps = 5;

    let mut q_carry = q0.clone();
    let mut p_carry = p0.clone();
    let res_carry = run_persistent_chees_hmc_soa(
        &gauss,
        &mut q_carry,
        &mut p_carry,
        &CheesHmcSoaConfig {
            n_steps: k_steps,
            n_leapfrog: 6,
            step_size: 0.15,
            momentum_persistence: 0.0,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 8888,
            step_offset: 1,
        },
    )
    .expect("carry-over HMC");

    let mut q_naive = q0;
    let mut p_naive = p0;
    let mut naive_accepts = vec![0_usize; 64];
    for k in 0..k_steps {
        let r = run_persistent_chees_hmc_soa(
            &gauss,
            &mut q_naive,
            &mut p_naive,
            &CheesHmcSoaConfig {
                n_steps: 1,
                n_leapfrog: 6,
                step_size: 0.15,
                momentum_persistence: 0.0,
                halton_jitter: true,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: 8888,
                step_offset: 1 + (k as u64),
            },
        )
        .expect("naive 1-step HMC");
        for i in 0..64 {
            naive_accepts[i] += r.accept_counts[i];
        }
    }
    assert_eq!(res_carry.accept_counts, naive_accepts);
    assert_bit_exact_slices("carry vs naive q", q_carry.raw_slice(), q_naive.raw_slice());
    assert_bit_exact_slices("carry vs naive p", p_carry.raw_slice(), p_naive.raw_slice());
}

// ============================================================================
// 2. Exact `batch_eval_calls` Lockstep Oracle & Edge Shapes / Dimensions
// ============================================================================

#[test]
fn row_mhmc_edge_dimensions_non_multiple_chunks_and_lockstep_oracle() {
    for &c in &[1_usize, 3, 7, 17, 65] {
        for &d in &[1_usize, 2, 17] {
            for &l in &[2_usize, 8] {
                for &n_steps in &[0_usize, 1, 5] {
                    let target = CountingBatchedOracle::new(make_anisotropic_gaussian(d));
                    let mut q = init_soa(d, c, 0.05);
                    let mut p = SoaParticleBuffer::with_default_align(d, c).expect("p");
                    let cfg = RowMhmcSoaConfig {
                        n_steps,
                        window_len: l,
                        step_size: 0.25,
                        eta: 0.5,
                        inv_mass_diag: Vec::new(),
                        seed: 101 + (c as u64),
                        step_offset: 0,
                    };
                    let out =
                        run_row_mhmc_soa_batched(&target, &mut q, &mut p, &cfg).expect("row-mhmc");
                    let expected_calls = 1 + (n_steps * (l - 1)) as u64;
                    assert_eq!(
                        out.batch_eval_calls, expected_calls,
                        "C={c} D={d} L={l} steps={n_steps}"
                    );
                    assert_eq!(target.calls.load(Ordering::Relaxed), expected_calls);
                    assert_eq!(target.bad_n_active.load(Ordering::Relaxed), 0);
                    assert_eq!(out.chains.len(), c);
                    assert!(out.chains.iter().all(|ch| ch.len() == n_steps));
                    assert!(q.raw_slice().iter().all(|v| v.is_finite()));
                    assert!(p.raw_slice().iter().all(|v| v.is_finite()));
                }
            }
        }
    }

    // High dimension D = 128 with non-power-of-2 C = 17 and C = 65.
    for &c in &[17_usize, 65] {
        let d = 128;
        let target = CountingBatchedOracle::new(make_anisotropic_gaussian(d));
        let mut q = init_soa(d, c, 0.05);
        let mut p = SoaParticleBuffer::with_default_align(d, c).expect("p");
        let cfg = RowMhmcSoaConfig {
            n_steps: 3,
            window_len: 4,
            step_size: 0.15,
            eta: 0.5,
            inv_mass_diag: Vec::new(),
            seed: 128,
            step_offset: 0,
        };
        let out = run_row_mhmc_soa_batched(&target, &mut q, &mut p, &cfg).expect("D=128");
        assert_eq!(out.batch_eval_calls, 1 + 3 * 3);
        assert_eq!(target.calls.load(Ordering::Relaxed), 10);
        assert_eq!(target.bad_n_active.load(Ordering::Relaxed), 0);
    }

    // L = 1 must be rejected cleanly by ROW-MHMC, while n_leapfrog = 1 is valid in ChEES-HMC.
    {
        let target = make_anisotropic_gaussian(2);
        let batched = ScalarAsBatchedTarget(&target);
        let mut q = init_soa(2, 4, 0.0);
        let mut p = SoaParticleBuffer::with_default_align(2, 4).expect("p");
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    window_len: 1,
                    n_steps: 2,
                    ..RowMhmcSoaConfig::default()
                },
            )
            .is_err()
        );
        let res = run_persistent_chees_hmc_soa(
            &target,
            &mut q,
            &mut p,
            &CheesHmcSoaConfig {
                n_steps: 0,
                n_leapfrog: 1,
                ..CheesHmcSoaConfig::default()
            },
        )
        .expect("ChEES n_steps=0 L=1");
        assert_eq!(res.total_grad_evals, 0);
        assert_eq!(res.accept_counts, vec![0; 4]);
    }
}

// ============================================================================
// 3. Bad Conditions: Divergent / OutsideSupport / NaN / -inf Proposals
// ============================================================================

#[test]
fn bad_conditions_outside_support_nan_and_neg_inf_clean_rejection() {
    for emit_nan in [false, true] {
        let target = SupportBoundaryTarget {
            dim: 4,
            bound: 0.5,
            emit_nan,
        };

        // A. ROW-MHMC: huge step size forces proposals outside [-0.5, 0.5] into NaN/-inf.
        // Chains starting inside support must remain finite and valid; zero NaN propagation!
        {
            let batched = ScalarAsBatchedTarget(&target);
            let c = 48; // triggers multi-worker path when dim*c >= 1024? Let's test both C=17 and C=48!
            for &n_chains in &[17_usize, c] {
                let mut q = SoaParticleBuffer::with_default_align(4, n_chains).expect("q");
                for coord in 0..4 {
                    for ch in 0..n_chains {
                        q.set(coord, ch, 0.05 * ((ch % 5) as f64 - 2.0));
                    }
                }
                let q_init = q.clone();
                let mut p = SoaParticleBuffer::with_default_align(4, n_chains).expect("p");
                let cfg = RowMhmcSoaConfig {
                    n_steps: 6,
                    window_len: 6,
                    step_size: 5.0, // guarantees immediate support exit on every ray
                    eta: 0.5,
                    inv_mass_diag: Vec::new(),
                    seed: 666,
                    step_offset: 0,
                };
                let out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &cfg)
                    .expect("ROW-MHMC bad support");
                assert_eq!(out.batch_eval_calls, 1 + 6 * 5);
                assert!(q.raw_slice().iter().all(|v| v.is_finite()));
                assert!(p.raw_slice().iter().all(|v| v.is_finite()));
                // Every particle that stayed in support remains within [-0.5, 0.5].
                for coord in 0..4 {
                    for ch in 0..n_chains {
                        assert!(
                            q.get(coord, ch).abs() <= 0.5 + 1e-12,
                            "escaped support: {}",
                            q.get(coord, ch)
                        );
                    }
                }
                // Even if initial state is OUTSIDE support (all window energies = +inf),
                // ROW-MHMC must stay at origin without NaN propagation!
                let mut q_out = q_init;
                q_out.set(0, 0, 10.0); // chain 0 starts outside support
                let out2 = run_row_mhmc_soa_batched(&batched, &mut q_out, &mut p, &cfg)
                    .expect("ROW-MHMC outside-support init");
                assert_eq!(q_out.get(0, 0), 10.0);
                assert!(
                    out2.chains[0]
                        .iter()
                        .all(|row| row.iter().all(|v| v.is_finite()))
                );
            }
        }

        // B. ChEES-HMC: huge step size drives proposals into NaN/-inf -> 100% clean rejection,
        // exact carry-over of prior valid `q`, zero NaN propagation!
        {
            let n = 80;
            let mut q = SoaParticleBuffer::with_default_align(4, n).expect("q");
            for coord in 0..4 {
                for i in 0..n {
                    q.set(coord, i, 0.02 * ((i % 7) as f64 - 3.0));
                }
            }
            let q_before = q.clone();
            let mut p = SoaParticleBuffer::with_default_align(4, n).expect("p");
            let cfg = CheesHmcSoaConfig {
                n_steps: 8,
                n_leapfrog: 4,
                step_size: 20.0, // forces immediate divergence outside [-0.5, 0.5]
                momentum_persistence: 0.2,
                halton_jitter: false,
                inv_mass_diag: Vec::new(),
                force_precision: ForcePrecisionMode::Fp64,
                seed: 9001,
                step_offset: 0,
            };
            let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
                .expect("ChEES bad support");
            assert!(q.raw_slice().iter().all(|v| v.is_finite()));
            assert!(p.raw_slice().iter().all(|v| v.is_finite()));
            for (i, &acc) in res.accept_counts.iter().enumerate().take(n) {
                if acc == 0 {
                    for coord in 0..4 {
                        assert_eq!(q.get(coord, i).to_bits(), q_before.get(coord, i).to_bits());
                    }
                } else {
                    for coord in 0..4 {
                        assert!(q.get(coord, i).abs() <= 0.5 + 1e-12);
                    }
                }
            }
        }

        // C. WasteFree-SMC: target with tight support boundary -> clean rejection in HMC
        // mutation, finite posterior mean/var, zero NaN propagation!
        if !emit_nan {
            let smc_target = SupportBoundaryTarget {
                dim: 2,
                bound: 2.0,
                emit_nan: false,
            };
            let cfg = TemperedSmcSoaConfig {
                n_particles: 64,
                n_ancestors: 16,
                n_leapfrog: 4,
                step_size: 0.4,
                cess_target_fraction: 0.8,
                max_stages: 6,
                prior_mean: vec![0.0; 2],
                prior_std: vec![0.5; 2],
                seed: 4444,
            };
            let res = run_waste_free_tempered_smc_soa(&smc_target, &cfg)
                .expect("WasteFree-SMC bounded support");
            assert!(res.particles.raw_slice().iter().all(|v| v.is_finite()));
            assert!(res.posterior_mean.iter().all(|v| v.is_finite()));
            assert!(res.posterior_var.iter().all(|v| v.is_finite()));
        }
    }
}

// ============================================================================
// 4. Tiny Cheap Targets (`C=4, D=2`): Verify No Thread-Pool Regression
// ============================================================================

#[test]
fn tiny_targets_stay_fast_and_exact() {
    let target = make_anisotropic_gaussian(2);
    let batched = ScalarAsBatchedTarget(&target);
    let mut q = init_soa(2, 4, 0.1);
    let mut p = SoaParticleBuffer::with_default_align(2, 4).expect("p");
    let t0 = Instant::now();
    let out = run_row_mhmc_soa_batched(
        &batched,
        &mut q,
        &mut p,
        &RowMhmcSoaConfig {
            n_steps: 50,
            window_len: 8,
            step_size: 0.2,
            eta: 0.5,
            inv_mass_diag: vec![1.0; 2],
            seed: 42,
            step_offset: 0,
        },
    )
    .expect("tiny row-mhmc");
    assert_eq!(out.batch_eval_calls, 351);
    assert!(
        t0.elapsed().as_secs_f64() < 1.0,
        "tiny ROW-MHMC unexpectedly slow: {:?}",
        t0.elapsed()
    );

    let mut qh = init_soa(2, 4, 0.2);
    let mut ph = SoaParticleBuffer::with_default_align(2, 4).expect("ph");
    let t1 = Instant::now();
    let resh = run_persistent_chees_hmc_soa(
        &target,
        &mut qh,
        &mut ph,
        &CheesHmcSoaConfig {
            n_steps: 64,
            n_leapfrog: 8,
            step_size: 0.12,
            momentum_persistence: 0.25,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 777,
            step_offset: 0,
        },
    )
    .expect("tiny chees-hmc");
    assert!(resh.accept_rate > 0.5);
    assert!(
        t1.elapsed().as_secs_f64() < 1.0,
        "tiny ChEES-HMC unexpectedly slow: {:?}",
        t1.elapsed()
    );
}

// ============================================================================
// 5. Release Micro-Benchmark Harness (`-- --ignored --nocapture`)
// ============================================================================

#[test]
#[ignore = "manual release benchmark for 10WH Win #8 CPU SoA runtime"]
fn bench_cpu_soa_runtime_10wh() {
    println!("=== 10WH Win #8 CPU SoA Runtime Benchmarks ===");

    // 1. run_row_mhmc_soa_batched
    for &(c, d, steps, l) in &[
        (4_usize, 2_usize, 50_usize, 8_usize),
        (64, 32, 50, 8),
        (256, 64, 50, 8),
        (512, 128, 30, 8),
    ] {
        let target = make_anisotropic_gaussian(d);
        let batched = ScalarAsBatchedTarget(&target);
        let q_init = init_soa(d, c, 0.1);
        let p_init = SoaParticleBuffer::with_default_align(d, c).expect("p");
        let cfg = RowMhmcSoaConfig {
            n_steps: steps,
            window_len: l,
            step_size: 0.2,
            eta: 0.5,
            inv_mass_diag: vec![1.0; d],
            seed: 42,
            step_offset: 0,
        };

        // Warmup + hash capture
        let mut qw = q_init.clone();
        let mut pw = p_init.clone();
        let out_w = run_row_mhmc_soa_batched(&batched, &mut qw, &mut pw, &cfg).expect("row mhmc");
        let mut flat_chains = Vec::with_capacity(c * steps * d);
        for ch in &out_w.chains {
            for row in ch {
                flat_chains.extend_from_slice(row);
            }
        }
        let h_q = fnv1a_f64_slice(qw.raw_slice());
        let h_p = fnv1a_f64_slice(pw.raw_slice());
        let h_c = fnv1a_f64_slice(&flat_chains);

        let trials = if c >= 256 { 3 } else { 7 };
        let mut times_ms = Vec::with_capacity(trials);
        for _ in 0..trials {
            let mut q = q_init.clone();
            let mut p = p_init.clone();
            let t0 = Instant::now();
            let out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &cfg).expect("row mhmc");
            core::hint::black_box(&out);
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times_ms.sort_by(f64::total_cmp);
        let med = times_ms[trials / 2];
        println!(
            "ROW-MHMC C={c:<3} D={d:<3} steps={steps:<2} L={l}: median={med:.3} ms | calls={} move={:.4} | hash(q={h_q:016x}, p={h_p:016x}, c={h_c:016x})",
            out_w.batch_eval_calls, out_w.move_rate
        );
    }

    // 2. run_persistent_chees_hmc_soa
    for &(n, d, steps, lf) in &[
        (4_usize, 2_usize, 64_usize, 8_usize),
        (2048, 64, 64, 8),
        (512, 128, 32, 8),
    ] {
        let target = make_anisotropic_gaussian(d);
        let q_init = init_soa(d, n, 0.2);
        let p_init = SoaParticleBuffer::with_default_align(d, n).expect("p");
        let cfg = CheesHmcSoaConfig {
            n_steps: steps,
            n_leapfrog: lf,
            step_size: 0.12,
            momentum_persistence: 0.25,
            halton_jitter: true,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::Fp64,
            seed: 777,
            step_offset: 0,
        };

        let mut qw = q_init.clone();
        let mut pw = p_init.clone();
        let res_w = run_persistent_chees_hmc_soa(&target, &mut qw, &mut pw, &cfg).expect("hmc");
        let h_q = fnv1a_f64_slice(qw.raw_slice());
        let h_p = fnv1a_f64_slice(pw.raw_slice());

        let trials = if n >= 512 { 3 } else { 7 };
        let mut times_ms = Vec::with_capacity(trials);
        for _ in 0..trials {
            let mut q = q_init.clone();
            let mut p = p_init.clone();
            let t0 = Instant::now();
            let res = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg).expect("hmc");
            core::hint::black_box(&res);
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times_ms.sort_by(f64::total_cmp);
        let med = times_ms[trials / 2];
        println!(
            "ChEES-HMC N={n:<4} D={d:<3} {steps}x{lf}: median={med:.3} ms | acc={:.4} evals={} | hash(q={h_q:016x}, p={h_p:016x})",
            res_w.accept_rate, res_w.total_grad_evals
        );
    }

    // 3. run_waste_free_tempered_smc_soa
    {
        let n = 1024;
        let m = 128;
        let d = 64;
        let target = BimodalGaussianTarget {
            mode_a: vec![-1.0; d],
            mode_b: vec![1.0; d],
            sigma_a: 0.8,
            sigma_b: 0.8,
            weight_a: 0.4,
        };
        let cfg = TemperedSmcSoaConfig {
            n_particles: n,
            n_ancestors: m,
            n_leapfrog: 8,
            step_size: 0.15,
            cess_target_fraction: 0.85,
            max_stages: 15,
            prior_mean: vec![0.0; d],
            prior_std: vec![2.0; d],
            seed: 5000,
        };
        let res_w = run_waste_free_tempered_smc_soa(&target, &cfg).expect("smc");
        let h_q = fnv1a_f64_slice(res_w.particles.raw_slice());
        let h_z = res_w.log_z_hat.to_bits();

        let trials = 3;
        let mut times_ms = Vec::with_capacity(trials);
        for _ in 0..trials {
            let t0 = Instant::now();
            let res = run_waste_free_tempered_smc_soa(&target, &cfg).expect("smc");
            core::hint::black_box(&res);
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        times_ms.sort_by(f64::total_cmp);
        let med = times_ms[trials / 2];
        println!(
            "WasteFree-SMC N={n} M={m} D={d} stages={}: median={med:.3} ms | logZ={:.6} acc={:.4} | hash(q={h_q:016x}, logZ={h_z:016x})",
            res_w.betas.len().saturating_sub(1),
            res_w.log_z_hat,
            res_w.mean_accept_rate
        );
    }
}
