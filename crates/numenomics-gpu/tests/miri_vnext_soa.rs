//! Miri and concurrency verification harness for `numenomics_gpu::vnext_soa`.
//!
//! Exercises lock-free `ScratchSlotPool` acquire/release handoffs across threads,
//! `SoaParticleBuffer` stride/index/overflow contracts, `DoubleFloat` Dekker arithmetic,
//! and `optimal_csir_candidates` saturation guards. Iteration counts are sized for
//! `cargo +nightly miri test` (including `-Zmiri-tree-borrows`).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use numenomics_gpu::device::GpuError;
use numenomics_gpu::vnext_soa::{
    AnisotropicGaussianTarget, CheesHmcSoaConfig, DoubleFloat, ForcePrecisionMode,
    RowMhmcSoaConfig, ScalarAsBatchedTarget, ScratchSlotPool, SoaParticleBuffer,
    TemperedSmcSoaConfig, optimal_csir_candidates, run_persistent_chees_hmc_soa,
    run_row_mhmc_soa_batched, run_waste_free_tempered_smc_soa,
};

#[test]
fn pool_single_thread_exhaust_release_reacquire() {
    for &capacity in &[1_usize, 3, 63, 64, 65, 128, 130] {
        #[allow(clippy::cast_possible_truncation)]
        let pool = ScratchSlotPool::new(capacity, |i| vec![i as u64; 3]);
        assert_eq!(pool.capacity(), capacity);

        let mut guards = Vec::new();
        let mut seen = BTreeSet::new();
        for _ in 0..capacity {
            let mut g = pool.try_acquire().expect("free slot must be found");
            let idx = g.slot_index().expect("pooled guard has an index");
            assert!(g.is_pooled());
            assert!(idx < capacity);
            assert!(seen.insert(idx), "slot {idx} handed out twice");
            assert_eq!(g[0], idx as u64);
            g[1] = 0xDEAD_0000 + idx as u64;
            guards.push(g);
        }
        assert_eq!(seen.len(), capacity);
        assert!(pool.try_acquire().is_none());
        assert_eq!(pool.stats().in_flight, capacity);
        assert_eq!(pool.stats().exhaustions, 1);

        {
            let mut o = pool.acquire_or_overflow(|| vec![7_u64; 3]);
            assert!(!o.is_pooled());
            assert_eq!(o.slot_index(), None);
            o[2] = 1;
            assert_eq!(*o, vec![7, 7, 1]);
        }
        assert_eq!(pool.stats().exhaustions, 2);

        let victim = capacity / 2;
        let pos = guards
            .iter()
            .position(|g| g.slot_index() == Some(victim))
            .unwrap();
        drop(guards.swap_remove(pos));
        assert_eq!(pool.stats().in_flight, capacity - 1);
        let g = pool.try_acquire().expect("released slot is free again");
        assert_eq!(g.slot_index(), Some(victim));
        assert_eq!(g[1], 0xDEAD_0000 + victim as u64);
        drop(g);
        drop(guards);

        let s = pool.stats();
        assert_eq!(s.in_flight, 0);
        assert_eq!(s.peak_in_flight, capacity);
        assert_eq!(s.total_checkouts, capacity + 1);
        let _ = format!("{pool:?}");
    }
}

#[test]
fn pool_capacity_one_handoff_is_race_free() {
    const THREADS: usize = 2;
    const ITERS: usize = 6;
    let pool = Arc::new(ScratchSlotPool::new(1, |_| [0_u64; 4]));
    let successes = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let pool = Arc::clone(&pool);
            let successes = Arc::clone(&successes);
            thread::spawn(move || {
                let mut done = 0;
                while done < ITERS {
                    if let Some(mut g) = pool.try_acquire() {
                        let before = g[0];
                        g[0] = before + 1;
                        g[3] = g[3].wrapping_add(before);
                        done += 1;
                        successes.fetch_add(1, Ordering::Relaxed);
                    } else {
                        thread::yield_now();
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let g = pool.try_acquire().expect("pool is idle after join");
    assert_eq!(g[0], (THREADS * ITERS) as u64);
    assert_eq!(successes.load(Ordering::Relaxed), THREADS * ITERS);
    drop(g);
    let s = pool.stats();
    assert_eq!(s.in_flight, 0);
    assert_eq!(s.peak_in_flight, 1);
}

#[test]
fn pool_contended_stress_small() {
    const THREADS: usize = 4;
    const ITERS: usize = 8;
    const CAPACITY: usize = 2;
    let pool = Arc::new(ScratchSlotPool::new(CAPACITY, |i| vec![i; 4]));
    let overflows = Arc::new(AtomicUsize::new(0));
    let handles: Vec<_> = (0..THREADS)
        .map(|tid| {
            let pool = Arc::clone(&pool);
            let overflows = Arc::clone(&overflows);
            thread::spawn(move || {
                for it in 0..ITERS {
                    let mut g = pool.acquire_or_overflow(|| {
                        overflows.fetch_add(1, Ordering::Relaxed);
                        vec![usize::MAX; 4]
                    });
                    let stamp = tid * 1000 + it;
                    g[0] = stamp;
                    g[3] = stamp ^ 0x55;
                    thread::yield_now();
                    assert_eq!(g[0], stamp);
                    assert_eq!(g[3], stamp ^ 0x55);
                    if let Some(idx) = g.slot_index() {
                        assert!(idx < CAPACITY);
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let s = pool.stats();
    assert_eq!(s.in_flight, 0);
    assert!(s.peak_in_flight <= CAPACITY);
    assert_eq!(
        s.total_checkouts + overflows.load(Ordering::Relaxed),
        THREADS * ITERS
    );
    assert_eq!(s.exhaustions, overflows.load(Ordering::Relaxed));
}

#[test]
fn pool_guard_moves_across_threads() {
    #[allow(clippy::cast_possible_truncation)]
    let pool = ScratchSlotPool::new(2, |i| vec![i as u32; 2]);
    thread::scope(|s| {
        let g0 = pool.try_acquire().unwrap();
        let idx0 = g0.slot_index().unwrap();
        let t = s.spawn(move || {
            let mut g0 = g0;
            g0[1] = 41;
            g0[1] += 1;
            assert_eq!(g0[1], 42);
        });
        let mut seen_handed_back = false;
        for _ in 0..40 {
            if let Some(mut g) = pool.try_acquire() {
                if g.slot_index() == Some(idx0) {
                    assert_eq!(g[1], 42);
                    seen_handed_back = true;
                }
                g[0] = g[0].wrapping_add(1);
            }
            if seen_handed_back {
                break;
            }
            thread::yield_now();
        }
        t.join().unwrap();
    });
    assert_eq!(pool.stats().in_flight, 0);
}

#[test]
fn pool_shared_guard_concurrent_reads() {
    let pool = ScratchSlotPool::new(1, |_| vec![3_u8, 1, 4, 1, 5]);
    let g = pool.try_acquire().unwrap();
    thread::scope(|s| {
        for _ in 0..2 {
            s.spawn(|| {
                let total: u32 = g.iter().map(|&b| u32::from(b)).sum();
                assert_eq!(total, 14);
            });
        }
    });
    drop(g);
}

#[test]
fn pool_forgotten_guard_leaks_slot_only() {
    let pool = ScratchSlotPool::new(2, Box::new);
    let g = pool.try_acquire().unwrap();
    let leaked = g.slot_index().unwrap();
    std::mem::forget(g);
    let g2 = pool.try_acquire().unwrap();
    assert_ne!(g2.slot_index(), Some(leaked));
    assert!(pool.try_acquire().is_none());
    drop(g2);
    assert_eq!(pool.stats().in_flight, 1);
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn soa_stride_index_contract_grid() {
    for &dim in &[1_usize, 2, 5] {
        for &n in &[1_usize, 2, 31, 32, 33, 50] {
            for &align in &[1_usize, 3, 32, 64] {
                let mut soa = SoaParticleBuffer::new(dim, n, align).unwrap();
                let stride = soa.stride();
                assert!(stride >= n && stride % align == 0 && stride < n + align);
                assert_eq!(soa.backing_len(), dim * stride);
                assert_eq!(soa.byte_len(), dim * stride * 8);
                assert_eq!(soa.raw_slice().len(), dim * stride);

                let base = soa.raw_slice().as_ptr().addr();
                let mut seen = BTreeSet::new();
                for d in 0..dim {
                    assert_eq!(soa.coord_slice(d).len(), n);
                    assert_eq!(soa.coord_padded_slice(d).len(), stride);
                    assert_eq!(soa.coord_slice(d).as_ptr().addr(), base + 8 * d * stride);
                    for p in 0..n {
                        let idx = soa.index(d, p);
                        assert!(idx < dim * stride);
                        assert!(seen.insert(idx));
                        #[allow(clippy::cast_precision_loss)]
                        soa.set(d, p, (idx as f64) + 0.5);
                    }
                }
                for d in 0..dim {
                    for p in 0..n {
                        #[allow(clippy::cast_precision_loss)]
                        let want = (soa.index(d, p) as f64) + 0.5;
                        assert!(
                            (soa.get(d, p) - want).abs() == 0.0
                                && (soa.coord_slice(d)[p] - want).abs() == 0.0
                        );
                    }
                    assert!(
                        soa.coord_padded_slice(d)[n..]
                            .iter()
                            .all(|&x| x.to_bits() == 0)
                    );
                    soa.coord_slice_mut(d)[0] += 1.0;
                }

                let mut row = vec![0.0; dim];
                soa.read_particle(n - 1, &mut row).unwrap();
                soa.write_particle(0, &row).unwrap();
                assert!(matches!(
                    soa.read_particle(n, &mut row),
                    Err(GpuError::RowOutOfBounds { .. })
                ));
                assert!(matches!(
                    soa.write_particle(0, &row[1..]),
                    Err(GpuError::ShapeMismatch { .. })
                ));

                let aos = soa.to_aos();
                let back = SoaParticleBuffer::from_aos(&aos, n, dim, align).unwrap();
                assert_eq!(back, soa);
                let f32s = soa.to_f32_soa();
                let mut dst = vec![0.0_f32; f32s.len()];
                soa.write_f32_soa_into(&mut dst);
                assert_eq!(dst, f32s);
                assert_eq!(soa.coord_means().len(), dim);
                assert_eq!(soa.coord_vars().len(), dim);
            }
        }
    }
}

#[test]
fn soa_new_rejects_arithmetic_and_byte_len_overflow() {
    assert!(matches!(
        SoaParticleBuffer::new(0, 4, 32),
        Err(GpuError::ZeroSizedBuffer { .. })
    ));
    assert!(matches!(
        SoaParticleBuffer::new(4, 0, 32),
        Err(GpuError::ZeroSizedBuffer { .. })
    ));
    assert!(matches!(
        SoaParticleBuffer::new(4, 4, 0),
        Err(GpuError::InvalidLaunchShape(_))
    ));
    assert!(matches!(
        SoaParticleBuffer::new(1, usize::MAX - 3, 32),
        Err(GpuError::LaunchDimensionOverflow { .. })
    ));
    assert!(matches!(
        SoaParticleBuffer::new(usize::MAX / 2, 64, 32),
        Err(GpuError::LaunchDimensionOverflow { .. })
    ));
    // `dim * stride` fits in usize, `dim * stride * 8` exceeds isize::MAX -> clean Err, no panic.
    assert!(matches!(
        SoaParticleBuffer::new(1 << 31, 1 << 30, 32),
        Err(GpuError::LaunchDimensionOverflow { .. })
    ));
    assert!(matches!(
        SoaParticleBuffer::from_aos(&[0.0; 5], 2, 3, 32),
        Err(GpuError::ShapeMismatch { .. })
    ));
}

struct XorShift(u64);
impl XorShift {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        #[allow(clippy::cast_precision_loss)]
        let m = 1.0 + ((self.0 >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
        let e = (self.0 >> 3) % 41;
        let scale = f64::from_bits((1023 - 20 + e) << 52);
        let s = if self.0 & 1 == 0 { 1.0 } else { -1.0 };
        s * m * scale
    }
}

#[test]
fn dekker_ops_accuracy_and_normalization() {
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let (mut worst_add, mut worst_mul, mut worst_div, mut worst_rt) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for _ in 0..100 {
        let (a, b) = (rng.next_f64(), rng.next_f64());
        let (da, db) = (DoubleFloat::from_f64(a), DoubleFloat::from_f64(b));
        worst_rt = worst_rt.max(((da.to_f64() - a) / a).abs());

        let sum = da + db;
        let dif = da - db;
        let prd = da * db;
        let quo = da / db;
        for r in [da, db, sum, dif, prd, quo] {
            assert_eq!((r.hi + r.lo).to_bits(), r.hi.to_bits());
        }
        let scale = a.abs() + b.abs();
        worst_add = worst_add.max((sum.to_f64() - (a + b)).abs() / scale);
        worst_add = worst_add.max((dif.to_f64() - (a - b)).abs() / scale);
        worst_mul = worst_mul.max(((prd.to_f64() - a * b) / (a * b)).abs());
        worst_div = worst_div.max(((quo.to_f64() - a / b) / (a / b)).abs());
    }
    assert!(worst_rt <= 6e-14 && worst_add <= 6e-14 && worst_mul <= 6e-14 && worst_div <= 6e-14);
}

#[test]
fn csir_candidates_ordinary_guards_and_saturation() {
    assert_eq!(optimal_csir_candidates(0.0, 2.0, 1, 1.0), 3);
    assert_eq!(optimal_csir_candidates(3.0, 4.0, 1, 1.0), 7);
    assert_eq!(optimal_csir_candidates(0.5, 100.0, 10, 0.25), 12);
    for (chi2, c_phi, n, c_block) in [
        (f64::NAN, 1.0, 1, 1.0),
        (f64::INFINITY, 1.0, 1, 1.0),
        (1.0, f64::INFINITY, 1, 1.0),
        (1.0, 0.0, 1, 1.0),
        (1.0, 1.0, 0, 1.0),
        (1.0, 1.0, 1, 0.0),
        (1.0, f64::NAN, 1, 1.0),
        (1.0, 1.0, 1, f64::NAN),
    ] {
        assert_eq!(optimal_csir_candidates(chi2, c_phi, n, c_block), 2);
    }
    // Extreme finite cost ratios saturate cleanly to usize::MAX without overflow panic.
    assert_eq!(optimal_csir_candidates(0.0, 1e300, 1, 1e-300), usize::MAX);
    assert_eq!(optimal_csir_candidates(1e20, 1e20, 1, 1.0), usize::MAX);
}

#[test]
fn cpu_soa_kernels_miri_soundness() {
    // 1. Batched ROW-MHMC (serial path, non-multiple-of-align C=3, D=2).
    let gauss = AnisotropicGaussianTarget {
        mean: vec![0.25, -0.5],
        inv_var: vec![1.0, 2.0],
    };
    let batched = ScalarAsBatchedTarget(&gauss);
    let mut q = SoaParticleBuffer::with_default_align(2, 3).unwrap();
    let mut p = SoaParticleBuffer::with_default_align(2, 3).unwrap();
    for c in 0..3 {
        q.set(0, c, 0.1 * f64::from(u32::try_from(c).unwrap()));
        q.set(1, c, -0.2);
    }
    let row_cfg = RowMhmcSoaConfig {
        n_steps: 2,
        window_len: 3,
        step_size: 0.25,
        eta: 0.5,
        inv_mass_diag: vec![1.0, 0.5],
        seed: 17,
        step_offset: 0,
    };
    let row_out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &row_cfg).unwrap();
    assert_eq!(row_out.batch_eval_calls, 1 + 2 * 2);
    assert!(q.raw_slice().iter().all(|v| v.is_finite()));
    assert!(p.raw_slice().iter().all(|v| v.is_finite()));

    // 2. Persistent ChEES-HMC (Fp64 + MixedFp32ForcesDoubleFloatMh).
    for mode in [
        ForcePrecisionMode::Fp64,
        ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
    ] {
        let mut qh = SoaParticleBuffer::with_default_align(2, 4).unwrap();
        let mut ph = SoaParticleBuffer::with_default_align(2, 4).unwrap();
        let hmc_cfg = CheesHmcSoaConfig {
            n_steps: 2,
            n_leapfrog: 2,
            step_size: 0.15,
            momentum_persistence: 0.2,
            halton_jitter: true,
            inv_mass_diag: vec![1.0, 0.5],
            force_precision: mode,
            seed: 29,
            step_offset: 0,
        };
        let res = run_persistent_chees_hmc_soa(&gauss, &mut qh, &mut ph, &hmc_cfg).unwrap();
        assert!(res.final_means.iter().all(|v| v.is_finite()));
    }

    // 3. Waste-Free Tempered SMC (TemperedTarget fused prior + chain_len=2 carry-over).
    let smc_cfg = TemperedSmcSoaConfig {
        n_particles: 8,
        n_ancestors: 4,
        n_leapfrog: 2,
        step_size: 0.2,
        cess_target_fraction: 0.85,
        max_stages: 2,
        prior_mean: vec![0.0, 0.0],
        prior_std: vec![1.5, 1.5],
        seed: 31,
    };
    let smc_res = run_waste_free_tempered_smc_soa(&gauss, &smc_cfg).unwrap();
    assert!(smc_res.log_z_hat.is_finite());
    assert!(smc_res.particles.raw_slice().iter().all(|v| v.is_finite()));
}

#[test]
fn pool_row_mhmc_scoped_workers_miri_soundness() {
    // Directly exercises the persistent scoped atomic-epoch worker pool in
    // `run_row_mhmc_soa_batched` under both Stacked Borrows and Tree Borrows (`pool_` filter).
    let d = 32;
    let c = 32;
    let gauss = AnisotropicGaussianTarget {
        mean: vec![0.1; d],
        inv_var: vec![1.0; d],
    };
    let batched = ScalarAsBatchedTarget(&gauss);
    let mut q = SoaParticleBuffer::with_default_align(d, c).unwrap();
    let mut p = SoaParticleBuffer::with_default_align(d, c).unwrap();
    let cfg = RowMhmcSoaConfig {
        n_steps: 1,
        window_len: 2,
        step_size: 0.1,
        eta: 0.5,
        inv_mass_diag: Vec::new(),
        seed: 77,
        step_offset: 0,
    };
    // Directly calls `run_row_mhmc_soa_batched` at `C=32, D=32`, which engages 2 scoped
    // OS worker threads + atomic-epoch barrier + RwLock/Mutex tiles without Rayon.
    let out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &cfg).unwrap();
    assert_eq!(out.batch_eval_calls, 2);
    assert!(q.raw_slice().iter().all(|v| v.is_finite()));
    assert!(p.raw_slice().iter().all(|v| v.is_finite()));
}
