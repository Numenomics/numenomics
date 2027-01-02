use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::log_sum_exp;

use super::batched_hmc::is_chees_transition_divergent;
use super::smc_csir::{select_categorical_from_weights, systematic_resample_from_log_weights};
#[cfg(feature = "vulkan")]
use super::vulkan_runtime::{
    BlockCsirGpuScratchSlot, CSIR_WGSL_EXTINCTION_SENTINEL, CheesHmcGpuScratchSlot,
    get_or_init_vulkan_soa_runtime, validate_csir_wgpu_blocks_not_extinct,
};
use super::*;
use crate::device::GpuError;

#[cfg(test)]
mod row_mhmc_soa_tests {
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::needless_range_loop
    )]
    use super::*;
    use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

    /// Counting wrapper proving lockstep oracle accounting (`n_active == C` every call).
    struct CountingTarget<'a> {
        inner: ScalarAsBatchedTarget<'a, AnisotropicGaussianTarget>,
        calls: AtomicU64,
        bad_n_active: AtomicUsize,
    }

    impl BatchedSoaTarget for CountingTarget<'_> {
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
            self.calls.fetch_add(1, AtomicOrdering::Relaxed);
            if n_active != q.n_particles() {
                self.bad_n_active.fetch_add(1, AtomicOrdering::Relaxed);
            }
            self.inner
                .eval_grad_batch_soa(q, n_active, logp_out, grad_out);
        }
    }

    fn gaussian_fixture(c: usize) -> (AnisotropicGaussianTarget, Vec<f64>, Vec<f64>) {
        let mean = vec![0.4, -0.7, 0.2, 1.1];
        let var = vec![0.49, 1.0, 2.25, 0.16];
        let inv_var: Vec<f64> = var.iter().map(|v| 1.0 / v).collect();
        let target = AnisotropicGaussianTarget {
            mean: mean.clone(),
            inv_var,
        };
        let mut q = SoaParticleBuffer::with_default_align(4, c).expect("q buffer");
        for p in 0..c {
            let mut rng = Substream::new(9, PhaseDomain::Production, p as u32, 0);
            for coord in 0..4 {
                q.set(
                    coord,
                    p,
                    mean[coord] + 0.1 * var[coord].sqrt() * rng.normal_f64(),
                );
            }
        }
        (target, mean, var)
    }

    #[test]
    fn row_mhmc_soa_batch_calls_exact_across_32_chains() {
        let (target, _, _) = gaussian_fixture(32);
        let counting = CountingTarget {
            inner: ScalarAsBatchedTarget(&target),
            calls: AtomicU64::new(0),
            bad_n_active: AtomicUsize::new(0),
        };
        let mut q = SoaParticleBuffer::with_default_align(4, 32).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(4, 32).expect("p");
        for particle in 0..32 {
            for coord in 0..4 {
                q.set(coord, particle, 0.05 * (particle + coord) as f64);
            }
        }
        let cfg = RowMhmcSoaConfig {
            n_steps: 23,
            window_len: 6,
            step_size: 0.6,
            eta: 0.5,
            inv_mass_diag: vec![0.49, 1.0, 2.25, 0.16],
            seed: 7,
            step_offset: 0,
        };
        let out = run_row_mhmc_soa_batched(&counting, &mut q, &mut p, &cfg).expect("row mhmc soa");
        let expected = 1 + (cfg.n_steps * (cfg.window_len - 1)) as u64;
        assert_eq!(out.batch_eval_calls, expected);
        assert_eq!(counting.calls.load(AtomicOrdering::Relaxed), expected);
        assert_eq!(counting.bad_n_active.load(AtomicOrdering::Relaxed), 0);
        assert_eq!(out.chains.len(), 32);
        assert!(out.chains.iter().all(|ch| ch.len() == cfg.n_steps));
        assert!(
            out.move_rate > 0.0 && out.move_rate <= 1.0,
            "move_rate {}",
            out.move_rate
        );
    }

    #[test]
    fn row_mhmc_soa_stationarity_on_anisotropic_gaussian() {
        let (target, mean, var) = gaussian_fixture(32);
        let batched = ScalarAsBatchedTarget(&target);
        let mut q = SoaParticleBuffer::with_default_align(4, 32).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(4, 32).expect("p");
        for particle in 0..32 {
            for coord in 0..4 {
                q.set(coord, particle, mean[coord]);
            }
        }
        let cfg = RowMhmcSoaConfig {
            n_steps: 3000,
            window_len: 8,
            step_size: 0.85,
            eta: 0.5,
            inv_mass_diag: var.clone(),
            seed: 2026,
            step_offset: 0,
        };
        let out = run_row_mhmc_soa_batched(&batched, &mut q, &mut p, &cfg).expect("row mhmc soa");
        assert_eq!(
            out.batch_eval_calls,
            1 + (cfg.n_steps * (cfg.window_len - 1)) as u64
        );
        let burn = 200;
        for coord in 0..4 {
            let draws: Vec<f64> = out
                .chains
                .iter()
                .flat_map(|ch| ch[burn..].iter().map(move |row| row[coord]))
                .collect();
            let n = draws.len() as f64;
            let m: f64 = draws.iter().sum::<f64>() / n;
            let v: f64 = draws.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
            assert!(
                (m - mean[coord]).abs() < 0.08,
                "coord {coord}: mean {m} vs {}",
                mean[coord]
            );
            assert!(
                ((v - var[coord]) / var[coord]).abs() < 0.12,
                "coord {coord}: var {v} vs {}",
                var[coord]
            );
        }
    }

    #[test]
    fn scalar_adapter_evaluates_only_the_active_prefix() {
        let (target, _, _) = gaussian_fixture(8);
        let batched = ScalarAsBatchedTarget(&target);
        let mut q = SoaParticleBuffer::with_default_align(4, 8).expect("q");
        for particle in 0..8 {
            for coord in 0..4 {
                q.set(coord, particle, 0.3 * (particle + coord) as f64);
            }
        }
        let mut grad = SoaParticleBuffer::with_default_align(4, 8).expect("grad");
        for coord in 0..4 {
            grad.coord_slice_mut(coord).fill(99.0);
        }
        let mut lp = vec![123.0; 8];
        batched.eval_grad_batch_soa(&q, 3, &mut lp, &mut grad);
        for p in 0..3 {
            let mut row = vec![0.0; 4];
            q.read_particle(p, &mut row).expect("row");
            let expected_lp: f64 = target.log_norm()
                - 0.5
                    * row
                        .iter()
                        .zip(&target.inv_var)
                        .zip(&target.mean)
                        .map(|((x, iv), mu)| iv * (x - mu).powi(2))
                        .sum::<f64>();
            assert!(
                (lp[p] - expected_lp).abs() < 1e-12,
                "lp[{p}] {} vs {expected_lp}",
                lp[p]
            );
            for coord in 0..4 {
                let expected_g = -target.inv_var[coord] * (row[coord] - target.mean[coord]);
                assert!((grad.get(coord, p) - expected_g).abs() < 1e-12);
            }
        }
        for p in 3..8 {
            assert_eq!(lp[p], 123.0);
            for coord in 0..4 {
                assert_eq!(grad.get(coord, p), 99.0);
            }
        }
    }

    #[test]
    fn row_mhmc_soa_rejects_invalid_config() {
        let (target, _, _) = gaussian_fixture(4);
        let batched = ScalarAsBatchedTarget(&target);
        let base = RowMhmcSoaConfig {
            n_steps: 4,
            window_len: 4,
            step_size: 0.5,
            eta: 0.5,
            inv_mass_diag: vec![1.0; 4],
            seed: 1,
            step_offset: 0,
        };
        let fresh = || {
            (
                SoaParticleBuffer::with_default_align(4, 4).expect("q"),
                SoaParticleBuffer::with_default_align(4, 4).expect("p"),
            )
        };
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    window_len: 1,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    eta: 1.0,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    step_size: 0.0,
                    ..base.clone()
                },
            )
            .is_err()
        );
        let (mut q, mut p) = fresh();
        assert!(
            run_row_mhmc_soa_batched(
                &batched,
                &mut q,
                &mut p,
                &RowMhmcSoaConfig {
                    inv_mass_diag: vec![1.0; 3],
                    ..base
                }
            )
            .is_err()
        );
    }
}

#[cfg(test)]
mod weight_extinction_tests {
    use super::*;

    struct ConstantLogpTarget {
        dim: usize,
        logp: f64,
    }

    impl SoaTarget for ConstantLogpTarget {
        fn dim(&self) -> usize {
            self.dim
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            logp_out[..q.n_particles()].fill(self.logp);
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    struct SingleBadParticleTarget {
        dim: usize,
        bad_particle: usize,
        bad_logp: f64,
    }

    impl SoaTarget for SingleBadParticleTarget {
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
                if p == self.bad_particle {
                    *lp_slot = self.bad_logp;
                } else {
                    let mut lp = 0.0;
                    for coord in 0..self.dim {
                        let x = q.get(coord, p);
                        lp -= 0.5 * x * x;
                    }
                    *lp_slot = lp;
                }
            }
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    fn base_csir_config(
        n_blocks: usize,
        n_candidates: usize,
        block_dim: usize,
    ) -> BlockCsirSoaConfig {
        BlockCsirSoaConfig {
            n_blocks,
            n_candidates,
            block_dim,
            proposal_means: vec![0.0; n_blocks * block_dim],
            proposal_stds: vec![1.0; n_blocks * block_dim],
            seed: 42,
            step_idx: 0,
        }
    }

    fn base_smc_config(dim: usize) -> TemperedSmcSoaConfig {
        TemperedSmcSoaConfig {
            n_particles: 16,
            n_ancestors: 4,
            n_leapfrog: 2,
            step_size: 0.1,
            cess_target_fraction: 0.5,
            max_stages: 8,
            prior_mean: vec![0.0; dim],
            prior_std: vec![1.0; dim],
            seed: 42,
        }
    }

    #[test]
    fn block_csir_all_neg_inf_weights_fails_closed() {
        let cfg = base_csir_config(4, 8, 2);
        let err = run_batched_block_csir_soa(&cfg, None, |_, _, _| f64::NEG_INFINITY)
            .expect_err("all -inf log-weights must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 0")),
            "expected deterministic WeightExtinction on block 0, got {err:?}"
        );
    }

    #[test]
    fn block_csir_single_extinct_block_fails_closed() {
        let cfg = base_csir_config(4, 8, 2);
        let err = run_batched_block_csir_soa(&cfg, None, |block_i, flat, proposals| {
            if block_i == 2 {
                f64::NEG_INFINITY
            } else {
                let x0 = proposals.get(0, flat);
                let x1 = proposals.get(1, flat);
                -0.5 * (x0 * x0 + x1 * x1)
            }
        })
        .expect_err("single extinct block must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 2")),
            "expected WeightExtinction on block 2, got {err:?}"
        );
    }

    #[test]
    fn block_csir_nan_or_pos_inf_weight_fails_closed() {
        let cfg = base_csir_config(2, 4, 1);
        for bad in [f64::NAN, f64::INFINITY] {
            let err = run_batched_block_csir_soa(&cfg, None, |block_i, flat, proposals| {
                if block_i == 1 && flat == 5 {
                    bad
                } else {
                    let x = proposals.get(0, flat);
                    -0.5 * x * x
                }
            })
            .expect_err("non-finite weight must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
                "expected WeightExtinction on block 1 for {bad}, got {err:?}"
            );
        }
    }

    #[test]
    fn block_csir_conditional_all_neg_inf_fails_closed() {
        let cfg = base_csir_config(3, 4, 2);
        let mut incumbent = SoaParticleBuffer::with_default_align(2, 3).expect("incumbent");
        for b in 0..3 {
            incumbent.set(0, b, 0.25);
            incumbent.set(1, b, -0.5);
        }
        let err = run_batched_block_csir_soa(&cfg, Some(&incumbent), |_, _, _| f64::NEG_INFINITY)
            .expect_err("all -inf conditional weights must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 0")),
            "expected WeightExtinction on block 0, got {err:?}"
        );
    }

    #[test]
    fn block_csir_conditional_finite_incumbent_all_neg_inf_fresh_stays_valid() {
        let cfg = base_csir_config(3, 4, 2);
        let mut incumbent = SoaParticleBuffer::with_default_align(2, 3).expect("incumbent");
        for (b, scale) in [1.0_f64, 2.0, 3.0].into_iter().enumerate() {
            incumbent.set(0, b, 0.25 * scale);
            incumbent.set(1, b, -0.5 * scale);
        }
        let res =
            run_batched_block_csir_soa(&cfg, Some(&incumbent), |_block_i, flat, proposals| {
                if flat % cfg.n_candidates == 0 {
                    let x0 = proposals.get(0, flat);
                    let x1 = proposals.get(1, flat);
                    -0.5 * (x0 * x0 + x1 * x1)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .expect("finite incumbent with all -inf fresh proposals should remain valid");
        for b in 0..3 {
            assert_eq!(res.selected_indices[b], 0);
            assert_eq!(res.block_log_z[b], f64::NEG_INFINITY);
            assert!((res.block_ess[b] - 1.0).abs() < 1e-12);
            for coord in 0..2 {
                let expected = incumbent.get(coord, b);
                assert!((res.resampled_draws.get(coord, b) - expected).abs() < 1e-12);
                assert!((res.rb_means.get(coord, b) - expected).abs() < 1e-12);
                assert!(res.rb_vars.get(coord, b).is_finite());
                assert!(res.rb_vars.get(coord, b).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn waste_free_tempered_smc_all_neg_inf_weights_fails_closed() {
        let target = ConstantLogpTarget {
            dim: 2,
            logp: f64::NEG_INFINITY,
        };
        let cfg = base_smc_config(2);
        let err = run_waste_free_tempered_smc_soa(&target, &cfg)
            .expect_err("all -inf target logp must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("stage 0")),
            "expected WeightExtinction at stage 0, got {err:?}"
        );
    }

    #[test]
    fn waste_free_tempered_smc_nan_or_pos_inf_weight_fails_closed() {
        let cfg = base_smc_config(2);
        for bad in [f64::NAN, f64::INFINITY] {
            let target = SingleBadParticleTarget {
                dim: 2,
                bad_particle: 3,
                bad_logp: bad,
            };
            let err = run_waste_free_tempered_smc_soa(&target, &cfg)
                .expect_err("non-finite target logp must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("stage 0")),
                "expected WeightExtinction at stage 0 for {bad}, got {err:?}"
            );
        }
    }

    #[test]
    fn csir_cdf_selection_u_zero_skips_neg_inf_candidate_zero() {
        // Candidate 0 is -inf (zero weight); strict `u < cdf` must skip it even at u == 0.0.
        let log_w = [f64::NEG_INFINITY, 0.0, 0.0];
        let norm_w = [0.0, 0.5, 0.5];
        assert_eq!(select_categorical_from_weights(&log_w, &norm_w, 0.0), 1);

        // Multiple leading -inf candidates must all be skipped at u == 0.0.
        let log_w_multi = [f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY];
        let norm_w_multi = [0.0, 0.0, 1.0, 0.0];
        assert_eq!(
            select_categorical_from_weights(&log_w_multi, &norm_w_multi, 0.0),
            2
        );
    }

    #[test]
    fn csir_cdf_selection_cdf_rounding_never_selects_neg_inf_last_candidate() {
        // Simulate floating-point CDF rounding where normalized weights sum to < 1.0
        // and candidate K - 1 has log-weight -inf.
        let log_w = [0.0, 0.0, f64::NEG_INFINITY];
        let norm_w = [0.5 - 1e-16, 0.5 - 1e-16, 0.0];
        let sum: f64 = norm_w.iter().sum();
        assert!(sum < 1.0, "test precondition: rounded CDF sum < 1.0");
        let u_in_rounding_gap = f64::midpoint(sum, 1.0);
        assert!(u_in_rounding_gap > sum && u_in_rounding_gap < 1.0);
        assert_eq!(
            select_categorical_from_weights(&log_w, &norm_w, u_in_rounding_gap),
            1,
            "must fall back to last_finite_idx (1), never -inf candidate K-1 (2)"
        );
        // Also verify interior -inf candidate is skipped when u hits exact boundary.
        let log_w_mid = [0.0, f64::NEG_INFINITY, 0.0];
        let norm_w_mid = [0.5, 0.0, 0.5];
        assert_eq!(
            select_categorical_from_weights(&log_w_mid, &norm_w_mid, 0.5),
            2
        );
    }

    #[test]
    fn smc_systematic_resampling_u_zero_and_tail_neg_inf_never_selected() {
        // Particle 0 and particle N - 1 are both -inf; neither u0 == 0.0 nor u near 1.0
        // may ever select a -inf particle.
        let log_w = [
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
            0.0,
            f64::NEG_INFINITY,
        ];
        let lse = log_sum_exp(&log_w);
        let mut cdf = vec![0.0; log_w.len()];
        let mut ancestors = vec![0_usize; 4];

        // u0 == 0.0 -> u = [0.0, 0.25, 0.5, 0.75]
        systematic_resample_from_log_weights(&log_w, lse, 0.0, &mut cdf, &mut ancestors);
        assert_eq!(ancestors, vec![1, 1, 3, 3]);
        assert!(ancestors.iter().all(|&idx| log_w[idx].is_finite()));

        // u0 very close to 1.0 -> last u = (1 - 1e-16 + 3) / 4 = 1 - 2.5e-17
        let u0_near_one = 1.0 - f64::EPSILON;
        systematic_resample_from_log_weights(&log_w, lse, u0_near_one, &mut cdf, &mut ancestors);
        assert!(
            ancestors.iter().all(|&idx| log_w[idx].is_finite()),
            "selected -inf ancestor near u=1.0: {ancestors:?}"
        );
        assert_eq!(*ancestors.last().expect("non-empty"), 3);

        // Real f64 LSE rounding case: 3 equal finite weights (1/3 each) + trailing -inf.
        let log_w_thirds = [0.0, 0.0, 0.0, f64::NEG_INFINITY];
        let lse_thirds = log_sum_exp(&log_w_thirds);
        let mut cdf_thirds = vec![0.0; 4];
        let mut anc_thirds = vec![0_usize; 1];
        systematic_resample_from_log_weights(
            &log_w_thirds,
            lse_thirds,
            1.0 - f64::EPSILON,
            &mut cdf_thirds,
            &mut anc_thirds,
        );
        assert_eq!(anc_thirds, vec![2]);
    }

    #[test]
    fn block_csir_end_to_end_never_selects_neg_inf_boundary_candidates() {
        let mut cfg = base_csir_config(64, 4, 1);
        for seed in 0..8_u64 {
            cfg.seed = seed;
            let res = run_batched_block_csir_soa(&cfg, None, |_block_i, flat, _props| {
                let k = flat % 4;
                if k == 0 || k == 3 {
                    f64::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .expect("CSIR with finite middle candidates must succeed");
            for (b, &sel) in res.selected_indices.iter().enumerate() {
                assert!(
                    sel == 1 || sel == 2,
                    "seed={seed} block={b} selected -inf candidate {sel}"
                );
            }
        }
    }

    #[cfg(feature = "vulkan")]
    struct CountingGaussian {
        inner: AnisotropicGaussianTarget,
        eval_calls: core::sync::atomic::AtomicUsize,
    }

    #[cfg(feature = "vulkan")]
    impl SoaTarget for CountingGaussian {
        fn dim(&self) -> usize {
            self.inner.dim()
        }

        fn eval_soa(
            &self,
            q: &SoaParticleBuffer,
            logp_out: &mut [f64],
            grad_out: &mut SoaParticleBuffer,
        ) {
            self.eval_calls
                .fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            self.inner.eval_soa(q, logp_out, grad_out);
        }

        fn gpu_target_spec(&self) -> Option<GpuSoaTargetSpec> {
            self.inner.gpu_target_spec()
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_soa_pipeline_cache_scratch_pool_and_skip_pre_gpu_eval_soa() {
        use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }

        // 1. Verify VulkanSoaRuntime shares the exact same VulkanComputeContext device as
        //    `device::vulkan::get_or_init_default_vulkan_context()`.
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");
        let shared_ctx = crate::device::vulkan::get_or_init_default_vulkan_context()
            .expect("default vulkan context");
        assert!(
            std::sync::Arc::ptr_eq(&runtime.ctx, &shared_ctx),
            "vnext_soa must share the discrete-GPU-ranked VulkanComputeContext"
        );

        // 2. Verify skipping wasted pre-GPU CPU `target.eval_soa` on the Vulkan GPU fast path.
        let target = CountingGaussian {
            inner: AnisotropicGaussianTarget {
                mean: vec![0.5, -0.25],
                inv_var: vec![1.0, 2.0],
            },
            eval_calls: AtomicUsize::new(0),
        };
        let cfg = CheesHmcSoaConfig {
            n_steps: 4,
            n_leapfrog: 4,
            step_size: 0.1,
            momentum_persistence: 0.0,
            halton_jitter: false,
            inv_mass_diag: Vec::new(),
            force_precision: ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
            seed: 99,
            step_offset: 0,
        };
        let mut q = SoaParticleBuffer::with_default_align(2, 64).expect("q");
        let mut p = SoaParticleBuffer::with_default_align(2, 64).expect("p");

        let res1 = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("first GPU HMC call");
        assert!(res1.executed_on_device);
        assert!(
            res1.predicted_f32_roundoff_err.is_nan(),
            "GPU fast path must report NaN (not fake 0.0) when pre-GPU eval_soa is skipped"
        );
        assert!(
            !allow_f32_forces(res1.predicted_f32_roundoff_err, 1.0),
            "unevaluated NaN predicted_f32_roundoff_err must fail closed under allow_f32_forces"
        );
        assert_eq!(
            target.eval_calls.load(AtomicOrdering::Relaxed),
            0,
            "pre-GPU CPU target.eval_soa must be skipped on the Vulkan GPU fast path"
        );

        let checkouts_after_1 = runtime.chees_hmc().scratch_pool.stats().total_checkouts;
        let res2 = run_persistent_chees_hmc_soa(&target, &mut q, &mut p, &cfg)
            .expect("second GPU HMC call");
        assert!(res2.executed_on_device);
        assert_eq!(target.eval_calls.load(AtomicOrdering::Relaxed), 0);
        assert!(runtime.chees_hmc().scratch_pool.stats().total_checkouts > checkouts_after_1);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn vulkan_soa_scratch_slots_reuse_buffers_and_wgsl_csir_skips_neg_inf() {
        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");

        // 1. Steady-state ScratchSlotPool buffer reuse & geometric growth.
        let mut hmc_slot = CheesHmcGpuScratchSlot::default();
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                512,
                512,
                16,
                512,
            )
            .expect("initial HMC slot alloc");
        let initial_hmc_allocs = hmc_slot.alloc_count;
        assert_eq!(initial_hmc_allocs, 12);
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                512,
                512,
                16,
                512,
            )
            .expect("steady-state HMC slot reuse");
        assert_eq!(
            hmc_slot.alloc_count, initial_hmc_allocs,
            "steady-state HMC dispatch must perform zero GPU buffer reallocations"
        );
        hmc_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                700,
                700,
                16,
                512,
            )
            .expect("geometric HMC slot growth");
        assert!(
            hmc_slot.q_buf.as_ref().expect("q_buf").capacity >= 1024,
            "HMC scratch buffers must grow geometrically (>= 2x)"
        );

        let mut csir_slot = BlockCsirGpuScratchSlot::default();
        csir_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                256,
                256,
                64,
                64,
                64,
                64,
            )
            .expect("initial CSIR slot alloc");
        let initial_csir_allocs = csir_slot.alloc_count;
        assert_eq!(initial_csir_allocs, 10);
        csir_slot
            .ensure_buffers(
                runtime.ctx.device(),
                runtime.ctx.limits(),
                256,
                256,
                64,
                64,
                64,
                64,
            )
            .expect("steady-state CSIR slot reuse");
        assert_eq!(
            csir_slot.alloc_count, initial_csir_allocs,
            "steady-state CSIR dispatch must perform zero GPU buffer reallocations"
        );

        // 2. WGSL CSIR resampling never selects -inf at u == 0.0 or u near 1.0 (#333).
        let mut props = SoaParticleBuffer::with_default_align(1, 2 * 4).expect("props");
        for i in 0_u32..8 {
            props.set(0, i as usize, f64::from(i));
        }
        let lw = [
            f64::NEG_INFINITY,
            0.0,
            0.0,
            f64::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            f64::NEG_INFINITY,
        ];
        let uniforms = [0.0_f64, f64::from(1.0_f32 - f32::EPSILON / 2.0)];
        let (_lz, sel, _rb) =
            run_batched_block_csir_wgpu_reduction(&props, &lw, &uniforms, 2, 4, false)
                .expect("WGSL CSIR zero-weight CDF edge cases");
        assert_eq!(sel[0], 1, "WGSL CSIR u==0.0 must skip -inf candidate 0");
        assert_eq!(
            sel[1], 2,
            "WGSL CSIR u near 1.0 must fall back to last_finite (2), never -inf K-1 (3)"
        );

        // 3. WGSL CSIR all--inf block must fail closed with WeightExtinction for lowest failing block.
        let lw_extinct = [
            0.0,
            0.0,
            0.0,
            0.0,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        ];
        let extinct_err =
            run_batched_block_csir_wgpu_reduction(&props, &lw_extinct, &[0.5, 0.5], 2, 4, false)
                .expect_err("all--inf CSIR block must fail closed on Vulkan path");
        assert!(
            matches!(extinct_err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
            "expected WeightExtinction on block 1, got {extinct_err:?}"
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    #[allow(clippy::too_many_lines)]
    fn vulkan_scratch_slot_invalidates_bind_group_on_partial_growth_error() {
        let report = validate_vnext_wgsl_shaders().expect("WGSL shaders must validate");
        if !report.wgpu_compiled {
            return;
        }
        let runtime = get_or_init_vulkan_soa_runtime().expect("runtime initialized");
        let device = runtime.ctx.device();
        let kernel = runtime.chees_hmc();

        let mut hmc_slot = CheesHmcGpuScratchSlot::default();
        hmc_slot
            .ensure_buffers(device, runtime.ctx.limits(), 64, 64, 16, 64)
            .expect("initial HMC slot alloc");
        hmc_slot.bind_group = Some(
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("test-stale-bg-check"),
                layout: &kernel.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: hmc_slot
                            .params_buf
                            .as_ref()
                            .expect("params")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: hmc_slot
                            .q_buf
                            .as_ref()
                            .expect("q")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: hmc_slot
                            .p_buf
                            .as_ref()
                            .expect("p")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: hmc_slot
                            .mean_buf
                            .as_ref()
                            .expect("mean")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: hmc_slot
                            .inv_var_buf
                            .as_ref()
                            .expect("inv_var")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: hmc_slot
                            .inv_mass_buf
                            .as_ref()
                            .expect("inv_mass")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: hmc_slot
                            .accept_buf
                            .as_ref()
                            .expect("accept")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: hmc_slot
                            .q_prop_buf
                            .as_ref()
                            .expect("q_prop")
                            .buffer
                            .as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: hmc_slot
                            .p_prop_buf
                            .as_ref()
                            .expect("p_prop")
                            .buffer
                            .as_entire_binding(),
                    },
                ],
            }),
        );
        // Tight limits allow `q_buf` to grow (128 <= 256) but fail on `accept_buf` (512 > 256).
        let tight_limits = crate::device::VulkanDeviceLimits {
            max_buffer_size: 256,
            max_storage_buffer_binding_size: 256,
            max_compute_workgroups_per_dimension: 65_535,
        };
        let err = hmc_slot
            .ensure_buffers(device, tight_limits, 128, 64, 16, 512)
            .expect_err("accept_bytes > 256 must fail");
        assert!(matches!(err, GpuError::InvalidLaunchShape(_)));
        assert!(
            hmc_slot.bind_group.is_none(),
            "bind_group must be invalidated immediately when q_buf is replaced before a later error"
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn csir_wgpu_readback_extinction_guard_matches_cpu_parity() {
        // All -inf on block 1 -> deterministic WeightExtinction naming block 1.
        let lw_extinct = [
            0.0_f32,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let err = validate_csir_wgpu_blocks_not_extinct(
            &lw_extinct,
            &[
                0,
                CSIR_WGSL_EXTINCTION_SENTINEL,
                CSIR_WGSL_EXTINCTION_SENTINEL,
            ],
            3,
            2,
        )
        .expect_err("all--inf block 1 must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
            "expected lowest failing block 1, got {err:?}"
        );

        // Even if GPU driver did not emit sentinel, NaN / +inf / all--inf still fail closed.
        for bad in [f32::NAN, f32::INFINITY] {
            let lw_bad = [0.0_f32, 0.0, 0.0, bad];
            let err = validate_csir_wgpu_blocks_not_extinct(&lw_bad, &[0, 0], 2, 2)
                .expect_err("NaN/+inf must fail closed");
            assert!(
                matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1")),
                "expected WeightExtinction on block 1 for {bad}, got {err:?}"
            );
        }

        // GPU sentinel alone also fails closed.
        let lw_ok = [0.0_f32, 0.0, 0.0, 0.0];
        let err = validate_csir_wgpu_blocks_not_extinct(
            &lw_ok,
            &[0, CSIR_WGSL_EXTINCTION_SENTINEL],
            2,
            2,
        )
        .expect_err("GPU extinction sentinel must fail closed");
        assert!(
            matches!(err, GpuError::WeightExtinction { ref detail } if detail.contains("block 1"))
        );

        // Conditional finite incumbent (slot 0) + all--inf fresh slots (1..K) stays valid (Ok).
        let lw_cond_valid = [0.0_f32, f32::NEG_INFINITY, f32::NEG_INFINITY];
        validate_csir_wgpu_blocks_not_extinct(&lw_cond_valid, &[0], 1, 3)
            .expect("finite incumbent with all--inf fresh proposals must remain valid");
    }

    #[test]
    fn wgsl_smc_last_positive_idx_algorithm_handles_cdf_undershoot() {
        // Mirror exact O(log N) binary search from `smc_systematic_resample_soa` in f32.
        let wgsl_resample = |cdf: &[f32], u0: f32, aid: u32, n_ancestors: u32| -> usize {
            let n_particles = cdf.len();
            let total_mass = cdf[n_particles - 1];
            let mut lp_lo = 0_usize;
            let mut lp_hi = n_particles - 1;
            while lp_lo < lp_hi {
                let mid = usize::midpoint(lp_lo, lp_hi);
                if cdf[mid] < total_mass {
                    lp_lo = mid + 1;
                } else {
                    lp_hi = mid;
                }
            }
            let last_positive_idx = lp_lo;

            #[allow(clippy::cast_precision_loss)]
            let u = ((u0 + (aid as f32)) / (n_ancestors as f32)) * total_mass;
            let mut lo = 0_usize;
            let mut hi = last_positive_idx;
            while lo < hi {
                let mid = usize::midpoint(lo, hi);
                if cdf[mid] <= u {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };

        // Exact Astra counterexample: CDF undershoots 1.0 with trailing zero-weight slot.
        let cdf_undershoot = [0.999_999_94_f32, 0.999_999_94_f32];
        assert_eq!(wgsl_resample(&cdf_undershoot, 0.999_999_94_f32, 0, 1), 0);
        assert_eq!(wgsl_resample(&cdf_undershoot, 0.0_f32, 0, 1), 0);

        // Leading, interior, and trailing zero-weight slots with CDF undershoot.
        let half_mass = 0.5_f32 * 0.999_999_94_f32;
        let cdf_mixed = [
            0.0_f32,
            half_mass,
            half_mass,
            0.999_999_94_f32,
            0.999_999_94_f32,
        ];
        assert_eq!(wgsl_resample(&cdf_mixed, 0.0_f32, 0, 4), 1);
        assert_eq!(wgsl_resample(&cdf_mixed, 0.0_f32, 2, 4), 3);
        assert_eq!(wgsl_resample(&cdf_mixed, 0.999_999_94_f32, 3, 4), 3);
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vnext_soa_wgsl_shaders_parse_validate_and_compile_to_spirv() {
        use wgpu::naga::back::spv;
        use wgpu::naga::front::wgsl;
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};

        for (name, src) in [
            (
                "PERSISTENT_CHEES_HMC_SOA_WGSL",
                PERSISTENT_CHEES_HMC_SOA_WGSL,
            ),
            ("DEKKER_DF_PROBE_WGSL", DEKKER_DF_PROBE_WGSL),
            (
                "WASTE_FREE_TEMPERED_SMC_SOA_WGSL",
                WASTE_FREE_TEMPERED_SMC_SOA_WGSL,
            ),
            ("BATCHED_BLOCK_CSIR_SOA_WGSL", BATCHED_BLOCK_CSIR_SOA_WGSL),
        ] {
            let module = wgsl::parse_str(src).unwrap_or_else(|err| {
                panic!("WGSL parse failed for {name}: {}", err.emit_to_string(src))
            });
            let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
                .validate(&module)
                .unwrap_or_else(|err| panic!("Naga validation failed for {name}: {err:?}"));
            let spv_options = spv::Options {
                lang_version: (1, 3),
                flags: spv::WriterFlags::ADJUST_COORDINATE_SPACE
                    | spv::WriterFlags::FORCE_POINT_SIZE,
                zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::Polyfill,
                ..spv::Options::default()
            };
            let words = spv::write_vec(&module, &info, &spv_options, None)
                .unwrap_or_else(|err| panic!("SPIR-V codegen failed for {name}: {err:?}"));
            assert!(
                !words.is_empty(),
                "SPIR-V output was empty for shader {name}"
            );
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
        assert!(
            PERSISTENT_CHEES_HMC_SOA_WGSL.contains("!(abs(delta_h) <= 1000.0f)"),
            "WGSL HMC kernel must use symmetric |delta_h| <= 1000.0f guard"
        );
        assert!(
            !PERSISTENT_CHEES_HMC_SOA_WGSL.contains("(delta_h > 1000.0f)"),
            "WGSL HMC kernel must not use asymmetric (delta_h > 1000.0f) guard"
        );
    }
}

#[cfg(test)]
mod symmetric_divergence_tests {
    use super::*;

    /// Zero-gradient step target: `logp(q) = 0.0` when `|q[0]| < radius`, else `jump_lp`.
    /// Because `grad == 0` everywhere, leapfrog preserves kinetic energy exactly (`kin_prop == kin_cur`),
    /// so every step exiting `|q[0]| < radius` has exact `Delta H = -jump_lp`.
    struct ZeroGradStepLogpTarget {
        dim: usize,
        radius: f64,
        jump_lp: f64,
    }

    impl SoaTarget for ZeroGradStepLogpTarget {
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
            let q0 = q.coord_slice(0);
            for p in 0..n {
                logp_out[p] = if q0[p].abs() < self.radius {
                    0.0
                } else {
                    self.jump_lp
                };
            }
            grad_out.raw_slice_mut().fill(0.0);
        }
    }

    #[test]
    fn chees_divergence_guard_is_symmetric_and_rejects_non_finite() {
        // Exact boundary |Delta H| == 1000.0 is allowed; strictly beyond is divergent on BOTH sides.
        assert!(!is_chees_transition_divergent(0.0, 0.0, 1.0));
        assert!(!is_chees_transition_divergent(1000.0, 1000.0, 1.0));
        assert!(!is_chees_transition_divergent(-1000.0, -1000.0, 1.0));

        // Symmetric rejection for Delta H = -1500.0 (log_alpha = +1500.0) and Delta H = +1500.0.
        assert!(is_chees_transition_divergent(1500.0, 1500.0, 1.0));
        assert!(is_chees_transition_divergent(-1500.0, -1500.0, 1.0));
        assert!(is_chees_transition_divergent(1000.001, 1000.001, 1.0));
        assert!(is_chees_transition_divergent(-1000.001, -1000.001, 1.0));

        // Non-finite log_alpha, lp_prop, or kin_prop are always divergent.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(is_chees_transition_divergent(bad, 0.0, 1.0));
            assert!(is_chees_transition_divergent(0.0, bad, 1.0));
            assert!(is_chees_transition_divergent(0.0, 0.0, bad));
        }

        // WGSL shader source enforces the same symmetric + NaN/Inf-safe guard.
        assert!(PERSISTENT_CHEES_HMC_SOA_WGSL.contains("!(abs(delta_h) <= 1000.0f)"));
        assert!(!PERSISTENT_CHEES_HMC_SOA_WGSL.contains("(delta_h > 1000.0f)"));
    }

    #[test]
    fn chees_hmc_soa_rejects_negative_delta_h_symmetrically_on_serial_and_chunk_paths() {
        // Test both the serial/mixed path (small N) and the parallel FP64 chunk path
        // (N >= 64 and N * D * n_steps * n_leapfrog >= 131_072).
        for &(dim, n_particles, n_leapfrog, force_precision) in &[
            (2_usize, 8_usize, 1_usize, ForcePrecisionMode::Fp64),
            (
                2_usize,
                8_usize,
                1_usize,
                ForcePrecisionMode::MixedFp32ForcesDoubleFloatMh,
            ),
            (64_usize, 64_usize, 32_usize, ForcePrecisionMode::Fp64),
        ] {
            let cfg = CheesHmcSoaConfig {
                n_steps: 1,
                n_leapfrog,
                step_size: 1.0,
                momentum_persistence: 0.0,
                halton_jitter: false,
                inv_mass_diag: Vec::new(),
                force_precision,
                seed: 2026_0401,
                step_offset: 0,
            };

            // Case 1: Delta H = -1500.0 (log_alpha = +1500.0) -> must be rejected as divergent.
            let target_neg_dh = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: 1500.0,
            };
            let mut q_neg = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_neg");
            let mut p_neg = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_neg");
            let res_neg =
                run_persistent_chees_hmc_soa(&target_neg_dh, &mut q_neg, &mut p_neg, &cfg)
                    .expect("neg delta_h run");

            // Case 2: Delta H = +1500.0 (log_alpha = -1500.0) -> must match rejection identically.
            let target_pos_dh = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: -1500.0,
            };
            let mut q_pos = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_pos");
            let mut p_pos = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_pos");
            let res_pos =
                run_persistent_chees_hmc_soa(&target_pos_dh, &mut q_pos, &mut p_pos, &cfg)
                    .expect("pos delta_h run");

            assert_eq!(res_neg.n_divergent, n_particles);
            assert_eq!(res_pos.n_divergent, n_particles);
            assert_eq!(res_neg.accept_counts, vec![0; n_particles]);
            assert_eq!(res_pos.accept_counts, vec![0; n_particles]);
            assert_eq!(res_neg.accept_rate, 0.0);
            assert_eq!(res_pos.accept_rate, 0.0);

            // Old state q == 0.0 must be preserved and post-reject momentum must match bit-for-bit.
            for coord in 0..dim {
                assert!(
                    q_neg.coord_slice(coord).iter().all(|&v| v == 0.0),
                    "divergent Delta H = -1500.0 must keep old q"
                );
                assert_eq!(q_neg.coord_slice(coord), q_pos.coord_slice(coord));
                assert_eq!(p_neg.coord_slice(coord), p_pos.coord_slice(coord));
            }

            // Control: Delta H = -500.0 (|Delta H| <= 1000.0) is accepted normally.
            let target_ok = ZeroGradStepLogpTarget {
                dim,
                radius: 1e-12,
                jump_lp: 500.0,
            };
            let mut q_ok = SoaParticleBuffer::with_default_align(dim, n_particles).expect("q_ok");
            let mut p_ok = SoaParticleBuffer::with_default_align(dim, n_particles).expect("p_ok");
            let res_ok = run_persistent_chees_hmc_soa(&target_ok, &mut q_ok, &mut p_ok, &cfg)
                .expect("ok delta_h run");
            assert_eq!(res_ok.n_divergent, 0);
            assert_eq!(res_ok.accept_counts, vec![1; n_particles]);
            assert!(q_ok.coord_slice(0).iter().all(|&v| v.abs() >= 1e-12));
        }
    }

    #[test]
    fn waste_free_tempered_smc_soa_rejects_negative_delta_h_symmetrically() {
        // Tight prior around 0 keeps all initial particles inside `|q[0]| < 1e-2` where
        // `logp = 0.0`. With `cess_target_fraction = 0.1`, SMC jumps directly to `beta = 1.0`
        // in one stage so the HMC mutation sees exact `grad == 0` and `Delta H = -jump_lp`.
        let smc_cfg = TemperedSmcSoaConfig {
            n_particles: 16,
            n_ancestors: 8,
            n_leapfrog: 1,
            step_size: 1.0,
            cess_target_fraction: 0.1,
            max_stages: 4,
            prior_mean: vec![0.0],
            prior_std: vec![1e-6],
            seed: 2026_0402,
        };

        // Case 1: Delta H = -1500.0 -> rejected symmetrically, preserving old states.
        let target_neg_dh = ZeroGradStepLogpTarget {
            dim: 1,
            radius: 1e-2,
            jump_lp: 1500.0,
        };
        let smc_neg = run_waste_free_tempered_smc_soa(&target_neg_dh, &smc_cfg)
            .expect("tempered SMC negative dH");
        assert_eq!(smc_neg.betas, vec![0.0, 1.0]);
        assert_eq!(
            smc_neg.mean_accept_rate, 0.0,
            "tempered SMC HMC mutation must reject Delta H = -1500.0"
        );
        assert!(
            smc_neg
                .particles
                .coord_slice(0)
                .iter()
                .all(|&v| v.abs() < 1e-2),
            "rejected Delta H = -1500.0 proposals must preserve old particle states"
        );

        // Case 2: Control Delta H = -500.0 -> accepted normally (proves rejection above is the guard).
        let target_ok = ZeroGradStepLogpTarget {
            dim: 1,
            radius: 1e-2,
            jump_lp: 500.0,
        };
        let smc_ok =
            run_waste_free_tempered_smc_soa(&target_ok, &smc_cfg).expect("tempered SMC ok dH");
        assert_eq!(smc_ok.betas, vec![0.0, 1.0]);
        assert_eq!(
            smc_ok.mean_accept_rate, 1.0,
            "control Delta H = -500.0 must be accepted in tempered SMC mutation"
        );
        // Slots 8..16 are the mutated descendants after slot 0..8 ancestors.
        assert!(
            smc_ok.particles.coord_slice(0)[8..]
                .iter()
                .all(|&v| v.abs() >= 1e-2),
            "accepted Delta H = -500.0 descendants must advance outside the initial ball"
        );
    }
}
