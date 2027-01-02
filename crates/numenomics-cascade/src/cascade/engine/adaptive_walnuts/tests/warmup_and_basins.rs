use super::*;

#[test]
fn metric_from_local_chol_reuses_valid_cholesky_and_rejects_degenerate() {
    // Correlated 2D lower Cholesky L with cov = L L^T = [[4.0, 1.2], [1.2, 1.0]].
    let l = vec![2.0, 0.0, 0.6, 0.8];
    let bulk = vec![2.0, 1.0];
    let m =
        metric_from_local_chol(&l, &bulk, 2).expect("valid 2D local_chol must build dense metric");
    assert!(m.has_dense());
    let mut out = [0.0; 2];
    m.apply_inv_mass(&[1.0, 0.0], &mut out);
    assert!((out[0] - 4.0).abs() < 1e-10, "M_00={}", out[0]);
    assert!((out[1] - 1.2).abs() < 1e-10, "M_10={}", out[1]);
    m.apply_inv_mass(&[0.0, 1.0], &mut out);
    assert!((out[0] - 1.2).abs() < 1e-10, "M_01={}", out[0]);
    assert!((out[1] - 1.0).abs() < 1e-10, "M_11={}", out[1]);

    // Degenerate / ill-conditioned / funnel-mismatched / NaN factors must fail closed to None.
    assert!(metric_from_local_chol(&[1.0, 0.0, 1.0, 1e-7], &[1.0, 1.0], 2).is_none());
    assert!(metric_from_local_chol(&l, &[20.0, 1.0], 2).is_none());
    assert!(metric_from_local_chol(&[1.0, 0.0, f64::NAN, 1.0], &[1.0, 1.0], 2).is_none());
    assert!(metric_from_local_chol(&[1.0], &[1.0], 1).is_none());
}

#[test]
fn whitened_stage0_matches_gaussian_rejects_cancelled_non_gaussian_variances() {
    let d = 8_usize;
    let n = 80_usize;
    let mut rng = sampling::stream(0x57A6_E001, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
    // Unit-variance Gaussian `(u, h)`: Var(u_j) ≈ 1, Var(h_j) ≈ 1 -> accepted.
    let mut u_ok = Vec::with_capacity(n);
    let mut h_ok = Vec::with_capacity(n);
    for _ in 0..n {
        let u: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let h: Vec<f64> = u.iter().map(|&v| -v).collect();
        u_ok.push(u);
        h_ok.push(h);
    }
    assert!(whitened_stage0_matches_gaussian(&u_ok, &h_ok, d));

    // Too few draws (< 64) must fail closed.
    assert!(!whitened_stage0_matches_gaussian(
        &u_ok[..32],
        &h_ok[..32],
        d
    ));

    // Curved/non-Gaussian scaling where BOTH Var(u) ≈ 4 and Var(h) ≈ 4: their ratio
    // Var(u)/Var(h) == 1 cancels out in Fisher diagonal, so individual checks must reject it.
    let u_bad: Vec<Vec<f64>> = u_ok
        .iter()
        .map(|r| r.iter().map(|&v| 2.0 * v).collect())
        .collect();
    let h_bad: Vec<Vec<f64>> = h_ok
        .iter()
        .map(|r| r.iter().map(|&v| 2.0 * v).collect())
        .collect();
    assert!(!whitened_stage0_matches_gaussian(&u_bad, &h_bad, d));
}

#[test]
fn cascade_use_omelyan_mn2_on_funnel_reverts_to_leapfrog_with_accurate_telemetry() {
    struct NealFunnel6D;
    impl Target for NealFunnel6D {
        fn dim(&self) -> usize {
            6
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let v = x[0].clamp(-30.0, 30.0);
            let inv_var = (-v).exp();
            let mut lp = -0.5 * (v / 3.0).powi(2);
            for &xi in &x[1..] {
                lp += -0.5 * v - 0.5 * xi * xi * inv_var;
            }
            lp
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let v = x[0].clamp(-30.0, 30.0);
            let inv_var = (-v).exp();
            let mut sum_sq = 0.0;
            for i in 1..x.len() {
                sum_sq += x[i] * x[i];
                grad[i] = -x[i] * inv_var;
            }
            grad[0] = -v / 9.0 - 0.5 * ((x.len() - 1) as f64) + 0.5 * sum_sq * inv_var;
            self.log_density(x)
        }
    }

    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 42,
        parallel_chains: false,
        use_omelyan_mn2: true,
        ..CascadeConfig::default()
    };
    let out = crate::run_cascade(&NealFunnel6D, &cfg);
    assert!(
        !out.abstained,
        "funnel with use_omelyan_mn2 abstained: {:?}",
        out.abstain_reason
    );
    let note = out
        .diagnostics
        .notes
        .iter()
        .find(|n| n.starts_with("Adaptive-WALNUTS:"))
        .expect("expected Adaptive-WALNUTS telemetry note");
    assert!(
        out.diagnostics.walnuts_active,
        "expected WALNUTS active on funnel, got note={note}"
    );
    assert!(
        note.contains("mn2=false"),
        "WALNUTS production must revert OmelyanMn2 -> Leapfrog and report mn2=false, got: {note}"
    );
    assert!(
        out.diagnostics.step_size.is_finite() && out.diagnostics.step_size > 0.0,
        "expected finite positive rescaled step_size, got {}",
        out.diagnostics.step_size
    );
}

#[test]
fn post_stage3_step_size_clamp_caps_upper_outliers_without_forcing_collapsed_chain_upward() {
    struct IsoTarget4;
    impl Target for IsoTarget4 {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            for (g, &v) in grad.iter_mut().zip(x) {
                *g = -v;
            }
            self.log_density(x)
        }
    }

    let target = IsoTarget4;
    let metric = LowRankDiagMetric::diagonal(&[1.0; 4]);
    let cfg = NutsConfig::default();
    let init = [0.0_f64; 4];
    let starts: [&[f64]; 1] = [&init];
    // Chain 0: healthy (0.26)
    // Chain 1: healthy (0.28)
    // Chain 2: tiny collapsed step (1e-6) — must NOT be forced upward and MUST be reported
    // Chain 3: Opus P1 #2 adversarial case: `final_step_size() = 5.0` while `st.eps = 0.5`!
    let eps_specs = [(0.26, 0.26), (0.28, 0.28), (1e-6, 1e-6), (5.0, 0.5)];
    let mut states: Vec<PooledChainState> = eps_specs
        .iter()
        .enumerate()
        .map(|(i, &(final_eps, cur_eps))| {
            let mut eval = CascadeTargetEval::new(&target, None, &[]);
            let mut st =
                init_pooled_chain_with_metric(&mut eval, 4, i as u32, 99, &cfg, &starts, &metric)
                    .expect("init");
            // Advance 1 warmup step so `final_step_size()` reads `da.final_step_size()`
            // independently of `st.eps`.
            let _ = run_pooled_warmup_window_stats_until(
                &mut st,
                &mut eval,
                &metric,
                0,
                1,
                0,
                0,
                0,
                99,
                &cfg,
                |_, _| {},
                || false,
            )
            .expect("1 warmup step");
            st.soft_recenter_step_size(final_eps);
            st.eps = cur_eps;
            st
        })
        .collect();
    assert!(
        (states[3].final_step_size() - 5.0).abs() < 1e-12 && (states[3].eps - 0.5).abs() < 1e-12,
        "setup precondition: chain 3 must have final_step_size=5.0 and eps=0.5"
    );

    let collapsed = clamp_post_stage3_step_sizes_upper(&mut states);
    let expected_med = (0.26_f64 * 0.28_f64).sqrt();
    // Collapsed chain 2 (`eps = 1e-6`) MUST NOT be forced upward into 100% divergence, and
    // MUST be returned in `collapsed` so Stage 3 triggers warmup re-adaptation / warning.
    assert!(
        (states[2].final_step_size() - 1e-6).abs() < 1e-12,
        "post-Stage-3 clamp must never force a tiny collapsed step size upward: got {}",
        states[2].final_step_size()
    );
    assert_eq!(
        collapsed.len(),
        1,
        "expected exactly 1 collapsed chain reported, got {collapsed:?}"
    );
    assert_eq!(collapsed[0].0, 2);
    assert!((collapsed[0].1 - 1e-6).abs() < 1e-12);
    // Upper outlier chain 3 (`final_step_size = 5.0, st.eps = 0.5`) MUST be capped down to
    // `3.0 * median_eps`, NOT bypassed by `min(final_step_size, st.eps) = 0.5`!
    assert!(
        (states[3].final_step_size() - 3.0 * expected_med).abs() < 1e-9,
        "upper outlier (final=5.0, eps=0.5) must be capped to 3*median ({:.4}): got {}",
        3.0 * expected_med,
        states[3].final_step_size()
    );
    // Healthy chains 0 and 1 remain untouched.
    assert!((states[0].final_step_size() - 0.26).abs() < 1e-12);
    assert!((states[1].final_step_size() - 0.28).abs() < 1e-12);
}

#[test]
fn is_strictly_unimodal_scout_guards_empty_multimodal_and_converged_pruned() {
    let mk_basin = |converged: bool| DiscoveredBasin {
        mode: vec![0.0; 4],
        diag_scale: vec![1.0; 4],
        mode_lp: 0.0,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged,
        local_chol: None,
    };
    assert!(
        !is_strictly_unimodal_scout(&[], &[]),
        "empty surviving basins must fail closed"
    );
    assert!(
        !is_strictly_unimodal_scout(&[mk_basin(true), mk_basin(true)], &[]),
        "multiple surviving basins must fail closed"
    );
    assert!(
        !is_strictly_unimodal_scout(&[mk_basin(true)], &[mk_basin(true)]),
        "converged pruned basin must fail closed"
    );
    assert!(
        is_strictly_unimodal_scout(&[mk_basin(true)], &[]),
        "strictly single basin with no pruned basins passes"
    );
    assert!(
        is_strictly_unimodal_scout(&[mk_basin(false)], &[mk_basin(false), mk_basin(false)]),
        "single surviving basin with only unconverged tail stalls passes"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn neck_continuation_pooled_metric_refit_preserves_dense_incumbent_across_full_and_truncated_windows()
 {
    // Regression for Opus R5 Blocking #2: neck-continuation metric refit must pool Stage-2
    // + neck-window histories AND preserve any dense incumbent metric (`!would_downgrade`) on
    // both full 128-step windows (`d = 64, 90`, where `4 * 128 = 512` alone can be below the
    // `6 * d` dense threshold at `d = 90`!) and budget/deadline-truncated windows (`0, 2, 8`
    // steps).
    struct IsoGauss(usize);
    impl Target for IsoGauss {
        fn dim(&self) -> usize {
            self.0
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            for (g, &v) in grad.iter_mut().zip(x) {
                *g = -v;
            }
            self.log_density(x)
        }
    }

    let cfg = NutsConfig::default();
    let damping = FisherDampingConfig::disabled();

    for d in [64_usize, 90] {
        let target = IsoGauss(d);
        let hist_cap = cascade_hist_cap(d);
        // Build a valid dense incumbent metric (correlated SPD factor L_inc = I + 0.05 subdiag).
        let mut l_dense = vec![0.0_f64; d * d];
        for i in 0..d {
            l_dense[i * d + i] = 1.0;
            if i > 0 {
                l_dense[i * d + (i - 1)] = 0.05;
            }
        }
        let dense_incumbent = LowRankDiagMetric::from_dense_cholesky(&vec![1.0; d], &l_dense);
        assert!(
            dense_incumbent.has_dense(),
            "setup precondition: incumbent must be dense at d={d}"
        );

        // Seed Stage-2 pooled history with `6 * d` synthetic draws (the dense threshold).
        let mut rng = numenomics_core::rng::Substream::new(2026_0399, PhaseDomain::Pilot, 1, 0);
        let stage2_n = (6 * d).min(hist_cap);
        let mut stage2_pos = Vec::with_capacity(stage2_n);
        let mut stage2_grad = Vec::with_capacity(stage2_n);
        for _ in 0..stage2_n {
            let mut x = vec![0.0_f64; d];
            rng.fill_normal_f64(&mut x);
            let g: Vec<f64> = x.iter().map(|&v| -v).collect();
            stage2_pos.push(x);
            stage2_grad.push(g);
        }

        // Test truncated windows (`0, 2, 8` steps) AND full 128-step windows (`128` steps).
        for extra_steps in [0_usize, 2, 8, 128] {
            let init = vec![0.0_f64; d];
            let starts: [&[f64]; 1] = [&init];
            let mut states: Vec<PooledChainState> = (0..4_u32)
                .map(|cid| {
                    let mut eval = CascadeTargetEval::new(&target, None, &[]);
                    let mut st = init_pooled_chain_with_metric(
                        &mut eval,
                        d,
                        cid,
                        77,
                        &cfg,
                        &starts,
                        &dense_incumbent,
                    )
                    .expect("init");
                    if extra_steps > 0 {
                        let _ = run_pooled_warmup_window_stats_until(
                            &mut st,
                            &mut eval,
                            &dense_incumbent,
                            0,
                            extra_steps,
                            0,
                            extra_steps,
                            0,
                            77,
                            &cfg,
                            |_, _| {},
                            || false,
                        )
                        .expect("extra window");
                    }
                    st
                })
                .collect();

            let mut pooled_pos = stage2_pos.clone();
            let mut pooled_grad = stage2_grad.clone();
            let outcome = refit_extra_window_pooled_metric(
                &states,
                &dense_incumbent,
                &mut pooled_pos,
                &mut pooled_grad,
                hist_cap,
                stage2_n,
                true,
                100,
                None,
                None,
                None,
                &damping,
                false,
                None,
            );
            assert!(
                outcome.metric.has_dense(),
                "dense incumbent at d={d} must NEVER be downgraded on extra_steps={extra_steps}"
            );
            assert!(
                outcome.best_metric_samples >= stage2_n,
                "pooled sample count at d={d}, extra_steps={extra_steps} must not shrink below Stage-2 ({stage2_n}): got {}",
                outcome.best_metric_samples
            );

            // Also test truncated window when pooled history is BELOW the dense threshold
            // (`pooled_pos` empty, e.g. if `extra_steps` alone ran with `0, 2, 8` steps):
            // `would_downgrade` must still protect the dense incumbent!
            if extra_steps < 128 {
                let mut empty_pos = Vec::new();
                let mut empty_grad = Vec::new();
                let trunc_out = refit_extra_window_pooled_metric(
                    &states,
                    &dense_incumbent,
                    &mut empty_pos,
                    &mut empty_grad,
                    hist_cap,
                    stage2_n,
                    true,
                    100,
                    None,
                    None,
                    None,
                    &damping,
                    false,
                    None,
                );
                assert!(
                    trunc_out.metric.has_dense() && trunc_out.refresh.is_none(),
                    "truncated window (d={d}, extra_steps={extra_steps}) must preserve dense incumbent without refresh"
                );
            }
            for st in &mut states {
                st.reset_adapter_after_reparam();
            }
        }
    }
}

#[test]
fn neck_continuation_step_collapse_recomputation_and_divergence_escalation() {
    struct IsoTarget4;
    impl Target for IsoTarget4 {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            for (g, &v) in grad.iter_mut().zip(x) {
                *g = -v;
            }
            self.log_density(x)
        }
    }

    let target = IsoTarget4;
    let metric = LowRankDiagMetric::diagonal(&[1.0; 4]);
    let cfg = NutsConfig::default();
    let init = [0.0_f64; 4];
    let starts: [&[f64]; 1] = [&init];
    let mut states: Vec<PooledChainState> = [0.28, 0.30, 0.02, 0.29]
        .iter()
        .enumerate()
        .map(|(i, &eps)| {
            let mut eval = CascadeTargetEval::new(&target, None, &[]);
            let mut st =
                init_pooled_chain_with_metric(&mut eval, 4, i as u32, 99, &cfg, &starts, &metric)
                    .expect("init");
            st.soft_recenter_step_size(eps);
            st.eps = eps;
            st
        })
        .collect();

    // Initially chain 2 (`eps = 0.02 < 0.25 * 0.29`) triggers `has_collapsed_warmup_step`.
    assert!(has_collapsed_warmup_step(&states));

    // After an opt-in guard window resolves chain 2 (`eps = 0.27`), recomputing
    // `has_collapsed_warmup_step` flips to `false` so the neck continuation loop is skipped.
    states[2].soft_recenter_step_size(0.27);
    states[2].eps = 0.27;
    assert!(!has_collapsed_warmup_step(&states));

    // Neck-window divergence accounting escalates `stage2_rough` when divergences occur
    // (so smooth-disable and `OmelyanMn2` gates never treat a rough neck run as clean).
    assert!(!divergences_escalate_exact(0, 512));
    assert!(divergences_escalate_exact(12, 512));
}

#[test]
fn high_d_basin_exploration_requires_phase0_multimodality_and_caps_at_128() {
    let mk = |converged: bool| DiscoveredBasin {
        mode: vec![0.0; 92],
        diag_scale: vec![1.0; 92],
        mode_lp: -10.0,
        elbo: -10.0,
        weight: 1.0,
        hit_count: 1,
        converged,
        local_chol: None,
    };
    let one_conv = [mk(true)];
    let one_unconv = [mk(false)];
    let two_conv = [mk(true), mk(true)];

    // Static schedule tiers agree with runtime eligibility across all dimensions:
    // 0 or > 128 => Never, 1..=80 => Unconditional, 81..=128 => ConditionalMultimodal.
    use crate::cascade::engine::BasinExplorationSchedule;
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(0),
        BasinExplorationSchedule::Never
    );
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(80),
        BasinExplorationSchedule::Unconditional
    );
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(81),
        BasinExplorationSchedule::ConditionalMultimodal
    );
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(92),
        BasinExplorationSchedule::ConditionalMultimodal
    );
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(128),
        BasinExplorationSchedule::ConditionalMultimodal
    );
    assert_eq!(
        CascadeConfig::basin_exploration_schedule(129),
        BasinExplorationSchedule::Never
    );
    assert!(!CascadeConfig::basin_exploration_eligible(0));
    assert!(CascadeConfig::basin_exploration_eligible(80));
    assert!(CascadeConfig::basin_exploration_eligible(81));
    assert!(CascadeConfig::basin_exploration_eligible(92));
    assert!(CascadeConfig::basin_exploration_eligible(128));
    assert!(!CascadeConfig::basin_exploration_eligible(129));

    // Unimodal high-D targets in (80, 128] pay zero basin-exploration overhead.
    for d in [81, 92, 100, 128] {
        assert!(
            !CascadeConfig::basin_exploration_eligible_with_scout(d, false, &one_conv, &[]),
            "unimodal d={d} must skip basin exploration"
        );
        assert!(
            !CascadeConfig::basin_exploration_eligible_with_scout(d, false, &one_conv, &one_unconv),
            "unimodal d={d} with unconverged pruned stall must skip basin exploration"
        );
    }

    // Multimodal high-D targets in (80, 128] trigger basin exploration strictly when
    // Phase-0 flags multimodality (explicit `scout.multimodal` OR >= 2 converged basins
    // across surviving + pruned clusters, as in `v09_lorenz_bridge` D=92).
    for d in [81, 92, 100, 128] {
        assert!(
            CascadeConfig::basin_exploration_eligible_with_scout(d, true, &one_conv, &[]),
            "explicit scout.multimodal at d={d} must enable basin exploration"
        );
        assert!(
            CascadeConfig::basin_exploration_eligible_with_scout(d, false, &two_conv, &[]),
            "two surviving converged basins at d={d} must enable basin exploration"
        );
        assert!(
            CascadeConfig::basin_exploration_eligible_with_scout(d, false, &one_conv, &one_conv),
            "one kept + one converged pruned basin at d={d} must enable basin exploration"
        );
    }

    // Hard cap above MAX_MULTIMODAL_EXPLORED_DIM (128).
    assert!(!CascadeConfig::basin_exploration_eligible_with_scout(
        129,
        true,
        &two_conv,
        &[]
    ));

    // End-to-end check at D=92: unimodal 92-D target pays zero basin explorers, while
    // a 92-D bimodal target with a separated -28 nat trap activates basin exploration.
    struct Unimodal92D;
    impl Target for Unimodal92D {
        fn dim(&self) -> usize {
            92
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let s = if i < 4 { 0.5 } else { 1.0 };
                    (v / s).powi(2)
                })
                .sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut lp = 0.0;
            for (i, (&v, g)) in x.iter().zip(grad.iter_mut()).enumerate() {
                let inv_var = if i < 4 { 4.0 } else { 1.0 };
                *g = -v * inv_var;
                lp -= 0.5 * v * v * inv_var;
            }
            lp
        }
    }

    let uni_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        warmup_steps: Some(200),
        seed: 7,
        parallel_chains: false,
        enable_funnel: false,
        enable_quadratic_shear: false,
        enable_symmetry: false,
        ..CascadeConfig::default()
    };
    let uni_out = crate::cascade::engine::run_cascade(&Unimodal92D, &uni_cfg);
    assert!(
        !uni_out.abstained,
        "unimodal 92-D must not abstain: {:?}",
        uni_out.abstain_reason
    );
    assert_eq!(
        uni_out.diagnostics.n_basin_explorers, 0,
        "unimodal 92-D must pay zero basin-exploration overhead"
    );

    // Bimodal 92-D target: separated modes along coordinate 0 (`-10` vs `+10`) with
    // `-28` nat trap at `-10`, confirming `explore_basins` activates for `80 < D <= 128`
    // and places production chains in the heavy `+10` basin.
    struct Bimodal92D;
    impl Target for Bimodal92D {
        fn dim(&self) -> usize {
            92
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let rest: f64 = x[1..].iter().map(|&v| -0.5 * v * v).sum();
            let a = -28.0 - 0.5 * (x[0] + 10.0).powi(2);
            let b = -0.5 * (x[0] - 10.0).powi(2);
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln() + rest
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let rest: f64 = x[1..].iter().map(|&v| -0.5 * v * v).sum();
            let a = -28.0 - 0.5 * (x[0] + 10.0).powi(2);
            let b = -0.5 * (x[0] - 10.0).powi(2);
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            let z = ea + eb;
            let wa = ea / z;
            let wb = eb / z;
            grad[0] = -wa * (x[0] + 10.0) - wb * (x[0] - 10.0);
            for j in 1..92 {
                grad[j] = -x[j];
            }
            m + z.ln() + rest
        }
    }
    let mut trap = mk(true);
    trap.mode[0] = -10.0;
    trap.mode_lp = Bimodal92D.log_density(&trap.mode);
    trap.elbo = trap.mode_lp;
    let mut heavy = mk(true);
    heavy.mode[0] = 10.0;
    heavy.mode_lp = Bimodal92D.log_density(&heavy.mode);
    heavy.elbo = heavy.mode_lp;

    let mut target_bi = Bimodal92D;
    let bi_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 20,
        warmup_steps: Some(200),
        seed: 13,
        parallel_chains: false,
        enable_funnel: false,
        enable_quadratic_shear: false,
        enable_symmetry: false,
        ..CascadeConfig::default()
    };
    let bi_out = run_adaptive_walnuts_mut(
        &mut target_bi,
        &bi_cfg,
        &[trap, heavy],
        &[],
        true,
        &EvalBudget::new(u64::MAX),
        None,
        Stopwatch::start(),
        None,
        None,
        u64::MAX,
        None,
        None,
        None,
        CascadeDiagnostics {
            dim: 92,
            ..CascadeDiagnostics::default()
        },
    );
    assert!(
        !bi_out.chains.is_empty(),
        "bimodal 92-D must return draws: {:?}",
        bi_out.abstain_reason
    );
    assert!(
        bi_out.diagnostics.n_basin_explorers > 0,
        "bimodal 92-D must trigger basin exploration when Phase-0 flags multimodality"
    );
    for (ci, chain) in bi_out.chains.iter().enumerate() {
        let mean_x0: f64 = chain.iter().map(|draw| draw[0]).sum::<f64>() / chain.len() as f64;
        assert!(
            mean_x0 > 5.0,
            "chain {ci} must sample the heavy +10 mode instead of the -28 nat trap (got mean_x0={mean_x0:.2})"
        );
    }
}

#[test]
fn bdlr_selected_over_dense_under_bimodal_curvature_while_healthy_unimodal_stays_dense() {
    use numenomics_core::rng::PhaseDomain;
    let d = 72;
    let n = 560;
    let mut rng = sampling::stream(42, PhaseDomain::Pilot, 0, StreamTag::Fit, 0);

    // 1. Healthy unimodal correlated Gaussian (d = 72 > 64): Cov(q) = Cov(g)^{-1}, so the
    //    Fisher pencil is well-matched and dense Fisher damping MUST remain selected.
    let mut pos_uni = Vec::with_capacity(n);
    let mut grad_uni = Vec::with_capacity(n);
    let rho = 0.7_f64;
    let s_perp = (1.0 - rho * rho).sqrt();
    for _ in 0..n {
        let mut z = vec![0.0_f64; d];
        for v in &mut z {
            *v = rng.normal_f64();
        }
        let mut x = z.clone();
        let mut g = vec![0.0_f64; d];
        // Block-pair correlation along (2k, 2k+1): x0 = z0, x1 = rho*z0 + s_perp*z1
        for k in (0..d).step_by(2) {
            let z0 = z[k];
            let z1 = z[k + 1];
            x[k] = z0;
            x[k + 1] = rho * z0 + s_perp * z1;
            // -Sigma^{-1} x
            let inv_det = (1.0 - rho * rho).recip();
            g[k] = -(x[k] - rho * x[k + 1]) * inv_det;
            g[k + 1] = -(x[k + 1] - rho * x[k]) * inv_det;
        }
        pos_uni.push(x);
        grad_uni.push(g);
    }
    let ones = vec![1.0_f64; d];
    let diag_uni = fit_fisher_diagonal_from_history(&pos_uni, &grad_uni, &ones);
    let damping = FisherDampingConfig::default();
    let (m_uni, alpha_uni) = fit_metric_from_pooled_histories(
        &pos_uni, &grad_uni, &diag_uni, true, 160, None, None, None, &damping,
    );
    assert!(
        m_uni.has_dense() && alpha_uni.is_some(),
        "healthy unimodal 72-D correlated Gaussian must keep damped dense metric"
    );

    // 2. Strongly bimodal 72-D pooled draws: half in N(-mu, 0.05^2 I) and half in
    //    N(+mu, 0.05^2 I) with ||mu|| >> sigma, creating a massive generalized-eigenvalue
    //    mismatch between Cov(q) and Cov(g)^{-1} -> must defer cleanly to BdLr (`!has_dense`).
    let mut pos_bi = Vec::with_capacity(n);
    let mut grad_bi = Vec::with_capacity(n);
    let sigma_local = 0.05_f64;
    let inv_var_local = (sigma_local * sigma_local).recip();
    for t in 0..n {
        let sign = if t < n / 2 { -1.0 } else { 1.0 };
        let mut x = vec![0.0_f64; d];
        let mut g = vec![0.0_f64; d];
        for j in 0..d {
            let mu = if j < 24 { sign * 3.0 } else { 0.0 };
            let s = if j < 24 { sigma_local } else { 1.0 };
            let dx = s * rng.normal_f64();
            x[j] = mu + dx;
            g[j] = if j < 24 { -dx * inv_var_local } else { -dx };
        }
        pos_bi.push(x);
        grad_bi.push(g);
    }
    let diag_bi = fit_fisher_diagonal_from_history(&pos_bi, &grad_bi, &ones);
    let promoted_bi = fit_whitened_fisher_damped_metric(&pos_bi, &grad_bi, &diag_bi, &damping, 160)
        .expect("damped dense candidate should still compute before gate");
    assert!(
        promoted_bi.top_pencil_bimodal_eta2 > 0.99 && promoted_bi.has_severe_pencil_mismatch(),
        "bimodal 72-D draws must trip has_severe_pencil_mismatch (max_raw_gen_eig={}, hi_clipped_frac={}, eta2={}, gap={})",
        promoted_bi.max_raw_gen_eig,
        promoted_bi.hi_clipped_frac,
        promoted_bi.top_pencil_bimodal_eta2,
        promoted_bi.top_pencil_interior_gap
    );
    let (m_bi, alpha_bi) = fit_metric_from_pooled_histories(
        &pos_bi, &grad_bi, &diag_bi, true, 160, None, None, None, &damping,
    );
    assert!(
        !m_bi.has_dense() && alpha_bi.is_none(),
        "bimodal 72-D pooled draws must defer cleanly to BdLr instead of dense"
    );

    // 2b. Unimodal 70-D curved ridge (modeled on `v09_births_hsgp`: 3 coupled nonlinear
    //     parabolic pairs + 64 correlated Gaussian coords): `max_raw_gen_eig > 512`,
    //     `hi_clipped_frac < 0.25`, and all top offending pencil projections are unimodal
    //     (`η² < 0.75`, `gap < 0.80`) -> MUST retain Dense (never downgrade to BdLr)!
    let d_ridge = 70_usize;
    let n_ridge = 560_usize;
    let mut pos_ridge = Vec::with_capacity(n_ridge);
    let mut grad_ridge = Vec::with_capacity(n_ridge);
    let sigma_ridge = 0.03_f64;
    let inv_var_ridge = (sigma_ridge * sigma_ridge).recip();
    for _ in 0..n_ridge {
        let mut x = vec![0.0_f64; d_ridge];
        let mut g = vec![0.0_f64; d_ridge];
        // 3 tight parabolic ridges: x_{2k} ~ N(0, 1), x_{2k+1} | x_{2k} ~ N(x_{2k}^2, 0.03^2)
        for k in 0..3 {
            let x0 = rng.normal_f64();
            let eps = sigma_ridge * rng.normal_f64();
            let x1 = x0 * x0 + eps;
            x[2 * k] = x0;
            x[2 * k + 1] = x1;
            g[2 * k] = -x0 + 2.0 * x0 * eps * inv_var_ridge;
            g[2 * k + 1] = -eps * inv_var_ridge;
        }
        // Remaining 64 coordinates: correlated unimodal Gaussian blocks.
        for k in (6..d_ridge).step_by(2) {
            let z0 = rng.normal_f64();
            let z1 = rng.normal_f64();
            x[k] = z0;
            x[k + 1] = rho * z0 + s_perp * z1;
            let inv_det = (1.0 - rho * rho).recip();
            g[k] = -(x[k] - rho * x[k + 1]) * inv_det;
            g[k + 1] = -(x[k + 1] - rho * x[k]) * inv_det;
        }
        pos_ridge.push(x);
        grad_ridge.push(g);
    }
    let ones_ridge = vec![1.0_f64; d_ridge];
    let diag_ridge = fit_fisher_diagonal_from_history(&pos_ridge, &grad_ridge, &ones_ridge);
    let promoted_ridge =
        fit_whitened_fisher_damped_metric(&pos_ridge, &grad_ridge, &diag_ridge, &damping, 160)
            .expect("unimodal 70-D curved ridge candidate should fit");
    assert!(
        promoted_ridge.max_raw_gen_eig > 512.0,
        "setup precondition: 70-D curved ridge must have max_raw_gen_eig > 512 (got {})",
        promoted_ridge.max_raw_gen_eig
    );
    assert!(
        promoted_ridge.hi_clipped_frac < 0.25,
        "setup precondition: 70-D curved ridge must have hi_clipped_frac < 0.25 (got {})",
        promoted_ridge.hi_clipped_frac
    );
    assert!(
        promoted_ridge.top_pencil_bimodal_eta2 < 0.75
            && promoted_ridge.top_pencil_interior_gap < 0.80
            && !promoted_ridge.has_severe_pencil_mismatch(),
        "unimodal 70-D curved ridge must NOT trip has_severe_pencil_mismatch (eig={}, clip={}, eta2={}, gap={})",
        promoted_ridge.max_raw_gen_eig,
        promoted_ridge.hi_clipped_frac,
        promoted_ridge.top_pencil_bimodal_eta2,
        promoted_ridge.top_pencil_interior_gap
    );
    let (m_ridge, alpha_ridge) = fit_metric_from_pooled_histories(
        &pos_ridge,
        &grad_ridge,
        &diag_ridge,
        true,
        160,
        None,
        None,
        None,
        &damping,
    );
    assert!(
        m_ridge.has_dense() && alpha_ridge.is_some(),
        "unimodal 70-D curved ridge must retain damped Dense metric instead of downgrading to BdLr"
    );

    // 2c. Symmetric trimodal 72-D pooled draws on 6 coordinates (`hi_clipped_frac < 0.25`):
    //     3 equal-weight modes at {-3, 0, +3} with σ = 0.05 have 2-means η² < 0.85, so
    //     deferral relies on the interior standardized valley gap `>= 0.80` -> MUST defer to BdLr!
    let mut pos_tri = Vec::with_capacity(n);
    let mut grad_tri = Vec::with_capacity(n);
    for t in 0..n {
        let mode_shift = match t % 3 {
            0 => -3.0,
            1 => 0.0,
            _ => 3.0,
        };
        let mut x = vec![0.0_f64; d];
        let mut g = vec![0.0_f64; d];
        for j in 0..d {
            let mu = if j < 6 { mode_shift } else { 0.0 };
            let s = if j < 6 { sigma_local } else { 1.0 };
            let dx = s * rng.normal_f64();
            x[j] = mu + dx;
            g[j] = if j < 6 { -dx * inv_var_local } else { -dx };
        }
        pos_tri.push(x);
        grad_tri.push(g);
    }
    let diag_tri = fit_fisher_diagonal_from_history(&pos_tri, &grad_tri, &ones);
    let promoted_tri =
        fit_whitened_fisher_damped_metric(&pos_tri, &grad_tri, &diag_tri, &damping, 160)
            .expect("trimodal 72-D candidate should compute before gate");
    assert!(
        promoted_tri.max_raw_gen_eig > 512.0 && promoted_tri.hi_clipped_frac < 0.25,
        "setup precondition: trimodal 72-D must test the gap gate with hi_clipped_frac < 0.25 (eig={}, clip={})",
        promoted_tri.max_raw_gen_eig,
        promoted_tri.hi_clipped_frac
    );
    assert!(
        promoted_tri.top_pencil_bimodal_eta2 < 0.85
            && promoted_tri.top_pencil_interior_gap >= 0.80
            && promoted_tri.has_severe_pencil_mismatch(),
        "trimodal 72-D draws must trip has_severe_pencil_mismatch strictly via interior valley gap (eta2={}, gap={})",
        promoted_tri.top_pencil_bimodal_eta2,
        promoted_tri.top_pencil_interior_gap
    );
    let (m_tri, alpha_tri) = fit_metric_from_pooled_histories(
        &pos_tri, &grad_tri, &diag_tri, true, 160, None, None, None, &damping,
    );
    assert!(
        !m_tri.has_dense() && alpha_tri.is_none(),
        "trimodal 72-D pooled draws must defer cleanly to BdLr instead of dense"
    );

    // 3. Cross-chain log-density disagreement (`window_lp_rhat > 1.25` at d = 40):
    //    `fit_cascade_metric_with_damping` defers to BdLr while agreeing chains stay dense.
    struct Iso40;
    impl Target for Iso40 {
        fn dim(&self) -> usize {
            40
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * x.iter().map(|v| v * v).sum::<f64>()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            for (g, &v) in grad.iter_mut().zip(x) {
                *g = -v;
            }
            self.log_density(x)
        }
    }
    let t40 = Iso40;
    let m40 = LowRankDiagMetric::diagonal(&vec![1.0; 40]);
    let ncfg = NutsConfig::default();
    let z40 = vec![0.0_f64; 40];
    let starts40: [&[f64]; 1] = [&z40];
    let mut states40: Vec<PooledChainState> = (0..4)
        .map(|c_idx| {
            let mut eval = CascadeTargetEval::new(&t40, None, &[]);
            let mut st =
                init_pooled_chain_with_metric(&mut eval, 40, c_idx, 77, &ncfg, &starts40, &m40)
                    .expect("init");
            let _ = run_pooled_warmup_window_stats_until(
                &mut st,
                &mut eval,
                &m40,
                0,
                70,
                0,
                70,
                0,
                mix(77, 1, u64::from(c_idx)),
                &ncfg,
                |_, _| {},
                || false,
            );
            st
        })
        .collect();
    // Clean agreeing chains: `window_lp_rhat <= 1.25` -> keeps dense (or diagonal fast-path
    // on isotropic N(0,I), never downgraded by bimodality). Let's inject bimodal lp offsets
    // on chains 2 & 3 so `window_lp_rhat >> 1.25`.
    let rhat_clean = window_lp_rhat(&states40).expect("clean lp rhat");
    assert!(rhat_clean <= 1.25, "clean chains rhat={rhat_clean}");
    for st in &mut states40[2..] {
        for lp in &mut st.window_lps {
            *lp -= 60.0;
        }
    }
    let rhat_bi = window_lp_rhat(&states40).expect("bimodal lp rhat");
    assert!(
        rhat_bi > 1.25,
        "bimodal chains must exceed 1.25, got {rhat_bi}"
    );
    let (m_dis, alpha_dis) = fit_cascade_metric_with_damping(
        &states40, &m40, true, 160, false, None, None, None, &damping,
    );
    assert!(
        !m_dis.has_dense() && alpha_dis.is_none(),
        "chains with bimodal lp disagreement must defer cleanly to BdLr"
    );

    // 4. Distinct constant chains return `+inf` R-hat (not `None`), which must still trigger
    //    dense deferral, while identical constant chains remain undefined (`None`).
    // 5. Extra-window / neck-continuation pooled refit (`refit_extra_window_pooled_metric`)
    //    must honor the same current-window `window_lp_rhat > 1.25` (including `+inf`) gate:
    //    cannot prematurely upgrade a deferred `BdLr` incumbent to `Dense` while disagreement
    //    remains severe, and upgrades cleanly to `Dense` once disagreement resolves.
    let mut pooled_pos_40: Vec<Vec<f64>> = Vec::with_capacity(320);
    let mut pooled_grad_40: Vec<Vec<f64>> = Vec::with_capacity(320);
    let rho40 = 0.7_f64;
    let sp40 = (1.0 - rho40 * rho40).sqrt();
    for _ in 0..320 {
        let mut z = vec![0.0_f64; 40];
        for v in &mut z {
            *v = rng.normal_f64();
        }
        let mut x = z.clone();
        let mut g = vec![0.0_f64; 40];
        for k in (0..40).step_by(2) {
            x[k] = z[k];
            x[k + 1] = rho40 * z[k] + sp40 * z[k + 1];
            let inv_det = (1.0 - rho40 * rho40).recip();
            g[k] = -(x[k] - rho40 * x[k + 1]) * inv_det;
            g[k + 1] = -(x[k + 1] - rho40 * x[k]) * inv_det;
        }
        pooled_pos_40.push(x);
        pooled_grad_40.push(g);
    }
    let saved_bimodal_lps: Vec<Vec<f64>> = states40.iter().map(|s| s.window_lps.clone()).collect();

    let mut p_dis = pooled_pos_40.clone();
    let mut g_dis = pooled_grad_40.clone();
    let out_dis = refit_extra_window_pooled_metric(
        &states40, &m40, &mut p_dis, &mut g_dis, 2048, 0, true, 160, None, None, None, &damping,
        false, None,
    );
    assert!(
        !out_dis.metric.has_dense(),
        "refit_extra_window_pooled_metric must NOT upgrade BdLr incumbent to Dense while window_lp_rhat > 1.25"
    );

    for (ci, st) in states40.iter_mut().enumerate() {
        let level = if ci < 2 { -10.0 } else { -50.0 };
        st.window_lps.fill(level);
    }
    let rhat_inf = window_lp_rhat(&states40).expect("distinct constant chains => +inf");
    assert!(
        rhat_inf.is_infinite() && rhat_inf.is_sign_positive(),
        "distinct constant chains must produce +inf R-hat, got {rhat_inf}"
    );
    assert!(defer_dense_for_window_lp_disagreement(40, &states40));
    assert!(!window_lp_rhat_clean(&states40));

    let mut p_inf = pooled_pos_40.clone();
    let mut g_inf = pooled_grad_40.clone();
    let out_inf = refit_extra_window_pooled_metric(
        &states40, &m40, &mut p_inf, &mut g_inf, 2048, 0, true, 160, None, None, None, &damping,
        false, None,
    );
    assert!(
        !out_inf.metric.has_dense(),
        "refit_extra_window_pooled_metric must NOT upgrade BdLr incumbent to Dense when window_lp_rhat == +inf"
    );

    for st in &mut states40 {
        st.window_lps.fill(-10.0);
    }
    assert!(
        window_lp_rhat(&states40).is_none(),
        "identical constant chains must remain undefined (None)"
    );

    // Once cross-chain log-density disagreement resolves, pooled refit upgrades to Dense.
    for (ci, st) in states40.iter_mut().enumerate() {
        st.window_lps.clone_from(&saved_bimodal_lps[ci]);
        if ci >= 2 {
            for lp in &mut st.window_lps {
                *lp += 60.0;
            }
        }
    }
    assert!(window_lp_rhat(&states40).expect("resolved rhat") <= 1.25);
    let mut p_ok = pooled_pos_40;
    let mut g_ok = pooled_grad_40;
    let out_ok = refit_extra_window_pooled_metric(
        &states40, &m40, &mut p_ok, &mut g_ok, 2048, 0, true, 160, None, None, None, &damping,
        false, None,
    );
    assert!(
        out_ok.metric.has_dense(),
        "refit_extra_window_pooled_metric must allow Dense upgrade once window_lp_rhat resolves"
    );
}

#[test]
fn basins_to_weigh_collapses_connected_stalls_but_never_drops_separated_modes() {
    // 1. Unimodal curved banana target: converged mode at (0, 0), unconverged curved-ridge
    //    stall at (3.0, 9.0), and collapsed-scale false-converged wall stall at (-2.5, 6.25).
    //    Straight chord dips through the valley, but monotone uphill ascent reaches (0, 0),
    //    so `basins_to_weigh` collapses all duplicates into `SingleMode(mode)`.
    struct Banana2D;
    impl Target for Banana2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let r1 = x[0];
            let r2 = (x[1] - 0.5 * x[0] * x[0]) / 0.25;
            -0.5 * (r1 * r1 + r2 * r2)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let d2 = x[1] - 0.5 * x[0] * x[0];
            let inv_v2 = 16.0;
            grad[0] = -x[0] + x[0] * d2 * inv_v2;
            grad[1] = -d2 * inv_v2;
            self.log_density(x)
        }
    }
    let mode_b = DiscoveredBasin {
        mode: vec![0.0, 0.0],
        diag_scale: vec![0.4, 0.25],
        mode_lp: Banana2D.log_density(&[0.0, 0.0]),
        elbo: -1.0,
        weight: 0.9,
        hit_count: 10,
        converged: true,
        local_chol: None,
    };
    let unconverged_stall = DiscoveredBasin {
        mode: vec![2.5, 3.125],
        diag_scale: vec![0.4, 0.25],
        mode_lp: Banana2D.log_density(&[2.5, 3.125]),
        elbo: -0.5,
        weight: 0.1,
        hit_count: 1,
        converged: false,
        local_chol: None,
    };
    let unconverged_wall_stall = DiscoveredBasin {
        mode: vec![-2.5, 3.125],
        diag_scale: vec![1e-6, 1e-6],
        mode_lp: Banana2D.log_density(&[-2.5, 3.125]),
        elbo: -40.0,
        weight: 0.0,
        hit_count: 1,
        converged: false,
        local_chol: None,
    };
    assert!(
        ascends_into_basin(&Banana2D, &unconverged_stall, &mode_b),
        "unconverged banana ridge stall must ascend into mode"
    );
    assert!(
        ascends_into_basin(&Banana2D, &unconverged_wall_stall, &mode_b),
        "collapsed-scale unconverged banana wall stall must ascend into mode"
    );
    // Distinct converged scout basins are NEVER merged by `ascends_into_basin` or
    // `basins_to_weigh`.
    let mut fake_converged_stall = unconverged_wall_stall.clone();
    fake_converged_stall.converged = true;
    assert!(
        !ascends_into_basin(&Banana2D, &fake_converged_stall, &mode_b),
        "ascends_into_basin must never merge already-converged scout basins"
    );
    let kept_with_two_conv = [mode_b.clone(), fake_converged_stall];
    let plan_two_conv = basins_to_weigh(&kept_with_two_conv, &[], |_| true, |_, _| true);
    assert_eq!(
        plan_two_conv.explore_len(),
        2,
        "basins_to_weigh must NEVER merge distinct converged scout basins"
    );

    let kept_banana = [unconverged_stall, mode_b.clone(), unconverged_wall_stall];
    let plan_banana = basins_to_weigh(
        &kept_banana,
        &[],
        |b| reaches_a_mode(&Banana2D, b),
        |cand, anchor| ascends_into_basin(&Banana2D, cand, anchor),
    );
    assert!(
        matches!(plan_banana, BasinWeighPlan::SingleMode(a) if a.mode == mode_b.mode),
        "connected unconverged stalls on unimodal banana must collapse to SingleMode(mode)"
    );

    // 1b. Astra R1 P1 #1 counterexample: 1D equal-mass bimodal density with a deep valley
    //     (`-20.125` nats at `x = 1`) where an unconstrained L-BFGS step from `x = -2` can
    //     leap directly onto the other mode `x = 2`! Per-step chord verification MUST catch
    //     the barrier jump and return `false`.
    struct BarrierJump1D;
    impl Target for BarrierJump1D {
        fn dim(&self) -> usize {
            1
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let t = x[0];
            if t <= 0.0 {
                -2.5 * (1.0 + t * t / 5.0).ln()
            } else if t < 2.0 {
                let u = t * (2.0 - t);
                -u * u / 8.0 - 20.0 * u.powi(4)
            } else {
                let d = t - 2.0;
                -2.5 * (1.0 + d * d / 5.0).ln()
            }
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let t = x[0];
            if t <= 0.0 {
                grad[0] = -2.5 * (2.0 * t / 5.0) / (1.0 + t * t / 5.0);
            } else if t < 2.0 {
                let u = t * (2.0 - t);
                let du = 2.0 - 2.0 * t;
                grad[0] = (-u / 4.0 - 80.0 * u.powi(3)) * du;
            } else {
                let d = t - 2.0;
                grad[0] = -2.5 * (2.0 * d / 5.0) / (1.0 + d * d / 5.0);
            }
            self.log_density(x)
        }
    }
    let jump_cand = DiscoveredBasin {
        mode: vec![-2.0],
        diag_scale: vec![1.0],
        mode_lp: BarrierJump1D.log_density(&[-2.0]),
        elbo: -2.0,
        weight: 0.4,
        hit_count: 1,
        converged: false,
        local_chol: None,
    };
    let jump_anchor = DiscoveredBasin {
        mode: vec![2.0],
        diag_scale: vec![1.0],
        mode_lp: BarrierJump1D.log_density(&[2.0]),
        elbo: 0.0,
        weight: 0.6,
        hit_count: 4,
        converged: true,
        local_chol: None,
    };
    assert!(
        !ascends_into_basin(&BarrierJump1D, &jump_cand, &jump_anchor),
        "per-step chord barrier check must reject L-BFGS barrier jump across x in (0, 2)"
    );
    let kept_jump = [jump_anchor, jump_cand];
    let plan_jump = basins_to_weigh(
        &kept_jump,
        &[],
        |b| reaches_a_mode(&BarrierJump1D, b),
        |cand, anchor| ascends_into_basin(&BarrierJump1D, cand, anchor),
    );
    assert_eq!(
        plan_jump.explore_len(),
        2,
        "BarrierJump1D counterexample must NEVER collapse to SingleMode"
    );

    // 1c. Astra R1 P1 #2 regression: peak-density (`mode_lp`) anchor ordering must NEVER
    //     reorder surviving basins and evict a broad dominant mode behind 8 narrow high-density
    //     traps when `explore_basins` truncates to `MAX_SCOUTED`.
    let broad_dominant = DiscoveredBasin {
        mode: vec![0.0, 0.0],
        diag_scale: vec![10.0, 10.0],
        mode_lp: 0.0,
        elbo: 12.0,
        weight: 0.99,
        hit_count: 8,
        converged: true,
        local_chol: None,
    };
    let mut many_kept = vec![broad_dominant.clone()];
    for k in 0..8 {
        many_kept.push(DiscoveredBasin {
            mode: vec![50.0 + (k as f64) * 10.0, 0.0],
            diag_scale: vec![1e-4, 1e-4],
            mode_lp: 100.0 + (k as f64),
            elbo: -20.0,
            weight: 0.001,
            hit_count: 1,
            converged: true,
            local_chol: None,
        });
    }
    let plan_order = basins_to_weigh(&many_kept, &[], |_| true, |_, _| false);
    match plan_order {
        BasinWeighPlan::Explore(list) => {
            assert_eq!(list.len(), 9);
            assert_eq!(
                list[0].mode, broad_dominant.mode,
                "broad highest-mass mode must remain first in survivor-first mass-ranked order"
            );
            let truncated = &list[..list
                .len()
                .min(crate::cascade::engine::basin_explorers::MAX_SCOUTED)];
            assert!(
                truncated.iter().any(|b| b.mode == broad_dominant.mode),
                "broad highest-mass mode must survive MAX_SCOUTED truncation"
            );
        }
        _ => panic!("expected Explore with broad mode + 8 traps"),
    }

    // 2. Equal-mass separated Gaussian bimodal (distance = 10): MUST NEVER collapse!
    struct BimodalGauss2D;
    impl Target for BimodalGauss2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let a = -0.5 * ((x[0] + 5.0).powi(2) + x[1].powi(2));
            let b = -0.5 * ((x[0] - 5.0).powi(2) + x[1].powi(2));
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let a = -0.5 * ((x[0] + 5.0).powi(2) + x[1].powi(2));
            let b = -0.5 * ((x[0] - 5.0).powi(2) + x[1].powi(2));
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            let z = ea + eb;
            grad[0] = -(ea / z) * (x[0] + 5.0) - (eb / z) * (x[0] - 5.0);
            grad[1] = -x[1];
            m + z.ln()
        }
    }
    let g_left = DiscoveredBasin {
        mode: vec![-5.0, 0.0],
        diag_scale: vec![1.0, 1.0],
        mode_lp: BimodalGauss2D.log_density(&[-5.0, 0.0]),
        elbo: 0.0,
        weight: 0.5,
        hit_count: 5,
        converged: true,
        local_chol: None,
    };
    let g_right = DiscoveredBasin {
        mode: vec![5.0, 0.0],
        diag_scale: vec![1.0, 1.0],
        mode_lp: BimodalGauss2D.log_density(&[5.0, 0.0]),
        elbo: -30.0,
        weight: 0.0,
        hit_count: 5,
        converged: true,
        local_chol: None,
    };
    assert!(!ascends_into_basin(&BimodalGauss2D, &g_right, &g_left));
    let kept_gauss = [g_left];
    let pruned_gauss = [g_right];
    let plan_gauss = basins_to_weigh(
        &kept_gauss,
        &pruned_gauss,
        |b| reaches_a_mode(&BimodalGauss2D, b),
        |cand, anchor| ascends_into_basin(&BimodalGauss2D, cand, anchor),
    );
    assert_eq!(
        plan_gauss.explore_len(),
        2,
        "equal-mass separated Gaussian mode in pruned must NEVER be dropped"
    );

    // 3. Heavy-tailed separated Student-t (df = 3) bimodal: MUST NEVER collapse!
    struct BimodalStudentT2D;
    impl Target for BimodalStudentT2D {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let df = 3.0_f64;
            let exp = -0.5 * (df + 2.0);
            let qa = ((x[0] + 8.0).powi(2) + x[1].powi(2)) / df;
            let qb = ((x[0] - 8.0).powi(2) + x[1].powi(2)) / df;
            let a = exp * qa.ln_1p();
            let b = exp * qb.ln_1p();
            let m = a.max(b);
            m + ((a - m).exp() + (b - m).exp()).ln()
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let df = 3.0_f64;
            let exp = -0.5 * (df + 2.0);
            let qa = ((x[0] + 8.0).powi(2) + x[1].powi(2)) / df;
            let qb = ((x[0] - 8.0).powi(2) + x[1].powi(2)) / df;
            let a = exp * qa.ln_1p();
            let b = exp * qb.ln_1p();
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            let z = ea + eb;
            let wa = ea / z;
            let wb = eb / z;
            let ca = (df + 2.0) / (df + (x[0] + 8.0).powi(2) + x[1].powi(2));
            let cb = (df + 2.0) / (df + (x[0] - 8.0).powi(2) + x[1].powi(2));
            grad[0] = -wa * ca * (x[0] + 8.0) - wb * cb * (x[0] - 8.0);
            grad[1] = -(wa * ca + wb * cb) * x[1];
            m + z.ln()
        }
    }
    let t_left = DiscoveredBasin {
        mode: vec![-8.0, 0.0],
        diag_scale: vec![1.0, 1.0],
        mode_lp: BimodalStudentT2D.log_density(&[-8.0, 0.0]),
        elbo: 0.0,
        weight: 0.5,
        hit_count: 5,
        converged: true,
        local_chol: None,
    };
    let t_right = DiscoveredBasin {
        mode: vec![8.0, 0.0],
        diag_scale: vec![1.0, 1.0],
        mode_lp: BimodalStudentT2D.log_density(&[8.0, 0.0]),
        elbo: -25.0,
        weight: 0.0,
        hit_count: 5,
        converged: true,
        local_chol: None,
    };
    assert!(!ascends_into_basin(&BimodalStudentT2D, &t_right, &t_left));
    let kept_t = [t_left];
    let pruned_t = [t_right];
    let plan_t = basins_to_weigh(
        &kept_t,
        &pruned_t,
        |b| reaches_a_mode(&BimodalStudentT2D, b),
        |cand, anchor| ascends_into_basin(&BimodalStudentT2D, cand, anchor),
    );
    assert_eq!(
        plan_t.explore_len(),
        2,
        "heavy-tailed separated Student-t secondary mode must NEVER be dropped"
    );
}
