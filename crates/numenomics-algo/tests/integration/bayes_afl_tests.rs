//! Integration tests for Paper 03: Bayes-AFL (Coverage-Guided Adversarial Fuzzing).

use numenomics_algo::bayes_afl::{
    BaseKind, BayesAflConfig, CorrelationType, DiffeoLayer, FailureMode, MixBase,
    PushforwardProgram, SolverOutput, check_red_hygiene, check_solvability_gate,
    evaluate_against_exact, make_initial_seeds, run_bayes_afl, shrink_failing_program,
};
use numenomics_core::oracle::{
    BatchLogDensityEvaluator, CapabilitySet, DensityEvaluator, DensityOracle, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, NormalizationProvenance,
    SyncOracle,
};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};

/// Helper: 2D/3D orthogonal rotation matrix (Givens rotation in the (0, 1) plane).
fn givens_rotation(dim: usize, angle: f64) -> Vec<f64> {
    let mut q = vec![0.0; dim * dim];
    for i in 0..dim {
        q[i * dim + i] = 1.0;
    }
    let (s, c) = angle.sin_cos();
    q[0] = c;
    q[1] = -s;
    q[dim] = s;
    q[dim + 1] = c;
    q
}

/// Build a test suite containing every `DiffeoLayer` variant in 4D.
fn all_single_layer_programs() -> Vec<PushforwardProgram> {
    let dim = 4;
    let base_norm = MixBase::standard_normal(dim);
    let base_mix = MixBase::gaussian_mixture(
        vec![0.6, 0.4],
        vec![vec![0.0, 0.0, 0.0, 0.0], vec![1.5, -1.2, 0.8, -0.5]],
        vec![vec![0.9; dim], vec![0.7; dim]],
    );
    let base_t = MixBase::student_t_mixture(
        5.0,
        vec![0.55, 0.45],
        vec![vec![-0.4, 0.3, 0.2, -0.1], vec![1.1, -0.7, 0.5, 0.4]],
        vec![vec![0.8; dim], vec![0.6; dim]],
    );

    vec![
        PushforwardProgram::new(
            base_norm.clone(),
            vec![DiffeoLayer::Affine {
                shift: vec![0.5, -0.3, 1.2, -0.8],
                log_scale: vec![0.2, -0.4, 0.35, -0.15],
            }],
            "affine",
        ),
        PushforwardProgram::new(
            base_norm.clone(),
            vec![DiffeoLayer::CorrelationShear {
                rho: 0.72,
                corr_type: CorrelationType::Ar1,
            }],
            "corr_ar1",
        ),
        PushforwardProgram::new(
            base_mix.clone(),
            vec![DiffeoLayer::CorrelationShear {
                rho: 0.55,
                corr_type: CorrelationType::Equicorr,
            }],
            "corr_equicorr",
        ),
        PushforwardProgram::new(
            base_norm.clone(),
            vec![DiffeoLayer::FunnelWarp {
                axis: 0,
                alpha: 0.65,
                cap: 3.5,
            }],
            "funnel",
        ),
        PushforwardProgram::new(
            base_mix.clone(),
            vec![DiffeoLayer::BananaWarp {
                axis: 1,
                alpha: 0.32,
                offset: 1.0,
            }],
            "banana",
        ),
        PushforwardProgram::new(
            base_t.clone(),
            vec![DiffeoLayer::SinhArcsinh {
                skew: vec![0.4, -0.35, 0.2, -0.5],
                tail: vec![1.15, 0.85, 1.25, 0.95],
            }],
            "sinh_arcsinh",
        ),
        PushforwardProgram::new(
            base_norm.clone(),
            vec![DiffeoLayer::PlanarPinch {
                direction: vec![1.0, -0.5, 0.75, 0.25],
                alpha: 0.55,
                bias: 0.3,
            }],
            "planar_pinch",
        ),
        PushforwardProgram::new(
            base_mix,
            vec![DiffeoLayer::OrthogonalMix {
                matrix: givens_rotation(dim, 0.73),
                dim,
                shift: Some(vec![0.4, -0.6, 0.2, 0.9]),
            }],
            "orthogonal_mix",
        ),
        PushforwardProgram::new(
            base_t,
            vec![DiffeoLayer::GroupFunnel {
                mu_axis: 0,
                tau_axis: 1,
                group_axes: vec![2, 3],
                alpha: 0.6,
                gamma: 0.5,
                log_sigma0: -0.1,
                cap: 3.5,
            }],
            "group_funnel",
        ),
    ]
}

#[test]
fn round_trip_invertibility_all_layers_and_composed() {
    let mut rng = Substream::new(101, PhaseDomain::Pilot, 0, 0);
    let mut programs = all_single_layer_programs();

    // Add a deep 5-layer composed program exercising multiple warps in sequence.
    let dim = 4;
    let composed = PushforwardProgram::new(
        MixBase::student_t_mixture(
            6.0,
            vec![0.65, 0.35],
            vec![vec![0.0; dim], vec![1.8, -1.4, 0.9, -0.6]],
            vec![vec![0.85; dim], vec![0.55; dim]],
        ),
        vec![
            DiffeoLayer::Affine {
                shift: vec![0.2, -0.1, 0.3, -0.2],
                log_scale: vec![0.15, -0.2, 0.1, 0.05],
            },
            DiffeoLayer::FunnelWarp {
                axis: 0,
                alpha: 0.5,
                cap: 3.5,
            },
            DiffeoLayer::BananaWarp {
                axis: 1,
                alpha: 0.25,
                offset: 1.0,
            },
            DiffeoLayer::SinhArcsinh {
                skew: vec![0.3, -0.2, 0.15, -0.25],
                tail: vec![1.1, 0.9, 1.05, 0.95],
            },
            DiffeoLayer::PlanarPinch {
                direction: vec![0.6, 0.8, -0.4, 0.2],
                alpha: 0.45,
                bias: -0.2,
            },
            DiffeoLayer::OrthogonalMix {
                matrix: givens_rotation(dim, 1.1),
                dim,
                shift: Some(vec![0.5, -0.3, 0.1, -0.4]),
            },
        ],
        "composed_deep",
    );
    programs.push(composed);

    for prog in &programs {
        let zs = prog.base.sample_exact(8, &mut rng);
        for z in &zs {
            let (x, ld_fwd) = prog.forward(z);
            let (z_rec, ld_inv) = prog.inverse(&x);
            let max_err = z
                .iter()
                .zip(z_rec.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-10,
                "round-trip error {max_err:.3e} >= 1e-10 for {}",
                prog.name
            );
            let ld_err = (ld_fwd + ld_inv).abs();
            assert!(
                ld_err < 1e-10,
                "log-det inverse sum error {ld_err:.3e} >= 1e-10 for {}",
                prog.name
            );
        }
    }
}

#[test]
fn analytical_gradients_match_central_finite_differences_and_oracle_traits() {
    let mut rng = Substream::new(202, PhaseDomain::Pilot, 0, 0);
    let eps = 1e-6;

    for prog in &all_single_layer_programs() {
        let desc = prog.descriptor();
        assert_eq!(desc.dim, prog.dim());
        assert_eq!(desc.affinity, ExecutionAffinity::ConcurrentWorkers);
        assert_eq!(desc.grad_source, Some(DerivativeSource::Analytical));
        assert!(desc.capabilities.contains(CapabilitySet::LOG_DENSITY));
        assert!(desc.capabilities.contains(CapabilitySet::GRAD));
        assert!(desc.capabilities.contains(CapabilitySet::BATCH_LOG_DENSITY));
        let sem = desc
            .kind
            .density_semantics()
            .expect("PushforwardProgram must have DensitySemantics");
        assert_eq!(sem.normalization, NormalizationProvenance::Exact);
        assert!(sem.includes_jacobian);

        let mut local_eval = prog.acquire_evaluator().expect("acquire_evaluator");
        let mut worker_eval = prog
            .spawn_worker_evaluator()
            .expect("spawn_worker_evaluator");

        let xs = prog.sample_exact(4, &mut rng);
        let mut flat = Vec::with_capacity(xs.len() * prog.dim());
        for x in &xs {
            flat.extend_from_slice(x);
        }
        let mut batch_out = vec![EvalOutcome::OutsideSupport; xs.len()];
        worker_eval
            .log_density_batch(&flat, xs.len(), &mut batch_out)
            .expect("batch eval");

        for (idx, x) in xs.iter().enumerate() {
            let mut grad_ana = vec![0.0; prog.dim()];
            let EvalOutcome::Finite(lp) = local_eval
                .log_density_grad(x, &mut grad_ana)
                .expect("log_density_grad")
            else {
                panic!("expected finite log_density for {}", prog.name);
            };
            let EvalOutcome::Finite(lp_batch) = batch_out[idx] else {
                panic!("expected finite batch log_density for {}", prog.name);
            };
            assert!(
                (lp - lp_batch).abs() < 1e-12,
                "batch vs scalar mismatch on {}",
                prog.name
            );

            for j in 0..prog.dim() {
                let mut xp = x.clone();
                let mut xm = x.clone();
                xp[j] += eps;
                xm[j] -= eps;
                let EvalOutcome::Finite(lpp) =
                    worker_eval.log_density(&xp).expect("log_density +eps")
                else {
                    panic!("expected finite +eps for {}", prog.name);
                };
                let EvalOutcome::Finite(lpm) =
                    worker_eval.log_density(&xm).expect("log_density -eps")
                else {
                    panic!("expected finite -eps for {}", prog.name);
                };
                let g_fd = (lpp - lpm) / (2.0 * eps);
                let rel_err = (grad_ana[j] - g_fd).abs() / grad_ana[j].abs().max(1.0);
                assert!(
                    rel_err < 1e-6,
                    "grad mismatch on {} dim {j}: ana={:.8}, fd={:.8}, rel_err={rel_err:.3e}",
                    prog.name,
                    grad_ana[j],
                    g_fd
                );
            }
        }
    }
}

#[test]
fn red_hygiene_and_solvability_gate_accept_valid_and_reject_degenerate() {
    let mut rng = Substream::new(303, PhaseDomain::Pilot, 0, 0);

    // 1. Valid unimodal skewed program should pass both Red Hygiene and Solvability Gate.
    let valid_prog = PushforwardProgram::new(
        MixBase::standard_normal(3),
        vec![
            DiffeoLayer::SinhArcsinh {
                skew: vec![0.3, -0.2, 0.25],
                tail: vec![1.05, 0.95, 1.0],
            },
            DiffeoLayer::CorrelationShear {
                rho: 0.45,
                corr_type: CorrelationType::Ar1,
            },
        ],
        "valid_skew_corr",
    );
    let hyg = check_red_hygiene(&valid_prog, &mut rng);
    assert!(
        hyg.passed,
        "expected valid program to pass hygiene: {hyg:?}"
    );
    let solv = check_solvability_gate(&valid_prog, 0.35, &mut rng);
    assert!(
        solv.solvable,
        "expected valid program to be solvable: {solv:?}"
    );

    // 2. Degenerate non-orthogonal matrix should be rejected by Red Hygiene.
    let bad_orth = PushforwardProgram::new(
        MixBase::standard_normal(3),
        vec![DiffeoLayer::OrthogonalMix {
            matrix: vec![2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            dim: 3,
            shift: None,
        }],
        "bad_orth",
    );
    let hyg_orth = check_red_hygiene(&bad_orth, &mut rng);
    assert!(!hyg_orth.passed, "non-orthogonal matrix must fail hygiene");

    // 3. Degenerate PlanarPinch with |alpha| > 1 (non-invertible) must fail hygiene & solvability.
    let bad_pinch = PushforwardProgram::new(
        MixBase::standard_normal(3),
        vec![DiffeoLayer::PlanarPinch {
            direction: vec![1.0, 0.0, 0.0],
            alpha: 1.5,
            bias: 0.0,
        }],
        "bad_pinch",
    );
    let solv_pinch = check_solvability_gate(&bad_pinch, 0.35, &mut rng);
    assert!(
        !solv_pinch.solvable,
        "non-invertible pinch must be rejected"
    );

    // 4. Degenerate Student-t with df < 2.5 (infinite variance) must be rejected.
    let bad_t = PushforwardProgram::new(
        MixBase {
            kind: BaseKind::StudentT { df: 1.2 },
            weights: vec![1.0],
            means: vec![vec![0.0; 3]],
            scales: vec![vec![1.0; 3]],
        },
        vec![],
        "bad_student_t",
    );
    assert!(!check_red_hygiene(&bad_t, &mut rng).passed);
}

#[test]
fn exact_evaluation_detects_mode_collapse_via_latent_tvd() {
    let mut rng = Substream::new(404, PhaseDomain::Production, 0, 0);
    let prog = PushforwardProgram::new(
        MixBase::gaussian_mixture(
            vec![0.6, 0.4],
            vec![vec![-3.0, 0.0, 0.0], vec![3.0, 0.0, 0.0]],
            vec![vec![0.45; 3], vec![0.45; 3]],
        ),
        vec![DiffeoLayer::OrthogonalMix {
            matrix: givens_rotation(3, 0.6),
            dim: 3,
            shift: None,
        }],
        "bimodal_rot",
    );

    // Exact draws should have low error and low mode TVD.
    let exact_draws = prog.sample_exact(300, &mut rng);
    let m_exact = evaluate_against_exact(&prog, &exact_draws, None, 300, &mut rng);
    assert!(
        m_exact.mode_tvd < 0.08,
        "exact draws should have near-zero mode_tvd, got {}",
        m_exact.mode_tvd
    );

    // Draws trapped strictly in mode 0 should have mode_tvd ~= 0.40!
    let mode0_only = PushforwardProgram::new(
        MixBase::gaussian_mixture(vec![1.0], vec![vec![-3.0, 0.0, 0.0]], vec![vec![0.45; 3]]),
        prog.layers.clone(),
        "mode0_only",
    );
    let collapsed = mode0_only.sample_exact(200, &mut rng);
    let m_bad = evaluate_against_exact(&prog, &collapsed, None, 250, &mut rng);
    assert!(
        (m_bad.mode_tvd - 0.40).abs() < 0.05,
        "expected mode_tvd ~= 0.40 for collapsed draws, got {}",
        m_bad.mode_tvd
    );
    assert!(m_bad.combined_error >= 0.35);
}

/// Deliberately weak short-step local HMC solver starting near the origin with tiny step size.
/// Easily gets trapped in a single basin of multimodal targets and misses funnel tails, while
/// falsely reporting clean `Rhat = 1.01` (classic silent failure!).
fn weak_short_step_hmc(program: &PushforwardProgram, rng: &mut Substream) -> SolverOutput {
    let d = program.dim();
    let mut q = vec![0.0; d];
    for qi in &mut q {
        *qi = 0.05 * rng.normal_f64();
    }
    let mut g = vec![0.0; d];
    let mut lp = program.log_density_and_grad(&q, &mut g);
    let eps = 0.08;
    let n_leapfrog = 3;
    let mut draws = Vec::with_capacity(120);
    let mut n_evals = 1_u64;

    for step in 0..160 {
        let mut p = vec![0.0; d];
        rng.fill_normal_f64(&mut p);
        let ke0: f64 = 0.5 * p.iter().map(|v| v * v).sum::<f64>();

        let mut ql = q.clone();
        let mut pl = p.clone();
        let mut gl = g.clone();
        let mut lp_new = lp;
        for lf in 0..n_leapfrog {
            if lf == 0 {
                for j in 0..d {
                    pl[j] += 0.5 * eps * gl[j];
                }
            }
            for j in 0..d {
                ql[j] += eps * pl[j];
            }
            lp_new = program.log_density_and_grad(&ql, &mut gl);
            n_evals += 1;
            let mult = if lf + 1 < n_leapfrog { eps } else { 0.5 * eps };
            for j in 0..d {
                pl[j] += mult * if gl[j].is_finite() { gl[j] } else { 0.0 };
            }
        }
        let ke1: f64 = 0.5 * pl.iter().map(|v| v * v).sum::<f64>();
        let dh = (lp_new - ke1) - (lp - ke0);
        if dh.is_finite() && rng.uniform_f64().ln() < dh {
            q = ql;
            lp = lp_new;
            g = gl;
        }
        if step >= 40 {
            draws.push(q.clone());
        }
    }

    SolverOutput::mcmc(draws, Some(1.01), 0, n_evals)
}

#[test]
fn fuzzer_discovers_failures_shrinks_with_ddmin_and_is_deterministic() {
    let config = BayesAflConfig {
        dim: 3,
        seed: 777,
        generations: 2,
        population_size: 4,
        max_layers: 4,
        n_ref_samples: 128,
        error_threshold: 0.25,
        silent_rhat_max: 1.05,
        silent_khat_max: 0.50,
        enforce_solvability_gate: true,
        solvability_max_error: 0.45,
        shrink_findings: true,
    };

    let report1 = run_bayes_afl(&config, weak_short_step_hmc);
    let report2 = run_bayes_afl(&config, weak_short_step_hmc);

    // 1. Determinism across identical seeds (and across parallel/sequential builds).
    assert_eq!(report1.total_evaluated, report2.total_evaluated);
    assert_eq!(report1.hygiene_rejected, report2.hygiene_rejected);
    assert_eq!(report1.coverage_buckets, report2.coverage_buckets);
    assert_eq!(report1.findings.len(), report2.findings.len());
    assert_eq!(report1.result, report2.result);

    // 2. Fuzzer must discover at least one verified failure against weak_short_step_hmc.
    assert!(
        !report1.findings.is_empty(),
        "expected Bayes-AFL to discover failures against weak_short_step_hmc"
    );
    assert!(
        report1
            .findings
            .iter()
            .any(|f| matches!(f.failure_mode, FailureMode::SilentFailure)),
        "expected at least one SilentFailure since weak_short_step_hmc reports Rhat=1.01"
    );

    // 3. Canonical InferenceResult must be AuditVerdict with passed = false.
    match report1.result.payload() {
        ResultPayload::AuditVerdict { data, diagnostics } => {
            assert!(!data.passed);
            assert_eq!(diagnostics.checks_failed, report1.findings.len());
            assert_ne!(data.refusal_reasons, [] as [String; 0]);
        }
        other => panic!("expected AuditVerdict payload, got {other:?}"),
    }

    // 4. Direct ddmin test: construct a 4-layer failing bimodal program where 3 layers are
    //    redundant (mild affine, mild correlation, orthogonal rotation) and verify ddmin
    //    shrinks it to a strictly smaller failing core!
    let mut shrink_rng = Substream::new(888, PhaseDomain::Pilot, 0, 0);
    let seeds = make_initial_seeds(3, &mut shrink_rng);
    let base_bimodal = seeds[1].base.clone();
    let bloated = PushforwardProgram::new(
        base_bimodal,
        vec![
            DiffeoLayer::Affine {
                shift: vec![0.1, -0.1, 0.05],
                log_scale: vec![0.05, -0.05, 0.02],
            },
            DiffeoLayer::CorrelationShear {
                rho: 0.25,
                corr_type: CorrelationType::Ar1,
            },
            DiffeoLayer::BananaWarp {
                axis: 0,
                alpha: 0.25,
                offset: 1.0,
            },
            DiffeoLayer::OrthogonalMix {
                matrix: givens_rotation(3, 0.5),
                dim: 3,
                shift: None,
            },
        ],
        "bloated_failing",
    );

    let reproduces = |cand: &PushforwardProgram| -> bool {
        let mut s_rng = Substream::new(999, PhaseDomain::Production, 0, 0);
        let out = weak_short_step_hmc(cand, &mut s_rng);
        let mut e_rng = Substream::new(999, PhaseDomain::Resampling, 0, 0);
        let m = evaluate_against_exact(cand, &out.draws, None, 160, &mut e_rng);
        m.combined_error >= 0.25
    };
    assert!(
        reproduces(&bloated),
        "bloated program must reproduce failure before shrinking"
    );

    let shrunk = shrink_failing_program(&bloated, reproduces, &mut shrink_rng);
    assert!(
        shrunk.layers.len() < bloated.layers.len(),
        "ddmin should drop redundant layers: before={}, after={}",
        bloated.layers.len(),
        shrunk.layers.len()
    );
    assert!(
        reproduces(&shrunk),
        "shrunk program must still reproduce the failure"
    );
    assert!(
        check_red_hygiene(&shrunk, &mut shrink_rng).passed,
        "shrunk program must remain Red-Hygiene valid"
    );
}

#[test]
fn out_of_range_dim_refuses_cleanly_and_never_passes_with_zero_checks() {
    for invalid_dim in [0, 1, 13, 32] {
        let cfg = BayesAflConfig {
            dim: invalid_dim,
            generations: 1,
            population_size: 2,
            ..BayesAflConfig::default()
        };
        let report = run_bayes_afl(&cfg, |_prog, _rng| {
            panic!("solver must not be called for out-of-range dim={invalid_dim}")
        });
        assert_eq!(report.total_evaluated, 0);
        match report.result.payload() {
            ResultPayload::AuditVerdict { data, diagnostics } => {
                assert!(
                    !data.passed,
                    "dim={invalid_dim} must not return passed=true with checks_run=0"
                );
                assert_eq!(diagnostics.checks_run, 0);
                assert_eq!(diagnostics.checks_failed, 0);
                assert!(
                    !data.refusal_reasons.is_empty(),
                    "dim={invalid_dim} must report refusal reason"
                );
            }
            other => panic!("expected AuditVerdict payload, got {other:?}"),
        }
    }
}

#[test]
fn ddmin_shrinking_preserves_original_failure_mode() {
    let cfg = BayesAflConfig {
        dim: 2,
        generations: 1,
        population_size: 4,
        n_ref_samples: 120,
        error_threshold: 0.25,
        silent_rhat_max: 1.05,
        silent_khat_max: 0.7,
        enforce_solvability_gate: false,
        shrink_findings: true,
        seed: 31415,
        ..BayesAflConfig::default()
    };

    // Solver that fails silently on programs with >= 2 layers, emits a flagged failure on
    // 1-layer programs, and returns non-finite draws on 0-layer programs.
    // Without failure-mode preservation, ddmin would shrink past the SilentFailure boundary
    // into FlaggedFailure or NonFiniteOutput.
    let mode_drifting_solver = |prog: &PushforwardProgram, _rng: &mut Substream| -> SolverOutput {
        let draws = if prog.layers.is_empty() {
            vec![vec![f64::NAN, 0.0]; 32]
        } else {
            vec![vec![12.0, -12.0]; 32]
        };
        let (rhat, n_divergent) = if prog.layers.len() == 1 {
            (Some(2.5), 10)
        } else {
            (Some(1.0), 0)
        };
        SolverOutput {
            draws,
            log_weights: None,
            rhat,
            pareto_khat: Some(0.1),
            n_divergent,
            stage_used: 1,
            n_evals: 0,
        }
    };

    let report = run_bayes_afl(&cfg, mode_drifting_solver);
    assert!(
        !report.findings.is_empty(),
        "expected at least one verified finding"
    );
    let mut saw_silent = false;
    for finding in &report.findings {
        if finding.failure_mode == FailureMode::SilentFailure {
            saw_silent = true;
            let shrunk = finding
                .shrunk_program
                .as_ref()
                .expect("shrink_findings=true must populate shrunk_program");
            assert!(
                shrunk.layers.len() >= 2,
                "SilentFailure must not shrink into 1-layer FlaggedFailure or 0-layer NonFiniteOutput: got {} layers",
                shrunk.layers.len()
            );
            let mut s_rng = Substream::new(cfg.seed, PhaseDomain::Production, 0, 0);
            let out = mode_drifting_solver(shrunk, &mut s_rng);
            assert_eq!(out.rhat, Some(1.0));
            assert_eq!(out.n_divergent, 0);
            assert!(out.draws.iter().all(|r| r.iter().all(|v| v.is_finite())));
        }
    }
    assert!(
        saw_silent,
        "expected at least one SilentFailure finding to test mode preservation"
    );
}
