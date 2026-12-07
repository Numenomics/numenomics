//! Phase 2 algorithm integration tests covering Papers 05, 06, 09, and 13.

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::sync::Arc;

use numenomics_algo::crown_os::{CrownOsConfig, run_crown_os};
use numenomics_algo::fep_graph::{
    EdgeTier, FepEdgeSpec, FepError, FepGraphConfig, FepRawEdgeEstimate, FepVertexSpec,
    reconcile_fep_graph, run_fep_graph,
};
use numenomics_algo::genbayes::{
    CalibrationCriterion, GenBayesConfig, GenBayesReferenceData, GenBayesStatus, PointwiseEval,
    PointwiseLogLikOracle, SandwichMeatMode, run_genbayes,
};
use numenomics_algo::stein_sos::{SteinSosConfig, run_stein_sos};
use numenomics_core::cert::{
    CrownOsTargetSpec, CrownOsVerifier, GuaranteeLevel, Interval, IntervalBoundTarget,
    QuadraticLogTarget, SteinSosTargetSpec, SteinSosVerifier, UncertifiedReason,
};
use numenomics_core::oracle::{
    DensitySemantics, EvalOutcome, NormalizationProvenance, OracleError,
};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};

// ============================================================================
// Paper 05: CROWN-OS* Certified Evidence + Exact Tilted Sampling
// ============================================================================

#[test]
fn crown_os_2d_quadratic_certifies_integral_and_draws_exact_samples() {
    // 2D Gaussian unnormalized log-density:
    //   log p(x) = -0.5 * q0 * (x0 - mu0)^2 - 0.5 * q1 * (x1 - mu1)^2
    //            = c0 + b0 * x0 - 0.5 * q0 * x0^2 + b1 * x1 - 0.5 * q1 * x1^2
    let mu = [0.5_f64, -0.3_f64];
    let q = [1.0_f64, 2.0_f64];
    let b = [q[0] * mu[0], q[1] * mu[1]];
    let c0 = -0.5 * (q[0] * mu[0] * mu[0] + q[1] * mu[1] * mu[1]);
    let true_z = (2.0 * core::f64::consts::PI) / (q[0] * q[1]).sqrt();

    // Box [-4.5, 4.5]^2 is >= 4.0 sigma from mu in both axes; exterior mass < 1e-3.
    let target = Arc::new(QuadraticLogTarget {
        target_digest: [0x55; 32],
        const_term: c0,
        linear: b.to_vec(),
        quad_prec: q.to_vec(),
        exterior_tail_bound: 0.01,
    });
    let spec = CrownOsTargetSpec {
        domain_lower: vec![-4.5, -4.5],
        domain_upper: vec![4.5, 4.5],
        target,
    };
    let config = CrownOsConfig {
        max_cells: 256,
        target_relative_gap: 1e-3,
        n_exact_samples: 2000,
        max_rejection_proposals: 100_000,
        transcendental_error_envelope: 1e-12,
        use_tilted_envelopes: true,
        seed: 2026,
        ..CrownOsConfig::default()
    };

    let out = run_crown_os(&spec, &config).expect("CROWN-OS* run should succeed");

    // Must mint a real sealed GuaranteeLevel::Certified from CrownOsVerifier.
    let GuaranteeLevel::Certified(cert) = out.evidence_result.guarantee() else {
        panic!(
            "expected GuaranteeLevel::Certified, got {:?}",
            out.evidence_result.guarantee()
        );
    };
    assert_eq!(cert.verifier_id(), CrownOsVerifier::VERIFIER_ID);
    assert!(
        cert.verified_lower() <= true_z && true_z <= cert.verified_upper(),
        "exact Gaussian integral {true_z} not enclosed in [{}, {}]",
        cert.verified_lower(),
        cert.verified_upper()
    );

    let ResultPayload::CertifiedBound {
        lower,
        upper,
        diagnostics,
    } = out.evidence_result.payload()
    else {
        panic!("expected ResultPayload::CertifiedBound");
    };
    assert_eq!(diagnostics.verifier_id, CrownOsVerifier::VERIFIER_ID);
    assert!(*lower <= true_z && true_z <= *upper);

    // Exact i.i.d. rejection draws must match analytical mean (0.5, -0.3).
    assert_eq!(out.n_accepted, 2000);
    assert!(
        out.acceptance_rate > 0.1,
        "acceptance rate too low: {}",
        out.acceptance_rate
    );
    let mut sum0 = 0.0;
    let mut sum1 = 0.0;
    for i in 0..out.n_accepted {
        sum0 += out.accepted_samples[2 * i];
        sum1 += out.accepted_samples[2 * i + 1];
    }
    let mean0 = sum0 / (out.n_accepted as f64);
    let mean1 = sum1 / (out.n_accepted as f64);
    assert!(
        (mean0 - mu[0]).abs() < 0.08,
        "empirical mean0={mean0} too far from {}",
        mu[0]
    );
    assert!(
        (mean1 - mu[1]).abs() < 0.08,
        "empirical mean1={mean1} too far from {}",
        mu[1]
    );
}

// ============================================================================
// Paper 06: FEP Cycle-Closure Perturbation Graphs + Sherman-Morrison LOEO
// ============================================================================

#[test]
fn fep_graph_4_vertex_cycle_recovers_relative_log_z_and_localizes_corrupted_edge() {
    // 4 shifted 2D unit-variance Gaussians with distinct known exact log Z_i.
    let means = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
    let true_log_z = [0.0_f64, 1.5, -0.7, 2.3];
    let n_draws = 600;
    let half_ln_2pi = 0.5 * (2.0 * core::f64::consts::PI).ln();

    // Generate exact i.i.d. draws from each vertex using Philox4x32.
    let mut vertex_draws: Vec<Vec<f64>> = Vec::new();
    for (v, mu) in means.iter().enumerate() {
        let mut rng = Substream::new(100 + v as u64, PhaseDomain::Production, 0, 0);
        let mut buf = Vec::with_capacity(n_draws * 2);
        for _ in 0..n_draws {
            buf.push(mu[0] + rng.normal_f64());
            buf.push(mu[1] + rng.normal_f64());
        }
        vertex_draws.push(buf);
    }

    let mut vertices: Vec<FepVertexSpec<'_>> = (0..4)
        .map(|v| {
            let mu = means[v];
            let lz = true_log_z[v];
            FepVertexSpec {
                id: format!("M{v}"),
                param_names: vec!["x0".to_owned(), "x1".to_owned()],
                draws: &vertex_draws[v],
                n_draws,
                density_semantics: DensitySemantics::exact_lebesgue(),
                log_density: Box::new(move |theta: &[f64]| {
                    let dx0 = theta[0] - mu[0];
                    let dx1 = theta[1] - mu[1];
                    let lp = lz - 2.0 * half_ln_2pi - f64::midpoint(dx0 * dx0, dx1 * dx1);
                    Ok(EvalOutcome::Finite(lp))
                }),
            }
        })
        .collect();

    // 4-cycle plus diagonal chord (5 edges, 2 independent cycles).
    let edges = vec![
        FepEdgeSpec { u: 0, v: 1 },
        FepEdgeSpec { u: 1, v: 2 },
        FepEdgeSpec { u: 2, v: 3 },
        FepEdgeSpec { u: 3, v: 0 },
        FepEdgeSpec { u: 0, v: 2 },
    ];
    let config = FepGraphConfig {
        reference_vertex: 0,
        seed: 777,
        ..FepGraphConfig::default()
    };

    let out = run_fep_graph(&mut vertices, &edges, &config).expect("FEP graph run should succeed");
    assert_eq!(out.cycle_df, 2);
    assert!(
        out.suspected_outlier_edge.is_none(),
        "clean graph should have no outlier, got {:?}",
        out.suspected_outlier_edge
    );

    let ResultPayload::ModelGraphEvidence { data, diagnostics } = out.result.payload() else {
        panic!("expected ResultPayload::ModelGraphEvidence");
    };
    assert_eq!(diagnostics.edge_count, 5);
    assert!(
        diagnostics.max_cycle_residual < 0.25,
        "clean cycle residual too large: {}",
        diagnostics.max_cycle_residual
    );
    for v in 0..4 {
        let est = data.relative_log_evidences[v];
        let truth = true_log_z[v] - true_log_z[0];
        assert!(
            (est - truth).abs() < 0.12,
            "vertex M{v}: est={est}, truth={truth}"
        );
    }

    // Now deliberately corrupt edge 4 (0 -> 2, the unique diagonal chord participating in both cycles)
    // by +5.0 nats and verify Sherman-Morrison LOEO localizes edge 4!
    let mut corrupted_edges: Vec<FepRawEdgeEstimate> = out
        .edge_diagnostics
        .iter()
        .map(|d| FepRawEdgeEstimate {
            u: d.u,
            v: d.v,
            raw_delta: d.raw_delta,
            variance: d.variance,
            tier: d.tier,
            k_hat_forward: None,
            k_hat_reverse: None,
        })
        .collect();
    corrupted_edges[4].raw_delta += 5.0;

    let vertex_ids: Vec<String> = (0..4).map(|v| format!("M{v}")).collect();
    let corrupted_out = reconcile_fep_graph(&vertex_ids, &corrupted_edges, &config)
        .expect("reconciliation of corrupted graph should succeed");

    assert_eq!(
        corrupted_out.suspected_outlier_edge,
        Some(4),
        "Sherman-Morrison LOEO should localize corrupted edge 4, got {:?} (scores: {:?})",
        corrupted_out.suspected_outlier_edge,
        corrupted_out
            .edge_diagnostics
            .iter()
            .map(|e| e.loeo_delta_q)
            .collect::<Vec<_>>()
    );
    assert!(
        corrupted_out.chi2_statistic > 50.0,
        "corrupted graph should trigger high chi2, got {}",
        corrupted_out.chi2_statistic
    );
}

#[test]
fn fep_graph_dimension_lifting_preserves_exact_log_evidence_ratio() {
    // M0: 1D N(0, 1) with log Z0 = 0.0
    // M1: 2D N(0, I_2) with log Z1 = 1.25 (private parameter "y")
    let n_draws = 500;
    let half_ln_2pi = 0.5 * (2.0 * core::f64::consts::PI).ln();
    let mut rng0 = Substream::new(11, PhaseDomain::Production, 0, 0);
    let draws0: Vec<f64> = (0..n_draws).map(|_| rng0.normal_f64()).collect();
    let mut rng1 = Substream::new(12, PhaseDomain::Production, 0, 0);
    let mut draws1 = Vec::with_capacity(n_draws * 2);
    for _ in 0..n_draws {
        draws1.push(rng1.normal_f64());
        draws1.push(rng1.normal_f64());
    }

    let mut vertices = vec![
        FepVertexSpec {
            id: "M1D".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws0,
            n_draws,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |theta: &[f64]| {
                Ok(EvalOutcome::Finite(
                    -half_ln_2pi - 0.5 * theta[0] * theta[0],
                ))
            }),
        },
        FepVertexSpec {
            id: "M2D".to_owned(),
            param_names: vec!["x".to_owned(), "y".to_owned()],
            draws: &draws1,
            n_draws,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |theta: &[f64]| {
                Ok(EvalOutcome::Finite(
                    1.25 - 2.0 * half_ln_2pi
                        - f64::midpoint(theta[0] * theta[0], theta[1] * theta[1]),
                ))
            }),
        },
    ];
    let edges = vec![FepEdgeSpec { u: 0, v: 1 }];
    let out = run_fep_graph(&mut vertices, &edges, &FepGraphConfig::default())
        .expect("trans-dimensional FEP edge should succeed");

    // Trans-dimensional edge must NOT route to Tier A Direct IS.
    assert_ne!(out.edge_diagnostics[0].tier, EdgeTier::TierAIs);
    let ResultPayload::ModelGraphEvidence { data, .. } = out.result.payload() else {
        panic!("expected ModelGraphEvidence");
    };
    assert!(
        (data.relative_log_evidences[1] - 1.25).abs() < 0.15,
        "lifted relative log Z = {}, expected 1.25",
        data.relative_log_evidences[1]
    );
}

// ============================================================================
// Paper 09: Stein-Constrained Lasserre Moment-SOS Certified Bounds
// ============================================================================

#[test]
fn stein_sos_certifies_gaussian_second_and_fourth_moments() {
    // Target: X ~ N(0, 1) -> Stein operator (A g)(x) = g'(x) - x * g(x)
    // p1(x) = 1, p0(x) = -x.
    // Observable: h(x) = x^2 -> E[x^2] = 1.0.
    let spec_x2 = SteinSosTargetSpec {
        target_digest: [0x99; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: Vec::new(), // empty => demands exact-zero dyadic residuals!
    };
    let out =
        run_stein_sos(&spec_x2, &SteinSosConfig::default()).expect("Stein-SOS run should succeed");

    let GuaranteeLevel::Certified(cert) = out.result.guarantee() else {
        panic!(
            "expected GuaranteeLevel::Certified from SteinSosVerifier, got {:?}",
            out.result.guarantee()
        );
    };
    assert_eq!(cert.verifier_id(), SteinSosVerifier::VERIFIER_ID);
    assert!(
        cert.verified_lower() <= 1.0 && 1.0 <= cert.verified_upper(),
        "E[x^2] = 1.0 not in [{}, {}]",
        cert.verified_lower(),
        cert.verified_upper()
    );
    assert!(
        (cert.verified_upper() - cert.verified_lower()) < 1e-12,
        "Gaussian E[x^2] bound should be tight: [{}, {}]",
        cert.verified_lower(),
        cert.verified_upper()
    );

    let ResultPayload::CertifiedBound {
        lower,
        upper,
        diagnostics,
    } = out.result.payload()
    else {
        panic!("expected ResultPayload::CertifiedBound");
    };
    assert_eq!(diagnostics.verifier_id, SteinSosVerifier::VERIFIER_ID);
    assert!((*lower - 1.0).abs() < 1e-12 && (*upper - 1.0).abs() < 1e-12);

    // Observable: h(x) = x^4 -> E[x^4] = 3.0.
    let spec_x4 = SteinSosTargetSpec {
        target_digest: [0x9A; 32],
        observable_poly: vec![0.0, 0.0, 0.0, 0.0, 1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: Vec::new(),
    };
    let out4 = run_stein_sos(&spec_x4, &SteinSosConfig::default())
        .expect("Stein-SOS E[x^4] should succeed");
    let GuaranteeLevel::Certified(cert4) = out4.result.guarantee() else {
        panic!("expected GuaranteeLevel::Certified for E[x^4]");
    };
    assert!((cert4.verified_lower() - 3.0).abs() < 1e-12);
    assert!((cert4.verified_upper() - 3.0).abs() < 1e-12);
}

// ============================================================================
// Paper 13: Single-Pass Calibrated Generalized Bayes (MBAR Path-Sandwich)
// ============================================================================

struct MisspecifiedGaussianOracle {
    y: Vec<f64>,
    model_var: f64,
    prior_prec: f64,
    degenerate_zero_curvature: bool,
}

impl PointwiseLogLikOracle for MisspecifiedGaussianOracle {
    fn dim(&self) -> usize {
        1
    }

    fn n_obs(&self) -> usize {
        self.y.len()
    }

    fn evaluate_at(&self, theta: &[f64]) -> Result<PointwiseEval, OracleError> {
        let th = theta[0];
        let n = self.y.len();
        let inv_v = 1.0 / self.model_var;
        let mut log_liks = Vec::with_capacity(n);
        let mut scores = Vec::with_capacity(n);
        let mut obs_neg_h = Vec::with_capacity(n);
        for &yi in &self.y {
            let r = yi - th;
            log_liks.push(-0.5 * r * r * inv_v);
            scores.push(r * inv_v);
            obs_neg_h.push(if self.degenerate_zero_curvature {
                0.0
            } else {
                inv_v
            });
        }
        let total_h = if self.degenerate_zero_curvature {
            0.0
        } else {
            (n as f64) * inv_v
        };
        let p0 = if self.degenerate_zero_curvature {
            0.0
        } else {
            self.prior_prec
        };
        Ok(PointwiseEval {
            log_liks,
            scores,
            obs_neg_hessians: Some(obs_neg_h),
            total_neg_hessian: vec![total_h],
            prior_precision: vec![p0],
        })
    }
}

#[test]
fn genbayes_recovers_misspecified_gaussian_weight_and_refuses_degenerate_curvature() {
    // True data: y_i ~ N(0, true_var = 4.0); working model: N(theta, model_var = 1.0).
    // Theoretical optimal tempering weight w* = model_var / true_var = 0.25.
    let n_obs = 400;
    let true_var = 4.0_f64;
    let model_var = 1.0_f64;
    let prior_prec = 0.01_f64; // N(0, 10^2) weak prior

    let mut data_rng = Substream::new(202_613, PhaseDomain::Pilot, 0, 0);
    let mut y: Vec<f64> = (0..n_obs)
        .map(|_| true_var.sqrt() * data_rng.normal_f64())
        .collect();
    // Standardize sample mean to 0 and exact sample variance to true_var for deterministic truth.
    let y_mean = y.iter().sum::<f64>() / f64::from(n_obs);
    let s2 = y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / f64::from(n_obs);
    let scale = (true_var / s2).sqrt();
    for yi in &mut y {
        *yi = (*yi - y_mean) * scale;
    }

    let oracle = MisspecifiedGaussianOracle {
        y: y.clone(),
        model_var,
        prior_prec,
        degenerate_zero_curvature: false,
    };

    // Single-pass 3-anchor geometric schedule [0.1, 0.35, 1.0] drawn from exact tempered conjugate posteriors.
    let anchor_weights = vec![0.1, 0.35, 1.0];
    let per_anchor = 800;
    let anchor_counts = vec![per_anchor; anchor_weights.len()];
    let mut draws = Vec::with_capacity(per_anchor * anchor_weights.len());
    let mut total_log_liks = Vec::with_capacity(per_anchor * anchor_weights.len());

    let sum_y: f64 = y.iter().sum();
    let sum_y2: f64 = y.iter().map(|&yi| yi * yi).sum();
    for (k, &wk) in anchor_weights.iter().enumerate() {
        let post_prec = prior_prec + wk * f64::from(n_obs) / model_var;
        let post_mean = (wk * sum_y / model_var) / post_prec;
        let post_sd = (1.0 / post_prec).sqrt();
        let mut rng = Substream::new(900 + k as u64, PhaseDomain::Production, 0, 0);
        for _ in 0..per_anchor {
            let th = post_mean + post_sd * rng.normal_f64();
            draws.push(th);
            // Total untempered log-likelihood sum_i (-0.5 * (y_i - th)^2 / model_var)
            let ll = -0.5 * (sum_y2 - 2.0 * th * sum_y + f64::from(n_obs) * th * th) / model_var;
            total_log_liks.push(ll);
        }
    }

    let reference = GenBayesReferenceData {
        dim: 1,
        anchor_weights,
        anchor_counts,
        draws,
        total_log_liks,
    };
    let config = GenBayesConfig {
        w_min: 0.1,
        w_max: 1.0,
        n_grid: 40,
        meat_mode: SandwichMeatMode::Hc2 { leverage_cap: 0.75 },
        criterion: CalibrationCriterion::MahalanobisTrace,
        ..GenBayesConfig::default()
    };

    let out = run_genbayes(&reference, &oracle, &config).expect("GenBayes run should succeed");
    assert_eq!(out.status, GenBayesStatus::CalibratedInterior);
    let w_hat = out.w_hat.expect("w_hat should be present");
    let expected_w = model_var / true_var; // 0.25
    assert!(
        (w_hat - expected_w).abs() < 0.04,
        "calibrated w_hat={w_hat} should recover theoretical w*={expected_w}"
    );
    assert!(out.calibrated_particles.is_some());

    let ResultPayload::AuditVerdict { data, diagnostics } = out.audit_result.payload() else {
        panic!("expected ResultPayload::AuditVerdict");
    };
    assert!(data.passed);
    assert_eq!(data.refusal_reasons.len(), 0);
    assert_eq!(diagnostics.checks_failed, 0);

    // Degenerate zero-curvature input MUST return explicit refusal AuditVerdict!
    let degenerate_oracle = MisspecifiedGaussianOracle {
        y,
        model_var,
        prior_prec,
        degenerate_zero_curvature: true,
    };
    let deg_out = run_genbayes(&reference, &degenerate_oracle, &config)
        .expect("degenerate GenBayes should return refusal verdict, not panic");
    assert_eq!(deg_out.status, GenBayesStatus::SingularCovariance);
    assert!(deg_out.calibrated_particles.is_none());

    let ResultPayload::AuditVerdict {
        data: deg_data,
        diagnostics: deg_diag,
    } = deg_out.audit_result.payload()
    else {
        panic!("expected ResultPayload::AuditVerdict on degenerate input");
    };
    assert!(!deg_data.passed);
    assert_ne!(deg_data.refusal_reasons.len(), 0);
    assert!(deg_diag.checks_failed >= 1);
}

// ============================================================================
// Phase 2 P0 & P1 Regression Tests (Astra Audit Counterexamples)
// ============================================================================

/// Astra's Paper 05 P0 counterexample: a Uniform[0, 1] target whose sound interval enclosure
/// on `[lo, hi]` is `[0.0, 2.0 * hi]` (wide!), while its exact point log-density is `0.0`.
#[derive(Debug)]
struct WideEnclosureUniformTarget {
    digest: [u8; 32],
}

impl IntervalBoundTarget for WideEnclosureUniformTarget {
    fn target_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn dim(&self) -> usize {
        1
    }

    fn eval_log_density_point(&self, x: &[f64]) -> Option<f64> {
        if x.len() == 1 && (0.0..=1.0).contains(&x[0]) {
            Some(0.0)
        } else {
            None
        }
    }

    fn log_target_interval(&self, cell_lower: &[f64], cell_upper: &[f64]) -> Option<Interval> {
        if cell_lower.len() == 1 && cell_upper.len() == 1 {
            Interval::new(0.0, 2.0 * cell_upper[0].max(0.0))
        } else {
            None
        }
    }

    fn exterior_tail_upper_bound(
        &self,
        _domain_lower: &[f64],
        _domain_upper: &[f64],
    ) -> Option<f64> {
        Some(0.0)
    }
}

#[test]
fn crown_os_rejection_uses_exact_point_evaluator_not_interval_midpoint() {
    let spec = CrownOsTargetSpec {
        domain_lower: vec![0.0],
        domain_upper: vec![1.0],
        target: Arc::new(WideEnclosureUniformTarget { digest: [0xA5; 32] }),
    };
    let config = CrownOsConfig {
        max_cells: 1,
        n_exact_samples: 10_000,
        max_rejection_proposals: 200_000,
        use_tilted_envelopes: false,
        seed: 12345,
        ..CrownOsConfig::default()
    };
    let out = run_crown_os(&spec, &config).expect("CROWN-OS* should succeed");
    assert!(matches!(
        out.evidence_result.guarantee(),
        GuaranteeLevel::Certified(_)
    ));
    assert_eq!(out.n_accepted, 10_000);
    let mean = out.accepted_samples.iter().sum::<f64>() / (out.n_accepted as f64);
    // Previously this returned ~0.5815 (exp(x) bias from interval midpoint); must now be ~0.5!
    assert!(
        (mean - 0.5).abs() < 0.025,
        "exact draws mean={mean} should match Uniform(0,1) mean 0.5 (not biased 0.582)"
    );
}

#[test]
fn crown_os_quadratic_small_box_encloses_true_global_integral() {
    // Astra's Paper 05 P0 counterexample: e^{-x^2/2} on [-0.1, 0.1] with exterior_tail_bound=0.01
    // MUST compute the true box-bound Gaussian tail ceiling and enclose sqrt(2*pi) = 2.50663!
    let true_z = (2.0 * core::f64::consts::PI).sqrt();
    let target = Arc::new(QuadraticLogTarget {
        target_digest: [0x55; 32],
        const_term: 0.0,
        linear: vec![0.0],
        quad_prec: vec![1.0],
        exterior_tail_bound: 0.01,
    });
    let spec = CrownOsTargetSpec {
        domain_lower: vec![-0.1],
        domain_upper: vec![0.1],
        target,
    };
    let config = CrownOsConfig {
        max_cells: 16,
        n_exact_samples: 100,
        ..CrownOsConfig::default()
    };
    let out = run_crown_os(&spec, &config).expect("CROWN-OS* on [-0.1, 0.1] should run");
    let GuaranteeLevel::Certified(cert) = out.evidence_result.guarantee() else {
        panic!("expected Certified with honest box-bound tail ceiling");
    };
    assert!(
        cert.verified_lower() <= true_z && true_z <= cert.verified_upper(),
        "true integral {true_z} must lie inside [{}, {}]",
        cert.verified_lower(),
        cert.verified_upper()
    );
}

#[test]
fn stein_sos_rejects_unnormalizable_operator_and_never_exposes_inverted_bounds() {
    // Astra's Paper 09 P0 counterexample: h(x) = x^2, p_1 = 1, p_0 = +x => p(x) = exp(+x^2/2).
    let bad_spec = SteinSosTargetSpec {
        target_digest: [0x9F; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: Vec::new(),
    };
    let out = run_stein_sos(&bad_spec, &SteinSosConfig::default())
        .expect("run_stein_sos should return uncertified AuditVerdict, not panic");
    assert_eq!(
        out.result.guarantee(),
        &GuaranteeLevel::Uncertified {
            reason: UncertifiedReason::UnnormalizableSteinOperator
        }
    );
    let ResultPayload::AuditVerdict { data, .. } = out.result.payload() else {
        panic!("uncertified Stein-SOS must return AuditVerdict, never CertifiedBound");
    };
    assert!(!data.passed);

    // P2 regression: proper quartic target p \propto exp(-x^4/4), h = x^2, exact-zero moment bounds
    // returns Uncertified with AuditVerdict (never inverted CertifiedBound).
    let quartic_spec = SteinSosTargetSpec {
        target_digest: [0x9E; 32],
        observable_poly: vec![0.0, 0.0, 1.0],
        stein_p0: vec![0.0, 0.0, 0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: Vec::new(),
    };
    let q_out = run_stein_sos(&quartic_spec, &SteinSosConfig::default())
        .expect("quartic Stein-SOS should return cleanly");
    if !matches!(q_out.result.guarantee(), GuaranteeLevel::Certified(_)) {
        assert!(
            matches!(q_out.result.payload(), ResultPayload::AuditVerdict { data, .. } if !data.passed),
            "uncertified quartic Stein-SOS must never expose CertifiedBound"
        );
    }
}

#[test]
fn fep_graph_rejects_collapsed_smc_bridge_and_disconnected_graph() {
    // 1. Astra's Paper 06 P0 counterexample: disjoint unit-width targets [0, 1] (lp=0) and [10, 11] (lp=4).
    let mut rng = Substream::new(301, PhaseDomain::Production, 0, 0);
    let draws_u: Vec<f64> = (0..64).map(|_| rng.uniform_f64()).collect();
    let draws_v: Vec<f64> = (0..64).map(|_| 10.0 + rng.uniform_f64()).collect();
    let mut disjoint_vertices = vec![
        FepVertexSpec {
            id: "U".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws_u,
            n_draws: 64,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(|theta: &[f64]| {
                if (0.0..=1.0).contains(&theta[0]) {
                    Ok(EvalOutcome::Finite(0.0))
                } else {
                    Ok(EvalOutcome::OutsideSupport)
                }
            }),
        },
        FepVertexSpec {
            id: "V".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws_v,
            n_draws: 64,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(|theta: &[f64]| {
                if (10.0..=11.0).contains(&theta[0]) {
                    Ok(EvalOutcome::Finite(4.0))
                } else {
                    Ok(EvalOutcome::OutsideSupport)
                }
            }),
        },
    ];
    let err = run_fep_graph(
        &mut disjoint_vertices,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &FepGraphConfig::default(),
    )
    .expect_err("disjoint targets with collapsed Tier C SMC bridge MUST fail");
    assert!(
        matches!(err, FepError::BridgeCollapsed { .. }),
        "expected FepError::BridgeCollapsed, got {err:?}"
    );

    // 2. Astra's Paper 06 P1 counterexample: 3 vertices A, B, C with only edge A-B -> DisconnectedGraph!
    let ids = vec!["A".to_owned(), "B".to_owned(), "C".to_owned()];
    let raw_edges = vec![FepRawEdgeEstimate {
        u: 0,
        v: 1,
        raw_delta: 1.0,
        variance: 0.01,
        tier: EdgeTier::TierAIs,
        k_hat_forward: Some(0.1),
        k_hat_reverse: Some(0.1),
    }];
    let disc_err = reconcile_fep_graph(&ids, &raw_edges, &FepGraphConfig::default())
        .expect_err("disconnected 3-vertex graph MUST be rejected");
    assert_eq!(
        disc_err,
        FepError::DisconnectedGraph {
            reachable: 2,
            total: 3
        }
    );
}

#[test]
fn fep_graph_enforces_semantics_validates_inputs_and_routes_proportional_to_tier_a() {
    let mut rng = Substream::new(401, PhaseDomain::Production, 0, 0);
    let draws: Vec<f64> = (0..100).map(|_| rng.normal_f64()).collect();
    let half_ln_2pi = 0.5 * (2.0 * core::f64::consts::PI).ln();

    // 1. Mismatched KnownRelative ref_ids rejected.
    let mut mismatched_rel = vec![
        FepVertexSpec {
            id: "A".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws,
            n_draws: 100,
            density_semantics: DensitySemantics {
                normalization: NormalizationProvenance::KnownRelative {
                    ref_id: "ref_a".to_owned(),
                },
                ..DensitySemantics::exact_lebesgue()
            },
            log_density: Box::new(move |t: &[f64]| {
                Ok(EvalOutcome::Finite(-half_ln_2pi - 0.5 * t[0] * t[0]))
            }),
        },
        FepVertexSpec {
            id: "B".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws,
            n_draws: 100,
            density_semantics: DensitySemantics {
                normalization: NormalizationProvenance::KnownRelative {
                    ref_id: "ref_b".to_owned(),
                },
                ..DensitySemantics::exact_lebesgue()
            },
            log_density: Box::new(move |t: &[f64]| {
                Ok(EvalOutcome::Finite(-half_ln_2pi - 0.5 * t[0] * t[0]))
            }),
        },
    ];
    let sem_err = run_fep_graph(
        &mut mismatched_rel,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &FepGraphConfig::default(),
    )
    .expect_err("mismatched KnownRelative ref_ids MUST be rejected");
    assert!(matches!(sem_err, FepError::IncompatibleSemantics { .. }));

    // 2. Unnormalized vertex rejected.
    mismatched_rel[0].density_semantics = DensitySemantics::unnormalized_lebesgue();
    mismatched_rel[1].density_semantics = DensitySemantics::unnormalized_lebesgue();
    let unnorm_err = run_fep_graph(
        &mut mismatched_rel,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &FepGraphConfig::default(),
    )
    .expect_err("Unnormalized vertices MUST be rejected");
    assert!(matches!(unnorm_err, FepError::IncompatibleSemantics { .. }));

    // 3. Invalid lift_df (NaN / <= 0) and duplicate param names rejected.
    mismatched_rel[0].density_semantics = DensitySemantics::exact_lebesgue();
    mismatched_rel[1].density_semantics = DensitySemantics::exact_lebesgue();
    let bad_df_cfg = FepGraphConfig {
        lift_df: 0.0,
        ..FepGraphConfig::default()
    };
    let df_err = run_fep_graph(
        &mut mismatched_rel,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &bad_df_cfg,
    )
    .expect_err("lift_df <= 0 MUST be rejected");
    assert!(matches!(df_err, FepError::InvalidInput { .. }));

    let dup_draws: Vec<f64> = (0..200).map(|_| rng.normal_f64()).collect();
    let mut dup_verts = vec![
        FepVertexSpec {
            id: "D0".to_owned(),
            param_names: vec!["x".to_owned(), "x".to_owned()],
            draws: &dup_draws,
            n_draws: 100,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(|_| Ok(EvalOutcome::Finite(0.0))),
        },
        FepVertexSpec {
            id: "D1".to_owned(),
            param_names: vec!["x".to_owned(), "y".to_owned()],
            draws: &dup_draws,
            n_draws: 100,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(|_| Ok(EvalOutcome::Finite(0.0))),
        },
    ];
    let dup_err = run_fep_graph(
        &mut dup_verts,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &FepGraphConfig::default(),
    )
    .expect_err("duplicate parameter names MUST be rejected");
    assert!(matches!(dup_err, FepError::InvalidInput { .. }));

    // 4. Proportional targets (constant log-weights -> TiedWeightsSentinel) MUST route to Tier A!
    let mut prop_verts = vec![
        FepVertexSpec {
            id: "P0".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws,
            n_draws: 100,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |t: &[f64]| {
                Ok(EvalOutcome::Finite(-half_ln_2pi - 0.5 * t[0] * t[0]))
            }),
        },
        FepVertexSpec {
            id: "P1".to_owned(),
            param_names: vec!["x".to_owned()],
            draws: &draws,
            n_draws: 100,
            density_semantics: DensitySemantics::exact_lebesgue(),
            log_density: Box::new(move |t: &[f64]| {
                Ok(EvalOutcome::Finite(2.5 - half_ln_2pi - 0.5 * t[0] * t[0]))
            }),
        },
    ];
    let prop_out = run_fep_graph(
        &mut prop_verts,
        &[FepEdgeSpec { u: 0, v: 1 }],
        &FepGraphConfig::default(),
    )
    .expect("proportional targets should succeed");
    assert_eq!(prop_out.edge_diagnostics[0].tier, EdgeTier::TierAIs);
    let ResultPayload::ModelGraphEvidence { data, .. } = prop_out.result.payload() else {
        panic!("expected ModelGraphEvidence");
    };
    assert!((data.relative_log_evidences[1] - 2.5).abs() < 1e-9);
}

struct MissingHessianOracle {
    inner: MisspecifiedGaussianOracle,
}

impl PointwiseLogLikOracle for MissingHessianOracle {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn n_obs(&self) -> usize {
        self.inner.n_obs()
    }
    fn evaluate_at(&self, theta: &[f64]) -> Result<PointwiseEval, OracleError> {
        let mut ev = self.inner.evaluate_at(theta)?;
        ev.obs_neg_hessians = None;
        Ok(ev)
    }
}

#[test]
fn genbayes_p1_regressions_mbar_identifiability_uniform_psis_hc2_hac_and_nan_guards() {
    // 1. Astra's Paper 13 P1 counterexample: disjoint MBAR groups (-1000 vs +1000) MUST fail MBAR!
    let n_per = 50;
    let mut rng = Substream::new(501, PhaseDomain::Production, 0, 0);
    let y: Vec<f64> = (0..100).map(|_| rng.normal_f64()).collect();
    let oracle = MisspecifiedGaussianOracle {
        y: y.clone(),
        model_var: 1.0,
        prior_prec: 0.01,
        degenerate_zero_curvature: false,
    };
    let draws_disjoint: Vec<f64> = (0..2 * n_per).map(|_| rng.normal_f64()).collect();
    let mut ll_disjoint = vec![-1000.0; n_per];
    ll_disjoint.extend(vec![1000.0; n_per]);
    let ref_disjoint = GenBayesReferenceData {
        dim: 1,
        anchor_weights: vec![0.1, 1.0],
        anchor_counts: vec![n_per, n_per],
        draws: draws_disjoint,
        total_log_liks: ll_disjoint,
    };
    let out_disjoint = run_genbayes(&ref_disjoint, &oracle, &GenBayesConfig::default())
        .expect("disjoint MBAR should return refusal verdict");
    assert_eq!(out_disjoint.status, GenBayesStatus::MbarFailed);
    assert!(out_disjoint.calibrated_particles.is_none());

    // 2. Uniform-weight PSIS gate: well-specified model (w* = 1.0) with single anchor at w = 1.0
    // inside [0.2, 2.0] has uniform weights at w = 1.0 and MUST return CalibratedInterior!
    let n_obs = 400_usize;
    let mut data_rng = Substream::new(601, PhaseDomain::Pilot, 0, 0);
    let mut y_well: Vec<f64> = (0..n_obs).map(|_| data_rng.normal_f64()).collect();
    let y_mean = y_well.iter().sum::<f64>() / (n_obs as f64);
    let s2 = y_well.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / (n_obs as f64);
    let scale = (1.0 / s2).sqrt();
    for yi in &mut y_well {
        *yi = (*yi - y_mean) * scale;
    }
    let well_oracle = MisspecifiedGaussianOracle {
        y: y_well.clone(),
        model_var: 1.0,
        prior_prec: 0.01,
        degenerate_zero_curvature: false,
    };
    let post_prec = 0.01 + (n_obs as f64);
    let post_sd = (1.0 / post_prec).sqrt();
    let sum_y2: f64 = y_well.iter().map(|&v| v * v).sum();
    let n_draws = 800_usize;
    let mut draw_rng = Substream::new(602, PhaseDomain::Production, 0, 0);
    let mut draws_well: Vec<f64> = (0..n_draws)
        .map(|_| post_sd * draw_rng.normal_f64())
        .collect();
    // Standardize draws so empirical posterior variance equals exact 1/post_prec => R(1.0) == 1.0!
    let d_mean = draws_well.iter().sum::<f64>() / (n_draws as f64);
    let d_var = draws_well
        .iter()
        .map(|&v| (v - d_mean).powi(2))
        .sum::<f64>()
        / (n_draws as f64);
    let d_scale = ((1.0 / post_prec) / d_var).sqrt();
    for th in &mut draws_well {
        *th = (*th - d_mean) * d_scale;
    }
    let ll_well: Vec<f64> = draws_well
        .iter()
        .map(|&th| -0.5 * (sum_y2 + (n_obs as f64) * th * th))
        .collect();
    let ref_well = GenBayesReferenceData {
        dim: 1,
        anchor_weights: vec![1.0],
        anchor_counts: vec![n_draws],
        draws: draws_well,
        total_log_liks: ll_well,
    };
    let well_cfg = GenBayesConfig {
        w_min: 0.2,
        w_max: 2.0,
        n_grid: 30,
        meat_mode: SandwichMeatMode::Hc0,
        ..GenBayesConfig::default()
    };
    let well_out = run_genbayes(&ref_well, &well_oracle, &well_cfg)
        .expect("well-specified uniform-weight GenBayes should succeed");
    assert_eq!(
        well_out.status,
        GenBayesStatus::CalibratedInterior,
        "uniform weights at w=1.0 must pass PSIS gate, got {:?}",
        well_out.status
    );
    assert!(well_out.calibrated_particles.is_some());

    // 3. HC2 missing obs_neg_hessians MUST be refused (not silently zero leverage)!
    let no_hess_oracle = MissingHessianOracle {
        inner: MisspecifiedGaussianOracle {
            y: y_well.clone(),
            model_var: 1.0,
            prior_prec: 0.01,
            degenerate_zero_curvature: false,
        },
    };
    let hc2_cfg = GenBayesConfig {
        w_min: 0.2,
        w_max: 2.0,
        n_grid: 10,
        meat_mode: SandwichMeatMode::Hc2 { leverage_cap: 0.75 },
        ..GenBayesConfig::default()
    };
    let hc2_out = run_genbayes(&ref_well, &no_hess_oracle, &hc2_cfg)
        .expect("missing Hessians in HC2 should return refusal verdict");
    assert_eq!(hc2_out.status, GenBayesStatus::SingularCovariance);
    assert!(hc2_out.calibrated_particles.is_none());

    // 4. Bartlett HAC with lag=0 uses Paper 13 leverage-adjusted scores (strictly larger ratio than HC0).
    let bartlett_cfg = GenBayesConfig {
        w_min: 0.2,
        w_max: 2.0,
        n_grid: 5,
        meat_mode: SandwichMeatMode::BartlettHac { lag: Some(0) },
        ..GenBayesConfig::default()
    };
    let white_cfg = GenBayesConfig {
        w_min: 0.2,
        w_max: 2.0,
        n_grid: 5,
        meat_mode: SandwichMeatMode::Hc0,
        ..GenBayesConfig::default()
    };
    let bartlett_out = run_genbayes(&ref_well, &well_oracle, &bartlett_cfg).unwrap();
    let white_out = run_genbayes(&ref_well, &well_oracle, &white_cfg).unwrap();
    assert!(
        bartlett_out.path[2].ratio.unwrap() > white_out.path[2].ratio.unwrap(),
        "leverage-adjusted HAC(lag=0) ratio {:?} should exceed unadjusted HC0 {:?}",
        bartlett_out.path[2].ratio,
        white_out.path[2].ratio
    );

    // 5. NaN config threshold MUST be rejected with OracleError::DomainError!
    let nan_cfg = GenBayesConfig {
        psis_k_threshold: f64::NAN,
        ..GenBayesConfig::default()
    };
    assert!(
        matches!(
            run_genbayes(&ref_well, &well_oracle, &nan_cfg),
            Err(OracleError::DomainError { .. })
        ),
        "NaN psis_k_threshold MUST be rejected"
    );

    // 6. Strict interior check: a root lying right on search boundary w_min == w_hat MUST NOT be
    // labeled CalibratedInterior!
    let exact_root = well_out.w_hat.expect("well_out should have w_hat");
    let boundary_cfg = GenBayesConfig {
        w_min: exact_root,
        w_max: 2.0,
        n_grid: 20,
        meat_mode: SandwichMeatMode::Hc0,
        ..GenBayesConfig::default()
    };
    let boundary_out = run_genbayes(&ref_well, &well_oracle, &boundary_cfg)
        .expect("boundary root should return explicit refusal");
    assert_ne!(
        boundary_out.status,
        GenBayesStatus::CalibratedInterior,
        "root at w_min boundary must NOT be labeled CalibratedInterior"
    );
    assert!(boundary_out.calibrated_particles.is_none());
}
