//! Phase 2 algorithm integration tests covering Papers 05 and 09.

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use std::sync::Arc;

use numenomics_algo::crown_os::{CrownOsConfig, run_crown_os};
use numenomics_algo::stein_sos::{SteinSosConfig, run_stein_sos};
use numenomics_core::cert::{
    CrownOsTargetSpec, CrownOsVerifier, GuaranteeLevel, Interval, IntervalBoundTarget,
    QuadraticLogTarget, SteinSosTargetSpec, SteinSosVerifier, UncertifiedReason,
};
use numenomics_core::result::ResultPayload;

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
