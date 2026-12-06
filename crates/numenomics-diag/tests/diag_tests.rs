use numenomics_core::result::{RhatStatus, TailIndexOutcome, TailIndexQuality};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_diag::straggler::{StragglerError, compute_straggler_telemetry};

fn gen_iid_normal_chains(n_chains: usize, n_draws: usize, seed: u64) -> Vec<Vec<f64>> {
    (0..n_chains)
        .map(|c| {
            #[allow(clippy::cast_possible_truncation)]
            let mut rng = Substream::new(seed, PhaseDomain::Production, c as u32, 0);
            let mut out = vec![0.0; n_draws];
            rng.fill_normal_f64(&mut out);
            out
        })
        .collect()
}

#[test]
fn rank_split_rhat_is_scale_invariant_down_to_1e_neg200() {
    let chains = gen_iid_normal_chains(4, 250, 42);
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    let r_orig = rank_split_rhat(&refs);

    assert_eq!(r_orig.status, RhatStatus::Finite);
    assert!(r_orig.value.is_finite());
    assert!(
        r_orig.value < 1.05,
        "well-mixed iid chains should have Rhat ~ 1, got {}",
        r_orig.value
    );

    // Rescale every draw by 1e-200: exact rank-normalized split-Rhat must be preserved!
    let scaled: Vec<Vec<f64>> = chains
        .iter()
        .map(|ch| ch.iter().map(|&x| x * 1e-200).collect())
        .collect();
    let scaled_refs: Vec<&[f64]> = scaled.iter().map(Vec::as_slice).collect();
    let r_scaled = rank_split_rhat(&scaled_refs);

    assert_eq!(r_scaled.status, RhatStatus::Finite);
    assert!(r_scaled.value.is_finite());
    assert!(
        (r_scaled.value - r_orig.value).abs() < 1e-12,
        "1e-200 rescaling changed Rhat: orig={} vs scaled={}",
        r_orig.value,
        r_scaled.value
    );
}

#[test]
fn rank_split_rhat_handles_distinct_and_identical_constant_chains() {
    let c1 = vec![1.0; 100];
    let c2 = vec![2.0; 100];
    let r_div = rank_split_rhat(&[&c1, &c2]);
    assert!(r_div.value.is_infinite());
    assert_eq!(r_div.status, RhatStatus::DivergentConstantChains);

    let c3 = vec![7.25; 100];
    let c4 = vec![7.25; 100];
    let r_id = rank_split_rhat(&[&c3, &c4]);
    assert!(r_id.value.is_nan());
    assert_eq!(r_id.status, RhatStatus::UndefinedIdenticalConstants);
}

#[test]
fn bulk_and_tail_ess_on_iid_ar1_and_constant_chains() {
    // 4 chains x 500 draws = 2000 total i.i.d. draws -> ESS ~ 2000.
    let chains = gen_iid_normal_chains(4, 500, 101);
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    let ess = bulk_tail_ess(&refs);
    assert!(
        ess.ess_bulk > 1400.0 && ess.ess_bulk < 2600.0,
        "expected bulk ESS ~ 2000, got {}",
        ess.ess_bulk
    );
    assert!(
        ess.ess_tail > 1200.0 && ess.ess_tail < 2600.0,
        "expected tail ESS ~ 2000, got {}",
        ess.ess_tail
    );

    // Highly autocorrelated AR(1) with phi = 0.95 -> ESS much smaller than 2000.
    let ar1: Vec<Vec<f64>> = chains
        .iter()
        .map(|noise| {
            let mut x = Vec::with_capacity(noise.len());
            let mut cur = 0.0;
            for &e in noise {
                cur = 0.95 * cur + e;
                x.push(cur);
            }
            x
        })
        .collect();
    let ar1_refs: Vec<&[f64]> = ar1.iter().map(Vec::as_slice).collect();
    let ess_ar1 = bulk_tail_ess(&ar1_refs);
    assert!(
        ess_ar1.ess_bulk < 250.0,
        "AR(1) phi=0.95 should have low bulk ESS, got {}",
        ess_ar1.ess_bulk
    );

    // Constant chains -> 0.0 cleanly (no NaN / Inf).
    let cst1 = vec![5.0; 100];
    let cst2 = vec![5.0; 100];
    let ess_cst = bulk_tail_ess(&[&cst1, &cst2]);
    assert_eq!(ess_cst.ess_bulk, 0.0);
    assert_eq!(ess_cst.ess_tail, 0.0);
}

#[test]
fn hz_psis_distinguishes_finite_variance_heavy_tails_and_tied_weights() {
    let mut rng = Substream::new(2026, PhaseDomain::Production, 0, 0);
    let n = 2000;

    // 1. Light-tailed finite-variance log-weights: N(0, 0.25^2)
    let light_lw: Vec<f64> = (0..n).map(|_| 0.25 * rng.normal_f64()).collect();
    let res_light = compute_hz_psis(&light_lw, TiedWeightsPolicy::Undefined);
    let TailIndexOutcome::Finite(k_light) = res_light.tail_index else {
        panic!("expected finite tail index for light weights");
    };
    assert!(
        k_light < 0.5,
        "expected light-tail k < 0.5, got {k_light}"
    );
    assert_eq!(res_light.quality, TailIndexQuality::Good);
    assert!(res_light.k_hat_gmr.is_some());
    assert!(res_light.k_hat_2nd.is_some());
    assert!(res_light.k_hat_safe.is_some());
    assert!(res_light.k_hat_fisher.is_some());
    assert!(res_light.tail_drift.is_some());
    assert!(res_light.ess_is > 1000.0);

    // 2. Heavy-tailed Pareto weights: w ~ Pareto(alpha = 1 / 1.1) => log w = 1.1 * Exp(1).
    let heavy_lw: Vec<f64> = (0..n)
        .map(|_| -1.1 * rng.uniform_f64().ln())
        .collect();
    let res_heavy = compute_hz_psis(&heavy_lw, TiedWeightsPolicy::Undefined);
    let TailIndexOutcome::Finite(k_heavy) = res_heavy.tail_index else {
        panic!("expected finite tail index for heavy weights");
    };
    assert!(
        k_heavy >= 0.7,
        "expected heavy-tail k >= 0.7, got {k_heavy}"
    );
    assert_eq!(res_heavy.quality, TailIndexQuality::Fail);

    // 3. Tied weights: Paper 08 (Undefined) vs Paper 14 (Sentinel)
    let tied = vec![-1.234; 200];
    let res_p08 = compute_hz_psis(&tied, TiedWeightsPolicy::Undefined);
    assert_eq!(res_p08.tail_index, TailIndexOutcome::TiedWeightsUndefined);
    assert_eq!(res_p08.quality, TailIndexQuality::Fail);

    let res_p14 = compute_hz_psis(&tied, TiedWeightsPolicy::Sentinel(0.0));
    assert_eq!(
        res_p14.tail_index,
        TailIndexOutcome::TiedWeightsSentinel(0.0)
    );
    assert_eq!(res_p14.quality, TailIndexQuality::Good);
}

#[test]
fn straggler_prefix_survival_requires_planned_steps_and_reports_half_completed() {
    assert_eq!(
        compute_straggler_telemetry(&[10, 10], 0).unwrap_err(),
        StragglerError::ZeroPlannedSteps
    );
    assert_eq!(
        compute_straggler_telemetry(&[], 10).unwrap_err(),
        StragglerError::EmptyUnits
    );

    // Half-completed batch: 4 units each completed 50 of 100 planned steps -> mean_prefix_survival == 0.5.
    let half = compute_straggler_telemetry(&[50, 50, 50, 50], 100).unwrap();
    assert!((half.mean_prefix_survival - 0.5).abs() < 1e-12);
    assert_eq!(half.full_completion_rate, 0.0);

    // Half of units completed 100, half completed 0 -> mean_prefix_survival == 0.5.
    let split_half = compute_straggler_telemetry(&[100, 100, 0, 0], 100).unwrap();
    assert!((split_half.mean_prefix_survival - 0.5).abs() < 1e-12);
    assert!((split_half.full_completion_rate - 0.5).abs() < 1e-12);
    assert!((split_half.balance_ratio - 0.5).abs() < 1e-12);

    // Fully completed batch.
    let full = compute_straggler_telemetry(&[100, 100, 100, 100], 100).unwrap();
    assert!((full.mean_prefix_survival - 1.0).abs() < 1e-12);
    assert!((full.full_completion_rate - 1.0).abs() < 1e-12);
    assert!((full.balance_ratio - 1.0).abs() < 1e-12);
}

#[test]
fn diag_reexports_core_cert_verifiers() {
    let digest = [0x42_u8; 32];
    let target = numenomics_diag::SteinSosTargetSpec {
        target_digest: digest,
        target_poly_coeffs: vec![4.0],
    };
    let artifact = numenomics_diag::UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.0,
        claimed_upper: 2.0,
        proof_kind: numenomics_diag::ProofKind::SteinSos,
        proof_inputs: numenomics_diag::ProofInputs::SteinSos(
            numenomics_diag::SteinSosProofArtifact {
                gram_dim: 1,
                gram_cholesky_lower: vec![2.0],
                dual_poly_coeffs: vec![4.0],
                tolerance: 1e-12,
                verified_lower_candidate: 0.5,
                verified_upper_candidate: 1.5,
            },
        ),
    };
    let cert = numenomics_diag::verify_proof_artifact(
        &artifact,
        &numenomics_diag::VerificationTarget::SteinSos(&target),
    )
    .expect("re-exported verifier should mint certificate");
    assert_eq!(cert.verifier_id(), numenomics_diag::SteinSosVerifier::VERIFIER_ID);
}
