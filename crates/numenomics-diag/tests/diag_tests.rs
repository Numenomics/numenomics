use numenomics_core::result::{RhatStatus, TailIndexOutcome, TailIndexQuality};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::{bulk_ess, bulk_tail_ess};
use numenomics_diag::psis::{
    HzPsisConfig, HzPsisMode, TiedWeightsPolicy, compute_hz_psis, compute_hz_psis_with_config,
    hurwitz_zero_offset, hurwitz_zero_offset_fast, hurwitz_zeta, hz_psis_offset,
};
use numenomics_diag::rhat::{rank_split_rhat, rank_split_rhat_and_bulk_ess};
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

    // Verify scale invariance holds across many seeds (no 1-ULP midpoint tie-break drift).
    for seed in 0..20_u64 {
        let c_seed = gen_iid_normal_chains(4, 250, seed);
        let c_refs: Vec<&[f64]> = c_seed.iter().map(Vec::as_slice).collect();
        let ro = rank_split_rhat(&c_refs);
        let s_seed: Vec<Vec<f64>> = c_seed
            .iter()
            .map(|ch| ch.iter().map(|&x| x * 1e-200).collect())
            .collect();
        let s_refs: Vec<&[f64]> = s_seed.iter().map(Vec::as_slice).collect();
        let rs = rank_split_rhat(&s_refs);
        assert!(
            (rs.value - ro.value).abs() < 1e-12,
            "seed={seed}: 1e-200 rescaling changed Rhat: orig={} vs scaled={}",
            ro.value,
            rs.value
        );
    }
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
    assert!(k_light < 0.5, "expected light-tail k < 0.5, got {k_light}");
    assert_eq!(res_light.quality, TailIndexQuality::Good);
    assert!(res_light.k_hat_gmr.is_some());
    assert!(res_light.k_hat_2nd.is_some());
    assert!(res_light.k_hat_safe.is_some());
    assert!(res_light.k_hat_fisher.is_some());
    assert!(res_light.tail_drift.is_some());
    assert!(res_light.ess_is > 1000.0);

    // 2. Heavy-tailed Pareto weights: w ~ Pareto(alpha = 1 / 1.1) => log w = 1.1 * Exp(1).
    let heavy_lw: Vec<f64> = (0..n).map(|_| -1.1 * rng.uniform_f64().ln()).collect();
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
        observable_poly: vec![1.0],
        stein_p0: vec![0.0, -1.0],
        stein_p1: vec![1.0],
        abs_moment_bounds: vec![],
    };
    let artifact = numenomics_diag::UnverifiedProofArtifact {
        target_digest: digest,
        claimed_lower: 0.0,
        claimed_upper: 2.0,
        proof_kind: numenomics_diag::ProofKind::SteinSos,
        proof_inputs: numenomics_diag::ProofInputs::SteinSos(
            numenomics_diag::SteinSosProofArtifact {
                lower_proof: numenomics_diag::SteinSosSideProof {
                    g_coeffs: vec![0.0],
                    gram_dim: 1,
                    gram_cholesky_lower: vec![0.0],
                },
                upper_proof: numenomics_diag::SteinSosSideProof {
                    g_coeffs: vec![0.0],
                    gram_dim: 1,
                    gram_cholesky_lower: vec![0.0],
                },
                tolerance: 1e-12,
            },
        ),
    };
    let cert = numenomics_diag::verify_proof_artifact(
        &artifact,
        &numenomics_diag::VerificationTarget::SteinSos(&target),
    )
    .expect("re-exported verifier should mint certificate");
    assert_eq!(
        cert.verifier_id(),
        numenomics_diag::SteinSosVerifier::VERIFIER_ID
    );
}

#[test]
fn hz_psis_five_distinct_weights_no_panic_and_accepts_neg_inf_zero_weights() {
    // Regression for psis.rs:311 panic on 5 distinct finite weights.
    let five = [-5.0, -4.0, -3.0, -2.0, -1.0];
    let res5 = compute_hz_psis(&five, TiedWeightsPolicy::Undefined);
    assert_eq!(res5.smoothed_log_weights.len(), 5);
    assert!(res5.ess_is > 0.0 && res5.ess_is <= 5.0);

    // Regression for psis.rs:261: legitimate zero-weight particles (-inf) must be accepted.
    let mut rng = Substream::new(777, PhaseDomain::Production, 0, 0);
    let mut lw: Vec<f64> = (0..400).map(|_| 0.25 * rng.normal_f64()).collect();
    for x in lw.iter_mut().take(40) {
        *x = f64::NEG_INFINITY;
    }
    let res_zero = compute_hz_psis(&lw, TiedWeightsPolicy::Undefined);
    assert!(
        matches!(res_zero.tail_index, TailIndexOutcome::Finite(k) if k.is_finite() && k < 0.5),
        "expected finite light-tail k with zero-weight particles, got {:?}",
        res_zero.tail_index
    );
    assert_eq!(res_zero.quality, TailIndexQuality::Good);
}

#[test]
fn antithetic_ess_exceeds_the_draws_but_stays_bounded() {
    // Like `posterior`, `tau >= 1 / log10(N)` bounds the ESS of alternating chains, not `N`.
    let chains: Vec<Vec<f64>> = (0..4)
        .map(|c| {
            (0..200)
                .map(|i| if (i + c) % 2 == 0 { 1.0 } else { -1.0 } * (1.0 + 1e-3 * f64::from(i)))
                .collect()
        })
        .collect();
    let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
    let ess = bulk_tail_ess(&refs).ess_bulk;
    let n = 800.0_f64;
    assert!(ess > n && ess <= n * n.log10() * (1.0 + 1e-12), "{ess}");
}

/// `m` AR(1) chains of `n` draws from a Lehmer generator that R reproduces exactly, rounded down
/// to multiples of `1 / grid` if `grid > 0`.
fn lehmer_ar1(m: usize, n: usize, phi: f64, grid: f64) -> Vec<Vec<f64>> {
    let mut state = 1_u64;
    (0..m)
        .map(|_| {
            let mut v = 0.0;
            (0..n)
                .map(|_| {
                    state = state * 16_807 % 2_147_483_647;
                    v = phi * v + f64::from(u32::try_from(state).unwrap()) / 2_147_483_647.0 - 0.5;
                    if grid > 0.0 {
                        (v * grid).floor() / grid
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn ess_and_rhat_match_the_posterior_r_package() {
    // `ess_bulk`, `ess_tail` and `rhat` from the R code of stan-dev/posterior 1.8.1, on plain,
    // odd-length, antithetic, single-chain, tied and unmixed draws.
    let golden = [
        (
            4,
            200,
            0.00,
            0.0,
            [765.976_200_86, 774.328_829_584, 1.000_619_333_55],
        ),
        (
            4,
            201,
            0.90,
            0.0,
            [65.436_402_929_9, 168.319_765_31, 1.063_331_216_61],
        ),
        (
            4,
            200,
            -0.70,
            0.0,
            [2_322.471_989_59, 620.644_050_551, 0.996_993_566_857],
        ),
        (
            2,
            1_000,
            0.50,
            0.0,
            [703.212_615_057, 1_138.298_965_21, 1.000_972_198_97],
        ),
        (
            1,
            64,
            0.30,
            0.0,
            [40.227_791_008, 68.395_367_627_3, 1.001_336_551_22],
        ),
        (
            4,
            200,
            0.50,
            4.0,
            [283.562_484_426, 444.210_836_267, 1.003_852_512_09],
        ),
        (
            4,
            25,
            0.99,
            0.0,
            [6.912_181_013_86, 17.265_873_376_3, 2.802_809_276_22],
        ),
    ];
    for (m, n, phi, grid, want) in golden {
        let chains = lehmer_ar1(m, n, phi, grid);
        let refs: Vec<&[f64]> = chains.iter().map(Vec::as_slice).collect();
        let ess = bulk_tail_ess(&refs);
        let rhat = rank_split_rhat(&refs);
        for (got, want) in [ess.ess_bulk, ess.ess_tail, rhat.value].iter().zip(want) {
            assert!(
                (got / want - 1.0).abs() < 1e-7,
                "{m} {n} {phi}: {got} vs {want}"
            );
        }
        assert_eq!(bulk_ess(&refs), ess.ess_bulk);
        assert_eq!(rank_split_rhat_and_bulk_ess(&refs), (rhat, ess.ess_bulk));
    }
}

#[test]
fn rank_split_rhat_handles_extreme_finite_max_inputs_without_overflow() {
    // Median is negative (~ -0.5 * f64::MAX), so `f64::MAX - med` would overflow to +Inf
    // without the scale-safe `|x/2 - med/2|` folded subtraction.
    let c1 = vec![
        -f64::MAX,
        -0.5 * f64::MAX,
        -0.25 * f64::MAX,
        f64::MAX,
        -f64::MAX,
        -0.5 * f64::MAX,
        -0.25 * f64::MAX,
        f64::MAX,
    ];
    let c2 = vec![
        -0.5 * f64::MAX,
        -f64::MAX,
        f64::MAX,
        -0.25 * f64::MAX,
        -0.5 * f64::MAX,
        -f64::MAX,
        f64::MAX,
        -0.25 * f64::MAX,
    ];
    let res = rank_split_rhat(&[&c1, &c2]);
    assert_eq!(res.status, RhatStatus::Finite);
    assert!(
        res.value.is_finite(),
        "expected finite Rhat, got {}",
        res.value
    );
    assert!(
        res.rhat_folded.is_finite(),
        "folded Rhat overflowed: {}",
        res.rhat_folded
    );
}

#[test]
fn paper14_hurwitz_zeta_and_zero_offset_match_exact_identities() {
    // 1. Exact Hurwitz zeta identities:
    //    zeta(2, 1) = pi^2 / 6
    let z2 = hurwitz_zeta(2.0, 1.0);
    let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
    assert!(
        (z2 - pi2_6).abs() < 1e-13,
        "zeta(2, 1)={z2}, expected {pi2_6}"
    );
    //    zeta(0.5, 0.5) = (sqrt(2) - 1) * zeta(0.5) ~= -0.6048986434216305
    let z_half = hurwitz_zeta(0.5, 0.5);
    assert!(
        (z_half - (-0.604_898_643_421_630_5)).abs() < 1e-12,
        "zeta(0.5, 0.5)={z_half}"
    );
    //    Out-of-domain inputs return NaN.
    assert!(hurwitz_zeta(1.0, 0.5).is_nan());
    assert!(hurwitz_zeta(0.0, 0.5).is_nan());
    assert!(hurwitz_zeta(0.5, 0.0).is_nan());
    assert!(hurwitz_zeta(f64::NAN, 0.5).is_nan());

    // 2. Exact root delta*(k) solving zeta(k, delta*) = 0 and Chebyshev approximation bound <= 7.5e-5.
    let ks = [0.0, 0.02, 0.1, 0.25, 0.5, 0.7, 0.85, 0.95, 0.99, 0.998];
    let mut prev_delta = 1.0_f64;
    for &k in &ks {
        let d_exact = hurwitz_zero_offset(k).expect("valid k in [0, 1)");
        let d_fast = hurwitz_zero_offset_fast(k).expect("valid k in [0, 1)");
        assert!(d_exact > 0.0 && d_exact <= 0.5);
        assert!(
            d_exact <= prev_delta,
            "delta*(k) must be decreasing: k={k}, prev={prev_delta}, curr={d_exact}"
        );
        prev_delta = d_exact;
        if k > 0.0 {
            let resid = hurwitz_zeta(k, d_exact).abs();
            assert!(resid < 1e-12, "zeta({k}, {d_exact}) residual={resid:e}");
        } else {
            assert_eq!(d_exact, 0.5);
            assert_eq!(d_fast, 0.5);
        }
        assert!(
            (d_fast - d_exact).abs() <= 7.5e-5,
            "Chebyshev error exceeded 7.5e-5 at k={k}: exact={d_exact}, fast={d_fast}"
        );
    }
    assert!(hurwitz_zero_offset(-0.1).is_none());
    assert!(hurwitz_zero_offset(1.0).is_none());
    assert!(hurwitz_zero_offset_fast(1.0).is_none());
}

#[test]
fn paper14_algorithm1_uses_hurwitz_delta_reg_and_differs_from_midpoint_psis() {
    // Pareto(1, k=0.65) draws: 0 < k_hat < 1 triggers Paper 14 Algorithm 1 delta_reg < 0.5.
    let mut rng = Substream::new(1414, PhaseDomain::Production, 0, 0);
    let n = 4000;
    let lw: Vec<f64> = (0..n).map(|_| -0.65 * rng.uniform_f64().ln()).collect();

    let res_hz = compute_hz_psis(&lw, TiedWeightsPolicy::Undefined);
    let res_mid = compute_hz_psis_with_config(
        &lw,
        &HzPsisConfig {
            mode: HzPsisMode::StandardMidpoint,
            ..HzPsisConfig::default()
        },
    );
    let res_pure = compute_hz_psis_with_config(
        &lw,
        &HzPsisConfig {
            mode: HzPsisMode::PureOffset { k_cap: 0.92 },
            exact_offset: true,
            ..HzPsisConfig::default()
        },
    );
    let res_analytic = compute_hz_psis_with_config(
        &lw,
        &HzPsisConfig {
            mode: HzPsisMode::Analytic,
            ..HzPsisConfig::default()
        },
    );

    let k_hat = res_hz.k_hat.expect("finite k_hat");
    assert!(k_hat > 0.3 && k_hat < 0.95, "unexpected k_hat={k_hat}");

    let (expected_delta, _) = hz_psis_offset(k_hat, res_hz.tail_len, 1.5, 0.96, false);
    assert!((res_hz.delta_used - expected_delta).abs() < 1e-14);
    assert!(
        res_hz.delta_used < 0.45,
        "expected Hurwitz-zeta delta_reg strictly below 0.5, got {}",
        res_hz.delta_used
    );
    assert_eq!(res_mid.delta_used, 0.5);
    assert!(res_pure.delta_used < res_hz.delta_used);
    assert_eq!(res_analytic.delta_used, 0.5);

    // Top smoothed weight under uncapped HZ-PSIS (delta_reg < 0.5) must strictly exceed
    // standard midpoint capped PSIS, eliminating negative Hurwitz-zeta bias.
    let max_idx = lw
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("non-empty")
        .0;
    assert!(
        res_hz.smoothed_log_weights[max_idx] > res_mid.smoothed_log_weights[max_idx],
        "expected HZ-PSIS top log-weight ({}) > midpoint capped ({})",
        res_hz.smoothed_log_weights[max_idx],
        res_mid.smoothed_log_weights[max_idx]
    );

    // All modes produce properly normalized log-weights summing to 1.
    for res in [&res_hz, &res_mid, &res_pure, &res_analytic] {
        let w_sum: f64 = res.smoothed_log_weights.iter().map(|&w| w.exp()).sum();
        assert!(
            (w_sum - 1.0).abs() < 1e-10,
            "smoothed weights must sum to 1, got {w_sum}"
        );
    }

    // Shift invariance (scale equivariance of linear weights) even at huge offset -1e20.
    let lw_shifted: Vec<f64> = lw.iter().map(|&x| x - 1e6).collect();
    let res_shifted = compute_hz_psis(&lw_shifted, TiedWeightsPolicy::Undefined);
    assert!((res_shifted.k_hat.unwrap() - k_hat).abs() < 1e-10);
    assert!((res_shifted.delta_used - res_hz.delta_used).abs() < 1e-10);
    assert!((res_shifted.ess_is - res_hz.ess_is).abs() < 1e-8);

    // Boundary k_hat >= 1.0 falls back to capped midpoint (delta_used == 0.5) per Algorithm 1 Step 4.
    let heavy_lw: Vec<f64> = (0..n).map(|_| -1.35 * rng.uniform_f64().ln()).collect();
    let res_heavy = compute_hz_psis(&heavy_lw, TiedWeightsPolicy::Undefined);
    assert!(res_heavy.k_hat.unwrap() >= 1.0);
    assert_eq!(res_heavy.delta_used, 0.5);
}

#[test]
fn paper14_algorithm1_sol_regressions_small_s_shift_invariance_creg_and_zeta_domain() {
    // P1: S = 10 has scheduled M = floor(0.2 * 10) = 2 < 5 => must NOT clamp M to 5;
    // return normalized raw weights through the fallback with tail_len == 0 and k_hat == None.
    let small_lw: Vec<f64> = (0_u32..10).map(|i| 0.5 * f64::from(i)).collect();
    let res_small = compute_hz_psis(&small_lw, TiedWeightsPolicy::Undefined);
    assert_eq!(res_small.tail_len, 0);
    assert!(res_small.k_hat.is_none());
    assert_eq!(res_small.quality, TailIndexQuality::Fail);
    assert_eq!(res_small.delta_used, 0.5);
    let max_small = small_lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum_small: f64 = small_lw.iter().map(|&x| (x - max_small).exp()).sum();
    for (&got, &raw) in res_small.smoothed_log_weights.iter().zip(small_lw.iter()) {
        let expected = (raw - max_small) - sum_small.ln();
        assert!((got - expected).abs() < 1e-13);
    }

    // P1 (tied small-S): 10 identical weights with Sentinel(0.0) must still fail on invalid M < 5
    // rather than returning Good through the exact-tie fast path.
    let small_tied = vec![-1.25; 10];
    let res_small_tied = compute_hz_psis(&small_tied, TiedWeightsPolicy::Sentinel(0.0));
    assert_eq!(res_small_tied.tail_len, 0);
    assert!(res_small_tied.k_hat.is_none());
    assert_eq!(res_small_tied.quality, TailIndexQuality::Fail);
    assert_eq!(res_small_tied.delta_used, 0.5);

    // P2a: Exact shift invariance of the ENTIRE smoothed_log_weights vector under shift -2^52.
    let spaced_25: Vec<f64> = (0_u32..25).map(|i| 0.5 * f64::from(i)).collect();
    let shift = -(2.0_f64.powi(52));
    let shifted_25: Vec<f64> = spaced_25.iter().map(|&x| x + shift).collect();
    let base_25 = compute_hz_psis(&spaced_25, TiedWeightsPolicy::Undefined);
    let sh_25 = compute_hz_psis(&shifted_25, TiedWeightsPolicy::Undefined);
    assert_eq!(base_25.tail_len, 5);
    assert_eq!(sh_25.tail_len, 5);
    for (i, (&a, &b)) in base_25
        .smoothed_log_weights
        .iter()
        .zip(sh_25.smoothed_log_weights.iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-12,
            "shift invariance broken at idx {i}: base={a}, shifted={b}"
        );
    }

    // P2b: Tiny c_reg = 1e-200 must NOT overflow SNR^2 into NaN in SeReg or Analytic modes.
    let mut rng = Substream::new(2027, PhaseDomain::Production, 0, 0);
    let lw: Vec<f64> = (0..400).map(|_| -0.65 * rng.uniform_f64().ln()).collect();
    for mode in [HzPsisMode::SeReg, HzPsisMode::Analytic] {
        let res = compute_hz_psis_with_config(
            &lw,
            &HzPsisConfig {
                mode,
                c_reg: 1e-200,
                ..HzPsisConfig::default()
            },
        );
        assert!(res.delta_used.is_finite());
        assert!(
            res.smoothed_log_weights.iter().all(|w| w.is_finite()),
            "mode={mode:?} produced non-finite smoothed log-weights for c_reg=1e-200"
        );
        let w_sum: f64 = res.smoothed_log_weights.iter().map(|&w| w.exp()).sum();
        assert!((w_sum - 1.0).abs() < 1e-10);
    }

    // P2c: Legacy JSON serialized without `delta_used` must deserialize with default 0.5.
    let legacy_json = r#"{
        "tail_index": {"Finite": 0.2},
        "k_hat": 0.2,
        "sigma_hat": 0.1,
        "k_hat_gmr": 0.2,
        "tail_drift": 0.0,
        "k_hat_2nd": 0.2,
        "k_hat_safe": 0.3,
        "k_hat_fisher": 0.3,
        "quality": "Good",
        "ess_is": 100.0,
        "tail_len": 20,
        "smoothed_log_weights": [0.0]
    }"#;
    let parsed: numenomics_diag::psis::HzPsisResult =
        serde_json::from_str(legacy_json).expect("legacy HzPsisResult JSON must deserialize");
    assert_eq!(parsed.delta_used, 0.5);

    // P2d: hurwitz_zeta on extreme valid domain points (2, 1e180) and (1e30, 1).
    let z_large_a = hurwitz_zeta(2.0, 1e180);
    assert!(
        z_large_a.is_finite() && ((z_large_a - 1e-180).abs() / 1e-180) < 1e-12,
        "expected zeta(2, 1e180) == 1e-180, got {z_large_a:e}"
    );
    let z_large_s = hurwitz_zeta(1e30, 1.0);
    assert!(
        z_large_s.is_finite() && (z_large_s - 1.0).abs() < 1e-12,
        "expected zeta(1e30, 1) == 1.0, got {z_large_s:e}"
    );
}
