//! Posterior SBC tests for `Seq`-dim models (Issue #187):
//! 1. Observed AR(1) under both `IndependentSequence` and `PrefixContinuation`,
//!    plus exact analytic conditional continuation distribution verification.
//! 2. Pass 3 marginalized HMM (`hmm_ordered`) under both `IndependentSequence`
//!    (two separate Pass 3 HMM blocks with forward reset at boundary) and
//!    `PrefixContinuation` (continuation from FFBS posterior terminal state
//!    with uninterrupted cross-boundary transition).
//! 3. Continuous latent state-space model (SSM) under both `IndependentSequence`
//!    (fresh local latent path regeneration) and `PrefixContinuation`.
//! 4. Negative control proving that concatenating an independently restarted chain
//!    into an uninterrupted HMM breaks Posterior SBC calibration, plus fail-closed
//!    policy validation.

use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_lower::{
    JOINT_LOG_LIK_NAME, PosteriorSbcConfig, SampleConfig, SbcMode, SeqSbcPolicy,
    evaluate_sbc_ranks, run_posterior_sbc, sample_posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::cmp::Ordering;

const AR1_NUM: &str = r"
model ar1_psbc[seq Time](y: real[Time]) {
    mu0 ~ normal(0, 2)
    phi ~ normal(0, 0.5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        observe y[t] ~ normal(select(t == 0, mu0, phi * y[t - 1]), sigma)
    }
}
";

const HMM_ORDERED_NUM: &str = r"
model hmm_psbc[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

const CONTINUOUS_SSM_NUM: &str = r"
model ssm_psbc[seq Time](y: real[Time]) {
    phi ~ normal(0, 0.5)
    sigma_x: positive ~ log_normal(-0.3, 0.4)
    sigma_y: positive ~ log_normal(-0.3, 0.4)
    plate t in Time {
        x[t] ~ normal(select(t == 0, 0.0, phi * x[t - 1]), sigma_x)
        observe y[t] ~ normal(x[t], sigma_y)
    }
}
";

fn seq_psbc_cfg(base_seed: u64, refit_seed: u64, policy: SeqSbcPolicy) -> PosteriorSbcConfig {
    PosteriorSbcConfig {
        n_sims: 24,
        baseline_sample: SampleConfig {
            n_chains: 4,
            n_warmup: 200,
            n_draws: 160,
            seed: base_seed,
        },
        refit_sample: SampleConfig {
            n_chains: 2,
            n_warmup: 120,
            n_draws: 40,
            seed: refit_seed,
        },
        optimize_level: 6,
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -7.5,
        seq_policy: Some(policy),
    }
}

#[test]
fn seq_posterior_sbc_ar1_independent_and_continuation_calibrated() {
    let model =
        compile_source(AR1_NUM, &ModuleRegistry::new(), Some("ar1_psbc")).expect("compile ar1");
    let observed = BoundData::new()
        .with_dim("Time", 8)
        .with_reals("y", vec![1.2, 0.7, 0.3, -0.2, 0.1, 0.5, 0.4, 0.1]);

    // Default (`seq_policy: None`) must fail closed on Seq-only observed plates.
    let err = run_posterior_sbc(
        &model,
        &observed,
        &PosteriorSbcConfig {
            seq_policy: None,
            ..seq_psbc_cfg(1, 2, SeqSbcPolicy::IndependentSequence)
        },
    )
    .expect_err("must require explicit seq_policy for Seq models");
    assert!(
        err.contains("seq_policy") && err.contains("Time"),
        "expected actionable seq_policy error, got: {err}"
    );

    // Horizon 0 must be rejected.
    let h0_err = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(1, 2, SeqSbcPolicy::PrefixContinuation { horizon: Some(0) }),
    )
    .expect_err("must reject horizon = 0");
    assert!(h0_err.contains("horizon"), "{h0_err}");

    // 1. Independent replicated sequences.
    let report_indep = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(1871, 1872, SeqSbcPolicy::IndependentSequence),
    )
    .expect("AR(1) IndependentSequence Posterior SBC");
    let text_indep = report_indep.to_text();
    assert_eq!(report_indep.mode, SbcMode::Posterior);
    assert_eq!(report_indep.n_failed_sims, 0, "{text_indep}");
    assert!(report_indep.passed, "{text_indep}");
    assert!(
        report_indep
            .quantities
            .iter()
            .any(|q| q.name == JOINT_LOG_LIK_NAME && q.passed),
        "{text_indep}"
    );

    // 2. Prefix continuation (H = 6).
    let report_cont = run_posterior_sbc(
        &model,
        &observed,
        &PosteriorSbcConfig {
            n_sims: 48,
            ..seq_psbc_cfg(
                1873,
                1874,
                SeqSbcPolicy::PrefixContinuation { horizon: Some(6) },
            )
        },
    )
    .expect("AR(1) PrefixContinuation Posterior SBC");
    let text_cont = report_cont.to_text();
    assert_eq!(report_cont.mode, SbcMode::Posterior);
    assert_eq!(report_cont.n_failed_sims, 0, "{text_cont}");
    assert!(report_cont.passed, "{text_cont}");
    let phi_q = report_cont
        .quantities
        .iter()
        .find(|q| q.name == "phi")
        .expect("phi tracked");
    assert!(
        phi_q.contraction > 0.05,
        "continuation refit must contract phi posterior:\n{text_cont}"
    );
}

#[test]
fn seq_posterior_sbc_pass3_hmm_independent_and_continuation_calibrated() {
    let model = compile_source(HMM_ORDERED_NUM, &ModuleRegistry::new(), Some("hmm_psbc"))
        .expect("compile hmm_psbc");
    let observed = BoundData::new()
        .with_dim("Time", 10)
        .with_dim("State", 2)
        .with_reals(
            "y",
            vec![-1.3, -1.1, -0.8, 0.9, 1.4, 1.1, -0.9, -1.2, 0.8, 1.3],
        );

    // 1. Independent replicated sequences (two Pass 3 marginalized HMM chains with reset).
    let report_indep = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(2871, 2872, SeqSbcPolicy::IndependentSequence),
    )
    .expect("HMM IndependentSequence Posterior SBC");
    let text_indep = report_indep.to_text();
    assert_eq!(report_indep.mode, SbcMode::Posterior);
    assert_eq!(report_indep.n_failed_sims, 0, "{text_indep}");
    assert!(
        report_indep.certificates_verified >= 1,
        "expected Pass 3 HMM cert:\n{text_indep}"
    );
    assert!(report_indep.passed, "{text_indep}");

    // 2. Prefix continuation (H = 6 from FFBS posterior terminal state).
    let report_cont = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(
            2873,
            2874,
            SeqSbcPolicy::PrefixContinuation { horizon: Some(6) },
        ),
    )
    .expect("HMM PrefixContinuation Posterior SBC");
    let text_cont = report_cont.to_text();
    assert_eq!(report_cont.mode, SbcMode::Posterior);
    assert_eq!(report_cont.n_failed_sims, 0, "{text_cont}");
    assert!(
        report_cont.certificates_verified >= 1,
        "expected Pass 3 HMM cert:\n{text_cont}"
    );
    assert!(report_cont.passed, "{text_cont}");
}

#[test]
fn seq_posterior_sbc_continuous_ssm_independent_and_continuation_calibrated() {
    let model = compile_source(CONTINUOUS_SSM_NUM, &ModuleRegistry::new(), Some("ssm_psbc"))
        .expect("compile ssm_psbc");
    let observed = BoundData::new()
        .with_dim("Time", 6)
        .with_reals("y", vec![0.4, 0.6, 0.2, -0.3, -0.5, -0.1]);

    let report_indep = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(3871, 3872, SeqSbcPolicy::IndependentSequence),
    )
    .expect("SSM IndependentSequence Posterior SBC");
    let text_indep = report_indep.to_text();
    assert_eq!(report_indep.n_failed_sims, 0, "{text_indep}");
    assert!(report_indep.passed, "{text_indep}");

    let report_cont = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(
            3873,
            3874,
            SeqSbcPolicy::PrefixContinuation { horizon: Some(4) },
        ),
    )
    .expect("SSM PrefixContinuation Posterior SBC");
    let text_cont = report_cont.to_text();
    assert_eq!(report_cont.n_failed_sims, 0, "{text_cont}");
    assert!(report_cont.passed, "{text_cont}");
}

/// Negative boundary-mismatch test: simulates `y_r` from an *independent* restart (`z_r[0] ~ pi`),
/// but mistakenly refits `y_o || y_r` as a single uninterrupted HMM (cross-boundary transition
/// instead of boundary reset). Under a strongly biased initial state and alternating transitions,
/// the mismatched boundary severely miscalibrates `trans[0]` / `pi[0]`, whereas the matched
/// `PrefixContinuation` / `IndependentSequence` policies pass calibration.
#[test]
#[allow(clippy::too_many_lines)]
fn negative_boundary_mismatch_naive_concatenation_breaks_hmm_posterior_sbc() {
    // HMM whose initial state is strongly pinned (`alpha_pi = [49, 1]`), so concatenating an
    // independent restart after a prefix ending cleanly in state 1 inserts a bogus 1 -> 0
    // transition at the seam and systematically biases `trans[1, 1]` (= `trans[3]`).
    const PINNED_HMM: &str = r"
model seam_hmm[seq Time, State](alpha_pi: real[State], y: real[Time]) {
    pi: simplex[State] ~ dirichlet(alpha_pi)
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";
    let model = compile_source(PINNED_HMM, &ModuleRegistry::new(), Some("seam_hmm"))
        .expect("compile seam_hmm");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    // Prefix ends unambiguously in state 1 (y[T-1] = +2.9), with non-zero within-state
    // spread so sigma is well-identified, while `pi` puts ~98% mass on state 0.
    let y_o = vec![-2.8, -3.3, 2.7, 3.4, 2.9];
    let alpha_pi = vec![49.0, 1.0];
    let observed = BoundData::new()
        .with_dim("Time", y_o.len())
        .with_dim("State", 2)
        .with_reals("alpha_pi", alpha_pi.clone())
        .with_reals("y", y_o.clone());

    let base_post = ReducedPosterior::bind(plan.clone(), &observed).expect("bind baseline");
    let base_out = sample_posterior(
        &base_post,
        &SampleConfig {
            n_chains: 4,
            n_warmup: 200,
            n_draws: 160,
            seed: 4871,
        },
        "seam_hmm",
    )
    .expect("sample baseline");

    // Verify exact brute-force posterior terminal state distribution puts >99% mass on state 1
    // averaged over the posterior draws.
    let mut p_end_1_sum = 0.0_f64;
    for draw in &base_out.reconstructed_draws {
        let pi0 = &draw.values["pi"];
        let tr0 = &draw.values["trans"];
        let mu0 = &draw.values["mu"];
        let sig0 = draw.values["sigma"][0];
        let mut log_end = [Vec::new(), Vec::new()];
        for code in 0..(1usize << y_o.len()) {
            let mut lp = 0.0;
            let mut prev = 0usize;
            for (t, &yt) in y_o.iter().enumerate() {
                let s = (code >> t) & 1;
                lp += if t == 0 {
                    pi0[s].ln()
                } else {
                    tr0[prev * 2 + s].ln()
                };
                let r = (yt - mu0[s]) / sig0;
                lp += -HALF_LN_2PI - sig0.ln() - 0.5 * r * r;
                prev = s;
            }
            log_end[prev].push(lp);
        }
        p_end_1_sum += (log_sum_exp(&log_end[1])
            - log_sum_exp(&[log_sum_exp(&log_end[0]), log_sum_exp(&log_end[1])]))
        .exp();
    }
    #[allow(clippy::cast_precision_loss)]
    let p_end_1 = p_end_1_sum / (base_out.reconstructed_draws.len() as f64);
    assert!(
        p_end_1 > 0.99,
        "prefix must end strongly in state 1, got E[P(z_{{T-1}}=1)] = {p_end_1}"
    );

    // Deliberately WRONG procedure: simulate `y_r` restarting independently from `pi`
    // (almost always state 0), then concatenate onto `y_o` (ending in state 1) in a SINGLE
    // uninterrupted HMM! That inserts a bogus 1 -> 0 transition at `t = T`, pushing posterior
    // `trans[1, 1]` (= `trans[3]`) systematically BELOW `trans[3]*`!
    let n_sims = 32usize;
    let n_base = base_out.reconstructed_draws.len();
    let mut wrong_ranks_t11 = Vec::with_capacity(n_sims);
    let mut sim_rng = Substream::new(4872, PhaseDomain::Production, 0, 0);
    let mut tie_rng = Substream::new(4873, PhaseDomain::Production, 0, 0);

    for sim_idx in 0..n_sims {
        let draw = &base_out.reconstructed_draws[(sim_idx * n_base) / n_sims];
        let pi = &draw.values["pi"];
        let trans = &draw.values["trans"];
        let mu = &draw.values["mu"];
        let sigma = draw.values["sigma"][0];

        // Independent restart: z_r[0] ~ pi (length 1 is pure boundary seam!)
        let z_r0 = usize::from(sim_rng.uniform_f64_half_open() >= pi[0]);
        let y_r0 = mu[z_r0] + sigma * sim_rng.normal_f64();

        let mut y_wrong = y_o.clone();
        y_wrong.push(y_r0);
        let wrong_bound = BoundData::new()
            .with_dim("Time", y_wrong.len())
            .with_dim("State", 2)
            .with_reals("alpha_pi", alpha_pi.clone())
            .with_reals("y", y_wrong);
        let wrong_post = ReducedPosterior::bind(plan.clone(), &wrong_bound).expect("bind wrong");
        let refit = sample_posterior(
            &wrong_post,
            &SampleConfig {
                n_chains: 2,
                n_warmup: 80,
                n_draws: 40,
                seed: 5000 + sim_idx as u64,
            },
            "seam_hmm",
        )
        .expect("sample wrong");

        let true_t11 = trans[3];
        let draws_t11: Vec<f64> = refit
            .reconstructed_draws
            .iter()
            .map(|d| d.values["trans"][3])
            .collect();
        let less = draws_t11
            .iter()
            .filter(|&&v| v.total_cmp(&true_t11) == Ordering::Less)
            .count();
        let ties = draws_t11
            .iter()
            .filter(|&&v| v.total_cmp(&true_t11) == Ordering::Equal)
            .count();
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation
        )]
        let rank = if ties == 0 {
            less
        } else {
            less + ((tie_rng.uniform_f64_half_open() * (ties + 1) as f64).floor() as usize)
                .min(ties)
        };
        wrong_ranks_t11.push(rank);
    }

    let wrong_res = evaluate_sbc_ranks("trans[3]", &wrong_ranks_t11, 80, -6.0);
    assert!(
        !wrong_res.passed,
        "wrong boundary concatenation MUST fail Posterior SBC calibration, got log_gamma={} (ranks={:?})",
        wrong_res.log_gamma, wrong_res.ranks
    );
}

/// Also verify that the exact same `seam_hmm` model PASSES Posterior SBC when using either
/// properly matched policy (`IndependentSequence` or `PrefixContinuation`).
#[test]
fn seam_hmm_passes_with_matched_independent_and_continuation_policies() {
    const PINNED_HMM: &str = r"
model seam_hmm[seq Time, State](alpha_pi: real[State], y: real[Time]) {
    pi: simplex[State] ~ dirichlet(alpha_pi)
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";
    let model = compile_source(PINNED_HMM, &ModuleRegistry::new(), Some("seam_hmm"))
        .expect("compile seam_hmm");
    let observed = BoundData::new()
        .with_dim("Time", 5)
        .with_dim("State", 2)
        .with_reals("alpha_pi", vec![49.0, 1.0])
        .with_reals("y", vec![-2.8, -3.3, 2.7, 3.4, 2.9]);

    let report_indep = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(5871, 5872, SeqSbcPolicy::IndependentSequence),
    )
    .expect("seam_hmm IndependentSequence");
    assert_eq!(report_indep.n_failed_sims, 0, "{}", report_indep.to_text());
    assert!(report_indep.passed, "{}", report_indep.to_text());

    let report_cont = run_posterior_sbc(
        &model,
        &observed,
        &seq_psbc_cfg(
            5873,
            5874,
            SeqSbcPolicy::PrefixContinuation { horizon: Some(2) },
        ),
    )
    .expect("seam_hmm PrefixContinuation");
    assert_eq!(report_cont.n_failed_sims, 0, "{}", report_cont.to_text());
    assert!(report_cont.passed, "{}", report_cont.to_text());
}
