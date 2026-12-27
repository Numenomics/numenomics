//! Gate 5a Track 3 SBC regression tests:
//! 1. Pass 4 `LogQuad`/`BlockDiag` collapse (`demo.schools`: `7 -> 3 -> 7`) is SBC-calibrated
//!    including the derived `joint_log_lik` test quantity.
//! 2. Pass 5 automatic non-centering (`schools_logit`) is SBC-calibrated with verified
//!    rewrite certificates.
//! 3. `evaluate_sbc_ranks` reliably rejects miscalibrated ranks and `primed_bounds`
//!    (Primed-Prior SBC, arXiv:2408.06504) filters prior draws and reports acceptance rate.

use numenomics_lower::{JOINT_LOG_LIK_NAME, SampleConfig, SbcConfig, evaluate_sbc_ranks, run_sbc};
use numenomics_passes::BoundData;
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

const SCHOOLS_LOGIT_NUM: &str = r"
module demo.schools_logit

model schools_logit[School, Obs: nested(School, school)](
    school: index[School][Obs],
    y: int[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
    emit school_effect = alpha
}
";

#[test]
fn gate5_sbc_pass4_schools_collapse_calibrated() {
    let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");
    let school_idx = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 12)
        .with_indices("school", &school_idx);

    let cfg = SbcConfig {
        n_sims: 24,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 42,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -6.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run sbc on schools");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 7, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 3, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 4 cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(report.passed, "expected Pass 4 SBC to pass:\n{summary}");

    let joint_ll = report
        .quantities
        .iter()
        .find(|q| q.name == JOINT_LOG_LIK_NAME)
        .expect("joint_log_lik must be tracked");
    assert!(
        joint_ll.passed,
        "expected joint_log_lik to be calibrated:\n{summary}"
    );
    assert_eq!(joint_ll.n_sims, 24);
    assert_eq!(joint_ll.max_rank, 160);
}

#[test]
fn gate5_sbc_pass5_non_center_funnel_calibrated() {
    let model = compile_source(
        SCHOOLS_LOGIT_NUM,
        &ModuleRegistry::new(),
        Some("schools_logit"),
    )
    .expect("compile schools_logit");
    let school_idx = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &school_idx);

    let cfg = SbcConfig {
        n_sims: 20,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 101,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -6.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run sbc on schools_logit");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 6, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 6, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 5 cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(report.passed, "expected Pass 5 SBC to pass:\n{summary}");
}

#[test]
fn gate5_sbc_detects_miscalibration_and_supports_primed_bounds() {
    // 1. Strongly biased ranks must decisively fail Säilynoja/Modrák log_gamma check.
    let biased_ranks: Vec<usize> = (0..24).collect();
    let bad = evaluate_sbc_ranks("biased_param", &biased_ranks, 160, -6.0);
    assert!(!bad.passed, "biased ranks must fail SBC: {bad:?}");
    assert!(
        bad.log_gamma < -10.0,
        "expected log_gamma < -10.0, got {}",
        bad.log_gamma
    );

    // 2. Well-spread uniform ranks must pass calibration cleanly.
    let uniform_ranks: Vec<usize> = (0..24).map(|i| i * 7).collect();
    let good = evaluate_sbc_ranks("uniform_param", &uniform_ranks, 160, -6.0);
    assert!(good.passed, "uniform ranks should pass SBC: {good:?}");
    assert!(good.coverage_50 > 0.3 && good.coverage_50 < 0.7);

    // 3. Primed-Prior SBC (2408.06504) filters prior draws outside bounds and records acceptance rate.
    let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");
    let school_idx = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &school_idx);

    let mut primed_bounds = BTreeMap::new();
    primed_bounds.insert("mu".to_owned(), (-1.0, 1.0));
    primed_bounds.insert("tau".to_owned(), (0.1, 2.0));

    let cfg = SbcConfig {
        n_sims: 6,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 40,
            n_draws: 40,
            seed: 7,
        },
        optimize_level: 6,
        primed_bounds,
        include_joint_log_lik: true,
        max_tracked_params: 6,
        log_gamma_threshold: -12.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run primed sbc");
    assert_eq!(report.n_sims, 6);
    assert_eq!(report.n_failed_sims, 0);
    assert!(
        report.primed_acceptance_rate > 0.0 && report.primed_acceptance_rate < 1.0,
        "expected priming to reject some out-of-bounds prior draws, got {}",
        report.primed_acceptance_rate
    );
}
