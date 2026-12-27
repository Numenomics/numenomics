//! Prior SBC regression tests:
//! 1. Pass 4 `LogQuad`/`BlockDiag` collapse (`demo.schools`: `7 -> 3 -> 7`) is SBC-calibrated
//!    including the derived `joint_log_lik` test quantity.
//! 2. Pass 5 automatic non-centering (`schools_logit`) is SBC-calibrated with verified
//!    rewrite certificates.
//! 3. `evaluate_sbc_ranks` reliably rejects miscalibrated ranks and `primed_bounds`
//!    (Primed-Prior SBC, arXiv:2408.06504) truncates the prior of generator and sampler alike.

use numenomics_lower::{
    JOINT_LOG_LIK_NAME, PriorPredictive, SampleConfig, SbcConfig, evaluate_sbc_ranks, run_sbc,
};
use numenomics_model::Model;
use numenomics_passes::BoundData;
use numenomics_ref::DataEnv;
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

fn compile(source: &str) -> Model {
    compile_source(source, &ModuleRegistry::new(), None).expect("compile")
}

fn primed_cfg(n_sims: usize, bounds: &[(&str, (f64, f64))]) -> SbcConfig {
    SbcConfig {
        n_sims,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 200,
            n_draws: 100,
            seed: 11,
        },
        primed_bounds: bounds.iter().map(|&(k, v)| (k.to_owned(), v)).collect(),
        // Many simulations and a strict threshold: chance rarely reaches it, a wrong prior does.
        log_gamma_threshold: -10.0,
        ..SbcConfig::default()
    }
}

const WEAK: &str = "model weak[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1000)
    }
}
";

/// The data say nothing here, so the posterior is the prior. Fitting the unrestricted prior to
/// parameters drawn inside `[-0.1, 0.1]` put every rank within `[68, 125]` of 200.
#[test]
fn primed_sbc_infers_under_the_prior_it_simulates_from() {
    let template = BoundData::new().with_dim("N", 2);
    let cfg = primed_cfg(1000, &[("mu", (-0.1, 0.1))]);
    let model = compile(WEAK);
    let report = run_sbc(&model, &template, &cfg).expect("primed sbc");
    assert!(report.passed, "{}", report.to_text());
    assert_eq!(report.model_hash, model.content_hash().to_hex());
    assert!((report.primed_acceptance_rate - 0.0797).abs() < 0.02);
    let mu = &report.quantities[0];
    assert_eq!((mu.name.as_str(), mu.max_rank), ("mu", 200));
    assert!((mu.coverage_50 - 0.5).abs() < 0.07, "{}", mu.coverage_50);
    let (lo, hi) = (mu.ranks.iter().min(), mu.ranks.iter().max());
    assert!(lo < Some(&10) && hi > Some(&190), "{lo:?} {hi:?}");
}

#[test]
fn primed_sbc_is_calibrated_through_an_elimination() {
    let source = "model m[School](y: real[School], sigma: positive[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate j in School {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";
    let template = BoundData::new()
        .with_dim("School", 3)
        .with_reals("sigma", vec![4.0, 6.0, 9.0]);
    let cfg = primed_cfg(300, &[("mu", (-3.0, 2.0)), ("tau", (0.5, 4.0))]);
    let report = run_sbc(&compile(source), &template, &cfg).expect("primed sbc");
    assert!(report.passed, "{}", report.to_text());
    assert!(report.primed_acceptance_rate < 1.0);
    assert_eq!(report.certificates_verified, 1);
}

#[test]
fn primed_bounds_that_cannot_be_applied_are_refused() {
    let source = "model m[N, K](y: real[N], s: positive) {
    mu ~ normal(0, 1)
    tau: positive ~ exponential(1)
    x: interval(-1, 2) ~ uniform(-1, 2)
    v: real[K] ~ normal(0, 1)
    p: simplex[K] ~ dirichlet(ones(K))
    d = 2 * mu
    plate i in N {
        observe y[i] ~ normal(mu, s)
    }
}
";
    let source = source.replace("[N, K]", "[N, seq K]");
    let model = compile(&source);
    let template = BoundData::new()
        .with_dim("N", 2)
        .with_dim("K", 2)
        .with_reals("s", vec![1.0]);
    let run = |name, bounds| run_sbc(&model, &template, &primed_cfg(2, &[(name, bounds)]));
    for (name, bounds, why) in [
        ("nope", (0.0, 1.0), "no parameter of this name"),
        ("v[0]", (0.0, 1.0), "name the whole parameter"),
        ("y", (0.0, 1.0), "only a parameter"),
        ("d", (0.0, 1.0), "only a parameter"),
        ("p", (0.0, 1.0), "cannot be combined"),
        ("tau", (-2.0, -1.0), "do not overlap"),
        ("x", (2.0, 3.0), "do not overlap"),
        ("mu", (1.0, 1.0), "lo < hi"),
    ] {
        let err = run(name, bounds).expect_err(name);
        assert!(err.contains(name) && err.contains(why), "{name}: {err}");
    }
    // Bounds that overlap the declared support are intersected with it.
    for (name, bounds) in [("x", (0.0, 5.0)), ("tau", (-1.0, 1.0)), ("v", (-1.0, 1.0))] {
        let report = run(name, bounds).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(report.n_failed_sims, 0, "{name}");
    }
}

/// `positive ~ normal` is a half-normal and `trunc` a truncated one, in the generator as in the
/// density.
#[test]
fn prior_draws_respect_declared_supports_and_truncation() {
    let model = compile(
        "model m[N](y: real[N]) {
    tau: positive ~ normal(0, 1)
    c: ordered[N] ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(0.1 * c[i], 1 + tau) | trunc(0, 1)
    }
}
",
    );
    let data = DataEnv::new().with_dim("N", 2);
    for seed in 0..200 {
        let draw = PriorPredictive.sample(&model, &data, seed).expect("draw");
        assert!(draw.params.reals["tau"][0] > 0.0);
        let c = &draw.params.reals["c"];
        assert!(c[0] < c[1]);
        assert!(draw.y_sim["y"].iter().all(|y| (0.0..=1.0).contains(y)));
    }

    let half_normal = compile(&WEAK.replace("mu ~", "mu: positive ~"));
    let template = BoundData::new().with_dim("N", 2);
    let report = run_sbc(&half_normal, &template, &primed_cfg(200, &[])).expect("sbc");
    assert!(report.passed, "{}", report.to_text());
}

#[test]
fn models_that_cannot_be_simulated_are_refused() {
    let template = BoundData::new()
        .with_dim("N", 2)
        .with_reals("w", vec![1.0, 2.0]);
    let base = "model m[N](y: real[N], w: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
}
";
    let observe = "observe y[i] ~ normal(mu, 1)";
    for (from, to, why) in [
        (
            observe,
            "observe y[i] ~ normal(mu, 1)\n        observe y[i] ~ normal(mu, 2)",
            "more than one",
        ),
        (
            observe,
            "observe y[i] ~ normal(mu, 1) | weight(w[i])",
            "weight",
        ),
        (
            "mu ~ normal(0, 1)",
            "mu ~ normal(0, 1)\n    potential(mu) += mu * mu",
            "potential",
        ),
    ] {
        let source = base.replace(from, to);
        let err = run_sbc(&compile(&source), &template, &primed_cfg(2, &[])).expect_err(why);
        assert!(err.contains(why), "{source}: {err}");
    }
}
