//! Model comparison and prior-sensitivity workflow conformance tests:
//! 1. PSIS-LOO, WAIC, `loo_compare`, and Yao et al. (2018) Bayesian `stacking_weights`
//!    comparing a well-specified hierarchical schools model against a misspecified
//!    tight-prior pooled model.
//! 2. Kallioinen et al. (2024) `priorsense` power-scaling sensitivity distinguishing
//!    strong prior-data conflict from a weakly informative, well-identified prior.

use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, NumFit, SampleConfig, compute_loo, loo_compare,
    power_scale_sensitivity, stacking_weights,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};

const SCHOOLS_NUM: &str = r"module demo.schools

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
}
";

const TIGHT_BAD_NUM: &str = r"model tight_bad[Obs](y: real[Obs]) {
    mu ~ normal(10, 0.25)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const CONFLICT_NORMAL_NUM: &str = r"model conflict_normal[Obs](y: real[Obs]) {
    mu ~ normal(10, 0.5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";

const WEAK_NORMAL_NUM: &str = r"model weak_normal[Obs](y: real[Obs]) {
    mu ~ normal(0, 10)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";

fn fit_model(source: &str, model_name: &str, bound: &BoundData, cfg: &SampleConfig) -> NumFit {
    let model = compile_source(source, &ModuleRegistry::new(), Some(model_name))
        .expect("compile model source");
    let canonical = format_source(source).expect("format model source");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let model_hash = plan.model_hash.to_hex();
    let explain_text = plan.explain(&bound.dim_sizes);
    let n_certs = plan.eliminations.len();
    let posterior = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    let output = sample_posterior_checked(&posterior, cfg, model_name);
    NumFit::from_sample_result(
        model_name,
        model_hash,
        canonical,
        bound.dim_sizes.clone(),
        explain_text,
        n_certs,
        cfg,
        &output,
    )
    .expect("build NumFit")
}

fn sample_posterior_checked(
    posterior: &ReducedPosterior,
    cfg: &SampleConfig,
    model_name: &str,
) -> numenomics_lower::SampleOutput {
    numenomics_lower::sample_posterior(posterior, cfg, model_name).expect("sample posterior")
}

#[test]
fn gate7_psis_loo_waic_compare_and_stacking() {
    let school_idx: Vec<i64> = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let obs_y: Vec<f64> = vec![
        -2.1, -1.8, -2.0, -0.1, 0.2, -0.3, 1.9, 2.2, 1.8, 3.8, 4.1, 4.0,
    ];

    let mut schools_data = BoundData::new();
    schools_data.dim_sizes.insert("School".to_owned(), 4);
    schools_data.dim_sizes.insert("Obs".to_owned(), obs_y.len());
    schools_data.ints.insert("school".to_owned(), school_idx);
    schools_data.reals.insert("y".to_owned(), obs_y.clone());

    let mut pooled_data = BoundData::new();
    pooled_data.dim_sizes.insert("Obs".to_owned(), obs_y.len());
    pooled_data.reals.insert("y".to_owned(), obs_y);

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 100,
        seed: 42,
    };

    let schools_fit = fit_model(SCHOOLS_NUM, "schools", &schools_data, &cfg);
    let bad_fit = fit_model(TIGHT_BAD_NUM, "tight_bad", &pooled_data, &cfg);

    let loo_schools = compute_loo(&schools_fit, &schools_data).expect("schools LOO");
    let loo_bad = compute_loo(&bad_fit, &pooled_data).expect("tight_bad LOO");

    assert_eq!(loo_schools.n_obs, 12);
    assert_eq!(loo_schools.n_draws, 200);
    assert!(loo_schools.elpd_loo.is_finite());
    assert!(loo_schools.se_elpd_loo.is_finite());
    assert!(loo_schools.p_loo.is_finite());
    assert!(loo_schools.elpd_waic.is_finite());
    assert!(loo_schools.p_waic.is_finite());
    assert!(loo_schools.max_pareto_k.is_finite());
    assert_eq!(
        loo_schools.n_k_good + loo_schools.n_k_ok + loo_schools.n_k_bad + loo_schools.n_k_very_bad,
        loo_schools.n_obs
    );
    assert!(
        loo_schools.max_pareto_k < 1.0,
        "unexpectedly extreme Pareto k for schools:\n{}",
        loo_schools.to_text()
    );
    assert!(loo_schools.to_text().contains("PSIS-LOO"));
    assert!(loo_schools.to_text().contains("elpd_loo"));

    assert!(loo_bad.elpd_loo.is_finite());
    assert!(loo_bad.elpd_waic.is_finite());

    let cmp = loo_compare(&[("tight_bad", &loo_bad), ("schools", &loo_schools)])
        .expect("loo_compare succeeds");
    assert_eq!(cmp.len(), 2);
    assert_eq!(cmp[0].name, "schools", "comparison table: {cmp:?}");
    assert!(cmp[0].elpd_diff.abs() < 1e-12);
    assert!(cmp[0].se_diff.abs() < 1e-12);
    assert_eq!(cmp[1].name, "tight_bad");
    assert!(
        cmp[1].elpd_diff < 0.0,
        "expected worse elpd_diff for tight_bad: {cmp:?}"
    );
    assert!(
        cmp[1].se_diff > 0.0,
        "expected positive se_diff for tight_bad: {cmp:?}"
    );

    let weights = stacking_weights(&[&loo_schools, &loo_bad]).expect("stacking weights");
    assert_eq!(weights.len(), 2);
    assert!(weights.iter().all(|&w| w >= 0.0 && w.is_finite()));
    let weight_sum: f64 = weights.iter().sum();
    assert!(
        (weight_sum - 1.0).abs() < 1e-10,
        "stacking weights must sum to 1.0, got {weight_sum} ({weights:?})"
    );
    assert!(
        weights[0] > weights[1],
        "expected higher stacking weight on well-specified model: {weights:?}"
    );

    let weights_rev = stacking_weights(&[&loo_bad, &loo_schools]).expect("reversed stacking");
    assert!(
        (weights_rev[1] - weights[0]).abs() < 1e-6,
        "stacking weights should be permutation-consistent: {weights:?} vs {weights_rev:?}"
    );
}

#[test]
fn gate7_priorsense_detects_prior_data_conflict() {
    let obs_y: Vec<f64> = vec![
        -0.4, 0.2, 0.1, -0.3, 0.5, -0.1, 0.0, 0.3, -0.2, 0.4, -0.5, 0.1, 0.2, -0.1, 0.3, -0.4, 0.0,
        0.2, -0.3, 0.1,
    ];
    let mut data = BoundData::new();
    data.dim_sizes.insert("Obs".to_owned(), obs_y.len());
    data.reals.insert("y".to_owned(), obs_y);

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 100,
        n_draws: 150,
        seed: 7,
    };

    let conflict_fit = fit_model(CONFLICT_NORMAL_NUM, "conflict_normal", &data, &cfg);
    let weak_fit = fit_model(WEAK_NORMAL_NUM, "weak_normal", &data, &cfg);

    let err = power_scale_sensitivity(&weak_fit, &data, 1.0).expect_err("alpha == 1.0 must fail");
    assert!(err.contains("alpha"), "unexpected error: {err}");

    let ps_conflict = power_scale_sensitivity(&conflict_fit, &data, DEFAULT_POWER_SCALE_ALPHA)
        .expect("conflict priorsense");
    let ps_weak = power_scale_sensitivity(&weak_fit, &data, DEFAULT_POWER_SCALE_ALPHA)
        .expect("weak priorsense");

    let conflict_mu = ps_conflict
        .params
        .iter()
        .find(|p| p.name == "mu")
        .expect("mu param in conflict result");
    let weak_mu = ps_weak
        .params
        .iter()
        .find(|p| p.name == "mu")
        .expect("mu param in weak result");

    assert!(
        conflict_mu.prior_sensitivity > weak_mu.prior_sensitivity,
        "conflict prior sensitivity ({:.4}) should exceed weak ({:.4})\n{}\n{}",
        conflict_mu.prior_sensitivity,
        weak_mu.prior_sensitivity,
        ps_conflict.to_text(),
        ps_weak.to_text()
    );
    assert_eq!(
        conflict_mu.diagnosis,
        "prior-data conflict",
        "expected prior-data conflict:\n{}",
        ps_conflict.to_text()
    );
    assert!(
        weak_mu.prior_sensitivity < 0.05,
        "expected low prior sensitivity for weak prior:\n{}",
        ps_weak.to_text()
    );
    assert_eq!(
        weak_mu.diagnosis,
        "well-identified",
        "expected well-identified diagnosis:\n{}",
        ps_weak.to_text()
    );
    assert!(ps_conflict.to_text().contains("priorsense"));
    assert!(ps_weak.to_text().contains("mu"));
}
