//! Posterior SBC and posterior prediction integration tests:
//! 1. Data-conditioned Posterior SBC (Säilynoja, Bürkner, Vehtari 2025) on
//!    Pass 4 `schools` and Pass 5 `schools_logit`, verifying mode, zero failed
//!    simulations, verified rewrite certificates, and calibration pass.
//! 2. `posterior_linpred`, `posterior_epred`, and `posterior_predict` trinity on
//!    Normal (`schools`) and logistic (`schools_logit`) fits with seen and unseen
//!    group levels.

use numenomics_lower::{
    JOINT_LOG_LIK_NAME, NumFit, PosteriorSbcConfig, PredictData, PredictKind, SampleConfig,
    SbcMode, posterior_epred, posterior_linpred, posterior_predict, predict_out_of_sample,
    run_posterior_sbc, sample_posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::math::sigmoid;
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

fn fit_model_artifact(
    source: &str,
    model_name: &str,
    dim_sizes: BTreeMap<String, usize>,
    data: &BoundData,
    cfg: &SampleConfig,
) -> NumFit {
    let model = compile_source(source, &ModuleRegistry::new(), Some(model_name))
        .expect("compile model source");
    let plan = compile_plan(
        &model,
        CompileOptions {
            optimize: 6,
            certified: true,
            ..CompileOptions::default()
        },
    )
    .expect("compile plan");
    let explain_text = plan.explain(&dim_sizes);
    let model_hash = plan.model_hash.to_hex();
    let n_certs = plan.eliminations.len() + plan.non_centerings.len();
    let posterior = ReducedPosterior::bind(plan, data).expect("bind reduced posterior");
    let out = sample_posterior(&posterior, cfg, model_name).expect("sample posterior");

    NumFit::from_sample_result(
        model_name,
        model_hash,
        source,
        dim_sizes,
        explain_text,
        n_certs,
        cfg,
        &out,
    )
    .expect("build NumFit")
}

fn posterior_sbc_cfg(base_seed: u64, refit_seed: u64) -> PosteriorSbcConfig {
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
        // About 1.5% of calibrated quantities score below this (simulated null, 200 ranks).
        log_gamma_threshold: -7.5,
        seq_policy: None,
    }
}

fn save_and_reload(fit: &NumFit, tag: &str) -> NumFit {
    let path = std::env::temp_dir().join(format!(
        "numenomics_posterior_sbc_{tag}_{}.numfit",
        std::process::id()
    ));
    fit.save(&path).expect("save fit");
    let reloaded = NumFit::load(&path).expect("load fit");
    let _ = std::fs::remove_file(&path);
    reloaded
}

#[test]
fn posterior_sbc_schools_pass4_and_logit_pass5() {
    let schools_model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");
    let schools_obs = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &[0, 0, 1, 1, 2, 2, 3, 3])
        .with_reals("y", vec![1.2, 0.8, -0.5, -0.2, 2.1, 1.7, 0.1, -0.4]);

    let report_schools =
        run_posterior_sbc(&schools_model, &schools_obs, &posterior_sbc_cfg(101, 202))
            .expect("posterior SBC schools");
    let summary_schools = report_schools.to_text();
    assert_eq!(report_schools.mode, SbcMode::Posterior);
    assert!(
        summary_schools.contains("(posterior)"),
        "expected mode label:\n{summary_schools}"
    );
    assert_eq!(report_schools.n_failed_sims, 0, "{summary_schools}");
    assert_eq!(report_schools.certificates_verified, 1, "{summary_schools}");
    assert!(report_schools.passed, "{summary_schools}");
    let schools_ll = report_schools
        .quantities
        .iter()
        .find(|q| q.name == JOINT_LOG_LIK_NAME)
        .expect("joint_log_lik must be tracked");
    assert_eq!(schools_ll.n_sims, 24);
    assert_eq!(schools_ll.max_rank, 80);

    let logit_model = compile_source(
        SCHOOLS_LOGIT_NUM,
        &ModuleRegistry::new(),
        Some("schools_logit"),
    )
    .expect("compile schools_logit");
    let logit_obs = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 12)
        .with_indices("school", &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        .with_ints("y", vec![1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0]);

    let report_logit = run_posterior_sbc(&logit_model, &logit_obs, &posterior_sbc_cfg(303, 404))
        .expect("posterior SBC logit");
    let summary_logit = report_logit.to_text();
    assert_eq!(report_logit.mode, SbcMode::Posterior);
    assert_eq!(report_logit.n_failed_sims, 0, "{summary_logit}");
    assert_eq!(report_logit.certificates_verified, 1, "{summary_logit}");
    assert!(report_logit.passed, "{summary_logit}");
}

/// Eight Schools: one observation per school, so the plate of `y` is the plate of `theta`.
/// Doubling that plate would give `y_rep` its own schools instead of conditioning the same
/// eight effects on both data sets.
fn check_eight_schools(sigma_support: &str, eliminated: bool) {
    let source = format!(
        "model schools[School](y: real[School], sigma: {sigma_support}[School]) {{\n    \
         mu ~ normal(0, 5)\n    tau: positive ~ half_normal(5)\n    plate j in School {{\n        \
         theta[j] ~ normal(mu, tau)\n        observe y[j] ~ normal(theta[j], sigma[j])\n    }}\n}}\n"
    );
    let model = compile_source(&source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.eliminations.len(), usize::from(eliminated));
    assert_eq!(plan.non_centerings.len(), usize::from(!eliminated));

    let data = BoundData::new()
        .with_dim("School", 8)
        .with_reals("y", vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
        .with_reals("sigma", vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]);
    let cfg = PosteriorSbcConfig {
        n_sims: 100,
        // Every eighth draw starts a simulation, which keeps the ranks close to independent.
        baseline_sample: SampleConfig {
            n_chains: 4,
            n_warmup: 400,
            n_draws: 200,
            seed: 11,
        },
        refit_sample: SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 200,
            seed: 12,
        },
        ..posterior_sbc_cfg(0, 0)
    };
    let report = run_posterior_sbc(&model, &data, &cfg).expect("posterior SBC");
    let text = report.to_text();
    assert_eq!(report.n_failed_sims, 0, "{text}");
    assert_eq!(report.certificates_verified, 1, "{text}");
    assert!(report.passed, "{text}");
    let names: Vec<&str> = report.quantities.iter().map(|q| q.name.as_str()).collect();
    assert!(
        names.contains(&"theta[7]") && !names.contains(&"theta[8]"),
        "{names:?}"
    );
    // The refit sees twice the data, so it must be tighter than `p(theta | y_obs)`.
    let theta = report.quantities.iter().find(|q| q.name == "theta[4]");
    assert!(theta.is_some_and(|q| q.contraction > 0.1), "{text}");
}

#[test]
fn eight_schools_ranks_are_uniform_with_eliminated_effects() {
    check_eight_schools("positive", true);
}

#[test]
fn eight_schools_ranks_are_uniform_with_non_centered_effects() {
    check_eight_schools("real", false);
}

fn check_normal_predict_trinity(sample_cfg: &SampleConfig) {
    let mut schools_dims = BTreeMap::new();
    schools_dims.insert("School".to_owned(), 4);
    schools_dims.insert("Obs".to_owned(), 8);
    let schools_data = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &[0, 0, 1, 1, 2, 2, 3, 3])
        .with_reals("y", vec![1.2, 0.9, -0.4, -0.6, 2.0, 2.2, 0.0, 0.2]);
    let fit = fit_model_artifact(
        SCHOOLS_NUM,
        "schools",
        schools_dims,
        &schools_data,
        sample_cfg,
    );
    let reloaded = save_and_reload(&fit, "schools");

    let newdata = PredictData::new()
        .with_dim("School", 6)
        .with_dim("Obs", 4)
        .with_indices("school", &[0, 2, 4, 5])
        .with_allow_new_levels(true);

    let schools_lin = posterior_linpred(&reloaded, &newdata, 99).expect("linpred");
    let schools_ep = posterior_epred(&reloaded, &newdata, 99).expect("epred");
    let schools_pred = posterior_predict(&reloaded, &newdata, 99).expect("predict");
    let schools_compat = predict_out_of_sample(&reloaded, &newdata, 99).expect("compat predict");

    assert_eq!(schools_lin.kind, PredictKind::Linpred);
    assert_eq!(schools_ep.kind, PredictKind::Epred);
    assert_eq!(schools_pred.kind, PredictKind::Predict);
    assert_eq!(schools_pred.draws, schools_compat.draws);
    assert_eq!(schools_lin.n_seen_groups, 2);
    assert_eq!(schools_lin.n_unseen_groups_drawn, 2);

    for (row_lin, row_ep) in schools_lin.draws.iter().zip(&schools_ep.draws) {
        for (&val_lin, &val_ep) in row_lin.iter().zip(row_ep) {
            assert!(
                (val_lin - val_ep).abs() < 1e-12,
                "Normal linpred ({val_lin}) != epred ({val_ep})"
            );
        }
    }
    for obs_idx in 0..4 {
        assert!(
            schools_pred.summaries[obs_idx].sd > schools_ep.summaries[obs_idx].sd,
            "obs {obs_idx}: expected predict SD ({}) > epred SD ({})",
            schools_pred.summaries[obs_idx].sd,
            schools_ep.summaries[obs_idx].sd
        );
    }
}

fn check_logistic_predict_trinity(sample_cfg: &SampleConfig) {
    let mut logit_dims = BTreeMap::new();
    logit_dims.insert("School".to_owned(), 4);
    logit_dims.insert("Obs".to_owned(), 12);
    let logit_data = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 12)
        .with_indices("school", &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        .with_ints("y", vec![1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0]);
    let fit = fit_model_artifact(
        SCHOOLS_LOGIT_NUM,
        "schools_logit",
        logit_dims,
        &logit_data,
        sample_cfg,
    );
    let reloaded = save_and_reload(&fit, "logit");

    let newdata = PredictData::new()
        .with_dim("School", 6)
        .with_dim("Obs", 4)
        .with_indices("school", &[0, 2, 4, 5])
        .with_allow_new_levels(true);

    let logit_lin = posterior_linpred(&reloaded, &newdata, 123).expect("logit linpred");
    let logit_ep = posterior_epred(&reloaded, &newdata, 123).expect("logit epred");
    let logit_pred = posterior_predict(&reloaded, &newdata, 123).expect("logit predict");

    assert_eq!(logit_lin.kind, PredictKind::Linpred);
    assert_eq!(logit_ep.kind, PredictKind::Epred);
    assert_eq!(logit_pred.kind, PredictKind::Predict);

    let mut saw_outside_unit = false;
    for (row_lin, row_ep) in logit_lin.draws.iter().zip(&logit_ep.draws) {
        for (&eta, &prob) in row_lin.iter().zip(row_ep) {
            if !(0.0..=1.0).contains(&eta) {
                saw_outside_unit = true;
            }
            assert!(prob > 0.0 && prob < 1.0, "epred out of (0, 1): {prob}");
            let expected = sigmoid(eta);
            assert!(
                (prob - expected).abs() < 1e-12,
                "epred ({prob}) != sigmoid({eta}) ({expected})"
            );
        }
    }
    assert!(
        saw_outside_unit,
        "expected unconstrained logit linpred draws outside [0, 1]"
    );

    for row in &logit_pred.draws {
        for &val in row {
            assert!(
                val.to_bits() == 0.0_f64.to_bits() || val.to_bits() == 1.0_f64.to_bits(),
                "expected binary Bernoulli draw, got {val}"
            );
        }
    }
    for obs_idx in 0..4 {
        let diff = (logit_pred.summaries[obs_idx].mean - logit_ep.summaries[obs_idx].mean).abs();
        assert!(
            diff < 0.2,
            "obs {obs_idx}: predict mean ({:.3}) far from epred mean ({:.3})",
            logit_pred.summaries[obs_idx].mean,
            logit_ep.summaries[obs_idx].mean
        );
    }
}

#[test]
fn gate11_linpred_epred_predict_normal_and_logistic() {
    assert_eq!(
        PredictKind::parse("linpred").expect("parse linpred"),
        PredictKind::Linpred
    );
    assert_eq!(
        PredictKind::parse("EPRED").expect("parse epred"),
        PredictKind::Epred
    );
    assert_eq!(
        PredictKind::parse("Predict").expect("parse predict"),
        PredictKind::Predict
    );
    assert_eq!(PredictKind::Linpred.to_string(), "linpred");
    assert_eq!(PredictKind::Epred.to_string(), "epred");
    assert_eq!(PredictKind::Predict.to_string(), "predict");
    assert!(PredictKind::parse("invalid").is_err());

    let sample_cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 80,
        seed: 77,
    };
    check_normal_predict_trinity(&sample_cfg);
    check_logistic_predict_trinity(&sample_cfg);
}
