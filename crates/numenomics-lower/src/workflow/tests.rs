//! Comprehensive unit tests for [`crate::workflow`].

use super::*;
use crate::cascade::{PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions, SampleOptions};
use crate::sbc::SbcMode;
use numenomics_cascade::{InferenceMode, TargetEssExtensionMode, TargetEssTopologyPreference};
use numenomics_model::Outcome;
use numenomics_passes::{CompileOptions, compile_plan_for_data};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::{Value, json};

const NORMAL_MODEL: &str = r"
model normal_mean[N](y: real[N]) {
    mu ~ normal(0.0, 5.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const NORMAL_DATA: &str = r#"{"dims":{"N":6},"y":[1.2, 0.8, 1.5, 1.1, 0.9, 1.3]}"#;

const SCHOOLS_MODEL: &str = r"
model schools[School, Obs](
    school: index[School][Obs],
    y: real[Obs]
) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    sigma: positive ~ exponential(1.0)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
}
";

const SCHOOLS_DATA: &str = r#"{
    "dims": {"School": 4, "Obs": 4},
    "school": [0, 1, 2, 3],
    "y": [28.0, 8.0, -3.0, 7.0]
}"#;

const CONJUGATE_MODEL: &str = r"
model efron_morris[N](at_bats: int[N], hits: int[N]) {
    m: unit ~ uniform(0.0, 1.0)
    kappa: lower(1.0) ~ flat()
    potential(kappa) += log(1.5) - 2.5 * log(kappa)
    plate i in N {
        phi[i]: unit ~ beta(m * kappa, (1.0 - m) * kappa)
        observe hits[i] ~ binomial(at_bats[i], phi[i])
    }
}
";

const UNGUARDED_HMM: &str = r"model bad_hmm[seq Time, State](
    pi: simplex[State],
    trans: simplex[State][State],
    mu: real[State],
    sigma: positive,
    y: real[Time]
) {
    plate t in Time {
        z[t]: finite[State] ~ categorical(trans[z[t - 1]])
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

const SIMPLE_STAN: &str = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
";

#[test]
fn check_and_format_and_n30_diagnostics() {
    let ok_raw = check_json(NORMAL_MODEL, Some("normal_mean")).expect("check ok");
    let ok_v: Value = serde_json::from_str(&ok_raw).expect("valid json");
    assert_eq!(ok_v["ok"], true);
    assert_eq!(ok_v["model"], "normal_mean");
    assert_eq!(ok_v["params"], 2);
    assert_eq!(ok_v["data_vars"], 1);
    assert_eq!(ok_v["hash"], ok_v["model_hash"]);

    let bad_raw = check_json(UNGUARDED_HMM, None).expect("check error json");
    let bad_v: Value = serde_json::from_str(&bad_raw).expect("valid error json");
    assert_eq!(bad_v["ok"], false);
    assert_eq!(bad_v["stage"], "check");
    assert!(
        bad_v["diagnostics"]
            .as_array()
            .expect("diags")
            .iter()
            .any(|d| d["code"] == "N30"),
        "expected N30 counterexample: {bad_raw}"
    );

    let err = compile_source(UNGUARDED_HMM, &ModuleRegistry::new(), None).unwrap_err();
    let msg = compile_error_message(&err);
    assert!(msg.starts_with("N30:"), "expected N30 prefix: {msg}");

    let formatted = format_source_str(NORMAL_MODEL).expect("format ok");
    assert!(formatted.contains("model normal_mean"));
    assert!(matches!(
        format_source_str("model broken {{{{"),
        Err(WorkflowError::InvalidInput(_))
    ));
}

#[test]
fn explain_audit_mermaid_and_decisions() {
    let raw = explain_json(SCHOOLS_MODEL, SCHOOLS_DATA, Some("schools"), 6).expect("explain");
    let doc: Value = serde_json::from_str(&raw).expect("json");
    assert_eq!(doc["model"], "schools");
    assert_eq!(doc["orig_dim"], 7);
    assert_eq!(doc["reduced_dim"], 3);
    assert_eq!(doc["certificates_verified"], 1);
    assert!(
        doc["explain"]
            .as_str()
            .unwrap_or("")
            .contains("7 → 3 sampling dimensions")
    );

    let bad_opt = explain_json(SCHOOLS_MODEL, SCHOOLS_DATA, Some("schools"), 9).unwrap_err();
    assert!(matches!(bad_opt, WorkflowError::InvalidInput(_)));

    let conj_data = r#"{"dims":{"N":4},"at_bats":[45,45,45,45],"hits":[18,17,16,15]}"#;
    let conj_raw = explain_json(CONJUGATE_MODEL, conj_data, None, 6).expect("conj explain");
    let conj_doc: Value = serde_json::from_str(&conj_raw).expect("conj json");
    assert_eq!(conj_doc["orig_dim"], 6);
    assert_eq!(conj_doc["reduced_dim"], 2);
    let decisions = conj_doc["decisions"].as_array().expect("decisions");
    let conjugate_decision = decisions
        .iter()
        .find(|d| d["rule"] == "pass4.conjugate_beta_binomial" && d["status"] == "fired")
        .expect("fired conjugate decision");
    assert_eq!(
        conjugate_decision["certificate_digest"]
            .as_str()
            .map(str::len),
        Some(64)
    );

    let model = compile_source(SCHOOLS_MODEL, &ModuleRegistry::new(), None).expect("compile");
    let bound = parse_bound_data(SCHOOLS_DATA, &model).expect("bound");
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .expect("compile plan");
    let full_mermaid = plan_to_mermaid(&plan, &bound.dim_sizes);
    assert!(full_mermaid.contains("Model[\"schools (7 coords)\"]"));
    assert!(full_mermaid.contains("Pass 4: LogQuad 1D alpha"));
    assert!(full_mermaid.contains("Recon[\"Reconstruction Kernel K(q, seed)\"]"));
    let compact_mermaid = plan_to_mermaid_compact(&plan, 7, 3);
    assert!(compact_mermaid.contains("Reduced[\"ReducedPosterior (7 -> 3 coords)\"]"));
    assert!(!compact_mermaid.contains("Recon["));

    let audit_raw = audit_json(SCHOOLS_MODEL, SCHOOLS_DATA, Some("schools")).expect("audit");
    let audit_doc: Value = serde_json::from_str(&audit_raw).expect("audit json");
    assert_eq!(audit_doc["passed"], true);
}

#[test]
fn checked_coord_overflow_and_primed_bounds_parsing() {
    let huge = "model huge[A, B]() { plate i in A { plate j in B { x[i, j] ~ normal(0, 1) } } }";
    let model = compile_source(huge, &ModuleRegistry::new(), None).expect("compile");
    let bound =
        parse_bound_data(r#"{"dims":{"A":10000000000,"B":10000000000}}"#, &model).expect("bound");
    let plan =
        compile_plan_for_data(&model, CompileOptions::default(), Some(&bound)).expect("plan");
    let err =
        checked_count_state_coords(&plan.pre_density.state_vars, &plan.model, &bound.dim_sizes)
            .unwrap_err();
    assert!(err.contains("overflow"), "{err}");

    assert!(parse_primed_bounds("").expect("empty").is_empty());
    assert!(parse_primed_bounds("null").expect("null").is_empty());
    let parsed = parse_primed_bounds(r#"{"mu":[-1.0, 2.0]}"#).expect("strict");
    assert_eq!(parsed.get("mu"), Some(&(-1.0, 2.0)));
    assert!(parse_primed_bounds(r#"{"mu":[1.0, 1.0]}"#).is_err());
    assert_eq!(
        parse_primed_bounds_inclusive(r#"{"mu":[1.0, 1.0]}"#)
            .expect("inclusive")
            .get("mu"),
        Some(&(1.0, 1.0))
    );
    assert_eq!(parse_sbc_mode("prior").expect("prior"), SbcMode::Prior);
    assert_eq!(
        parse_sbc_mode("POSTERIOR").expect("posterior"),
        SbcMode::Posterior
    );
    assert!(parse_sbc_mode("invalid").is_err());
}

#[test]
fn sample_mode_options_target_ess_validation() {
    let (mode, te, cfg) = parse_sample_mode_and_options(
        r#"{"mode":"cascade","target_ess":400,"target_ess_mode":"discard-and-double","topology":"auto"}"#,
        0,
    )
    .expect("target_ess with draws=0");
    assert_eq!(mode, InferenceMode::Cascade);
    assert_eq!(te, Some(400));
    let cfg = cfg.expect("cfg");
    assert_eq!(cfg.target_ess, 400);
    assert_eq!(cfg.extension_mode, TargetEssExtensionMode::DiscardAndDouble);
    assert_eq!(cfg.topology, TargetEssTopologyPreference::Auto);

    assert!(parse_sample_mode_and_options("cascade", 0).is_err());
    assert!(parse_sample_mode_and_options(r#"{"target_es":400}"#, 200).is_err());
    assert!(parse_sample_mode_and_options(r#"{"mode":"nuts","target_ess":400}"#, 200).is_err());
    assert!(parse_sample_mode_and_options(r#"{"target_ess":50}"#, 200).is_err());
}

#[test]
fn sample_fast_modes_predict_loo_priorsense_log_density_and_stan_import() {
    let sample_opts = SampleOptions {
        n_chains: 2,
        n_warmup: 40,
        n_draws: 40,
        seed: 7,
        mode: InferenceMode::Cascade,
        target_ess: None,
        target_ess_config: None,
    };
    let fit_raw =
        sample_json(NORMAL_MODEL, NORMAL_DATA, Some("normal_mean"), &sample_opts).expect("sample");
    let fit_v: Value = serde_json::from_str(&fit_raw).expect("fit json");
    assert_eq!(fit_v["model_name"], "normal_mean");
    assert_eq!(fit_v["draws"].as_array().map(Vec::len), Some(80));

    let opt_raw = optimize_json(
        NORMAL_MODEL,
        NORMAL_DATA,
        Some("normal_mean"),
        &PplOptimizeOptions::default(),
    )
    .expect("optimize");
    let opt_v: Value = serde_json::from_str(&opt_raw).expect("opt json");
    assert_eq!(opt_v["converged"], true);

    let lap_raw = laplace_json(
        NORMAL_MODEL,
        NORMAL_DATA,
        Some("normal_mean"),
        &PplLaplaceOptions {
            n_draws: 40,
            ..PplLaplaceOptions::default()
        },
    )
    .expect("laplace");
    let lap_v: Value = serde_json::from_str(&lap_raw).expect("laplace json");
    assert_eq!(lap_v["draws"].as_array().map(Vec::len), Some(40));

    let pf_raw = pathfinder_json(
        NORMAL_MODEL,
        NORMAL_DATA,
        Some("normal_mean"),
        &PplPathfinderOptions {
            n_paths: 2,
            n_draws: 40,
            ..PplPathfinderOptions::default()
        },
    )
    .expect("pathfinder");
    let pf_v: Value = serde_json::from_str(&pf_raw).expect("pathfinder json");
    assert_eq!(pf_v["draws"].as_array().map(Vec::len), Some(40));

    let pred_raw =
        predict_json(&fit_raw, r#"{"dims":{"N":3}}"#, Some(true), 42, "predict").expect("predict");
    let pred_v: Value = serde_json::from_str(&pred_raw).expect("predict json");
    assert_eq!(pred_v["n_obs"], 3);

    let loo1_raw = loo_json(&fit_raw, NORMAL_DATA).expect("loo1");
    let loo2_raw = loo_json(&lap_raw, NORMAL_DATA).expect("loo2");
    let loo1: Value = serde_json::from_str(&loo1_raw).expect("loo1 json");
    let loo2: Value = serde_json::from_str(&loo2_raw).expect("loo2 json");
    let cmp_input = json!({"cascade": loo1, "laplace": loo2}).to_string();
    let cmp_raw = loo_compare_json(&cmp_input).expect("loo_compare");
    let cmp_v: Value = serde_json::from_str(&cmp_raw).expect("cmp json");
    assert_eq!(cmp_v["comparison"].as_array().map(Vec::len), Some(2));
    assert_eq!(
        cmp_v["stacking_weights"]
            .as_object()
            .map(serde_json::Map::len),
        Some(2)
    );

    let sens_raw = priorsense_json(&fit_raw, NORMAL_DATA, 1.05).expect("priorsense");
    let sens_v: Value = serde_json::from_str(&sens_raw).expect("ps json");
    assert!(sens_v["params"].is_array());
    assert!(matches!(
        priorsense_json(&fit_raw, NORMAL_DATA, 1.0),
        Err(WorkflowError::InvalidInput(_))
    ));

    let ll_raw = log_likelihood_json(&fit_raw, NORMAL_DATA).expect("log_likelihood");
    let ll_v: Value = serde_json::from_str(&ll_raw).expect("ll json");
    assert_eq!(ll_v["obs_names"], json!(["y"]));
    assert_eq!(
        ll_v["log_likelihood"]["y"].as_array().map(Vec::len),
        Some(80)
    );

    let ld = log_density_eval(
        NORMAL_MODEL,
        NORMAL_DATA,
        r#"{"mu": 1.0, "sigma": 1.0}"#,
        Some("normal_mean"),
    )
    .expect("log_density");
    assert!(matches!(ld, Outcome::Finite(v) if v.is_finite()));

    let stan_raw = import_stan_binding_json(SIMPLE_STAN, Some("demo"), Some("stan_norm"))
        .expect("import stan");
    let stan_v: Value = serde_json::from_str(&stan_raw).expect("stan json");
    assert_eq!(stan_v["model_name"], "stan_norm");
    assert_eq!(stan_v["evidence"], "assumed:stan-import");

    let model = compile_source(NORMAL_MODEL, &ModuleRegistry::new(), None).expect("compile");
    let bound = parse_bound_data(NORMAL_DATA, &model).expect("bound");
    let prior_sim = prior_predictive_sample(&model, &bound, 42).expect("prior pred");
    assert_eq!(prior_sim.y_sim.get("y").map(Vec::len), Some(6));
}

#[test]
fn sbc_json_runs_prior_and_rejects_primed_with_posterior() {
    let sbc_raw = sbc_json(
        NORMAL_MODEL,
        NORMAL_DATA,
        Some("normal_mean"),
        2,
        crate::SampleConfig {
            n_chains: 1,
            n_warmup: 20,
            n_draws: 20,
            seed: 11,
        },
        None,
        "prior",
        false,
    )
    .expect("sbc");
    let sbc_v: Value = serde_json::from_str(&sbc_raw).expect("sbc json");
    assert_eq!(sbc_v["n_sims"], 2);

    let err = sbc_json(
        NORMAL_MODEL,
        NORMAL_DATA,
        Some("normal_mean"),
        2,
        crate::SampleConfig {
            n_chains: 1,
            n_warmup: 20,
            n_draws: 20,
            seed: 11,
        },
        Some(r#"{"mu":[-1.0, 1.0]}"#),
        "posterior",
        false,
    )
    .unwrap_err();
    assert!(matches!(err, WorkflowError::InvalidInput(_)));
}
