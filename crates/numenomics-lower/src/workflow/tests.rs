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

#[test]
fn brms_422_unmodified_json_spline_infers_knots_dim_and_guards() {
    use numenomics_model::Posterior;
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };

    let spline_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int Ks;
  matrix[N, Ks] Xs;
  int nb_1;
  array[nb_1] int knots_1;
  matrix[N, knots_1[1]] Zs_1_1;
  int prior_only;
}
parameters {
  real Intercept;
  vector[Ks] bs;
  vector[knots_1[1]] zs_1_1;
  vector<lower=0>[nb_1] sds_1;
  real<lower=0> sigma;
}
transformed parameters {
  vector[knots_1[1]] s_1_1 = sds_1[1] * zs_1_1;
}
model {
  if (!prior_only) {
    vector[N] mu = Intercept + Xs * bs + Zs_1_1 * s_1_1;
    target += normal_lpdf(Y | mu, sigma);
  }
  target += std_normal_lpdf(zs_1_1);
  target += student_t_lpdf(Intercept | 3, 0, 2.5);
  target += student_t_lpdf(sds_1 | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  target += student_t_lpdf(sigma | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
";
    let imported =
        numenomics_stan_import::import_stan(spline_stan, "brms_spline", None).expect("import");

    // Unmodified brms JSON (no synthetic `knots_1_1` key).
    let unmodified_json = r#"{
      "N": 5, "Y": [1.4, -0.3, 2.2, 0.8, -1.1], "Ks": 1,
      "Xs": [[-1.0], [-0.5], [0.0], [0.5], [1.0]], "nb_1": 1, "knots_1": [4],
      "Zs_1_1": [[0.2,-0.4,0.7,0.1],[-0.3,0.5,0.2,-0.6],[0.8,0.1,-0.2,0.4],[-0.5,-0.1,0.6,0.3],[0.4,0.7,-0.5,-0.2]],
      "prior_only": 0
    }"#;
    let bound = parse_bound_data(unmodified_json, &imported.model).expect("parse spline JSON");
    assert_eq!(bound.dim_sizes.get("knots_1_1"), Some(&4));

    let plan = compile_plan_for_data(&imported.model, CompileOptions::default(), Some(&bound))
        .expect("compile_plan_for_data");
    let post = ReducedPosterior::bind(plan, &bound).expect("ReducedPosterior::bind");
    let q = vec![0.1_f64; post.layout().total_dim];
    let mut grad = vec![0.0; q.len()];
    let mut scratch = ReducedScratch::default();
    let Outcome::Finite(lp) = post.eval_value_grad(&q, &mut grad, &mut scratch) else {
        panic!("expected finite log-density");
    };
    assert!(lp.is_finite());
    let h = 1e-6;
    for j in 0..q.len() {
        let (mut qp, mut qm) = (q.clone(), q.clone());
        qp[j] += h;
        qm[j] -= h;
        let (Outcome::Finite(lp_p), Outcome::Finite(lp_m)) = (
            post.eval_value(&qp, &mut scratch),
            post.eval_value(&qm, &mut scratch),
        ) else {
            panic!("FD eval failed");
        };
        let fd = (lp_p - lp_m) / (2.0 * h);
        assert!((grad[j] - fd).abs() < 1e-5 * (1.0 + fd.abs()));
    }

    // Flat 1D row-major `Zs_1_1` also infers `knots_1_1 = 4` when `N` is known.
    let flat_json = r#"{
      "N": 5, "Y": [1.4, -0.3, 2.2, 0.8, -1.1], "Ks": 1, "Xs": [-1.0,-0.5,0.0,0.5,1.0],
      "nb_1": 1, "knots_1": [4],
      "Zs_1_1": [0.2,-0.4,0.7,0.1,-0.3,0.5,0.2,-0.6,0.8,0.1,-0.2,0.4,-0.5,-0.1,0.6,0.3,0.4,0.7,-0.5,-0.2],
      "prior_only": 0
    }"#;
    let bound_flat = parse_bound_data(flat_json, &imported.model).expect("parse flat JSON");
    assert_eq!(bound_flat.dim_sizes.get("knots_1_1"), Some(&4));

    // Inconsistent unmodified JSON (`knots_1: [3]` vs `Zs_1_1` width 4) MUST reject.
    let mismatched_json = unmodified_json.replace("\"knots_1\": [4]", "\"knots_1\": [3]");
    let bad_bound = parse_bound_data(&mismatched_json, &imported.model).expect("parse bad JSON");
    let bad_plan =
        compile_plan_for_data(&imported.model, CompileOptions::default(), Some(&bad_bound))
            .expect("compile bad");
    if let Ok(bad_post) = ReducedPosterior::bind(bad_plan, &bad_bound) {
        let bad_out = bad_post.eval_value(&q, &mut scratch);
        assert!(!matches!(bad_out, Outcome::Finite(v) if v.is_finite()));
    }
}

#[test]
fn brms_422_unmodified_json_monotonic_infers_jmo_dim_and_guards() {
    use numenomics_model::Posterior;
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };

    let mono_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> Imo;
  array[Imo] int<lower=1> Jmo;
  array[N] int<lower=1> Xmo_1;
  vector[Jmo[1]] con_simo_1;
}
parameters {
  real Intercept;
  simplex[Jmo[1]] simo_1;
  real bsp;
  real<lower=0> sigma;
}
transformed parameters {
  vector[Jmo[1]] csum = cumulative_sum(simo_1);
}
model {
  simo_1 ~ dirichlet(con_simo_1);
  Intercept ~ normal(0, 5);
  bsp ~ normal(0, 2);
  sigma ~ exponential(1);
  for (n in 1:N) {
    Y[n] ~ normal(Intercept + bsp * csum[Xmo_1[n]], sigma);
  }
}
";
    let mono_imp =
        numenomics_stan_import::import_stan(mono_stan, "brms_mono", None).expect("import mono");
    let mono_json = r#"{
      "N": 4, "Y": [0.5, 1.2, 2.0, 1.1], "Imo": 1, "Jmo": [3],
      "Xmo_1": [0, 1, 2, 1], "con_simo_1": [1.0, 1.0, 1.0]
    }"#;
    let mono_bound = parse_bound_data(mono_json, &mono_imp.model).expect("parse mono JSON");
    assert_eq!(mono_bound.dim_sizes.get("Jmo_1"), Some(&3));
    let mono_plan = compile_plan_for_data(
        &mono_imp.model,
        CompileOptions::default(),
        Some(&mono_bound),
    )
    .expect("compile mono");
    let mono_post = ReducedPosterior::bind(mono_plan, &mono_bound).expect("bind mono");
    let mq = vec![0.15_f64; mono_post.layout().total_dim];
    let mut scratch = ReducedScratch::default();
    assert!(matches!(
        mono_post.eval_value(&mq, &mut scratch),
        Outcome::Finite(v) if v.is_finite()
    ));

    let bad_mono_json = mono_json.replace("\"Jmo\": [3]", "\"Jmo\": [2]");
    let bad_mono_bound = parse_bound_data(&bad_mono_json, &mono_imp.model).expect("parse bad mono");
    let bad_mono_plan = compile_plan_for_data(
        &mono_imp.model,
        CompileOptions::default(),
        Some(&bad_mono_bound),
    )
    .expect("compile bad mono");
    if let Ok(bad_mono_post) = ReducedPosterior::bind(bad_mono_plan, &bad_mono_bound) {
        let bad_mono_out = bad_mono_post.eval_value(&mq, &mut scratch);
        assert!(!matches!(bad_mono_out, Outcome::Finite(v) if v.is_finite()));
    }
}

#[test]
fn brms_420_unmodified_json_categorical_bind_and_reject() {
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };

    let cat_stan = r"
data {
  int<lower=1> N;
  int<lower=2> ncat;
  array[N] int Y;
  int prior_only;
}
parameters {
  real Intercept_mu1;
  real Intercept_mu2;
}
model {
  if (!prior_only) {
    vector[N] mu1 = rep_vector(0.0, N);
    vector[N] mu2 = rep_vector(0.0, N);
    array[N] vector[ncat] mu;
    mu1 += Intercept_mu1;
    mu2 += Intercept_mu2;
    for (n in 1:N) {
      mu[n] = transpose([mu1[n], mu2[n], 0]);
    }
    for (n in 1:N) {
      target += categorical_logit_lpmf(Y[n] | mu[n]);
    }
  }
  target += normal_lpdf(Intercept_mu1 | 0, 1);
  target += normal_lpdf(Intercept_mu2 | 0, 1);
}
";
    let cat_imp = numenomics_stan_import::import_stan(cat_stan, "brms_cat", None).expect("import");
    let cat_json = r#"{ "N": 4, "ncat": 3, "Y": [0, 1, 2, 1], "prior_only": 0 }"#;
    let cat_bound = parse_bound_data(cat_json, &cat_imp.model).expect("bind categorical JSON");
    let cat_plan =
        compile_plan_for_data(&cat_imp.model, CompileOptions::default(), Some(&cat_bound))
            .expect("compile categorical");
    let cat_post = ReducedPosterior::bind(cat_plan, &cat_bound).expect("bind categorical");
    let mut scratch = ReducedScratch::default();
    assert!(matches!(
        cat_post.eval_value(&[0.2, -0.3], &mut scratch),
        Outcome::Finite(v) if v.is_finite()
    ));

    let bad_cat_json = cat_json.replace("\"ncat\": 3", "\"ncat\": 4");
    let bad_cat_err = parse_bound_data(&bad_cat_json, &cat_imp.model)
        .expect_err("ncat=4 must fail at JSON bind time");
    assert!(
        bad_cat_err.contains("ncat") && bad_cat_err.contains('3') && bad_cat_err.contains('4'),
        "unexpected ncat error: {bad_cat_err}"
    );
    let bad_cat_dims_json =
        r#"{ "dims": { "ncat": 4 }, "N": 4, "Y": [0, 1, 2, 1], "prior_only": 0 }"#;
    assert!(
        parse_bound_data(bad_cat_dims_json, &cat_imp.model).is_err(),
        "dims.ncat=4 must fail at JSON bind time"
    );
}

#[test]
fn brms_420_unmodified_json_set_rescor_bind_and_reject() {
    use numenomics_model::Posterior;
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };

    let rescor_stan = r"
data {
  int<lower=1> N;
  int<lower=1> N_e;
  vector[N_e] Y_e;
  int<lower=1> N_w;
  vector[N_w] Y_w;
  int<lower=1> nresp;
  int nrescor;
  int prior_only;
}
transformed data {
  array[N] vector[nresp] Y;
  for (n in 1:N) {
    Y[n] = transpose([Y_e[n], Y_w[n]]);
  }
}
parameters {
  real Intercept_e;
  real Intercept_w;
  real<lower=0> sigma_e;
  real<lower=0> sigma_w;
  cholesky_factor_corr[nresp] Lrescor;
}
model {
  if (!prior_only) {
    vector[N_e] mu_e = rep_vector(0.0, N_e);
    vector[N_w] mu_w = rep_vector(0.0, N_w);
    array[N] vector[nresp] Mu;
    vector[nresp] sigma = transpose([sigma_e, sigma_w]);
    matrix[nresp, nresp] LSigma = diag_pre_multiply(sigma, Lrescor);
    mu_e += Intercept_e;
    mu_w += Intercept_w;
    for (n in 1:N) {
      Mu[n] = transpose([mu_e[n], mu_w[n]]);
    }
    target += multi_normal_cholesky_lpdf(Y | Mu, LSigma);
  }
  target += normal_lpdf(Intercept_e | 0, 2);
  target += normal_lpdf(Intercept_w | 0, 2);
  target += exponential_lpdf(sigma_e | 1);
  target += exponential_lpdf(sigma_w | 1);
  target += lkj_corr_cholesky_lpdf(Lrescor | 1);
}
";
    let rescor_imp =
        numenomics_stan_import::import_stan(rescor_stan, "brms_rescor", None).expect("import");
    let rescor_json = r#"{
      "N": 4, "N_e": 4, "Y_e": [0.5, -0.3, 1.1, 0.2],
      "N_w": 4, "Y_w": [0.8, -0.1, 0.6, -0.4],
      "nresp": 2, "nrescor": 1, "prior_only": 0
    }"#;
    let rescor_bound = parse_bound_data(rescor_json, &rescor_imp.model).expect("bind rescor JSON");
    let rescor_plan = compile_plan_for_data(
        &rescor_imp.model,
        CompileOptions::default(),
        Some(&rescor_bound),
    )
    .expect("compile rescor");
    let rescor_post = ReducedPosterior::bind(rescor_plan, &rescor_bound).expect("bind rescor");
    let rq = vec![0.15_f64; rescor_post.layout().total_dim];
    let mut scratch = ReducedScratch::default();
    assert!(matches!(
        rescor_post.eval_value(&rq, &mut scratch),
        Outcome::Finite(v) if v.is_finite()
    ));

    let bad_rescor_ne = rescor_json.replace("\"N_e\": 4", "\"N_e\": 6");
    let err_ne = parse_bound_data(&bad_rescor_ne, &rescor_imp.model)
        .expect_err("N_e=6 != N=4 must fail at JSON bind time");
    assert!(err_ne.contains("N_e") && err_ne.contains('N'), "{err_ne}");

    let bad_rescor_nresp = rescor_json.replace("\"nresp\": 2", "\"nresp\": 3");
    let err_nresp = parse_bound_data(&bad_rescor_nresp, &rescor_imp.model)
        .expect_err("nresp=3 != 2 must fail at JSON bind time");
    assert!(err_nresp.contains("nresp"), "{err_nresp}");
}

#[test]
fn brms_420_unmodified_json_mi_bind_and_reject() {
    use numenomics_model::Posterior;
    use numenomics_passes::{
        CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
    };

    let mi_stan = r"
data {
  int<lower=1> N;
  int<lower=1> N_k;
  vector[N_k] Y_k;
  int<lower=1> N_b;
  vector[N_b] Y_b;
  int<lower=0> Nmi_b;
  array[Nmi_b] int<lower=1> Jmi_b;
  int prior_only;
}
parameters {
  real Intercept_k;
  vector[1] bsp_k;
  real<lower=0> sigma_k;
  real Intercept_b;
  real<lower=0> sigma_b;
  vector[Nmi_b] Ymi_b;
}
model {
  if (!prior_only) {
    vector[N_b] Yl_b = Y_b;
    vector[N_k] mu_k = rep_vector(0.0, N_k);
    vector[N_b] mu_b = rep_vector(0.0, N_b);
    Yl_b[Jmi_b] = Ymi_b;
    mu_k += Intercept_k;
    mu_b += Intercept_b;
    for (n in 1:N_k) {
      mu_k[n] += (bsp_k[1]) * Yl_b[n];
    }
    target += normal_lpdf(Y_k | mu_k, sigma_k);
    target += normal_lpdf(Yl_b | mu_b, sigma_b);
  }
  target += normal_lpdf(Intercept_k | 0, 2);
  target += normal_lpdf(bsp_k | 0, 1);
  target += exponential_lpdf(sigma_k | 1);
  target += normal_lpdf(Intercept_b | 0, 2);
  target += exponential_lpdf(sigma_b | 1);
}
";
    let mi_imp = numenomics_stan_import::import_stan(mi_stan, "brms_mi", None).expect("import");
    let mi_json = r#"{
      "N": 4, "N_k": 4, "Y_k": [1.0, -0.5, 0.7, 1.8],
      "N_b": 4, "Y_b": [0.3, 0.0, -0.4, 0.9],
      "Nmi_b": 1, "Jmi_b": [1], "prior_only": 0
    }"#;
    let mi_bound = parse_bound_data(mi_json, &mi_imp.model).expect("bind mi JSON");
    let mi_plan = compile_plan_for_data(&mi_imp.model, CompileOptions::default(), Some(&mi_bound))
        .expect("compile mi");
    let mi_post = ReducedPosterior::bind(mi_plan, &mi_bound).expect("bind mi");
    let mq = vec![0.1_f64; mi_post.layout().total_dim];
    let mut scratch = ReducedScratch::default();
    assert!(matches!(
        mi_post.eval_value(&mq, &mut scratch),
        Outcome::Finite(v) if v.is_finite()
    ));

    let bad_mi_json = mi_json.replace("\"N_b\": 4", "\"N_b\": 6");
    let err_mi = parse_bound_data(&bad_mi_json, &mi_imp.model)
        .expect_err("N_b=6 != N_k=4 must fail at JSON bind time");
    assert!(
        err_mi.contains("N_b") && err_mi.contains("N_k"),
        "unexpected mi error: {err_mi}"
    );
}
