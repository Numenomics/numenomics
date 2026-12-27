//! Regression tests for Round-2 Dogfooding issue #217 (`numenomics-lower` surface):
//! - Excluding Pass 5 internal `*_z` non-centering auxiliaries from public `NumFit` draws/summaries.
//! - Excluding constant `Stage::Data` / `Stage::Static` deterministics while keeping `Stage::Param`
//!   deterministics, constrained parameters, and `emit` quantities.
//! - Verifying `compute_loo`, `loo_compare`, `power_scale_sensitivity`, and `predict_with_kind`
//!   continue to work seamlessly on cleaned `NumFit` artifacts.
//! - Accepting rectangular nested 2D JSON matrices in `PredictData::from_json_value` and reporting
//!   helpful row-major hints on ragged / mismatched-rank inputs.

use numenomics_lower::{
    NumFit, PredictData, SampleConfig, attach_emits, compute_loo, loo_compare, posterior_epred,
    posterior_linpred, posterior_predict, power_scale_sensitivity, sample_posterior,
    stacking_weights,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::json;

const NON_CENTERED_POISSON: &str = r"model pois_nc[G, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0, 3)
    tau: positive ~ half_normal(2)
    plate k in G {
        a[k] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ poisson_log(a[g[i]])
    }
    emit mu_exp = exp(mu)
}
";

const DATA_STAGE_DET_MODEL: &str = r"model scaled_linreg[N](x: real[N], y: real[N]) {
    x_shift = x - 1.0
    x_scaled = x_shift * 0.5
    alpha ~ normal(0, 5)
    beta ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    eta = alpha + beta * x_scaled
    plate i in N {
        observe y[i] ~ normal(eta[i], sigma)
    }
    emit slope_raw = beta * 0.5
}
";

fn fit_model(source: &str, data: &BoundData) -> NumFit {
    let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let hash = plan.model_hash.to_hex();
    let explain_text = plan.explain(&data.dim_sizes);
    let certs = plan.certificate_steps().len();
    let posterior = ReducedPosterior::bind(plan, data).expect("bind");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 50,
        seed: 19,
    };
    let mut out = sample_posterior(&posterior, &cfg, &model.name).expect("sample");
    let _ = attach_emits(&model, data, &cfg, &mut out).expect("attach_emits");
    NumFit::from_sample_result(
        &model.name,
        &hash,
        source,
        data.dim_sizes.clone(),
        explain_text,
        certs,
        &cfg,
        &out,
    )
    .expect("NumFit")
}

#[test]
fn non_centered_internal_z_auxiliaries_are_excluded_and_downstream_workflows_succeed() {
    let data = BoundData::new()
        .with_dim("G", 3)
        .with_dim("N", 9)
        .with_indices("g", &[0, 0, 0, 1, 1, 1, 2, 2, 2])
        .with_ints("y", vec![1, 2, 1, 4, 3, 5, 2, 3, 2]);
    let fit = fit_model(NON_CENTERED_POISSON, &data);

    // Constrained parameters (`mu`, `tau`, `a[0..3]`) and `emit` (`mu_exp`) must be present.
    for expected in ["mu", "tau", "a[0]", "a[1]", "a[2]", "mu_exp"] {
        assert!(
            fit.param_names.iter().any(|n| n == expected),
            "missing `{expected}` in {:?}",
            fit.param_names
        );
        assert!(
            fit.summaries.iter().any(|s| s.name == expected),
            "missing summary `{expected}`"
        );
    }
    // Pass 5 internal `a_z[*]` auxiliaries must not leak into draws or summaries.
    assert!(
        fit.param_names.iter().all(|n| !n.starts_with("a_z")),
        "internal a_z leaked into param_names: {:?}",
        fit.param_names
    );
    assert!(
        fit.summaries.iter().all(|s| !s.name.starts_with("a_z")),
        "internal a_z leaked into summaries"
    );
    assert_eq!(fit.param_names.len(), 6, "{:?}", fit.param_names);
    assert_eq!(fit.summaries.len(), 6);

    // LOO, loo_compare, stacking_weights, priorsense, and predict must all succeed.
    let loo = compute_loo(&fit, &data).expect("compute_loo");
    assert_eq!(loo.n_obs, 9);
    assert!(loo.elpd_loo.is_finite());

    let cmp = loo_compare(&[("pois_nc", &loo)]).expect("loo_compare");
    assert_eq!(cmp.len(), 1);
    let weights = stacking_weights(&[&loo]).expect("stacking_weights");
    assert_eq!(weights, vec![1.0]);

    let ps = power_scale_sensitivity(&fit, &data, 1.05).expect("priorsense");
    assert!(ps.params.iter().all(|p| !p.name.starts_with("a_z")));

    let newdata = PredictData::new()
        .with_dim("G", 4)
        .with_dim("N", 2)
        .with_indices("g", &[0, 3])
        .with_allow_new_levels(true);
    assert_eq!(
        posterior_linpred(&fit, &newdata, 11)
            .expect("linpred")
            .n_obs,
        2
    );
    assert_eq!(posterior_epred(&fit, &newdata, 11).expect("epred").n_obs, 2);
    assert_eq!(
        posterior_predict(&fit, &newdata, 11)
            .expect("predict")
            .n_obs,
        2
    );
}

#[test]
fn data_stage_deterministics_are_excluded_while_param_stage_and_emits_remain() {
    let data = BoundData::new()
        .with_dim("N", 6)
        .with_reals("x", vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        .with_reals("y", vec![1.1, 1.9, 3.2, 4.0, 5.1, 5.9]);
    let fit = fit_model(DATA_STAGE_DET_MODEL, &data);

    // Stage::Data deterministics (`x_shift`, `x_scaled`) must not appear.
    for hidden in ["x_shift", "x_scaled"] {
        assert!(
            fit.param_names.iter().all(|n| !n.starts_with(hidden)),
            "Stage::Data deterministic `{hidden}` leaked into param_names: {:?}",
            fit.param_names
        );
        assert!(
            fit.summaries.iter().all(|s| !s.name.starts_with(hidden)),
            "Stage::Data deterministic `{hidden}` leaked into summaries"
        );
    }

    // Constrained params, Stage::Param deterministic (`eta`), and `emit` (`slope_raw`) remain.
    for expected in ["alpha", "beta", "sigma", "eta[0]", "eta[5]", "slope_raw"] {
        assert!(
            fit.param_names.iter().any(|n| n == expected),
            "missing `{expected}` in {:?}",
            fit.param_names
        );
    }

    // Downstream LOO, priorsense, and predict still work cleanly.
    let loo = compute_loo(&fit, &data).expect("loo");
    assert!(loo.elpd_loo.is_finite());
    let ps = power_scale_sensitivity(&fit, &data, 1.05).expect("priorsense");
    assert!(ps.params.iter().all(|p| !p.name.starts_with("x_scaled")));
    let newdata = PredictData::new()
        .with_dim("N", 2)
        .with_reals("x", vec![1.5, 3.5]);
    let pred = posterior_predict(&fit, &newdata, 5).expect("predict");
    assert_eq!(pred.n_obs, 2);
}

#[test]
fn predict_data_accepts_nested_2d_json_matrices_and_hints_on_ragged_arrays() {
    let src = r"model mat_pred[N, K](X: real[N, K], y: real[N]) {
    beta: real[K] ~ normal(0, 5)
    plate i in N {
        observe y[i] ~ normal(dot(X[i], beta), 1)
    }
}
";
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");

    let nested = json!({
        "dims": { "N": 2, "K": 3 },
        "X": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    });
    let parsed = PredictData::from_json_value(&nested, &model).expect("nested 2D accepted");
    assert_eq!(parsed.reals["X"], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let ragged = json!({
        "dims": { "N": 2, "K": 3 },
        "X": [[1.0, 2.0, 3.0], [4.0, 5.0]]
    });
    let err = PredictData::from_json_value(&ragged, &model).expect_err("ragged rejected");
    assert!(err.contains("row-major 1D array"), "unexpected err: {err}");

    let wrong_rank = json!({
        "dims": { "N": 2, "K": 3 },
        "y": [[1.0, 2.0]]
    });
    let err = PredictData::from_json_value(&wrong_rank, &model).expect_err("wrong rank rejected");
    assert!(err.contains("row-major 1D array"), "unexpected err: {err}");

    // Transposed 2D matrix (`2x3` supplied for `real[3, 2]`) must be rejected.
    let transposed = json!({
        "dims": { "N": 3, "K": 2 },
        "X": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
    });
    let err = PredictData::from_json_value(&transposed, &model)
        .expect_err("transposed 2D matrix must be rejected");
    assert!(
        err.contains("[2, 3]") && err.contains("N=3") && err.contains("K=2"),
        "expected actual vs expected shape in error: {err}"
    );

    // Valid 3D nested tensor plus ragged-across-parents 3D, mixed-depth 3D, and wrong-rank 3D.
    let src_3d = r"model cube_pred[A, seq B, seq C](T: real[A, B, C], y: real[A]) {
    mu ~ normal(0, 5)
    plate i in A {
        observe y[i] ~ normal(mu + T[i, 0, 0], 1)
    }
}
";
    let model_3d = compile_source(src_3d, &ModuleRegistry::new(), None).expect("compile 3D");

    let valid_3d = json!({
        "dims": { "A": 2, "B": 2, "C": 2 },
        "T": [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    });
    let parsed_3d =
        PredictData::from_json_value(&valid_3d, &model_3d).expect("valid 3D tensor accepted");
    assert_eq!(
        parsed_3d.reals["T"],
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );

    let ragged_across_parents = json!({
        "dims": { "A": 2, "B": 2, "C": 3 },
        "T": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[7.0], [8.0]]]
    });
    let err = PredictData::from_json_value(&ragged_across_parents, &model_3d)
        .expect_err("ragged-across-parents 3D must be rejected");
    assert!(
        err.contains("ragged") && err.contains("[2, 3]") && err.contains("[2, 1]"),
        "unexpected ragged 3D err: {err}"
    );

    let mixed_depth_3d = json!({
        "dims": { "A": 2, "B": 2, "C": 3 },
        "T": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [7.0, 8.0]]
    });
    let err = PredictData::from_json_value(&mixed_depth_3d, &model_3d)
        .expect_err("mixed-depth 3D must be rejected");
    assert!(
        err.contains("mixed nesting depth") && err.contains("[2, 3]") && err.contains("[2]"),
        "unexpected mixed-depth 3D err: {err}"
    );

    let wrong_rank_3d = json!({
        "dims": { "A": 2, "B": 2, "C": 2 },
        "T": [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
    });
    let err = PredictData::from_json_value(&wrong_rank_3d, &model_3d)
        .expect_err("2x4 matrix for real[2,2,2] must be rejected");
    assert!(
        err.contains("rank 2") && err.contains("expected rank 3"),
        "unexpected wrong-rank 3D err: {err}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn predict_rejects_transposed_nested_arrays_when_dims_are_omitted_partial_or_inferred() {
    // Counterexample 1: omitted `dims` 2D transpose (`fit` has N=3, K=2; newdata passes 2x3 X).
    let src_2d = r"model pred_2d[N, K](X: real[N, K], y: real[N]) {
    beta: real[K] ~ normal(0, 5)
    plate i in N {
        observe y[i] ~ normal(dot(X[i], beta), 1)
    }
}
";
    let data_2d = BoundData::new()
        .with_dim("N", 3)
        .with_dim("K", 2)
        .with_reals("X", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .with_reals("y", vec![1.0, 2.0, 3.0]);
    let fit_2d = fit_model(src_2d, &data_2d);
    let model_2d = compile_source(src_2d, &ModuleRegistry::new(), None).expect("compile 2d");

    let omitted_transposed = PredictData::from_json_value(
        &json!({ "X": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]] }),
        &model_2d,
    )
    .expect("from_json_value defers inherited dim validation to predict");
    let err = posterior_linpred(&fit_2d, &omitted_transposed, 7)
        .expect_err("omitted-dims transposed 2D matrix must be rejected in predict");
    assert!(
        err.contains("[2, 3]") && err.contains("N=3") && err.contains("K=2"),
        "expected shape mismatch for omitted-dims 2D transpose: {err}"
    );
    let omitted_valid = PredictData::from_json_value(
        &json!({ "X": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]] }),
        &model_2d,
    )
    .expect("parse valid 3x2");
    assert_eq!(
        posterior_linpred(&fit_2d, &omitted_valid, 7)
            .expect("valid omitted-dims 3x2 predicts")
            .n_obs,
        3
    );

    // Counterexample 2: partial `dims` 3D transpose (`fit` has A=2, B=3, C=2; newdata passes A=2 and 2x2x3 T).
    let src_3d = r"model pred_3d[A, seq B, seq C](T: real[A, B, C], y: real[A]) {
    mu ~ normal(0, 5)
    plate i in A {
        observe y[i] ~ normal(mu + T[i, 0, 0], 1)
    }
}
";
    let data_3d = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_dim("C", 2)
        .with_reals("T", (1..=12).map(f64::from).collect())
        .with_reals("y", vec![1.0, 7.0]);
    let fit_3d = fit_model(src_3d, &data_3d);
    let model_3d = compile_source(src_3d, &ModuleRegistry::new(), None).expect("compile 3d");

    let partial_transposed = PredictData::from_json_value(
        &json!({
            "dims": { "A": 2 },
            "T": [
                [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
            ]
        }),
        &model_3d,
    )
    .expect("from_json_value defers inherited B,C validation to predict");
    let err = posterior_linpred(&fit_3d, &partial_transposed, 7)
        .expect_err("partial-dims transposed 3D tensor must be rejected in predict");
    assert!(
        err.contains("[2, 2, 3]") && err.contains("B=3") && err.contains("C=2"),
        "expected shape mismatch for partial-dims 3D transpose: {err}"
    );
    let partial_valid = PredictData::from_json_value(
        &json!({
            "dims": { "A": 2 },
            "T": [
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]]
            ]
        }),
        &model_3d,
    )
    .expect("parse valid 2x3x2");
    assert_eq!(
        posterior_linpred(&fit_3d, &partial_valid, 7)
            .expect("valid partial-dims 2x3x2 predicts")
            .n_obs,
        2
    );

    // Counterexample 3: 1D-inferred N=3 (`x1: [0, 0, 0]`) + fit-inherited K=2 with transposed 2x3 X.
    let src_inferred = r"model pred_inf[N, K](x1: real[N], X: real[N, K], y: real[N]) {
    beta: real[K] ~ normal(0, 5)
    plate i in N {
        observe y[i] ~ normal(x1[i] + dot(X[i], beta), 1)
    }
}
";
    let data_inf = BoundData::new()
        .with_dim("N", 4)
        .with_dim("K", 2)
        .with_reals("x1", vec![0.0, 0.0, 0.0, 0.0])
        .with_reals("X", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        .with_reals("y", vec![1.0, 2.0, 3.0, 4.0]);
    let fit_inf = fit_model(src_inferred, &data_inf);
    let model_inf =
        compile_source(src_inferred, &ModuleRegistry::new(), None).expect("compile inferred");

    let inferred_transposed = PredictData::from_json_value(
        &json!({
            "x1": [0.0, 0.0, 0.0],
            "X": [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]
        }),
        &model_inf,
    )
    .and_then(|newdata| posterior_linpred(&fit_inf, &newdata, 7));
    let err = inferred_transposed
        .expect_err("1D-inferred + fit-inherited transposed 2D matrix must be rejected");
    assert!(
        err.contains("N=3") || err.contains("N=2"),
        "expected shape conflict on N in 1D-inferred transpose: {err}"
    );

    let inferred_valid = PredictData::from_json_value(
        &json!({
            "x1": [0.0, 0.0, 0.0],
            "X": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        }),
        &model_inf,
    )
    .expect("parse valid 1D-inferred 3x2");
    assert_eq!(
        posterior_linpred(&fit_inf, &inferred_valid, 7)
            .expect("valid 1D-inferred 3x2 predicts")
            .n_obs,
        3
    );
}
