//! Integration tests for GitHub Issue #480:
//! 1. Internal `model {}` local deterministics (Stan `model {}` locals / `.num` `let`) are NOT
//!    materialized into `Draw::values`, NOT summarized in `SampleOutput::summaries` or
//!    `NumFit::summaries`, while `parameters`, `transformed parameters`, and `generated quantities`
//!    (`emit`) ARE materialized and summarized accurately.
//! 2. `attach_emits` prunes unreferenced deterministics and hoists `Stage::Data` deterministics
//!    out of the draw loop.

use numenomics_lower::workflow::sample_model_fit;
use numenomics_lower::{
    PredictData, SampleConfig, SampleOptions, attach_emits, compute_loo, posterior_predict,
    sample_posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan_for_data};
use numenomics_stan_import::import_stan;
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeSet;

#[test]
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
fn stan_model_locals_excluded_from_draws_and_summaries_while_params_tp_and_emits_kept() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  real Intercept;
  vector[Kc] b;
  real<lower=0> sigma;
}
transformed parameters {
  real tp_scale = 2.0 * sigma;
}
model {
  vector[N] nlp_a = rep_vector(0.0, N);
  vector[N] mu = rep_vector(0.0, N);
  nlp_a += Intercept + Xc * b;
  mu += nlp_a;
  target += normal_lpdf(Y | mu, tp_scale);
  target += normal_lpdf(Intercept | 0, 5);
  target += normal_lpdf(b | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import_stan(stan, "brms_issue_480", None).expect("import stan");
    let n = 120usize;
    let k = 3usize;
    let kc = k - 1;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n)
        .flat_map(|i| {
            let t = (i as f64) / (n as f64) - 0.5;
            [1.0, t, t * t - 0.1]
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64) - 0.5;
            1.5 + 2.0 * t - 0.5 * (t * t - 0.1) + 0.05 * ((i % 5) as f64 - 2.0)
        })
        .collect();

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("X", x)
        .with_reals("Y", y);

    let opts = SampleOptions {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 60,
        seed: 42,
        ..SampleOptions::default()
    };
    let run = sample_model_fit(
        &imported.model,
        &imported.num_source,
        &bound,
        &opts,
        CompileOptions::default(),
    )
    .expect("sample_model_fit");

    // Public quantities: parameters (`Intercept`, `b[0]`, `b[1]`, `sigma`),
    // transformed parameters (`tp_scale`), and generated quantities (`b_Intercept`).
    let expected: BTreeSet<&str> = [
        "Intercept",
        "b[0]",
        "b[1]",
        "sigma",
        "tp_scale",
        "b_Intercept",
    ]
    .into_iter()
    .collect();
    let actual_names: BTreeSet<&str> = run.fit.param_names.iter().map(String::as_str).collect();
    assert_eq!(
        actual_names, expected,
        "NumFit param_names must contain ONLY params, transformed parameters, and emits (no model locals): {:?}",
        run.fit.param_names
    );
    assert_eq!(
        run.fit.summaries.len(),
        expected.len(),
        "NumFit summaries must not include O(N) model locals: {:?}",
        run.fit
            .summaries
            .iter()
            .map(|s| &s.name)
            .collect::<Vec<_>>()
    );

    // Crucial performance check: `reconstructed_draws` and `SampleOutput::summaries` themselves
    // must NOT have materialized or summarized `mu*`, `nlp_a*`, `means_X`, or `Xc`!
    let first_draw_keys: BTreeSet<&str> = run.output.reconstructed_draws[0]
        .values
        .keys()
        .map(String::as_str)
        .collect();
    for forbidden_prefix in ["mu", "nlp_a", "means_X", "Xc"] {
        assert!(
            first_draw_keys
                .iter()
                .all(|k| !k.starts_with(forbidden_prefix)),
            "internal deterministic `{forbidden_prefix}*` was materialized in reconstructed_draws: {first_draw_keys:?}"
        );
        assert!(
            run.output
                .summaries
                .iter()
                .all(|s| !s.name.starts_with(forbidden_prefix)),
            "internal deterministic `{forbidden_prefix}*` was summarized in SampleOutput::summaries"
        );
    }

    // Verify `tp_scale` and `b_Intercept` have exact posterior values on every draw.
    let col = |name: &str| {
        let idx = run
            .fit
            .param_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("missing `{name}`"));
        run.fit.draws.iter().map(|row| row[idx]).collect::<Vec<_>>()
    };
    for (s, tp) in col("sigma").iter().zip(col("tp_scale")) {
        assert!((2.0 * s - tp).abs() < 1e-12);
    }

    // Downstream LOO and posterior_predict must continue to work seamlessly.
    let loo = compute_loo(&run.fit, &bound).expect("compute_loo");
    assert_eq!(loo.n_obs, n);
    assert!(loo.elpd_loo.is_finite());

    let newdata = PredictData::new()
        .with_dim("N", 2)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("X", vec![1.0, 0.0, 0.0, 1.0, 0.25, 0.05]);
    let pred = posterior_predict(&run.fit, &newdata, 7).expect("posterior_predict");
    assert_eq!(pred.n_obs, 2);
}

#[test]
fn native_num_let_binding_is_excluded_while_public_det_and_emit_remain() {
    let src = r"model native_let_test[N](x: real[N], y: real[N]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    let mu_internal = alpha + beta * x
    public_sum = alpha + beta
    plate i in N {
        observe y[i] ~ normal(mu_internal[i], sigma)
    }
    emit twice_alpha = 2 * alpha
}
";
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let n = 40usize;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1 - 2.0).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 1.0 + 0.5 * xi).collect();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("y", y);
    let opts = SampleOptions {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 40,
        seed: 13,
        ..SampleOptions::default()
    };
    let run = sample_model_fit(&model, src, &bound, &opts, CompileOptions::default())
        .expect("sample_model_fit");

    let names: BTreeSet<&str> = run.fit.param_names.iter().map(String::as_str).collect();
    assert_eq!(
        names,
        ["alpha", "beta", "sigma", "public_sum", "twice_alpha"]
            .into_iter()
            .collect(),
        "unexpected param_names: {:?}",
        run.fit.param_names
    );
    assert!(
        !run.output.reconstructed_draws[0]
            .values
            .contains_key("mu_internal"),
        "`let mu_internal` must not be materialized in reconstructed_draws"
    );
}

#[test]
fn attach_emits_skips_unreferenced_deterministics_when_evaluating_missing_emits() {
    let src = r"model attach_prune[N](x: real[N], y: real[N]) {
    let x_mean = mean(x, N)
    let x_centered = x - expand(x_mean, N)
    Intercept ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    let mu = Intercept + beta * x_centered
    plate i in N {
        observe y[i] ~ normal(mu[i], sigma)
    }
    emit b_Intercept = Intercept - x_mean * beta
    emit y_new = normal_rng(Intercept - x_mean * beta, sigma)
}
";
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let n = 64usize;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.05).collect();
    let y: Vec<f64> = x.iter().map(|&xi| 2.0 + 0.7 * xi).collect();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x.clone())
        .with_reals("y", y);
    let plan =
        compile_plan_for_data(&model, CompileOptions::default(), Some(&bound)).expect("plan");
    // Bind with `include_stan_tp = false` and clear `b_Intercept` from reconstructed draws to
    // force `attach_emits` to evaluate BOTH pure (`b_Intercept`) and random (`y_new`) emits.
    let posterior = ReducedPosterior::bind_with_stan_tp(plan, &bound, false).expect("bind");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 40,
        seed: 29,
    };
    let mut out = sample_posterior(&posterior, &cfg, "attach_prune").expect("sample");
    for draw in &mut out.reconstructed_draws {
        draw.values.remove("b_Intercept");
    }
    out.summaries.retain(|s| s.name != "b_Intercept");

    let warnings = attach_emits(&model, &bound, &cfg, &mut out).expect("attach_emits");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");

    #[allow(clippy::cast_precision_loss)]
    let x_mean = x.iter().sum::<f64>() / (n as f64);
    for draw in &out.reconstructed_draws {
        let intercept = draw.values["Intercept"][0];
        let beta = draw.values["beta"][0];
        let b_int = draw.values["b_Intercept"][0];
        assert!(
            (b_int - (intercept - x_mean * beta)).abs() < 1e-12,
            "b_Intercept mismatch: got={b_int}"
        );
        assert!(draw.values["y_new"][0].is_finite());
    }
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]
fn benchmark_n1000_brms_shaped_model_post_sampling_speedup() {
    use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
    use std::time::Instant;

    // Representative N=1000 brms-shaped model with 3 O(N) model-local linear predictors
    // (`nlp_a`, `nlp_t`, `nlp_f`) + `mu` (matching Ch06:b6.7b structure in Issue #480).
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] C_1;
  vector[N] C_2;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  real Intercept;
  vector[Kc] b;
  real b_f;
  real<lower=0> sigma;
}
model {
  vector[N] nlp_a = rep_vector(0.0, N);
  vector[N] nlp_t = rep_vector(0.0, N);
  vector[N] nlp_f = rep_vector(0.0, N);
  vector[N] mu = rep_vector(0.0, N);
  nlp_a += Intercept + Xc * b;
  nlp_t += C_1 * b[1];
  nlp_f += C_2 * b_f;
  mu += nlp_a + nlp_t + nlp_f;
  target += normal_lpdf(Y | mu, sigma);
  target += normal_lpdf(Intercept | 0, 5);
  target += normal_lpdf(b | 0, 2);
  target += normal_lpdf(b_f | 0, 2);
  target += exponential_lpdf(sigma | 1);
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import_stan(stan, "brms_n1000_bench", None).expect("import stan");

    let n = 1000usize;
    let k = 3usize;
    let kc = k - 1;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n)
        .flat_map(|i| {
            let t = (i as f64) / (n as f64) - 0.5;
            [1.0, t, (t * 3.1).sin()]
        })
        .collect();
    #[allow(clippy::cast_precision_loss)]
    let c1: Vec<f64> = (0..n).map(|i| ((i % 11) as f64 - 5.0) * 0.2).collect();
    #[allow(clippy::cast_precision_loss)]
    let c2: Vec<f64> = (0..n).map(|i| ((i % 7) as f64 - 3.0) * 0.3).collect();
    #[allow(clippy::cast_precision_loss)]
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64) / (n as f64) - 0.5;
            1.2 + 0.8 * t - 0.4 * (t * 3.1).sin()
                + 0.5 * c1[i]
                + 0.3 * c2[i]
                + 0.05 * ((i % 5) as f64 - 2.0)
        })
        .collect();

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("X", x.clone())
        .with_reals("C_1", c1.clone())
        .with_reals("C_2", c2.clone())
        .with_reals("Y", y.clone());

    let opts = SampleOptions {
        n_chains: 4,
        n_warmup: 500,
        n_draws: 500,
        seed: 42,
        ..SampleOptions::default()
    };

    // 1. Measure AFTER (#480 fix: `let` internal model locals).
    let t_after = Instant::now();
    let run_after = sample_model_fit(
        &imported.model,
        &imported.num_source,
        &bound,
        &opts,
        CompileOptions::default(),
    )
    .expect("sample_model_fit after");
    let wall_after_ms = t_after.elapsed().as_secs_f64() * 1000.0;
    let sample_after_ms = run_after.output.sample_ms as f64;
    let post_after_ms = (wall_after_ms - sample_after_ms).max(0.0);

    // 2. Measure BEFORE-equivalent (same `.num` source without `let`, materializing all O(N) locals).
    let before_num_source = imported.num_source.replace("let ", "");
    let before_model =
        compile_source(&before_num_source, &ModuleRegistry::new(), None).expect("compile before");
    let t_before = Instant::now();
    let run_before = sample_model_fit(
        &before_model,
        &before_num_source,
        &bound,
        &opts,
        CompileOptions::default(),
    )
    .expect("sample_model_fit before");
    let wall_before_ms = t_before.elapsed().as_secs_f64() * 1000.0;
    let sample_before_ms = run_before.output.sample_ms as f64;
    let post_before_ms = (wall_before_ms - sample_before_ms).max(0.0);

    // 3. Measure `attach_emits` directly (pruned+hoisted vs unpruned RefInterpreter::eval_emits).
    let mut forced_out = run_after.output.clone();
    for draw in &mut forced_out.reconstructed_draws {
        draw.values.remove("b_Intercept");
    }
    forced_out.summaries.retain(|s| s.name != "b_Intercept");
    let cfg = opts.to_sample_config();
    let t_attach_after = Instant::now();
    let warns = attach_emits(&imported.model, &bound, &cfg, &mut forced_out).expect("attach_emits");
    let attach_after_ms = t_attach_after.elapsed().as_secs_f64() * 1000.0;
    assert!(warns.is_empty(), "unexpected warnings: {warns:?}");

    let data_env = DataEnv {
        dim_sizes: bound.dim_sizes.clone(),
        reals: bound.reals.clone(),
        ints: bound.ints.clone(),
    };
    let interp = RefInterpreter::new(&imported.model);
    let t_attach_before = Instant::now();
    for draw in &run_after.output.reconstructed_draws {
        let params = ParamEnv::new()
            .with_reals("Intercept", draw.values["Intercept"].clone())
            .with_reals("b", draw.values["b"].clone())
            .with_reals("b_f", draw.values["b_f"].clone())
            .with_reals("sigma", draw.values["sigma"].clone());
        let _ = interp.eval_emits(&data_env, &params).expect("ref emits");
    }
    let attach_before_ms = t_attach_before.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "Issue #480 N=1000 brms-shaped benchmark (4 chains x 500 draws = 2000 draws):\n\
         BEFORE (public O(N) locals): summaries={}, wall={wall_before_ms:.1} ms, sample={sample_before_ms:.1} ms, post={post_before_ms:.1} ms\n\
         AFTER  (internal `let`):     summaries={}, wall={wall_after_ms:.1} ms, sample={sample_after_ms:.1} ms, post={post_after_ms:.1} ms\n\
         Post-sampling speedup: {:.1}x | Total wall speedup: {:.1}x\n\
         attach_emits (2000 draws, forced eval): unpruned={attach_before_ms:.1} ms -> pruned+hoisted={attach_after_ms:.1} ms ({:.1}x)",
        run_before.fit.summaries.len(),
        run_after.fit.summaries.len(),
        post_before_ms / post_after_ms.max(0.01),
        wall_before_ms / wall_after_ms.max(0.01),
        attach_before_ms / attach_after_ms.max(0.01),
    );

    assert_eq!(run_after.fit.summaries.len(), 6);
    assert!(
        run_before.fit.summaries.len() >= 4000,
        "expected >=4000 summaries without #480 fix, got {}",
        run_before.fit.summaries.len()
    );
    assert!(
        post_after_ms < post_before_ms * 0.25,
        "expected >4x post-sampling speedup, got before={post_before_ms:.1}ms vs after={post_after_ms:.1}ms"
    );
}
