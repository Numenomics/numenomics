//! Regression tests for issues #269 and #270:
//! - a `*_rng` call bound to a `fn` parameter or local is drawn once, not at each `scan` step
//!   of the callee that reads it;
//! - an autoregressive custom `dist` prior is not a top-level prior in `priorsense`;
//! - `predict` draws observations inside their `| trunc(lo, hi)`.

use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, NumFit, PredictData, PriorPredictive, SampleConfig, SampleOutput,
    attach_emits, posterior_predict, power_scale_sensitivity, sample_posterior,
};
use numenomics_model::Draw;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::DataEnv;
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::{BTreeMap, BTreeSet};

const N_DRAWS: usize = 2_000;

/// Values of the emit `path` of `src` at each of [`N_DRAWS`] draws, with `T = 5` and `S = 3`.
fn emitted_paths(src: &str) -> Vec<Vec<f64>> {
    let model = compile_source(src, &ModuleRegistry::new(), None).expect("compile");
    let bound = BoundData::new().with_dim("T", 5).with_dim("S", 3);
    let cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 1,
        n_draws: N_DRAWS,
        seed: 269,
    };
    let mut output = SampleOutput {
        reduced_dim: 1,
        full_dim: 1,
        total_draws: N_DRAWS,
        divergences: 0,
        compile_us: 0,
        sample_ms: 0,
        reconstructed_draws: (0..N_DRAWS)
            .map(|_| Draw {
                values: BTreeMap::from([("mu".to_owned(), vec![0.0])]),
                discrete: BTreeMap::new(),
            })
            .collect(),
        summaries: Vec::new(),
        auxiliary_names: BTreeSet::new(),
    };
    let warnings = attach_emits(&model, &bound, &cfg, &mut output).expect("attach_emits");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    output
        .reconstructed_draws
        .into_iter()
        .map(|mut d| d.values.remove("path").expect("path"))
        .collect()
}

fn mean_and_var(values: impl Iterator<Item = f64>) -> (f64, f64) {
    let values: Vec<f64> = values.collect();
    #[allow(clippy::cast_precision_loss)]
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var)
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual}, expected={expected}, tol={tol}"
    );
}

/// `path[t] = (t + 1) z` with one `z ~ normal(0, 1)` per draw, so `Var(path[4]) = 25`.
fn assert_one_shared_step(src: &str) {
    let paths = emitted_paths(src);
    for path in &paths {
        let mut expected = 0.0;
        for (t, &v) in path.iter().enumerate() {
            expected += path[0];
            assert_close(v, expected, 1e-12, &format!("step {t} of {path:?}\n{src}"));
        }
    }
    let (_, var) = mean_and_var(paths.iter().map(|p| p[4]));
    assert_close(var, 25.0, 4.0, "Var(path[4])");
}

#[test]
fn rng_arguments_and_locals_of_a_fn_are_drawn_once_per_call() {
    for src in [
        // The reproducer of #269, and the same with the parameters in the other order.
        "fn walk(z, t0) { scan_all t in T init t0 with |acc| { acc + z } }
model m[seq T]() { mu ~ normal(0, 1)\n emit path = walk(normal_rng(0, 1), 0.0) }",
        "fn walk(t0, z) { scan_all t in T init t0 with |acc| { acc + z } }
model m[seq T]() { mu ~ normal(0, 1)\n emit path = walk(0.0, normal_rng(0, 1)) }",
        // Inside a larger argument, passed on through a second `fn`.
        "fn walk(z) { scan_all t in T init 0.0 with |acc| { acc + z } }
fn outer(u) { walk(u) }
model m[seq T]() { mu ~ normal(0, 1)\n emit path = outer(mu + 2 * normal_rng(0, 0.5)) }",
        // Bound to a local of the callee.
        "fn walk() { z = normal_rng(0, 1)\n scan_all t in T init 0.0 with |acc| { acc + z } }
model m[seq T]() { mu ~ normal(0, 1)\n emit path = walk() }",
    ] {
        assert_one_shared_step(src);
    }
}

#[test]
fn rng_calls_written_inside_a_scan_are_drawn_at_each_step() {
    for src in [
        "model m[seq T]() { mu ~ normal(0, 1)
    emit path = scan_all t in T init 0.0 with |acc| { acc + normal_rng(0, 1) } }",
        // The call is in the callee, or in an argument of it, and the scan is in the caller.
        "fn noise() { normal_rng(0, 1) }
model m[seq T]() { mu ~ normal(0, 1)
    emit path = scan_all t in T init 0.0 with |acc| { acc + noise() } }",
        "fn add(a, z) { a + z }
model m[seq T]() { mu ~ normal(0, 1)
    emit path = scan_all t in T init 0.0 with |acc| { add(acc, normal_rng(0, 1)) } }",
    ] {
        let paths = emitted_paths(src);
        let (_, var) = mean_and_var(paths.iter().map(|p| p[4]));
        assert_close(var, 5.0, 0.8, &format!("Var(path[4])\n{src}"));
    }
}

#[test]
fn nested_scans_redraw_an_argument_at_the_steps_of_the_caller_only() {
    // Each step of `S` adds `5 z_s`: the variance is `25 (s + 1)`. Redrawing at the steps of
    // `T` as well would give `5 (s + 1)`, and one draw for all of `S` would give `25 (s + 1)^2`.
    let paths = emitted_paths(
        "fn walk(z, t0) { scan t in T init t0 with |acc| { acc + z } }
model m[seq S, seq T]() { mu ~ normal(0, 1)
    emit path = scan_all s in S init 0.0 with |a| { walk(normal_rng(0, 1), a) } }",
    );
    let (_, var) = mean_and_var(paths.iter().map(|p| p[2]));
    assert_close(var, 75.0, 12.0, "Var(path[2])");
}

fn fit_model(source: &str, bound: &BoundData, seed: u64) -> NumFit {
    let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 100,
        n_draws: 200,
        seed,
    };
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let hash = plan.model_hash.to_hex();
    let n_certs = plan.eliminations.len();
    let posterior = ReducedPosterior::bind(plan, bound).expect("bind");
    let output = sample_posterior(&posterior, &cfg, &model.name).expect("sample");
    NumFit::from_sample_result(
        &model.name,
        hash,
        format_source(source).expect("format"),
        bound.dim_sizes.clone(),
        String::new(),
        n_certs,
        &cfg,
        &output,
    )
    .expect("NumFit")
}

#[test]
fn autoregressive_custom_priors_match_builtin_ones_in_priorsense() {
    let source = |prior: &str| {
        format!(
            "dist my_normal(m, s) |v| {{
    return -0.5 * ((v - m) / s)^2 - log(s) - 0.5 * log(2.0 * 3.141592653589793)
}}
model ar[seq T](y: real[T]) {{
    mu ~ my_normal(0.0, 2.0)
    plate t in T {{
        x[t] ~ {prior}
    }}
    plate t in T {{
        observe y[t] ~ normal(mu + x[t], 0.5)
    }}
}}
"
        )
    };
    let bound = BoundData::new()
        .with_dim("T", 4)
        .with_reals("y", vec![2.0, 2.4, 3.1, 2.2]);
    let lag = "select(t > 0, x[t - 1], 0.0)";
    let builtin = fit_model(&source(&format!("normal({lag}, 1.0)")), &bound, 2_692);
    let sensitivities = |fit: &NumFit| {
        power_scale_sensitivity(fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
            .expect("priorsense")
            .params
            .into_iter()
            .map(|p| (p.name, p.prior_sensitivity, p.lik_sensitivity))
            .collect::<Vec<_>>()
    };
    let expected = sensitivities(&builtin);
    // The same draws under the custom prior, with the lag in either hyperparameter.
    for prior in [
        format!("my_normal({lag}, 1.0)"),
        format!("my_normal({lag}, 1.0 + 0.0 * {lag})"),
    ] {
        let mut custom = builtin.clone();
        custom.num_source = format_source(&source(&prior)).expect("format");
        assert_eq!(sensitivities(&custom), expected, "{prior}");
    }

    // Without a lag the custom prior is top-level, like its built-in form.
    let mut custom = builtin.clone();
    custom.num_source = format_source(&source("my_normal(0.0, 1.0)")).expect("format");
    let mut plain = builtin;
    plain.num_source = format_source(&source("normal(0.0, 1.0)")).expect("format");
    let (custom, plain) = (sensitivities(&custom), sensitivities(&plain));
    assert_ne!(plain, expected);
    for (c, p) in custom.iter().zip(&plain) {
        assert_close(c.1, p.1, 1e-11, &c.0);
        assert_close(c.2, p.2, 1e-11, &c.0);
    }
}

/// Posterior predictive draws of `observe y[i] ~ {likelihood}` with `mu` fixed at `mu`.
fn predict_at(likelihood: &str, mu: f64) -> Vec<Vec<f64>> {
    let source = format!(
        "model m[N](lo: real[N], y: real[N]) {{
    mu ~ normal(0, 1)
    plate i in N {{
        observe y[i] ~ {likelihood}
    }}
}}
"
    );
    let bound = BoundData::new()
        .with_dim("N", 2)
        .with_reals("lo", vec![0.0, 0.5])
        .with_reals("y", vec![0.7, 0.9]);
    let mut fit = fit_model(&source, &bound, 270);
    for row in &mut fit.draws {
        row.fill(mu);
    }
    let newdata = PredictData::new()
        .with_dim("N", 2)
        .with_reals("lo", vec![0.0, 0.5]);
    posterior_predict(&fit, &newdata, 270)
        .expect("predict")
        .draws
}

#[test]
fn predict_draws_inside_the_truncation_bounds() {
    for likelihood in [
        "normal(mu, 1) | trunc(lo[i], 1)",
        "normal(mu, 1) | trunc(lo[i], 1) | weight(0.5)",
    ] {
        let draws = predict_at(likelihood, 0.0);
        for (i, lo) in [0.0, 0.5].into_iter().enumerate() {
            assert!(
                draws.iter().all(|d| (lo..=1.0).contains(&d[i])),
                "{likelihood}: a draw of y[{i}] is outside [{lo}, 1]"
            );
        }
        // `E[Z | 0 < Z < 1] = (phi(0) - phi(1)) / (Phi(1) - Phi(0))`.
        let (mean, _) = mean_and_var(draws.iter().map(|d| d[0]));
        assert_close(mean, 0.459_862, 0.06, likelihood);
    }
    // Without the modifier the draws leave the bounds.
    let free = predict_at("normal(mu, 1)", 0.0);
    assert!(free.iter().any(|d| d[0] < 0.0) && free.iter().any(|d| d[0] > 1.0));
}

#[test]
fn predict_reaches_a_truncation_region_far_in_the_tail() {
    // `P(Z > 8) = 6e-16`, where rejection would never accept a draw.
    let draws = predict_at("normal(mu, 1) | trunc(lo[i], _)", -8.0);
    assert!(draws.iter().all(|d| d[0] >= 0.0 && d[1] >= 0.5));
    // `E[Z - 8 | Z > 8] = phi(8) / Phi(-8) - 8`.
    let (mean, _) = mean_and_var(draws.iter().map(|d| d[0]));
    assert_close(mean, 0.121_368, 0.025, "mean excess over 8");
}

#[test]
fn predict_rejects_nonfinite_truncation_bounds_immediately() {
    let source = "model m[N](lo: real[N], y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1) | trunc(lo[i], 1)
    }
}
";
    let bound = BoundData::new()
        .with_dim("N", 1)
        .with_reals("lo", vec![0.0])
        .with_reals("y", vec![0.5]);
    let mut fit = fit_model(source, &bound, 270);
    for row in &mut fit.draws {
        row.fill(0.0);
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let newdata = PredictData::new()
            .with_dim("N", 1)
            .with_reals("lo", vec![bad]);
        let err = posterior_predict(&fit, &newdata, 270)
            .expect_err("non-finite lower truncation bound must error instead of hanging");
        assert!(
            err.contains("non-finite lower truncation bound"),
            "lo={bad}: unexpected error: {err}"
        );
    }

    let hi_source = "model m[N](hi: real[N], y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1) | trunc(0, hi[i])
    }
}
";
    let hi_bound = BoundData::new()
        .with_dim("N", 1)
        .with_reals("hi", vec![1.0])
        .with_reals("y", vec![0.5]);
    let mut hi_fit = fit_model(hi_source, &hi_bound, 270);
    for row in &mut hi_fit.draws {
        row.fill(0.0);
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let newdata = PredictData::new()
            .with_dim("N", 1)
            .with_reals("hi", vec![bad]);
        let err = posterior_predict(&hi_fit, &newdata, 270)
            .expect_err("non-finite upper truncation bound must error instead of hanging");
        assert!(
            err.contains("non-finite upper truncation bound"),
            "hi={bad}: unexpected error: {err}"
        );
    }
}

#[test]
fn predict_truncated_log_normal_inverts_overflowing_draws_and_guards_underflow() {
    // `log_normal(1000, 1)` overflows `exp(mu + z)` unconditionally, yet conditioned on
    // `X <= 1` (`Y = ln(X) <= 0`) it has positive probability and finite draws in `(0, 1]`.
    let draws = predict_at("log_normal(mu, 1) | trunc(_, 1)", 1000.0);
    assert!(
        draws
            .iter()
            .all(|d| d.iter().all(|&x| x.is_finite() && x > 0.0 && x <= 1.0)),
        "log_normal(1000, 1) | trunc(_, 1) produced invalid draw"
    );
    // `-ln(X) ~ Exp(1000)` to O(1e-6), so `E[X | X <= 1] ≈ 1000 / 1001 ≈ 0.999001`.
    let (mean, _) = mean_and_var(draws.iter().map(|d| d[0]));
    assert_close(mean, 1000.0 / 1001.0, 5e-4, "E[X | X <= 1]");

    // Symmetric extreme negative `mu = -1000` with `trunc(1, _)` yields finite draws in `[1, inf)`.
    let upper_source = "model m[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ log_normal(mu, 1) | trunc(1, _)
    }
}
";
    let upper_bound = BoundData::new().with_dim("N", 1).with_reals("y", vec![1.5]);
    let mut upper_fit = fit_model(upper_source, &upper_bound, 270);
    for row in &mut upper_fit.draws {
        row.fill(-1000.0);
    }
    let upper_draws = posterior_predict(&upper_fit, &PredictData::new().with_dim("N", 1), 270)
        .expect("predict log_normal(-1000, 1) | trunc(1, _)")
        .draws;
    assert!(
        upper_draws
            .iter()
            .all(|d| d.iter().all(|&x| x.is_finite() && x >= 1.0)),
        "log_normal(-1000, 1) | trunc(1, _) produced invalid draw"
    );

    // Extreme negative `mu = -1000` untruncated or with `trunc(_, 1)` underflows `f64` and must
    // error cleanly rather than returning invalid `0.0` draws on strictly positive support.
    for likelihood in ["log_normal(mu, 1)", "log_normal(mu, 1) | trunc(_, 1)"] {
        let source = format!(
            "model m[N](y: real[N]) {{
    mu ~ normal(0, 1)
    plate i in N {{
        observe y[i] ~ {likelihood}
    }}
}}
"
        );
        let bound = BoundData::new().with_dim("N", 1).with_reals("y", vec![0.5]);
        let mut fit = fit_model(&source, &bound, 270);
        for row in &mut fit.draws {
            row.fill(-1000.0);
        }
        let newdata = PredictData::new().with_dim("N", 1);
        let err = posterior_predict(&fit, &newdata, 270)
            .expect_err("extreme negative mu log_normal must not underflow silently to 0.0");
        assert!(
            err.contains("underflow"),
            "{likelihood}: unexpected error: {err}"
        );
    }
}

#[test]
fn prior_predictive_retries_boundary_underflow_on_vague_gamma_and_beta_priors() {
    let reg = ModuleRegistry::new();
    let empty = DataEnv::new();

    // Vague `gamma(0.001, 0.001)` underflows `sample_gamma` to `0.0` ~50% of the time;
    // `PriorPredictive` must treat that as a rejected attempt and succeed with 0/400 errors.
    let gamma_model = compile_source(
        "model m() { x: positive ~ gamma(0.001, 0.001) }\n",
        &reg,
        None,
    )
    .expect("compile gamma");
    for seed in 0..400_u64 {
        let sample = PriorPredictive
            .sample(&gamma_model, &empty, seed)
            .unwrap_or_else(|e| panic!("gamma(0.001, 0.001) failed on seed {seed}: {e}"));
        let x = sample.params.reals["x"][0];
        assert!(x.is_finite() && x > 0.0, "seed {seed}: invalid draw {x:?}");
    }

    // Vague `beta(0.01, 0.01)` rounds to `0.0`/`1.0` ~36% of the time; `PriorPredictive`
    // must retry cleanly and succeed with 0/400 errors.
    let beta_model = compile_source("model m() { p: unit ~ beta(0.01, 0.01) }\n", &reg, None)
        .expect("compile beta");
    for seed in 0..400_u64 {
        let sample = PriorPredictive
            .sample(&beta_model, &empty, seed)
            .unwrap_or_else(|e| panic!("beta(0.01, 0.01) failed on seed {seed}: {e}"));
        let p = sample.params.reals["p"][0];
        assert!(
            p.is_finite() && p > 0.0 && p < 1.0,
            "seed {seed}: invalid draw {p:?}"
        );
    }

    // Invalid parameters must still fail immediately with an error (not retry silently).
    let bad_model = compile_source("model m() { x: positive ~ gamma(0.0, 1.0) }\n", &reg, None)
        .expect("compile bad gamma");
    let err = PriorPredictive
        .sample(&bad_model, &empty, 1)
        .expect_err("invalid gamma shape 0.0 must return Err");
    assert!(err.contains("shape > 0"), "unexpected error: {err}");

    // When all untruncated prior retries exhaust on numerical overflow/underflow, the error
    // must surface the last numerical error message rather than only a generic bounds message.
    let overflow_model = compile_source(
        "model m() { x: positive ~ log_normal(1000.0, 1.0) }\n",
        &reg,
        None,
    )
    .expect("compile overflow log_normal");
    let err = PriorPredictive
        .sample(&overflow_model, &empty, 1)
        .expect_err("overflowing log_normal(1000, 1) must fail");
    assert!(
        err.contains("drew the value inf"),
        "unexpected error: {err}"
    );

    let underflow_model = compile_source(
        "model m() { x: positive ~ log_normal(-1000.0, 1.0) }\n",
        &reg,
        None,
    )
    .expect("compile underflow log_normal");
    let err = PriorPredictive
        .sample(&underflow_model, &empty, 1)
        .expect_err("underflowing log_normal(-1000, 1) must fail");
    assert!(err.contains("underflow"), "unexpected error: {err}");
}

#[test]
fn observed_predict_and_prior_predictive_redraw_boundary_rounded_draws() {
    let reg = ModuleRegistry::new();

    // 1. `posterior_predict` (`25 obs x 400 draws`, 20 seeds) on `beta(20, 0.2)` and
    //    `gamma(0.01, 1)` must succeed 20/20 times with strictly in-support finite draws.
    for (likelihood, y_init, upper) in [
        ("beta(20.0 + 0.0 * mu, 0.2)", 0.9, Some(1.0)),
        ("gamma(0.01 + 0.0 * mu, 1.0)", 0.5, None),
    ] {
        let src = format!(
            "model m[N](y: real[N]) {{
    mu ~ normal(0, 1)
    plate i in N {{
        observe y[i] ~ {likelihood}
    }}
}}
"
        );
        let bound = BoundData::new()
            .with_dim("N", 2)
            .with_reals("y", vec![y_init; 2]);
        let mut fit = fit_model(&src, &bound, 270);
        for row in &mut fit.draws {
            row.fill(0.0);
        }
        assert_eq!(fit.draws.len(), 400);
        let newdata = PredictData::new().with_dim("N", 25);
        for seed in 0..20_u64 {
            let pred = posterior_predict(&fit, &newdata, seed)
                .unwrap_or_else(|e| panic!("{likelihood} failed on seed {seed}: {e}"));
            assert_eq!(pred.draws.len(), 400);
            for row in &pred.draws {
                assert_eq!(row.len(), 25);
                for &v in row {
                    assert!(
                        v.is_finite() && v > 0.0 && upper.is_none_or(|hi| v < hi),
                        "{likelihood} seed {seed}: invalid draw {v:?}"
                    );
                }
            }
        }
    }

    // 2. `PriorPredictive` with observed `beta(50, 0.05)` and `gamma(0.001, 1)` must succeed
    //    cleanly across 200 seeds with strictly in-support draws.
    let empty = DataEnv::new();
    let obs_beta = compile_source(
        "model m(y: real) {\n    mu ~ normal(0, 1)\n    observe y ~ beta(50.0 + 0.0 * mu, 0.05)\n}\n",
        &reg,
        None,
    )
    .expect("compile obs_beta");
    for seed in 0..200_u64 {
        let s = PriorPredictive
            .sample(&obs_beta, &empty, seed)
            .unwrap_or_else(|e| panic!("observed beta(50, 0.05) failed on seed {seed}: {e}"));
        let y = s.y_sim["y"][0];
        assert!(y.is_finite() && y > 0.0 && y < 1.0, "seed {seed}: {y:?}");
    }

    let obs_gamma = compile_source(
        "model m(y: real) {\n    mu ~ normal(0, 1)\n    observe y ~ gamma(0.001 + 0.0 * mu, 1.0)\n}\n",
        &reg,
        None,
    )
    .expect("compile obs_gamma");
    for seed in 0..200_u64 {
        let s = PriorPredictive
            .sample(&obs_gamma, &empty, seed)
            .unwrap_or_else(|e| panic!("observed gamma(0.001, 1) failed on seed {seed}: {e}"));
        let y = s.y_sim["y"][0];
        assert!(y.is_finite() && y > 0.0, "seed {seed}: {y:?}");
    }
}

#[test]
fn emit_rng_redraws_boundary_rounded_draws_and_rejects_underflow() {
    let reg = ModuleRegistry::new();
    let rng_src = r"
model m() {
    mu ~ normal(0, 1)
    emit b = beta_rng(50.0 + 0.0 * mu, 0.05)
    emit g = gamma_rng(0.001 + 0.0 * mu, 1.0)
}
";
    let rng_model = compile_source(rng_src, &reg, None).expect("compile rng");
    let cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 1,
        n_draws: N_DRAWS,
        seed: 270,
    };
    let mut output = SampleOutput {
        reduced_dim: 1,
        full_dim: 1,
        total_draws: N_DRAWS,
        divergences: 0,
        compile_us: 0,
        sample_ms: 0,
        reconstructed_draws: (0..N_DRAWS)
            .map(|_| Draw {
                values: BTreeMap::from([("mu".to_owned(), vec![0.0])]),
                discrete: BTreeMap::new(),
            })
            .collect(),
        summaries: Vec::new(),
        auxiliary_names: BTreeSet::new(),
    };
    let warnings = attach_emits(&rng_model, &BoundData::new(), &cfg, &mut output)
        .expect("attach_emits boundary redraw");
    assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
    for (i, d) in output.reconstructed_draws.iter().enumerate() {
        let b = d.values["b"][0];
        let g = d.values["g"][0];
        assert!(b.is_finite() && b > 0.0 && b < 1.0, "draw {i}: b={b:?}");
        assert!(g.is_finite() && g > 0.0, "draw {i}: g={g:?}");
    }

    let underflow_rng_src = r"
model m() {
    mu ~ normal(0, 1)
    emit z = log_normal_rng(-1000.0 + 0.0 * mu, 1.0)
}
";
    let underflow_rng_model =
        compile_source(underflow_rng_src, &reg, None).expect("compile underflow rng");
    let mut bad_output = SampleOutput {
        reduced_dim: 1,
        full_dim: 1,
        total_draws: 4,
        divergences: 0,
        compile_us: 0,
        sample_ms: 0,
        reconstructed_draws: (0..4)
            .map(|_| Draw {
                values: BTreeMap::from([("mu".to_owned(), vec![0.0])]),
                discrete: BTreeMap::new(),
            })
            .collect(),
        summaries: Vec::new(),
        auxiliary_names: BTreeSet::new(),
    };
    let bad_cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 1,
        n_draws: 4,
        seed: 270,
    };
    let bad_warnings = attach_emits(
        &underflow_rng_model,
        &BoundData::new(),
        &bad_cfg,
        &mut bad_output,
    )
    .expect("attach_emits returns warnings for failed emit");
    assert!(
        bad_warnings.iter().any(|w| w.contains("underflow")),
        "expected underflow warning for log_normal_rng(-1000, 1), got: {bad_warnings:?}"
    );
}
