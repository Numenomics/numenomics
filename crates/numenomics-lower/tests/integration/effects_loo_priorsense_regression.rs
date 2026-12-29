//! Regression tests for Issue #214 and PR #223 review findings:
//! 1. `Phi` and extended unary `MapOp`s in `PointwiseLogLik` / `loo` / `priorsense` (no panic).
//! 2. `| cens(...)`, `| weight(...)`, `| trunc(...)`, and `| mi(...)` modifiers in
//!    `PointwiseLogLik`, `loo`, and `priorsense` — including excluding `| mi` missing entries
//!    from `n_obs`, SE, Pareto-k, and stacking (for both built-in and custom `dist`).
//! 3. Explicit `PotentialRole`: custom `dist` priors with data hyperparameters
//!    (`theta ~ my_dist(m0, s0)`), hierarchical custom priors (`alpha[g] ~ my_dist(mu, tau)`),
//!    custom `dist` observations (`kumaraswamy_med`), `flat()` prior errors, and fail-closed
//!    rejection of ambiguous data-dependent raw `potential(...)` statements.
//! 4. `ordered_logistic`, `scan_all` (in LOO, priorsense, `predict`/`epred`, and
//!    `PriorPredictive` with non-centered random walk), and GP `LinOp::Sum` (`rbf + diag`).
//! 5. Independent RNG substreams across `scan_all` steps in `emit` `*_rng` calls.
//! 6. Disjoint Pareto-k buckets in `LooResult` (`n_k_good + n_k_ok + n_k_bad + n_k_very_bad == n_obs`).

use numenomics_lower::{
    DEFAULT_POWER_SCALE_ALPHA, NumFit, PointwiseLogLik, PosteriorSbcConfig, PredictData,
    PriorPredictive, SampleConfig, SampleOutput, attach_emits, compute_loo, posterior_epred,
    posterior_predict, power_scale_sensitivity, run_posterior_sbc, sample_posterior,
};
use numenomics_model::{CheckErrorKind, Draw, FactorKind, FactorRole, Model};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use std::collections::{BTreeMap, BTreeSet};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

/// Evaluates observed-only log-density using [`RefInterpreter`] directly on built-in
/// `FactorRole::Observed` distributions (non-circular: only inspects `Dist` role).
fn ref_builtin_observed_log_density(model: &Model, data: &DataEnv, params: &ParamEnv) -> f64 {
    let mut obs_only = model.clone();
    obs_only.factors.retain(|f| {
        matches!(
            f.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            }
        )
    });
    RefInterpreter::new(&obs_only)
        .eval_log_density(data, params)
        .as_finite()
        .expect("RefInterpreter observed log-density")
}

fn fit_model(source: &str, model_name: &str, bound: &BoundData, cfg: &SampleConfig) -> NumFit {
    let model = compile_source(source, &ModuleRegistry::new(), Some(model_name))
        .expect("compile model source");
    let canonical = format_source(source).expect("format model source");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let model_hash = plan.model_hash.to_hex();
    let explain_text = plan.explain(&bound.dim_sizes);
    let n_certs = plan.eliminations.len();
    let posterior = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    let output = sample_posterior(&posterior, cfg, model_name).expect("sample posterior");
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

/// Re-wraps an existing [`NumFit`]'s posterior draws with a different equivalent `.num` source
/// and dimension table so LOO / `priorsense` can be compared draw-for-draw with zero Monte Carlo
/// noise.
fn rebind_fit_source(
    base: &NumFit,
    source: &str,
    model_name: &str,
    dim_sizes: BTreeMap<String, usize>,
) -> NumFit {
    let mut cloned = base.clone();
    model_name.clone_into(&mut cloned.model_name);
    cloned.num_source = format_source(source).expect("format rebind source");
    cloned.dim_sizes = dim_sizes;
    cloned
}

#[test]
fn phi_and_unary_ops_loo_and_priorsense_no_panic_and_exact_parity() {
    let source = r"model phi_panic[Obs](x: real[Obs], k: int[Obs], n: int[Obs]) {
    s: positive ~ exponential(1)
    plate i in Obs {
        observe k[i] ~ binomial(n[i], Phi(x[i] / s))
    }
}
";
    let x = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0];
    let n = vec![10_i64; x.len()];
    let k = vec![6_i64, 7, 8, 9, 9, 10, 10, 10];

    let model = compile_source(source, &ModuleRegistry::new(), Some("phi_panic"))
        .expect("compile phi_panic");
    let ref_data = DataEnv::new()
        .with_dim("Obs", x.len())
        .with_reals("x", x.clone())
        .with_ints("n", n.clone())
        .with_ints("k", k.clone());
    let params = ParamEnv {
        reals: BTreeMap::from([("s".to_owned(), vec![1.7])]),
        discrete: BTreeMap::new(),
    };

    let pw = PointwiseLogLik
        .eval(&model, &ref_data, &params)
        .expect("PointwiseLogLik on Phi");
    assert_eq!(pw.log_lik.len(), x.len());
    let expected = ref_builtin_observed_log_density(&model, &ref_data, &params);
    assert_close(pw.total, expected, 1e-12, "Phi PointwiseLogLik vs Ref");

    let bound = BoundData::new()
        .with_dim("Obs", x.len())
        .with_reals("x", x)
        .with_ints("n", n)
        .with_ints("k", k);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        seed: 101,
    };
    let fit = fit_model(source, "phi_panic", &bound, &cfg);

    let loo = compute_loo(&fit, &bound).expect("LOO on Phi model");
    assert_eq!(loo.n_obs, 8);
    assert!(loo.elpd_loo.is_finite());

    let sens = power_scale_sensitivity(&fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("priorsense on Phi model");
    assert_eq!(sens.params.len(), 1);
    assert!(sens.params[0].lik_sensitivity > 0.0);

    // Exercise additional extended unary MapOps to verify zero arity panics.
    let extended = r"model extended_ops[Obs](x: real[Obs], y: real[Obs]) {
    a: positive ~ exponential(1)
    plate i in Obs {
        mu = expm1(0.1 * x[i]) + atan(x[i]) + lgamma(a + 1.0) + Phi_approx(x[i])
            + log1p_exp(x[i]) + cloglog_inv(0.1 * x[i]) + cauchit_inv(x[i])
        observe y[i] ~ normal(mu, a)
    }
}
";
    let ext_model = compile_source(extended, &ModuleRegistry::new(), Some("extended_ops"))
        .expect("compile extended_ops");
    let ext_data = DataEnv::new()
        .with_dim("Obs", 3)
        .with_reals("x", vec![-0.5, 0.2, 1.1])
        .with_reals("y", vec![1.0, 2.0, 3.0]);
    let ext_params = ParamEnv {
        reals: BTreeMap::from([("a".to_owned(), vec![1.3])]),
        discrete: BTreeMap::new(),
    };
    let ext_pw = PointwiseLogLik
        .eval(&ext_model, &ext_data, &ext_params)
        .expect("PointwiseLogLik on extended ops");
    let ext_expected = ref_builtin_observed_log_density(&ext_model, &ext_data, &ext_params);
    assert_close(
        ext_pw.total,
        ext_expected,
        1e-12,
        "extended ops PointwiseLogLik vs Ref",
    );
}

#[test]
fn cens_modifier_exact_parity_in_pointwise_and_loo() {
    let surv_src = r"model surv[Uncens, Cens](y: real[Uncens], t_c: real[Cens]) {
    rate: positive ~ gamma(2, 2)
    plate i in Uncens {
        observe y[i] ~ exponential(rate)
    }
    plate j in Cens {
        observe t_c[j] ~ exponential(rate) | cens(t_c[j], _)
    }
}
";
    let y_uncens = vec![0.4, 0.9, 1.2, 1.8, 2.1, 2.5];
    let t_cens = vec![1.5, 2.0, 3.0, 3.5];

    let surv_model =
        compile_source(surv_src, &ModuleRegistry::new(), Some("surv")).expect("compile surv");
    let surv_ref = DataEnv::new()
        .with_dim("Uncens", y_uncens.len())
        .with_dim("Cens", t_cens.len())
        .with_reals("y", y_uncens.clone())
        .with_reals("t_c", t_cens.clone());
    let rate_params = ParamEnv {
        reals: BTreeMap::from([("rate".to_owned(), vec![0.4])]),
        discrete: BTreeMap::new(),
    };
    let surv_pw = PointwiseLogLik
        .eval(&surv_model, &surv_ref, &rate_params)
        .expect("surv PointwiseLogLik");
    assert_eq!(surv_pw.log_lik.len(), y_uncens.len() + t_cens.len());
    let surv_expected = ref_builtin_observed_log_density(&surv_model, &surv_ref, &rate_params);
    assert_close(surv_pw.total, surv_expected, 1e-12, "cens PointwiseLogLik");

    // Verify censored terms equal exact survival log S(t) = -rate * t (not uncensored log(rate) - rate * t).
    for (idx, &tc) in t_cens.iter().enumerate() {
        let got = surv_pw.log_lik[y_uncens.len() + idx];
        assert_close(got, -0.4 * tc, 1e-12, "exact right-censored exponential");
    }

    let surv_bound = BoundData::new()
        .with_dim("Uncens", y_uncens.len())
        .with_dim("Cens", t_cens.len())
        .with_reals("y", y_uncens)
        .with_reals("t_c", t_cens);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 60,
        seed: 202,
    };
    let surv_fit = fit_model(surv_src, "surv", &surv_bound, &cfg);
    let surv_loo = compute_loo(&surv_fit, &surv_bound).expect("surv LOO");
    assert_eq!(surv_loo.n_obs, 10);
    assert!(surv_loo.elpd_loo.is_finite());
}

#[test]
fn weight_modifier_scales_pointwise_loo_and_priorsense() {
    let weight_src = r"model weighted[Obs](y: real[Obs], w: real) {
    rate: positive ~ gamma(2, 2)
    plate i in Obs {
        observe y[i] ~ exponential(rate) | weight(w)
    }
}
";
    let y_obs = vec![0.4, 0.9, 1.2, 1.8, 2.1, 2.5];
    let rate_params = ParamEnv {
        reals: BTreeMap::from([("rate".to_owned(), vec![0.4])]),
        discrete: BTreeMap::new(),
    };
    let w_model = compile_source(weight_src, &ModuleRegistry::new(), Some("weighted"))
        .expect("compile weighted");
    let w1_ref = DataEnv::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs.clone())
        .with_reals("w", vec![1.0]);
    let w2_ref = DataEnv::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs.clone())
        .with_reals("w", vec![2.0]);
    let w0_ref = DataEnv::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs.clone())
        .with_reals("w", vec![0.0]);

    let pw1 = PointwiseLogLik
        .eval(&w_model, &w1_ref, &rate_params)
        .expect("w=1 PointwiseLogLik");
    let pw2 = PointwiseLogLik
        .eval(&w_model, &w2_ref, &rate_params)
        .expect("w=2 PointwiseLogLik");
    let pw0 = PointwiseLogLik
        .eval(&w_model, &w0_ref, &rate_params)
        .expect("w=0 PointwiseLogLik");
    assert_close(
        pw2.total,
        2.0 * pw1.total,
        1e-12,
        "weight(2) == 2*weight(1)",
    );
    assert_close(pw0.total, 0.0, 1e-12, "weight(0) == 0");
    assert_close(
        pw2.total,
        ref_builtin_observed_log_density(&w_model, &w2_ref, &rate_params),
        1e-12,
        "weight(2) vs Ref",
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 60,
        seed: 202,
    };
    let w1_bound = BoundData::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs.clone())
        .with_reals("w", vec![1.0]);
    let w2_bound = BoundData::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs)
        .with_reals("w", vec![2.0]);
    let w1_fit = fit_model(weight_src, "weighted", &w1_bound, &cfg);
    let w2_fit = fit_model(weight_src, "weighted", &w2_bound, &cfg);
    let loo_w1 = compute_loo(&w1_fit, &w1_bound).expect("LOO w=1");
    let loo_w2 = compute_loo(&w2_fit, &w2_bound).expect("LOO w=2");
    assert!(
        (loo_w2.elpd_loo - 2.0 * loo_w1.elpd_loo).abs() < 1.5,
        "expected weight(2) elpd_loo (~{:.2}) to scale ~2x weight(1) ({:.2})",
        loo_w2.elpd_loo,
        loo_w1.elpd_loo
    );
    let sens_w2 = power_scale_sensitivity(&w2_fit, &w2_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("priorsense w=2");
    assert!(
        sens_w2.params[0].lik_sensitivity > 0.05,
        "expected rate to show likelihood sensitivity, got {:?}",
        sens_w2.params[0]
    );
}

#[test]
fn trunc_and_mi_modifiers_exclude_missing_obs_in_loo_and_priorsense() {
    // 1. Truncation `| trunc(0.0, 5.0)`: exact parity + out-of-bounds error.
    let trunc_src = r"model trunc_m[Obs](y: real[Obs]) {
    mu ~ normal(2, 2)
    sigma: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma) | trunc(0.0, 5.0)
    }
}
";
    let trunc_model = compile_source(trunc_src, &ModuleRegistry::new(), Some("trunc_m"))
        .expect("compile trunc_m");
    let trunc_data = DataEnv::new()
        .with_dim("Obs", 4)
        .with_reals("y", vec![0.5, 1.5, 2.5, 4.2]);
    let trunc_params = ParamEnv {
        reals: BTreeMap::from([
            ("mu".to_owned(), vec![2.0]),
            ("sigma".to_owned(), vec![1.2]),
        ]),
        discrete: BTreeMap::new(),
    };
    let trunc_pw = PointwiseLogLik
        .eval(&trunc_model, &trunc_data, &trunc_params)
        .expect("trunc PointwiseLogLik");
    let trunc_expected = ref_builtin_observed_log_density(&trunc_model, &trunc_data, &trunc_params);
    assert_close(trunc_pw.total, trunc_expected, 1e-12, "trunc vs Ref");

    let bad_trunc_data = DataEnv::new().with_dim("Obs", 1).with_reals("y", vec![6.0]);
    PointwiseLogLik
        .eval(&trunc_model, &bad_trunc_data, &trunc_params)
        .expect_err("observation outside trunc bounds must fail");

    // 2. P0-2: 8 observed + 8 missing entries via `| mi(miss[i])` must yield EXACT same
    //    `n_obs=8`, `elpd_loo`, `se_elpd_loo`, and Pareto-k counts as the 8-obs observed-only
    //    model — for BOTH built-in `normal` and custom `dist`!
    let obs_only_src = r"model obs_only[Obs](y: real[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
    let mi_builtin_src = r"model mi_builtin[Obs](y: real[Obs], miss: bool[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.0) | mi(miss[i])
    }
}
";
    let mi_custom_src = r"dist my_normal(mu: real, sigma: real) |y| {
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model mi_custom[Obs](y: real[Obs], miss: bool[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ my_normal(mu, 1.0) | mi(miss[i])
    }
}
";

    let y_obs = vec![-1.2, -0.5, 0.1, 0.4, 0.8, 1.1, 1.5, 2.0];
    let mut y_padded = y_obs.clone();
    y_padded.extend(vec![f64::NAN; 8]);
    let mut miss_flags = vec![0_i64; 8];
    miss_flags.extend(vec![1_i64; 8]);

    let obs_bound = BoundData::new()
        .with_dim("Obs", y_obs.len())
        .with_reals("y", y_obs);
    let mi_bound = BoundData::new()
        .with_dim("Obs", y_padded.len())
        .with_reals("y", y_padded)
        .with_ints("miss", miss_flags);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 80,
        seed: 250,
    };
    let base_fit = fit_model(obs_only_src, "obs_only", &obs_bound, &cfg);
    let loo_obs = compute_loo(&base_fit, &obs_bound).expect("obs-only LOO");
    let sens_obs = power_scale_sensitivity(&base_fit, &obs_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("obs-only priorsense");

    for (label, src) in [("mi_builtin", mi_builtin_src), ("mi_custom", mi_custom_src)] {
        let mi_fit = rebind_fit_source(&base_fit, src, label, BTreeMap::from([("Obs".into(), 16)]));
        let loo_mi = compute_loo(&mi_fit, &mi_bound).expect(label);
        assert_eq!(loo_mi.n_obs, 8, "{label} must exclude 8 missing entries");
        assert_close(loo_mi.elpd_loo, loo_obs.elpd_loo, 1e-11, label);
        assert_close(loo_mi.se_elpd_loo, loo_obs.se_elpd_loo, 1e-11, label);
        assert_eq!(loo_mi.n_k_good, loo_obs.n_k_good, "{label} n_k_good");
        assert_eq!(loo_mi.n_k_ok, loo_obs.n_k_ok, "{label} n_k_ok");
        assert_eq!(loo_mi.n_k_bad, loo_obs.n_k_bad, "{label} n_k_bad");
        assert_eq!(
            loo_mi.n_k_very_bad, loo_obs.n_k_very_bad,
            "{label} n_k_very_bad"
        );
        let sens_mi =
            power_scale_sensitivity(&mi_fit, &mi_bound, DEFAULT_POWER_SCALE_ALPHA).expect(label);
        assert_close(
            sens_mi.params[0].lik_sensitivity,
            sens_obs.params[0].lik_sensitivity,
            1e-11,
            label,
        );
    }
}

#[test]
fn custom_dist_priors_match_builtin_and_raw_data_potential_fails_closed() {
    // P0-1a: Custom `dist` prior with data hyperparameters `theta ~ my_normal(m0, s0)`
    // must produce identical `n_obs`, `elpd_loo`, `se_elpd_loo`, and `priorsense` prior/lik
    // sensitivities to built-in `theta ~ normal(m0, s0)`!
    let builtin_src = r"model builtin_prior[Obs](m0: real, s0: real, y: real[Obs]) {
    theta ~ normal(m0, s0)
    plate i in Obs {
        observe y[i] ~ normal(theta, 1.0)
    }
}
";
    let custom_prior_src = r"dist my_normal(mu: real, sigma: real) |x| {
    return -0.5 * ((x - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model custom_prior[Obs](m0: real, s0: real, y: real[Obs]) {
    theta ~ my_normal(m0, s0)
    plate i in Obs {
        observe y[i] ~ normal(theta, 1.0)
    }
}
";
    let y = vec![-0.4, 0.2, 0.5, 0.7, 1.1, 1.5];
    let bound = BoundData::new()
        .with_dim("Obs", y.len())
        .with_reals("m0", vec![5.0])
        .with_reals("s0", vec![0.5])
        .with_reals("y", y);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 80,
        seed: 310,
    };
    let builtin_fit = fit_model(builtin_src, "builtin_prior", &bound, &cfg);
    let custom_fit = rebind_fit_source(
        &builtin_fit,
        custom_prior_src,
        "custom_prior",
        bound.dim_sizes.clone(),
    );

    let loo_builtin = compute_loo(&builtin_fit, &bound).expect("builtin LOO");
    let loo_custom = compute_loo(&custom_fit, &bound).expect("custom prior LOO");
    assert_eq!(loo_custom.n_obs, 6);
    assert_eq!(loo_custom.n_obs, loo_builtin.n_obs);
    assert_close(
        loo_custom.elpd_loo,
        loo_builtin.elpd_loo,
        1e-11,
        "custom data-hyperparam prior elpd_loo vs builtin",
    );
    assert_close(
        loo_custom.se_elpd_loo,
        loo_builtin.se_elpd_loo,
        1e-11,
        "custom data-hyperparam prior se_elpd_loo vs builtin",
    );

    let sens_builtin = power_scale_sensitivity(&builtin_fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("builtin priorsense");
    let sens_custom = power_scale_sensitivity(&custom_fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("custom prior priorsense");
    assert_close(
        sens_custom.params[0].prior_sensitivity,
        sens_builtin.params[0].prior_sensitivity,
        1e-11,
        "custom data-hyperparam prior_sensitivity vs builtin",
    );
    assert_close(
        sens_custom.params[0].lik_sensitivity,
        sens_builtin.params[0].lik_sensitivity,
        1e-11,
        "custom data-hyperparam lik_sensitivity vs builtin",
    );

    // P0-1c: Raw `potential(...)` touching data is ambiguous and must fail closed.
    let raw_data_pot_src = r"model raw_pot[Obs](m0: real, s0: real, y: real[Obs]) {
    theta ~ flat()
    potential(theta) += -0.5 * ((theta - m0) / s0)^2
    plate i in Obs {
        observe y[i] ~ normal(theta, 1.0)
    }
}
";
    let raw_fit = rebind_fit_source(
        &builtin_fit,
        raw_data_pot_src,
        "raw_pot",
        bound.dim_sizes.clone(),
    );
    let raw_err =
        compute_loo(&raw_fit, &bound).expect_err("raw data-dependent potential must fail closed");
    assert!(raw_err.contains("raw `potential`"), "{raw_err}");
    let raw_sens_err = power_scale_sensitivity(&raw_fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect_err("raw data-dependent potential must fail closed in priorsense");
    assert!(raw_sens_err.contains("raw `potential`"), "{raw_sens_err}");
}

#[test]
fn prior_only_custom_dist_with_data_hyperparams_cannot_bypass_zero_likelihood_guard() {
    // P0-1b: Prior-only model with data-dependent custom prior must NOT bypass the
    // zero-likelihood guard in `compute_loo` or `power_scale_sensitivity`.
    let prior_only_custom_src = r"dist my_normal(mu: real, sigma: real) |x| {
    return -0.5 * ((x - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model prior_only_custom(m0: real, s0: real) {
    theta ~ my_normal(m0, s0)
}
";
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        seed: 311,
    };
    let prior_only_bound = BoundData::new()
        .with_reals("m0", vec![0.0])
        .with_reals("s0", vec![1.0]);
    let prior_only_fit = fit_model(
        prior_only_custom_src,
        "prior_only_custom",
        &prior_only_bound,
        &cfg,
    );
    let loo_err = compute_loo(&prior_only_fit, &prior_only_bound)
        .expect_err("prior-only custom prior must fail LOO");
    assert!(loo_err.contains("zero observed likelihood"), "{loo_err}");
    let sens_err = power_scale_sensitivity(
        &prior_only_fit,
        &prior_only_bound,
        DEFAULT_POWER_SCALE_ALPHA,
    )
    .expect_err("prior-only custom prior must fail priorsense");
    assert!(sens_err.contains("zero observed likelihood"), "{sens_err}");
}

#[test]
fn hierarchical_custom_prior_is_not_treated_as_top_level_in_priorsense() {
    // P0-1d (P1): Hierarchical custom prior `alpha[g] ~ my_normal(mu, tau)` must NOT be
    // treated as a top-level prior in `priorsense`; it must match built-in `normal(mu, tau)`.
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 80,
        seed: 310,
    };
    let hier_builtin_src = r"model hier_builtin[Group, Obs](g: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ exponential(1)
    plate j in Group {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], 1.0)
    }
}
";
    let hier_custom_src = r"dist my_normal(m: real, s: real) |x| {
    return -0.5 * ((x - m) / s)^2 - log(s) - 0.5 * log(2.0 * 3.141592653589793)
}

model hier_custom[Group, Obs](g: index[Group][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ exponential(1)
    plate j in Group {
        alpha[j] ~ my_normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], 1.0)
    }
}
";
    let hier_bound = BoundData::new()
        .with_dim("Group", 3)
        .with_dim("Obs", 6)
        .with_indices("g", &[0, 0, 1, 1, 2, 2])
        .with_reals("y", vec![-1.0, -0.8, 0.2, 0.3, 1.4, 1.6]);
    let hier_builtin_fit = fit_model(hier_builtin_src, "hier_builtin", &hier_bound, &cfg);
    let hier_custom_fit = rebind_fit_source(
        &hier_builtin_fit,
        hier_custom_src,
        "hier_custom",
        hier_bound.dim_sizes.clone(),
    );
    let hier_sens_b =
        power_scale_sensitivity(&hier_builtin_fit, &hier_bound, DEFAULT_POWER_SCALE_ALPHA)
            .expect("hier builtin priorsense");
    let hier_sens_c =
        power_scale_sensitivity(&hier_custom_fit, &hier_bound, DEFAULT_POWER_SCALE_ALPHA)
            .expect("hier custom priorsense");
    for (pb, pc) in hier_sens_b.params.iter().zip(&hier_sens_c.params) {
        assert_eq!(pb.name, pc.name);
        assert_close(
            pc.prior_sensitivity,
            pb.prior_sensitivity,
            1e-11,
            &format!("hierarchical custom prior_sensitivity for {}", pb.name),
        );
        assert_close(
            pc.lik_sensitivity,
            pb.lik_sensitivity,
            1e-11,
            &format!("hierarchical custom lik_sensitivity for {}", pb.name),
        );
    }
}

#[test]
fn custom_dist_kumaraswamy_med_and_flat_prior_errors() {
    let source = r"dist kumaraswamy_med(mu: real, p: real) |y| {
    b = log(0.5) / log1p(-(mu ^ p))
    return log(p) + log(b) + (p - 1.0) * log(y) + (b - 1.0) * log1p(-(y ^ p))
}

model kum_med[Obs](y: real[Obs]) {
    mu: unit ~ beta(2, 2)
    p: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ kumaraswamy_med(mu, p)
    }
}
";
    let y = vec![0.18, 0.31, 0.42, 0.48, 0.55, 0.61, 0.69, 0.77];
    let model =
        compile_source(source, &ModuleRegistry::new(), Some("kum_med")).expect("compile kum_med");
    let ref_data = DataEnv::new()
        .with_dim("Obs", y.len())
        .with_reals("y", y.clone());
    let (mu, p) = (0.5_f64, 2.0_f64);
    let params = ParamEnv {
        reals: BTreeMap::from([("mu".to_owned(), vec![mu]), ("p".to_owned(), vec![p])]),
        discrete: BTreeMap::new(),
    };

    // Independent analytical oracle for median-parameterized Kumaraswamy log-pdf.
    let b = 0.5_f64.ln() / (-(mu.powf(p))).ln_1p();
    let expected: f64 = y
        .iter()
        .map(|&yi| p.ln() + b.ln() + (p - 1.0) * yi.ln() + (b - 1.0) * (-(yi.powf(p))).ln_1p())
        .sum();

    let pw = PointwiseLogLik
        .eval(&model, &ref_data, &params)
        .expect("custom dist PointwiseLogLik");
    assert_eq!(pw.log_lik.len(), y.len());
    assert_close(
        pw.total,
        expected,
        1e-12,
        "kumaraswamy_med vs exact formula",
    );

    // PriorPredictive must refuse custom dist / potential instead of returning empty `y_sim: {}`.
    let prior_pred_err = PriorPredictive
        .sample(&model, &DataEnv::new().with_dim("Obs", y.len()), 7)
        .expect_err("PriorPredictive must error on custom dist potential");
    assert!(prior_pred_err.contains("potential"), "{prior_pred_err}");

    // P1 nit: `flat()` prior must produce a clear `flat()`-specific error message.
    let flat_model = compile_source(
        r"model flat_m[Obs](y: real[Obs]) {
    mu ~ flat()
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
",
        &ModuleRegistry::new(),
        Some("flat_m"),
    )
    .expect("compile flat_m");
    let flat_err = PriorPredictive
        .sample(&flat_model, &DataEnv::new().with_dim("Obs", 2), 7)
        .expect_err("PriorPredictive must refuse flat() prior");
    assert!(flat_err.contains("flat()"), "{flat_err}");

    let bound = BoundData::new().with_dim("Obs", y.len()).with_reals("y", y);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 60,
        n_draws: 60,
        seed: 303,
    };
    let fit = fit_model(source, "kum_med", &bound, &cfg);

    let loo = compute_loo(&fit, &bound).expect("LOO on custom dist");
    assert_eq!(loo.n_obs, 8);
    assert!(loo.elpd_loo.is_finite());

    let sens = power_scale_sensitivity(&fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("priorsense on custom dist");
    assert!(
        sens.params.iter().any(|param| param.lik_sensitivity > 0.05),
        "custom dist priorsense must report non-zero likelihood sensitivity, got {:?}",
        sens.params
    );

    // Prior-only model (zero observed likelihood terms) must error in priorsense, never exit Ok with lik=0.
    let prior_only_src = r"model prior_only() {
    mu ~ normal(0, 1)
}
";
    let empty_bound = BoundData::new();
    let prior_fit = fit_model(prior_only_src, "prior_only", &empty_bound, &cfg);
    let sens_err = power_scale_sensitivity(&prior_fit, &empty_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect_err("priorsense must fail on zero observed likelihood terms");
    assert!(sens_err.contains("zero observed likelihood"), "{sens_err}");
}

#[test]
fn ordered_logistic_works_in_pointwise_loo_and_priorsense() {
    let ord_src = r"model ordinal[Obs, Cut](x: real[Obs], y: int[Obs]) {
    beta ~ normal(0, 2)
    c: ordered[Cut] ~ normal(0, 2)
    plate i in Obs {
        observe y[i] ~ ordered_logistic(beta * x[i], c)
    }
}
";
    let ord_x = vec![-1.5, -1.0, -0.4, 0.0, 0.5, 1.0, 1.6, 2.0];
    let ord_y = vec![0_i64, 0, 1, 1, 2, 2, 3, 3];
    let ord_model =
        compile_source(ord_src, &ModuleRegistry::new(), Some("ordinal")).expect("compile ordinal");
    let ord_ref = DataEnv::new()
        .with_dim("Obs", ord_x.len())
        .with_dim("Cut", 3)
        .with_reals("x", ord_x.clone())
        .with_ints("y", ord_y.clone());
    let ord_params = ParamEnv {
        reals: BTreeMap::from([
            ("beta".to_owned(), vec![1.2]),
            ("c".to_owned(), vec![-1.0, 0.0, 1.2]),
        ]),
        discrete: BTreeMap::new(),
    };
    let ord_ll = PointwiseLogLik
        .eval(&ord_model, &ord_ref, &ord_params)
        .expect("ordered_logistic PointwiseLogLik");
    assert_eq!(ord_ll.log_lik.len(), ord_x.len());
    assert_close(
        ord_ll.total,
        ref_builtin_observed_log_density(&ord_model, &ord_ref, &ord_params),
        1e-12,
        "ordered_logistic vs Ref",
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        seed: 404,
    };
    let ord_bound = BoundData::new()
        .with_dim("Obs", ord_x.len())
        .with_dim("Cut", 3)
        .with_reals("x", ord_x)
        .with_ints("y", ord_y);
    let ord_fit = fit_model(ord_src, "ordinal", &ord_bound, &cfg);
    let ord_loo = compute_loo(&ord_fit, &ord_bound).expect("ordered_logistic LOO");
    assert_eq!(ord_loo.n_obs, 8);
    assert!(ord_loo.elpd_loo.is_finite());
    let ord_sens = power_scale_sensitivity(&ord_fit, &ord_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("ordered_logistic priorsense");
    assert!(ord_sens.params.iter().any(|p| p.lik_sensitivity > 0.0));
}

#[test]
fn scan_all_works_in_pointwise_loo_priorsense_predict_and_prior_predictive() {
    let mono_src = r"model monotonic[Obs, seq K](mo_x: int[Obs], y: real[Obs]) {
    alpha ~ normal(0, 5)
    beta ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    zeta: simplex[K] ~ dirichlet(ones(K))
    cum_zeta = scan_all k in K init 0.0 with |acc| {
        acc + zeta[k]
    }
    plate i in Obs {
        eff = select(mo_x[i] == 0, 0.0, cum_zeta[mo_x[i] - 1])
        observe y[i] ~ normal(alpha + beta * eff, sigma)
    }
}
";
    let mo_x = vec![0_i64, 1, 2, 3, 0, 1, 2, 3];
    let mo_y = vec![1.0, 1.5, 2.4, 3.1, 0.9, 1.6, 2.3, 3.2];
    let mono_model = compile_source(mono_src, &ModuleRegistry::new(), Some("monotonic"))
        .expect("compile monotonic");
    let mono_ref = DataEnv::new()
        .with_dim("Obs", mo_x.len())
        .with_dim("K", 3)
        .with_ints("mo_x", mo_x.clone())
        .with_reals("y", mo_y.clone());
    let mono_params = ParamEnv {
        reals: BTreeMap::from([
            ("alpha".to_owned(), vec![1.0]),
            ("beta".to_owned(), vec![2.0]),
            ("sigma".to_owned(), vec![0.3]),
            ("zeta".to_owned(), vec![0.25, 0.35, 0.40]),
        ]),
        discrete: BTreeMap::new(),
    };
    let mono_ll = PointwiseLogLik
        .eval(&mono_model, &mono_ref, &mono_params)
        .expect("scan_all PointwiseLogLik");
    assert_eq!(mono_ll.log_lik.len(), mo_x.len());
    assert_close(
        mono_ll.total,
        ref_builtin_observed_log_density(&mono_model, &mono_ref, &mono_params),
        1e-12,
        "scan_all vs Ref",
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        seed: 404,
    };
    let mono_bound = BoundData::new()
        .with_dim("Obs", mo_x.len())
        .with_dim("K", 3)
        .with_ints("mo_x", mo_x)
        .with_reals("y", mo_y);
    let mono_fit = fit_model(mono_src, "monotonic", &mono_bound, &cfg);
    let mono_loo = compute_loo(&mono_fit, &mono_bound).expect("scan_all LOO");
    assert_eq!(mono_loo.n_obs, 8);
    assert!(mono_loo.elpd_loo.is_finite());
    let mono_sens = power_scale_sensitivity(&mono_fit, &mono_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("scan_all priorsense");
    assert!(mono_sens.params.iter().any(|p| p.lik_sensitivity > 0.0));

    let newdata = PredictData::new()
        .with_dim("Obs", 4)
        .with_ints("mo_x", vec![0, 1, 2, 3]);
    let pred = posterior_predict(&mono_fit, &newdata, 11).expect("scan_all posterior_predict");
    assert_eq!(pred.n_obs, 4);
    let epred = posterior_epred(&mono_fit, &newdata, 11).expect("scan_all posterior_epred");
    assert_eq!(epred.n_obs, 4);
    assert!(epred.summaries.iter().all(|s| s.mean.is_finite()));

    // P0-5: Non-centered random walk with `scan_all` in `PriorPredictive` must NOT corrupt
    // `plate_indices[Time]` when `try_eval_deterministics` fails before `eps` is fully drawn!
    let rw_nc_src = r"model rw_nc[seq Time](y: real[Time]) {
    plate t in Time {
        eps[t] ~ normal(0, 1)
    }
    path = scan_all t in Time init 0.0 with |acc| {
        acc + eps[t]
    }
    plate t in Time {
        observe y[t] ~ normal(path[t], 0.001)
    }
}
";
    let rw_model =
        compile_source(rw_nc_src, &ModuleRegistry::new(), Some("rw_nc")).expect("compile rw_nc");
    let rw_data = DataEnv::new().with_dim("Time", 6);
    let pp = PriorPredictive
        .sample(&rw_model, &rw_data, 777)
        .expect("PriorPredictive on non-centered random walk scan_all");
    let eps = &pp.params.reals["eps"];
    let y_sim = &pp.y_sim["y"];
    assert_eq!(eps.len(), 6);
    assert_eq!(y_sim.len(), 6);
    let mut cum = 0.0;
    for (t, (&e, &yt)) in eps.iter().zip(y_sim).enumerate() {
        cum += e;
        assert!(
            (yt - cum).abs() < 0.02,
            "step {t}: y_sim={yt} did not track cumsum(eps)={cum}"
        );
    }
}

#[test]
fn emit_rng_inside_scan_all_draws_independent_steps() {
    // P0-4: `normal_rng(0, 1)` inside `scan_all` must draw an independent variate at every
    // step (NOT repeat the identical draw, which gave Var(path[4]) ≈ 25 instead of 5).
    let src = r"model rw_emit[seq Time]() {
    mu ~ normal(0, 1)
    emit path = scan_all t in Time init 0.0 with |acc| {
        acc + normal_rng(0.0, 1.0)
    }
}
";
    let model =
        compile_source(src, &ModuleRegistry::new(), Some("rw_emit")).expect("compile rw_emit");
    let n_draws = 600;
    let bound = BoundData::new().with_dim("Time", 5);
    let cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 1,
        n_draws,
        seed: 909,
    };
    let mut output = SampleOutput {
        reduced_dim: 1,
        full_dim: 1,
        total_draws: n_draws,
        divergences: 0,
        compile_us: 0,
        sample_ms: 0,
        reconstructed_draws: (0..n_draws)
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

    let mut final_vals = Vec::with_capacity(n_draws);
    for draw in &output.reconstructed_draws {
        let path = &draw.values["path"];
        assert_eq!(path.len(), 5);
        // Increments across adjacent steps must not be identical.
        let step0 = path[0];
        let step1 = path[1] - path[0];
        let step2 = path[2] - path[1];
        assert!(
            (step0 - step1).abs() > 1e-12 || (step1 - step2).abs() > 1e-12,
            "scan_all repeated the same RNG draw across steps: {path:?}"
        );
        final_vals.push(path[4]);
    }
    #[allow(clippy::cast_precision_loss)]
    let n_f = final_vals.len() as f64;
    let mean = final_vals.iter().sum::<f64>() / n_f;
    let var = final_vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
    assert!(mean.abs() < 0.35, "expected mean near 0, got {mean}");
    // True variance of sum of 5 i.i.d. N(0,1) is 5.0 (buggy repeated draw gives 25.0).
    assert!(
        (3.2..=7.2).contains(&var),
        "expected Var(path[4]) near 5.0 (independent steps), got {var}"
    );
}

#[test]
fn gp_linop_sum_works_in_pointwise_loo_and_priorsense() {
    let gp_src = r"model gp_moto[Obs](x: real[Obs], y: real[Obs]) {
    alpha: positive ~ normal(0, 2)
    rho: positive ~ inv_gamma(5, 5)
    sigma: positive ~ normal(0, 1)
    cov = rbf(x, alpha, rho) + diag(sigma ^ 2 + 1e-6, Obs)
    observe y ~ mv_normal(zeros(Obs), cov)
}
";
    let gp_x = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
    let gp_y = vec![-0.8, 0.3, 1.1, 0.4, -0.7];
    let gp_model =
        compile_source(gp_src, &ModuleRegistry::new(), Some("gp_moto")).expect("compile gp_moto");
    let gp_ref = DataEnv::new()
        .with_dim("Obs", gp_x.len())
        .with_reals("x", gp_x.clone())
        .with_reals("y", gp_y.clone());
    let gp_params = ParamEnv {
        reals: BTreeMap::from([
            ("alpha".to_owned(), vec![1.0]),
            ("rho".to_owned(), vec![1.2]),
            ("sigma".to_owned(), vec![0.4]),
        ]),
        discrete: BTreeMap::new(),
    };
    let gp_ll = PointwiseLogLik
        .eval(&gp_model, &gp_ref, &gp_params)
        .expect("GP LinOp::Sum PointwiseLogLik");
    assert_eq!(gp_ll.log_lik.len(), 1);
    assert_close(
        gp_ll.total,
        ref_builtin_observed_log_density(&gp_model, &gp_ref, &gp_params),
        1e-12,
        "GP LinOp::Sum vs Ref",
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 50,
        seed: 404,
    };
    let gp_bound = BoundData::new()
        .with_dim("Obs", gp_x.len())
        .with_reals("x", gp_x)
        .with_reals("y", gp_y);
    let gp_fit = fit_model(gp_src, "gp_moto", &gp_bound, &cfg);
    let gp_loo = compute_loo(&gp_fit, &gp_bound).expect("GP LinOp::Sum LOO");
    assert_eq!(gp_loo.n_obs, 1);
    assert!(gp_loo.elpd_loo.is_finite());
    let gp_sens = power_scale_sensitivity(&gp_fit, &gp_bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("GP LinOp::Sum priorsense");
    assert!(gp_sens.params.iter().any(|p| p.lik_sensitivity > 0.0));
}

#[test]
fn loo_pareto_k_buckets_are_disjoint_and_sum_to_n_obs() {
    let source = r"model outlier_m[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
}
";
    // Include one extreme outlier so at least one observation has Pareto k > 1.0.
    let mut y = vec![0.0; 24];
    y.push(40.0);
    let bound = BoundData::new().with_dim("Obs", y.len()).with_reals("y", y);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 100,
        seed: 505,
    };
    let fit = fit_model(source, "outlier_m", &bound, &cfg);
    let loo = compute_loo(&fit, &bound).expect("outlier LOO");

    assert!(
        loo.n_k_very_bad >= 1,
        "expected extreme outlier to yield n_k_very_bad >= 1, got:\n{}",
        loo.to_text()
    );
    assert_eq!(
        loo.n_k_good + loo.n_k_ok + loo.n_k_bad + loo.n_k_very_bad,
        loo.n_obs,
        "Pareto-k buckets must be disjoint and sum to n_obs:\n{}",
        loo.to_text()
    );
    assert!(loo.to_text().contains("bad(<=1.0)="));
}

#[test]
fn custom_dist_mi_enforces_stage_and_scalar_dim_and_posterior_sbc_refuses_custom_observe() {
    // 1. Parameter-stage `| mi(mu > 0.0)` on custom `dist` must be rejected in Pass 0 with
    //    `StageViolation` (identical to built-in `DistModifier::Mi`), never reaching LOO.
    let param_mi_src = r"dist my_normal(mu: real, sigma: real) |y| {
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model bad_param_mi[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ my_normal(mu, 1.0) | mi(mu > 0.0)
    }
}
";
    let Err(CompileError::Check(errs)) =
        compile_source(param_mi_src, &ModuleRegistry::new(), Some("bad_param_mi"))
    else {
        panic!("param-stage mi on custom dist must fail Pass 0 check");
    };
    assert!(
        errs.iter()
            .any(|e| e.kind == CheckErrorKind::StageViolation),
        "expected StageViolation, got {errs:?}"
    );

    // 2. Unindexed vector `| mi(miss)` on custom `dist` must be rejected in Pass 0 with
    //    `DimMismatch` (identical to built-in `DistModifier::Mi`).
    let vec_mi_src = r"dist my_normal(mu: real, sigma: real) |y| {
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model bad_vec_mi[Obs](y: real[Obs], miss: bool[Obs]) {
    mu ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ my_normal(mu, 1.0) | mi(miss)
    }
}
";
    let Err(CompileError::Check(vec_errs)) =
        compile_source(vec_mi_src, &ModuleRegistry::new(), Some("bad_vec_mi"))
    else {
        panic!("unindexed vector mi on custom dist must fail Pass 0 check");
    };
    assert!(
        vec_errs
            .iter()
            .any(|e| e.kind == CheckErrorKind::DimMismatch),
        "expected DimMismatch, got {vec_errs:?}"
    );

    // 3. Posterior SBC must refuse a model that mixes a built-in `observe y[i] ~ normal(...)`
    //    with a custom-`dist` `observe z[i] ~ my_normal(...)` instead of silently dropping `z`.
    let mixed_obs_src = r"dist my_normal(mu: real, sigma: real) |y| {
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model mixed_obs[Obs](y: real[Obs], z: real[Obs]) {
    mu ~ normal(0, 2)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.0)
        observe z[i] ~ my_normal(mu, 1.0)
    }
}
";
    let mixed_model = compile_source(mixed_obs_src, &ModuleRegistry::new(), Some("mixed_obs"))
        .expect("compile mixed_obs");
    let mixed_bound = BoundData::new()
        .with_dim("Obs", 4)
        .with_reals("y", vec![0.1, 0.2, -0.1, 0.3])
        .with_reals("z", vec![0.0, 0.4, -0.2, 0.1]);
    let sbc_cfg = PosteriorSbcConfig {
        n_sims: 2,
        baseline_sample: SampleConfig {
            n_chains: 1,
            n_warmup: 10,
            n_draws: 10,
            seed: 1,
        },
        refit_sample: SampleConfig {
            n_chains: 1,
            n_warmup: 10,
            n_draws: 10,
            seed: 2,
        },
        include_joint_log_lik: false,
        max_tracked_params: 2,
        ..PosteriorSbcConfig::default()
    };
    let sbc_err = run_posterior_sbc(&mixed_model, &mixed_bound, &sbc_cfg)
        .expect_err("Posterior SBC must reject custom-dist observed potential");
    assert!(sbc_err.contains("potential"), "{sbc_err}");
}

#[test]
#[allow(clippy::too_many_lines)]
fn hmm_compute_loo_uses_exact_marginalized_deletion_log_lik() {
    use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
    use numenomics_diag::psis::{TiedWeightsPolicy, compute_hz_psis};

    let hmm_src = r"
model hmm_loo[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
    }
    sigma: positive ~ half_normal(2)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";
    let model = compile_source(hmm_src, &ModuleRegistry::new(), Some("hmm_loo")).expect("compile");
    let y = vec![-1.5, -1.1, 0.3, 1.6, 1.2];
    let t_len = y.len();
    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("Time".to_owned(), t_len);
    dim_sizes.insert("State".to_owned(), 2);
    let data = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", 2)
        .with_reals("y", y.clone());

    // Build a deterministic synthetic NumFit with 12 draws of (pi, trans, mu, sigma) and
    // deliberately wrong discrete `z` draws (all zeros) to prove `compute_loo` uses exact
    // marginalized deletion likelihoods `log p(y_t | y_{-t}, theta)` independent of `z`.
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let sample_cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 10,
        n_draws: 12,
        seed: 7,
    };
    let mut draws = Vec::with_capacity(12);
    let mut expected_del_matrix: Vec<Vec<f64>> = Vec::with_capacity(12);
    let mut conditional_z0_matrix: Vec<Vec<f64>> = Vec::with_capacity(12);

    for d in 0..12_u32 {
        let df = f64::from(d);
        let shift = (df - 5.5) * 0.05;
        let pi = [0.45 + 0.01 * (df % 3.0), 0.55 - 0.01 * (df % 3.0)];
        let trans = [0.80_f64, 0.20, 0.25, 0.75];
        let mu = [-1.3 + shift, 1.4 - shift];
        let sigma = 0.7 + 0.02 * (df % 4.0);

        // Brute-force 2^5 = 32 path enumeration for exact log p(y_t | y_{-t}, theta)
        let mut full_lps = Vec::with_capacity(32);
        let mut del_lps = vec![Vec::with_capacity(32); t_len];
        for mut code in 0..32usize {
            let mut z = [0usize; 5];
            for zt in &mut z {
                *zt = code % 2;
                code /= 2;
            }
            let mut lp_prior = pi[z[0]].ln();
            for t in 1..t_len {
                lp_prior += trans[z[t - 1] * 2 + z[t]].ln();
            }
            let emit: Vec<f64> = (0..t_len)
                .map(|t| {
                    let r = (y[t] - mu[z[t]]) / sigma;
                    -HALF_LN_2PI - sigma.ln() - 0.5 * r * r
                })
                .collect();
            let sum_e: f64 = emit.iter().sum();
            full_lps.push(lp_prior + sum_e);
            for t in 0..t_len {
                del_lps[t].push(lp_prior + sum_e - emit[t]);
            }
        }
        let log_z = log_sum_exp(&full_lps);
        expected_del_matrix.push(
            (0..t_len)
                .map(|t| log_z - log_sum_exp(&del_lps[t]))
                .collect(),
        );
        conditional_z0_matrix.push(
            (0..t_len)
                .map(|t| {
                    let r = (y[t] - mu[0]) / sigma;
                    -HALF_LN_2PI - sigma.ln() - 0.5 * r * r
                })
                .collect(),
        );

        let mut draw = Draw::default();
        draw.values.insert("pi".to_owned(), pi.to_vec());
        draw.values.insert("trans".to_owned(), trans.to_vec());
        draw.values.insert("mu".to_owned(), mu.to_vec());
        draw.values.insert("sigma".to_owned(), vec![sigma]);
        draw.values.insert("z".to_owned(), vec![0.0; t_len]);
        draw.discrete.insert("z".to_owned(), vec![0usize; t_len]);
        draws.push(draw);
    }

    let sample_out = SampleOutput {
        reduced_dim: 6,
        full_dim: 14,
        total_draws: 12,
        divergences: 0,
        compile_us: 0,
        sample_ms: 0,
        summaries: Vec::new(),
        reconstructed_draws: draws,
        auxiliary_names: BTreeSet::new(),
    };
    let fit = NumFit::from_sample_result(
        "hmm_loo",
        plan.model_hash.to_hex(),
        hmm_src,
        dim_sizes,
        String::new(),
        1,
        &sample_cfg,
        &sample_out,
    )
    .expect("build hmm NumFit");

    let loo = compute_loo(&fit, &data).expect("compute marginalized HMM LOO");
    assert_eq!(loo.n_obs, t_len);
    assert_eq!(loo.n_draws, 12);

    // Verify exact pointwise_elpd parity with brute-force deletion PSIS-LOO, and strict
    // divergence from naive conditional-on-z=0 LOO.
    let mut cond_elpd_total = 0.0;
    for t in 0..t_len {
        let obs_ll: Vec<f64> = expected_del_matrix.iter().map(|r| r[t]).collect();
        let neg_ll: Vec<f64> = obs_ll.iter().map(|&v| -v).collect();
        let psis = compute_hz_psis(&neg_ll, TiedWeightsPolicy::Sentinel(0.0));
        let w_ll: Vec<f64> = psis
            .smoothed_log_weights
            .iter()
            .zip(&obs_ll)
            .map(|(w, l)| w + l)
            .collect();
        let expected_elpd = log_sum_exp(&w_ll);
        assert_close(
            loo.pointwise_elpd[t],
            expected_elpd,
            1e-11,
            &format!("HMM marginalized deletion LOO t={t}"),
        );

        let c_ll: Vec<f64> = conditional_z0_matrix.iter().map(|r| r[t]).collect();
        let c_neg: Vec<f64> = c_ll.iter().map(|&v| -v).collect();
        let c_psis = compute_hz_psis(&c_neg, TiedWeightsPolicy::Sentinel(0.0));
        let c_w: Vec<f64> = c_psis
            .smoothed_log_weights
            .iter()
            .zip(&c_ll)
            .map(|(w, l)| w + l)
            .collect();
        cond_elpd_total += log_sum_exp(&c_w);
    }
    assert!(
        (loo.elpd_loo - cond_elpd_total).abs() > 5.0,
        "marginalized HMM LOO ({}) must differ substantially from conditional z=0 LOO ({})",
        loo.elpd_loo,
        cond_elpd_total
    );
}

#[test]
fn prior_predictive_observed_ar1_refreshes_env_each_step() {
    let ar1_src = r"
model ar1_obs[seq Time](y: real[Time]) {
    phi ~ normal(1.0, 1e-6)
    plate t in Time {
        observe y[t] ~ normal(select(t == 0, 10.0, phi * y[t - 1]), 1e-4)
    }
}
";
    let model = compile_source(ar1_src, &ModuleRegistry::new(), Some("ar1_obs")).expect("compile");
    let data = DataEnv::new().with_dim("Time", 6);
    let sample = PriorPredictive
        .sample(&model, &data, 42)
        .expect("simulate observed AR(1)");
    let y = &sample.y_sim["y"];
    assert_eq!(y.len(), 6);
    for (t, &yt) in y.iter().enumerate() {
        assert!(
            (yt - 10.0).abs() < 0.05,
            "AR(1) observed simulation must carry y[t-1] forward: y[{t}] = {yt} (full: {y:?})"
        );
    }

    // Two-factor observed chain: second observed variable depends on the first observed variable.
    let chain_src = r"
model obs_chain[N](y1: real[N], y2: real[N]) {
    mu ~ normal(7.0, 1e-6)
    plate i in N {
        observe y1[i] ~ normal(mu, 1e-4)
    }
    plate i in N {
        observe y2[i] ~ normal(y1[i] + 3.0, 1e-4)
    }
}
";
    let chain_model =
        compile_source(chain_src, &ModuleRegistry::new(), Some("obs_chain")).expect("compile");
    let chain_data = DataEnv::new().with_dim("N", 4);
    let chain_sample = PriorPredictive
        .sample(&chain_model, &chain_data, 7)
        .expect("simulate observed chain");
    for (i, &val) in chain_sample.y_sim["y2"].iter().enumerate().take(4) {
        assert!(
            (val - 10.0).abs() < 0.05,
            "dependent observed factor must see simulated y1[{i}], got {val}"
        );
    }
}

#[test]
fn posterior_sbc_rejects_insufficient_baseline_draws() {
    let src = r"
model simple[N](y: real[N]) {
    mu ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
    let model = compile_source(src, &ModuleRegistry::new(), Some("simple")).expect("compile");
    let bound = BoundData::new()
        .with_dim("N", 4)
        .with_reals("y", vec![0.2, -0.1, 0.4, 0.0]);
    let bad_cfg = PosteriorSbcConfig {
        n_sims: 10,
        baseline_sample: SampleConfig {
            n_chains: 1,
            n_warmup: 10,
            n_draws: 5,
            seed: 1,
        },
        refit_sample: SampleConfig {
            n_chains: 1,
            n_warmup: 10,
            n_draws: 5,
            seed: 2,
        },
        ..PosteriorSbcConfig::default()
    };
    let err = run_posterior_sbc(&model, &bound, &bad_cfg)
        .expect_err("Posterior SBC must reject baseline_total < n_sims");
    assert!(
        err.contains("baseline_sample") && err.contains("n_sims"),
        "expected actionable insufficient-baseline error, got: {err}"
    );
}

#[test]
fn spatial_icar_custom_dist_with_indexed_adjacency_supports_audit_sample_loo_and_priorsense() {
    // Regression (#253 item 2): Spatial ICAR written with a custom `dist` indexing into
    // `phi` via adjacency data arrays (`node1`/`node2`) must lower without spurious scalar
    // plate lifting, pass audit against RefInterpreter, sample, and run LOO + priorsense.
    let icar_src = r"dist icar_prior(tau: positive, node1: index[Region][Edge], node2: index[Region][Edge]) |phi| {
    diff = phi[node1] - phi[node2]
    return 0.5 * (sum(ones(Region)) - 1.0) * log(tau) - 0.5 * tau * sum(diff * diff)
}

model spatial_icar[Region, Edge](
    node1: index[Region][Edge],
    node2: index[Region][Edge],
    y: real[Region],
) {
    tau: positive ~ gamma(2.0, 2.0)
    phi: zero_sum[Region] ~ icar_prior(tau, node1, node2)
    plate i in Region {
        observe y[i] ~ normal(phi[i], 1.0)
    }
}
";
    // 4-node path graph: 0-1, 1-2, 2-3
    let bound = BoundData::new()
        .with_dim("Region", 4)
        .with_dim("Edge", 3)
        .with_indices("node1", &[0, 1, 2])
        .with_indices("node2", &[1, 2, 3])
        .with_reals("y", vec![-1.2, -0.3, 0.4, 1.1]);

    let model =
        compile_source(icar_src, &ModuleRegistry::new(), Some("spatial_icar")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let audit = numenomics_lower::audit_plan(&plan, &bound).expect("audit ICAR plan");
    assert!(audit.passed, "ICAR audit must pass: {audit:?}");

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 50,
        n_draws: 60,
        seed: 253,
    };
    let fit = fit_model(icar_src, "spatial_icar", &bound, &cfg);

    let loo = compute_loo(&fit, &bound).expect("ICAR LOO must succeed");
    assert_eq!(loo.n_obs, 4);
    assert!(
        loo.elpd_loo.is_finite(),
        "non-finite ICAR elpd_loo: {loo:?}"
    );
    assert!(loo.p_loo.is_finite(), "non-finite ICAR p_loo: {loo:?}");

    let sens = power_scale_sensitivity(&fit, &bound, DEFAULT_POWER_SCALE_ALPHA)
        .expect("ICAR priorsense must succeed");
    assert!(
        !sens.params.is_empty(),
        "ICAR priorsense must report parameter sensitivities"
    );
    assert!(
        sens.params
            .iter()
            .all(|p| p.prior_sensitivity.is_finite() && p.lik_sensitivity.is_finite()),
        "ICAR priorsense sensitivities must be finite: {:?}",
        sens.params
    );

    // Also verify plain `real[Region]` (non-zero_sum) custom dist with untyped params.
    let icar_untyped_src = r"dist icar_soft(tau, node1, node2) |phi| {
    return -0.5 * tau * sum((phi[node1] - phi[node2])^2) - 0.5 * sum(phi * phi)
}

model spatial_icar_soft[Region, Edge](
    node1: index[Region][Edge],
    node2: index[Region][Edge],
    y: real[Region],
) {
    tau: positive ~ gamma(2.0, 2.0)
    phi: real[Region] ~ icar_soft(tau, node1, node2)
    plate i in Region {
        observe y[i] ~ normal(phi[i], 1.0)
    }
}
";
    let soft_fit = fit_model(icar_untyped_src, "spatial_icar_soft", &bound, &cfg);
    let soft_loo = compute_loo(&soft_fit, &bound).expect("untyped real[Region] ICAR LOO");
    assert_eq!(soft_loo.n_obs, 4);
    assert!(soft_loo.elpd_loo.is_finite());
}

#[test]
fn predict_allow_new_levels_enforces_explicit_newdata_dim_upper_bound() {
    // Regression (#253 item 5): `predict --allow-new-levels` must NOT ignore an explicit
    // `dims.<Group>` upper bound in `--newdata` (e.g. index 5 when `dims.School = 3`).
    let src = r"model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], 1.0)
    }
}
";
    let train = BoundData::new()
        .with_dim("School", 3)
        .with_dim("Obs", 6)
        .with_indices("school", &[0, 0, 1, 1, 2, 2])
        .with_reals("y", vec![-0.5, -0.3, 0.1, 0.2, 0.8, 1.0]);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 40,
        n_draws: 40,
        seed: 254,
    };
    let fit = fit_model(src, "schools", &train, &cfg);

    // Explicit `dims.School = 3` with index `5` MUST fail even with `allow_new_levels = true`.
    let bad_newdata = PredictData::new()
        .with_dim("School", 3)
        .with_dim("Obs", 2)
        .with_indices("school", &[0, 5])
        .with_allow_new_levels(true);
    let err = numenomics_lower::predict_with_kind(
        &fit,
        &bad_newdata,
        numenomics_lower::PredictKind::Predict,
        1,
    )
    .expect_err("index 5 must be rejected when dims.School = 3");
    assert!(
        err.contains("out of bounds") && err.contains("School") && err.contains('5'),
        "expected out-of-bounds error mentioning School and index 5, got: {err}"
    );

    // Explicit `dims.School = 6` with index `5` and `allow_new_levels = true` MUST succeed.
    let ok_explicit = PredictData::new()
        .with_dim("School", 6)
        .with_dim("Obs", 2)
        .with_indices("school", &[0, 5])
        .with_allow_new_levels(true);
    let pred_explicit = numenomics_lower::predict_with_kind(
        &fit,
        &ok_explicit,
        numenomics_lower::PredictKind::Predict,
        1,
    )
    .expect("index 5 with explicit dims.School = 6 and allow_new_levels must succeed");
    assert_eq!(pred_explicit.n_obs, 2);

    // Omitting `dims.School` with index `5` and `allow_new_levels = true` MUST still expand.
    let ok_inferred = PredictData::new()
        .with_dim("Obs", 2)
        .with_indices("school", &[0, 5])
        .with_allow_new_levels(true);
    let pred_inferred = numenomics_lower::predict_with_kind(
        &fit,
        &ok_inferred,
        numenomics_lower::PredictKind::Predict,
        1,
    )
    .expect("index 5 with omitted dims.School and allow_new_levels must succeed");
    assert_eq!(pred_inferred.n_obs, 2);
}

#[test]
fn custom_dist_elementwise_inv_on_positive_vector_compiles_and_passes_audit() {
    let src = r"dist inv_gamma_like(a: positive, b: positive) |x| {
    return -(a + 1.0) * log(x) - b * inv(x)
}

model inv_plated[K](y: real[K]) {
    v: positive[K] ~ inv_gamma_like(2.0, 1.0)
    plate i in K {
        observe y[i] ~ normal(0.0, v[i])
    }
}
";
    let model = compile_source(src, &ModuleRegistry::new(), Some("inv_plated"))
        .expect("custom dist with elementwise inv(x) on positive[K] must compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    let bound = BoundData::new()
        .with_dim("K", 3)
        .with_reals("y", vec![-0.4, 0.2, 0.7]);
    let audit = numenomics_lower::audit_plan(&plan, &bound).expect("audit inv_plated plan");
    assert!(audit.passed, "inv_plated audit must pass: {audit:?}");
}
