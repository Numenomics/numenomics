//! Contract of a `.numfit`: every constrained quantity under its own name, all generated
//! quantities, no undefined number that breaks a later read, and usable by `loo`,
//! `priorsense` and `predict`.

use numenomics_lower::{
    NumFit, PredictData, SampleConfig, attach_emits, compute_loo, posterior_epred,
    posterior_linpred, posterior_predict, power_scale_sensitivity, sample_posterior,
};
use numenomics_model::Model;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use serde_json::Value;
use std::collections::BTreeMap;

const HMM: &str = "model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

const SLOPES: &str = "model slopes[G, K, N](x: real[N, K], g: index[G][N], y: real[N]) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate h in G {
        beta[h]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in N {
        observe y[i] ~ normal(dot(x[i], beta[g[i]]), sigma)
    }
}
";

const POISSON: &str = "model pois[R, N](r: index[R][N], y: int[N]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in R {
        a[g] ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ poisson_log(a[r[i]])
    }
    emit p_center = sigmoid(mu)
    emit a_rep = normal_rng(a, tau)
    emit broken = log(0 - tau)
}
";

fn hmm_data() -> BoundData {
    BoundData::new()
        .with_dim("Time", 12)
        .with_dim("State", 2)
        .with_reals(
            "y",
            vec![
                -5.1, -4.9, -5.0, -5.2, 5.1, 4.8, 5.0, 5.2, -5.0, -4.8, -5.1, -5.0,
            ],
        )
}

fn slopes_data() -> BoundData {
    let n = 24;
    let groups: Vec<usize> = (0..n).map(|i| i % 4).collect();
    #[allow(clippy::cast_precision_loss)]
    let covariate = |i: usize| ((i * 7) % 11) as f64 / 5.0 - 1.0;
    let x: Vec<f64> = (0..n).flat_map(|i| [1.0, covariate(i)]).collect();
    #[allow(clippy::cast_precision_loss)]
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 * (i % 4) as f64 - 0.6 * covariate(i) + 0.1 * ((i * 5) % 7) as f64)
        .collect();
    BoundData::new()
        .with_dim("G", 4)
        .with_dim("K", 2)
        .with_dim("N", n)
        .with_reals("x", x)
        .with_indices("g", &groups)
        .with_reals("y", y)
}

fn poisson_data() -> BoundData {
    BoundData::new()
        .with_dim("R", 3)
        .with_dim("N", 9)
        .with_indices("r", &[0, 0, 0, 1, 1, 1, 2, 2, 2])
        .with_ints("y", vec![1, 0, 2, 3, 2, 4, 6, 5, 4])
}

fn config() -> SampleConfig {
    SampleConfig {
        n_chains: 2,
        n_warmup: 150,
        n_draws: 100,
        seed: 7,
    }
}

fn fit(source: &str, data: &BoundData) -> (Model, NumFit, Vec<String>) {
    let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let hash = plan.model_hash.to_hex();
    let posterior = ReducedPosterior::bind(plan, data).expect("bind");
    let cfg = config();
    let mut out = sample_posterior(&posterior, &cfg, &model.name).expect("sample");
    let warnings = attach_emits(&model, data, &cfg, &mut out).expect("emits");
    let fit = NumFit::from_sample_result(
        &model.name,
        &hash,
        source,
        data.dim_sizes.clone(),
        String::new(),
        0,
        &cfg,
        &out,
    )
    .expect("NumFit");
    (model, fit, warnings)
}

fn column(fit: &NumFit, name: &str) -> Vec<f64> {
    let idx = fit
        .param_names
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| panic!("no column {name}"));
    fit.draws.iter().map(|row| row[idx]).collect()
}

#[test]
fn simplex_summaries_are_constrained_and_named_by_element() {
    let (_, fit, _) = fit(HMM, &hmm_data());
    let mean = |name: &str| {
        fit.summaries
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no summary {name}"))
            .mean
    };
    assert!((mean("pi[0]") + mean("pi[1]") - 1.0).abs() < 1e-12);
    assert!((mean("trans[2]") + mean("trans[3]") - 1.0).abs() < 1e-12);
    assert!(mean("mu[0]") < -4.0 && mean("mu[1]") > 4.0);
    // A simplex of size 2 has one logit; neither it nor its name may appear.
    assert!(fit.summaries.iter().all(|s| s.name != "pi"));
    for s in &fit.summaries {
        assert!(s.mean.is_finite() && s.sd.is_finite(), "{}", s.name);
        assert!(s.q05 <= s.q50 && s.q50 <= s.q95, "{}", s.name);
        let draws = column(&fit, &s.name);
        #[allow(clippy::cast_precision_loss)]
        let want = draws.iter().sum::<f64>() / draws.len() as f64;
        assert!(
            (s.mean - want).abs() < 1e-9 * want.abs().max(1.0),
            "{}",
            s.name
        );
    }
}

#[test]
fn chol_corr_summaries_are_the_factor() {
    let (_, fit, _) = fit(SLOPES, &slopes_data());
    let get = |name: &str| {
        fit.summaries
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no summary {name}"))
    };
    assert_eq!(get("l_omega[0]").mean.to_bits(), 1.0_f64.to_bits());
    assert_eq!(get("l_omega[0]").rhat, None);
    assert_eq!(get("l_omega[0]").ess_bulk, None);
    let (off, diag) = (column(&fit, "l_omega[2]"), column(&fit, "l_omega[3]"));
    for (l, d) in off.iter().zip(&diag) {
        assert!((l * l + d * d - 1.0).abs() < 1e-9, "unit row: {l} {d}");
    }
    assert!(get("l_omega[2]").rhat.is_some());
}

#[test]
fn summaries_are_not_cut_and_every_element_has_one() {
    let (_, fit, _) = fit(HMM, &hmm_data());
    // pi 2, trans 4, mu 2, sigma 1, z 12.
    assert_eq!(fit.summaries.len(), 21);
    for t in 0..12 {
        let name = format!("z[{t}]");
        assert!(fit.summaries.iter().any(|s| s.name == name), "{name}");
    }
}

#[test]
fn undefined_diagnostics_survive_a_round_trip_into_loo_and_priorsense() {
    let data = hmm_data();
    let (_, fit, _) = fit(HMM, &data);
    // Well separated states: some `z[t]` never change, so their R-hat is undefined.
    assert!(
        fit.summaries.iter().any(|s| s.rhat.is_none()),
        "expected a constant state"
    );
    let text = fit.to_json_string().expect("write");
    let reread = NumFit::from_json_str(&text).expect("read");
    assert_eq!(reread.summaries.len(), fit.summaries.len());
    let loo = compute_loo(&reread, &data).expect("loo");
    assert!(loo.elpd_loo.is_finite());
    let sens = power_scale_sensitivity(&reread, &data, 1.05).expect("priorsense");
    assert!(sens.params.iter().any(|p| p.name == "pi[0]"));
}

#[test]
fn hmm_with_unrelated_pass5_non_centered_block_computes_loo_cleanly() {
    let src = r"
model hmm_plus_nc[seq Time, State, Group](y: int[Time], w: int[Group]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]])
    }
    m: real ~ normal(0.0, 2.0)
    tau: positive ~ exponential(1.0)
    plate j in Group {
        theta[j]: real ~ normal(m, tau)
        observe w[j] ~ poisson_log(theta[j])
    }
}
";
    let data = BoundData::new()
        .with_dim("Time", 6)
        .with_dim("State", 2)
        .with_dim("Group", 4)
        .with_ints("y", vec![4, 5, 4, 1, 0, 1])
        .with_ints("w", vec![2, 1, 3, 0]);
    let (model, fit, _) = fit(src, &data);
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.hmm_marginals.len(), 1, "Pass 3 must eliminate z");
    assert_eq!(
        plan.non_centerings.len(),
        1,
        "Pass 5 must non-center unrelated theta[j]"
    );
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name.starts_with("theta_z")),
        "Pass 5 must introduce internal auxiliary theta_z in post_constrained"
    );
    assert!(
        fit.param_names.iter().all(|n| !n.starts_with("theta_z")),
        "NumFit must drop internal Pass 5 auxiliary theta_z: {:?}",
        fit.param_names
    );
    let loo = compute_loo(&fit, &data).expect("compute_loo must ignore unrelated Pass 5 aux vars");
    assert!(loo.elpd_loo.is_finite());
    assert_eq!(loo.n_obs, 6 + 4);
    assert_eq!(loo.pointwise_elpd.len(), 6 + 4);
}

#[test]
fn summaries_of_older_files_are_rebuilt_from_their_draws() {
    let (_, fit, _) = fit(HMM, &hmm_data());
    let current: Value =
        serde_json::from_str(&fit.to_json_string().expect("write")).expect("parse");
    let mut legacy = current.clone();
    legacy
        .as_object_mut()
        .expect("object")
        .remove("summaries_from_draws");
    // An older writer stored `null`, or finite but unconstrained moments, and cut the table.
    let summaries = legacy["summaries"].as_array_mut().expect("summaries");
    summaries.truncate(4);
    for (row, summary) in summaries.iter_mut().enumerate() {
        for field in ["mean", "sd", "q05", "q50", "q95", "rhat", "ess_bulk"] {
            summary[field] = if row % 2 == 0 {
                Value::Null
            } else {
                Value::from(-3.5)
            };
        }
    }
    let rebuilt = NumFit::from_json_str(&legacy.to_string()).expect("old file");
    assert_eq!(rebuilt.summaries.len(), fit.summaries.len());
    for want in &fit.summaries {
        let summary = &want.name;
        let got = rebuilt.summaries.iter().find(|s| &s.name == summary);
        let got = got.unwrap_or_else(|| panic!("no summary of `{}`", want.name));
        // Parsing a draw may change its last bit.
        for (got, want) in [
            (got.mean, want.mean),
            (got.sd, want.sd),
            (got.q05, want.q05),
            (got.q50, want.q50),
            (got.q95, want.q95),
        ] {
            assert!((got - want).abs() < 1e-12, "{summary}: {got} {want}");
        }
        assert_eq!((got.rhat, got.ess_bulk), (want.rhat, want.ess_bulk));
    }

    // A current file is taken as written.
    let mut edited = current;
    edited["summaries"][0]["mean"] = Value::from(-3.5);
    let reread = NumFit::from_json_str(&edited.to_string()).expect("current file");
    assert!((reread.summaries[0].mean + 3.5).abs() < 1e-12);
}

#[test]
fn emits_are_drawn_summarized_and_reproducible() {
    let data = poisson_data();
    let (_, first, warnings) = fit(POISSON, &data);
    let (mu, p) = (column(&first, "mu"), column(&first, "p_center"));
    for (m, p) in mu.iter().zip(&p) {
        assert!((1.0 / (1.0 + (-m).exp()) - p).abs() < 1e-12);
    }
    assert!(first.summaries.iter().any(|s| s.name == "p_center"));

    // `a_rep - a` has the scale of `tau` and is redrawn at every draw.
    let (a, rep, tau) = (
        column(&first, "a[1]"),
        column(&first, "a_rep[1]"),
        column(&first, "tau"),
    );
    let z: Vec<f64> = (0..a.len()).map(|i| (rep[i] - a[i]) / tau[i]).collect();
    #[allow(clippy::cast_precision_loss)]
    let (mean, square) = (
        z.iter().sum::<f64>() / z.len() as f64,
        z.iter().map(|v| v * v).sum::<f64>() / z.len() as f64,
    );
    assert!(
        mean.abs() < 0.3 && (square - 1.0).abs() < 0.45,
        "{mean} {square}"
    );
    let (_, second, _) = fit(POISSON, &data);
    assert_eq!(rep, column(&second, "a_rep[1]"));

    // A quantity that cannot be stored is named, and does not take the others with it.
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("`broken`"), "{warnings:?}");
}

#[test]
fn an_emit_never_replaces_another_quantity() {
    let source = "model m[N](y: real[N]) {\n    mu ~ normal(0, 1)\n    other ~ normal(10, 0.1)\n    \
                  plate i in N {\n        observe y[i] ~ normal(mu, 1)\n    }\n    emit twice = 2 * mu\n}\n";
    let data = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y", vec![0.1, -0.2, 0.0]);
    let clash = source.replace("emit twice = 2 * mu", "emit mu = other");
    let err = compile_source(&clash, &ModuleRegistry::new(), None).expect_err("must reject");
    assert!(err.to_string().contains("emit `mu`"), "{err}");

    // `attach_emits` also refuses a model that was built without the static check.
    let mut model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let posterior = ReducedPosterior::bind(plan, &data).expect("bind");
    let mut out = sample_posterior(&posterior, &config(), "m").expect("sample");
    let before = out.reconstructed_draws.clone();
    let original = model.emits[0].clone();
    for name in ["mu", "y", "twice"] {
        let mut emit = original.clone();
        name.clone_into(&mut emit.name);
        model.emits = vec![original.clone(), emit];
        let err = attach_emits(&model, &data, &config(), &mut out).expect_err("collision");
        assert!(err.contains(&format!("emit `{name}`")), "{err}");
        assert_eq!(out.reconstructed_draws, before);
    }
}

#[test]
fn invalid_rng_arguments_are_reported_instead_of_clamped() {
    let source = "model m[N](y: real[N]) {\n    mu ~ normal(0, 1)\n    plate i in N {\n        \
                  observe y[i] ~ normal(mu, 1)\n    }\n    emit a = bernoulli_rng(2)\n    \
                  emit b = normal_rng(mu, 0 - 1)\n    emit c = poisson_rng(0 - 3)\n    \
                  emit d = poisson_rng(1000)\n}\n";
    let data = BoundData::new()
        .with_dim("N", 2)
        .with_reals("y", vec![0.1, -0.2]);
    let (_, fit, warnings) = fit(source, &data);
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert!(warnings[0].contains("probability in [0, 1], got 2"));
    assert!(warnings[1].contains("scale > 0, got -1"));
    assert!(warnings[2].contains("got -3"));
    let d = column(&fit, "d");
    assert!(
        d.iter()
            .all(|v| v.fract() == 0.0 && (*v - 1000.0).abs() < 200.0)
    );
}

#[test]
fn predict_evaluates_structured_covariance_of_varying_slopes() {
    let (_, fit, _) = fit(SLOPES, &slopes_data());
    let newdata = |allow: bool| {
        PredictData::new()
            .with_dim("G", 5)
            .with_dim("K", 2)
            .with_dim("N", 2)
            .with_reals("x", vec![1.0, 0.5, 1.0, 0.5])
            .with_indices("g", &[1, 4])
            .with_allow_new_levels(allow)
    };
    let seen = posterior_linpred(&fit, &newdata(true), 3).expect("linpred");
    let (b0, b1) = (column(&fit, "beta[2]"), column(&fit, "beta[3]"));
    for (row, (b0, b1)) in seen.draws.iter().zip(b0.iter().zip(&b1)) {
        assert!((row[0] - (b0 + 0.5 * b1)).abs() < 1e-10);
    }
    assert_eq!((seen.n_seen_groups, seen.n_unseen_groups_drawn), (1, 1));
    let epred = posterior_epred(&fit, &newdata(true), 3).expect("epred");
    assert_eq!(epred.draws, seen.draws);
    // An unseen group adds the spread of `mv_normal_chol(mu, diag(tau) @ l_omega)`.
    let predicted = posterior_predict(&fit, &newdata(true), 3).expect("predict");
    assert!(predicted.summaries[1].sd > predicted.summaries[0].sd);

    let err = posterior_linpred(&fit, &newdata(false), 3).expect_err("unseen group");
    for spelling in ["--allow-new-levels", "\"allowNewLevels\": true"] {
        assert!(err.contains(spelling), "{err}");
    }
}

/// Draws for a new group land on its own elements and respect the declared bound, so no scale
/// is negative or left at 0. The runtime cannot fit this model yet; its draws are made up.
#[test]
fn unseen_groups_are_drawn_inside_the_support_at_their_own_index() {
    let source = "model m[G, K, N](g: index[G][N], k: index[K][N], y: real[N]) {
    plate a in G {
        plate b in K {
            s[a, b]: positive ~ normal(0, 1)
        }
    }
    plate i in N {
        observe y[i] ~ normal(s[g[i], k[i]], 1)
    }
}
";
    let (_, mut fit, _) = fit(SLOPES, &slopes_data());
    fit.num_source = source.to_owned();
    fit.model_name = "m".to_owned();
    fit.dim_sizes = [("G", 2), ("K", 2), ("N", 4)]
        .map(|(name, size)| (name.to_owned(), size))
        .into();
    fit.param_names = (0..4).map(|i| format!("s[{i}]")).collect();
    fit.draws_per_chain = 1000;
    fit.draws = vec![vec![10.0, 11.0, 12.0, 13.0]; 1000 * fit.chains];
    let newdata = PredictData::new()
        .with_dim("G", 4)
        .with_dim("K", 2)
        .with_dim("N", 8)
        .with_indices("g", &[0, 0, 1, 1, 2, 2, 3, 3])
        .with_indices("k", &[0, 1, 0, 1, 0, 1, 0, 1])
        .with_allow_new_levels(true);
    let predicted = posterior_linpred(&fit, &newdata, 3).expect("linpred");
    for draw in &predicted.draws {
        assert_eq!(draw[..4], [10.0, 11.0, 12.0, 13.0]);
        assert!(draw[4..].iter().all(|&s| s > 0.0), "{draw:?}");
    }
    for summary in &predicted.summaries[4..] {
        // The mean of a half-normal.
        assert!((summary.mean - 0.798).abs() < 0.08, "{}", summary.mean);
    }
}

/// A fitted draw is kept as it is; a new group gets its own increasing vector.
#[test]
fn ordered_vectors_of_unseen_groups_are_in_order() {
    let source = "model m[G, seq K, N](g: index[G][N], k: index[K][N], y: real[N]) {
    plate a in G {
        c[a]: ordered[K] ~ normal(0, 1)
    }
    plate i in N {
        observe y[i] ~ normal(c[g[i], k[i]], 1)
    }
}
";
    let (_, mut fit, _) = fit(SLOPES, &slopes_data());
    fit.num_source = source.to_owned();
    fit.model_name = "m".to_owned();
    fit.dim_sizes = [("G", 1), ("K", 3), ("N", 3)]
        .map(|(name, size)| (name.to_owned(), size))
        .into();
    fit.param_names = (0..3).map(|i| format!("c[{i}]")).collect();
    fit.draws = vec![vec![10.0, 11.0, 12.0]; 100 * fit.chains];
    let newdata = |source_k: usize| {
        PredictData::new()
            .with_dim("G", 2)
            .with_dim("K", source_k)
            .with_dim("N", 6)
            .with_indices("g", &[0, 0, 0, 1, 1, 1])
            .with_indices("k", &[0, 1, 2, 0, 1, 2])
            .with_allow_new_levels(true)
    };
    let predicted = posterior_linpred(&fit, &newdata(3), 3).expect("linpred");
    for draw in &predicted.draws {
        assert_eq!(draw[..3], [10.0, 11.0, 12.0]);
        assert!(draw[3] < draw[4] && draw[4] < draw[5], "{draw:?}");
    }
    let err = posterior_linpred(&fit, &newdata(4), 3).expect_err("longer vector");
    assert!(err.contains("cannot get longer"), "{err}");

    // `mv_normal` has its own mean per element: drawn until in order, not sorted.
    fit.num_source = source
        .replace("y: real[N])", "y: real[N], m: real[K], s: real[K, K])")
        .replace("normal(0, 1)", "mv_normal(m, s)");
    let newdata = newdata(3)
        .with_reals("m", vec![0.0, 0.5, 0.2])
        .with_reals("s", vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    let predicted = posterior_linpred(&fit, &newdata, 3).expect("linpred");
    for draw in &predicted.draws {
        assert!(draw[3] < draw[4] && draw[4] < draw[5], "{draw:?}");
    }
}

#[test]
fn priorsense_scales_only_top_level_priors() {
    // The prior of `mu` contradicts the data; `a[g] ~ normal(mu, tau)` is part of the model.
    let source = "model shift[G, N](g: index[G][N], y: real[N]) {
    mu ~ normal(0, 0.3)
    plate k in G {
        a[k] ~ normal(mu, 0.15)
    }
    plate i in N {
        observe y[i] ~ normal(a[g[i]], 1)
    }
}
";
    let groups: Vec<usize> = (0..40).map(|i| i % 4).collect();
    let y: Vec<f64> = (0..40)
        .map(|i| 2.0 + 0.2 * (f64::from(i * 3 % 9) - 4.0))
        .collect();
    let data = |shift: f64| {
        BoundData::new()
            .with_dim("G", 4)
            .with_dim("N", 40)
            .with_indices("g", &groups)
            .with_reals("y", y.iter().map(|v| v - 2.0 + shift).collect())
    };
    let sensitivity = |shift: f64| -> BTreeMap<String, (f64, String)> {
        let data = data(shift);
        let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let hash = plan.model_hash.to_hex();
        let posterior = ReducedPosterior::bind(plan, &data).expect("bind");
        let cfg = SampleConfig {
            n_chains: 4,
            n_warmup: 150,
            n_draws: 250,
            seed: 7,
        };
        let out = sample_posterior(&posterior, &cfg, &model.name).expect("sample");
        let fit = NumFit::from_sample_result(
            &model.name,
            &hash,
            source,
            data.dim_sizes.clone(),
            String::new(),
            0,
            &cfg,
            &out,
        )
        .expect("numfit");
        power_scale_sensitivity(&fit, &data, 1.05)
            .expect("priorsense")
            .params
            .into_iter()
            .map(|p| (p.name, (p.prior_sensitivity, p.diagnosis)))
            .collect()
    };
    let conflict = sensitivity(4.0);
    assert_eq!(conflict["mu"].1, "prior-data conflict", "{conflict:?}");
    let agree = sensitivity(0.0);
    assert_ne!(agree["a[0]"].1, "prior-data conflict", "{agree:?}");
    assert!(agree["a[0]"].0 < 0.05, "{agree:?}");
}
