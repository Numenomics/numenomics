//! End-to-end `sample_posterior` + `attach_emits` + `NumFit::from_sample_result`
//! regression tests for `Numenomics/numenomics#228` (Pass 5 auxiliary name hygiene,
//! structural `summary_order`, `emit theta_z` support, and nested non-centering).

use numenomics_lower::{NumFit, SampleConfig, attach_emits, compute_loo, sample_posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};

fn fast_cfg() -> SampleConfig {
    SampleConfig {
        n_chains: 2,
        n_warmup: 120,
        n_draws: 120,
        seed: 2026,
    }
}

fn find_summary<'a>(fit: &'a NumFit, name: &str) -> &'a numenomics_lower::FitParamSummary {
    fit.summaries
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("missing summary `{name}` in NumFit"))
}

#[test]
#[allow(clippy::too_many_lines)]
fn e2e_collide_vec_param_sample_attach_emits_numfit_and_loo_match_control() {
    let collide_src = r"
model collide_vec[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        theta_z[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + theta_z[j], sigma[j])
    }
}
";
    let control_src = r"
model control_vec[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        foo[j] ~ normal(3.0, 0.1)
        observe y[j] ~ normal(theta[j] + foo[j], sigma[j])
    }
}
";
    let reg = ModuleRegistry::new();
    let collide_model = compile_source(collide_src, &reg, Some("collide_vec")).expect("compile");
    let control_model = compile_source(control_src, &reg, Some("control_vec")).expect("compile");

    let collide_plan = compile_plan(&collide_model, CompileOptions::default()).expect("plan");
    let control_plan = compile_plan(&control_model, CompileOptions::default()).expect("plan");
    let n_certs = collide_plan.replay_certificates().expect("certs").len();
    assert_eq!(n_certs, 1);
    assert_eq!(
        collide_plan.non_centerings[0].non_centered_name,
        "theta_z_1"
    );
    control_plan.replay_certificates().expect("control certs");

    let bound = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![3.8, 2.5, 4.1, 3.2])
        .with_reals("sigma", vec![0.5, 0.6, 0.4, 0.7]);
    let cfg = fast_cfg();

    let collide_post = ReducedPosterior::bind(collide_plan.clone(), &bound).expect("bind");
    let control_post = ReducedPosterior::bind(control_plan.clone(), &bound).expect("bind");

    let mut collide_out =
        sample_posterior(&collide_post, &cfg, &collide_model.name).expect("sample");
    let mut control_out =
        sample_posterior(&control_post, &cfg, &control_model.name).expect("sample");

    // Verify `summary_order` treats user `theta_z` as a primary sampled vector parameter and
    // demotes internal auxiliary `theta_z_1` to the end (not the other way around!).
    let pos_user_tz = collide_out
        .summaries
        .iter()
        .position(|s| s.name == "theta_z[0]")
        .expect("theta_z[0] summary");
    let pos_theta = collide_out
        .summaries
        .iter()
        .position(|s| s.name == "theta[0]")
        .expect("theta[0] summary");
    let pos_aux = collide_out
        .summaries
        .iter()
        .position(|s| s.name == "theta_z_1[0]")
        .expect("theta_z_1[0] summary");
    assert!(
        pos_user_tz < pos_theta && pos_theta < pos_aux,
        "expected user theta_z ({pos_user_tz}) < reconstructed theta ({pos_theta}) < internal aux theta_z_1 ({pos_aux})"
    );

    let colliding_warnings =
        attach_emits(&collide_model, &bound, &cfg, &mut collide_out).expect("emits");
    let control_warnings =
        attach_emits(&control_model, &bound, &cfg, &mut control_out).expect("emits");
    assert!(colliding_warnings.is_empty(), "{colliding_warnings:?}");
    assert!(control_warnings.is_empty(), "{control_warnings:?}");

    let colliding_fit = NumFit::from_sample_result(
        &collide_model.name,
        collide_plan.model_hash.to_hex(),
        collide_src,
        bound.dim_sizes.clone(),
        collide_plan.explain(&bound.dim_sizes),
        n_certs,
        &cfg,
        &collide_out,
    )
    .expect("NumFit collide");
    let control_fit = NumFit::from_sample_result(
        &control_model.name,
        control_plan.model_hash.to_hex(),
        control_src,
        bound.dim_sizes.clone(),
        control_plan.explain(&bound.dim_sizes),
        1,
        &cfg,
        &control_out,
    )
    .expect("NumFit control");

    // Public `NumFit` must keep user `theta_z` and filter out internal `theta_z_1`.
    assert!(
        colliding_fit
            .param_names
            .iter()
            .all(|n| !n.starts_with("theta_z_1")),
        "internal auxiliary `theta_z_1` leaked into public NumFit param_names: {:?}",
        colliding_fit.param_names
    );
    assert!(
        colliding_fit
            .summaries
            .iter()
            .all(|s| !s.name.starts_with("theta_z_1")),
        "internal auxiliary `theta_z_1` leaked into public NumFit summaries"
    );

    for j in 0..4 {
        let colliding_summary = find_summary(&colliding_fit, &format!("theta_z[{j}]"));
        let control_summary = find_summary(&control_fit, &format!("foo[{j}]"));
        assert!(
            (colliding_summary.mean - 3.0).abs() < 0.2,
            "theta_z[{j}] posterior mean {:.3} should be near 3.0",
            colliding_summary.mean
        );
        assert!(
            (colliding_summary.mean - control_summary.mean).abs() < 1e-11,
            "theta_z[{j}] mean {} != control foo[{j}] mean {}",
            colliding_summary.mean,
            control_summary.mean
        );
        assert!(
            (colliding_summary.sd - control_summary.sd).abs() < 1e-11,
            "theta_z[{j}] sd {} != control foo[{j}] sd {}",
            colliding_summary.sd,
            control_summary.sd
        );
    }

    // LOO must match control model to machine precision (no -81.5 vs -7.1 corruption!).
    let colliding_loo = compute_loo(&colliding_fit, &bound).expect("loo collide");
    let control_loo = compute_loo(&control_fit, &bound).expect("loo control");
    assert!(
        (colliding_loo.elpd_loo - control_loo.elpd_loo).abs() < 1e-11,
        "elpd_loo mismatch: collide={} vs control={}",
        colliding_loo.elpd_loo,
        control_loo.elpd_loo
    );
}

#[test]
fn e2e_collide_emit_pure_and_rng_pass_attach_emits_and_numfit() {
    let pure_emit_src = r"
model collide_emit_pure[J](y: int[J]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(2.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ bernoulli_logit(theta[j])
    }
    emit theta_z = theta + 3.0
}
";
    let rng_emit_src = r"
model collide_emit_rng[J](y: int[J]) {
    mu ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(2.0)
    plate j in J {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ bernoulli_logit(theta[j])
    }
    emit theta_z = normal_rng(theta + 3.0, 0.1)
}
";
    let reg = ModuleRegistry::new();
    let bound = BoundData::new()
        .with_dim("J", 4)
        .with_ints("y", vec![1, 0, 1, 1]);
    let cfg = fast_cfg();

    for (src, name) in [
        (pure_emit_src, "collide_emit_pure"),
        (rng_emit_src, "collide_emit_rng"),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let n_certs = plan.replay_certificates().expect("certs").len();
        assert_eq!(n_certs, 1);
        assert_eq!(plan.non_centerings[0].non_centered_name, "theta_z_1");

        let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind");
        let mut out = sample_posterior(&post, &cfg, &model.name).expect("sample");
        let warnings = attach_emits(&model, &bound, &cfg, &mut out)
            .expect("attach_emits must succeed for `emit theta_z`");
        assert!(warnings.is_empty(), "{name}: {warnings:?}");

        let fit = NumFit::from_sample_result(
            &model.name,
            plan.model_hash.to_hex(),
            src,
            bound.dim_sizes.clone(),
            plan.explain(&bound.dim_sizes),
            n_certs,
            &cfg,
            &out,
        )
        .expect("NumFit");

        assert!(
            fit.param_names.iter().all(|n| !n.starts_with("theta_z_1")),
            "{name}: internal aux leaked into NumFit: {:?}",
            fit.param_names
        );
        for j in 0..4 {
            let s_theta = find_summary(&fit, &format!("theta[{j}]"));
            let s_emit = find_summary(&fit, &format!("theta_z[{j}]"));
            let tol = if name == "collide_emit_pure" {
                1e-12
            } else {
                0.1
            };
            assert!(
                ((s_emit.mean - s_theta.mean) - 3.0).abs() < tol,
                "{name}: emit theta_z[{j}] mean {} vs theta[{j}] mean {} + 3.0",
                s_emit.mean,
                s_theta.mean
            );
        }

        // Structural collision guard: tampering `model.emits` post-compile to match the ACTUAL
        // Pass 5 auxiliary (`theta_z_1`) must still be rejected by `attach_emits`.
        let mut tampered_model = model.clone();
        tampered_model.emits[0].name = "theta_z_1".to_owned();
        let err = attach_emits(&tampered_model, &bound, &cfg, &mut out)
            .expect_err("emit matching actual Pass 5 auxiliary must be rejected");
        assert!(err.contains("emit `theta_z_1`"), "{err}");
    }
}

#[test]
fn e2e_nested_2level_sample_attach_emits_and_numfit() {
    let src = r"
model nested2[H, J](h: index[H][J], y: real[J], sigma: positive[J]) {
    mu ~ normal(0.0, 5.0)
    t1: positive ~ half_normal(5.0)
    t2: positive ~ half_normal(5.0)
    plate g in H {
        v[g] ~ normal(mu, t1)
    }
    plate j in J {
        u[j] ~ normal(v[h[j]], t2)
        observe y[j] ~ normal(u[j], sigma[j])
    }
    emit u_mean = mean(u)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("nested2")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let n_certs = plan.replay_certificates().expect("certs").len();
    assert_eq!(n_certs, 2);

    let bound = BoundData::new()
        .with_dim("H", 3)
        .with_dim("J", 6)
        .with_indices("h", &[0, 0, 1, 1, 2, 2])
        .with_reals("y", vec![-1.2, -0.8, 0.5, 0.9, 2.1, 2.4])
        .with_reals("sigma", vec![0.4, 0.5, 0.3, 0.4, 0.5, 0.6]);
    let cfg = fast_cfg();

    let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind");
    let mut out = sample_posterior(&post, &cfg, &model.name).expect("sample");
    let warnings = attach_emits(&model, &bound, &cfg, &mut out).expect("emits");
    assert!(warnings.is_empty(), "{warnings:?}");

    let fit = NumFit::from_sample_result(
        &model.name,
        plan.model_hash.to_hex(),
        src,
        bound.dim_sizes.clone(),
        plan.explain(&bound.dim_sizes),
        n_certs,
        &cfg,
        &out,
    )
    .expect("NumFit nested2");

    assert!(
        fit.param_names
            .iter()
            .all(|n| !n.starts_with("v_z") && !n.starts_with("u_z")),
        "Pass 5 auxiliaries leaked into NumFit: {:?}",
        fit.param_names
    );
    let u0 = find_summary(&fit, "u[0]");
    let u5 = find_summary(&fit, "u[5]");
    let u_mean = find_summary(&fit, "u_mean");
    let avg_u: f64 = (0..6)
        .map(|j| find_summary(&fit, &format!("u[{j}]")).mean)
        .sum::<f64>()
        / 6.0;
    assert!(u0.mean < u5.mean, "u[0]={} < u[5]={}", u0.mean, u5.mean);
    assert!((u_mean.mean - avg_u).abs() < 1e-12);
}
