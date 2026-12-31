//! End-to-end integration tests for default Cascade sampling + fast inference modes
//! (`optimize`/MAP, `laplace`, `pathfinder`) across Normal-Normal, logistic regression,
//! unknown-scale Jacobian vs penalized-MLE, and Pass 4 collapsed hierarchical models.

use numenomics_lower::{
    InferenceMode, NumFit, PplLaplaceOptions, PplOptimizeOptions, PplPathfinderOptions,
    SampleConfig, attach_emits, laplace_posterior, optimize_posterior, pathfinder_posterior,
    replay_plan_certificates, sample_posterior, sample_reduced_posterior,
};
use numenomics_model::Posterior;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

const NORMAL_KNOWN_SIGMA: &str = r"
model normal_known[N](y: real[N]) {
    mu: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
    emit mu_sq = mu * mu
}
";

const NORMAL_UNKNOWN_SIGMA: &str = r"
model normal_unknown[N](y: real[N]) {
    mu: real ~ normal(0, 100)
    sigma: positive ~ half_normal(100)
    plate i in N {
        observe y[i] ~ normal(mu, sigma)
    }
}
";

const LOGISTIC_REG: &str = r"
model logistic_reg[N](x: real[N], y: int[N]) {
    alpha: real ~ normal(0, 2)
    beta: real ~ normal(0, 2)
    plate i in N {
        observe y[i] ~ bernoulli_logit(alpha + beta * x[i])
    }
    emit p0 = sigmoid(alpha)
}
";

const HIER_COLLAPSED: &str = r"
model hier_schools[J](y: real[J], sigma: positive[J]) {
    mu: real ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate j in J {
        theta[j]: real ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
    emit school_shift = theta - mu
}
";

fn bind_model(
    source: &str,
    data: &BoundData,
) -> (numenomics_model::Model, ReducedPosterior, String, usize) {
    let model = compile_source(source, &ModuleRegistry::new(), None).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let (certs, _) = replay_plan_certificates(&plan).expect("replay certs");
    let explain = plan.explain(&data.dim_sizes);
    let posterior = ReducedPosterior::bind(plan, data).expect("bind");
    (model, posterior, explain, certs.len())
}

fn analytical_normal_known_posterior(y: &[f64], prior_sd: f64, obs_sd: f64) -> (f64, f64, f64) {
    #[allow(clippy::cast_precision_loss)]
    let n = y.len() as f64;
    let sum_y: f64 = y.iter().sum();
    let tau0 = 1.0 / (prior_sd * prior_sd);
    let tau_obs = 1.0 / (obs_sd * obs_sd);
    let tau_post = tau0 + n * tau_obs;
    let var_post = 1.0 / tau_post;
    let mu_post = (tau_obs * sum_y) / tau_post;

    // Exact marginal log-evidence: log p(y) = sum log N(y_i | mu*, obs_sd) + log N(mu* | 0, prior_sd) - log N(mu* | mu_post, sd_post)
    let log_prior_at_mode =
        -0.5 * (2.0 * PI * prior_sd * prior_sd).ln() - 0.5 * (mu_post / prior_sd).powi(2);
    let log_lik_at_mode: f64 = y
        .iter()
        .map(|&yi| {
            -0.5 * (2.0 * PI * obs_sd * obs_sd).ln() - 0.5 * ((yi - mu_post) / obs_sd).powi(2)
        })
        .sum();
    let log_post_at_mode = -0.5 * (2.0 * PI * var_post).ln();
    let log_z = log_prior_at_mode + log_lik_at_mode - log_post_at_mode;
    (mu_post, var_post.sqrt(), log_z)
}

#[test]
#[allow(clippy::too_many_lines)]
fn default_sample_runs_cascade_on_normal_and_pass4_hierarchical() {
    let y = vec![2.5, 3.1, 2.8, 3.4, 2.9, 3.3, 2.7, 3.3];
    let (mu_exact, sd_exact, _) = analytical_normal_known_posterior(&y, 2.0, 1.0);
    let data = BoundData::new().with_dim("N", y.len()).with_reals("y", y);
    let (model, posterior, explain, n_certs) = bind_model(NORMAL_KNOWN_SIGMA, &data);

    let cfg = SampleConfig {
        n_chains: 4,
        n_warmup: 200,
        n_draws: 250,
        seed: 101,
    };
    let (mut out, meta) = sample_reduced_posterior(
        &posterior,
        Some(&data),
        &cfg,
        &model.name,
        InferenceMode::Cascade,
    )
    .expect("cascade sample");
    assert_eq!(meta.engine, "cascade");
    assert!(meta.route.is_some());
    assert_ne!(meta.route.as_deref(), Some("Nuts"));
    assert!(meta.n_evals.unwrap_or(0) > 0);

    let warnings = attach_emits(&model, &data, &cfg, &mut out).expect("attach_emits");
    assert!(
        warnings.is_empty(),
        "unexpected emit warnings: {warnings:?}"
    );

    let fit = NumFit::from_sample_result(
        &model.name,
        posterior.plan().model_hash.to_hex(),
        NORMAL_KNOWN_SIGMA,
        data.dim_sizes.clone(),
        explain,
        n_certs,
        &cfg,
        &out,
    )
    .expect("numfit")
    .with_engine_meta(&meta);
    assert_eq!(fit.engine.as_deref(), Some("cascade"));

    let mu_sum = fit
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("mu summary");
    assert!(
        (mu_sum.mean - mu_exact).abs() < 0.08,
        "Cascade mean {} vs exact {mu_exact}",
        mu_sum.mean
    );
    assert!(
        (mu_sum.sd - sd_exact).abs() < 0.08,
        "Cascade sd {} vs exact {sd_exact}",
        mu_sum.sd
    );
    assert!(
        fit.summaries.iter().any(|s| s.name == "mu_sq"),
        "emit mu_sq must be attached"
    );

    // Explicit NUTS mode remains selectable and agrees with Cascade.
    let (nuts_out, nuts_meta) = sample_reduced_posterior(
        &posterior,
        Some(&data),
        &cfg,
        &model.name,
        InferenceMode::Nuts,
    )
    .expect("nuts sample");
    assert_eq!(nuts_meta.engine, "nuts");
    assert_eq!(nuts_meta.route.as_deref(), Some("Nuts"));
    let nuts_mu = nuts_out
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("nuts mu");
    assert!((nuts_mu.mean - mu_exact).abs() < 0.1);

    // Pass 4 collapsed hierarchical model: default `sample_posterior` runs Cascade + reconstructs theta[0..J].
    let h_data = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![2.0, -1.0, 4.0, 1.0])
        .with_reals("sigma", vec![1.0, 1.0, 1.0, 1.0]);
    let (h_model, h_post, _, h_certs) = bind_model(HIER_COLLAPSED, &h_data);
    assert!(h_certs >= 1, "Pass 4 should emit a verified certificate");
    assert!(
        h_post.layout().total_dim < 6,
        "Pass 4 should collapse theta[0..4]"
    );
    let mut h_out = sample_posterior(&h_post, &cfg, &h_model.name).expect("sample_posterior");
    let h_warn = attach_emits(&h_model, &h_data, &cfg, &mut h_out).expect("attach_emits");
    assert_eq!(h_warn, Vec::<String>::new());
    assert!(h_out.summaries.iter().any(|s| s.name == "theta[0]"));
    assert!(h_out.summaries.iter().any(|s| s.name == "theta[3]"));
    assert!(h_out.summaries.iter().any(|s| s.name == "school_shift[0]"));
    let h_mu = h_out
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("hier mu");
    assert!(
        (h_mu.mean - 1.5).abs() < 0.5,
        "hierarchical mu mean {} should be near 1.5",
        h_mu.mean
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn optimize_finds_exact_map_on_normal_logistic_and_jacobian_toggle() {
    // 1. Normal-Normal exact analytical mode
    let y = vec![2.5, 3.1, 2.8, 3.4, 2.9, 3.3, 2.7, 3.3];
    let (mu_exact, _, _) = analytical_normal_known_posterior(&y, 2.0, 1.0);
    let data = BoundData::new().with_dim("N", y.len()).with_reals("y", y);
    let (model, posterior, _, n_certs) = bind_model(NORMAL_KNOWN_SIGMA, &data);
    let opt = optimize_posterior(
        &model,
        &posterior,
        &data,
        n_certs,
        &PplOptimizeOptions::default(),
    )
    .expect("optimize normal");
    assert!(opt.converged, "Normal-Normal MAP must converge");
    assert!(
        opt.grad_norm < 1e-6,
        "grad_norm {} must be < 1e-6",
        opt.grad_norm
    );
    let mu_hat = opt.params["mu"][0];
    assert!(
        (mu_hat - mu_exact).abs() < 1e-8,
        "MAP {mu_hat} vs exact {mu_exact}"
    );
    let mu_sq = opt.emits["mu_sq"][0];
    assert!((mu_sq - mu_hat * mu_hat).abs() < 1e-8);

    // 2. Logistic regression exact MAP (verify stationarity gradient == 0 analytically)
    let x = vec![-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let y_bin = vec![0i64, 0, 0, 0, 1, 0, 1, 1, 1, 1];
    let l_data = BoundData::new()
        .with_dim("N", x.len())
        .with_reals("x", x.clone())
        .with_ints("y", y_bin.clone());
    let (l_model, l_post, _, l_certs) = bind_model(LOGISTIC_REG, &l_data);
    let l_opt = optimize_posterior(
        &l_model,
        &l_post,
        &l_data,
        l_certs,
        &PplOptimizeOptions::default(),
    )
    .expect("optimize logistic");
    assert!(l_opt.converged, "logistic MAP must converge");
    assert!(
        l_opt.grad_norm < 1e-6,
        "logistic grad_norm {} must be < 1e-6",
        l_opt.grad_norm
    );
    let alpha_hat = l_opt.params["alpha"][0];
    let beta_hat = l_opt.params["beta"][0];
    let mut g_a = -alpha_hat / 4.0;
    let mut g_b = -beta_hat / 4.0;
    for (&xi, &yi) in x.iter().zip(&y_bin) {
        let prob = 1.0 / (1.0 + (-(alpha_hat + beta_hat * xi)).exp());
        #[allow(clippy::cast_precision_loss)]
        let resid = yi as f64 - prob;
        g_a += resid;
        g_b += resid * xi;
    }
    assert!(
        g_a.hypot(g_b) < 1e-6,
        "analytic logistic gradient ({g_a}, {g_b}) must vanish at MAP"
    );
    let p0 = l_opt.emits["p0"][0];
    assert!((p0 - 1.0 / (1.0 + (-alpha_hat).exp())).abs() < 1e-10);

    // 3. `jacobian = true` (unconstrained MAP) vs `jacobian = false` (constrained penalized MLE)
    let y_s = vec![0.0, 2.0, 4.0, 6.0];
    let u_data = BoundData::new()
        .with_dim("N", y_s.len())
        .with_reals("y", y_s);
    let (u_model, u_post, _, u_certs) = bind_model(NORMAL_UNKNOWN_SIGMA, &u_data);
    let opt_jac = optimize_posterior(
        &u_model,
        &u_post,
        &u_data,
        u_certs,
        &PplOptimizeOptions {
            jacobian: true,
            ..PplOptimizeOptions::default()
        },
    )
    .expect("optimize with jacobian=true");
    let opt_nojac = optimize_posterior(
        &u_model,
        &u_post,
        &u_data,
        u_certs,
        &PplOptimizeOptions {
            jacobian: false,
            ..PplOptimizeOptions::default()
        },
    )
    .expect("optimize with jacobian=false");
    assert!(opt_jac.converged && opt_jac.grad_norm < 1e-6);
    assert!(opt_nojac.converged && opt_nojac.grad_norm < 1e-6);
    // For y = [0, 2, 4, 6]: mean = 3, RSS = 9 + 1 + 1 + 9 = 20.
    // With nearly flat prior (sd=100):
    //   jacobian=false (constrained MLE): sigma_hat ≈ sqrt(RSS / n) = sqrt(5) ≈ 2.236
    //   jacobian=true  (log-sigma MAP):   sigma_hat ≈ sqrt(RSS / (n - 1)) = sqrt(20/3) ≈ 2.582
    let sigma_mle = opt_nojac.params["sigma"][0];
    let sigma_map = opt_jac.params["sigma"][0];
    assert!(
        (sigma_mle - 5.0_f64.sqrt()).abs() < 0.01,
        "penalized MLE sigma={sigma_mle} expected ~{}",
        5.0_f64.sqrt()
    );
    assert!(
        (sigma_map - (20.0_f64 / 3.0).sqrt()).abs() < 0.01,
        "unconstrained MAP sigma={sigma_map} expected ~{}",
        (20.0_f64 / 3.0).sqrt()
    );
    assert!(sigma_map > sigma_mle + 0.25);
}

#[test]
fn laplace_matches_exact_gaussian_moments_log_z_and_pass4_reconstruction() {
    // 1. Normal-Normal: exact mean, sd, log_det_cov, and laplace_log_z!
    let y = vec![2.5, 3.1, 2.8, 3.4, 2.9, 3.3, 2.7, 3.3];
    let (mu_exact, sd_exact, log_z_exact) = analytical_normal_known_posterior(&y, 2.0, 1.0);
    let data = BoundData::new().with_dim("N", y.len()).with_reals("y", y);
    let (model, posterior, explain, n_certs) = bind_model(NORMAL_KNOWN_SIGMA, &data);

    let (fit, meta, warnings) = laplace_posterior(
        &model,
        NORMAL_KNOWN_SIGMA,
        &posterior,
        &data,
        explain,
        n_certs,
        &PplLaplaceOptions {
            n_draws: 4000,
            seed: 42,
            ..PplLaplaceOptions::default()
        },
    )
    .expect("laplace normal");
    assert_eq!(warnings, Vec::<String>::new());
    assert_eq!(meta.engine, "laplace");
    assert_eq!(fit.engine.as_deref(), Some("laplace"));
    assert_eq!(meta.converged, Some(true));
    assert!(meta.grad_norm.unwrap() < 1e-6);

    let log_det_exact = 2.0 * sd_exact.ln();
    assert!(
        (meta.log_det_cov.unwrap() - log_det_exact).abs() < 1e-5,
        "log_det_cov {} vs exact {log_det_exact}",
        meta.log_det_cov.unwrap()
    );
    assert!(
        (meta.laplace_log_z.unwrap() - log_z_exact).abs() < 1e-5,
        "laplace_log_z {} vs exact {log_z_exact}",
        meta.laplace_log_z.unwrap()
    );
    assert_eq!(fit.laplace_log_z, meta.laplace_log_z);

    let mu_sum = fit
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("mu summary");
    assert!((mu_sum.mean - mu_exact).abs() < 0.03);
    assert!((mu_sum.sd - sd_exact).abs() < 0.03);
    assert!(fit.summaries.iter().any(|s| s.name == "mu_sq"));

    // 2. Pass 4 collapsed hierarchical model: reconstructs theta[0..J] + emits!
    let h_data = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![2.0, -1.0, 4.0, 1.0])
        .with_reals("sigma", vec![1.0, 1.0, 1.0, 1.0]);
    let (h_model, h_post, h_explain, h_certs) = bind_model(HIER_COLLAPSED, &h_data);
    let (h_fit, h_meta, h_warn) = laplace_posterior(
        &h_model,
        HIER_COLLAPSED,
        &h_post,
        &h_data,
        h_explain,
        h_certs,
        &PplLaplaceOptions {
            n_draws: 500,
            seed: 99,
            ..PplLaplaceOptions::default()
        },
    )
    .expect("laplace hier");
    assert_eq!(h_warn, Vec::<String>::new());
    assert!(h_meta.laplace_log_z.unwrap().is_finite());
    assert!(h_meta.log_det_cov.unwrap().is_finite());
    assert_eq!(h_fit.draws.len(), 500);
    assert!(h_fit.param_names.iter().any(|n| n == "theta[0]"));
    assert!(h_fit.param_names.iter().any(|n| n == "theta[3]"));
    assert!(h_fit.param_names.iter().any(|n| n == "school_shift[0]"));
    assert!(
        h_fit
            .draws
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()))
    );
}

#[test]
fn pathfinder_produces_finite_draws_pareto_k_and_pass4_reconstruction() {
    // 1. Normal-Normal
    let y = vec![2.5, 3.1, 2.8, 3.4, 2.9, 3.3, 2.7, 3.3];
    let (mu_exact, sd_exact, _) = analytical_normal_known_posterior(&y, 2.0, 1.0);
    let data = BoundData::new().with_dim("N", y.len()).with_reals("y", y);
    let (model, posterior, explain, n_certs) = bind_model(NORMAL_KNOWN_SIGMA, &data);

    let (fit, meta, warnings) = pathfinder_posterior(
        &model,
        NORMAL_KNOWN_SIGMA,
        &posterior,
        &data,
        explain,
        n_certs,
        &PplPathfinderOptions {
            n_paths: 4,
            n_draws: 1000,
            seed: 77,
            ..PplPathfinderOptions::default()
        },
    )
    .expect("pathfinder normal");
    assert_eq!(warnings, Vec::<String>::new());
    assert_eq!(meta.engine, "pathfinder");
    assert_eq!(fit.engine.as_deref(), Some("pathfinder"));
    let k_hat = meta.pareto_k.expect("pareto_k");
    assert!(k_hat.is_finite(), "pareto_k must be finite, got {k_hat}");
    assert!(
        k_hat < 0.7,
        "Normal-Normal pareto_k should be < 0.7, got {k_hat}"
    );
    assert!(meta.elbo.unwrap().is_finite());
    assert_eq!(fit.draws.len(), 1000);
    let mu_sum = fit
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("mu summary");
    assert!(
        (mu_sum.mean - mu_exact).abs() < 0.1,
        "Pathfinder mean {} vs exact {mu_exact}",
        mu_sum.mean
    );
    assert!(
        (mu_sum.sd - sd_exact).abs() < 0.1,
        "Pathfinder sd {} vs exact {sd_exact}",
        mu_sum.sd
    );
    assert!(fit.summaries.iter().any(|s| s.name == "mu_sq"));

    // 2. Pass 4 collapsed hierarchical model: reconstructs theta[0..J] + emits!
    let h_data = BoundData::new()
        .with_dim("J", 4)
        .with_reals("y", vec![2.0, -1.0, 4.0, 1.0])
        .with_reals("sigma", vec![1.0, 1.0, 1.0, 1.0]);
    let (h_model, h_post, h_explain, h_certs) = bind_model(HIER_COLLAPSED, &h_data);
    let (h_fit, h_meta, h_warn) = pathfinder_posterior(
        &h_model,
        HIER_COLLAPSED,
        &h_post,
        &h_data,
        h_explain,
        h_certs,
        &PplPathfinderOptions {
            n_paths: 4,
            n_draws: 400,
            seed: 88,
            ..PplPathfinderOptions::default()
        },
    )
    .expect("pathfinder hier");
    assert_eq!(h_warn, Vec::<String>::new());
    assert!(h_meta.pareto_k.unwrap().is_finite());
    assert_eq!(h_fit.draws.len(), 400);
    assert!(h_fit.param_names.iter().any(|n| n == "theta[0]"));
    assert!(h_fit.param_names.iter().any(|n| n == "theta[3]"));
    assert!(h_fit.param_names.iter().any(|n| n == "school_shift[0]"));
    assert!(
        h_fit
            .draws
            .iter()
            .all(|row| row.iter().all(|v| v.is_finite()))
    );
}

#[test]
fn laplace_always_includes_bijector_jacobian_on_positive_param_and_preserves_hessian_meta() {
    // Gamma(3, 1) on positive support:
    // - Constrained mode (jacobian = false): (3 - 1) / 1 = 2.0
    // - Unconstrained log-space MAP (jacobian = true): exp(u*) = 3.0, log_det_cov = -ln(3)
    const GAMMA_POS: &str = r"
model gamma_pos() {
    sigma: positive ~ gamma(3.0, 1.0)
}
";
    let data = BoundData::new();
    let (model, posterior, explain, n_certs) = bind_model(GAMMA_POS, &data);

    let opt_mle = optimize_posterior(
        &model,
        &posterior,
        &data,
        n_certs,
        &PplOptimizeOptions {
            jacobian: false,
            ..PplOptimizeOptions::default()
        },
    )
    .expect("optimize mle");
    let opt_map = optimize_posterior(
        &model,
        &posterior,
        &data,
        n_certs,
        &PplOptimizeOptions {
            jacobian: true,
            ..PplOptimizeOptions::default()
        },
    )
    .expect("optimize map");
    assert!((opt_mle.params["sigma"][0] - 2.0).abs() < 1e-6);
    assert!((opt_map.params["sigma"][0] - 3.0).abs() < 1e-6);

    let (fit, meta, warnings) = laplace_posterior(
        &model,
        GAMMA_POS,
        &posterior,
        &data,
        explain,
        n_certs,
        &PplLaplaceOptions {
            n_draws: 4000,
            seed: 42,
            ..PplLaplaceOptions::default()
        },
    )
    .expect("laplace gamma");
    assert_eq!(warnings, Vec::<String>::new());
    assert_eq!(meta.converged, Some(true));
    assert_eq!(meta.hessian_regularized, Some(false));
    assert!(meta.hessian_method.is_some());
    // Log-density at mode must match unconstrained MAP (jacobian=true), not MLE (jacobian=false)
    assert!(
        (meta.log_density_mode.unwrap() - opt_map.log_density).abs() < 1e-7,
        "Laplace must include bijector Jacobian: mode logp {} vs MAP {}",
        meta.log_density_mode.unwrap(),
        opt_map.log_density
    );
    // Exact covariance in u = log(sigma): Var(u) = 1/3 => log_det_cov = -ln(3)
    assert!(
        (meta.log_det_cov.unwrap() + 3.0_f64.ln()).abs() < 1e-5,
        "log_det_cov {} vs -ln(3) {}",
        meta.log_det_cov.unwrap(),
        -3.0_f64.ln()
    );
    // Median of exp(N(ln 3, 1/3)) is 3.0 (not 2.0)
    let sigma_sum = fit
        .summaries
        .iter()
        .find(|s| s.name == "sigma")
        .expect("sigma summary");
    assert!(
        (sigma_sum.q50 - 3.0).abs() < 0.15,
        "Laplace median {} should center at unconstrained MAP 3.0, not MLE 2.0",
        sigma_sum.q50
    );
    // Verify hessian_method and hessian_regularized survive NumFit JSON round-trip
    assert_eq!(fit.hessian_method, meta.hessian_method);
    assert_eq!(fit.hessian_regularized, Some(false));
    let json_text = fit.to_json_string().expect("serialize");
    let reloaded = NumFit::from_json_str(&json_text).expect("deserialize");
    assert_eq!(reloaded.hessian_method, meta.hessian_method);
    assert_eq!(reloaded.hessian_regularized, Some(false));
    assert_eq!(reloaded.laplace_log_z, meta.laplace_log_z);
}

#[test]
fn laplace_withholds_log_z_on_unnormalized_potential_model() {
    // Arbitrary `potential +=` term => NormalizationProvenance::Unknown => laplace_log_z must be None
    const UNNORM: &str = r"
model unnorm_pot() {
    mu: real ~ normal(0, 2)
    potential += -0.5 * (mu - 3.0) * (mu - 3.0)
}
";
    let data = BoundData::new();
    let (model, posterior, explain, n_certs) = bind_model(UNNORM, &data);
    let (fit, meta, _) = laplace_posterior(
        &model,
        UNNORM,
        &posterior,
        &data,
        explain,
        n_certs,
        &PplLaplaceOptions {
            n_draws: 200,
            seed: 17,
            ..PplLaplaceOptions::default()
        },
    )
    .expect("laplace unnorm");
    assert_eq!(meta.converged, Some(true));
    assert_eq!(meta.hessian_regularized, Some(false));
    assert!(meta.hessian_method.is_some());
    assert!(meta.log_det_cov.unwrap().is_finite());
    assert!(
        meta.laplace_log_z.is_none(),
        "laplace_log_z must be None on unnormalized potential model, got {:?}",
        meta.laplace_log_z
    );
    assert!(fit.laplace_log_z.is_none());
    assert_eq!(fit.hessian_method, meta.hessian_method);
    assert_eq!(fit.hessian_regularized, Some(false));
}

#[test]
fn cascade_warmup_accounting_forwards_budget_and_records_actual_warmup() {
    let x = vec![-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let y_bin = vec![0i64, 0, 0, 0, 1, 0, 1, 1, 1, 1];
    let data = BoundData::new()
        .with_dim("N", x.len())
        .with_reals("x", x)
        .with_ints("y", y_bin);
    let (model, posterior, explain, n_certs) = bind_model(LOGISTIC_REG, &data);

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 120,
        n_draws: 80,
        seed: 55,
    };
    let (out, meta) = sample_reduced_posterior(
        &posterior,
        Some(&data),
        &cfg,
        &model.name,
        InferenceMode::Cascade,
    )
    .expect("cascade logistic");
    assert_eq!(meta.engine, "cascade");
    let actual_warmup = meta.warmup_draws.expect("warmup_draws recorded");
    assert!(
        meta.warmup_evals.unwrap_or(0) > 0,
        "Cascade warmup_evals must be recorded"
    );
    // Logistic regression runs AdaptiveWalnuts (non-constant Hessian), so executed warmup
    // transitions must be positive and bounded by the forwarded budget floor (>= 200) plus
    // any capped disagreement extensions.
    if meta.route.as_deref() == Some("AdaptiveWalnuts") {
        assert!(
            actual_warmup > 0 && actual_warmup <= 200,
            "expected positive executed warmup transitions <= 200, got {actual_warmup}"
        );
    }

    let fit = NumFit::from_sample_result(
        &model.name,
        posterior.plan().model_hash.to_hex(),
        LOGISTIC_REG,
        data.dim_sizes.clone(),
        explain,
        n_certs,
        &cfg,
        &out,
    )
    .expect("numfit")
    .with_engine_meta(&meta);
    assert_eq!(
        fit.warmup, actual_warmup,
        "persisted NumFit.warmup must match actual executed Cascade warmup draws"
    );
    assert_eq!(fit.warmup_evals, meta.warmup_evals);
}

#[test]
fn dynamic_bound_jacobian_exclusion_matches_analytic_gradient() {
    use numenomics_model::Outcome;
    use numenomics_passes::ReducedScratch;

    const DYN_BOUND: &str = r"
model dyn_bound() {
    a: real ~ normal(0, 2)
    b: lower(a) ~ normal(a + 2, 1)
}
";
    let data = BoundData::new();
    let (model, posterior, _, n_certs) = bind_model(DYN_BOUND, &data);
    let mut scratch = ReducedScratch::default();
    let mut grad = vec![0.0_f64; 2];

    for q in [[0.3, 0.7], [-1.1, 0.2], [1.4, -0.5]] {
        let Outcome::Finite(lp0) =
            posterior.eval_value_grad_with_jacobian(&q, &mut grad, &mut scratch, false)
        else {
            panic!("expected finite constrained log-density at {q:?}");
        };
        assert!(lp0.is_finite());

        // Compare exact reverse-mode AD gradient against high-precision central FD
        let h = 1e-6;
        let mut g_tmp = vec![0.0_f64; 2];
        for j in 0..2 {
            let mut qp = q;
            qp[j] += h;
            let Outcome::Finite(lp_hi) =
                posterior.eval_value_grad_with_jacobian(&qp, &mut g_tmp, &mut scratch, false)
            else {
                panic!("finite hi");
            };
            qp[j] = q[j] - h;
            let Outcome::Finite(lp_lo) =
                posterior.eval_value_grad_with_jacobian(&qp, &mut g_tmp, &mut scratch, false)
            else {
                panic!("finite lo");
            };
            let fd = (lp_hi - lp_lo) / (2.0 * h);
            assert!(
                (grad[j] - fd).abs() < 1e-8,
                "dynamic-bound jacobian=false grad[{j}] at {q:?}: analytic={} vs fd={fd}",
                grad[j]
            );
        }
    }

    // Penalized MLE (jacobian=false): mode of normal(0, 2) * normal(b | a + 2, 1) is (a=0, b=2)
    let opt_mle = optimize_posterior(
        &model,
        &posterior,
        &data,
        n_certs,
        &PplOptimizeOptions {
            jacobian: false,
            ..PplOptimizeOptions::default()
        },
    )
    .expect("optimize dynamic bound mle");
    assert!(opt_mle.converged && opt_mle.grad_norm < 1e-6);
    assert!((opt_mle.params["a"][0]).abs() < 1e-6);
    assert!((opt_mle.params["b"][0] - 2.0).abs() < 1e-6);
}

#[test]
fn native_num_uncollapsed_poisson_gp_routes_to_ess_asis_and_excludes_invalid_cases() {
    const POISSON_GP_SRC: &str = r"
model poisson_gp[N](x: real[N], log_ext: real[N], y: int[N]) {
    amp: positive ~ log_normal(-0.7, 0.5)
    ell: positive ~ log_normal(-0.4, 0.6)
    k_cov = matern32(x, amp, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ poisson_log(log_ext[i] + f[i])
    }
}
";
    const TRUNC_GP_SRC: &str = r"
model trunc_gp[N](x: real[N], log_ext: real[N], y: int[N]) {
    amp: positive ~ log_normal(-0.7, 0.5) | trunc(0.05, 10.0)
    ell: positive ~ log_normal(-0.4, 0.6)
    k_cov = matern32(x, amp, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ poisson_log(log_ext[i] + f[i])
    }
}
";
    // Positive case: N = 8 >= 4, non-Gaussian PoissonLog likelihood -> ModelGraph detects
    // `ess_asis_gp`, certifies against `ReducedCascadeTarget`, passes `mean_f_lik_evals <= 7.5`,
    // and populates `EngineMeta.route = Some("EssAsis")`.
    let n = 8_usize;
    let x: Vec<f64> = (0..8_u32).map(|i| f64::from(i) * 0.35).collect();
    let log_ext = vec![0.0_f64; n];
    let y: Vec<i64> = vec![1, 2, 1, 3, 2, 2, 1, 2];
    let data = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("log_ext", log_ext)
        .with_ints("y", y);
    let (_model, posterior, _, _) = bind_model(POISSON_GP_SRC, &data);
    let mg = posterior
        .build_model_graph(&data, "num")
        .expect("uncollapsed Poisson GP must build ModelGraph");
    assert!(
        mg.ess_asis_gp().is_some() && mg.has_verified_ess_asis_gp(),
        "expected compiler-verified ModelGraph::ess_asis_gp to be structurally detected"
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 200,
        n_draws: 200,
        seed: 42,
    };
    let (out, meta) = sample_reduced_posterior(
        &posterior,
        Some(&data),
        &cfg,
        "poisson_gp",
        InferenceMode::Cascade,
    )
    .expect("sample uncollapsed Poisson GP via Cascade");
    assert_eq!(meta.engine, "cascade");
    assert_eq!(meta.route.as_deref(), Some("EssAsis"));
    assert_eq!(out.divergences, 0);
    assert_eq!(meta.warmup_draws, Some(200));
    let mf = meta
        .mean_f_lik_evals
        .expect("EngineMeta::mean_f_lik_evals should be populated");
    assert!(
        mf.is_finite() && mf <= 7.5,
        "unexpected mean_f_lik_evals={mf}"
    );
    assert!(meta.laplace_log_z.is_none());

    // Negative control 1: dim_f = 3 < 4 is structurally excluded.
    let small_data = BoundData::new()
        .with_dim("N", 3)
        .with_reals("x", vec![0.0, 0.5, 1.0])
        .with_reals("log_ext", vec![0.0, 0.0, 0.0])
        .with_ints("y", vec![1, 2, 1]);
    let (_, small_post, _, _) = bind_model(POISSON_GP_SRC, &small_data);
    let small_mg = small_post
        .build_model_graph(&small_data, "num")
        .expect("small ModelGraph");
    assert!(
        small_mg.ess_asis_gp().is_none(),
        "dim_f=3 < 4 must be structurally excluded from ESS+ASIS"
    );

    // Negative control 2: unsupported distribution modifier (`trunc`) is excluded.
    let (_, trunc_post, _, _) = bind_model(TRUNC_GP_SRC, &data);
    let trunc_mg = trunc_post
        .build_model_graph(&data, "num")
        .expect("truncated ModelGraph");
    assert!(
        trunc_mg.ess_asis_gp().is_none(),
        "model with truncated modifier must be structurally excluded from ESS+ASIS"
    );

    // Negative control 3: mutating `ModelGraph` metadata post-verification invalidates fingerprint.
    let mut tampered_mg = mg.clone();
    assert!(tampered_mg.has_verified_ess_asis_gp());
    tampered_mg.requires_affine_peel = true;
    assert!(
        !tampered_mg.has_verified_ess_asis_gp(),
        "mutating ModelGraph after verification must immediately invalidate ESS+ASIS provenance"
    );
}
