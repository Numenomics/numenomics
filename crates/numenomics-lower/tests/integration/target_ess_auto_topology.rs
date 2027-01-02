//! End-to-end `.num` model integration tests for `#392` Part 2 (`target_ess` auto-topology engine).

use numenomics_lower::{
    NumFit, SampleOptions, TargetEssConfig, TargetEssExtensionMode, TargetEssReceiptTag,
    TargetEssTopology, TargetEssTopologyPreference, attach_emits, parse_bound_data_str,
    replay_plan_certificates, sample_reduced_posterior_with_options,
};
use numenomics_passes::{CompileOptions, ReducedPosterior, compile_plan_for_data};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};

#[test]
fn hierarchical_num_model_target_ess_400_achieves_zero_bias_and_accurate_moments() {
    let source = r"
model hier_target_ess[G, N](
    group: index[G][N],
    y: real[N],
) {
    mu: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    theta: real[G] ~ normal(mu, tau)
    plate i in N {
        observe y[i] ~ normal(theta[group[i]], 1.0)
    }
}
";
    let data_json = r#"{
        "G": 4,
        "N": 16,
        "group": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
        "y": [1.8, 2.2, 1.9, 2.1, -1.2, -0.8, -1.1, -0.9, 0.4, 0.6, 0.5, 0.5, 3.1, 2.9, 3.2, 2.8]
    }"#;

    let canonical = format_source(source).expect("format source");
    let model = compile_source(&canonical, &ModuleRegistry::new(), None).expect("compile");
    let bound = parse_bound_data_str(data_json, &model).expect("bind data");
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .expect("compile plan");
    let (certs, _) = replay_plan_certificates(&plan).expect("replay certs");
    let explain = plan.explain(&bound.dim_sizes);
    let model_hash = plan.model_hash.to_hex();
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind posterior");

    let opts = SampleOptions {
        n_chains: 4,
        n_warmup: 200,
        n_draws: 200,
        seed: 42,
        target_ess: Some(400),
        ..SampleOptions::default()
    };

    let (mut output, meta) =
        sample_reduced_posterior_with_options(&posterior, Some(&bound), &opts, &model.name)
            .expect("sample with target_ess=400");
    let base_cfg = opts.to_sample_config();
    let effective_cfg = meta.effective_sample_config(&base_cfg);
    attach_emits(&model, &bound, &effective_cfg, &mut output).expect("attach emits");

    let fit = NumFit::from_sample_result(
        &model.name,
        model_hash,
        canonical,
        bound.dim_sizes.clone(),
        explain,
        certs.len(),
        &effective_cfg,
        &output,
    )
    .expect("build NumFit")
    .with_engine_meta(&meta);

    let receipt = fit
        .target_ess_receipt
        .as_ref()
        .expect("NumFit must carry target_ess_receipt");
    assert_eq!(receipt.target_ess, 400);
    assert_eq!(
        receipt.receipt_tag,
        TargetEssReceiptTag::ZeroBiasPrecommitted
    );
    assert!(receipt.gate_passed);
    assert!(
        receipt.target_reached,
        "expected hierarchical model to reach target_ess=400: min_ess={}, max_rhat={}",
        receipt.achieved_min_ess, receipt.achieved_max_rhat
    );
    assert!(receipt.achieved_min_ess >= 400.0);
    assert!(receipt.achieved_max_rhat <= 1.01);

    // Check posterior mean accuracy on `mu` (group means are ~2.0, -1.0, 0.5, 3.0 -> grand mean ~1.125).
    let mu_summary = fit
        .summaries
        .iter()
        .find(|s| s.name == "mu")
        .expect("mu summary");
    assert!(
        (mu_summary.mean - 1.1).abs() < 0.6,
        "mu posterior mean out of expected range: {}",
        mu_summary.mean
    );
    assert!(mu_summary.sd > 0.2 && mu_summary.sd < 2.0);
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn lockstep_w4_superchains_num_model_target_ess_400_achieves_nested_rhat_and_moments() {
    // 6-parameter logistic regression `.num` model (4-wide CompiledDensity eligible, unimodal,
    // smooth, dim = 6 >= 4 -> Auto selects LockstepW4Mams with 2 x 4 = 8 chains!).
    let source = r"
model logreg6[N, P](
    X: real[N, P],
    y: int[N],
) {
    alpha: real ~ normal(0.0, 2.0)
    beta: real[P] ~ normal(0.0, 2.0)
    eta = alpha + X @ beta
    plate i in N {
        observe y[i] ~ bernoulli_logit(eta[i])
    }
}
";
    // Deterministic 40-row dataset with P=5 predictors (dim = 6).
    let mut x_rows = Vec::new();
    let mut ys = Vec::new();
    let true_beta = [0.8, -0.6, 0.4, -0.3, 0.5];
    let true_alpha = 0.2;
    let mut state: u64 = 1_234_567;
    let mut next_f64 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let u = ((state >> 33) as f64) / f64::from(u32::MAX);
        2.0 * u - 1.0
    };
    for _ in 0..40 {
        let row: Vec<f64> = (0..5).map(|_| next_f64()).collect();
        let eta: f64 = true_alpha
            + row
                .iter()
                .zip(true_beta.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
        let p = 1.0 / (1.0 + (-eta).exp());
        let u = f64::midpoint(next_f64(), 1.0);
        ys.push(i64::from(u < p));
        x_rows.push(row);
    }
    let data_json = serde_json::json!({ "N": 40, "P": 5, "X": x_rows, "y": ys }).to_string();

    let canonical = format_source(source).expect("format source");
    let model = compile_source(&canonical, &ModuleRegistry::new(), None).expect("compile");
    let bound = parse_bound_data_str(&data_json, &model).expect("bind data");
    let plan = compile_plan_for_data(&model, CompileOptions::default(), Some(&bound))
        .expect("compile plan");
    let _ = replay_plan_certificates(&plan).expect("replay certs");
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind posterior");

    let te_cfg = TargetEssConfig {
        target_ess: 400,
        topology: TargetEssTopologyPreference::Auto,
        extension_mode: TargetEssExtensionMode::DiscardAndDouble,
        // Unbiased independent post-commit draw across 6 parameters uses an explicit 1.6x
        // pre-commit safety margin to clear `min_ess >= 400` deterministically across CPU FMA rounding.
        safety_x1000: 1600,
        n_superchains: Some(2),
        force_avx2_eligible: true,
        ..TargetEssConfig::default()
    };
    let opts = SampleOptions {
        n_chains: 8,
        n_warmup: 200,
        n_draws: 200,
        seed: 77,
        target_ess: Some(400),
        target_ess_config: Some(te_cfg),
        ..SampleOptions::default()
    };

    let (output, meta) =
        sample_reduced_posterior_with_options(&posterior, Some(&bound), &opts, &model.name)
            .expect("sample lockstep W=4 superchains");
    let receipt = meta
        .target_ess_receipt
        .as_ref()
        .expect("target_ess_receipt must be populated");

    assert_eq!(receipt.chosen_topology, TargetEssTopology::LockstepW4Mams);
    assert_eq!(receipt.n_superchains, 2);
    assert_eq!(receipt.lanes_per_superchain, 4);
    assert_eq!(receipt.n_chains, 8);
    assert!(receipt.used_nested_rhat);
    assert_eq!(
        receipt.receipt_tag,
        TargetEssReceiptTag::ZeroBiasPrecommitted
    );
    assert!(receipt.gate_passed);
    assert!(
        receipt.target_reached,
        "expected 2x4 lockstep MAMS superchains to reach target_ess=400: min_ess={}, nested_rhat={}",
        receipt.achieved_min_ess, receipt.achieved_max_rhat
    );
    assert!(receipt.achieved_min_ess >= 400.0);
    assert!(receipt.achieved_max_rhat <= 1.01);
    assert_eq!(
        output.total_draws,
        receipt.n_chains * usize::try_from(receipt.committed_horizon).unwrap()
    );

    // Every parameter summary must be finite and have reasonable posterior uncertainty.
    for s in &output.summaries {
        assert!(s.mean.is_finite(), "non-finite mean for {}", s.name);
        assert!(
            s.sd.is_finite() && s.sd > 0.05 && s.sd < 3.0,
            "unexpected sd for {}: {}",
            s.name,
            s.sd
        );
    }
}
