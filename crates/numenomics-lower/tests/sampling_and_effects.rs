//! Sampling, fused GLMM, and effect-handler integration tests:
//! 1. Canonical hierarchical schools `.num` model (`10,003 -> 3 -> 10,003`) sampled end-to-end
//!    with real Rayon-parallel Cascade NUTS (`sample_posterior`).
//! 2. `FusedGlmmPosterior` + `BytecodeProgram` exact numerical parity (`< 1e-10`) against
//!    independent reference + finite differences, plus real NUTS sampling on a small GLMM.
//! 3. `PointwiseLogLik` exact sum parity (`< 1e-12`) against `RefInterpreter` observed log-lik,
//!    plus `PriorPredictive` and `Condition` (`do` intervention) smoke verification.

use numenomics_lower::{
    BytecodeScratch, Condition, DEFAULT_TILE, FusedGlmmPosterior, GlmmData, GlmmFusedPlan,
    GlmmLikelihood, NUMFIT_SCHEMA_VERSION, NumFit, PointwiseLogLik, PredictData, PriorPredictive,
    SampleConfig, bernoulli_logit_val_sig, predict_out_of_sample, sample_posterior,
};
use numenomics_model::{FactorKind, FactorRole};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::PI;

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

#[derive(Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_open01(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) + 1;
        #[allow(clippy::cast_precision_loss)]
        let u = bits as f64 / ((1_u64 << 53) as f64 + 1.0);
        u
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01();
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

#[test]
fn gate3_schools_10003_to_3_cascade_nuts_end_to_end() {
    const N_SCHOOLS: usize = 10_000;
    const N_OBS: usize = 50_000;

    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile schools");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    let mut rng = SplitMix64::new(0x2026_1227_0001);
    let true_mu = 1.5;
    let true_tau = 0.8;
    let true_sigma = 1.2;
    let alpha_true: Vec<f64> = (0..N_SCHOOLS)
        .map(|_| true_mu + true_tau * rng.next_normal())
        .collect();
    let school_idx: Vec<usize> = (0..N_OBS).map(|i| i % N_SCHOOLS).collect();
    let y: Vec<f64> = school_idx
        .iter()
        .map(|&g| alpha_true[g] + true_sigma * rng.next_normal())
        .collect();

    let data = BoundData::new()
        .with_dim("School", N_SCHOOLS)
        .with_dim("Obs", N_OBS)
        .with_indices("school", &school_idx)
        .with_reals("y", y);

    let posterior = ReducedPosterior::bind(plan, &data).expect("bind reduced posterior");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 100,
        n_draws: 100,
        seed: 7,
    };

    let out = sample_posterior(&posterior, &cfg, "schools").expect("cascade nuts sample");
    assert_eq!(out.reduced_dim, 3);
    assert_eq!(out.full_dim, 10_003);
    assert_eq!(out.total_draws, 200);
    assert_eq!(out.divergences, 0, "expected zero divergences");
    assert_eq!(out.reconstructed_draws.len(), 200);

    for s in &out.summaries {
        assert!(s.mean.is_finite(), "{} mean not finite", s.name);
        assert!(s.sd.is_finite(), "{} sd not finite", s.name);
        assert!(s.ess_bulk.is_finite(), "{} ess not finite", s.name);
        assert!(
            s.rhat.is_finite() && s.rhat < 1.15,
            "{} rhat too high: {}",
            s.name,
            s.rhat
        );
    }

    for draw in &out.reconstructed_draws {
        let alpha = draw.values.get("alpha").expect("reconstructed alpha");
        assert_eq!(alpha.len(), N_SCHOOLS);
        assert!(alpha.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn gate3_fused_glmm_and_bytecode_exact_parity_and_nuts() {
    const N_OBS: usize = 300;
    const N_GROUPS: usize = 12;
    const N_FEATURES: usize = 3;

    let mut rng = SplitMix64::new(0xCAFE_BABE_1234);
    let mut x = vec![0.0_f64; N_OBS * N_FEATURES];
    let mut y = vec![0.0_f64; N_OBS];
    let mut group = vec![0_u32; N_OBS];

    let true_alpha0 = 0.2;
    let true_beta = [0.5, -0.4, 0.3];
    let true_u: Vec<f64> = (0..N_GROUPS).map(|_| 0.4 * rng.next_normal()).collect();

    for i in 0..N_OBS {
        let g = i % N_GROUPS;
        group[i] = u32::try_from(g).expect("group fits u32");
        let row = &mut x[i * N_FEATURES..(i + 1) * N_FEATURES];
        let mut dot = 0.0_f64;
        for (j, xij) in row.iter_mut().enumerate() {
            let v = rng.next_normal();
            *xij = v;
            dot += v * true_beta[j];
        }
        let eta = true_alpha0 + dot + true_u[g];
        let (_, prob) = bernoulli_logit_val_sig(1.0, eta);
        y[i] = if rng.next_open01() < prob { 1.0 } else { 0.0 };
    }

    let data = GlmmData::new_bernoulli(x, y, group, N_GROUPS, N_FEATURES, 1.0).expect("glmm data");
    let plan = GlmmFusedPlan::from_data(data, GlmmLikelihood::BernoulliLogit, DEFAULT_TILE)
        .expect("fused plan");

    let dim = plan.data().dim();
    let theta: Vec<f64> = (0..dim).map(|_| 0.25 * rng.next_normal()).collect();

    let mut arena = plan.new_arena();
    let mut g_fused = vec![0.0_f64; dim];
    let lp_fused = plan.eval_fused_value_grad(&theta, &mut g_fused, &mut arena);

    let bc = plan.bytecode();
    assert_eq!(bc.as_u32_words().len(), bc.len() * 4);
    assert_eq!(bc.byte_len(), bc.len() * 16);

    let mut sc = BytecodeScratch::for_plan(&plan);
    let mut g_bc = vec![0.0_f64; dim];
    let lp_bc = bc
        .eval_value_grad(plan.data(), &theta, &mut g_bc, &mut sc)
        .expect("bytecode eval");

    assert_close(lp_bc, lp_fused, 1e-10, "GLMM bytecode vs fused logp");
    for (k, (&gb, &gf)) in g_bc.iter().zip(&g_fused).enumerate() {
        assert_close(gb, gf, 1e-10, &format!("GLMM bytecode vs fused grad[{k}]"));
    }

    // Reference check via central finite difference on one coordinate of each block.
    let eps = 1e-6;
    for &idx in &[0usize, 1, 1 + N_FEATURES] {
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[idx] += eps;
        tm[idx] -= eps;
        let mut tmp_g = vec![0.0_f64; dim];
        let lp_p = plan.eval_fused_value_grad(&tp, &mut tmp_g, &mut arena);
        let lp_m = plan.eval_fused_value_grad(&tm, &mut tmp_g, &mut arena);
        let fd = (lp_p - lp_m) / (2.0 * eps);
        assert_close(g_fused[idx], fd, 1e-6, &format!("GLMM fd grad[{idx}]"));
    }

    // Sample the fused GLMM posterior with real Cascade NUTS.
    let posterior = FusedGlmmPosterior::new(plan);
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 80,
        n_draws: 80,
        seed: 99,
    };
    let out = sample_posterior(&posterior, &cfg, "glmm_bernoulli").expect("glmm nuts sample");
    assert_eq!(out.reduced_dim, dim);
    assert_eq!(out.full_dim, dim);
    assert_eq!(out.total_draws, 160);
    assert_eq!(out.divergences, 0);
    assert!(out.summaries.iter().all(|s| s.mean.is_finite()));
}

#[test]
fn gate3_effects_pointwise_loglik_prior_predictive_and_condition() {
    const N_SCHOOLS: usize = 5;
    const N_OBS: usize = 20;

    let reg = ModuleRegistry::new();
    let model = compile_source(SCHOOLS_NUM, &reg, Some("schools")).expect("compile schools");
    let school_idx: Vec<usize> = (0..N_OBS).map(|i| i % N_SCHOOLS).collect();
    let data = DataEnv::new()
        .with_dim("School", N_SCHOOLS)
        .with_dim("Obs", N_OBS)
        .with_indices("school", &school_idx);

    // 1. PriorPredictive forward simulation
    let pp = PriorPredictive
        .sample(&model, &data, 2026)
        .expect("prior predictive");
    let y_sim = pp.y_sim.get("y").expect("simulated y");
    assert_eq!(y_sim.len(), N_OBS);
    assert!(y_sim.iter().all(|v| v.is_finite()));

    let full_data = data.with_reals("y", y_sim.clone());

    // 2. PointwiseLogLik matches RefInterpreter observed-only log-likelihood exactly (< 1e-12)
    let pw = PointwiseLogLik
        .eval(&model, &full_data, &pp.params)
        .expect("pointwise log_lik");
    assert_eq!(pw.log_lik.len(), N_OBS);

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
    let ref_obs = RefInterpreter::new(&obs_only)
        .eval_log_density(&full_data, &pp.params)
        .as_finite()
        .expect("ref obs log-density");
    assert_close(
        pw.total,
        ref_obs,
        1e-12,
        "PointwiseLogLik sum vs RefInterpreter",
    );

    // 3. Condition (do intervention) cuts intervened latent prior cleanly without mutating model
    let orig_factor_count = model.factors.len();
    let cond = Condition::new().fix_scalar("mu", 2.0);
    let cond_model = cond.apply(&model).expect("apply condition");
    assert_eq!(model.factors.len(), orig_factor_count);
    assert_eq!(cond_model.factors.len(), orig_factor_count - 1);

    let mut params_no_mu = pp.params.clone();
    params_no_mu.reals.remove("mu");
    let cond_lp = cond
        .eval_log_density(&model, &full_data, &params_no_mu)
        .expect("cond eval")
        .as_finite()
        .expect("finite cond log-density");
    assert!(cond_lp.is_finite());
}

#[test]
fn gate4_numfit_roundtrip_and_predict_seen_and_unseen_schools() {
    const N_SCHOOLS: usize = 8;
    const N_OBS: usize = 64;

    let canonical_num = format_source(SCHOOLS_NUM).expect("format schools");
    let reg = ModuleRegistry::new();
    let model = compile_source(&canonical_num, &reg, Some("schools")).expect("compile schools");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    let mut rng = SplitMix64::new(0x2026_1227_0004);
    let true_mu = 2.0;
    let true_tau = 3.0;
    let true_sigma = 0.5;
    let alpha_true: Vec<f64> = (0..N_SCHOOLS)
        .map(|_| true_mu + true_tau * rng.next_normal())
        .collect();
    let school_idx: Vec<usize> = (0..N_OBS).map(|i| i % N_SCHOOLS).collect();
    let y: Vec<f64> = school_idx
        .iter()
        .map(|&g| alpha_true[g] + true_sigma * rng.next_normal())
        .collect();

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("School".to_owned(), N_SCHOOLS);
    dim_sizes.insert("Obs".to_owned(), N_OBS);
    let explain_text = plan.explain(&dim_sizes);
    let model_hash = plan.model_hash.to_hex();
    let n_certs = plan.eliminations.len();

    let data = BoundData::new()
        .with_dim("School", N_SCHOOLS)
        .with_dim("Obs", N_OBS)
        .with_indices("school", &school_idx)
        .with_reals("y", y);

    let posterior = ReducedPosterior::bind(plan, &data).expect("bind reduced posterior");
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 100,
        n_draws: 100,
        seed: 42,
    };
    let out = sample_posterior(&posterior, &cfg, "schools").expect("sample schools");

    let fit = NumFit::from_sample_result(
        "schools",
        model_hash.clone(),
        canonical_num,
        dim_sizes,
        explain_text,
        n_certs,
        &cfg,
        &out,
    )
    .expect("build NumFit");
    assert_eq!(fit.schema_version, NUMFIT_SCHEMA_VERSION);
    assert_eq!(fit.model_hash, model_hash);
    assert_eq!(fit.orig_dim, N_SCHOOLS + 3);
    assert_eq!(fit.reduced_dim, 3);
    assert_eq!(fit.draws.len(), 200);
    assert_ne!(fit.summaries.len(), 0);

    // Persist to a `.numfit` file and reload cleanly.
    let tmp_path = std::env::temp_dir().join(format!(
        "numenomics_numfit_test_{}.numfit",
        std::process::id()
    ));
    fit.save(&tmp_path).expect("save .numfit");
    let reloaded = NumFit::load(&tmp_path).expect("load .numfit");
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(reloaded.schema_version, NUMFIT_SCHEMA_VERSION);
    assert_eq!(reloaded.model_name, fit.model_name);
    assert_eq!(reloaded.model_hash, fit.model_hash);
    assert_eq!(reloaded.dim_sizes, fit.dim_sizes);
    assert_eq!(reloaded.param_names, fit.param_names);
    assert_eq!(reloaded.draws.len(), fit.draws.len());
    assert_eq!(reloaded.summaries.len(), fit.summaries.len());
    for s in &reloaded.summaries {
        assert!(s.q05 <= s.q50 && s.q50 <= s.q95);
    }

    // Reject unseen group levels unless `allow_new_levels = true`.
    let denied = PredictData::new()
        .with_dim("School", N_SCHOOLS + 2)
        .with_dim("Obs", 4)
        .with_indices("school", &[0, 1, N_SCHOOLS, N_SCHOOLS + 1]);
    assert!(predict_out_of_sample(&reloaded, &denied, 123).is_err());

    // Predict on both seen schools [0, 1] and unseen new schools [8, 9].
    let allowed = denied.with_allow_new_levels(true);
    let pred1 = predict_out_of_sample(&reloaded, &allowed, 123).expect("predict with new levels");
    let pred2 = predict_out_of_sample(&reloaded, &allowed, 123).expect("deterministic replay");
    assert_eq!(pred1.draws, pred2.draws, "predict must be deterministic");
    assert_eq!(pred1.observed_var, "y");
    assert_eq!(pred1.n_draws, 200);
    assert_eq!(pred1.n_obs, 4);
    assert_eq!(pred1.n_seen_groups, 2);
    assert_eq!(pred1.n_unseen_groups_drawn, 2);
    assert_eq!(pred1.summaries.len(), 4);

    for obs in &pred1.summaries {
        assert!(obs.mean.is_finite());
        assert!(obs.sd.is_finite() && obs.sd > 0.0);
        assert!(obs.q05 <= obs.q50 && obs.q50 <= obs.q95);
    }

    let seen_mean_sd = f64::midpoint(pred1.summaries[0].sd, pred1.summaries[1].sd);
    let unseen_mean_sd = f64::midpoint(pred1.summaries[2].sd, pred1.summaries[3].sd);
    assert!(
        unseen_mean_sd > seen_mean_sd,
        "expected unseen schools predictive SD ({unseen_mean_sd:.4}) > seen schools SD ({seen_mean_sd:.4})"
    );
}
