//! End-to-end PPC (`predict_by_observable`), `attach_emits` `*_rng`, `PriorPredictive`,
//! and improper `flat()` fail-closed verification across the newly completed `53/53`
//! `DistFamily` generative samplers.

#![allow(clippy::too_many_lines)]

use numenomics_lower::{
    NumFit, PredictData, PredictKind, PriorPredictive, SampleConfig, attach_emits,
    predict_by_observable, sample_posterior,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::DataEnv;
use numenomics_syntax::{ModuleRegistry, compile_source};

fn fit_and_predict_ppc(
    src: &str,
    model_name: &str,
    data: &BoundData,
    newdata: &PredictData,
) -> Vec<numenomics_lower::PredictObservableDraws> {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name))
        .unwrap_or_else(|e| panic!("compile `{model_name}` failed: {e}"));
    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("plan `{model_name}` failed: {e}"));
    let post = ReducedPosterior::bind(plan, data)
        .unwrap_or_else(|e| panic!("bind `{model_name}` failed: {e}"));
    let cfg = SampleConfig {
        n_chains: 1,
        n_warmup: 40,
        n_draws: 30,
        seed: 5301,
    };
    let mut output = sample_posterior(&post, &cfg, model_name)
        .unwrap_or_else(|e| panic!("sample `{model_name}` failed: {e}"));
    let emit_warnings = attach_emits(&model, data, &cfg, &mut output)
        .unwrap_or_else(|e| panic!("attach_emits `{model_name}` failed: {e}"));
    assert!(
        emit_warnings.is_empty(),
        "`{model_name}` unexpected emit warnings: {emit_warnings:?}"
    );
    let fit = NumFit::from_sample_result(
        model_name,
        model.content_hash().to_string(),
        src,
        data.dim_sizes.clone(),
        "test",
        0,
        &cfg,
        &output,
    )
    .unwrap_or_else(|e| panic!("NumFit `{model_name}` failed: {e}"));
    predict_by_observable(&fit, newdata, PredictKind::Predict, 777)
        .unwrap_or_else(|e| panic!("predict_by_observable `{model_name}` failed: {e}"))
}

#[test]
fn ppc_predict_by_observable_works_end_to_end_on_new_families() {
    // 1. Weibull survival PPC
    let weibull_src = r"
model weibull_ppc[N](y: real[N]) {
    alpha: positive ~ gamma(2.0, 1.0)
    sigma: positive ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ weibull(alpha, sigma)
    }
}
";
    let w_data = BoundData::new()
        .with_dim("N", 5)
        .with_reals("y", vec![0.9, 1.4, 2.1, 1.8, 0.7]);
    let mut w_new = PredictData::default();
    w_new.dims.insert("N".to_owned(), 5);
    let w_obs = fit_and_predict_ppc(weibull_src, "weibull_ppc", &w_data, &w_new);
    assert_eq!(w_obs.len(), 1);
    assert_eq!(w_obs[0].obs_indices, vec![0, 1, 2, 3, 4]);
    assert!(
        w_obs[0]
            .draws
            .iter()
            .flatten()
            .all(|&v| v.is_finite() && v > 0.0)
    );

    // 2. Ordered probit PPC
    let oprobit_src = r"
model oprobit_ppc[N, K](x: real[N], y: int[N]) {
    beta ~ normal(0.0, 2.0)
    c: ordered[K] ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ ordered_probit(beta * x[i], c)
    }
}
";
    let op_x = vec![-1.2, -0.4, 0.1, 0.7, 1.3];
    let op_data = BoundData::new()
        .with_dim("N", 5)
        .with_dim("K", 2)
        .with_reals("x", op_x.clone())
        .with_ints("y", vec![0, 0, 1, 2, 2]);
    let mut op_new = PredictData::default();
    op_new.dims.insert("N".to_owned(), 5);
    op_new.dims.insert("K".to_owned(), 2);
    op_new.reals.insert("x".to_owned(), op_x);
    let op_obs = fit_and_predict_ppc(oprobit_src, "oprobit_ppc", &op_data, &op_new);
    assert_eq!(op_obs[0].obs_indices.len(), 5);
    assert!(
        op_obs[0]
            .draws
            .iter()
            .flatten()
            .all(|&v| v.is_finite() && v.fract() == 0.0 && (0.0..=2.0).contains(&v))
    );

    // 3. Wiener drift-diffusion PPC
    let wiener_src = r"
model wiener_ppc[N](rt: real[N]) {
    alpha: positive ~ gamma(4.0, 2.0)
    delta ~ normal(1.0, 1.0)
    plate i in N {
        observe rt[i] ~ wiener(alpha, 0.15, 0.5, delta)
    }
}
";
    let rt_data = BoundData::new()
        .with_dim("N", 4)
        .with_reals("rt", vec![0.45, 0.62, 0.51, 0.78]);
    let mut rt_new = PredictData::default();
    rt_new.dims.insert("N".to_owned(), 4);
    let rt_obs = fit_and_predict_ppc(wiener_src, "wiener_ppc", &rt_data, &rt_new);
    assert_eq!(rt_obs[0].obs_indices.len(), 4);
    assert!(
        rt_obs[0]
            .draws
            .iter()
            .flatten()
            .all(|&v| v.is_finite() && v > 0.15)
    );

    // 4. Multinomial PPC (preserves observed event total trial counts `N = sum(y)`!)
    let multi_src = r"
model multi_ppc[K](y: int[K]) {
    p: simplex[K] ~ dirichlet(ones(K))
    observe y ~ multinomial(p)
}
";
    let m_counts = vec![4_i64, 9, 7];
    let m_data = BoundData::new()
        .with_dim("K", 3)
        .with_ints("y", m_counts.clone());
    let mut m_new = PredictData::default();
    m_new.dims.insert("K".to_owned(), 3);
    m_new.ints.insert("y".to_owned(), m_counts);
    let m_obs = fit_and_predict_ppc(multi_src, "multi_ppc", &m_data, &m_new);
    assert_eq!(m_obs[0].obs_indices, vec![0, 1, 2]);
    for draw in &m_obs[0].draws {
        assert_eq!(draw.len(), 3);
        let sum: f64 = draw.iter().sum();
        assert!(
            (sum - 20.0).abs() < 1e-12,
            "multinomial PPC sum {sum} != 20"
        );
    }

    // 5. Skew-normal + ExGaussian + InvGaussian + VonMises + BetaBinomial + MvNormalPrec `emit` *_rng
    let emit_all_src = r"
model emit_all_new_rng[K](y: real[K], prec: real[K, K]) {
    mu ~ normal(0.5, 1.0)
    sigma: positive ~ gamma(3.0, 2.0)
    p: simplex[K] ~ dirichlet(ones(K))
    c: ordered[K] ~ normal(0.0, 2.0)
    plate i in K {
        observe y[i] ~ normal(mu, sigma)
    }
    emit r_weibull = weibull_rng(2.0, sigma)
    emit r_sic = scaled_inv_chi_square_rng(5.0, sigma)
    emit r_bb = beta_binomial_rng(10, 2.0, 3.0)
    emit r_bbl = beta_binomial_logit_rng(10, mu, 4.0)
    emit r_multi = multinomial_rng(p, 12)
    emit r_ml = multinomial_logit_rng(y, 12)
    emit r_dm = dirichlet_multinomial_rng(ones(K), 12)
    emit r_oprobit = ordered_probit_rng(mu, c)
    emit r_sratio = ordered_sratio_rng(mu, c)
    emit r_cratio = ordered_cratio_rng(mu, c)
    emit r_acat = ordered_acat_rng(mu, c)
    emit r_bp = beta_prime_rng(2.0, 4.0)
    emit r_frechet = frechet_rng(3.0, sigma)
    emit r_gompertz = gompertz_rng(0.8, sigma)
    emit r_skew = skew_normal_rng(mu, sigma, 2.5)
    emit r_slogn = shifted_lognormal_rng(mu, sigma, 0.2)
    emit r_exg = exgaussian_rng(mu, sigma, 0.9)
    emit r_al = asym_laplace_rng(mu, sigma, 0.35)
    emit r_ig = inv_gaussian_rng(1.5, sigma)
    emit r_gev = gen_extreme_value_rng(mu, sigma, 0.1)
    emit r_vm = von_mises_rng(mu, 3.0)
    emit r_wiener = wiener_rng(1.2, 0.15, 0.5, mu)
    emit r_mvprec = mv_normal_prec_rng(y, prec)
    emit r_lkj = lkj_corr_chol_rng(3, 2.0)
}
";
    let e_data = BoundData::new()
        .with_dim("K", 3)
        .with_reals("y", vec![0.4, 0.8, 0.2])
        .with_reals("prec", vec![2.0, 0.3, 0.0, 0.3, 2.0, 0.3, 0.0, 0.3, 2.0]);
    let mut e_new = PredictData::default();
    e_new.dims.insert("K".to_owned(), 3);
    e_new.reals.insert(
        "prec".to_owned(),
        vec![2.0, 0.3, 0.0, 0.3, 2.0, 0.3, 0.0, 0.3, 2.0],
    );
    let e_obs = fit_and_predict_ppc(emit_all_src, "emit_all_new_rng", &e_data, &e_new);
    assert_eq!(e_obs[0].obs_indices.len(), 3);
}

#[test]
fn improper_flat_prior_fails_closed_in_prior_predictive() {
    let src = r"
model flat_prior[N](y: real[N]) {
    mu ~ flat()
    plate i in N {
        observe y[i] ~ normal(mu, 1.0)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("flat_prior")).expect("compile flat");
    let data = DataEnv::new().with_dim("N", 3);
    let err = PriorPredictive
        .sample(&model, &data, 42)
        .expect_err("flat() must fail closed in PriorPredictive");
    assert!(
        err.contains("improper `flat()`"),
        "expected improper flat() error, got: {err}"
    );
}
