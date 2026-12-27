//! Regression tests for v0.8.0 RC blockers #249 (Radon VIS NC audit) and #251
//! (full `CompiledDensity` lowering & `RefInterpreter`/FD gradient audit across
//! `categorical`, `beta_prime`, and all advertised distributions).

use numenomics_lower::audit_plan;
use numenomics_passes::{BoundData, CompileOptions, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};

const RADON_VIS_NC: &str = r"
model radon_vis_nc[N, J](
    county: index[J][N],
    floor: real[N],
    log_radon: real[N]
) {
    mu_a ~ normal(0, 10)
    mu_b ~ normal(0, 10)
    sigma_a: positive ~ half_normal(5)
    sigma_b: positive ~ half_normal(5)
    sigma_y: positive ~ half_normal(5)
    plate j in J {
        alpha_raw[j] ~ normal(0, 1)
        beta_raw[j] ~ normal(0, 1)
    }
    alpha = mu_a + sigma_a * alpha_raw
    beta = mu_b + sigma_b * beta_raw
    plate i in N {
        observe log_radon[i] ~ normal(alpha[county[i]] + floor[i] * beta[county[i]], sigma_y)
    }
}
";

#[test]
fn radon_vis_nc_passes_audit_with_all_component_vars_issue_249() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VIS_NC, &reg, None).expect("compile radon_vis_nc");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan radon_vis_nc");
    assert_eq!(
        plan.nc_mv_eliminations.len(),
        1,
        "Pass 4 must collapse (alpha_raw, beta_raw) jointly"
    );
    assert_eq!(plan.post_constrained.state_vars.len(), 5);

    let mut data = BoundData::default();
    data.dim_sizes.insert("N".into(), 12);
    data.dim_sizes.insert("J".into(), 4);
    data.ints
        .insert("county".into(), vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]);
    data.reals.insert(
        "floor".into(),
        vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0],
    );
    data.reals.insert(
        "log_radon".into(),
        vec![1.2, 0.5, 1.4, 0.8, 1.6, 0.7, 1.1, 1.0, 0.3, 0.9, 1.5, 0.4],
    );

    let report = audit_plan(&plan, &data).expect("audit radon_vis_nc");
    assert!(
        report.passed,
        "radon_vis_nc value audit failed: max_diff={:.3e}, report={report:?}",
        report.max_diff
    );
    assert!(
        report.grad_passed,
        "radon_vis_nc grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );
    assert!(
        report.certificates_verified >= 1,
        "expected at least 1 verified certificate"
    );
}

fn assert_model_audits(name: &str, src: &str, data: &BoundData) {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(src, &reg, None).unwrap_or_else(|e| panic!("{name}: compile failed: {e}"));
    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{name}: plan failed: {e}"));
    let report = audit_plan(&plan, data).unwrap_or_else(|e| panic!("{name}: audit failed: {e}"));
    assert!(
        report.passed,
        "{name}: value parity failed (max_diff={:.3e})",
        report.max_diff
    );
    assert!(
        report.grad_passed,
        "{name}: gradient parity failed (grad_max_diff={:.3e})",
        report.grad_max_diff
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn issue_251_all_advertised_distributions_lower_and_pass_audit() {
    // 1. categorical(softmax(...))
    {
        let src = r"
model mn[Obs, K, P](X: real[Obs, P], y: int[Obs]) {
    alpha: real[K] ~ normal(0, 2)
    beta: real[P, K] ~ normal(0, 2)
    plate i in Obs {
        observe y[i] ~ categorical(softmax(alpha + X[i] @ beta))
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.dim_sizes.insert("K".into(), 3);
        data.dim_sizes.insert("P".into(), 2);
        data.reals
            .insert("X".into(), vec![0.5, -0.3, -1.0, 0.8, 0.2, 0.4, -0.6, -0.1]);
        data.ints.insert("y".into(), vec![0, 1, 2, 1]);
        assert_model_audits("categorical_softmax", src, &data);
    }

    // 2. categorical(simplex)
    {
        let src = r"
model cat_simplex[Obs, K](y: int[Obs]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate i in Obs {
        observe y[i] ~ categorical(p)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.dim_sizes.insert("K".into(), 3);
        data.ints.insert("y".into(), vec![0, 2, 1, 0]);
        assert_model_audits("categorical_simplex", src, &data);
    }

    // 3. beta_prime (R2D2M2)
    {
        let src = r"
model bp[Obs](y: real[Obs]) {
    w: positive ~ beta_prime(1.5, 2.5)
    plate i in Obs {
        observe y[i] ~ normal(0.0, sqrt(w))
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![-0.4, 0.7, 1.1, -0.2]);
        assert_model_audits("beta_prime", src, &data);
    }

    // 4. frechet
    {
        let src = r"
model m_frechet[Obs](y: real[Obs]) {
    alpha: positive ~ gamma(2.0, 1.0)
    sigma: positive ~ gamma(2.0, 1.0)
    plate i in Obs {
        observe y[i] ~ frechet(alpha, sigma)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![0.8, 1.5, 2.3, 4.1]);
        assert_model_audits("frechet", src, &data);
    }

    // 5. gompertz
    {
        let src = r"
model m_gompertz[Obs](y: real[Obs]) {
    eta: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    plate i in Obs {
        observe y[i] ~ gompertz(eta, b)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![0.2, 0.5, 0.9, 1.4]);
        assert_model_audits("gompertz", src, &data);
    }

    // 6. inv_gaussian
    {
        let src = r"
model m_ig[Obs](y: real[Obs]) {
    mu: positive ~ gamma(2.0, 1.0)
    lam: positive ~ gamma(2.0, 1.0)
    plate i in Obs {
        observe y[i] ~ inv_gaussian(mu, lam)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![0.5, 1.2, 2.4, 0.9]);
        assert_model_audits("inv_gaussian", src, &data);
    }

    // 7. asym_laplace
    {
        let src = r"
model m_al[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    p: unit ~ beta(2.0, 2.0)
    plate i in Obs {
        observe y[i] ~ asym_laplace(mu, sigma, p)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![-1.3, 0.4, 1.7, -0.2]);
        assert_model_audits("asym_laplace", src, &data);
    }

    // 8. exgaussian (hits both u >= 0 and u < 0 branches)
    {
        let src = r"
model m_exg[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ gamma(2.0, 2.0)
    beta: positive ~ gamma(2.0, 2.0)
    plate i in Obs {
        observe y[i] ~ exgaussian(mu, sigma, beta)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 5);
        data.reals
            .insert("y".into(), vec![-2.5, -0.3, 0.8, 3.2, 8.5]);
        assert_model_audits("exgaussian", src, &data);
    }

    // 9. von_mises (both moderate and large kappa > 20)
    {
        let src = r"
model m_vm[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    kappa: positive ~ gamma(2.0, 0.1)
    plate i in Obs {
        observe y[i] ~ von_mises(mu, kappa)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![-0.4, 0.1, 0.6, 1.2]);
        assert_model_audits("von_mises", src, &data);

        let src_large = r"
model m_vm_large[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 1.0)
    kappa: lower(25.0) ~ normal(30.0, 5.0)
    plate i in Obs {
        observe y[i] ~ von_mises(mu, kappa)
    }
}
";
        assert_model_audits("von_mises_large_kappa", src_large, &data);
    }

    // 10. shifted_lognormal
    {
        let src = r"
model m_sln[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    ndt: interval(0.0, 0.4) ~ uniform(0.0, 0.4)
    plate i in Obs {
        observe y[i] ~ shifted_lognormal(mu, sigma, ndt)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![0.6, 0.9, 1.4, 2.2]);
        assert_model_audits("shifted_lognormal", src, &data);
    }

    // 11. gen_extreme_value
    {
        let src = r"
model m_gev[Obs](y: real[Obs]) {
    mu ~ normal(0.0, 1.0)
    sigma: positive ~ gamma(2.0, 1.0)
    xi: interval(-0.1, 0.5) ~ uniform(-0.1, 0.5)
    plate i in Obs {
        observe y[i] ~ gen_extreme_value(mu, sigma, xi)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("y".into(), vec![-0.2, 0.3, 0.9, 1.5]);
        assert_model_audits("gen_extreme_value", src, &data);
    }

    // 12. wiener
    {
        let src = r"
model m_wiener[Obs](rt: real[Obs]) {
    alpha: interval(0.5, 3.0) ~ uniform(0.5, 3.0)
    tau: interval(0.05, 0.3) ~ uniform(0.05, 0.3)
    beta: interval(0.2, 0.8) ~ uniform(0.2, 0.8)
    delta ~ normal(0.5, 1.0)
    plate i in Obs {
        observe rt[i] ~ wiener(alpha, tau, beta, delta)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.reals.insert("rt".into(), vec![0.45, 0.62, 0.88, 1.35]);
        assert_model_audits("wiener", src, &data);
    }

    // 13. Bonus distributions: beta_binomial_logit, multinomial, multinomial_logit,
    //     dirichlet_multinomial, ordered_sratio, ordered_cratio, ordered_acat.
    {
        let src = r"
model m_bbl[Obs](n: int[Obs], y: int[Obs]) {
    eta ~ normal(0.0, 1.5)
    phi: positive ~ exponential(1.0)
    plate i in Obs {
        observe y[i] ~ beta_binomial_logit(n[i], eta, phi)
    }
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 3);
        data.ints.insert("n".into(), vec![10, 12, 8]);
        data.ints.insert("y".into(), vec![3, 7, 2]);
        assert_model_audits("beta_binomial_logit", src, &data);
    }
    {
        let src = r"
model m_multinom[K](y: int[K]) {
    p: simplex[K] ~ dirichlet(ones(K))
    observe y ~ multinomial(p)
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("K".into(), 3);
        data.ints.insert("y".into(), vec![3, 0, 5]);
        assert_model_audits("multinomial", src, &data);
    }
    {
        let src = r"
model m_multinom_logit[K](y: int[K]) {
    eta: real[K] ~ normal(0.0, 2.0)
    observe y ~ multinomial_logit(eta)
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("K".into(), 3);
        data.ints.insert("y".into(), vec![2, 4, 1]);
        assert_model_audits("multinomial_logit", src, &data);
    }
    {
        let src = r"
model m_dm[K](y: int[K]) {
    alpha: positive[K] ~ gamma(2.0, 1.0)
    observe y ~ dirichlet_multinomial(alpha)
}
";
        let mut data = BoundData::default();
        data.dim_sizes.insert("K".into(), 3);
        data.ints.insert("y".into(), vec![2, 5, 1]);
        assert_model_audits("dirichlet_multinomial", src, &data);
    }
    for fam in ["ordered_sratio", "ordered_cratio", "ordered_acat"] {
        let src = format!(
            r"
model m_{fam}[Obs, C](y: int[Obs]) {{
    eta ~ normal(0.0, 1.5)
    c: ordered[C] ~ normal(0.0, 2.0)
    plate i in Obs {{
        observe y[i] ~ {fam}(eta, c)
    }}
}}
"
        );
        let mut data = BoundData::default();
        data.dim_sizes.insert("Obs".into(), 4);
        data.dim_sizes.insert("C".into(), 3);
        data.ints.insert("y".into(), vec![0, 1, 2, 3]);
        assert_model_audits(fam, &src, &data);
    }
}
