//! End-to-end Pass 4 `DynamicBlock` (`Numenomics/pudding#153`, `DynamicBlock.lean` +
//! `TakahashiSelectedInverse.lean`) audit, MCMC posterior draw parity, and `--release`
//! micro-benchmark (`r2d2m2_multilevel` & `gdsem_heteroscedastic`).

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use numenomics_cert::{RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL};
use numenomics_lower::{SampleConfig, audit_plan, sample_posterior};
use numenomics_model::Posterior;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

const R2D2M2_MULTILEVEL_NUM: &str = r"
module lower_test.r2d2m2_multilevel

model r2d2m2_multilevel[K, J1, J2, Obs](
    X: real[Obs, K],
    g1: index[J1][Obs],
    g2: index[J2][Obs],
    y: real[Obs],
    dir_alpha: positive[K],
) {
    intercept ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    r2: unit ~ beta(1.5, 2.5)
    phi: simplex[K] ~ dirichlet(dir_alpha)
    tau_g1: positive ~ half_normal(1.0)
    tau_g2: positive ~ half_normal(1.0)

    w = r2 / (1.0 - r2)
    lam_beta = sigma * sqrt(w * phi)
    lam_1 = sigma * tau_g1
    lam_2 = sigma * tau_g2

    plate k in K {
        z_beta[k] ~ normal(0.0, 1.0)
    }
    plate j1 in J1 {
        z_g1[j1] ~ normal(0.0, 1.0)
    }
    plate j2 in J2 {
        z_g2[j2] ~ normal(0.0, 1.0)
    }

    beta = lam_beta * z_beta
    u1 = lam_1 * z_g1
    u2 = lam_2 * z_g2

    plate i in Obs {
        observe y[i] ~ normal(intercept + dot(X[i], beta) + u1[g1[i]] + u2[g2[i]], sigma)
    }
}
";

const GDSEM_HETEROSCEDASTIC_NUM: &str = r"
module lower_test.gdsem_heteroscedastic

model gdsem_heteroscedastic[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {
    mu_a ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.3, 0.8)
    tau_s: positive ~ half_normal(0.5)

    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(mu_a, tau_a)
    }
    plate m in G2 {
        gamma[m] ~ normal(0.0, tau_g2)
    }

    plate i in Obs {
        observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
";

fn make_gdsem_data(g1_len: usize, g2_len: usize, n: usize) -> BoundData {
    let g1: Vec<usize> = (0..n).map(|i| i % g1_len).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 3 + 1) % g2_len).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let a_true = 0.6 * ((g1[i] as f64) - 0.5 * (g1_len as f64)) / (g1_len as f64);
            let b_true = 0.4 * ((g2[i] as f64) * 0.7).sin();
            let noise = 0.35 * ((i * 11 + 3) as f64 * 0.29).cos();
            a_true + b_true + noise
        })
        .collect();
    BoundData::new()
        .with_dim("G1", g1_len)
        .with_dim("G2", g2_len)
        .with_dim("Obs", n)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y)
}

fn make_r2d2m2_data(k: usize, j1: usize, j2: usize, n: usize) -> BoundData {
    let x_mat: Vec<f64> = (0..n * k)
        .map(|idx| 0.5 * ((idx * 5 + 1) as f64 * 0.37).sin())
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| i % j1).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 2 + 1) % j2).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.8 + 0.6 * ((i + 1) as f64 * 0.41).cos())
        .collect();
    let dir_alpha: Vec<f64> = (0..k).map(|c| 1.0 + 0.25 * (c as f64)).collect();
    BoundData::new()
        .with_dim("K", k)
        .with_dim("J1", j1)
        .with_dim("J2", j2)
        .with_dim("Obs", n)
        .with_reals("X", x_mat)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y)
        .with_reals("dir_alpha", dir_alpha)
}

#[test]
fn dynamic_block_r2d2m2_and_gdsem_pass_full_audit_plan_and_posterior_parity() {
    let reg = ModuleRegistry::new();

    // 1. Audit `r2d2m2_multilevel` via full `audit_plan` (RefInterpreter Bayes identity + FD grad).
    let m_r2 = compile_source(R2D2M2_MULTILEVEL_NUM, &reg, Some("r2d2m2_multilevel"))
        .expect("compile r2d2m2");
    let p_r2 = compile_plan(&m_r2, CompileOptions::default()).expect("compile_plan");
    assert_eq!(p_r2.dynamic_block_eliminations.len(), 1);
    assert_eq!(
        p_r2.dynamic_block_eliminations[0].certificate.rule_id,
        RULE_DYNAMIC_BLOCK_MARGINAL
    );
    assert_eq!(
        p_r2.dynamic_block_eliminations[0].certificate.theorem,
        THEOREM_DYNAMIC_BLOCK_MARGINAL
    );
    let data_r2 = make_r2d2m2_data(4, 5, 3, 24);
    let audit_r2 = audit_plan(&p_r2, &data_r2).expect("audit_plan r2d2m2");
    assert!(
        audit_r2.passed,
        "r2d2m2_multilevel audit_plan must pass: {audit_r2:#?}"
    );

    // 2. Audit `gdsem_heteroscedastic` via full `audit_plan` AND check MCMC posterior draw parity
    //    between uncollapsed NUTS (`compile_black_box`) and DynamicBlock-collapsed NUTS + exact
    //    `L^T` conditional back-sampling!
    let m_gd = compile_source(
        GDSEM_HETEROSCEDASTIC_NUM,
        &reg,
        Some("gdsem_heteroscedastic"),
    )
    .expect("compile gdsem");
    let p_gd = compile_plan(&m_gd, CompileOptions::default()).expect("compile_plan");
    assert_eq!(p_gd.dynamic_block_eliminations.len(), 1);
    let data_gd = make_gdsem_data(4, 3, 24);
    let audit_gd = audit_plan(&p_gd, &data_gd).expect("audit_plan gdsem");
    assert!(
        audit_gd.passed,
        "gdsem_heteroscedastic audit_plan must pass: {audit_gd:#?}"
    );

    let post_collapsed = ReducedPosterior::bind(p_gd, &data_gd).expect("bind collapsed");
    let p_uncollapsed = compile_black_box(&m_gd).expect("compile_black_box");
    let post_uncollapsed =
        ReducedPosterior::bind(p_uncollapsed, &data_gd).expect("bind uncollapsed");

    assert!(
        post_collapsed.layout().total_dim < post_uncollapsed.layout().total_dim,
        "DynamicBlock must strictly reduce sampling dimension"
    );

    let cfg = SampleConfig {
        n_chains: 4,
        n_warmup: 250,
        n_draws: 250,
        seed: 2026,
    };
    let out_c =
        sample_posterior(&post_collapsed, &cfg, "gdsem_collapsed").expect("sample collapsed");
    let out_u =
        sample_posterior(&post_uncollapsed, &cfg, "gdsem_uncollapsed").expect("sample uncollapsed");

    // Verify posterior mean parity across BOTH kept hyperparameters AND back-sampled latents!
    for s_c in &out_c.summaries {
        if let Some(s_u) = out_u.summaries.iter().find(|s| s.name == s_c.name) {
            let tol = 0.25 * (s_c.sd.max(s_u.sd)).max(0.15) + 0.08;
            assert!(
                (s_c.mean - s_u.mean).abs() < tol,
                "posterior mean mismatch for `{}`: collapsed={:.4}±{:.4} vs uncollapsed={:.4}±{:.4} (tol={tol:.4})",
                s_c.name,
                s_c.mean,
                s_c.sd,
                s_u.mean,
                s_u.sd
            );
        }
    }
}

#[test]
#[ignore = "release micro-benchmark: run with `cargo test --release -p numenomics-lower --test integration bench_dynamic_block -- --ignored --nocapture`"]
fn bench_dynamic_block_uncollapsed_vs_collapsed() {
    let reg = ModuleRegistry::new();
    let cfg = SampleConfig {
        n_chains: 4,
        n_warmup: 400,
        n_draws: 400,
        seed: 99,
    };

    // Benchmark 1: `gdsem_heteroscedastic` (G1=12, G2=10, Obs=80 => 39D -> 17D)
    let m_gd = compile_source(
        GDSEM_HETEROSCEDASTIC_NUM,
        &reg,
        Some("gdsem_heteroscedastic"),
    )
    .expect("compile gdsem");
    let data_gd = make_gdsem_data(12, 10, 80);
    let post_gd_c = ReducedPosterior::bind(
        compile_plan(&m_gd, CompileOptions::default()).unwrap(),
        &data_gd,
    )
    .unwrap();
    let post_gd_u = ReducedPosterior::bind(compile_black_box(&m_gd).unwrap(), &data_gd).unwrap();

    let out_gd_u = sample_posterior(&post_gd_u, &cfg, "gdsem_uncollapsed").unwrap();
    let out_gd_c = sample_posterior(&post_gd_c, &cfg, "gdsem_collapsed").unwrap();

    let min_ess = |out: &numenomics_lower::SampleOutput| -> f64 {
        out.summaries
            .iter()
            .filter_map(|s| s.ess_bulk)
            .fold(f64::INFINITY, f64::min)
    };
    let ess_u = min_ess(&out_gd_u);
    let ess_c = min_ess(&out_gd_c);
    let ess_s_u = ess_u / (out_gd_u.sample_ms.max(1) as f64 / 1000.0);
    let ess_s_c = ess_c / (out_gd_c.sample_ms.max(1) as f64 / 1000.0);
    println!(
        "\n[BENCH gdsem_heteroscedastic (G1=12,G2=10,N=80)]\n  \
         uncollapsed ({}D): {} ms, divs={}, minESS={:.1}, minESS/s={:.1}\n  \
         DynamicBlock ({}D): {} ms, divs={}, minESS={:.1}, minESS/s={:.1} ({:.2}x minESS/s)",
        out_gd_u.reduced_dim,
        out_gd_u.sample_ms,
        out_gd_u.divergences,
        ess_u,
        ess_s_u,
        out_gd_c.reduced_dim,
        out_gd_c.sample_ms,
        out_gd_c.divergences,
        ess_c,
        ess_s_c,
        ess_s_c / ess_s_u.max(1e-9),
    );

    // Benchmark 2: `r2d2m2_multilevel` (K=6, J1=15, J2=12, Obs=80 => 43D -> 10D)
    let m_r2 = compile_source(R2D2M2_MULTILEVEL_NUM, &reg, Some("r2d2m2_multilevel"))
        .expect("compile r2d2m2");
    let data_r2 = make_r2d2m2_data(6, 15, 12, 80);
    let post_r2_c = ReducedPosterior::bind(
        compile_plan(&m_r2, CompileOptions::default()).unwrap(),
        &data_r2,
    )
    .unwrap();
    let post_r2_u = ReducedPosterior::bind(compile_black_box(&m_r2).unwrap(), &data_r2).unwrap();

    let out_r2_u = sample_posterior(&post_r2_u, &cfg, "r2d2m2_uncollapsed").unwrap();
    let out_r2_c = sample_posterior(&post_r2_c, &cfg, "r2d2m2_collapsed").unwrap();
    let ess_r2_u = min_ess(&out_r2_u);
    let ess_r2_c = min_ess(&out_r2_c);
    let ess_s_r2_u = ess_r2_u / (out_r2_u.sample_ms.max(1) as f64 / 1000.0);
    let ess_s_r2_c = ess_r2_c / (out_r2_c.sample_ms.max(1) as f64 / 1000.0);
    println!(
        "[BENCH r2d2m2_multilevel (K=6,J1=15,J2=12,N=80)]\n  \
         uncollapsed ({}D): {} ms, divs={}, minESS={:.1}, minESS/s={:.1}\n  \
         DynamicBlock ({}D): {} ms, divs={}, minESS={:.1}, minESS/s={:.1} ({:.2}x minESS/s)\n",
        out_r2_u.reduced_dim,
        out_r2_u.sample_ms,
        out_r2_u.divergences,
        ess_r2_u,
        ess_s_r2_u,
        out_r2_c.reduced_dim,
        out_r2_c.sample_ms,
        out_r2_c.divergences,
        ess_r2_c,
        ess_s_r2_c,
        ess_s_r2_c / ess_s_r2_u.max(1e-9),
    );
}
