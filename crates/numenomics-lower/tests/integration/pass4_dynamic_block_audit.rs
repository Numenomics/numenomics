//! End-to-end Pass 4 `DynamicBlock` (`Numenomics/pudding#153`, `DynamicBlock.lean` +
//! `TakahashiSelectedInverse.lean`) audit, MCMC posterior draw parity, and `--release`
//! micro-benchmark (`r2d2m2_multilevel` & `gdsem_heteroscedastic`).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::too_many_lines
)]

use numenomics_cert::{RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL};
use numenomics_lower::{SampleConfig, audit_plan, sample_posterior};
use numenomics_model::Posterior;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};

const R2D2M2_MULTILEVEL_NUM: &str = r"
module lower_test.r2d2m2_multilevel

model r2d2m2_multilevel[K = 6, J1, J2, Obs](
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
    let data_r2 = make_r2d2m2_data(6, 5, 3, 24);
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
fn dynamic_block_must_fix_2_reduce_in_obs_sd_and_offset_bind_and_audit() {
    let reg = ModuleRegistry::new();
    let (k, g1_len, g2_len, n) = (3_usize, 4_usize, 3_usize, 18_usize);
    let x_mat: Vec<f64> = (0..n * k)
        .map(|idx| 0.3 * ((idx * 5 + 1) as f64 * 0.37).sin())
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| i % g1_len).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 2 + 1) % g2_len).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 * ((i + 1) as f64 * 0.29).cos())
        .collect();
    let data = BoundData::new()
        .with_dim("K", k)
        .with_dim("G1", g1_len)
        .with_dim("G2", g2_len)
        .with_dim("Obs", n)
        .with_reals("X", x_mat)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y);

    let cases = [
        (
            "reduce_sum_obs_sd",
            "observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], sigma * exp(0.1 * sum(X[i])))",
        ),
        (
            "reduce_lse_obs_sd",
            "observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], exp(log_sum_exp(X[i])))",
        ),
        (
            "reduce_sum_offset",
            "observe y[i] ~ normal(sum(X[i]) + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))",
        ),
        (
            "reduce_mean_offset",
            "observe y[i] ~ normal(mean(X[i]) + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))",
        ),
        (
            "reduce_max_offset",
            "observe y[i] ~ normal(max(X[i]) + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))",
        ),
    ];

    for (name, obs_line) in cases {
        let src = format!(
            r"
module mf2.{name}
model {name}[K, G1, G2, Obs](
    X: real[Obs, K],
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {{
    sigma: positive ~ exponential(1.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    plate j in G1 {{
        eta_s[j] ~ normal(-0.2, 0.5)
        alpha[j] ~ normal(0.0, tau_a)
    }}
    plate m in G2 {{
        gamma[m] ~ normal(0.0, tau_g2)
    }}
    plate i in Obs {{
        {obs_line}
    }}
}}
"
        );
        let model = compile_source(&src, &reg, Some(name)).expect(name);
        let plan = compile_plan(&model, CompileOptions::default()).expect(name);
        let report = audit_plan(&plan, &data).expect(name);
        assert!(report.passed, "{name} audit_plan failed: {report:#?}");
    }
}

#[test]
#[ignore = "release micro-benchmark: run with `cargo test --release -p numenomics-lower --test integration bench_dynamic_block -- --ignored --nocapture`"]
fn bench_dynamic_block_uncollapsed_vs_collapsed() {
    use numenomics_model::Outcome;
    use std::time::Instant;

    let reg = ModuleRegistry::new();
    let seeds = [11_u64, 22, 33, 44, 55, 66];
    let min_ess = |out: &numenomics_lower::SampleOutput| -> f64 {
        out.summaries
            .iter()
            .filter_map(|s| s.ess_bulk)
            .fold(f64::INFINITY, f64::min)
    };

    // 1. Default-vs-default 6-seed benchmark on `gdsem_heteroscedastic` (G1=12, G2=10, N=80)
    //    comparing default `origin/main` (`with_dynamic_block(false)`) vs `DynamicBlock` (default).
    let m_gd = compile_source(
        GDSEM_HETEROSCEDASTIC_NUM,
        &reg,
        Some("gdsem_heteroscedastic"),
    )
    .expect("compile gdsem");
    let data_gd = make_gdsem_data(12, 10, 80);
    let plan_gd_base =
        compile_plan(&m_gd, CompileOptions::default().with_dynamic_block(false)).unwrap();
    let plan_gd_db = compile_plan(&m_gd, CompileOptions::default()).unwrap();
    assert!(
        plan_gd_db
            .non_centerings
            .iter()
            .any(|nc| nc.centered_name == "eta_s")
    );
    let post_gd_base = ReducedPosterior::bind(plan_gd_base, &data_gd).unwrap();
    let post_gd_db = ReducedPosterior::bind(plan_gd_db, &data_gd).unwrap();

    println!("\n[BENCH 6-seed default-vs-default: gdsem_heteroscedastic (G1=12,G2=10,N=80)]");
    let mut base_ess_s = Vec::new();
    let mut db_ess_s = Vec::new();
    let mut base_divs = 0usize;
    let mut db_divs = 0usize;
    for &seed in &seeds {
        let cfg = SampleConfig {
            n_chains: 4,
            n_warmup: 400,
            n_draws: 400,
            seed,
        };
        let out_b = sample_posterior(&post_gd_base, &cfg, "gdsem_base").unwrap();
        let out_d = sample_posterior(&post_gd_db, &cfg, "gdsem_db").unwrap();
        let eb = min_ess(&out_b) / (out_b.sample_ms.max(1) as f64 / 1000.0);
        let ed = min_ess(&out_d) / (out_d.sample_ms.max(1) as f64 / 1000.0);
        base_ess_s.push(eb);
        db_ess_s.push(ed);
        base_divs += out_b.divergences;
        db_divs += out_d.divergences;
        println!(
            "  seed={seed}: base({}D)={}ms divs={} minESS/s={eb:.1} | DynamicBlock({}D)={}ms divs={} minESS/s={ed:.1} ({:.2}x)",
            out_b.reduced_dim,
            out_b.sample_ms,
            out_b.divergences,
            out_d.reduced_dim,
            out_d.sample_ms,
            out_d.divergences,
            ed / eb.max(1e-9),
        );
    }
    let avg_b = base_ess_s.iter().sum::<f64>() / seeds.len() as f64;
    let avg_d = db_ess_s.iter().sum::<f64>() / seeds.len() as f64;
    println!(
        "  MEAN: base divs={base_divs} minESS/s={avg_b:.1} | DynamicBlock divs={db_divs} minESS/s={avg_d:.1} ({:.2}x)",
        avg_d / avg_b.max(1e-9)
    );

    // 2. Default-vs-default 6-seed benchmark on `r2d2m2_multilevel` (K=6, J1=15, J2=12, N=80)
    let m_r2 = compile_source(R2D2M2_MULTILEVEL_NUM, &reg, Some("r2d2m2_multilevel"))
        .expect("compile r2d2m2");
    let data_r2 = make_r2d2m2_data(6, 15, 12, 80);
    let post_r2_base = ReducedPosterior::bind(
        compile_plan(&m_r2, CompileOptions::default().with_dynamic_block(false)).unwrap(),
        &data_r2,
    )
    .unwrap();
    let post_r2_db = ReducedPosterior::bind(
        compile_plan(&m_r2, CompileOptions::default()).unwrap(),
        &data_r2,
    )
    .unwrap();

    println!("\n[BENCH 6-seed default-vs-default: r2d2m2_multilevel (K=6,J1=15,J2=12,N=80)]");
    let mut r2_b = Vec::new();
    let mut r2_d = Vec::new();
    for &seed in &seeds {
        let cfg = SampleConfig {
            n_chains: 4,
            n_warmup: 400,
            n_draws: 400,
            seed,
        };
        let out_b = sample_posterior(&post_r2_base, &cfg, "r2_base").unwrap();
        let out_d = sample_posterior(&post_r2_db, &cfg, "r2_db").unwrap();
        let eb = min_ess(&out_b) / (out_b.sample_ms.max(1) as f64 / 1000.0);
        let ed = min_ess(&out_d) / (out_d.sample_ms.max(1) as f64 / 1000.0);
        r2_b.push(eb);
        r2_d.push(ed);
        println!(
            "  seed={seed}: base({}D)={}ms divs={} minESS/s={eb:.1} | DynamicBlock({}D)={}ms divs={} minESS/s={ed:.1} ({:.2}x)",
            out_b.reduced_dim,
            out_b.sample_ms,
            out_b.divergences,
            out_d.reduced_dim,
            out_d.sample_ms,
            out_d.divergences,
            ed / eb.max(1e-9),
        );
    }
    let avg_r2_b = r2_b.iter().sum::<f64>() / seeds.len() as f64;
    let avg_r2_d = r2_d.iter().sum::<f64>() / seeds.len() as f64;
    println!(
        "  MEAN: base minESS/s={avg_r2_b:.1} | DynamicBlock minESS/s={avg_r2_d:.1} ({:.2}x)",
        avg_r2_d / avg_r2_b.max(1e-9)
    );

    // 3. Ridge regression B4 guard benchmark: K=20 N=500 and K=50 N=1000 (bind time + grad us).
    let ridge_src = r"
module bench.ridge
model ridge[K, Obs](X: real[Obs, K], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z[k] ~ normal(0.0, 1.0) }
    beta = tau * z
    plate i in Obs { observe y[i] ~ normal(a + dot(X[i], beta), sigma) }
}
";
    let m_ridge = compile_source(ridge_src, &reg, Some("ridge")).unwrap();
    for &(k, n) in &[(20_usize, 500_usize), (50_usize, 1000_usize)] {
        let d = BoundData::new()
            .with_dim("K", k)
            .with_dim("Obs", n)
            .with_reals("X", (0..n * k).map(|i| 0.3 * (i as f64).sin()).collect())
            .with_reals("y", (0..n).map(|i| 0.5 * (i as f64).cos()).collect());
        let t0 = Instant::now();
        let plan = compile_plan(&m_ridge, CompileOptions::default()).unwrap();
        assert!(plan.dynamic_block_eliminations.is_empty());
        let post = ReducedPosterior::bind(plan, &d).unwrap();
        let bind_ms = t0.elapsed().as_secs_f64() * 1e3;
        let q = vec![0.1; post.layout().total_dim];
        let mut g = vec![0.0; q.len()];
        let mut eval = post.evaluator();
        let iters = 2000_usize;
        let t1 = Instant::now();
        for _ in 0..iters {
            assert!(matches!(eval.value_grad(&q, &mut g), Outcome::Finite(_)));
        }
        let grad_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        println!(
            "\n[BENCH Ridge K={k}, N={n}]: bind={bind_ms:.2} ms, val_grad={grad_us:.2} us (DynamicBlock declined cleanly)"
        );
    }

    // 4. Opus Must-Fix #1 regression suite:
    //    (a) `a + b*t[i] + dot(X[i], beta) + u[g[i]]` at K=50, N=1000 (bind + grad) & K=20, N=500
    //    (b) Heteroscedastic Ridge `sigma = exp(c + b*t[i])`, K=20, N=500
    //    (c) Large-N `gdsem (G1=30, G2=20, N=2000)` (group-hoisted O(G + a_nnz)!)
    //    (d) `crossed effects + covariate (N=2000)`
    let mixed_cov_src = r"
module bench.mixed_cov
model mixed_cov[K, G, Obs](X: real[Obs, K], g: index[G][Obs], t: real[Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau_b: positive ~ half_normal(1.0)
    tau_u: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z_b[k] ~ normal(0.0, 1.0) }
    plate j in G { z_u[j] ~ normal(0.0, 1.0) }
    beta = tau_b * z_b
    u = tau_u * z_u
    plate i in Obs { observe y[i] ~ normal(a + b * t[i] + dot(X[i], beta) + u[g[i]], sigma) }
}
";
    let m_mc = compile_source(mixed_cov_src, &reg, Some("mixed_cov")).unwrap();
    let p_mc = compile_plan(&m_mc, CompileOptions::default()).unwrap();
    assert!(
        p_mc.dynamic_block_eliminations.is_empty(),
        "mixed_cov must decline DynamicBlock (no O(N*K^2) blowup)"
    );
    let (k_mc, g_mc, n_mc) = (50_usize, 20_usize, 1000_usize);
    let d_mc = BoundData::new()
        .with_dim("K", k_mc)
        .with_dim("G", g_mc)
        .with_dim("Obs", n_mc)
        .with_reals(
            "X",
            (0..n_mc * k_mc).map(|i| 0.3 * (i as f64).sin()).collect(),
        )
        .with_indices("g", &(0..n_mc).map(|i| i % g_mc).collect::<Vec<_>>())
        .with_reals("t", (0..n_mc).map(|i| 0.1 * (i as f64 * 0.01)).collect())
        .with_reals("y", (0..n_mc).map(|i| 0.5 * (i as f64).cos()).collect());
    let t0 = Instant::now();
    let post_mc = ReducedPosterior::bind(p_mc, &d_mc).unwrap();
    let bind_mc_ms = t0.elapsed().as_secs_f64() * 1e3;
    let q_mc = vec![0.1; post_mc.layout().total_dim];
    let mut g_buf = vec![0.0; q_mc.len()];
    let mut ev_mc = post_mc.evaluator();
    let t1 = Instant::now();
    for _ in 0..500 {
        assert!(matches!(
            ev_mc.value_grad(&q_mc, &mut g_buf),
            Outcome::Finite(_)
        ));
    }
    let grad_mc_us = t1.elapsed().as_secs_f64() * 1e6 / 500.0;
    println!(
        "[BENCH mixed_cov K=50, G=20, N=1000]: bind={bind_mc_ms:.2} ms, val_grad={grad_mc_us:.2} us (declined cleanly)"
    );

    let hetero_ridge_src = r"
module bench.hetero_ridge
model hetero_ridge[K, Obs](X: real[Obs, K], t: real[Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    c ~ normal(0.0, 1.0)
    b ~ normal(0.0, 0.5)
    tau: positive ~ half_normal(1.0)
    plate k in K { z[k] ~ normal(0.0, 1.0) }
    beta = tau * z
    plate i in Obs { observe y[i] ~ normal(a + dot(X[i], beta), exp(c + b * t[i])) }
}
";
    let m_hr = compile_source(hetero_ridge_src, &reg, Some("hetero_ridge")).unwrap();
    let p_hr = compile_plan(&m_hr, CompileOptions::default()).unwrap();
    assert!(
        p_hr.dynamic_block_eliminations.is_empty(),
        "hetero_ridge must decline DynamicBlock"
    );

    let crossed_cov_src = r"
module bench.crossed_cov
model crossed_cov[G1, G2, Obs](g1: index[G1][Obs], g2: index[G2][Obs], t: real[Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau1: positive ~ half_normal(1.0)
    tau2: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in G1 { z1[j] ~ normal(0.0, 1.0) }
    plate m in G2 { z2[m] ~ normal(0.0, 1.0) }
    u1 = tau1 * z1
    u2 = tau2 * z2
    plate i in Obs { observe y[i] ~ normal(a + b * t[i] + u1[g1[i]] + u2[g2[i]], sigma) }
}
";
    let model_crossed = compile_source(crossed_cov_src, &reg, Some("crossed_cov")).unwrap();
    let plan_crossed = compile_plan(&model_crossed, CompileOptions::default()).unwrap();
    assert!(
        plan_crossed.dynamic_block_eliminations.is_empty(),
        "crossed_cov (homoscedastic plate-varying offset) must decline DynamicBlock"
    );

    // 5. Verify all 4 Final-Fix-#2 shapes decline cleanly and match `main` gradient speed:
    //    (1) `a + dot(X[i], beta) + u[g[i]]`, `K=50, J=20, N=1000`
    //    (2) `gdsem + b*t[i]`, `J=30, K=20, N=2000`
    //    (3) `paired v[h[i]] - v[h2[i]]`, `N=2000`
    //    (4) `gdsem` with two maps `exp(es[g[i]] + eh[h[i]])`, `N=2000`
    for (name, src, data) in [
        (
            "mixed_no_cov_k50_n1000",
            r"
module bench.mixed_no_cov
model mixed_no_cov[K, J, Obs](X: real[Obs, K], g: index[J][Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    tau_b: positive ~ half_normal(1.0)
    tau_u: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z_b[k] ~ normal(0.0, 1.0) }
    plate j in J { z_u[j] ~ normal(0.0, 1.0) }
    beta = tau_b * z_b
    u = tau_u * z_u
    plate i in Obs { observe y[i] ~ normal(a + dot(X[i], beta) + u[g[i]], sigma) }
}
",
            BoundData::new()
                .with_dim("K", 50)
                .with_dim("J", 20)
                .with_dim("Obs", 1000)
                .with_reals(
                    "X",
                    (0..50_000)
                        .map(|i| 0.2 * (f64::from(i) * 0.13).sin())
                        .collect(),
                )
                .with_indices("g", &(0..1000).map(|i| i % 20).collect::<Vec<_>>())
                .with_reals(
                    "y",
                    (0..1000)
                        .map(|i| 0.5 * (f64::from(i) * 0.2).cos())
                        .collect(),
                ),
        ),
        (
            "gdsem_plus_cov_n2000",
            r"
module bench.gdsem_plus_cov
model gdsem_plus_cov[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    t: real[Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.2, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 { gamma[m] ~ normal(0.0, tau_g2) }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + b * t[i] + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
",
            BoundData::new()
                .with_dim("G1", 30)
                .with_dim("G2", 20)
                .with_dim("Obs", 2000)
                .with_indices("g1", &(0..2000).map(|i| i % 30).collect::<Vec<_>>())
                .with_indices(
                    "g2",
                    &(0..2000).map(|i| (i * 7 + 3) % 20).collect::<Vec<_>>(),
                )
                .with_reals(
                    "t",
                    (0..2000).map(|i| 0.01 * (f64::from(i) - 1000.0)).collect(),
                )
                .with_reals(
                    "y",
                    (0..2000)
                        .map(|i| 0.5 * (f64::from(i) * 0.2).cos())
                        .collect(),
                ),
        ),
        (
            "paired_repeated_n2000",
            r"
module bench.paired_repeated
model paired_repeated[H, Obs](h1: index[H][Obs], h2: index[H][Obs], y: real[Obs]) {
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in H { z[j] ~ normal(0.0, 1.0) }
    v = tau * z
    plate i in Obs { observe y[i] ~ normal(v[h1[i]] - v[h2[i]], sigma) }
}
",
            BoundData::new()
                .with_dim("H", 30)
                .with_dim("Obs", 2000)
                .with_indices("h1", &(0..2000).map(|i| i % 30).collect::<Vec<_>>())
                .with_indices(
                    "h2",
                    &(0..2000).map(|i| (i * 5 + 1) % 30).collect::<Vec<_>>(),
                )
                .with_reals(
                    "y",
                    (0..2000)
                        .map(|i| 0.5 * (f64::from(i) * 0.2).cos())
                        .collect(),
                ),
        ),
        (
            "gdsem_two_maps_n2000",
            r"
module bench.gdsem_two_maps
model gdsem_two_maps[G1, G2, Obs](g1: index[G1][Obs], g2: index[G2][Obs], y: real[Obs]) {
    mu0 ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    plate j in G1 {
        es[j] ~ normal(-0.2, 0.5)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 {
        eh[m] ~ normal(0.0, 0.5)
        gamma[m] ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + alpha[g1[i]] + gamma[g2[i]], exp(es[g1[i]] + eh[g2[i]]))
    }
}
",
            BoundData::new()
                .with_dim("G1", 30)
                .with_dim("G2", 20)
                .with_dim("Obs", 2000)
                .with_indices("g1", &(0..2000).map(|i| i % 30).collect::<Vec<_>>())
                .with_indices(
                    "g2",
                    &(0..2000).map(|i| (i * 7 + 3) % 20).collect::<Vec<_>>(),
                )
                .with_reals(
                    "y",
                    (0..2000)
                        .map(|i| 0.5 * (f64::from(i) * 0.2).cos())
                        .collect(),
                ),
        ),
    ] {
        let m = compile_source(src, &reg, None).expect(name);
        let p = compile_plan(&m, CompileOptions::default()).expect(name);
        assert!(
            p.dynamic_block_eliminations.is_empty(),
            "{name} must decline DynamicBlock under unified cost gate"
        );
        let tb = Instant::now();
        let post = ReducedPosterior::bind(p, &data).expect(name);
        let bind_ms = tb.elapsed().as_secs_f64() * 1e3;
        let q = vec![0.05; post.layout().total_dim];
        let mut gb = vec![0.0; q.len()];
        let mut ev = post.evaluator();
        let tg = Instant::now();
        for _ in 0..500 {
            assert!(matches!(ev.value_grad(&q, &mut gb), Outcome::Finite(_)));
        }
        let grad_us = tg.elapsed().as_secs_f64() * 1e6 / 500.0;
        println!(
            "[BENCH {name}]: bind={bind_ms:.2} ms, val_grad={grad_us:.2} us (declined cleanly)"
        );
    }

    // Large-N `gdsem_heteroscedastic` (G1=30, G2=20, N=2000) with group-hoisted O(G + a_nnz)!
    let data_gd_lg = make_gdsem_data(30, 20, 2000);
    let post_gd_lg_b = ReducedPosterior::bind(
        compile_plan(&m_gd, CompileOptions::default().with_dynamic_block(false)).unwrap(),
        &data_gd_lg,
    )
    .unwrap();
    let post_gd_lg_d = ReducedPosterior::bind(
        compile_plan(&m_gd, CompileOptions::default()).unwrap(),
        &data_gd_lg,
    )
    .unwrap();
    let cfg_lg = SampleConfig {
        n_chains: 4,
        n_warmup: 300,
        n_draws: 300,
        seed: 42,
    };
    let out_lg_b = sample_posterior(&post_gd_lg_b, &cfg_lg, "gdsem_lg_base").unwrap();
    let out_lg_d = sample_posterior(&post_gd_lg_d, &cfg_lg, "gdsem_lg_db").unwrap();
    let e_lg_b = min_ess(&out_lg_b) / (out_lg_b.sample_ms.max(1) as f64 / 1000.0);
    let e_lg_d = min_ess(&out_lg_d) / (out_lg_d.sample_ms.max(1) as f64 / 1000.0);
    println!(
        "[BENCH gdsem_heteroscedastic LARGE-N (G1=30,G2=20,N=2000)]: \
         base({}D)={}ms divs={} minESS/s={e_lg_b:.1} | \
         DynamicBlock({}D)={}ms divs={} minESS/s={e_lg_d:.1} ({:.2}x)",
        out_lg_b.reduced_dim,
        out_lg_b.sample_ms,
        out_lg_b.divergences,
        out_lg_d.reduced_dim,
        out_lg_d.sample_ms,
        out_lg_d.divergences,
        e_lg_d / e_lg_b.max(1e-9),
    );
}

fn make_hsgp_ablation_data(m: usize, n: usize) -> BoundData {
    let l_bound = 1.5_f64;
    let omega: Vec<f64> = (1..=m)
        .map(|k| (k as f64) * std::f64::consts::PI / (2.0 * l_bound))
        .collect();
    let norm = (1.0 / l_bound).sqrt();
    let mut phi = vec![0.0_f64; n * m];
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let x_i = -1.0 + 2.0 * (i as f64) / ((n - 1).max(1) as f64);
        for k in 0..m {
            phi[i * m + k] = norm * (omega[k] * (x_i + l_bound)).sin();
        }
        y[i] = 0.4
            + 0.85 * (2.2 * x_i).sin()
            + 0.3 * (4.5 * x_i).cos()
            + 0.12 * ((i * 7 + 3) as f64 * 0.31).sin();
    }
    BoundData::new()
        .with_dim("M", m)
        .with_dim("Obs", n)
        .with_reals("Phi", phi)
        .with_reals("omega", omega)
        .with_reals("y", y)
}

#[test]
fn dynamic_block_v090_hsgp_horseshoe_and_brownian_pass_full_audit_plan() {
    let reg = ModuleRegistry::new();

    // 1. HSGP M=32, N=64
    let hsgp_src = r"
module audit.hsgp_m32
model hsgp_m32[M = 32, Obs](Phi: real[Obs, M], omega: real[M], y: real[Obs]) {
    intercept ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ inv_gamma(3.0, 1.0)
    sigma: positive ~ exponential(1.0)
    spd_sqrt = alpha * sqrt(sqrt(2.0 * 3.141592653589793) * ell * exp(-0.5 * (ell * omega) * (ell * omega)))
    plate m in M { z[m] ~ normal(0.0, 1.0) }
    beta = spd_sqrt * z
    plate i in Obs { observe y[i] ~ normal(intercept + dot(Phi[i], beta), sigma) }
}
";
    let m_hsgp = compile_source(hsgp_src, &reg, Some("hsgp_m32")).unwrap();
    let p_hsgp = compile_plan(&m_hsgp, CompileOptions::default()).unwrap();
    assert_eq!(p_hsgp.dynamic_block_eliminations.len(), 1);
    let rep_hsgp = audit_plan(&p_hsgp, &make_hsgp_ablation_data(32, 64)).unwrap();
    assert!(rep_hsgp.passed, "HSGP audit_plan failed: {rep_hsgp:#?}");

    // 2. P >> N Horseshoe (N=16, P=48 -> Woodbury dual path + full audit_plan!)
    let hs_src = r"
module audit.horseshoe_p48
model horseshoe_p48[P = 48, Obs](X: real[Obs, P], y: real[Obs]) {
    intercept ~ normal(0.0, 2.0)
    tau: positive ~ half_cauchy(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {
        lam[j]: positive ~ half_cauchy(1.0)
        z[j] ~ normal(0.0, 1.0)
    }
    beta = (tau * lam) * z
    plate i in Obs { observe y[i] ~ normal(intercept + dot(X[i], beta), sigma) }
}
";
    let m_hs = compile_source(hs_src, &reg, Some("horseshoe_p48")).unwrap();
    let p_hs = compile_plan(&m_hs, CompileOptions::default()).unwrap();
    assert_eq!(p_hs.dynamic_block_eliminations.len(), 1);
    let d_hs = BoundData::new()
        .with_dim("P", 48)
        .with_dim("Obs", 16)
        .with_reals(
            "X",
            (0..16 * 48)
                .map(|i| 0.4 * ((i * 7 + 1) as f64 * 0.23).sin())
                .collect(),
        )
        .with_reals("y", (0..16).map(|i| 0.5 + 0.3 * (i as f64).cos()).collect());
    let rep_hs = audit_plan(&p_hs, &d_hs).unwrap();
    assert!(rep_hs.passed, "Horseshoe audit_plan failed: {rep_hs:#?}");

    // 3. BrownianMotionUnknownScalesMissingMiddle (T=32, missing t=10..20, D=34 -> 2!)
    let bm_src = r"
module audit.brownian_mm
model brownian_mm[seq T, Obs](obs_idx: index[T][Obs], y: real[Obs]) {
    sigma_innov: positive ~ log_normal(0.0, 2.0)
    sigma_obs: positive ~ log_normal(0.0, 2.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1]), sigma_innov)
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
    let m_bm = compile_source(bm_src, &reg, Some("brownian_mm")).unwrap();
    let p_bm = compile_plan(&m_bm, CompileOptions::default()).unwrap();
    assert_eq!(p_bm.dynamic_block_eliminations.len(), 1);
    let obs_idx: Vec<usize> = (0..32).filter(|&t| !(10..20).contains(&t)).collect();
    let y_bm: Vec<f64> = obs_idx
        .iter()
        .map(|&t| 0.3 * ((t as f64) * 0.25).sin() + 0.05 * (t as f64))
        .collect();
    let d_bm = BoundData::new()
        .with_dim("T", 32)
        .with_dim("Obs", obs_idx.len())
        .with_indices("obs_idx", &obs_idx)
        .with_reals("y", y_bm);
    let rep_bm = audit_plan(&p_bm, &d_bm).unwrap();
    assert!(rep_bm.passed, "Brownian audit_plan failed: {rep_bm:#?}");
}

#[test]
#[ignore = "release ablation benchmark: run with `taskset -c 0 cargo test --release -p numenomics-lower --test integration bench_v090_hsgp_horseshoe_ssm_ablation -- --ignored --nocapture`"]
fn bench_v090_hsgp_horseshoe_ssm_ablation() {
    use numenomics_model::Outcome;
    use std::time::Instant;

    let reg = ModuleRegistry::new();
    let min_ess = |out: &numenomics_lower::SampleOutput| -> f64 {
        out.summaries
            .iter()
            .filter_map(|s| s.ess_bulk)
            .fold(f64::INFINITY, f64::min)
    };
    let eval_us = |post: &ReducedPosterior, iters: usize| -> f64 {
        let q = vec![-0.2; post.layout().total_dim];
        let mut g = vec![0.0; q.len()];
        let mut ev = post.evaluator();
        for _ in 0..20 {
            let _ = ev.value_grad(&q, &mut g);
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(matches!(ev.value_grad(&q, &mut g), Outcome::Finite(_)));
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    };

    println!("\n=== v0.9.0 DynamicBlock Multi-Shape Ablation (uncollapsed vs collapsed) ===");

    // 1. HSGP M = 32, 64, 128
    for &(m, n) in &[(32_usize, 137_usize), (64, 137), (128, 256)] {
        let src = format!(
            r"
module ablation.hsgp_{m}
model hsgp_{m}[M = {m}, Obs](Phi: real[Obs, M], omega: real[M], y: real[Obs]) {{
    intercept ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ inv_gamma(3.0, 1.0)
    sigma: positive ~ exponential(1.0)
    spd_sqrt = alpha * sqrt(sqrt(2.0 * 3.141592653589793) * ell * exp(-0.5 * (ell * omega) * (ell * omega)))
    plate m in M {{ z[m] ~ normal(0.0, 1.0) }}
    beta = spd_sqrt * z
    plate i in Obs {{ observe y[i] ~ normal(intercept + dot(Phi[i], beta), sigma) }}
}}
"
        );
        let model = compile_source(&src, &reg, None).unwrap();
        let data = make_hsgp_ablation_data(m, n);

        let tb0 = Instant::now();
        let plan_b =
            compile_plan(&model, CompileOptions::default().with_dynamic_block(false)).unwrap();
        let post_b = ReducedPosterior::bind(plan_b, &data).unwrap();
        let compile_b_ms = tb0.elapsed().as_secs_f64() * 1e3;

        let td0 = Instant::now();
        let plan_d = compile_plan(&model, CompileOptions::default()).unwrap();
        assert_eq!(plan_d.dynamic_block_eliminations.len(), 1);
        let post_d = ReducedPosterior::bind(plan_d, &data).unwrap();
        let compile_d_ms = td0.elapsed().as_secs_f64() * 1e3;

        let us_b = eval_us(&post_b, 500);
        let us_d = eval_us(&post_d, 500);

        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 300,
            seed: 42,
        };
        let out_b = sample_posterior(&post_b, &cfg, "hsgp_base").unwrap();
        let out_d = sample_posterior(&post_d, &cfg, "hsgp_db").unwrap();
        let ess_b = min_ess(&out_b) / (out_b.sample_ms.max(1) as f64 / 1000.0);
        let ess_d = min_ess(&out_d) / (out_d.sample_ms.max(1) as f64 / 1000.0);

        println!(
            "[HSGP M={m:>3}, N={n:>3}] \
             base({:>3}D): bind={compile_b_ms:6.2}ms grad={us_b:7.2}us sample={:>4}ms divs={:>2} minESS/s={ess_b:8.1} | \
             DB({:>2}D): bind={compile_d_ms:6.2}ms grad={us_d:7.2}us sample={:>4}ms divs={:>2} minESS/s={ess_d:8.1} ({:.2}x)",
            out_b.reduced_dim,
            out_b.sample_ms,
            out_b.divergences,
            out_d.reduced_dim,
            out_d.sample_ms,
            out_d.divergences,
            ess_d / ess_b.max(1e-9),
        );
    }

    // 2. P >> N Horseshoe (N=32, P=96)
    {
        let (n, p) = (32_usize, 96_usize);
        let src = format!(
            r"
module ablation.horseshoe_p96
model horseshoe_p96[P = {p}, Obs](X: real[Obs, P], y: real[Obs]) {{
    intercept ~ normal(0.0, 2.0)
    tau: positive ~ half_cauchy(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {{
        lam[j]: positive ~ half_cauchy(1.0)
        z[j] ~ normal(0.0, 1.0)
    }}
    beta = (tau * lam) * z
    plate i in Obs {{ observe y[i] ~ normal(intercept + dot(X[i], beta), sigma) }}
}}
"
        );
        let model = compile_source(&src, &reg, None).unwrap();
        let x_mat: Vec<f64> = (0..n * p)
            .map(|i| 0.4 * ((i * 13 + 5) as f64 * 0.27).sin())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                0.6 + 1.2 * x_mat[i * p] - 0.8 * x_mat[i * p + 7] + 0.2 * ((i + 1) as f64).cos()
            })
            .collect();
        let data = BoundData::new()
            .with_dim("P", p)
            .with_dim("Obs", n)
            .with_reals("X", x_mat)
            .with_reals("y", y);

        let tb0 = Instant::now();
        let plan_b =
            compile_plan(&model, CompileOptions::default().with_dynamic_block(false)).unwrap();
        let post_b = ReducedPosterior::bind(plan_b, &data).unwrap();
        let compile_b_ms = tb0.elapsed().as_secs_f64() * 1e3;

        let td0 = Instant::now();
        let plan_d = compile_plan(&model, CompileOptions::default()).unwrap();
        assert_eq!(plan_d.dynamic_block_eliminations.len(), 1);
        let post_d = ReducedPosterior::bind(plan_d, &data).unwrap();
        let compile_d_ms = td0.elapsed().as_secs_f64() * 1e3;

        let us_b = eval_us(&post_b, 500);
        let us_d = eval_us(&post_d, 500);

        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 300,
            seed: 42,
        };
        let out_b = sample_posterior(&post_b, &cfg, "hs_base").unwrap();
        let out_d = sample_posterior(&post_d, &cfg, "hs_db").unwrap();
        let ess_b = min_ess(&out_b) / (out_b.sample_ms.max(1) as f64 / 1000.0);
        let ess_d = min_ess(&out_d) / (out_d.sample_ms.max(1) as f64 / 1000.0);

        println!(
            "[Horseshoe N={n:>2}, P={p:>2}] \
             base({:>3}D): bind={compile_b_ms:6.2}ms grad={us_b:7.2}us sample={:>4}ms divs={:>2} minESS/s={ess_b:8.1} | \
             DB({:>2}D): bind={compile_d_ms:6.2}ms grad={us_d:7.2}us sample={:>4}ms divs={:>2} minESS/s={ess_d:8.1} ({:.2}x)",
            out_b.reduced_dim,
            out_b.sample_ms,
            out_b.divergences,
            out_d.reduced_dim,
            out_d.sample_ms,
            out_d.divergences,
            ess_d / ess_b.max(1e-9),
        );
    }

    // 3. BrownianMotionUnknownScalesMissingMiddle T = 16, 32, 64
    let bm_src = r"
module ablation.brownian_mm
model brownian_mm[seq T, Obs](obs_idx: index[T][Obs], y: real[Obs]) {
    sigma_innov: positive ~ log_normal(0.0, 2.0)
    sigma_obs: positive ~ log_normal(0.0, 2.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1]), sigma_innov)
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
    let m_bm = compile_source(bm_src, &reg, Some("brownian_mm")).unwrap();
    for &(t_len, miss_lo, miss_hi) in &[(16_usize, 5_usize, 11_usize), (32, 10, 20), (64, 20, 40)] {
        let obs_idx: Vec<usize> = (0..t_len)
            .filter(|&t| t < miss_lo || t >= miss_hi)
            .collect();
        let y: Vec<f64> = obs_idx
            .iter()
            .map(|&t| 0.35 * ((t as f64) * 0.25).sin() + 0.06 * (t as f64))
            .collect();
        let data = BoundData::new()
            .with_dim("T", t_len)
            .with_dim("Obs", obs_idx.len())
            .with_indices("obs_idx", &obs_idx)
            .with_reals("y", y);

        let tb0 = Instant::now();
        let plan_b =
            compile_plan(&m_bm, CompileOptions::default().with_dynamic_block(false)).unwrap();
        let post_b = ReducedPosterior::bind(plan_b, &data).unwrap();
        let compile_b_ms = tb0.elapsed().as_secs_f64() * 1e3;

        let td0 = Instant::now();
        let plan_d = compile_plan(&m_bm, CompileOptions::default()).unwrap();
        assert_eq!(plan_d.dynamic_block_eliminations.len(), 1);
        let post_d = ReducedPosterior::bind(plan_d, &data).unwrap();
        let compile_d_ms = td0.elapsed().as_secs_f64() * 1e3;

        let us_b = eval_us(&post_b, 2000);
        let us_d = eval_us(&post_d, 2000);

        let cfg = SampleConfig {
            n_chains: 4,
            n_warmup: 400,
            n_draws: 400,
            seed: 42,
        };
        let out_b = sample_posterior(&post_b, &cfg, "bm_base").unwrap();
        let out_d = sample_posterior(&post_d, &cfg, "bm_db").unwrap();
        let ess_b = min_ess(&out_b) / (out_b.sample_ms.max(1) as f64 / 1000.0);
        let ess_d = min_ess(&out_d) / (out_d.sample_ms.max(1) as f64 / 1000.0);

        println!(
            "[BrownianMM T={t_len:>2} (miss {miss_lo}..{miss_hi})] \
             base({:>2}D): bind={compile_b_ms:6.2}ms grad={us_b:6.2}us sample={:>4}ms divs={:>3} minESS/s={ess_b:8.1} | \
             DB({:>2}D): bind={compile_d_ms:6.2}ms grad={us_d:6.2}us sample={:>4}ms divs={:>3} minESS/s={ess_d:8.1} ({:.2}x)",
            out_b.reduced_dim,
            out_b.sample_ms,
            out_b.divergences,
            out_d.reduced_dim,
            out_d.sample_ms,
            out_d.divergences,
            ess_d / ess_b.max(1e-9),
        );
    }
}
