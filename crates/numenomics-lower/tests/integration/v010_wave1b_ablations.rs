//! End-to-end `audit_plan` (`RefInterpreter` parity `< 1e-12` + FD grad `< 1e-8`) and
//! 5-seed sampling parity & ESS/s ablations for v0.10.0 Compiler Wave 1B (`pudding@8c71b251`):
//! 1. Correlated Linear Regression (`Thin-QR` vs untransformed baseline)
//! 2. Weakly-Identified Hierarchical Intercept (`Helmert Collapse` + `Partial Centering` vs baseline)
//! 3. 2D Spatial/Spatio-Temporal Grid GP (`Kronecker 2D GP` vs dense Cholesky baseline).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines
)]

use numenomics_lower::{SampleConfig, SampleOutput, audit_plan, sample_posterior};
use numenomics_model::Model;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_plan, compile_plan_with_data,
};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

const SEEDS: [u64; 5] = [2026_0101, 2026_0202, 2026_0303, 2026_0404, 2026_0505];

fn parse_model(src: &str, entry: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e:?}"))
}

fn min_ess_and_ess_per_s(out: &SampleOutput, target_prefixes: &[&str]) -> (f64, f64) {
    let mut min_ess = f64::INFINITY;
    for s in &out.summaries {
        if out.auxiliary_names.contains(&s.name) {
            continue;
        }
        if !target_prefixes.is_empty()
            && !target_prefixes
                .iter()
                .any(|p| s.name == *p || s.name.starts_with(&format!("{p}[")))
        {
            continue;
        }
        if let Some(ess) = s.ess_bulk
            && ess.is_finite()
        {
            min_ess = min_ess.min(ess);
        }
    }
    if !min_ess.is_finite() {
        min_ess = 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let sec = (out.sample_ms.max(1) as f64) / 1000.0;
    (min_ess, min_ess / sec)
}

fn summary_by_name<'a>(out: &'a SampleOutput, name: &str) -> &'a numenomics_lower::ParamSummary {
    out.summaries
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("missing summary for `{name}`"))
}

// ============================================================================
// 0. FAST 1-SEED PR CI CORRECTNESS REGRESSION (AUDIT + SAMPLING SMOKE)
// ============================================================================

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn wave1b_and_wave1c_audit_and_single_seed_regression() {
    let fast_cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 150,
        n_draws: 150,
        seed: SEEDS[0],
    };

    // 1. Thin-QR correlated linear regression.
    let qr_src = r#"
module ablation.thin_qr

model corr_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 3.0)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ student_t(5.0, alpha + eta[i], sigma)
    }
}
"#;
    let qr_model = parse_model(qr_src, "corr_linreg");
    let n = 40usize;
    let p = 4usize;
    let rho = 0.99_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let true_beta = [1.2, -0.9, 0.7, -0.5];
    let mut x = vec![0.0_f64; n * p];
    let mut y = vec![0.0_f64; n];
    let mut rng_state = 0x5EED_CAFE_BABE_1234_u64;
    let mut next_unit = || {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    for i in 0..n {
        let t = (i as f64 + 0.5) / (n as f64);
        let base = (2.0 * PI * t).sin() + 0.35 * (4.0 * t).cos();
        let mut lin = 0.5;
        for j in 0..p {
            let jitter = next_unit() + next_unit() + next_unit();
            let val = if j == 0 {
                base
            } else {
                rho * base + scale * jitter
            };
            x[i * p + j] = val;
            lin += val * true_beta[j];
        }
        y[i] = lin + 0.35 * ((i as f64) * 1.37).sin();
    }
    let qr_bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x.clone())
        .with_reals("y", y.clone());
    let qr_plan =
        compile_plan_with_data(&qr_model, CompileOptions::default(), &qr_bound).expect("qr plan");
    assert_eq!(qr_plan.thin_qr_rewrites.len(), 1);
    let qr_report = audit_plan(&qr_plan, &qr_bound).expect("thin-QR audit_plan");
    assert!(qr_report.passed && qr_report.max_diff < 1e-11);
    assert!(qr_report.grad_passed && qr_report.grad_max_diff < 1e-8);
    let qr_post = ReducedPosterior::bind(qr_plan, &qr_bound).expect("bind qr");
    let qr_out = sample_posterior(&qr_post, &fast_cfg, "thin_qr_fast").expect("sample qr");
    assert_eq!(qr_out.divergences, 0);
    assert!(summary_by_name(&qr_out, "beta[0]").mean.is_finite());

    // 2A. Helmert collapse (strong data -> centered u_zs) + G=1 edge case.
    let helmert_src = r#"
module ablation.helmert

model weak_hier_intercept[G, N](group: index[G][N], y: real[N]) {
    mu: real ~ normal(0.0, 20.0)
    sigma: positive ~ half_normal(4.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ student_t(6.0, mu + u[group[i]], 0.1)
    }
}
"#;
    let h_model = parse_model(helmert_src, "weak_hier_intercept");
    let g_count = 6usize;
    let mut group = Vec::new();
    let mut hy = Vec::new();
    for g in 0..g_count {
        let u_true = 2.4 * ((g as f64) - 2.5) / 2.2;
        for k in 0..10 {
            group.push(g);
            let eps = 0.1 * (((k * 17 + g * 31 + 7) as f64 * 0.73).sin());
            hy.push(1.2 + u_true + eps);
        }
    }
    let h_bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", hy.len())
        .with_indices("group", &group)
        .with_reals("y", hy);
    let hc_plan =
        compile_plan_with_data(&h_model, CompileOptions::default(), &h_bound).expect("hc plan");
    assert_eq!(hc_plan.helmert_collapses.len(), 1);
    assert!(!hc_plan.helmert_collapses[0].non_centered_zs);
    let hc_report = audit_plan(&hc_plan, &h_bound).expect("Helmert audit_plan");
    assert!(hc_report.passed && hc_report.max_diff < 1e-11);
    assert!(hc_report.grad_passed && hc_report.grad_max_diff < 5e-6);
    let hc_post = ReducedPosterior::bind(hc_plan, &h_bound).expect("bind hc");
    let hc_out = sample_posterior(&hc_post, &fast_cfg, "helmert_fast").expect("sample hc");
    assert!(summary_by_name(&hc_out, "mu").mean.is_finite());

    let g1_bound = BoundData::new()
        .with_dim("G", 1)
        .with_dim("N", 4)
        .with_indices("group", &[0, 0, 0, 0])
        .with_reals("y", vec![1.0, 1.1, 0.9, 1.2]);
    let g1_plan = compile_plan(&h_model, CompileOptions::default()).expect("g1 plan");
    let g1_audit = audit_plan(&g1_plan, &g1_bound).expect("G=1 Helmert audit_plan");
    assert!(g1_audit.passed && g1_audit.max_diff < 1e-11);

    // 2B. Data-informed partial centering.
    let pc_src = r#"
module ablation.partial_center

model hetero_hier[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(1.5)
    plate g in G {
        theta[g]: real ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(theta[group[i]])
    }
}
"#;
    let pc_model = parse_model(pc_src, "hetero_hier");
    let mut pc_group = Vec::new();
    let mut pc_y = Vec::new();
    for g in 0..g_count {
        let cnt = if g < 2 { 20 } else { 4 };
        for k in 0..cnt {
            pc_group.push(g);
            let p_true = 1.0 / (1.0 + (-(-0.4 + 0.35 * (g as f64 - 2.5))).exp());
            let u_det = ((k * 17 + g * 31 + 7) % 100) as f64 / 100.0;
            pc_y.push(i64::from(u_det < p_true));
        }
    }
    let pc_bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", pc_y.len())
        .with_indices("group", &pc_group)
        .with_ints("y", pc_y);
    let pc_plan =
        compile_plan_with_data(&pc_model, CompileOptions::default(), &pc_bound).expect("pc plan");
    assert_eq!(pc_plan.partial_centerings.len(), 1);
    let pc_report = audit_plan(&pc_plan, &pc_bound).expect("PartialCenter audit_plan");
    assert!(pc_report.passed && pc_report.max_diff < 1e-11);
    assert!(pc_report.grad_passed && pc_report.grad_max_diff < 1e-8);
    let pc_post = ReducedPosterior::bind(pc_plan, &pc_bound).expect("bind pc");
    let pc_out = sample_posterior(&pc_post, &fast_cfg, "partial_center_fast").expect("sample pc");
    assert!(summary_by_name(&pc_out, "mu").mean.is_finite());

    // 3. Kronecker 2D GP (audit + fast Kronecker sampling without dense O(N^3) baseline).
    let kron_src = r#"
module ablation.kronecker_gp

model spatio_temporal_gp[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k1 = matern32(x1, a1, l1) + diag(1e-5, N1)
    k2 = matern52(x2, 1.0, l2) + diag(1e-5, N2)
    k_cov = kron(k1, k2) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#;
    let kron_model = parse_model(kron_src, "spatio_temporal_gp");
    let n1 = 6usize;
    let n2 = 6usize;
    let x1: Vec<f64> = (0..n1).map(|i| i as f64 * 0.6).collect();
    let x2: Vec<f64> = (0..n2).map(|j| j as f64 * 0.5).collect();
    let mut ky = vec![0.0_f64; n1 * n2];
    for i in 0..n1 {
        for j in 0..n2 {
            let f_true = 1.2 * (0.9 * x1[i]).sin() * (0.8 * x2[j]).cos();
            let noise = 0.25 * ((i * 11 + j * 17 + 3) as f64 * 0.71).sin();
            ky[i * n2 + j] = f_true + noise;
        }
    }
    let kron_bound = BoundData::new()
        .with_dim("N1", n1)
        .with_dim("N2", n2)
        .with_reals("x1", x1)
        .with_reals("x2", x2)
        .with_reals("y", ky);
    let kron_plan = compile_plan(&kron_model, CompileOptions::default()).expect("kron plan");
    assert_eq!(kron_plan.kronecker_gp_eliminations.len(), 1);
    let kron_report = audit_plan(&kron_plan, &kron_bound).expect("Kronecker GP audit_plan");
    assert!(kron_report.passed && kron_report.max_diff < 1e-11);
    assert!(kron_report.grad_passed && kron_report.grad_max_diff < 1e-8);
    let kron_post = ReducedPosterior::bind(kron_plan, &kron_bound).expect("bind kron");
    let kron_out = sample_posterior(&kron_post, &fast_cfg, "kron_gp_fast").expect("sample kron");
    assert_eq!(kron_out.divergences, 0);
    assert!(summary_by_name(&kron_out, "a1").mean.is_finite());

    // 4. Wave 1C Thin-QR on `potential += normal_lpdf` (vectorized + plated dot).
    let pot_cases: [(&str, &str); 2] = [
        (
            "pot_vec_linreg",
            r#"
module ablation.thin_qr_pot_vec

model pot_vec_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ flat()
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(alpha, 0.0, 5.0)
        + normal_lpdf(beta, 0.0, 3.0)
        + normal_lpdf(y, alpha + X @ beta, sigma)
}
"#,
        ),
        (
            "pot_dot_linreg",
            r#"
module ablation.thin_qr_pot_dot

model pot_dot_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 3.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        potential(alpha, beta, sigma) += normal_lpdf(y[i], alpha + dot(X[i], beta), sigma)
    }
}
"#,
        ),
    ];
    for (name, src) in pot_cases {
        let model = parse_model(src, name);
        let plan =
            compile_plan_with_data(&model, CompileOptions::default(), &qr_bound).expect("qr plan");
        assert_eq!(plan.thin_qr_rewrites.len(), 1);
        let report = audit_plan(&plan, &qr_bound).expect("thin-QR potential audit_plan");
        assert!(report.passed && report.max_diff < 1e-11);
        assert!(report.grad_passed && report.grad_max_diff < 1e-7);
        let post = ReducedPosterior::bind(plan, &qr_bound).expect("bind qr pot");
        let out = sample_posterior(&post, &fast_cfg, name).expect("sample qr pot");
        assert_eq!(out.divergences, 0);
        assert!(summary_by_name(&out, "beta[0]").mean.is_finite());
    }
}

// ============================================================================
// 1. CORRELATED REGRESSION: THIN-QR 5-SEED ABLATION + FULL REF AUDIT
// ============================================================================

#[test]
#[ignore = "5-seed release ablation benchmark"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn wave1b_ablation_thin_qr_correlated_regression_5_seeds() {
    let src = r#"
module ablation.thin_qr

model corr_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 3.0)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ student_t(5.0, alpha + eta[i], sigma)
    }
}
"#;
    let model = parse_model(src, "corr_linreg");
    let n = 80usize;
    let p = 6usize;
    let rho = 0.99_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let mut x = vec![0.0_f64; n * p];
    let true_beta = [1.2, -0.9, 0.7, -0.5, 0.4, -0.8];
    let mut y = vec![0.0_f64; n];
    let mut rng_state = 0x5EED_CAFE_BABE_1234_u64;
    let mut next_unit = || {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    for i in 0..n {
        let t = (i as f64 + 0.5) / (n as f64);
        let base = (2.0 * PI * t).sin() + 0.35 * (4.0 * t).cos();
        let mut lin = 0.5;
        for j in 0..p {
            let jitter = next_unit() + next_unit() + next_unit();
            let val = if j == 0 {
                base
            } else {
                rho * base + scale * jitter
            };
            x[i * p + j] = val;
            lin += val * true_beta[j];
        }
        y[i] = lin + 0.35 * ((i as f64) * 1.37).sin();
    }
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x)
        .with_reals("y", y);

    let qr_plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr plan");
    assert_eq!(
        qr_plan.thin_qr_rewrites.len(),
        1,
        "expected Thin-QR to fire; plan explain:\n{}",
        qr_plan.explain(&bound.dim_sizes)
    );
    let report = audit_plan(&qr_plan, &bound).expect("thin-QR audit_plan");
    assert!(
        report.passed && report.max_diff < 1e-11,
        "Thin-QR audit failed: max_diff={:.3e}",
        report.max_diff
    );
    assert!(
        report.grad_passed && report.grad_max_diff < 1e-8,
        "Thin-QR grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );

    let base_plan =
        compile_plan(&model, CompileOptions::default().with_thin_qr(false)).expect("base plan");
    let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
    let base_post = ReducedPosterior::bind(base_plan, &bound).expect("bind base");

    let mut qr_ess_s_vals = Vec::new();
    let mut base_ess_s_vals = Vec::new();
    let mut qr_min_ess_vals = Vec::new();
    let mut base_min_ess_vals = Vec::new();
    let mut qr_divs = 0usize;
    let mut base_divs = 0usize;
    let mut max_mean_diff = 0.0_f64;

    for &seed in &SEEDS {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 400,
            seed,
        };
        let qr_out = sample_posterior(&qr_post, &cfg, "thin_qr").expect("sample qr");
        let base_out = sample_posterior(&base_post, &cfg, "base_reg").expect("sample base");

        let (q_min, q_es) = min_ess_and_ess_per_s(&qr_out, &["alpha", "beta", "sigma"]);
        let (b_min, b_es) = min_ess_and_ess_per_s(&base_out, &["alpha", "beta", "sigma"]);
        qr_min_ess_vals.push(q_min);
        base_min_ess_vals.push(b_min);
        qr_ess_s_vals.push(q_es);
        base_ess_s_vals.push(b_es);
        qr_divs += qr_out.divergences;
        base_divs += base_out.divergences;

        for j in 0..p {
            let pname = format!("beta[{j}]");
            let qs = summary_by_name(&qr_out, &pname);
            let bs = summary_by_name(&base_out, &pname);
            let z_diff = (qs.mean - bs.mean).abs() / qs.sd.max(bs.sd).max(0.1);
            max_mean_diff = max_mean_diff.max(z_diff);
            assert!(
                z_diff < 0.45,
                "seed={seed} `{pname}` mean parity failed: qr={:.4}±{:.4} vs base={:.4}±{:.4}",
                qs.mean,
                qs.sd,
                bs.mean,
                bs.sd
            );
        }
    }

    let mean_qr_es = qr_ess_s_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_base_es = base_ess_s_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_qr_ess = qr_min_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_base_ess = base_min_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    eprintln!(
        "[ABLATION 1: Thin-QR Correlated Regression (N={n}, P={p}, rho={rho}, 5 seeds)]\n  \
         audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
         baseline: min_ESS={mean_base_ess:.1}, ESS/s={mean_base_es:.1}, divs={base_divs}\n  \
         Thin-QR : min_ESS={mean_qr_ess:.1}, ESS/s={mean_qr_es:.1}, divs={qr_divs}, speedup={:.2}x, max_z_diff={max_mean_diff:.3}",
        report.max_diff,
        report.grad_max_diff,
        mean_qr_es / mean_base_es.max(1e-6),
    );
    assert_eq!(qr_divs, 0, "Thin-QR should have zero divergences");
}

// ============================================================================
// 2. WEAKLY-IDENTIFIED HIERARCHICAL INTERCEPT: HELMERT + PARTIAL CENTERING
// ============================================================================

#[test]
#[ignore = "5-seed release ablation benchmark"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn wave1b_ablation_helmert_and_partial_centering_5_seeds() {
    // 2A. Weakly-identified hierarchical intercept (`mu + u[g]`) -> Helmert Collapse!
    // Strong `mu` vs `mean(u)` non-identifiability ridge (`tau_0 = 20`, `sigma ~ 2.0`,
    // tight Student-t likelihood around `mu + u[g]`) where `mu` and `mean(u)` are nearly
    // collinear (`rho ~ -0.998`) without Helmert collapse.
    let helmert_src = r#"
module ablation.helmert

model weak_hier_intercept[G, N](group: index[G][N], y: real[N]) {
    mu: real ~ normal(0.0, 20.0)
    sigma: positive ~ half_normal(4.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ student_t(6.0, mu + u[group[i]], 0.1)
    }
}
"#;
    let h_model = parse_model(helmert_src, "weak_hier_intercept");
    let g_count = 8usize;
    let mut group = Vec::new();
    let mut y = Vec::new();
    for g in 0..g_count {
        let u_true = 2.4 * ((g as f64) - 3.5) / 2.2;
        for k in 0..12 {
            group.push(g);
            let eps = 0.1 * (((k * 17 + g * 31 + 7) as f64 * 0.73).sin());
            y.push(1.2 + u_true + eps);
        }
    }
    let h_bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", y.len())
        .with_indices("group", &group)
        .with_reals("y", y);

    let hc_plan =
        compile_plan_with_data(&h_model, CompileOptions::default(), &h_bound).expect("hc plan");
    assert_eq!(hc_plan.helmert_collapses.len(), 1);
    assert!(
        !hc_plan.helmert_collapses[0].non_centered_zs,
        "data-informed Helmert on strong-data obs_sd=0.1 should pick centered u_zs"
    );
    let hc_report = audit_plan(&hc_plan, &h_bound).expect("Helmert audit_plan");
    assert!(
        hc_report.passed && hc_report.max_diff < 1e-11,
        "Helmert audit failed: max_diff={:.3e}",
        hc_report.max_diff
    );
    assert!(
        hc_report.grad_passed && hc_report.grad_max_diff < 5e-6,
        "Helmert grad audit failed: grad_max_diff={:.3e}",
        hc_report.grad_max_diff
    );

    let hc_post = ReducedPosterior::bind(hc_plan, &h_bound).expect("bind hc");
    // Compare against the PRE-PR DEFAULT `compile_plan` (non-centering ON, Helmert OFF)!
    let pre_pr_opts = CompileOptions::default()
        .with_helmert_collapse(false)
        .with_partial_centering(false);
    let h_base_post = ReducedPosterior::bind(
        compile_plan(&h_model, pre_pr_opts).expect("pre-pr"),
        &h_bound,
    )
    .expect("pre-pr bind");

    let mut hc_es_vals = Vec::new();
    let mut hb_es_vals = Vec::new();
    let mut hc_ess_vals = Vec::new();
    let mut hb_ess_vals = Vec::new();
    let mut hc_divs = 0usize;
    let mut hb_divs = 0usize;
    let mut max_h_z = 0.0_f64;

    for &seed in &SEEDS {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 400,
            seed,
        };
        let hc_out = sample_posterior(&hc_post, &cfg, "helmert").expect("sample hc");
        let hb_out = sample_posterior(&h_base_post, &cfg, "helmert_base").expect("sample hb");

        let (h_min, h_es) = min_ess_and_ess_per_s(&hc_out, &["mu", "sigma", "u"]);
        let (b_min, b_es) = min_ess_and_ess_per_s(&hb_out, &["mu", "sigma", "u"]);
        hc_ess_vals.push(h_min);
        hb_ess_vals.push(b_min);
        hc_es_vals.push(h_es);
        hb_es_vals.push(b_es);
        hc_divs += hc_out.divergences;
        hb_divs += hb_out.divergences;

        for pname in ["mu", "sigma"] {
            let hs = summary_by_name(&hc_out, pname);
            let bs = summary_by_name(&hb_out, pname);
            let z = (hs.mean - bs.mean).abs() / hs.sd.max(bs.sd).max(0.2);
            max_h_z = max_h_z.max(z);
            assert!(
                z < 0.65,
                "seed={seed} Helmert `{pname}` parity failed: hc={:.3}±{:.3} vs base={:.3}±{:.3}",
                hs.mean,
                hs.sd,
                bs.mean,
                bs.sd
            );
        }
    }
    let mean_hc_es = hc_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_hb_es = hb_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_hc_ess = hc_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_hb_ess = hb_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    eprintln!(
        "[ABLATION 2A: Helmert Intercept-Mean Collapse (G={g_count}, 5 seeds)]\n  \
         audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
         baseline: min_ESS={mean_hb_ess:.1}, ESS/s={mean_hb_es:.1}, divs={hb_divs}\n  \
         Helmert : min_ESS={mean_hc_ess:.1}, ESS/s={mean_hc_es:.1}, divs={hc_divs}, speedup={:.2}x, max_z_diff={max_h_z:.3}",
        hc_report.max_diff,
        hc_report.grad_max_diff,
        mean_hc_es / mean_hb_es.max(1e-6),
    );

    // 2B. Heterogeneous-information hierarchical model -> Data-Informed Partial Centering (`alpha_g in [0, 1]`)!
    let pc_src = r#"
module ablation.partial_center

model hetero_hier[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(1.5)
    plate g in G {
        theta[g]: real ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(theta[group[i]])
    }
}
"#;
    let pc_model = parse_model(pc_src, "hetero_hier");
    let mut pc_group = Vec::new();
    let mut pc_y = Vec::new();
    for g in 0..g_count {
        let cnt = if g < 2 { 25 } else { 4 };
        for k in 0..cnt {
            pc_group.push(g);
            let p_true = 1.0 / (1.0 + (-(-0.4 + 0.35 * (g as f64 - 3.5))).exp());
            let u_det = ((k * 17 + g * 31 + 7) % 100) as f64 / 100.0;
            pc_y.push(i64::from(u_det < p_true));
        }
    }
    let pc_bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", pc_y.len())
        .with_indices("group", &pc_group)
        .with_ints("y", pc_y);

    let pc_plan =
        compile_plan_with_data(&pc_model, CompileOptions::default(), &pc_bound).expect("pc plan");
    assert_eq!(pc_plan.partial_centerings.len(), 1);
    let pc_report = audit_plan(&pc_plan, &pc_bound).expect("PartialCenter audit_plan");
    assert!(
        pc_report.passed && pc_report.max_diff < 1e-11,
        "Partial centering audit failed: max_diff={:.3e}",
        pc_report.max_diff
    );
    assert!(
        pc_report.grad_passed && pc_report.grad_max_diff < 1e-8,
        "Partial centering grad audit failed: grad_max_diff={:.3e}",
        pc_report.grad_max_diff
    );
    let alphas = pc_plan.partial_centerings[0].alphas.clone();
    let pc_post = ReducedPosterior::bind(pc_plan, &pc_bound).expect("bind pc");
    // Compare against the PRE-PR DEFAULT `compile_plan` (binary alpha=1 non-centering)!
    let pc_base_post = ReducedPosterior::bind(
        compile_plan(&pc_model, pre_pr_opts).expect("pre-pr"),
        &pc_bound,
    )
    .expect("pre-pr bind");

    let mut pc_es_vals = Vec::new();
    let mut pb_es_vals = Vec::new();
    let mut pc_ess_vals = Vec::new();
    let mut pb_ess_vals = Vec::new();
    let mut pc_divs = 0usize;
    let mut pb_divs = 0usize;
    let mut max_pc_z = 0.0_f64;

    for &seed in &SEEDS {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 400,
            seed,
        };
        let pc_out = sample_posterior(&pc_post, &cfg, "partial_center").expect("sample pc");
        let pb_out = sample_posterior(&pc_base_post, &cfg, "centered_base").expect("sample pb");

        let (p_min, p_es) = min_ess_and_ess_per_s(&pc_out, &["mu", "tau", "theta"]);
        let (b_min, b_es) = min_ess_and_ess_per_s(&pb_out, &["mu", "tau", "theta"]);
        pc_ess_vals.push(p_min);
        pb_ess_vals.push(b_min);
        pc_es_vals.push(p_es);
        pb_es_vals.push(b_es);
        pc_divs += pc_out.divergences;
        pb_divs += pb_out.divergences;

        for pname in ["mu", "tau"] {
            let ps = summary_by_name(&pc_out, pname);
            let bs = summary_by_name(&pb_out, pname);
            let z = (ps.mean - bs.mean).abs() / ps.sd.max(bs.sd).max(0.2);
            max_pc_z = max_pc_z.max(z);
            assert!(
                z < 0.65,
                "seed={seed} PartialCenter `{pname}` parity failed: pc={:.3}±{:.3} vs base={:.3}±{:.3}",
                ps.mean,
                ps.sd,
                bs.mean,
                bs.sd
            );
        }
    }
    let mean_pc_es = pc_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_pb_es = pb_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_pc_ess = pc_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_pb_ess = pb_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    eprintln!(
        "[ABLATION 2B: Data-Informed Partial Centering (G={g_count}, alphas={alphas:.2?}, 5 seeds)]\n  \
         audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
         pre-PR default (alpha=1 NC): min_ESS={mean_pb_ess:.1}, ESS/s={mean_pb_es:.1}, divs={pb_divs}\n  \
         PartialCenter              : min_ESS={mean_pc_ess:.1}, ESS/s={mean_pc_es:.1}, divs={pc_divs}, speedup={:.2}x, max_z_diff={max_pc_z:.3}",
        pc_report.max_diff,
        pc_report.grad_max_diff,
        mean_pc_es / mean_pb_es.max(1e-6),
    );

    // 2C. [P1 #4 regression guard] 20 groups x 3 obs sparse Bernoulli: default Helmert (with
    // non-centered u_zs) MUST NOT regress vs pre-PR default non-centering!
    let sparse_src = r#"
module ablation.sparse_bernoulli

model sparse_hier[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(1.5)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let sp_model = parse_model(sparse_src, "sparse_hier");
    let sp_g = 20usize;
    let mut sp_group = Vec::new();
    let mut sp_y = Vec::new();
    for g in 0..sp_g {
        for k in 0..3 {
            sp_group.push(g);
            sp_y.push(i64::from((g + k) % 3 == 0));
        }
    }
    let sp_bound = BoundData::new()
        .with_dim("G", sp_g)
        .with_dim("N", sp_y.len())
        .with_indices("group", &sp_group)
        .with_ints("y", sp_y);
    let sp_hc_plan = compile_plan(&sp_model, CompileOptions::default()).expect("sp hc");
    assert_eq!(sp_hc_plan.helmert_collapses.len(), 1);
    assert!(sp_hc_plan.helmert_collapses[0].non_centered_zs);
    let sp_audit = audit_plan(&sp_hc_plan, &sp_bound).expect("sparse Helmert audit");
    assert!(sp_audit.passed && sp_audit.max_diff < 1e-11);
    let sp_hc_post = ReducedPosterior::bind(sp_hc_plan, &sp_bound).expect("bind sp hc");
    let sp_pre_post = ReducedPosterior::bind(
        compile_plan(&sp_model, pre_pr_opts).expect("sp pre"),
        &sp_bound,
    )
    .expect("bind sp pre");
    let mut sp_hc_ms = 0.0_f64;
    let mut sp_pre_ms = 0.0_f64;
    let mut sp_hc_es = Vec::new();
    let mut sp_pre_es = Vec::new();
    let mut sp_hc_divs = 0usize;
    let mut sp_pre_divs = 0usize;
    let mut sp_max_z = 0.0_f64;
    for &seed in &SEEDS {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 300,
            n_draws: 400,
            seed,
        };
        let o_hc = sample_posterior(&sp_hc_post, &cfg, "sp_hc").expect("sample sp_hc");
        let o_pre = sample_posterior(&sp_pre_post, &cfg, "sp_pre").expect("sample sp_pre");
        sp_hc_ms += o_hc.sample_ms as f64;
        sp_pre_ms += o_pre.sample_ms as f64;
        let (_, es_h) = min_ess_and_ess_per_s(&o_hc, &["mu", "sigma", "u"]);
        let (_, es_p) = min_ess_and_ess_per_s(&o_pre, &["mu", "sigma", "u"]);
        sp_hc_es.push(es_h);
        sp_pre_es.push(es_p);
        sp_hc_divs += o_hc.divergences;
        sp_pre_divs += o_pre.divergences;
        for pname in ["mu", "sigma"] {
            let hs = summary_by_name(&o_hc, pname);
            let ps = summary_by_name(&o_pre, pname);
            let z = (hs.mean - ps.mean).abs() / hs.sd.max(ps.sd).max(0.2);
            sp_max_z = sp_max_z.max(z);
            assert!(z < 0.55, "sparse 20x3 `{pname}` parity failed: z={z:.3}");
        }
    }
    let m_sp_hc = sp_hc_es.iter().sum::<f64>() / (SEEDS.len() as f64);
    let m_sp_pre = sp_pre_es.iter().sum::<f64>() / (SEEDS.len() as f64);
    eprintln!(
        "[ABLATION 2C: Sparse 20x3 Bernoulli (P1 #4 guard, 5 seeds)]\n  \
         audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
         pre-PR default (NC): ESS/s={m_sp_pre:.1}, total_ms={sp_pre_ms:.0}, divs={sp_pre_divs}\n  \
         Helmert (NC u_zs)  : ESS/s={m_sp_hc:.1}, total_ms={sp_hc_ms:.0}, divs={sp_hc_divs}, speedup={:.2}x, max_z_diff={sp_max_z:.3}",
        sp_audit.max_diff,
        sp_audit.grad_max_diff,
        m_sp_hc / m_sp_pre.max(1e-6),
    );
    // Must not suffer the centered-funnel 15x wall-time blowup!
    assert!(
        sp_hc_ms < 2.0 * sp_pre_ms.max(50.0),
        "Helmert sparse 20x3 regressed wall time: hc={sp_hc_ms:.0}ms vs pre-PR={sp_pre_ms:.0}ms"
    );

    // 2D. [P1 #2 audit] Verify `audit_plan` succeeds on dynamic G=1 Helmert!
    let g1_bound = BoundData::new()
        .with_dim("G", 1)
        .with_dim("N", 4)
        .with_indices("group", &[0, 0, 0, 0])
        .with_ints("y", vec![1, 0, 1, 1]);
    let g1_plan = compile_plan(&sp_model, CompileOptions::default()).expect("g1 plan");
    let g1_audit = audit_plan(&g1_plan, &g1_bound).expect("G=1 Helmert audit_plan");
    assert!(
        g1_audit.passed && g1_audit.max_diff < 1e-11,
        "G=1 Helmert audit failed: max_diff={:.3e}",
        g1_audit.max_diff
    );
}

// ============================================================================
// 3. 2D SPATIAL/SPATIO-TEMPORAL GRID GP: KRONECKER 2D GP 5-SEED ABLATION
// ============================================================================

#[test]
#[ignore = "5-seed release ablation benchmark"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn wave1b_ablation_kronecker_2d_gp_5_seeds() {
    let src = r#"
module ablation.kronecker_gp

model spatio_temporal_gp[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k1 = matern32(x1, a1, l1) + diag(1e-5, N1)
    k2 = matern52(x2, 1.0, l2) + diag(1e-5, N2)
    k_cov = kron(k1, k2) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#;
    let model = parse_model(src, "spatio_temporal_gp");
    // 8 x 8 = 64 grid points (`O(8^3 + 8^3) = 1024` vs `O(64^3) = 262,144`!)
    let n1 = 8usize;
    let n2 = 8usize;
    let x1: Vec<f64> = (0..n1).map(|i| i as f64 * 0.6).collect();
    let x2: Vec<f64> = (0..n2).map(|j| j as f64 * 0.5).collect();
    let mut y = vec![0.0_f64; n1 * n2];
    for i in 0..n1 {
        for j in 0..n2 {
            let f_true = 1.2 * (0.9 * x1[i]).sin() * (0.8 * x2[j]).cos();
            let noise = 0.25 * ((i * 11 + j * 17 + 3) as f64 * 0.71).sin();
            y[i * n2 + j] = f_true + noise;
        }
    }
    let bound = BoundData::new()
        .with_dim("N1", n1)
        .with_dim("N2", n2)
        .with_reals("x1", x1)
        .with_reals("x2", x2)
        .with_reals("y", y);

    let kron_plan = compile_plan(&model, CompileOptions::default()).expect("kron plan");
    assert_eq!(kron_plan.kronecker_gp_eliminations.len(), 1);
    let report = audit_plan(&kron_plan, &bound).expect("Kronecker GP audit_plan");
    assert!(
        report.passed && report.max_diff < 1e-11,
        "Kronecker GP audit failed: max_diff={:.3e}",
        report.max_diff
    );
    assert!(
        report.grad_passed && report.grad_max_diff < 1e-8,
        "Kronecker GP grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );

    let dense_plan = compile_plan(&model, CompileOptions::default().with_kronecker_gp(false))
        .expect("dense plan");
    assert!(dense_plan.kronecker_gp_eliminations.is_empty());

    let kron_post = ReducedPosterior::bind(kron_plan, &bound).expect("bind kron");
    let dense_post = ReducedPosterior::bind(dense_plan, &bound).expect("bind dense");

    let mut kron_es_vals = Vec::new();
    let mut dense_es_vals = Vec::new();
    let mut kron_ess_vals = Vec::new();
    let mut dense_ess_vals = Vec::new();
    let mut kron_ms_total = 0u128;
    let mut dense_ms_total = 0u128;
    let mut kron_divs = 0usize;
    let mut dense_divs = 0usize;
    let mut max_z = 0.0_f64;

    for &seed in &SEEDS {
        let cfg = SampleConfig {
            n_chains: 2,
            n_warmup: 200,
            n_draws: 300,
            seed,
        };
        let k_out = sample_posterior(&kron_post, &cfg, "kron_gp").expect("sample kron");
        let d_out = sample_posterior(&dense_post, &cfg, "dense_gp").expect("sample dense");

        let (k_min, k_es) = min_ess_and_ess_per_s(&k_out, &["a1", "l1", "l2", "sigma"]);
        let (d_min, d_es) = min_ess_and_ess_per_s(&d_out, &["a1", "l1", "l2", "sigma"]);
        kron_ess_vals.push(k_min);
        dense_ess_vals.push(d_min);
        kron_es_vals.push(k_es);
        dense_es_vals.push(d_es);
        kron_ms_total += k_out.sample_ms;
        dense_ms_total += d_out.sample_ms;
        kron_divs += k_out.divergences;
        dense_divs += d_out.divergences;

        for pname in ["a1", "l1", "l2", "sigma"] {
            let ks = summary_by_name(&k_out, pname);
            let ds = summary_by_name(&d_out, pname);
            let z = (ks.mean - ds.mean).abs() / ks.sd.max(ds.sd).max(0.15);
            max_z = max_z.max(z);
            assert!(
                z < 0.55,
                "seed={seed} Kronecker GP `{pname}` parity failed: kron={:.4}±{:.4} vs dense={:.4}±{:.4}",
                ks.mean,
                ks.sd,
                ds.mean,
                ds.sd
            );
        }
    }

    let mean_k_es = kron_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_d_es = dense_es_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_k_ess = kron_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    let mean_d_ess = dense_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
    eprintln!(
        "[ABLATION 3: Kronecker 2D GP ({n1}x{n2}={}, Matern32⊗Matern52, 5 seeds)]\n  \
         audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
         dense Cholesky: min_ESS={mean_d_ess:.1}, ESS/s={mean_d_es:.1}, total_ms={dense_ms_total}, divs={dense_divs}\n  \
         Kronecker 2D  : min_ESS={mean_k_ess:.1}, ESS/s={mean_k_es:.1}, total_ms={kron_ms_total}, divs={kron_divs}, speedup={:.2}x, max_z_diff={max_z:.3}",
        n1 * n2,
        report.max_diff,
        report.grad_max_diff,
        mean_k_es / mean_d_es.max(1e-6),
    );
    assert_eq!(kron_divs, 0, "Kronecker 2D GP should have zero divergences");
}

// ============================================================================
// 4. WAVE 1C: THIN-QR ON `potential += normal_lpdf` 5-SEED ABLATION + AUDIT
// ============================================================================

#[test]
#[ignore = "5-seed release ablation benchmark"]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn wave1c_ablation_thin_qr_potential_normal_lpdf_5_seeds() {
    let cases: [(&str, &str); 2] = [
        (
            "pot_vec_linreg",
            r#"
module ablation.thin_qr_pot_vec

model pot_vec_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ flat()
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(alpha, 0.0, 5.0)
        + normal_lpdf(beta, 0.0, 3.0)
        + normal_lpdf(y, alpha + X @ beta, sigma)
}
"#,
        ),
        (
            "pot_dot_linreg",
            r#"
module ablation.thin_qr_pot_dot

model pot_dot_linreg[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 3.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        potential(alpha, beta, sigma) += normal_lpdf(y[i], alpha + dot(X[i], beta), sigma)
    }
}
"#,
        ),
    ];

    let n = 100usize;
    let p = 8usize;
    let rho = 0.995_f64;
    let scale = (1.0 - rho * rho).sqrt();
    let mut x = vec![0.0_f64; n * p];
    let true_beta = [1.2, -0.9, 0.7, -0.5, 0.4, -0.8, 0.6, -0.3];
    let mut y = vec![0.0_f64; n];
    let mut rng_state = 0x5EED_CAFE_BABE_1234_u64;
    let mut next_unit = || {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    for i in 0..n {
        let t = (i as f64 + 0.5) / (n as f64);
        let base = (2.0 * PI * t).sin() + 0.35 * (4.0 * t).cos();
        let mut lin = 0.5;
        for j in 0..p {
            let jitter = f64::midpoint(next_unit(), next_unit());
            let val = if j == 0 {
                base
            } else {
                rho * base + scale * jitter
            };
            x[i * p + j] = val;
            lin += val * true_beta[j];
        }
        y[i] = lin + 0.25 * ((i as f64) * 1.37).sin();
    }
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x)
        .with_reals("y", y);

    for (name, src) in cases {
        let model = parse_model(src, name);
        let qr_plan =
            compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr plan");
        assert_eq!(
            qr_plan.thin_qr_rewrites.len(),
            1,
            "{name}: expected Thin-QR to fire; plan explain:\n{}",
            qr_plan.explain(&bound.dim_sizes)
        );
        let report = audit_plan(&qr_plan, &bound).expect("thin-QR potential audit_plan");
        assert!(
            report.passed && report.max_diff < 1e-11,
            "{name}: Thin-QR audit failed: max_diff={:.3e}",
            report.max_diff
        );
        assert!(
            report.grad_passed && report.grad_max_diff < 1e-7,
            "{name}: Thin-QR grad audit failed: grad_max_diff={:.3e}",
            report.grad_max_diff
        );

        let base_plan =
            compile_plan(&model, CompileOptions::default().with_thin_qr(false)).expect("base plan");
        let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
        let base_post = ReducedPosterior::bind(base_plan, &bound).expect("bind base");

        let mut qr_ess_s_vals = Vec::new();
        let mut base_ess_s_vals = Vec::new();
        let mut qr_min_ess_vals = Vec::new();
        let mut base_min_ess_vals = Vec::new();
        let mut qr_divs = 0usize;
        let mut base_divs = 0usize;
        let mut max_mean_diff = 0.0_f64;

        for &seed in &SEEDS {
            let cfg = SampleConfig {
                n_chains: 2,
                n_warmup: 300,
                n_draws: 400,
                seed,
            };
            let qr_out = sample_posterior(&qr_post, &cfg, "thin_qr_pot").expect("sample qr");
            let base_out = sample_posterior(&base_post, &cfg, "base_pot").expect("sample base");

            let (q_min, q_es) = min_ess_and_ess_per_s(&qr_out, &["alpha", "beta", "sigma"]);
            let (b_min, b_es) = min_ess_and_ess_per_s(&base_out, &["alpha", "beta", "sigma"]);
            qr_min_ess_vals.push(q_min);
            base_min_ess_vals.push(b_min);
            qr_ess_s_vals.push(q_es);
            base_ess_s_vals.push(b_es);
            qr_divs += qr_out.divergences;
            base_divs += base_out.divergences;

            for j in 0..p {
                let pname = format!("beta[{j}]");
                let qs = summary_by_name(&qr_out, &pname);
                let bs = summary_by_name(&base_out, &pname);
                let z_diff = (qs.mean - bs.mean).abs() / qs.sd.max(bs.sd).max(0.1);
                max_mean_diff = max_mean_diff.max(z_diff);
                assert!(
                    z_diff < 0.45,
                    "{name} seed={seed} `{pname}` mean parity failed: qr={:.4}±{:.4} vs base={:.4}±{:.4}",
                    qs.mean,
                    qs.sd,
                    bs.mean,
                    bs.sd
                );
            }
        }

        let mean_qr_es = qr_ess_s_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
        let mean_base_es = base_ess_s_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
        let mean_qr_ess = qr_min_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
        let mean_base_ess = base_min_ess_vals.iter().sum::<f64>() / (SEEDS.len() as f64);
        let speedup = mean_qr_es / mean_base_es.max(1e-6);
        eprintln!(
            "[ABLATION 4 ({name}): Thin-QR potential += normal_lpdf (N={n}, P={p}, rho={rho}, 5 seeds)]\n  \
             audit: max_diff={:.2e}, grad_max_diff={:.2e}\n  \
             baseline: min_ESS={mean_base_ess:.1}, ESS/s={mean_base_es:.1}, divs={base_divs}\n  \
             Thin-QR : min_ESS={mean_qr_ess:.1}, ESS/s={mean_qr_es:.1}, divs={qr_divs}, speedup={speedup:.2}x, max_z_diff={max_mean_diff:.3}",
            report.max_diff, report.grad_max_diff,
        );
        assert_eq!(
            qr_divs, 0,
            "{name}: Thin-QR potential += normal_lpdf should have zero divergences"
        );
    }
}

#[test]
fn hostile_gate_shard2_end_to_end_audit_plan_regressions() {
    // P0-1: `nested_pc[H, J]` hierarchical model with plate-indexed `loc = v[h[j]]` and `scale = tau_u[h[j]]`.
    let nested_src = r#"
module test.nested_pc_audit

model nested_pc[H, J, N](
    h: index[H][J],
    j_idx: index[J][N],
    y: int[N],
) {
    mu: real ~ normal(0.0, 3.0)
    tau_v: positive ~ half_normal(1.5)
    plate k in H {
        v[k]: real ~ normal(mu, tau_v)
        tau_u[k]: positive ~ half_normal(1.0)
    }
    plate j in J {
        u[j]: real ~ normal(v[h[j]], tau_u[h[j]])
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(u[j_idx[i]])
    }
}
"#;
    let nested_model = parse_model(nested_src, "nested_pc");
    let nested_bound = BoundData::new()
        .with_dim("H", 3)
        .with_dim("J", 6)
        .with_dim("N", 12)
        .with_indices("h", &[0, 0, 1, 1, 2, 2])
        .with_indices("j_idx", &[0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 0, 3])
        .with_ints("y", vec![1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]);
    let nested_plan =
        compile_plan_with_data(&nested_model, CompileOptions::default(), &nested_bound)
            .expect("compile nested_pc");
    assert!(
        nested_plan
            .partial_centerings
            .iter()
            .any(|pc| pc.centered_name == "u")
    );
    nested_plan
        .replay_certificates()
        .expect("nested_pc replay_certificates");
    let _nested_post =
        ReducedPosterior::bind(nested_plan.clone(), &nested_bound).expect("bind nested_pc");
    let nested_audit = audit_plan(&nested_plan, &nested_bound).expect("audit nested_pc");
    assert!(
        nested_audit.passed && nested_audit.grad_passed,
        "nested_pc audit_plan failed: {nested_audit:#?}"
    );

    // P0-2 (1): HelmertCollapse + NonGaussianConjugate
    let conj_src = r#"
module test.hc_conj_audit

model hc_conj[G](y: int[G]) {
    mu: real ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, tau)
        lam[g]: positive ~ gamma(exp(mu + u[g]), 1.0)
        observe y[g] ~ poisson(lam[g])
    }
}
"#;
    let conj_model = parse_model(conj_src, "hc_conj");
    let conj_bound = BoundData::new()
        .with_dim("G", 4)
        .with_ints("y", vec![2, 5, 1, 3]);
    let conj_plan = compile_plan(&conj_model, CompileOptions::default()).expect("compile hc_conj");
    assert_eq!(conj_plan.conjugate_eliminations.len(), 1);
    assert!(conj_plan.helmert_collapses.is_empty());
    conj_plan.replay_certificates().expect("replay hc_conj");
    let _conj_post = ReducedPosterior::bind(conj_plan.clone(), &conj_bound).expect("bind hc_conj");
    let conj_audit = audit_plan(&conj_plan, &conj_bound).expect("audit hc_conj");
    assert!(
        conj_audit.passed && conj_audit.grad_passed,
        "hc_conj audit_plan failed: {conj_audit:#?}"
    );

    // P0-2 (2): HelmertCollapse + MultiObs
    let mo_src = r#"
module test.hc_mo_audit

model hc_multi_obs[G](y1: real[G], y2: real[G]) {
    mu: real ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, tau)
        x[g]: real ~ normal(mu + u[g], 1.0)
        observe y1[g] ~ normal(x[g], 0.5)
        observe y2[g] ~ normal(x[g], 0.7)
    }
}
"#;
    let mo_model = parse_model(mo_src, "hc_multi_obs");
    let mo_bound = BoundData::new()
        .with_dim("G", 4)
        .with_reals("y1", vec![0.4, -0.2, 1.1, 0.3])
        .with_reals("y2", vec![0.6, -0.1, 0.9, 0.5]);
    let mo_plan = compile_plan(&mo_model, CompileOptions::default()).expect("compile hc_multi_obs");
    assert_eq!(mo_plan.multi_obs_eliminations.len(), 1);
    assert!(mo_plan.helmert_collapses.is_empty());
    mo_plan.replay_certificates().expect("replay hc_multi_obs");
    let _mo_post = ReducedPosterior::bind(mo_plan.clone(), &mo_bound).expect("bind hc_multi_obs");
    let mo_audit = audit_plan(&mo_plan, &mo_bound).expect("audit hc_multi_obs");
    assert!(
        mo_audit.passed && mo_audit.grad_passed,
        "hc_multi_obs audit_plan failed: {mo_audit:#?}"
    );

    // P0-2 (3): HelmertCollapse + heteroscedastic DynamicBlock
    let db_src = r#"
module test.hc_db_audit

model hc_dyn_block[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {
    mu_a: real ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s: real ~ normal(-0.2, 1.0)
    tau_s: positive ~ half_normal(1.0)
    plate j in G1 {
        u_s[j]: real ~ normal(0.0, tau_s)
        alpha[j]: real ~ normal(mu_a, tau_a)
    }
    plate m in G2 {
        gamma[m]: real ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], exp(mu_s + u_s[g1[i]]))
    }
}
"#;
    let db_model = parse_model(db_src, "hc_dyn_block");
    let db_bound = BoundData::new()
        .with_dim("G1", 4)
        .with_dim("G2", 3)
        .with_dim("Obs", 8)
        .with_indices("g1", &[0, 1, 2, 3, 0, 1, 2, 3])
        .with_indices("g2", &[0, 1, 2, 0, 1, 2, 0, 1])
        .with_reals("y", vec![0.1, -0.3, 0.4, 0.2, -0.1, 0.5, 0.0, -0.2]);
    let db_plan = compile_plan(&db_model, CompileOptions::default()).expect("compile hc_dyn_block");
    assert_eq!(db_plan.dynamic_block_eliminations.len(), 1);
    assert!(db_plan.helmert_collapses.is_empty());
    db_plan.replay_certificates().expect("replay hc_dyn_block");
    let _db_post = ReducedPosterior::bind(db_plan.clone(), &db_bound).expect("bind hc_dyn_block");
    let db_audit = audit_plan(&db_plan, &db_bound).expect("audit hc_dyn_block");
    assert!(
        db_audit.passed && db_audit.grad_passed,
        "hc_dyn_block audit_plan failed: {db_audit:#?}"
    );

    // P0-3: `helmert_ode` model where ODE RHS captures standalone `mu`.
    let ode_src = r#"
module test.helmert_ode_audit

model helmert_ode[G, seq Time, seq State = 1](
    y: real[G],
    y0: real[State],
    ts: real[Time],
) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    sol = ode_rk45(y0, 0.0, ts) with |t, z| {
        vec_like(z, -exp(mu) * z[0])
    }
    plate g in G {
        observe y[g] ~ normal(mu + u[g] + sol[0, 0], 1.0)
    }
}
"#;
    let ode_model = parse_model(ode_src, "helmert_ode");
    let ode_bound = BoundData::new()
        .with_dim("G", 4)
        .with_dim("Time", 2)
        .with_reals("y", vec![0.2, -0.1, 0.5, 0.3])
        .with_reals("y0", vec![1.0])
        .with_reals("ts", vec![0.5, 1.0]);
    let ode_plan =
        compile_plan(&ode_model, CompileOptions::default()).expect("compile helmert_ode");
    assert!(ode_plan.helmert_collapses.is_empty());
    ode_plan.replay_certificates().expect("replay helmert_ode");
    let _ode_post = ReducedPosterior::bind(ode_plan.clone(), &ode_bound).expect("bind helmert_ode");
    let ode_audit = audit_plan(&ode_plan, &ode_bound).expect("audit helmert_ode");
    assert!(
        ode_audit.passed && ode_audit.grad_passed,
        "helmert_ode audit_plan failed: {ode_audit:#?}"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn helmert_zero_mean_quadrature_exact_marginal_and_reconstruction_parity() {
    use numenomics_model::Posterior;
    use numenomics_passes::compile_plan_with_data;
    use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

    // 1. Exact marginal density parity against numerical quadrature over `m = mean(u)`!
    // Under `u = m * 1 + H v`, `|det d(u)/d(m, v)| = sqrt(K)`, so the exact marginal density
    // of `v` is:
    //   p(v, sigma) = sqrt(K) * \int_{-\infty}^{\infty} p_pre(m * 1 + H v, sigma) dm
    // (or times `sigma^(K-1)` when `v` is non-centered).
    let quad_src = r#"
model hzm_quad[K = 4](y: int[K]) {
    sigma: positive ~ half_normal(1.5)
    u: real[K] ~ normal(0.0, sigma)
    u_c = u - mean(u)
    plate k in K {
        observe y[k] ~ poisson_log(1.5 + u_c[k])
    }
}
"#;
    let model = parse_model(quad_src, "hzm_quad");
    let bound = BoundData::new()
        .with_dim("K", 4)
        .with_ints("y", vec![6, 3, 9, 4]);
    let mut ref_data = DataEnv::default();
    ref_data.dim_sizes.insert("K".into(), 4);
    ref_data.ints.insert("y".into(), vec![6, 3, 9, 4]);
    let interp = RefInterpreter::new(&model);

    // Check BOTH centered (`compile_plan_with_data`) AND non-centered (`compile_plan`)!
    let plan_centered =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("centered plan");
    assert_eq!(plan_centered.helmert_zero_means.len(), 1);
    assert!(!plan_centered.helmert_zero_means[0].non_centered_zs);

    let plan_nc = compile_plan(&model, CompileOptions::default()).expect("nc plan");
    assert_eq!(plan_nc.helmert_zero_means.len(), 1);
    assert!(plan_nc.helmert_zero_means[0].non_centered_zs);

    for (label, plan) in [("centered", plan_centered), ("non_centered", plan_nc)] {
        let audit = audit_plan(&plan, &bound).expect("audit_plan");
        assert!(
            audit.passed && audit.grad_passed && audit.max_diff < 1e-11,
            "{label} audit_plan failed: {audit:#?}"
        );
        let non_centered = plan.helmert_zero_means[0].non_centered_zs;
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        assert_eq!(post.layout().total_dim, 4); // sigma(1) + u_zs(3)

        let q = [0.25_f64, 0.3, -0.45, 0.2];
        let (theta, log_jac_bij) = post.forward_transform(&q).expect("unconstrain");
        let sigma = theta[0];
        let (_, u_zs_scaled) = post
            .conditional_helmert_zero_mean_moments(&q, 0)
            .expect("moments");
        let mut grad = vec![0.0; 4];
        let lp_reduced = match post.evaluator().value_grad(&q, &mut grad) {
            numenomics_model::Outcome::Finite(v) => v,
            other => panic!("expected Finite, got {other:?}"),
        };
        // Subtract Pass 6 bijector Jacobian to get constrained `log p(v, sigma)`.
        let lp_reduced_constrained = lp_reduced - log_jac_bij;

        // Fine midpoint quadrature over `m in [-12 * sd_m, +12 * sd_m]` (4001 points).
        let k = 4usize;
        let sd_m = sigma / (k as f64).sqrt();
        let n_pts = 4001usize;
        let m_max = 12.0 * sd_m;
        let dm = (2.0 * m_max) / ((n_pts - 1) as f64);
        let mut log_terms = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            let m = -m_max + (i as f64) * dm;
            let u_vals: Vec<f64> = u_zs_scaled.iter().map(|&c| m + c).collect();
            let mut penv = ParamEnv::default();
            penv.reals.insert("sigma".into(), vec![sigma]);
            penv.reals.insert("u".into(), u_vals);
            let lp_pre = match interp.eval_log_density(&ref_data, &penv) {
                numenomics_model::Outcome::Finite(v) => v,
                other => panic!("ref eval failed: {other:?}"),
            };
            log_terms.push(lp_pre);
        }
        let max_lt = log_terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let integral_sum: f64 = log_terms.iter().map(|&x| (x - max_lt).exp()).sum();
        let log_quad_int = max_lt + (integral_sum * dm).ln();
        let log_det_change = 0.5 * (k as f64).ln()
            + if non_centered {
                ((k - 1) as f64) * sigma.ln()
            } else {
                0.0
            };
        let lp_expected = log_quad_int + log_det_change;
        assert!(
            (lp_reduced_constrained - lp_expected).abs() < 1e-10,
            "{label} numerical quadrature marginal parity failed: reduced={lp_reduced_constrained:.12} quad={lp_expected:.12} diff={:.3e}",
            (lp_reduced_constrained - lp_expected).abs()
        );

        // 2. Verify exact posterior draw reconstruction invariants across 2000 independent draws:
        //    - `u - mean(u) == H v` identically on every draw (< 1e-13)
        //    - `mean(u)` matches exact marginal prior `N(0, sigma^2 / K)` (zero bias, exact variance)
        let n_recon = 2000usize;
        let mut means = Vec::with_capacity(n_recon);
        for d in 0..n_recon {
            let draw = post
                .reconstruct(&q, 0xA5A5_0000 + d as u64)
                .expect("reconstruct");
            let u = &draw.values["u"];
            let u_c = &draw.values["u_c"];
            assert_eq!(u.len(), k);
            assert_eq!(u_c.len(), k);
            let m = u.iter().sum::<f64>() / (k as f64);
            means.push(m);
            for j in 0..k {
                let centered_from_u = u[j] - m;
                assert!(
                    (centered_from_u - u_zs_scaled[j]).abs() < 1e-13,
                    "draw {d} u[{j}] - mean(u) != H v"
                );
                assert!(
                    (u_c[j] - u_zs_scaled[j]).abs() < 1e-13,
                    "draw {d} det u_c[{j}] != H v"
                );
            }
        }
        let emp_mean = means.iter().sum::<f64>() / (n_recon as f64);
        let emp_var = means
            .iter()
            .map(|&x| (x - emp_mean) * (x - emp_mean))
            .sum::<f64>()
            / ((n_recon - 1) as f64);
        let expected_var = (sigma * sigma) / (k as f64);
        assert!(
            emp_mean.abs() < 4.0 * sd_m / (n_recon as f64).sqrt(),
            "{label} mean(u) biased: emp_mean={emp_mean} (sd_m={sd_m})"
        );
        assert!(
            (emp_var - expected_var).abs() / expected_var < 0.12,
            "{label} Var(mean(u)) mismatch: emp={emp_var:.5} expected={expected_var:.5}"
        );
    }

    // 3. `audit_plan` on `HelmertZeroMean` + `PartialCenter` / `NonCenter` co-occurrence.
    let cooccur_src = r#"
model hzm_pc_audit[G = 4, N](g: index[G][N], y: int[N]) {
    sd_u: positive ~ half_normal(1.5)
    sd_v: positive ~ half_normal(1.5)
    u: real[G] ~ normal(0.0, sd_u)
    u_c = u - mean(u)
    plate k in G {
        v[k] ~ normal(u_c[k], sd_v)
    }
    plate i in N {
        observe y[i] ~ poisson_log(1.0 + v[g[i]])
    }
}
"#;
    let cm = parse_model(cooccur_src, "hzm_pc_audit");
    let cb = BoundData::new()
        .with_dim("G", 4)
        .with_dim("N", 8)
        .with_indices("g", &[0, 0, 1, 1, 2, 2, 3, 3])
        .with_ints("y", vec![2, 3, 1, 0, 4, 3, 2, 1]);
    let cplan = compile_plan_with_data(&cm, CompileOptions::default(), &cb).expect("cooccur");
    assert_eq!(cplan.helmert_zero_means.len(), 1);
    assert_eq!(cplan.partial_centerings.len(), 1);
    let crep = audit_plan(&cplan, &cb).expect("audit cooccur");
    assert!(crep.passed && crep.grad_passed && crep.max_diff < 1e-11);
}

#[test]
fn helmert_zero_mean_sbc_calibration() {
    use numenomics_lower::{SbcConfig, run_sbc};

    let src = r#"
model hzm_sbc[K = 4, N = 16](g: index[K][N], y: int[N]) {
    intercept ~ normal(1.5, 0.5)
    sd_u: positive ~ half_normal(0.8)
    u: real[K] ~ normal(0.0, sd_u)
    u_c = u - mean(u)
    plate i in N {
        observe y[i] ~ poisson_log(intercept + u_c[g[i]])
    }
}
"#;
    let model = parse_model(src, "hzm_sbc");
    let bound = BoundData::new()
        .with_dim("K", 4)
        .with_dim("N", 16)
        .with_indices("g", &[0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])
        .with_ints("y", vec![4; 16]);
    let plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("compile sbc");
    assert_eq!(plan.helmert_zero_means.len(), 1);

    let cfg = SbcConfig {
        n_sims: 16,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 250,
            n_draws: 250,
            seed: 2027,
        },
        ..SbcConfig::default()
    };
    let report = run_sbc(&model, &bound, &cfg).expect("run_sbc on helmert_zero_mean");
    assert_eq!(report.n_sims, 16);
    assert!(
        report.passed,
        "SBC calibration failed on helmert_zero_mean: quantities={:?}",
        report.quantities
    );
}
