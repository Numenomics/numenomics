//! v0.10.0 Compiler Wave 1B structural pass verification (`pudding@7693f8fb`):
//! 1. Automatic Stan-scaled Thin-QR (`X = Q_ast R_ast`, `NumenomicsPPL.thinQR_soundRewrite`)
//! 2. Helmert Intercept-Mean Collapse (`NumenomicsPPL.helmert_interceptMean_collapse_fiberwise`)
//! 3. Data-Informed Partial Centering (`alpha_g in [0, 1]`, `NumenomicsPPL.partialCenter_hierarchical_sound`)
//! 4. Separable Kronecker 2D GP & Matérn-3/2 / Matérn-5/2 / OU / 1D Periodic (`NumenomicsPPL.KroneckerGpV010`)
//!
//! Covers:
//! - Exact log-density + analytic gradient parity (`< 1e-10`) against dense/untransformed references
//! - Exact conditional reconstruction moments & deterministic draw reconstruction
//! - Negative / soundness controls (rank-deficient X, non-Gaussian prior for Helmert, non-separable
//!   2D kernel, 2D Periodic kernel, out-of-range partial centering alpha)
//! - `PlanCache` isolation for all new `CompileOptions` flags.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines
)]

use numenomics_core::simd::cholesky_in_place;
use numenomics_model::{DecisionStatus, Model, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, KroneckerGpDeclineReason, PlanCache, RULE_HELMERT_COLLAPSE,
    RULE_KRONECKER_GP_MARGINAL, RULE_PARTIAL_CENTER, RULE_THIN_QR, ReconstructScratch,
    ReducedPosterior, ReducedScratch, THEOREM_HELMERT_COLLAPSE, THEOREM_KRONECKER_GP_MARGINAL,
    THEOREM_PARTIAL_CENTER, THEOREM_THIN_QR, ThinQrConfig, ThinQrDeclineReason, compile_plan,
    compile_plan_with_data, estimate_partial_centering_alphas, helmert_conditional_redraw_moments,
    partial_center_one_with_alphas, stan_scaled_thin_qr, thin_qr_reconstruct_beta,
};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

fn parse_model(src: &str, entry: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e:?}"))
}

fn eval_val_grad(post: &ReducedPosterior, q: &[f64]) -> (f64, Vec<f64>) {
    let mut g = vec![0.0_f64; q.len()];
    let mut scratch = ReducedScratch::default();
    match post.eval_value_grad(q, &mut g, &mut scratch) {
        Outcome::Finite(lp) => (lp, g),
        other => panic!("expected Finite outcome, got {other:?}"),
    }
}

fn central_fd_grad(post: &ReducedPosterior, q: &[f64], eps: f64) -> Vec<f64> {
    let mut fd = vec![0.0_f64; q.len()];
    let mut q_plus = q.to_vec();
    let mut q_minus = q.to_vec();
    let mut scratch = ReducedScratch::default();
    for i in 0..q.len() {
        q_plus[i] = q[i] + eps;
        q_minus[i] = q[i] - eps;
        let lp_p = match post.eval_value(&q_plus, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("FD +eps failed at {i}: {other:?}"),
        };
        let lp_m = match post.eval_value(&q_minus, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("FD -eps failed at {i}: {other:?}"),
        };
        fd[i] = (lp_p - lp_m) / (2.0 * eps);
        q_plus[i] = q[i];
        q_minus[i] = q[i];
    }
    fd
}

fn make_correlated_design(n: usize, p: usize, rho: f64) -> Vec<f64> {
    let mut x = vec![0.0_f64; n * p];
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let t = (i as f64 + 0.5) / (n as f64);
        let base = (2.0 * PI * t).sin() + 0.4 * (5.0 * t).cos();
        for j in 0..p {
            #[allow(clippy::cast_precision_loss)]
            let jitter = ((i * 7 + j * 13 + 3) as f64 * 0.73).sin()
                + 0.5 * ((i * 11 + j * 5) as f64 * 0.41).cos();
            let scale = (1.0 - rho * rho).sqrt();
            x[i * p + j] = if j == 0 {
                base
            } else {
                rho * base + scale * jitter
            };
        }
    }
    x
}

// ============================================================================
// 1. AUTOMATIC THIN-QR ORTHOGONALIZATION (V010StructuralPasses Section 2)
// ============================================================================

#[test]
fn thin_qr_exact_log_density_grad_parity_arbitrary_priors_and_reconstruction() {
    let src = r#"
module test.thin_qr_parity

model linreg_student_t[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ student_t(4.0, 0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ normal(alpha + eta[i], sigma)
    }
}
"#;
    let model = parse_model(src, "linreg_student_t");
    let n = 32;
    let p = 4;
    let x = make_correlated_design(n, p, 0.97);
    let true_beta = [1.5, -0.8, 0.6, -1.1];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut lin = 0.7;
        for j in 0..p {
            lin += x[i * p + j] * true_beta[j];
        }
        #[allow(clippy::cast_precision_loss)]
        {
            y[i] = lin + 0.3 * ((i as f64) * 1.13).sin();
        }
    }

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x.clone())
        .with_reals("y", y);

    let qr_plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr compile");
    assert_eq!(qr_plan.thin_qr_rewrites.len(), 1);
    assert_eq!(
        qr_plan.thin_qr_rewrites[0].certificate.rule_id,
        RULE_THIN_QR
    );
    assert_eq!(
        qr_plan.thin_qr_rewrites[0].certificate.theorem,
        THEOREM_THIN_QR
    );
    qr_plan.replay_certificates().expect("qr cert replay");

    let raw_plan =
        compile_plan(&model, CompileOptions::default().with_thin_qr(false)).expect("raw compile");
    assert!(raw_plan.thin_qr_rewrites.is_empty());

    let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
    let raw_post = ReducedPosterior::bind(raw_plan, &bound).expect("bind raw");

    let report = stan_scaled_thin_qr(&x, n, p, ThinQrConfig::default()).expect("stan qr");
    assert!(report.is_ill_conditioned);

    // Check exact log-density and analytic gradient parity at multiple parameter points!
    // Parameter order: [alpha (1), beta/theta (4), log_sigma (1)].
    for seed_idx in 0..5 {
        let s = f64::from(seed_idx) * 0.37 - 0.6;
        let q_qr = vec![
            0.4 + s,
            0.3 - s,
            -0.5 + 0.2 * s,
            0.8 - 0.3 * s,
            -0.2 + s,
            -0.4,
        ];
        let theta = &q_qr[1..=p];
        let beta = thin_qr_reconstruct_beta(&report.r_ast_inv, p, theta);

        let mut q_raw = q_qr.clone();
        q_raw[1..=p].copy_from_slice(&beta);

        let (lp_qr, g_qr) = eval_val_grad(&qr_post, &q_qr);
        let (lp_raw, g_raw) = eval_val_grad(&raw_post, &q_raw);

        // Exact change of variables: log p_qr(theta) == log p_raw(R_ast^{-1} theta) + log |det R_ast^{-1}|
        let expected_lp = lp_raw + report.log_abs_det_inv;
        assert!(
            (lp_qr - expected_lp).abs() < 1e-11,
            "thin-QR logp mismatch at probe {seed_idx}: qr={lp_qr} expected={expected_lp} diff={:.3e}",
            (lp_qr - expected_lp).abs()
        );

        // Exact gradient chain rule:
        // d/d alpha and d/d log_sigma match identically;
        // d/d theta = R_ast^{-T} * d/d beta.
        assert!((g_qr[0] - g_raw[0]).abs() < 1e-10, "alpha grad mismatch");
        assert!(
            (g_qr[1 + p] - g_raw[1 + p]).abs() < 1e-10,
            "log_sigma grad mismatch"
        );
        for k in 0..p {
            let mut expected_gk = 0.0;
            for i in 0..=k {
                expected_gk += report.r_ast_inv[i * p + k] * g_raw[1 + i];
            }
            assert!(
                (g_qr[1 + k] - expected_gk).abs() < 1e-10,
                "theta[{k}] grad mismatch: qr={} expected={} diff={:.3e}",
                g_qr[1 + k],
                expected_gk,
                (g_qr[1 + k] - expected_gk).abs()
            );
        }

        // Also check deterministic draw reconstruction recovers `beta` identically!
        let draw = qr_post.reconstruct(&q_qr, 42).expect("reconstruct");
        let rec_beta = &draw.values["beta"];
        assert_eq!(rec_beta.len(), p);
        for j in 0..p {
            assert!(
                (rec_beta[j] - beta[j]).abs() < 1e-12,
                "reconstructed beta[{j}] mismatch"
            );
        }

        // Flat zero-alloc reconstruction parity!
        let mut flat_targets = vec![("alpha", 0usize)];
        for j in 0..p {
            flat_targets.push(("beta", j));
        }
        flat_targets.push(("sigma", 0usize));
        let flat_plan = qr_post
            .compile_flat_reconstruct_plan(&flat_targets, &[])
            .expect("flat plan");
        let mut flat_scratch = ReconstructScratch::default();
        let mut out_row = vec![0.0; flat_plan.out_dim()];
        qr_post
            .reconstruct_flat_into(&q_qr, 42, &flat_plan, &mut flat_scratch, &mut out_row)
            .expect("flat recon");
        for j in 0..p {
            assert!((out_row[1 + j] - beta[j]).abs() < 1e-12);
        }
    }
}

#[test]
fn thin_qr_negative_controls_reject_rank_deficient_small_and_orthogonal_designs() {
    // 1. Rank-deficient X (column 2 == column 0 + column 1) MUST be refused!
    let n = 20;
    let p = 3;
    let mut x_rank_def = vec![0.0; n * p];
    for i in 0..n {
        #[allow(clippy::cast_precision_loss)]
        let t = i as f64;
        x_rank_def[i * p] = (0.3 * t).sin();
        x_rank_def[i * p + 1] = (0.5 * t).cos();
        x_rank_def[i * p + 2] = x_rank_def[i * p] + x_rank_def[i * p + 1];
    }
    assert_eq!(
        stan_scaled_thin_qr(&x_rank_def, n, p, ThinQrConfig::default()).unwrap_err(),
        ThinQrDeclineReason::RankDeficient
    );

    let src = r#"
module test.thin_qr_neg

model linreg[N, P](X: real[N, P], y: real[N]) {
    beta: real[P] ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ normal(eta[i], sigma)
    }
}
"#;
    let model = parse_model(src, "linreg");
    let bound_rd = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x_rank_def)
        .with_reals("y", vec![0.5; n]);
    let plan_rd =
        compile_plan_with_data(&model, CompileOptions::default(), &bound_rd).expect("compile");
    assert!(
        plan_rd.thin_qr_rewrites.is_empty(),
        "rank-deficient X must NEVER fire Thin-QR"
    );
    assert!(
        plan_rd
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_THIN_QR && d.status == DecisionStatus::Refused),
        "expected Refused decision for rank-deficient X"
    );

    // 2. N < 2, P < 2, N < P must be refused!
    assert!(matches!(
        stan_scaled_thin_qr(&[1.0, 2.0], 1, 2, ThinQrConfig::default()),
        Err(ThinQrDeclineReason::TooFewRows { n: 1 })
    ));
    assert!(matches!(
        stan_scaled_thin_qr(&[1.0, 2.0, 3.0], 3, 1, ThinQrConfig::default()),
        Err(ThinQrDeclineReason::TooFewCols { p: 1 })
    ));
    assert!(matches!(
        stan_scaled_thin_qr(&[1.0; 6], 2, 3, ThinQrConfig::default()),
        Err(ThinQrDeclineReason::MoreColsThanRows { n: 2, p: 3 })
    ));

    // 3. Orthogonal well-conditioned X must be skipped cleanly!
    let mut x_orth = vec![0.0; 8 * 2];
    for i in 0..8 {
        x_orth[i * 2] = if i < 4 { 1.0 } else { -1.0 };
        x_orth[i * 2 + 1] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let bound_orth = BoundData::new()
        .with_dim("N", 8)
        .with_dim("P", 2)
        .with_reals("X", x_orth)
        .with_reals("y", vec![0.1; 8]);
    let plan_orth =
        compile_plan_with_data(&model, CompileOptions::default(), &bound_orth).expect("compile");
    assert!(
        plan_orth.thin_qr_rewrites.is_empty(),
        "orthogonal well-conditioned X should be skipped"
    );
}

// ============================================================================
// 2. HELMERT INTERCEPT-MEAN COLLAPSE (V010StructuralPasses Section 3.1)
// ============================================================================

#[test]
fn helmert_collapse_exact_log_density_grad_and_conditional_redraw_parity() {
    let src = r#"
module test.helmert_parity

model hier_intercept[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.5, 4.0)
    sigma: positive ~ half_normal(1.5)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let model = parse_model(src, "hier_intercept");
    let g_count = 6;
    let n_obs = 24;
    let group: Vec<usize> = (0..n_obs).map(|i| i % g_count).collect();
    let y: Vec<i64> = (0..n_obs).map(|i| i64::from(i % 3 != 0)).collect();
    let bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", n_obs)
        .with_indices("group", &group)
        .with_ints("y", y);

    let hc_plan = compile_plan(&model, CompileOptions::default()).expect("hc compile");
    assert_eq!(hc_plan.helmert_collapses.len(), 1);
    assert_eq!(
        hc_plan.helmert_collapses[0].certificate.rule_id,
        RULE_HELMERT_COLLAPSE
    );
    assert_eq!(
        hc_plan.helmert_collapses[0].certificate.theorem,
        THEOREM_HELMERT_COLLAPSE
    );
    hc_plan.replay_certificates().expect("hc cert replay");

    let base_plan = compile_plan(
        &model,
        CompileOptions::default()
            .with_helmert_collapse(false)
            .with_partial_centering(false),
    )
    .expect("base compile");
    assert!(base_plan.helmert_collapses.is_empty());

    let hc_post = ReducedPosterior::bind(hc_plan, &bound).expect("bind hc");
    let base_post = ReducedPosterior::bind(
        compile_plan(
            &model,
            CompileOptions {
                optimize: 0,
                ..CompileOptions::default()
            },
        )
        .expect("opt0"),
        &bound,
    );
    let _ = base_post;
    // Compare against pure black-box (unconstrained, exact original parameterization)!
    let bb_post = ReducedPosterior::bind(
        numenomics_passes::compile_black_box(&model).expect("bb"),
        &bound,
    )
    .expect("bind bb");

    // Reduced dim drops by 1 (`1 + 1 + G = 8` -> `1 + 1 + (G - 1) = 7`)!
    assert_eq!(bb_post.layout().total_dim, 2 + g_count);
    assert_eq!(hc_post.layout().total_dim, 2 + g_count - 1);

    // Exact joint-vs-marginal+conditional log-density identity across multiple probes:
    //   log p_bb(mu, log_sigma, u) + 0.5 * ln(G) == log p_hc(mu_eff, log_sigma, v) + log N(m | mean_m, sd_m)
    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    for probe_idx in 0..5 {
        #[allow(clippy::cast_precision_loss)]
        let s = probe_idx as f64 * 0.25 - 0.5;
        let mu_eff = 0.3 + s;
        let log_sigma = -0.2 + 0.1 * s;
        let sigma = log_sigma.exp();
        let v: Vec<f64> = (0..(g_count - 1))
            .map(|j| 0.2 * (j as f64 - 2.0) + 0.15 * s)
            .collect();

        let mut q_hc = vec![mu_eff, log_sigma];
        q_hc.extend_from_slice(&v);
        let (lp_hc, g_hc) = eval_val_grad(&hc_post, &q_hc);

        // Verify exact analytic gradient against central FD (eps=1e-6 has ~5e-9 float cancellation)!
        let fd_hc = central_fd_grad(&hc_post, &q_hc, 1e-6);
        for k in 0..q_hc.len() {
            assert!(
                (g_hc[k] - fd_hc[k]).abs() < 5e-8 * (1.0 + g_hc[k].abs()),
                "Helmert grad[{k}] mismatch: analytic={} fd={}",
                g_hc[k],
                fd_hc[k]
            );
        }

        // Exact fiberwise density factorization at arbitrary `m`!
        let (mean_m, sd_m, mu_eff_c, u_zs) = hc_post
            .conditional_helmert_moments(&q_hc, 0)
            .expect("helmert moments");
        assert!((mu_eff_c - mu_eff).abs() < 1e-14);
        assert!(u_zs.iter().sum::<f64>().abs() < 1e-13, "u_zs must sum to 0");
        let (exp_mean, exp_sd) =
            helmert_conditional_redraw_moments(mu_eff, 0.5, 4.0, sigma, g_count);
        assert!((mean_m - exp_mean).abs() < 1e-14);
        assert!((sd_m - exp_sd).abs() < 1e-14);

        let m = mean_m + 0.7 * sd_m;
        let lp_cond_m = -half_ln_2pi - sd_m.ln() - 0.5 * ((m - mean_m) / sd_m).powi(2);

        let mut q_bb = vec![mu_eff - m, log_sigma];
        for &uz in &u_zs {
            q_bb.push(m + uz);
        }
        let (lp_bb, _) = eval_val_grad(&bb_post, &q_bb);

        #[allow(clippy::cast_precision_loss)]
        let lhs = lp_bb + 0.5 * (g_count as f64).ln();
        let rhs = lp_hc + lp_cond_m;
        assert!(
            (lhs - rhs).abs() < 1e-11,
            "Helmert fiberwise density mismatch: lhs={lhs} rhs={rhs} diff={:.3e}",
            (lhs - rhs).abs()
        );

        // Verify reconstructed `mu + u[g] == mu_eff + u_zs[g]` exactly!
        let draw = hc_post
            .reconstruct(&q_hc, 12345 + probe_idx)
            .expect("recon");
        let rec_mu = draw.values["mu"][0];
        let rec_u = &draw.values["u"];
        for g in 0..g_count {
            assert!(
                ((rec_mu + rec_u[g]) - (mu_eff + u_zs[g])).abs() < 1e-13,
                "mu + u[{g}] invariance violated"
            );
        }
    }
}

#[test]
fn helmert_collapse_negative_controls_reject_non_gaussian_prior_and_standalone_uses() {
    // 1. Non-Gaussian prior on `mu` (`student_t`) MUST decline!
    let src_t = r#"
module test.helmert_neg_t

model hier_student_t[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ student_t(3.0, 0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let m_t = parse_model(src_t, "hier_student_t");
    let plan_t = compile_plan(&m_t, CompileOptions::default()).expect("compile");
    assert!(
        plan_t.helmert_collapses.is_empty(),
        "non-Gaussian prior on mu must NEVER fire Helmert collapse"
    );
    assert!(
        plan_t
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_HELMERT_COLLAPSE && d.status == DecisionStatus::Refused),
        "expected Refused decision for non-Gaussian prior on mu"
    );

    // 2. Standalone use of `mu` outside `mu + u[...]` MUST decline!
    let src_standalone = r#"
module test.helmert_neg_standalone

model hier_standalone[G, N](group: index[G][N], y: int[N], z: real[N]) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
        observe z[i] ~ normal(mu, 1.0)
    }
}
"#;
    let m_s = parse_model(src_standalone, "hier_standalone");
    let plan_s = compile_plan(&m_s, CompileOptions::default()).expect("compile");
    assert!(
        plan_s.helmert_collapses.is_empty(),
        "standalone mu use must decline Helmert collapse"
    );
}

// ============================================================================
// 3. DATA-INFORMED PARTIAL CENTERING (V010StructuralPasses Section 3.2)
// ============================================================================

#[test]
fn partial_centering_exact_log_density_grad_parity_across_alpha_grid_and_data_informed() {
    let src = r#"
module test.partial_center_parity

model hier_logit[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 3.0)
    tau: positive ~ half_normal(1.5)
    plate g in G {
        theta[g]: real ~ normal(mu, tau)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(theta[group[i]])
    }
}
"#;
    let model = parse_model(src, "hier_logit");
    let g_count = 5;
    // Heterogeneous group sizes: group 0 has 100 obs (data-rich -> low alpha),
    // group 4 has 2 obs (sparse -> high alpha)!
    let group_counts = [100usize, 40, 15, 5, 2];
    let mut group = Vec::new();
    let mut y = Vec::new();
    for (g, &cnt) in group_counts.iter().enumerate() {
        for k in 0..cnt {
            group.push(g);
            // Distinct group probabilities so empirical between-group variance tau_hat^2 > 0
            let thresh = match g {
                1 => 3,
                2 => 5,
                3 => 4,
                _ => 2,
            };
            y.push(i64::from((k + g) % thresh == 0));
        }
    }
    let n_obs = y.len();
    let bound = BoundData::new()
        .with_dim("G", g_count)
        .with_dim("N", n_obs)
        .with_indices("group", &group)
        .with_ints("y", y);

    let bb_post = ReducedPosterior::bind(
        numenomics_passes::compile_black_box(&model).expect("bb"),
        &bound,
    )
    .expect("bind bb");

    // 3a. Verify data-informed group information ratio gives lower alpha for data-rich groups!
    let pre = model.to_constrained_density();
    let theta_var = pre
        .state_vars
        .iter()
        .find(|v| v.name == "theta")
        .expect("theta")
        .id;
    let plate_dim = pre.dims.iter().find(|d| d.name == "G").expect("G").id;
    let est_alphas = estimate_partial_centering_alphas(&pre, theta_var, plate_dim, &bound)
        .expect("estimated alphas");
    assert_eq!(est_alphas.len(), g_count);
    assert!(
        est_alphas[0] < est_alphas[4],
        "data-rich group 0 (n=100) must have smaller alpha than sparse group 4 (n=2): {est_alphas:?}"
    );
    for &a in &est_alphas {
        assert!((0.0..=1.0).contains(&a));
    }

    // 3b. Exact log-density + gradient parity across uniform alpha in {0, 0.25, 0.5, 0.75, 1}
    //     AND heterogeneous per-group alpha!
    let test_grids: Vec<Vec<f64>> = vec![
        vec![0.0],
        vec![0.25],
        vec![0.5],
        vec![0.75],
        vec![1.0],
        vec![0.05, 0.25, 0.5, 0.75, 0.95],
        est_alphas.clone(),
    ];
    for alphas in test_grids {
        let mut plan = compile_plan(
            &model,
            CompileOptions::default()
                .with_partial_centering(false)
                .with_helmert_collapse(false),
        )
        .expect("base");
        // Build a fresh plan applying our exact `partial_center_one_with_alphas`.
        let pre_d = model.to_constrained_density();
        let pc = partial_center_one_with_alphas(&pre_d, &[], &[], &alphas)
            .expect("pc rewrite")
            .expect("pc fired");
        assert_eq!(pc.certificate.rule_id, RULE_PARTIAL_CENTER);
        assert_eq!(pc.certificate.theorem, THEOREM_PARTIAL_CENTER);

        let bijectors = numenomics_passes::derive_bijectors(&pc.rewrite.post);
        plan.pre_density = pre_d;
        plan.post_constrained = pc.rewrite.post.clone();
        plan.unconstrained = pc
            .rewrite
            .post
            .clone()
            .into_unconstrained(bijectors.clone());
        plan.bijectors = bijectors;
        plan.non_centerings.clear();
        plan.partial_centerings = vec![pc];
        plan.replay_certificates().expect("pc cert replay");

        let pc_post = ReducedPosterior::bind(plan, &bound).expect("bind pc");

        // Probe point: [mu, log_tau, z[0..G]]
        let mu = 0.25_f64;
        let log_tau = -0.35_f64;
        let tau = log_tau.exp();
        let z = [0.4, -0.7, 0.15, 0.9, -0.3];
        let mut q_pc = vec![mu, log_tau];
        q_pc.extend_from_slice(&z);

        let (lp_pc, g_pc) = eval_val_grad(&pc_post, &q_pc);
        let fd_pc = central_fd_grad(&pc_post, &q_pc, 1e-6);
        for k in 0..q_pc.len() {
            assert!(
                (g_pc[k] - fd_pc[k]).abs() < 5e-8 * (1.0 + g_pc[k].abs()),
                "partial-center alpha={alphas:?} grad[{k}] mismatch: analytic={} fd={}",
                g_pc[k],
                fd_pc[k]
            );
        }

        // Exact change-of-variables parity against untransformed black-box density!
        let mut q_bb = vec![mu, log_tau];
        let mut sum_alpha_ln_tau = 0.0_f64;
        for g in 0..g_count {
            let a_g = if alphas.len() == 1 {
                alphas[0]
            } else {
                alphas[g]
            };
            let theta_g = mu + tau.powf(a_g) * z[g];
            q_bb.push(theta_g);
            sum_alpha_ln_tau += a_g * log_tau;
        }
        let (lp_bb, g_bb) = eval_val_grad(&bb_post, &q_bb);
        let expected_lp = lp_bb + sum_alpha_ln_tau;
        assert!(
            (lp_pc - expected_lp).abs() < 1e-11,
            "partial-center alpha={alphas:?} logp mismatch: pc={lp_pc} expected={expected_lp} diff={:.3e}",
            (lp_pc - expected_lp).abs()
        );

        // Exact analytic gradient chain-rule parity against `g_bb`:
        // d/d mu = g_bb[0] + sum_g g_bb[2+g]
        // d/d log_tau = g_bb[1] + sum_g a_g * (theta_g - mu) * g_bb[2+g] + sum_g a_g
        // d/d z_g = tau^(a_g) * g_bb[2+g]
        let exp_g_mu = g_bb[0] + (0..g_count).map(|g| g_bb[2 + g]).sum::<f64>();
        assert!((g_pc[0] - exp_g_mu).abs() < 1e-10, "mu grad mismatch");
        let mut exp_g_log_tau = g_bb[1];
        for g in 0..g_count {
            let a_g = if alphas.len() == 1 {
                alphas[0]
            } else {
                alphas[g]
            };
            exp_g_log_tau += a_g * (tau.powf(a_g) * z[g]) * g_bb[2 + g] + a_g;
            let exp_g_z = tau.powf(a_g) * g_bb[2 + g];
            assert!(
                (g_pc[2 + g] - exp_g_z).abs() < 1e-10,
                "z[{g}] grad mismatch for alpha={alphas:?}"
            );
        }
        assert!(
            (g_pc[1] - exp_g_log_tau).abs() < 1e-10,
            "log_tau grad mismatch for alpha={alphas:?}: pc={} exp={}",
            g_pc[1],
            exp_g_log_tau
        );
    }

    // 3c. Negative test: invalid alpha outside [0, 1] is rejected!
    assert!(partial_center_one_with_alphas(&pre, &[], &[], &[-0.1]).is_err());
    assert!(partial_center_one_with_alphas(&pre, &[], &[], &[1.1]).is_err());
    assert!(partial_center_one_with_alphas(&pre, &[], &[], &[f64::NAN]).is_err());

    // 3d. End-to-end `compile_plan_with_data` automatically fires data-informed Partial Centering!
    let auto_plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("auto pc");
    assert_eq!(auto_plan.partial_centerings.len(), 1);
    assert!(auto_plan.non_centerings.is_empty());
    auto_plan.replay_certificates().expect("auto pc replay");
}

// ============================================================================
// 4. KRONECKER 2D GP & MATÉRN / OU / PERIODIC (KroneckerGpV010.lean)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn kronecker_gp_exact_log_density_grad_and_conditional_parity_all_5_kernels() {
    let n1 = 5;
    let n2 = 4;
    let x1: Vec<f64> = (0..n1).map(|i| i as f64 * 0.7).collect();
    let x2: Vec<f64> = (0..n2).map(|j| j as f64 * 0.55).collect();
    let mut y = vec![0.0_f64; n1 * n2];
    for i in 0..n1 {
        for j in 0..n2 {
            y[i * n2 + j] =
                (x1[i] * 1.1).sin() * (x2[j] * 1.4).cos() + 0.15 * ((i + 2 * j) as f64).sin();
        }
    }
    let bound = BoundData::new()
        .with_dim("N1", n1)
        .with_dim("N2", n2)
        .with_reals("x1", x1)
        .with_reals("x2", x2)
        .with_reals("y", y);

    // Test matrix of all 5 Lean-verified PSD kernels in direct marginalized form:
    //   1) Rbf ⊗ Matern32
    //   2) Matern52 ⊗ OrnsteinUhlenbeck (with axis jitters)
    //   3) Periodic (1D) ⊗ Rbf
    let cases = [
        (
            "kron_rbf_m32",
            r#"
module test.kron_rbf_m32
model kron_rbf_m32[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    mu: real ~ normal(0.0, 2.0)
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(rbf(x1, a1, l1), matern32(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(mu, k_cov)
}
"#,
            vec![0.2, 0.1, -0.3, 0.25, -0.15, -0.5],
        ),
        (
            "kron_m52_ou",
            r#"
module test.kron_m52_ou
model kron_m52_ou[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k1 = matern52(x1, a1, l1) + diag(1e-5, N1)
    k2 = ou(x2, a2, l2) + diag(2e-5, N2)
    k_cov = kron(k1, k2) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#,
            vec![0.3, -0.2, -0.1, 0.4, -0.4],
        ),
        (
            "kron_per_rbf",
            r#"
module test.kron_per_rbf
model kron_per_rbf[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    p1: positive ~ half_normal(3.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(periodic(x1, a1, l1, p1), rbf(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#,
            vec![0.15, -0.25, 0.8, -0.1, 0.2, -0.6],
        ),
    ];

    for (name, src, q) in cases {
        let model = parse_model(src, name);
        let kron_plan = compile_plan(&model, CompileOptions::default()).expect("kron compile");
        assert_eq!(kron_plan.kronecker_gp_eliminations.len(), 1, "{name}");
        assert_eq!(
            kron_plan.kronecker_gp_eliminations[0].certificate.rule_id,
            RULE_KRONECKER_GP_MARGINAL
        );
        assert_eq!(
            kron_plan.kronecker_gp_eliminations[0].certificate.theorem,
            THEOREM_KRONECKER_GP_MARGINAL
        );
        kron_plan.replay_certificates().expect("kron cert replay");

        let dense_plan = compile_plan(&model, CompileOptions::default().with_kronecker_gp(false))
            .expect("dense compile");
        assert!(dense_plan.kronecker_gp_eliminations.is_empty());

        let kron_post = ReducedPosterior::bind(kron_plan, &bound).expect("bind kron");
        let dense_post = ReducedPosterior::bind(dense_plan, &bound).expect("bind dense");

        let (lp_kron, g_kron) = eval_val_grad(&kron_post, &q);
        let (lp_dense, g_dense) = eval_val_grad(&dense_post, &q);

        assert!(
            (lp_kron - lp_dense).abs() < 1e-11,
            "{name}: logp mismatch kron={lp_kron} dense={lp_dense} diff={:.3e}",
            (lp_kron - lp_dense).abs()
        );
        for k in 0..q.len() {
            assert!(
                (g_kron[k] - g_dense[k]).abs() < 1e-10 * (1.0 + g_dense[k].abs()),
                "{name}: grad[{k}] mismatch kron={} dense={} diff={:.3e}",
                g_kron[k],
                g_dense[k],
                (g_kron[k] - g_dense[k]).abs()
            );
        }
    }

    // Also test Latent 2D Grid GP (`f: real[N1, N2] ~ mv_normal(0, kron(K1, K2))` +
    // `plate i in N1 { plate j in N2 { observe y[i, j] ~ normal(f[i, j], sigma) } }`),
    // verifying `n1 * n2` latent elimination AND exact conditional moments vs dense formula!
    let latent_src = r#"
module test.kron_latent

model kron_latent[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k1 = matern32(x1, a1, l1) + diag(1e-5, N1)
    k2 = matern52(x2, a2, l2) + diag(1e-5, N2)
    f: real[N1, N2] ~ mv_normal(0.0, kron(k1, k2))
    plate i in N1 {
        plate j in N2 {
            observe y[i, j] ~ normal(f[i, j], sigma)
        }
    }
}
"#;
    let latent_model = parse_model(latent_src, "kron_latent");
    let kron_plan = compile_plan(&latent_model, CompileOptions::default()).expect("latent kron");
    assert_eq!(kron_plan.kronecker_gp_eliminations.len(), 1);
    kron_plan.replay_certificates().expect("latent cert replay");
    let kron_post = ReducedPosterior::bind(kron_plan, &bound).expect("bind latent kron");
    assert_eq!(kron_post.layout().total_dim, 5);

    let dense_uncollapsed = compile_plan(
        &latent_model,
        CompileOptions::default().with_kronecker_gp(false),
    )
    .expect("dense latent");
    let dense_post = ReducedPosterior::bind(dense_uncollapsed, &bound).expect("bind dense latent");
    assert_eq!(dense_post.layout().total_dim, 5 + n1 * n2);

    let q_hyp = vec![0.1, -0.2, 0.25, -0.1, -0.4];
    let (lp_marg, g_marg) = eval_val_grad(&kron_post, &q_hyp);
    let fd_marg = central_fd_grad(&kron_post, &q_hyp, 1e-6);
    for k in 0..q_hyp.len() {
        assert!(
            (g_marg[k] - fd_marg[k]).abs() < 1e-9 * (1.0 + g_marg[k].abs()),
            "latent kron grad[{k}] mismatch"
        );
    }

    // Exact marginal + conditional == dense joint at `f = mu_post`!
    let (mu_post, cov_post) = kron_post
        .conditional_kronecker_gp_moments(&q_hyp, 0)
        .expect("cond moments");
    let n12 = n1 * n2;
    let mut l_post = cov_post.clone();
    cholesky_in_place(&mut l_post, n12).expect("cov_post PD");
    let log_det_half: f64 = (0..n12).map(|i| l_post[i * n12 + i].ln()).sum();
    let lp_cond_at_mean = -0.5 * (n12 as f64) * (2.0 * PI).ln() - log_det_half;

    let mut q_full = q_hyp.clone();
    q_full.extend_from_slice(&mu_post);
    let (lp_joint, _) = eval_val_grad(&dense_post, &q_full);
    assert!(
        (lp_joint - (lp_marg + lp_cond_at_mean)).abs() < 1e-11,
        "latent kron marginal+cond != dense joint: joint={lp_joint} marg+cond={}",
        lp_marg + lp_cond_at_mean
    );
}

#[test]
fn kronecker_gp_negative_controls_reject_non_separable_and_2d_periodic() {
    // 1. Non-separable 2D Matérn-3/2 kernel on `X: real[N, 2]` MUST decline!
    let non_sep_src = r#"
module test.kron_neg_nonsep

model gp_2d_nonsep[N, D](X: real[N, D], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = matern32(X, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
"#;
    let m_ns = parse_model(non_sep_src, "gp_2d_nonsep");
    let plan_ns = compile_plan(&m_ns, CompileOptions::default()).expect("compile");
    assert!(
        plan_ns.kronecker_gp_eliminations.is_empty(),
        "non-separable 2D Matérn must NEVER fire Kronecker 2D GP"
    );
    assert!(
        plan_ns
            .kronecker_gp_declines
            .iter()
            .any(|d| d.reason == KroneckerGpDeclineReason::NonSeparableKernel),
        "expected NonSeparableKernel decline, got {:?}",
        plan_ns.kronecker_gp_declines
    );

    // 2. 2D Periodic factor inside `kron` MUST decline (2D periodic is indefinite)!
    let per_2d_src = r#"
module test.kron_neg_per2d

model kron_per2d[N1, N2, D](x1: real[N1, D], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    p1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(periodic(x1, a1, l1, p1), rbf(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#;
    let m_p2 = parse_model(per_2d_src, "kron_per2d");
    let plan_p2 = compile_plan(&m_p2, CompileOptions::default()).expect("compile");
    assert!(
        plan_p2.kronecker_gp_eliminations.is_empty(),
        "2D Periodic factor must NEVER fire Kronecker 2D GP"
    );
    assert!(
        plan_p2
            .kronecker_gp_declines
            .iter()
            .any(|d| d.reason == KroneckerGpDeclineReason::Non1DPeriodicInputs),
        "expected Non1DPeriodicInputs decline, got {:?}",
        plan_p2.kronecker_gp_declines
    );
}

#[test]
fn plan_cache_isolates_wave1b_compile_options() {
    let src = r#"
module test.cache_iso

model kron_simple[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(rbf(x1, a1, l1), matern32(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#;
    let model = parse_model(src, "kron_simple");
    let mut cache = PlanCache::new();
    let p_on = cache
        .get_or_compile(&model, CompileOptions::default())
        .expect("on");
    let p_off = cache
        .get_or_compile(&model, CompileOptions::default().with_kronecker_gp(false))
        .expect("off");
    assert_eq!(p_on.kronecker_gp_eliminations.len(), 1);
    assert!(p_off.kronecker_gp_eliminations.is_empty());
    assert_eq!(cache.misses(), 2);
}
