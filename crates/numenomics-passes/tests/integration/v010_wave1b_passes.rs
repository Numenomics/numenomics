//! v0.10.0 Compiler Wave 1B structural pass verification (`pudding@8c71b251`):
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
    let scale = (1.0 - rho * rho).sqrt();
    let mut rng_state = 0x5EED_CAFE_1234_5678_u64;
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
        let base = (2.0 * PI * t).sin() + 0.4 * (5.0 * t).cos();
        for j in 0..p {
            let jitter = next_unit() + next_unit() + next_unit();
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
    // Because `sigma` is a random Param, Helmert non-centers `u_zs` (`non_centered_zs = true`):
    //   log p_bb(mu, log_sigma, u) + 0.5 * ln(G) + (G - 1) * ln(sigma)
    //     == log p_hc(mu_eff, log_sigma, z_v) + log N(m | mean_m, sd_m)
    assert!(hc_post.plan().helmert_collapses[0].non_centered_zs);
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
        let lhs = lp_bb + 0.5 * (g_count as f64).ln() + ((g_count - 1) as f64) * log_sigma;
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

    // Also verify centered Helmert (`non_centered_zs = false`) when `sigma` is a constant!
    let const_sig_src = r#"
module test.helmert_const_sigma

model hier_const_sig[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.5, 4.0)
    plate g in G {
        u[g]: real ~ normal(0.0, 1.25)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let c_model = parse_model(const_sig_src, "hier_const_sig");
    let c_plan = compile_plan(&c_model, CompileOptions::default()).expect("const sig hc");
    assert_eq!(c_plan.helmert_collapses.len(), 1);
    assert!(!c_plan.helmert_collapses[0].non_centered_zs);
    c_plan.replay_certificates().expect("const sig cert replay");
    let c_hc_post = ReducedPosterior::bind(c_plan, &bound).expect("bind const sig hc");
    let c_bb_post = ReducedPosterior::bind(
        numenomics_passes::compile_black_box(&c_model).expect("c bb"),
        &bound,
    )
    .expect("bind c bb");
    let q_c = vec![0.4, 0.2, -0.3, 0.1, -0.15, 0.25];
    let (lp_c, _) = eval_val_grad(&c_hc_post, &q_c);
    let (mean_m, sd_m, mu_eff_c, u_zs_c) = c_hc_post
        .conditional_helmert_moments(&q_c, 0)
        .expect("const sig moments");
    let m_c = mean_m - 0.4 * sd_m;
    let lp_cond_c = -half_ln_2pi - sd_m.ln() - 0.5 * ((m_c - mean_m) / sd_m).powi(2);
    let mut q_cbb = vec![mu_eff_c - m_c];
    for &uz in &u_zs_c {
        q_cbb.push(m_c + uz);
    }
    let (lp_cbb, _) = eval_val_grad(&c_bb_post, &q_cbb);
    let diff_c = (lp_cbb + 0.5 * (g_count as f64).ln() - (lp_c + lp_cond_c)).abs();
    assert!(diff_c < 1e-11, "const-sigma Helmert diff={diff_c:.3e}");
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

#[test]
fn thin_qr_r1_regressions_n5000_dummy_cond_cap_hierarchical_and_row_dot_cache() {
    // 1. [P0 #1] Exact rank-deficient intercept + 5 one-hot dummy columns at N = 5000 MUST be
    // rejected at compile time (even with `force: true`) AND at bind time!
    let n = 5000usize;
    let p = 6usize;
    let mut x_dummy = vec![0.0_f64; n * p];
    for i in 0..n {
        x_dummy[i * p] = 1.0; // intercept column == sum of all 5 dummy columns!
        x_dummy[i * p + 1 + (i % 5)] = 1.0;
    }
    let err_forced = stan_scaled_thin_qr(
        &x_dummy,
        n,
        p,
        ThinQrConfig {
            force: true,
            ..ThinQrConfig::default()
        },
    )
    .expect_err("N=5000 intercept + 5 dummies MUST be rejected even with force=true");
    assert_eq!(err_forced, ThinQrDeclineReason::RankDeficient);

    // Near-singular design with scaled condition number > 1e8 MUST also be rejected with force=true.
    let mut x_near_sing = make_correlated_design(64, 3, 0.9);
    for i in 0..64 {
        x_near_sing[i * 3 + 2] = x_near_sing[i * 3] + 1e-10 * ((i as f64) * 0.7).sin();
    }
    let err_cond = stan_scaled_thin_qr(
        &x_near_sing,
        64,
        3,
        ThinQrConfig {
            force: true,
            ..ThinQrConfig::default()
        },
    )
    .expect_err("cond_est > 1e8 MUST be rejected even with force=true");
    assert_eq!(err_cond, ThinQrDeclineReason::RankDeficient);

    let reg_src = r#"
module test.qr_r1_dummy

model linreg[N, P](X: real[N, P], y: real[N]) {
    beta: real[P] ~ student_t(4.0, 0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ normal(eta[i], sigma)
    }
}
"#;
    let reg_model = parse_model(reg_src, "linreg");
    let bound_dummy = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x_dummy)
        .with_reals("y", vec![0.25; n]);
    let plan_dummy = compile_plan_with_data(&reg_model, CompileOptions::default(), &bound_dummy)
        .expect("compile dummy");
    assert!(
        plan_dummy.thin_qr_rewrites.is_empty(),
        "N=5000 rank-deficient dummy design MUST decline Thin-QR"
    );

    // Bind-time check: rebinding a Thin-QR plan compiled on valid data to rank-deficient data
    // MUST fail cleanly instead of silently computing garbage R_ast^{-1}!
    let x_good = make_correlated_design(32, p, 0.96);
    let bound_good = BoundData::new()
        .with_dim("N", 32)
        .with_dim("P", p)
        .with_reals("X", x_good)
        .with_reals("y", vec![0.1; 32]);
    let plan_qr = compile_plan_with_data(&reg_model, CompileOptions::default(), &bound_good)
        .expect("compile good");
    assert_eq!(plan_qr.thin_qr_rewrites.len(), 1);
    let rebind_err = ReducedPosterior::bind(plan_qr, &bound_dummy);
    assert!(
        rebind_err.is_err(),
        "rebinding Thin-QR plan to N=5000 rank-deficient design MUST fail at bind time"
    );

    // 2. [P2 #5] Hierarchical prior `beta[j] ~ normal(0, tau)` MUST decline Thin-QR so shrinkage
    // and partial/non-centering are preserved.
    let hier_src = r#"
module test.qr_r1_hier

model hier_reg[N, P](X: real[N, P], y: real[N]) {
    tau: positive ~ half_normal(2.0)
    plate j in P {
        beta[j]: real ~ normal(0.0, tau)
    }
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ student_t(5.0, eta[i], sigma)
    }
}
"#;
    let hier_model = parse_model(hier_src, "hier_reg");
    let plan_hier = compile_plan_with_data(&hier_model, CompileOptions::default(), &bound_good)
        .expect("compile hier");
    assert!(
        plan_hier.thin_qr_rewrites.is_empty(),
        "hierarchical beta ~ normal(0, tau) MUST decline Thin-QR"
    );

    // 3. [P2 #6] Row-dot `dot(X[i], beta)` at N=2000, P=10 caches QR once (fast bind!).
    let row_dot_src = r#"
module test.qr_r1_rowdot

model rowdot_reg[N, P](X: real[N, P], y: real[N]) {
    beta: real[P] ~ student_t(4.0, 0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe y[i] ~ normal(dot(X[i], beta), sigma)
    }
}
"#;
    let rd_model = parse_model(row_dot_src, "rowdot_reg");
    let rd_n = 2000usize;
    let rd_p = 10usize;
    let mut rd_x = vec![0.0_f64; rd_n * rd_p];
    let mut rng_state = 0x1234_5678_9ABC_DEF0_u64;
    let mut next_u = || {
        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    for i in 0..rd_n {
        let base = ((i as f64) * 0.03).sin();
        for j in 0..rd_p {
            rd_x[i * rd_p + j] = if j == 0 {
                base
            } else {
                0.95 * base + 0.31 * next_u()
            };
        }
    }
    let rd_bound = BoundData::new()
        .with_dim("N", rd_n)
        .with_dim("P", rd_p)
        .with_reals("X", rd_x)
        .with_reals("y", vec![0.5; rd_n]);
    let rd_plan = compile_plan_with_data(&rd_model, CompileOptions::default(), &rd_bound)
        .expect("compile rowdot");
    assert_eq!(rd_plan.thin_qr_rewrites.len(), 1);
    let t0 = std::time::Instant::now();
    let rd_post = ReducedPosterior::bind(rd_plan, &rd_bound).expect("bind rowdot");
    let bind_ms = t0.elapsed().as_millis();
    assert!(
        bind_ms < 2500,
        "row-dot Thin-QR N=2000 P=10 bind took {bind_ms}ms (QR cache failed!)"
    );
    let (lp_rd, g_rd) = eval_val_grad(&rd_post, &vec![0.1; rd_p + 1]);
    assert!(lp_rd.is_finite() && g_rd.iter().all(|v| v.is_finite()));
}

#[test]
fn default_on_helmert_and_kronecker_r1_valid_models_and_tiny_ell_succeed() {
    // 1. Dynamic & static group dimensions G = 1 and G = 0 decline Helmert collapse cleanly
    //    when group count is known (`n_groups >= 2`, aligned with `pudding@8c71b251`
    //    `DiffRef.checkHelmertCollapse`), while still compiling, binding, and evaluating cleanly!
    let g1_src = r#"
module test.r1_g1

model hier_g1[G, N](group: index[G][N], y: int[N]) {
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
    let g1_model = parse_model(g1_src, "hier_g1");
    let g1_bound = BoundData::new()
        .with_dim("G", 1)
        .with_dim("N", 4)
        .with_indices("group", &[0, 0, 0, 0])
        .with_ints("y", vec![1, 0, 1, 1]);
    let g1_data_plan = compile_plan_with_data(&g1_model, CompileOptions::default(), &g1_bound)
        .expect("compile_plan_with_data G=1");
    assert!(
        g1_data_plan.helmert_collapses.is_empty(),
        "G=1 with data MUST decline Helmert collapse (`n_groups >= 2`)"
    );
    assert!(
        g1_data_plan
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_HELMERT_COLLAPSE
                && d.status == numenomics_model::DecisionStatus::Refused
                && d.reason.contains("group dimension size 1 < 2")),
        "expected GroupDimTooSmall decision for G=1, got {:?}",
        g1_data_plan.decisions
    );
    let g1_data_post =
        ReducedPosterior::bind(g1_data_plan, &g1_bound).expect("bind G=1 without Helmert");
    assert_eq!(g1_data_post.layout().total_dim, 3); // [mu, log_sigma, u_0]
    let (lp_g1_data, grad_g1_data) = eval_val_grad(&g1_data_post, &[0.3, -0.2, 0.1]);
    assert!(lp_g1_data.is_finite() && grad_g1_data.iter().all(|v| v.is_finite()));

    // Static G = 1 also declines Helmert collapse at compile time (even without `--data`)!
    let static_g1_src = r#"
module test.r1_static_g1

model hier_static_g1[G = 1, N](group: index[G][N], y: int[N]) {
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
    let static_g1_model = parse_model(static_g1_src, "hier_static_g1");
    let static_g1_plan =
        compile_plan(&static_g1_model, CompileOptions::default()).expect("compile static G=1");
    assert!(
        static_g1_plan.helmert_collapses.is_empty(),
        "static G=1 MUST decline Helmert collapse matching DiffRef (`n_groups >= 2`)"
    );
    assert!(
        static_g1_plan
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_HELMERT_COLLAPSE
                && d.status == numenomics_model::DecisionStatus::Refused
                && d.reason.contains("group dimension size 1 < 2")),
        "expected GroupDimTooSmall decision for static G=1"
    );
    let static_g1_bound = BoundData::new()
        .with_dim("N", 4)
        .with_indices("group", &[0, 0, 0, 0])
        .with_ints("y", vec![1, 0, 1, 1]);
    let static_g1_post =
        ReducedPosterior::bind(static_g1_plan, &static_g1_bound).expect("bind static G=1");
    let (lp_sg1, grad_sg1) = eval_val_grad(&static_g1_post, &[0.3, -0.2, 0.1]);
    assert!(lp_sg1.is_finite() && grad_sg1.iter().all(|v| v.is_finite()));

    // Static G = 0 (constructed directly on IR `Model`, since `.num` surface syntax requires
    // positive static dim literals) also declines Helmert collapse at compile time!
    let mut static_g0_model = static_g1_model.clone();
    static_g0_model.name = "hier_static_g0".to_owned();
    static_g0_model
        .dims
        .iter_mut()
        .find(|d| d.name == "G")
        .expect("G dim")
        .size = numenomics_model::Size::Static(0);
    let static_g0_plan =
        compile_plan(&static_g0_model, CompileOptions::default()).expect("compile static G=0");
    assert!(
        static_g0_plan.helmert_collapses.is_empty(),
        "static G=0 MUST decline Helmert collapse matching DiffRef (`n_groups >= 2`)"
    );
    assert!(
        static_g0_plan
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_HELMERT_COLLAPSE
                && d.status == numenomics_model::DecisionStatus::Refused
                && d.reason.contains("group dimension size 0 < 2")),
        "expected GroupDimTooSmall decision for static G=0, got {:?}",
        static_g0_plan.decisions
    );
    let static_g0_bound = BoundData::new()
        .with_dim("N", 0)
        .with_indices("group", &[])
        .with_ints("y", Vec::new());
    let static_g0_post =
        ReducedPosterior::bind(static_g0_plan, &static_g0_bound).expect("bind static G=0");
    assert_eq!(static_g0_post.layout().total_dim, 2); // [mu, log_sigma]
    let (lp_sg0, grad_sg0) = eval_val_grad(&static_g0_post, &[0.3, -0.2]);
    assert!(lp_sg0.is_finite() && grad_sg0.iter().all(|v| v.is_finite()));

    // 1b. [P3 #1] Dynamic group dimension G = 0, N = 0 (empty data): declines Helmert under
    //     `compile_plan_with_data` AND binds safely with exact parity against raw baseline!
    let g0_bound = BoundData::new()
        .with_dim("G", 0)
        .with_dim("N", 0)
        .with_indices("group", &[])
        .with_ints("y", Vec::new());
    let g0_hc_plan = compile_plan_with_data(&g1_model, CompileOptions::default(), &g0_bound)
        .expect("compile_plan_with_data G=0");
    assert!(
        g0_hc_plan.helmert_collapses.is_empty(),
        "G=0 with data MUST decline Helmert collapse (`n_groups >= 2`)"
    );
    let g0_raw_plan = compile_plan(
        &g1_model,
        CompileOptions::default().with_helmert_collapse(false),
    )
    .expect("compile G=0 raw");
    let g0_hc_post = ReducedPosterior::bind(g0_hc_plan, &g0_bound).expect("bind G=0");
    let g0_raw_post = ReducedPosterior::bind(g0_raw_plan, &g0_bound).expect("bind G=0 raw");
    assert_eq!(g0_hc_post.layout().total_dim, 2);
    let (lp_g0_hc, g_g0_hc) = eval_val_grad(&g0_hc_post, &[0.3, -0.2]);
    let (lp_g0_raw, g_g0_raw) = eval_val_grad(&g0_raw_post, &[0.3, -0.2]);
    assert!(
        (lp_g0_hc - lp_g0_raw).abs() < 1e-13,
        "G=0 logp mismatch: hc={lp_g0_hc} raw={lp_g0_raw}"
    );
    for k in 0..2 {
        assert!(
            (g_g0_hc[k] - g_g0_raw[k]).abs() < 1e-13,
            "G=0 grad[{k}] mismatch: hc={} raw={}",
            g_g0_hc[k],
            g_g0_raw[k]
        );
    }
    let draw_g0 = g0_hc_post.reconstruct(&[0.3, -0.2], 7).expect("recon G=0");
    assert!((draw_g0.values["mu"][0] - 0.3).abs() < 1e-13);
    assert_eq!(draw_g0.values["u"].len(), 0);

    // 2. Compound prior mean `mu ~ normal(2.0 * m0, 2.0)` declines Helmert cleanly and binds!
    let comp_mu_src = r#"
module test.r1_comp_mu

model hier_comp_mu[G, N](m0: real, group: index[G][N], y: int[N]) {
    mu: real ~ normal(2.0 * m0, 2.0)
    sigma: positive ~ half_normal(1.5)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let cm_model = parse_model(comp_mu_src, "hier_comp_mu");
    let cm_plan = compile_plan(&cm_model, CompileOptions::default()).expect("compile comp_mu");
    assert!(cm_plan.helmert_collapses.is_empty());
    let cm_bound = BoundData::new()
        .with_dim("G", 3)
        .with_dim("N", 3)
        .with_reals("m0", vec![0.5])
        .with_indices("group", &[0, 1, 2])
        .with_ints("y", vec![1, 0, 1]);
    let cm_post = ReducedPosterior::bind(cm_plan, &cm_bound).expect("bind comp_mu");
    let (lp_cm, g_cm) = eval_val_grad(&cm_post, &[0.2, -0.1, 0.1, -0.2, 0.3]);
    assert!(lp_cm.is_finite() && g_cm.iter().all(|v| v.is_finite()));

    // 3. Inline `LinOp` `diag(exp(mu + u), G)` declines Helmert cleanly and binds!
    let linop_src = r#"
module test.r1_linop_mu_u

model hier_linop[G](y: real[G]) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    observe y ~ mv_normal(0.0, diag(exp(mu + u), G))
}
"#;
    let lo_model = parse_model(linop_src, "hier_linop");
    let lo_plan = compile_plan(&lo_model, CompileOptions::default()).expect("compile linop");
    assert!(lo_plan.helmert_collapses.is_empty());
    let lo_bound = BoundData::new()
        .with_dim("G", 3)
        .with_reals("y", vec![0.3, -0.4, 0.2]);
    let lo_post = ReducedPosterior::bind(lo_plan, &lo_bound).expect("bind linop");
    let (lp_lo, g_lo) = eval_val_grad(&lo_post, &[0.1, -0.2, 0.2, -0.1, 0.05]);
    assert!(lp_lo.is_finite() && g_lo.iter().all(|v| v.is_finite()));

    // 4. Kronecker GP with compound prior mean `2.0 * c` declines Kronecker cleanly and binds!
    let kron_cm_src = r#"
module test.r1_kron_cm

model kron_cm[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    c: real ~ normal(0.0, 2.0)
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(rbf(x1, a1, l1), matern32(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(2.0 * c, k_cov)
}
"#;
    let kcm_model = parse_model(kron_cm_src, "kron_cm");
    let kcm_plan = compile_plan(&kcm_model, CompileOptions::default()).expect("compile kron_cm");
    assert!(kcm_plan.kronecker_gp_eliminations.is_empty());
    assert!(
        kcm_plan
            .kronecker_gp_declines
            .iter()
            .any(|d| d.reason == KroneckerGpDeclineReason::NonBindableExpression)
    );
    let kcm_bound = BoundData::new()
        .with_dim("N1", 3)
        .with_dim("N2", 3)
        .with_reals("x1", vec![0.0, 0.5, 1.0])
        .with_reals("x2", vec![0.0, 0.4, 0.8])
        .with_reals("y", vec![0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.4, -0.3, 0.1]);
    let kcm_post = ReducedPosterior::bind(kcm_plan, &kcm_bound).expect("bind kron_cm");
    let (lp_kcm, g_kcm) = eval_val_grad(&kcm_post, &[0.2, 0.1, 0.0, -0.1, 0.2, -0.3]);
    assert!(lp_kcm.is_finite() && g_kcm.iter().all(|v| v.is_finite()));

    // 5. [P3] Tiny Kronecker lengthscale (`log ell = -400.0`) across all 5 kernels produces
    // finite log-density and finite gradients (zero NaN / Inf)!
    let tiny_cases: [(&str, &str, Vec<f64>); 3] = [
        (
            "tiny_rbf_m32",
            r#"
module test.tiny_rbf_m32
model tiny_rbf_m32[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(rbf(x1, a1, l1), matern32(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#,
            vec![0.1, -400.0, 0.2, -400.0, -0.5],
        ),
        (
            "tiny_m52_ou",
            r#"
module test.tiny_m52_ou
model tiny_m52_ou[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(matern52(x1, a1, l1), ou(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#,
            vec![0.1, -400.0, 0.2, -400.0, -0.5],
        ),
        (
            "tiny_per_rbf",
            r#"
module test.tiny_per_rbf
model tiny_per_rbf[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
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
            vec![0.1, -400.0, 0.5, 0.2, -400.0, -0.5],
        ),
    ];
    for (name, src, q_tiny) in tiny_cases {
        let m = parse_model(src, name);
        let plan = compile_plan(&m, CompileOptions::default()).expect("compile tiny");
        assert_eq!(plan.kronecker_gp_eliminations.len(), 1);
        let post = ReducedPosterior::bind(plan, &kcm_bound).expect("bind tiny");
        let (lp, g) = eval_val_grad(&post, &q_tiny);
        assert!(
            lp.is_finite() && g.iter().all(|v| v.is_finite()),
            "{name}: tiny lengthscale produced non-finite lp={lp} or grad={g:?}"
        );
    }
}

#[test]
fn wave1b_certificate_and_wrapper_tamper_rejection() {
    // 1. Kronecker GP: tampering `obs_sd`, `kernel1`, or clearing marginal call args MUST fail!
    let kron_src = r#"
module test.tamper_kron
model tamper_kron[N1, N2](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    a1: positive ~ half_normal(2.0)
    l1: positive ~ half_normal(2.0)
    a2: positive ~ half_normal(2.0)
    l2: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = kron(rbf(x1, a1, l1), matern32(x2, a2, l2)) + diag(sigma * sigma, N1, N2)
    observe y ~ mv_normal(0.0, k_cov)
}
"#;
    let k_model = parse_model(kron_src, "tamper_kron");
    let k_plan = compile_plan(&k_model, CompileOptions::default()).expect("kron");
    let k_bound = BoundData::new()
        .with_dim("N1", 3)
        .with_dim("N2", 3)
        .with_reals("x1", vec![0.0, 0.5, 1.0])
        .with_reals("x2", vec![0.0, 0.4, 0.8])
        .with_reals("y", vec![0.1; 9]);

    let mut bad_obs_sd = k_plan.clone();
    bad_obs_sd.kronecker_gp_eliminations[0].obs_sd =
        bad_obs_sd.kronecker_gp_eliminations[0].params1[0];
    assert!(bad_obs_sd.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_obs_sd, &k_bound).is_err());

    let mut bad_kernel = k_plan.clone();
    bad_kernel.kronecker_gp_eliminations[0].kernel1 = numenomics_model::GpKernel::Matern52;
    assert!(bad_kernel.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_kernel, &k_bound).is_err());

    // Mutant certificate with 0-arg `kronecker_gp.marginal()` MUST be rejected by `verify_certificate`!
    {
        let kgp = &k_plan.kronecker_gp_eliminations[0];
        let mut m_post = kgp.rewrite.post.clone();
        let fid = kgp.marginal_factor_id;
        let f_mut = m_post
            .factors
            .iter_mut()
            .find(|f| f.id == fid)
            .expect("marg factor");
        let empty_call = m_post.exprs.push(
            numenomics_model::ExprKind::Call {
                kernel: numenomics_model::KernelId::new(
                    numenomics_cert::KERNEL_KRONECKER_GP_MARGINAL,
                ),
                args: Vec::new(),
            },
            f_mut.span,
        );
        if let numenomics_model::FactorKind::Potential { expr, .. } = &mut f_mut.kind {
            *expr = empty_call;
        }
        let forged_cert = numenomics_cert::RewriteCertificate::seal(
            RULE_KRONECKER_GP_MARGINAL,
            THEOREM_KRONECKER_GP_MARGINAL,
            k_plan.pre_density.model_hash,
            k_plan.pre_density.content_hash(),
            m_post.content_hash(),
            kgp.certificate.witness.clone(),
        );
        assert!(
            numenomics_cert::verify_certificate(&k_plan.pre_density, &m_post, &forged_cert)
                .is_err(),
            "0-arg kronecker_gp.marginal() MUST be rejected by verify_certificate"
        );
    }

    // 2. Helmert Collapse: tampering `tau_0` or `non_centered_zs` MUST fail replay AND bind!
    let hc_src = r#"
module test.tamper_hc
model tamper_hc[G, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 4.0)
    sigma: positive ~ half_normal(1.5)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate i in N {
        observe y[i] ~ bernoulli_logit(mu + u[group[i]])
    }
}
"#;
    let hc_model = parse_model(hc_src, "tamper_hc");
    let hc_plan = compile_plan(&hc_model, CompileOptions::default()).expect("hc");
    let hc_bound = BoundData::new()
        .with_dim("G", 3)
        .with_dim("N", 3)
        .with_indices("group", &[0, 1, 2])
        .with_ints("y", vec![1, 0, 1]);
    let mut bad_tau = hc_plan.clone();
    bad_tau.helmert_collapses[0].tau_0 = bad_tau.helmert_collapses[0].mu_0;
    assert!(bad_tau.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_tau, &hc_bound).is_err());

    let mut bad_nc = hc_plan.clone();
    bad_nc.helmert_collapses[0].non_centered_zs = !bad_nc.helmert_collapses[0].non_centered_zs;
    assert!(bad_nc.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_nc, &hc_bound).is_err());

    // 3. Partial Centering: tampering `alphas` MUST fail replay AND bind!
    let pc_src = r#"
module test.tamper_pc
model tamper_pc[G, N](group: index[G][N], y: int[N]) {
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
    let pc_model = parse_model(pc_src, "tamper_pc");
    let pc_plan =
        compile_plan_with_data(&pc_model, CompileOptions::default(), &hc_bound).expect("pc");
    let mut bad_alphas = pc_plan.clone();
    bad_alphas.partial_centerings[0].alphas[0] = 0.123_456;
    assert!(bad_alphas.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_alphas, &hc_bound).is_err());

    // 4. Thin-QR: tampering `design_var` MUST fail replay AND bind!
    let qr_src = r#"
module test.tamper_qr
model tamper_qr[N, P](X: real[N, P], y: real[N]) {
    beta: real[P] ~ student_t(4.0, 0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    eta = X @ beta
    plate i in N {
        observe y[i] ~ normal(eta[i], sigma)
    }
}
"#;
    let qr_model = parse_model(qr_src, "tamper_qr");
    let qr_bound = BoundData::new()
        .with_dim("N", 24)
        .with_dim("P", 3)
        .with_reals("X", make_correlated_design(24, 3, 0.96))
        .with_reals("y", vec![0.2; 24]);
    let qr_plan =
        compile_plan_with_data(&qr_model, CompileOptions::default(), &qr_bound).expect("qr");
    let mut bad_qr = qr_plan.clone();
    bad_qr.thin_qr_rewrites[0].design_var = bad_qr.thin_qr_rewrites[0].beta_var;
    assert!(bad_qr.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_qr, &qr_bound).is_err());
}

// ============================================================================
// 8. WAVE 1C: THIN-QR ON `potential += normal_lpdf` SITES + HORSESHOE CONTROLS
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn thin_qr_potential_normal_lpdf_matvec_row_dot_sum_mul_and_combined_parity() {
    let cases: [(&str, &str); 5] = [
        (
            "pot_vec_matvec",
            r#"
module test.thin_qr_pot_vec

model pot_vec_matvec[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + X @ beta, sigma)
}
"#,
        ),
        (
            "pot_plated_row_dot",
            r#"
module test.thin_qr_pot_dot

model pot_plated_row_dot[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        potential(alpha, beta, sigma) += normal_lpdf(y[i], alpha + dot(X[i], beta), sigma)
    }
}
"#,
        ),
        (
            "pot_plated_sum_mul",
            r#"
module test.thin_qr_pot_row_sum

model pot_plated_sum_mul[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        potential(alpha, beta, sigma) += normal_lpdf(y[i], alpha + sum(X[i] * beta), sigma)
    }
}
"#,
        ),
        (
            "pot_vec_sum_mul",
            r#"
module test.thin_qr_pot_vec_sum

model pot_vec_sum_mul[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + sum(X * beta, P), sigma)
}
"#,
        ),
        (
            "pot_combined_flat_prior",
            r#"
module test.thin_qr_pot_combined

model pot_combined_flat_prior[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ flat()
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(alpha, 0.0, 5.0)
        + normal_lpdf(beta, 0.0, 2.5)
        + normal_lpdf(y, alpha + X @ beta, sigma)
}
"#,
        ),
    ];

    let n = 36usize;
    let p = 4usize;
    let x = make_correlated_design(n, p, 0.98);
    let true_beta = [1.4, -0.7, 0.5, -1.0];
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut lin = 0.6;
        for j in 0..p {
            lin += x[i * p + j] * true_beta[j];
        }
        #[allow(clippy::cast_precision_loss)]
        {
            y[i] = lin + 0.25 * ((i as f64) * 1.19).cos();
        }
    }
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x.clone())
        .with_reals("y", y);
    let report = stan_scaled_thin_qr(&x, n, p, ThinQrConfig::default()).expect("stan qr");
    assert!(report.is_ill_conditioned);

    for (name, src) in cases {
        let model = parse_model(src, name);
        let qr_plan =
            compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr compile");
        assert_eq!(
            qr_plan.thin_qr_rewrites.len(),
            1,
            "{name}: expected Thin-QR to fire on potential += normal_lpdf"
        );
        assert_eq!(
            qr_plan.thin_qr_rewrites[0].certificate.rule_id,
            RULE_THIN_QR
        );
        assert_eq!(
            qr_plan.thin_qr_rewrites[0].certificate.theorem,
            THEOREM_THIN_QR
        );
        qr_plan
            .replay_certificates()
            .unwrap_or_else(|e| panic!("{name}: cert replay failed: {e}"));

        let raw_plan = compile_plan(&model, CompileOptions::default().with_thin_qr(false))
            .expect("raw compile");
        assert!(raw_plan.thin_qr_rewrites.is_empty());

        let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
        let raw_post = ReducedPosterior::bind(raw_plan, &bound).expect("bind raw");

        for seed_idx in 0..4 {
            let s = f64::from(seed_idx) * 0.31 - 0.5;
            let q_qr = vec![
                0.3 + s,
                0.4 - 0.5 * s,
                -0.6 + 0.2 * s,
                0.7 - 0.4 * s,
                -0.3 + s,
                -0.35,
            ];
            let theta = &q_qr[1..=p];
            let beta = thin_qr_reconstruct_beta(&report.r_ast_inv, p, theta);
            let mut q_raw = q_qr.clone();
            q_raw[1..=p].copy_from_slice(&beta);

            let (lp_qr, g_qr) = eval_val_grad(&qr_post, &q_qr);
            let (lp_raw, g_raw) = eval_val_grad(&raw_post, &q_raw);

            let expected_lp = lp_raw + report.log_abs_det_inv;
            assert!(
                (lp_qr - expected_lp).abs() < 1e-12,
                "{name} probe {seed_idx}: logp diff {:.3e}",
                (lp_qr - expected_lp).abs()
            );
            assert!(
                (g_qr[0] - g_raw[0]).abs() < 1e-10,
                "{name} probe {seed_idx}: alpha grad diff {:.3e}",
                (g_qr[0] - g_raw[0]).abs()
            );
            assert!(
                (g_qr[1 + p] - g_raw[1 + p]).abs() < 1e-10,
                "{name} probe {seed_idx}: log_sigma grad diff {:.3e}",
                (g_qr[1 + p] - g_raw[1 + p]).abs()
            );
            for k in 0..p {
                let mut expected_gk = 0.0;
                for i in 0..=k {
                    expected_gk += report.r_ast_inv[i * p + k] * g_raw[1 + i];
                }
                assert!(
                    (g_qr[1 + k] - expected_gk).abs() < 1e-10,
                    "{name} probe {seed_idx} theta[{k}] grad diff {:.3e}",
                    (g_qr[1 + k] - expected_gk).abs()
                );
            }

            let draw = qr_post.reconstruct(&q_qr, 7).expect("reconstruct");
            for j in 0..p {
                assert!(
                    (draw.values["beta"][j] - beta[j]).abs() < 1e-12,
                    "{name}: beta[{j}] reconstruction mismatch"
                );
            }
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn thin_qr_potential_normal_lpdf_negative_controls_horseshoe_hierarchical_rank_and_tamper() {
    let n = 36usize;
    let p = 4usize;
    let x_good = make_correlated_design(n, p, 0.97);
    let bound_good = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_reals("X", x_good)
        .with_reals("y", vec![0.2; n]);

    // 1. Hierarchical prior written as `potential += normal_lpdf(beta, 0, tau)` MUST decline!
    let hier_pot_src = r#"
module test.qr_pot_hier

model hier_pot[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    potential(beta, tau) += normal_lpdf(beta, 0.0, tau)
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + X @ beta, sigma)
}
"#;
    let plan_hier = compile_plan_with_data(
        &parse_model(hier_pot_src, "hier_pot"),
        CompileOptions::default(),
        &bound_good,
    )
    .expect("compile hier_pot");
    assert!(
        plan_hier.thin_qr_rewrites.is_empty(),
        "hierarchical potential += normal_lpdf(beta, 0, tau) MUST decline Thin-QR"
    );

    // 2. Combined `potential += normal_lpdf(beta, 0, tau) + normal_lpdf(y, alpha + X @ beta, sigma)`
    //    MUST also decline via `HierarchicalPrior`!
    let combined_hier_src = r#"
module test.qr_pot_combined_hier

model combined_hier[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(2.0)
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, tau, sigma) += normal_lpdf(beta, 0.0, tau)
        + normal_lpdf(y, alpha + X @ beta, sigma)
}
"#;
    let plan_comb_hier = compile_plan_with_data(
        &parse_model(combined_hier_src, "combined_hier"),
        CompileOptions::default(),
        &bound_good,
    )
    .expect("compile combined_hier");
    assert!(
        plan_comb_hier.thin_qr_rewrites.is_empty(),
        "combined potential with hierarchical beta prior MUST decline Thin-QR"
    );

    // 3. Regularized (Finnish) Horseshoe with per-element local scales `s_j` via plated
    //    `potential += normal_lpdf(beta[j], 0, s_j)` even when N >= P MUST decline!
    let horseshoe_pot_src = r#"
module test.qr_pot_horseshoe

model horseshoe_pot[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    tau: positive ~ half_cauchy(0.05)
    c2: positive ~ inv_gamma(2.0, 8.0)
    lambda: positive[P] ~ half_cauchy(1.0)
    beta: real[P] ~ flat()
    plate j in P {
        lam_tilde = sqrt(c2 * lambda[j] * lambda[j] / (c2 + tau * tau * lambda[j] * lambda[j]))
        s_j = tau * lam_tilde
        potential(beta, tau, c2, lambda) += normal_lpdf(beta[j], 0.0, s_j)
    }
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + X @ beta, sigma)
}
"#;
    let hs_model = parse_model(horseshoe_pot_src, "horseshoe_pot");
    let plan_hs = compile_plan_with_data(&hs_model, CompileOptions::default(), &bound_good)
        .expect("compile horseshoe_pot");
    assert!(
        plan_hs.thin_qr_rewrites.is_empty(),
        "regularized horseshoe potential prior with per-element local scales MUST decline Thin-QR"
    );

    // 4. Manual quadratic regularized horseshoe (`friends_horseshoe_sparse` form) at both
    //    N >= P and wide N < P MUST decline!
    let horseshoe_quad_src = r#"
module test.qr_pot_horseshoe_quad

model horseshoe_quad[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    log_tau: real ~ normal(-2.0, 1.0)
    log_c2: real ~ normal(1.0, 1.0)
    log_lam: real[P] ~ normal(0.0, 1.0)
    beta: real[P] ~ flat()
    a = 2.0 * (log_tau + log_lam)
    lo = select(log_c2 < a, log_c2, a)
    log_s = 0.5 * (lo - log1p_exp(-abs(log_c2 - a)))
    scaled = beta * exp(-log_s)
    potential(beta, log_tau, log_c2, log_lam) += -0.5 * dot(scaled, scaled) - sum(log_s)
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + X @ beta, sigma)
}
"#;
    let hs_quad_model = parse_model(horseshoe_quad_src, "horseshoe_quad");
    let plan_hs_quad =
        compile_plan_with_data(&hs_quad_model, CompileOptions::default(), &bound_good)
            .expect("compile horseshoe_quad N>=P");
    assert!(
        plan_hs_quad.thin_qr_rewrites.is_empty(),
        "manual quadratic regularized horseshoe MUST decline Thin-QR even for N >= P"
    );
    let bound_wide = BoundData::new()
        .with_dim("N", 8)
        .with_dim("P", 12)
        .with_reals("X", make_correlated_design(8, 12, 0.7))
        .with_reals("y", vec![0.1; 8]);
    let plan_hs_wide =
        compile_plan_with_data(&hs_quad_model, CompileOptions::default(), &bound_wide)
            .expect("compile horseshoe_quad wide N<P");
    assert!(
        plan_hs_wide.thin_qr_rewrites.is_empty(),
        "wide p > n friends_horseshoe_sparse shape MUST decline Thin-QR"
    );

    // 5. Rank-deficient N=5000 dummy design on `potential += normal_lpdf` MUST decline at compile
    //    time AND fail cleanly at bind time when rebinding a valid Thin-QR plan!
    let pot_src = r#"
module test.qr_pot_rank

model pot_rank[N, P](X: real[N, P], y: real[N]) {
    alpha: real ~ normal(0.0, 5.0)
    beta: real[P] ~ normal(0.0, 2.5)
    sigma: positive ~ exponential(1.0)
    potential(alpha, beta, sigma) += normal_lpdf(y, alpha + X @ beta, sigma)
}
"#;
    let pot_model = parse_model(pot_src, "pot_rank");
    let n_big = 5000usize;
    let p_dummy = 6usize;
    let mut x_dummy = vec![0.0_f64; n_big * p_dummy];
    for i in 0..n_big {
        x_dummy[i * p_dummy] = 1.0;
        x_dummy[i * p_dummy + 1 + (i % 5)] = 1.0;
    }
    let bound_dummy = BoundData::new()
        .with_dim("N", n_big)
        .with_dim("P", p_dummy)
        .with_reals("X", x_dummy)
        .with_reals("y", vec![0.1; n_big]);
    let plan_dummy = compile_plan_with_data(&pot_model, CompileOptions::default(), &bound_dummy)
        .expect("compile dummy pot");
    assert!(
        plan_dummy.thin_qr_rewrites.is_empty(),
        "rank-deficient potential += normal_lpdf design MUST decline Thin-QR"
    );

    let bound_p6 = BoundData::new()
        .with_dim("N", 32)
        .with_dim("P", p_dummy)
        .with_reals("X", make_correlated_design(32, p_dummy, 0.96))
        .with_reals("y", vec![0.1; 32]);
    let plan_valid = compile_plan_with_data(&pot_model, CompileOptions::default(), &bound_p6)
        .expect("compile valid pot");
    assert_eq!(plan_valid.thin_qr_rewrites.len(), 1);
    assert!(
        ReducedPosterior::bind(plan_valid.clone(), &bound_dummy).is_err(),
        "rebinding potential Thin-QR plan to rank-deficient data MUST fail at bind time"
    );

    // 6. Certificate & wrapper tamper rejection on `potential += normal_lpdf`:
    //    (a) Tampering `rewritten_sites` in wrapper MUST fail replay AND bind!
    let mut bad_sites = plan_valid.clone();
    bad_sites.thin_qr_rewrites[0].rewritten_sites.clear();
    assert!(bad_sites.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_sites, &bound_p6).is_err());

    //    (b) Tampering surviving `Potential` factor `scope` MUST fail `verify_certificate`!
    let pre = pot_model.to_constrained_density();
    let qr = &plan_valid.thin_qr_rewrites[0];
    let mut bad_post_scope = qr.rewrite.post.clone();
    for f in &mut bad_post_scope.factors {
        if f.id != qr.jacobian_factor_id
            && let numenomics_model::FactorKind::Potential { scope, .. } = &mut f.kind
        {
            scope.clear();
        }
    }
    let bad_scope_cert = numenomics_cert::RewriteCertificate::seal(
        RULE_THIN_QR,
        THEOREM_THIN_QR,
        pre.model_hash,
        pre.content_hash(),
        bad_post_scope.content_hash(),
        qr.certificate.witness.clone(),
    );
    assert!(
        numenomics_cert::verify_certificate(&pre, &bad_post_scope, &bad_scope_cert).is_err(),
        "tampering surviving Potential scope MUST fail verify_thin_qr"
    );

    //    (c) Tampering Jacobian `Potential` factor `scope` MUST fail `verify_certificate`!
    let mut bad_jac_scope = qr.rewrite.post.clone();
    for f in &mut bad_jac_scope.factors {
        if f.id == qr.jacobian_factor_id
            && let numenomics_model::FactorKind::Potential { scope, .. } = &mut f.kind
        {
            scope.clear();
        }
    }
    let bad_jac_cert = numenomics_cert::RewriteCertificate::seal(
        RULE_THIN_QR,
        THEOREM_THIN_QR,
        pre.model_hash,
        pre.content_hash(),
        bad_jac_scope.content_hash(),
        qr.certificate.witness.clone(),
    );
    assert!(
        numenomics_cert::verify_certificate(&pre, &bad_jac_scope, &bad_jac_cert).is_err(),
        "tampering Jacobian Potential scope MUST fail verify_thin_qr"
    );

    //    (d) [R1 P2 #2] Appending a duplicate identical `rewritten_sites[0]` entry to the witness
    //        MUST be rejected by `verify_certificate`!
    let mut dup_witness = qr.certificate.witness.clone();
    if let numenomics_cert::CertWitness::ThinQr(ref mut w) = dup_witness {
        let first = w.rewritten_sites[0];
        w.rewritten_sites.push(first);
    }
    let dup_cert = numenomics_cert::RewriteCertificate::seal(
        RULE_THIN_QR,
        THEOREM_THIN_QR,
        pre.model_hash,
        pre.content_hash(),
        qr.rewrite.post.content_hash(),
        dup_witness,
    );
    assert!(
        numenomics_cert::verify_certificate(&pre, &qr.rewrite.post, &dup_cert).is_err(),
        "duplicate identical rewritten_sites entry MUST fail verify_thin_qr"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn thin_qr_wave1c_r1_regressions_vector_gather_ode_captured_param_and_dup_witness() {
    // 1. [R1 P1] Vector-valued gather `X[g]` (`g: index[N][M]`) produces shape `[M, P]`, NOT a
    //    scalar-indexed 1D row `[P]`. Thin-QR MUST decline cleanly (and trusted `verify_thin_qr`
    //    MUST reject any forged rewrite of `sum(X[g] * beta, P)` to `dot(Q_ast[g], theta)`), while
    //    the model compiles, binds, and evaluates identically!
    let vec_gather_src = r#"
module test.qr_r1_vec_gather

model probe[N, P, M](X: real[N, P], g: index[N][M], y: real[M]) {
    beta: real[P] ~ normal(0.0, 1.0)
    potential(beta) += normal_lpdf(y, sum(X[g] * beta, P), 1.0)
}
"#;
    let vg_model = parse_model(vec_gather_src, "probe");
    let n = 24usize;
    let p = 4usize;
    let m = 10usize;
    let x_corr = make_correlated_design(n, p, 0.98);
    let g_idx: Vec<usize> = (0..m).map(|i| (i * 3) % n).collect();
    let y_vals: Vec<f64> = (0..m).map(|i| (i as f64) * 0.2 - 0.5).collect();
    let vg_bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_dim("M", m)
        .with_reals("X", x_corr.clone())
        .with_indices("g", &g_idx)
        .with_reals("y", y_vals);

    let vg_plan = compile_plan_with_data(&vg_model, CompileOptions::default(), &vg_bound)
        .expect("compile vector-gather probe");
    assert!(
        vg_plan.thin_qr_rewrites.is_empty(),
        "vector-valued gather X[g] MUST decline Thin-QR"
    );
    let vg_raw_plan =
        compile_plan(&vg_model, CompileOptions::default().with_thin_qr(false)).expect("raw probe");
    let vg_post = ReducedPosterior::bind(vg_plan, &vg_bound).expect("bind default probe");
    let vg_raw_post = ReducedPosterior::bind(vg_raw_plan, &vg_bound).expect("bind raw probe");
    let q = vec![0.3, -0.4, 0.2, -0.1];
    let (lp1, g1) = eval_val_grad(&vg_post, &q);
    let (lp2, g2) = eval_val_grad(&vg_raw_post, &q);
    assert!(lp1.is_finite() && (lp1 - lp2).abs() < 1e-12);
    for j in 0..p {
        assert!((g1[j] - g2[j]).abs() < 1e-12);
    }

    // Trusted checker defense-in-depth: forging a ThinQrWitness that rewrites vector-valued
    // `sum(X[g] * beta, P)` to `dot(Q_ast[g], theta)` MUST be rejected by `verify_certificate`!
    let pre = vg_model.to_constrained_density();
    let beta_decl = pre.state_vars[0].clone();
    let design_var = pre
        .data_vars
        .iter()
        .find(|v| v.name == "X")
        .expect("X data var")
        .id;
    let obs_dim = pre.dims.iter().find(|d| d.name == "N").expect("N dim").id;
    let pred_dim = pre.dims.iter().find(|d| d.name == "P").expect("P dim").id;
    let (pre_site, gather_idx) = pre
        .exprs
        .nodes()
        .iter()
        .enumerate()
        .find_map(|(idx, node)| {
            if let numenomics_model::ExprKind::Reduce {
                op: numenomics_model::ReduceOp::Sum,
                dims,
                arg,
            } = &node.kind
                && dims.as_slice() == [pred_dim]
                && let Some(numenomics_model::ExprKind::Map {
                    op: numenomics_model::MapOp::Mul,
                    args,
                }) = pre.exprs.get(*arg).map(|n| &n.kind)
            {
                let g_idx_e = args.iter().find_map(|&a| {
                    if let Some(numenomics_model::ExprKind::Gather { index, .. }) =
                        pre.exprs.get(a).map(|n| &n.kind)
                    {
                        Some(*index)
                    } else {
                        None
                    }
                })?;
                #[allow(clippy::cast_possible_truncation)]
                return Some((numenomics_model::ExprId(idx as u32), g_idx_e));
            }
            None
        })
        .expect("find vector-gather sum(X[g] * beta, P) site");
    let theta_var = numenomics_model::VarId(99);
    let jac_fid = numenomics_model::FactorId(99);
    let sp = beta_decl.span;
    let mut forged_post = pre.clone();
    forged_post.state_vars[0] = numenomics_model::VarDecl {
        id: theta_var,
        name: "beta_theta".to_owned(),
        ..beta_decl.clone()
    };
    let design_ref = forged_post.exprs.push(
        numenomics_model::ExprKind::Atom {
            atom: numenomics_model::Atom::Ref(design_var),
            dims: Vec::new(),
        },
        sp,
    );
    let q_ast_expr = forged_post.exprs.push(
        numenomics_model::ExprKind::Call {
            kernel: numenomics_model::KernelId::new(numenomics_model::THIN_QR_Q_AST_KERNEL),
            args: vec![design_ref],
        },
        sp,
    );
    let r_ast_inv_expr = forged_post.exprs.push(
        numenomics_model::ExprKind::Call {
            kernel: numenomics_model::KernelId::new(numenomics_model::THIN_QR_R_AST_INV_KERNEL),
            args: vec![design_ref],
        },
        sp,
    );
    let log_jac_expr = forged_post.exprs.push(
        numenomics_model::ExprKind::Call {
            kernel: numenomics_model::KernelId::new(
                numenomics_model::THIN_QR_LOG_ABS_DET_INV_KERNEL,
            ),
            args: vec![design_ref],
        },
        sp,
    );
    let theta_ref = forged_post.exprs.push(
        numenomics_model::ExprKind::Atom {
            atom: numenomics_model::Atom::Ref(theta_var),
            dims: Vec::new(),
        },
        sp,
    );
    let q_slice = forged_post.exprs.push(
        numenomics_model::ExprKind::Gather {
            source: q_ast_expr,
            dim: obs_dim,
            axis: 0,
            index: gather_idx,
        },
        sp,
    );
    let forged_site = forged_post.exprs.push(
        numenomics_model::ExprKind::Contract {
            inputs: vec![(q_slice, vec![0]), (theta_ref, vec![0])],
            output: Vec::new(),
        },
        sp,
    );
    let beta_init = forged_post.exprs.push(
        numenomics_model::ExprKind::Contract {
            inputs: vec![(r_ast_inv_expr, vec![0, 1]), (theta_ref, vec![1])],
            output: vec![0],
        },
        sp,
    );
    let mut beta_det = beta_decl;
    beta_det.kind = numenomics_model::VarKind::Deterministic;
    beta_det.init = Some(beta_init);
    forged_post.deterministic_vars.push(beta_det);
    forged_post.factors.push(numenomics_model::Factor {
        id: jac_fid,
        plates: Vec::new(),
        kind: numenomics_model::FactorKind::Potential {
            expr: log_jac_expr,
            scope: vec![design_var],
            role: numenomics_model::PotentialRole::Raw,
        },
        modifier: None,
        span: sp,
    });
    let forged_cert = numenomics_cert::RewriteCertificate::seal(
        RULE_THIN_QR,
        THEOREM_THIN_QR,
        pre.model_hash,
        pre.content_hash(),
        forged_post.content_hash(),
        numenomics_cert::CertWitness::ThinQr(numenomics_cert::ThinQrWitness {
            beta_var: pre.state_vars[0].id,
            theta_var,
            design_var,
            obs_dim,
            pred_dim,
            q_ast_expr,
            r_ast_inv_expr,
            jacobian_factor_id: jac_fid,
            rewritten_sites: vec![(pre_site, forged_site)],
        }),
    );
    assert!(
        numenomics_cert::verify_certificate(&pre, &forged_post, &forged_cert).is_err(),
        "verify_thin_qr MUST reject vector-valued gather index in rewritten_sites"
    );

    // 2. [R1 P2 #1] Captured parameter inside `ode_rk45` RHS driving `beta`'s prior scale in
    //    `potential(beta, tau) += normal_lpdf(beta, 0.0, sol[0, 0])` MUST trigger
    //    `ThinQrDeclineReason::HierarchicalPrior`!
    let ode_hier_src = r#"
module test.qr_r1_ode_hier

model ode_hier[N, P, seq Time, seq State = 1](
    X: real[N, P],
    y: real[N],
    y0: real[State],
    ts: real[Time]
) {
    tau: positive ~ half_normal(1.0)
    beta: real[P] ~ flat()
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y0, 0.0, ts) with |t, z| {
        vec_like(z, tau * z[0])
    }
    potential(beta, tau) += normal_lpdf(beta, 0.0, sol[0, 0])
    potential(beta, sigma) += normal_lpdf(y, X @ beta, sigma)
}
"#;
    let ode_model = parse_model(ode_hier_src, "ode_hier");
    let ode_bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("P", p)
        .with_dim("Time", 2)
        .with_reals("X", x_corr)
        .with_reals("y", vec![0.1; n])
        .with_reals("y0", vec![1.0])
        .with_reals("ts", vec![0.5, 1.0]);
    let ode_plan = compile_plan_with_data(&ode_model, CompileOptions::default(), &ode_bound)
        .expect("compile ode_hier");
    assert!(
        ode_plan.thin_qr_rewrites.is_empty(),
        "ODE-captured hierarchical prior parameter `tau` MUST decline Thin-QR"
    );
    let declined_hier = ode_plan.decisions.iter().any(|d| {
        d.rule.0 == RULE_THIN_QR
            && d.status == numenomics_model::DecisionStatus::Skipped
            && d.reason.contains("hierarchical")
    });
    assert!(
        declined_hier,
        "expected ThinQrDeclineReason::HierarchicalPrior decision for ODE-captured tau, got: {:?}",
        ode_plan.decisions
    );
}

// ============================================================================
// 9. HOSTILE GATE SHARD 2 REGRESSIONS (P0-1, P0-2, P0-3, P0-4)
// ============================================================================

#[test]
fn hostile_gate_p0_1_nested_partial_center_plate_indexed_loc_and_scale_and_tamper_controls() {
    // Shard 2's nested hierarchical model `nested_pc[H, J]` with plate-indexed `loc = v[h[j]]`
    // and plate-indexed `scale = tau_u[h[j]]` so `vectorize_plate_expr` creates fresh `ExprId`s
    // distinct from BOTH `w.loc` and `w.scale`.
    let src = r#"
module test.nested_pc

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
    let model = parse_model(src, "nested_pc");
    let h_map = [0_usize, 0, 1, 1, 2, 2];
    let j_map = [0_usize, 0, 1, 2, 2, 3, 4, 4, 5, 5, 0, 3];
    let y = vec![1_i64, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1];
    let bound = BoundData::new()
        .with_dim("H", 3)
        .with_dim("J", 6)
        .with_dim("N", y.len())
        .with_indices("h", &h_map)
        .with_indices("j_idx", &j_map)
        .with_ints("y", y);

    let plan =
        compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("compile nested");
    assert!(
        plan.partial_centerings
            .iter()
            .any(|pc| pc.centered_name == "u"),
        "expected PartialCenter on plate-indexed child `u`, got {:?}",
        plan.partial_centerings
            .iter()
            .map(|p| &p.centered_name)
            .collect::<Vec<_>>()
    );
    plan.replay_certificates()
        .expect("nested_pc replay_certificates must pass");
    let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind nested_pc");
    let q = vec![0.1_f64; post.layout().total_dim];
    let (lp, grad) = eval_val_grad(&post, &q);
    assert!(lp.is_finite() && grad.iter().all(|g| g.is_finite()));

    // Tamper controls on PartialCenterRewrite: mutating `loc`, `scale`, or `reconstruct` MUST fail!
    let u_idx = plan
        .partial_centerings
        .iter()
        .position(|pc| pc.centered_name == "u")
        .expect("u pc");
    let mut bad_loc = plan.clone();
    bad_loc.partial_centerings[u_idx].loc = numenomics_model::ExprId(0);
    assert!(bad_loc.replay_certificates().is_err());

    let mut bad_scale = plan.clone();
    bad_scale.partial_centerings[u_idx].scale = numenomics_model::ExprId(0);
    assert!(bad_scale.replay_certificates().is_err());

    let mut bad_recon = plan;
    bad_recon.partial_centerings[u_idx].rewrite.reconstruct = numenomics_model::Kernel::identity();
    assert!(bad_recon.replay_certificates().is_err());
}

#[test]
fn hostile_gate_p0_2_helmert_plus_pass4_conjugate_multi_obs_and_dynamic_block() {
    // 1. HelmertCollapse + NonGaussianConjugate (Gamma-Poisson)
    let conj_src = r#"
module test.hc_conj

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
    assert!(
        conj_plan.helmert_collapses.is_empty(),
        "HelmertCollapse must not collapse (mu, u) referenced by Pass 4 Conjugate"
    );
    conj_plan.replay_certificates().expect("replay hc_conj");
    let conj_post = ReducedPosterior::bind(conj_plan, &conj_bound).expect("bind hc_conj");
    let (lp, g) = eval_val_grad(&conj_post, &vec![0.1; conj_post.layout().total_dim]);
    assert!(lp.is_finite() && g.iter().all(|v| v.is_finite()));

    // 2. HelmertCollapse + MultiObs
    let mo_src = r#"
module test.hc_multi_obs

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
    assert!(
        mo_plan.helmert_collapses.is_empty(),
        "HelmertCollapse must not collapse (mu, u) referenced by Pass 4 MultiObs"
    );
    mo_plan.replay_certificates().expect("replay hc_multi_obs");
    let mo_post = ReducedPosterior::bind(mo_plan, &mo_bound).expect("bind hc_multi_obs");
    let (lp, g) = eval_val_grad(&mo_post, &vec![0.1; mo_post.layout().total_dim]);
    assert!(lp.is_finite() && g.iter().all(|v| v.is_finite()));

    // 3. HelmertCollapse + heteroscedastic DynamicBlock
    let db_src = r#"
module test.hc_dyn_block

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
    assert!(
        db_plan.helmert_collapses.is_empty(),
        "HelmertCollapse must not collapse (mu_s, u_s) referenced by Pass 4 DynamicBlock"
    );
    db_plan.replay_certificates().expect("replay hc_dyn_block");

    // [P0-4] Mutating DynamicBlock `rewrite.reconstruct` to `Kernel::identity()` MUST be rejected!
    let mut forged_db = db_plan.clone();
    forged_db.dynamic_block_eliminations[0].rewrite.reconstruct =
        numenomics_model::Kernel::identity();
    assert!(
        forged_db.replay_certificates().is_err(),
        "verify_dynamic_block_wrapper_matches_cert MUST reject mutated Kernel::identity() reconstruct"
    );
    assert!(ReducedPosterior::bind(forged_db, &db_bound).is_err());

    let db_post = ReducedPosterior::bind(db_plan, &db_bound).expect("bind hc_dyn_block");
    let (lp, g) = eval_val_grad(&db_post, &vec![0.1; db_post.layout().total_dim]);
    assert!(lp.is_finite() && g.iter().all(|v| v.is_finite()));
}

#[test]
fn hostile_gate_p0_3_helmert_ode_rhs_capture_declines_unsound_collapse() {
    let src = r#"
module test.helmert_ode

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
    let model = parse_model(src, "helmert_ode");
    let bound = BoundData::new()
        .with_dim("G", 4)
        .with_dim("Time", 2)
        .with_reals("y", vec![0.2, -0.1, 0.5, 0.3])
        .with_reals("y0", vec![1.0])
        .with_reals("ts", vec![0.5, 1.0]);

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile helmert_ode");
    assert!(
        plan.helmert_collapses.is_empty(),
        "HelmertCollapse MUST decline when ode_rk45 RHS captures standalone `mu`"
    );
    plan.replay_certificates().expect("replay helmert_ode");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind helmert_ode");
    let (lp, g) = eval_val_grad(&post, &vec![0.1; post.layout().total_dim]);
    assert!(lp.is_finite() && g.iter().all(|v| v.is_finite()));
}

#[test]
fn astra_r1_p1_3_helmert_surviving_potential_scope_rewritten_and_verified() {
    let src = r#"
module test.helmert_surviving_potential

model helmert_pot[G](y: real[G]) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G {
        u[g]: real ~ normal(0.0, sigma)
    }
    plate g in G {
        potential(mu, u) += normal_lpdf(y[g], mu + u[g], 1.0)
    }
}
"#;
    let model = parse_model(src, "helmert_pot");
    let bound = BoundData::new()
        .with_dim("G", 4)
        .with_reals("y", vec![0.3, -0.4, 0.8, 0.1]);
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile helmert_pot");
    assert_eq!(plan.helmert_collapses.len(), 1);
    let hc = &plan.helmert_collapses[0];
    assert!(hc.non_centered_zs);
    // Surviving potential factor scope must exclude deleted (mu, u) and include (mu_eff, u_zs, sigma).
    let sigma_var = plan
        .post_constrained
        .state_vars
        .iter()
        .find(|v| v.name == "sigma")
        .expect("sigma state var")
        .id;
    let surviving_pot = plan
        .post_constrained
        .factors
        .iter()
        .find(|f| {
            f.id != hc.collapsed_prior_factor
                && matches!(f.kind, numenomics_model::FactorKind::Potential { .. })
        })
        .expect("surviving potential factor");
    let numenomics_model::FactorKind::Potential { scope, .. } = &surviving_pot.kind else {
        unreachable!();
    };
    assert!(!scope.contains(&hc.intercept_var));
    assert!(!scope.contains(&hc.group_var));
    assert!(scope.contains(&hc.mu_eff_var));
    assert!(scope.contains(&hc.u_zs_var));
    assert!(scope.contains(&sigma_var));
    plan.replay_certificates()
        .expect("helmert surviving potential replay_certificates must pass");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind helmert_pot");
    let (lp, g) = eval_val_grad(&post, &vec![0.1; post.layout().total_dim]);
    assert!(lp.is_finite() && g.iter().all(|v| v.is_finite()));
}

#[test]
#[allow(clippy::too_many_lines)]
fn shared_v010_production_gates_agree_with_real_pass_admission_and_decline() {
    use numenomics_cert::{
        ConjugateCollapseInput, ConjugatePair, GpKernelKind, HelmertCollapseInput,
        KroneckerGpInput, PartialCenteringInput, ThinQrInput,
    };
    use numenomics_passes::{
        check_conjugate_collapse_production_gate, check_helmert_collapse_production_gate,
        check_kronecker_gp_production_gate, check_partial_centering_production_gate,
        check_thin_qr_production_gate,
    };

    // 1. Helmert G=0 & G=1 parity: both production pass and shared DiffRef gate decline G<2,
    //    and both admit G=2.
    let helmert_g0_gate = check_helmert_collapse_production_gate(&HelmertCollapseInput {
        n_groups: 0,
        gaussian_intercept_prior: true,
        gaussian_group_prior: true,
        additive_with_intercept: true,
        isolated_from_other_factors: true,
        support_bounds_ref_group: false,
    });
    assert!(!helmert_g0_gate.admitted);
    assert_eq!(helmert_g0_gate.reduced_dim, 0);

    let helmert_g1_gate = check_helmert_collapse_production_gate(&HelmertCollapseInput {
        n_groups: 1,
        gaussian_intercept_prior: true,
        gaussian_group_prior: true,
        additive_with_intercept: true,
        isolated_from_other_factors: true,
        support_bounds_ref_group: false,
    });
    assert!(!helmert_g1_gate.admitted);
    assert_eq!(helmert_g1_gate.reduced_dim, 1);

    let helmert_g2_gate = check_helmert_collapse_production_gate(&HelmertCollapseInput {
        n_groups: 2,
        gaussian_intercept_prior: true,
        gaussian_group_prior: true,
        additive_with_intercept: true,
        isolated_from_other_factors: true,
        support_bounds_ref_group: false,
    });
    assert!(helmert_g2_gate.admitted);
    assert_eq!(helmert_g2_gate.reduced_dim, 1);

    let h_g1_model = parse_model(
        r#"
module test.gate_helmert_g1
model gate_helmert_g1[G = 1, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G { u[g]: real ~ normal(0.0, sigma) }
    plate i in N { observe y[i] ~ bernoulli_logit(mu + u[group[i]]) }
}
"#,
        "gate_helmert_g1",
    );
    let h_g2_model = parse_model(
        r#"
module test.gate_helmert_g2
model gate_helmert_g2[G = 2, N](group: index[G][N], y: int[N]) {
    mu: real ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.0)
    plate g in G { u[g]: real ~ normal(0.0, sigma) }
    plate i in N { observe y[i] ~ bernoulli_logit(mu + u[group[i]]) }
}
"#,
        "gate_helmert_g2",
    );
    assert!(
        compile_plan(&h_g1_model, CompileOptions::default())
            .expect("g1")
            .helmert_collapses
            .is_empty()
    );
    assert_eq!(
        compile_plan(&h_g2_model, CompileOptions::default())
            .expect("g2")
            .helmert_collapses
            .len(),
        1
    );

    // 2. Conjugate collapse: modified observation declines in both production and shared gate.
    let conj_mod_gate = check_conjugate_collapse_production_gate(&ConjugateCollapseInput {
        pair: ConjugatePair::GammaPoisson,
        group_count: 1,
        latent_dim: 1,
        has_factor_modifiers: true,
        isolated_fiber: true,
        hyperparams_positive: true,
        obs_in_domain: true,
        support_bounds_ref_latent: false,
    });
    assert!(!conj_mod_gate.admitted);
    let conj_mod_model = parse_model(
        r#"
module test.gate_conj_mod
model gate_conj_mod(y: int) {
    a: positive ~ gamma(2.0, 1.0)
    b: positive ~ gamma(2.0, 1.0)
    lam: positive ~ gamma(a, b)
    observe y ~ poisson(lam) | weight(2.0)
}
"#,
        "gate_conj_mod",
    );
    assert!(
        compile_plan(&conj_mod_model, CompileOptions::default())
            .expect("conj_mod")
            .conjugate_eliminations
            .is_empty()
    );

    // 3. Partial centering: out-of-range alpha rejected by both shared gate and production pass.
    assert!(!check_partial_centering_production_gate(
        &PartialCenteringInput {
            alpha_num: 2,
            alpha_den: 1,
            gaussian_parent: true,
            scale_positive: true,
            support_bounds_ref_var: false,
        }
    ));
    let pc_model = parse_model(
        r#"
module test.gate_pc
model gate_pc[G = 3](y: real[G]) {
    mu: real ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    plate g in G {
        theta[g]: real ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], 1.0)
    }
}
"#,
        "gate_pc",
    );
    let pc_pre = pc_model.to_constrained_density();
    assert!(partial_center_one_with_alphas(&pc_pre, &[], &[], &[1.5]).is_err());
    assert!(partial_center_one_with_alphas(&pc_pre, &[], &[], &[-0.1]).is_err());
    assert!(
        partial_center_one_with_alphas(&pc_pre, &[], &[], &[0.5])
            .expect("alpha=0.5")
            .is_some()
    );

    // 4. Thin-QR: rank-deficient & N < P designs rejected by both shared gate and production pass.
    assert!(!check_thin_qr_production_gate(&ThinQrInput {
        n_obs: 1,
        n_pred: 1,
        data_only_design: true,
        r_nonsingular: true,
        linear_predictor_only: true,
        scaled_stan_qr: true,
    }));
    assert!(stan_scaled_thin_qr(&[1.0], 1, 1, ThinQrConfig::default()).is_err());

    // 5. Kronecker GP: Periodic kernel with non-positive period rejected by both shared gate & pass.
    assert!(!check_kronecker_gp_production_gate(&KroneckerGpInput {
        n1: 3,
        n2: 3,
        total_obs: 9,
        kernel1: GpKernelKind::Periodic,
        kernel2: GpKernelKind::Rbf,
        hyperparams_positive: true,
        noise_positive: true,
        period_positive1: false,
        period_positive2: true,
    }));
    let kron_bad_period = parse_model(
        r#"
module test.gate_kron_period
model gate_kron_period[N1 = 3, N2 = 3](x1: real[N1], x2: real[N2], y: real[N1, N2]) {
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ half_normal(1.0)
    period_raw: real ~ normal(0.0, 1.0)
    sigma: positive ~ half_normal(1.0)
    f: real[N1, N2] ~ mv_normal(0.0, kron(periodic(x1, alpha, ell, period_raw), rbf(x2, alpha, ell)))
    plate i in N1 {
        plate j in N2 {
            observe y[i, j] ~ normal(f[i, j], sigma)
        }
    }
}
"#,
        "gate_kron_period",
    );
    assert!(
        compile_plan(&kron_bad_period, CompileOptions::default())
            .expect("kron_bad_period")
            .kronecker_gp_eliminations
            .is_empty()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn helmert_zero_mean_six_nations_rugby_and_model_graph_zero_opaque_leaves() {
    let rugby_src = r#"
model v09_six_nations_rugby[N, seq T = 6](
    home_idx: index[T][N],
    away_idx: index[T][N],
    home_score: int[N],
    away_score: int[N]
) {
    home ~ normal(0.0, 1.0)
    sd_att: positive ~ half_normal(2.0)
    sd_def: positive ~ half_normal(2.0)
    intercept ~ normal(3.0, 1.0)

    atts_star: real[T] ~ normal(0.0, sd_att)
    defs_star: real[T] ~ normal(0.0, sd_def)

    atts = atts_star - mean(atts_star)
    defs = defs_star - mean(defs_star)

    plate g in N {
        observe home_score[g] ~ poisson_log(intercept + home + atts[home_idx[g]] + defs[away_idx[g]])
        observe away_score[g] ~ poisson_log(intercept + atts[away_idx[g]] + defs[home_idx[g]])
    }
}
"#;
    let model = parse_model(rugby_src, "v09_six_nations_rugby");
    let bound = BoundData::new()
        .with_dim("N", 12)
        .with_dim("T", 6)
        .with_indices("home_idx", &[0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 3, 5])
        .with_indices("away_idx", &[1, 2, 3, 4, 5, 0, 2, 4, 0, 3, 5, 1])
        .with_ints(
            "home_score",
            vec![24, 18, 29, 12, 21, 15, 31, 19, 22, 16, 20, 27],
        )
        .with_ints(
            "away_score",
            vec![15, 22, 14, 25, 17, 28, 12, 16, 20, 23, 18, 11],
        );

    // Data-informed compile eliminates both dead means (16 -> 14) with centered u_zs.
    let plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
        .expect("compile rugby with data");
    assert_eq!(plan.helmert_zero_means.len(), 2);
    assert!(plan.helmert_collapses.is_empty());
    assert!(plan.partial_centerings.is_empty());
    assert!(plan.non_centerings.is_empty());
    for hz in &plan.helmert_zero_means {
        assert_eq!(
            hz.certificate.rule_id,
            numenomics_passes::RULE_HELMERT_ZERO_MEAN
        );
        assert_eq!(
            hz.certificate.theorem,
            numenomics_passes::THEOREM_HELMERT_ZERO_MEAN
        );
        assert!(
            !hz.non_centered_zs,
            "strong-data rugby should keep centered u_zs"
        );
    }
    plan.replay_certificates()
        .expect("replay rugby certificates");

    let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind rugby");
    assert_eq!(post.layout().total_dim, 14, "expected 16 -> 14 reduced dim");

    // Verify L2 ModelGraph lowers cleanly with 0 opaque leaves and exact val/grad parity!
    let mg = post
        .build_model_graph(&bound, "num")
        .expect("v09_six_nations_rugby must build native ModelGraph");
    assert_eq!(mg.dim, 14);
    let opaque_count = mg
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                numenomics_ir::graph::FactorKind::OpaqueLeaf(_)
                    | numenomics_ir::graph::FactorKind::CompiledOpaque(_)
            )
        })
        .count();
    assert_eq!(
        opaque_count, 0,
        "v09_six_nations_rugby must lower with 0 opaque leaves"
    );
    let cd = mg
        .compile_density()
        .expect("v09_six_nations_rugby ModelGraph must compile cleanly to L2 CompiledDensity");
    let q: Vec<f64> = (0..14).map(|i| 0.13 * (f64::from(i) - 6.5) * 0.1).collect();
    let (lp_post, g_post) = eval_val_grad(&post, &q);
    let mut g_cd = vec![0.0; 14];
    let mut cd_scratch = numenomics_ir::DensityScratch::default();
    let lp_cd = cd.log_density_grad(&q, &mut g_cd, &mut cd_scratch);
    assert!(
        (lp_post - lp_cd).abs() < 1e-11 * (1.0 + lp_post.abs()),
        "L2 CompiledDensity lp mismatch: post={lp_post} cd={lp_cd}"
    );
    for (i, (&gp, &gc)) in g_post.iter().zip(&g_cd).enumerate() {
        assert!(
            (gp - gc).abs() < 1e-10 * (1.0 + gp.abs()),
            "L2 CompiledDensity grad[{i}] mismatch: post={gp} cd={gc}"
        );
    }

    // Data-less compile also eliminates both dead means (16 -> 14, non-centered u_zs for safety)
    // and still lowers cleanly to L2 ModelGraph with 0 opaque leaves!
    let plan_nodata = compile_plan(&model, CompileOptions::default()).expect("compile nodata");
    assert_eq!(plan_nodata.helmert_zero_means.len(), 2);
    assert!(
        plan_nodata
            .helmert_zero_means
            .iter()
            .all(|h| h.non_centered_zs)
    );
    plan_nodata
        .replay_certificates()
        .expect("replay nodata certs");
    let post_nodata = ReducedPosterior::bind(plan_nodata, &bound).expect("bind nodata");
    assert_eq!(post_nodata.layout().total_dim, 14);
    let mg_nodata = post_nodata
        .build_model_graph(&bound, "num")
        .expect("nodata rugby must build native ModelGraph");
    let opaque_nodata = mg_nodata
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(
                f.kind,
                numenomics_ir::graph::FactorKind::OpaqueLeaf(_)
                    | numenomics_ir::graph::FactorKind::CompiledOpaque(_)
            )
        })
        .count();
    assert_eq!(opaque_nodata, 0);
    let _ = mg_nodata
        .compile_density()
        .expect("nodata rugby ModelGraph must compile cleanly");
}

#[test]
#[allow(clippy::too_many_lines)]
fn helmert_zero_mean_variants_cross_pass_and_tamper_hygiene() {
    // 1. Inline `u[i] - mean(u)` and `u - sum(u) / K` and negated `mean(u) - u[i]` + surviving Potential.
    let variants_src = r#"
model hzm_variants[K = 4](y1: real[K], y2: real[K], y3: real[K]) {
    u1: real[K] ~ normal(0.0, 1.5)
    u2: real[K] ~ normal(0.0, 2.0)
    sigma3: positive ~ half_normal(1.0)
    u3: real[K] ~ normal(0.0, sigma3)
    plate k in K {
        observe y1[k] ~ normal(u1[k] - mean(u1), 0.5)
        observe y2[k] ~ normal(u2[k] - sum(u2) / 4.0, 0.5)
        potential(u3) += normal_lpdf(y3[k], mean(u3) - u3[k], 0.5)
    }
}
"#;
    let m = parse_model(variants_src, "hzm_variants");
    let b = BoundData::new()
        .with_reals("y1", vec![0.4, -0.2, 0.7, -0.9])
        .with_reals("y2", vec![-0.3, 0.5, 0.1, -0.3])
        .with_reals("y3", vec![0.2, 0.1, -0.4, 0.1]);
    let plan = compile_plan(&m, CompileOptions::default()).expect("compile variants");
    assert_eq!(plan.helmert_zero_means.len(), 3);
    plan.replay_certificates().expect("replay variants certs");
    let post = ReducedPosterior::bind(plan.clone(), &b).expect("bind variants");
    assert_eq!(post.layout().total_dim, 1 + 3 * 3); // sigma3 + 3*(4-1) = 10

    // Wrapper tamper checks: mutating `reconstruct` or `non_centered_zs` MUST fail both
    // `replay_certificates()` and `ReducedPosterior::bind`.
    let mut forged_recon = plan.clone();
    forged_recon.helmert_zero_means[0].rewrite.reconstruct = numenomics_model::Kernel::identity();
    assert!(forged_recon.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(forged_recon, &b).is_err());

    let mut forged_nc = plan.clone();
    forged_nc.helmert_zero_means[0].non_centered_zs =
        !forged_nc.helmert_zero_means[0].non_centered_zs;
    assert!(forged_nc.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(forged_nc, &b).is_err());

    // Ablation flag cleanly disables standalone dead-mean elimination.
    let ablated = compile_plan(
        &m,
        CompileOptions::default()
            .with_ablated_pass(numenomics_passes::AblatablePass::HelmertZeroMean),
    )
    .expect("compile ablated");
    assert!(ablated.helmert_zero_means.is_empty());

    // 2. Co-occurrence: HelmertCollapse + HelmertZeroMean + NonCenter/PartialCenter in one model.
    let cooccur_src = r#"
model hzm_cooccur[G = 4, N](g: index[G][N], y: int[N]) {
    mu ~ normal(0.0, 3.0)
    sd_w: positive ~ half_normal(1.5)
    sd_u: positive ~ half_normal(1.5)
    sd_v: positive ~ half_normal(1.5)
    w: real[G] ~ normal(0.0, sd_w)
    u: real[G] ~ normal(0.0, sd_u)
    u_c = u - mean(u)
    plate k in G {
        v[k] ~ normal(u_c[k], sd_v)
    }
    plate i in N {
        observe y[i] ~ poisson_log(mu + w[g[i]] + v[g[i]])
    }
}
"#;
    let cm = parse_model(cooccur_src, "hzm_cooccur");
    let cb = BoundData::new()
        .with_dim("G", 4)
        .with_dim("N", 8)
        .with_indices("g", &[0, 0, 1, 1, 2, 2, 3, 3])
        .with_ints("y", vec![2, 3, 1, 0, 4, 3, 2, 1]);
    let cplan =
        compile_plan_with_data(&cm, CompileOptions::default(), &cb).expect("compile cooccur");
    assert_eq!(cplan.helmert_collapses.len(), 1);
    assert_eq!(cplan.helmert_zero_means.len(), 1);
    assert_eq!(cplan.partial_centerings.len(), 1);
    cplan.replay_certificates().expect("replay cooccur");
    let cpost = ReducedPosterior::bind(cplan, &cb).expect("bind cooccur");
    // Original: mu(1) + sd_w(1) + sd_u(1) + sd_v(1) + w(4) + u(4) + v(4) = 16 -> 14
    assert_eq!(cpost.layout().total_dim, 14);
}

#[test]
fn helmert_zero_mean_fail_closed_negatives_and_dedicated_gate() {
    use numenomics_passes::{
        HelmertZeroMeanInput, check_helmert_collapse_production_gate,
        check_helmert_zero_mean_production_gate,
    };

    // Dedicated production gate truth table (independent of DiffRef.checkHelmertCollapse).
    let base = HelmertZeroMeanInput {
        n_groups: 6,
        isotropic_zero_mean_gaussian_prior: true,
        has_centered_diff_use: true,
        all_uses_centered_diff: true,
        support_bounds_ref_group: false,
        positive_scalar_scale: true,
    };
    let ok = check_helmert_zero_mean_production_gate(&base);
    assert!(ok.admitted && ok.reduced_dim == 5);
    for bad in [
        HelmertZeroMeanInput {
            n_groups: 1,
            ..base
        },
        HelmertZeroMeanInput {
            isotropic_zero_mean_gaussian_prior: false,
            ..base
        },
        HelmertZeroMeanInput {
            has_centered_diff_use: false,
            ..base
        },
        HelmertZeroMeanInput {
            all_uses_centered_diff: false,
            ..base
        },
        HelmertZeroMeanInput {
            support_bounds_ref_group: true,
            ..base
        },
        HelmertZeroMeanInput {
            positive_scalar_scale: false,
            ..base
        },
    ] {
        let v = check_helmert_zero_mean_production_gate(&bad);
        assert!(!v.admitted && v.reduced_dim == bad.n_groups);
    }
    // Sanity check that intercept-collapse DiffRef gate remains unchanged (`pudding@8c71b251`).
    assert!(
        !check_helmert_collapse_production_gate(&numenomics_cert::HelmertCollapseInput {
            n_groups: 6,
            gaussian_intercept_prior: false,
            gaussian_group_prior: true,
            additive_with_intercept: false,
            isolated_from_other_factors: true,
            support_bounds_ref_group: false,
        })
        .admitted
    );

    let cases: &[(&str, &str)] = &[
        (
            "neg_k1",
            r#"
model neg_k1[K = 1](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k], 1.0) }
}
"#,
        ),
        (
            "neg_nz",
            r#"
model neg_nz[K = 4](y: real[K]) {
    u: real[K] ~ normal(1.0, 1.0)
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k], 1.0) }
}
"#,
        ),
        (
            "neg_direct",
            r#"
model neg_direct[K = 4](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k] + 0.1 * u[k], 1.0) }
}
"#,
        ),
        (
            "neg_mean_det",
            r#"
model neg_mean_det[K = 4](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_bar = mean(u)
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k] + 0.0 * u_bar, 1.0) }
}
"#,
        ),
        (
            "neg_pot",
            r#"
model neg_pot[K = 4](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    potential(u) += -0.01 * sum(u) * sum(u)
    plate k in K { observe y[k] ~ normal(u_c[k], 1.0) }
}
"#,
        ),
        (
            "neg_bound",
            r#"
model neg_bound[seq K = 4](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    z: lower(u[0]) ~ normal(0.0, 1.0)
    plate k in K { observe y[k] ~ normal(u_c[k] + z, 1.0) }
}
"#,
        ),
        (
            "neg_vec_sigma",
            r#"
model neg_vec_sigma[K = 4](y: real[K]) {
    sigma: positive[K] ~ half_normal(1.0)
    plate k in K {
        u[k]: real ~ normal(0.0, sigma[k])
    }
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k], 1.0) }
}
"#,
        ),
        (
            "neg_ode",
            r#"
model neg_ode[seq K = 4, seq Time = 2, seq State = 1](y: real[K], y0: real[State], ts: real[Time]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    sol = ode_rk45(y0, 0.0, ts) with |t, z| {
        vec_like(z, -exp(u[0]) * z[0])
    }
    plate k in K { observe y[k] ~ normal(u_c[k] + sol[0, 0], 1.0) }
}
"#,
        ),
    ];

    for (label, src) in cases {
        let model = parse_model(src, label);
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile {label} failed: {e}"));
        assert!(
            plan.helmert_zero_means.is_empty(),
            "negative case `{label}` MUST decline helmert_zero_mean"
        );
    }

    // Dynamic `K = 1` with bound data declines via `n_groups >= 2` gate.
    let dyn_src = r#"
model neg_dyn_k1[K](y: real[K]) {
    u: real[K] ~ normal(0.0, 1.0)
    u_c = u - mean(u)
    plate k in K { observe y[k] ~ normal(u_c[k], 1.0) }
}
"#;
    let dyn_model = parse_model(dyn_src, "neg_dyn_k1");
    let dyn_bound = BoundData::new().with_dim("K", 1).with_reals("y", vec![0.5]);
    let dyn_plan = compile_plan_with_data(&dyn_model, CompileOptions::default(), &dyn_bound)
        .expect("compile dyn k1");
    assert!(
        dyn_plan.helmert_zero_means.is_empty(),
        "dynamic K=1 must decline helmert_zero_mean"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn helmert_zero_mean_astra_r1_bijectors_dims_dynamic_k_and_scale_validation() {
    use numenomics_model::{
        Atom, BijectorKind, BijectorTerm, DecisionStatus, Dtype, ExprKind, Posterior, SourceSpan,
        Stage, Support, Ty, VarDecl, VarId, VarKind,
    };
    use numenomics_passes::{
        CoordinateSpace, derive_bijectors, helmert_zero_mean_one_with_reserved,
    };

    let src = r#"
model hzm_r1[K](y: real[K]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(1.5)
    u: real[K] ~ normal(0.0, sigma)
    u_c = u - mean(u)
    plate k in K {
        observe y[k] ~ normal(mu + u_c[k], 1.0)
    }
}
"#;
    let model = parse_model(src, "hzm_r1");
    let bound_k4 = BoundData::new()
        .with_dim("K", 4)
        .with_reals("y", vec![0.3, -0.5, 0.8, -0.2]);

    // 1. P1 #1: Tampered `plan.bijectors` (removed, replaced, duplicate `u_zs` bijectors)
    //    MUST be rejected by BOTH `plan.replay_certificates()` and `ReducedPosterior::bind`.
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile opt=6");
    assert_eq!(plan.helmert_zero_means.len(), 1);
    let u_zs_var = plan.helmert_zero_means[0].u_zs_var;
    let plate_dim = plan.helmert_zero_means[0].plate_dim;

    // 1a. Removed `u_zs` bijector.
    let mut removed = plan.clone();
    removed.bijectors.retain(|bt| bt.var != u_zs_var);
    removed
        .unconstrained
        .jacobians
        .retain(|bt| bt.var != u_zs_var);
    assert!(
        removed.replay_certificates().is_err(),
        "removed u_zs bijector MUST fail replay_certificates"
    );
    assert!(
        ReducedPosterior::bind(removed, &bound_k4).is_err(),
        "removed u_zs bijector MUST fail bind"
    );

    // 1b. Replaced `u_zs` bijector (`ZeroSum` -> `Identity` and `Simplex`).
    for replacement in [
        BijectorKind::Identity,
        BijectorKind::Simplex { dim: plate_dim },
    ] {
        let mut replaced = plan.clone();
        for bt in &mut replaced.bijectors {
            if bt.var == u_zs_var {
                bt.bijector = replacement.clone();
            }
        }
        for bt in &mut replaced.unconstrained.jacobians {
            if bt.var == u_zs_var {
                bt.bijector = replacement.clone();
            }
        }
        assert!(
            replaced.replay_certificates().is_err(),
            "replaced u_zs bijector ({replacement:?}) MUST fail replay_certificates"
        );
        assert!(
            ReducedPosterior::bind(replaced, &bound_k4).is_err(),
            "replaced u_zs bijector ({replacement:?}) MUST fail bind"
        );
    }

    // 1c. Duplicate `u_zs` bijector entry (appending an extra `Identity` or `ZeroSum` term).
    for dup_kind in [
        BijectorKind::Identity,
        BijectorKind::ZeroSum { dim: plate_dim },
    ] {
        let mut dup = plan.clone();
        dup.bijectors.push(BijectorTerm {
            var: u_zs_var,
            bijector: dup_kind.clone(),
            span: SourceSpan::SYNTHETIC,
        });
        assert!(
            dup.replay_certificates().is_err(),
            "duplicate u_zs bijector ({dup_kind:?}) MUST fail replay_certificates"
        );
        assert!(
            ReducedPosterior::bind(dup, &bound_k4).is_err(),
            "duplicate u_zs bijector ({dup_kind:?}) MUST fail bind"
        );
    }

    // 1d. Direct `optimize = 5` compilation/binding: Pass 5 fires `helmert_zero_mean` without
    //     Pass 6 bijectors (`coordinates == Constrained`); both `replay_certificates()` and
    //     direct `ReducedPosterior::bind` MUST fail closed until Pass 6 charts are attached.
    let plan_opt5 = compile_plan(
        &model,
        CompileOptions {
            optimize: 5,
            ..CompileOptions::default()
        },
    )
    .expect("compile opt=5");
    assert_eq!(plan_opt5.helmert_zero_means.len(), 1);
    assert_eq!(plan_opt5.coordinates, CoordinateSpace::Constrained);
    assert_eq!(plan_opt5.bijectors.len(), 0);
    assert!(
        plan_opt5.replay_certificates().is_err(),
        "direct optimize=5 plan with HelmertZeroMean MUST fail replay_certificates without Pass 6 charts"
    );
    assert!(
        ReducedPosterior::bind(plan_opt5.clone(), &bound_k4).is_err(),
        "direct optimize=5 plan with HelmertZeroMean MUST fail bind without Pass 6 charts"
    );
    // Applying Pass 6 charts restores the exact ZeroSum bijector and succeeds cleanly.
    let mut plan_charted = plan_opt5;
    let bijectors = derive_bijectors(&plan_charted.post_constrained);
    plan_charted.unconstrained = plan_charted
        .post_constrained
        .clone()
        .into_unconstrained(bijectors.clone());
    plan_charted.bijectors = bijectors;
    plan_charted.coordinates = CoordinateSpace::Unconstrained;
    plan_charted
        .replay_certificates()
        .expect("charted opt=5 plan must pass replay_certificates");
    let post_charted =
        ReducedPosterior::bind(plan_charted, &bound_k4).expect("charted opt=5 plan must bind");
    assert_eq!(post_charted.layout().total_dim, 5); // mu(1) + sigma(1) + u_zs(3)

    // 2. P1 #2: Production pass MUST reject an adversarial `Density<Constrained>` containing
    //    an uncentered `Atom::Ref(u)` with nonempty `dims` metadata.
    let mut adv_pre = model.to_constrained_density();
    let u_var = adv_pre
        .state_vars
        .iter()
        .find(|v| v.name == "u")
        .expect("u decl")
        .id;
    let k_dim = adv_pre
        .dims
        .iter()
        .find(|d| d.name == "K")
        .expect("K dim")
        .id;
    let bad_u_ref = adv_pre.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(u_var),
            dims: vec![k_dim],
        },
        SourceSpan::SYNTHETIC,
    );
    let next_vid = VarId(
        adv_pre
            .state_vars
            .iter()
            .chain(&adv_pre.data_vars)
            .chain(&adv_pre.deterministic_vars)
            .map(|v| v.id.0)
            .max()
            .unwrap_or(0)
            + 1,
    );
    adv_pre.deterministic_vars.push(VarDecl {
        id: next_vid,
        name: "u_nonempty_dims_leak".into(),
        kind: VarKind::Deterministic,
        ty: Ty {
            dtype: Dtype::Real,
            dims: vec![k_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        init: Some(bad_u_ref),
        span: SourceSpan::SYNTHETIC,
    });
    let mut adv_decisions = Vec::new();
    let adv_res = helmert_zero_mean_one_with_reserved(&adv_pre, &[], &[], &mut adv_decisions)
        .expect("pass should decline cleanly");
    assert!(
        adv_res.is_none(),
        "helmert_zero_mean pass MUST decline when uncentered Atom::Ref(u) has nonempty dims"
    );
    assert!(
        adv_decisions
            .iter()
            .any(|d| d.status == DecisionStatus::Refused),
        "expected Refused decision for adversarial nonempty-dims uncentered Atom::Ref(u)"
    );

    // 3. P1 #3: Dynamic `K = 0` and `K = 1` bound to a data-independent `HelmertZeroMean` plan
    //    alongside surviving scalar parameters (`mu`, `sigma`) MUST fail closed at bind time.
    let bound_k0 = BoundData::new().with_dim("K", 0).with_reals("y", vec![]);
    let bound_k1 = BoundData::new().with_dim("K", 1).with_reals("y", vec![0.4]);
    let err_k0 = ReducedPosterior::bind(plan.clone(), &bound_k0)
        .expect_err("binding dynamic K=0 to HelmertZeroMean plan MUST fail closed");
    assert!(
        err_k0.contains(">= 2"),
        "expected clear K >= 2 error for K=0, got: {err_k0}"
    );
    let err_k1 = ReducedPosterior::bind(plan.clone(), &bound_k1)
        .expect_err("binding dynamic K=1 to HelmertZeroMean plan MUST fail closed");
    assert!(
        err_k1.contains(">= 2"),
        "expected clear K >= 2 error for K=1, got: {err_k1}"
    );

    // 4. P2 #4: Underflowed `sigma = exp(-1000.0) == 0.0` MUST be rejected across ALL
    //    reconstruction paths (`conditional_helmert_zero_mean_moments`, `reconstruct`, and
    //    `reconstruct_flat_into`).
    let post = ReducedPosterior::bind(plan, &bound_k4).expect("bind k4");
    let q_underflow = [0.0_f64, -1000.0, 0.1, -0.2, 0.15];
    assert!(
        post.conditional_helmert_zero_mean_moments(&q_underflow, 0)
            .is_err(),
        "conditional_helmert_zero_mean_moments MUST reject underflowed sigma == 0.0"
    );
    assert!(
        post.reconstruct(&q_underflow, 123).is_err(),
        "Posterior::reconstruct MUST reject underflowed sigma == 0.0"
    );
    let flat_plan = post
        .compile_flat_reconstruct_plan(&[("mu", 0), ("sigma", 0), ("u", 0), ("u_c", 0)], &[])
        .expect("compile flat plan");
    let mut flat_scratch = numenomics_passes::runtime::ReconstructScratch::default();
    let mut out_row = vec![0.0_f64; flat_plan.out_dim()];
    assert!(
        post.reconstruct_flat_into(
            &q_underflow,
            123,
            &flat_plan,
            &mut flat_scratch,
            &mut out_row,
        )
        .is_err(),
        "reconstruct_flat_into MUST reject underflowed sigma == 0.0"
    );
}
