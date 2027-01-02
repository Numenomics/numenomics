//! Regression & soundness tests for GitHub Issue #425:
//! Pass 5 `thin_qr` firing on centered `brms` regressions where `Xc` lowers to a
//! transposed `Stage::Data` deterministic `scan_all` binding (`b @ Xc[i]`).
//!
//! Covers:
//! 1. Verbatim `Ch06:b6.1` collinear centered `brms` model (`prior_only = 0` & `prior_only = 1`),
//!    including `| mi(prior_only != 0)` and `emit b_Intercept = Intercept - dot(means_X, b)`.
//! 2. Multi-predictor polynomial (`P = 5`, `Ch07:b7.2–b7.5` style) and 17-column B-spline
//!    (`P = 17`, `Ch04:b4.8` style) centered `Xc` regressions.
//! 3. Vector forms (`b @ Xc`, `transpose(Xc) @ b`) and non-transposed `Stage::Data`
//!    deterministic matrices (`Xc_std: real[N, P]`).
//! 4. Exact log-density, analytic gradient vs central FD (`< 1e-7`), Jacobian-adjusted density
//!    parity vs `enable_thin_qr = false` (`< 1e-10`), `RefInterpreter` parity (`< 1e-10`),
//!    and `Reconstructor` + flat zero-alloc recovery of `b` and `b_Intercept`.
//! 5. Negative controls: `Param`-dependent deterministic `Xc` (pass decline + TCB witness
//!    rejection), wide `P > N`, rank-deficient `Xc`, and single-column `Kc == 1`.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::common::{fd_grad_value_only as central_fd_grad, parse_model};
use numenomics_model::{DecisionStatus, Model, Outcome, Posterior, VarDecl};
use numenomics_passes::{
    BoundData, CompileOptions, CompiledPlan, RULE_THIN_QR, ReconstructScratch, ReducedPosterior,
    ReducedScratch, THEOREM_THIN_QR, ThinQrConfig, compile_plan, compile_plan_with_data,
    eval_thin_qr_design_matrix, stan_scaled_thin_qr, thin_qr_reconstruct_beta,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

/// Verbatim `Ch06:b6.1` centered `brms` model emitted by `import-stan` (Issue #425).
const BRMS_B6_1_SRC: &str = r#"
module test.issue_425_b6_1

model m_ch06_01_b6_1[N, seq K, seq Kc](Y: real[N], X: real[N, K], prior_only: int) {
    means_X = scan_all i_0_c1 in Kc init 0 with |s_i_0_c1| { mean(transpose(X)[i_0_c1 + 1]) }
    Xc = scan_all i_0_c2 in Kc init zeros(N) with |s_i_0_c2| { transpose(
        X,
    )[i_0_c2 + 1] - means_X[i_0_c2] }
    plate i in Kc {
        b[i] ~ normal(2, 10)
    }
    Intercept ~ normal(10, 100)
    sigma: positive ~ exponential(1)
    plate i in N {
        observe Y[i] ~ normal(Intercept + b @ Xc[i], sigma) | mi(prior_only != 0)
    }
    emit b_Intercept = Intercept - dot(means_X, b)
}
"#;

fn eval_val_grad(post: &ReducedPosterior, q: &[f64]) -> (f64, Vec<f64>) {
    let mut g = vec![0.0_f64; q.len()];
    let mut scratch = ReducedScratch::default();
    match post.eval_value_grad(q, &mut g, &mut scratch) {
        Outcome::Finite(lp) => (lp, g),
        other => panic!("expected Finite outcome, got {other:?}"),
    }
}

fn bound_to_ref_data(bound: &BoundData) -> DataEnv {
    let mut env = DataEnv::new();
    for (k, &v) in &bound.dim_sizes {
        env.dim_sizes.insert(k.clone(), v);
    }
    for (k, v) in &bound.reals {
        env.reals.insert(k.clone(), v.clone());
    }
    for (k, v) in &bound.ints {
        env.ints.insert(k.clone(), v.clone());
    }
    env
}

fn post_density_as_model(plan: &CompiledPlan) -> Model {
    let post = &plan.post_constrained;
    let mut vars: Vec<VarDecl> = post
        .data_vars
        .iter()
        .chain(&post.state_vars)
        .chain(&post.deterministic_vars)
        .cloned()
        .collect();
    vars.sort_by_key(|v| v.id);
    Model {
        dims: post.dims.clone(),
        vars,
        exprs: post.exprs.clone(),
        factors: post.factors.clone(),
        user_odes: post.user_odes.clone(),
        user_algebras: post.user_algebras.clone(),
        emits: Vec::new(),
        ..plan.model.clone()
    }
}

fn make_brms_collinear_data(
    n: usize,
    rho: f64,
    prior_only: i64,
) -> (BoundData, Vec<f64>, Vec<f64>) {
    let k = 3;
    let kc = 2;
    let mut x = vec![0.0_f64; n * k];
    let mut y = vec![0.0_f64; n];
    let scale = (1.0 - rho * rho).sqrt();
    let mut state = 0x4250_BEEF_CAFE_0001_u64;
    let mut next_u = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let mut col_sum = [0.0_f64; 2];
    for i in 0..n {
        let h = 10.0 + 1.8 * (next_u() + next_u() + next_u());
        let leg_left = 0.45 * h + 0.08 * next_u();
        let leg_right = rho * leg_left + scale * 0.45 * h + 0.015 * next_u();
        x[i * k] = 1.0;
        x[i * k + 1] = leg_left;
        x[i * k + 2] = leg_right;
        col_sum[0] += leg_left;
        col_sum[1] += leg_right;
        y[i] = h;
    }
    let means_x = vec![col_sum[0] / (n as f64), col_sum[1] / (n as f64)];
    let mut xc_eff = vec![0.0_f64; n * kc];
    for i in 0..n {
        xc_eff[i * kc] = x[i * k + 1] - means_x[0];
        xc_eff[i * kc + 1] = x[i * k + 2] - means_x[1];
    }
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", k)
        .with_dim("Kc", kc)
        .with_reals("Y", y)
        .with_reals("X", x)
        .with_ints("prior_only", vec![prior_only]);
    (bound, means_x, xc_eff)
}

#[test]
fn issue_425_brms_b6_1_collinear_centered_xc_fires_and_matches_exact_parity() {
    let model = parse_model(BRMS_B6_1_SRC, "m_ch06_01_b6_1");
    let n = 100;
    let kc = 2;

    for prior_only in [0_i64, 1_i64] {
        let (bound, means_x, xc_eff) = make_brms_collinear_data(n, 0.99, prior_only);

        let qr_plan =
            compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr compile");
        assert_eq!(
            qr_plan.thin_qr_rewrites.len(),
            1,
            "pass5.thin_qr MUST fire on verbatim brms Ch06:b6.1 (prior_only={prior_only})"
        );
        let qr = &qr_plan.thin_qr_rewrites[0];
        assert!(qr.transposed, "brms Xc has transposed [Kc, N] orientation");
        assert_eq!(qr.design_name, "Xc");
        assert_eq!(qr.beta_name, "b");
        assert_eq!(qr.certificate.rule_id, RULE_THIN_QR);
        assert_eq!(qr.certificate.theorem, THEOREM_THIN_QR);
        qr_plan.replay_certificates().expect("TCB cert replay");

        let raw_plan = compile_plan(&model, CompileOptions::default().with_thin_qr(false))
            .expect("raw compile");
        assert!(raw_plan.thin_qr_rewrites.is_empty());

        let eval_xc = eval_thin_qr_design_matrix(
            &qr_plan.pre_density,
            qr.design_var,
            qr.obs_dim,
            qr.pred_dim,
            qr.transposed,
            &bound,
        )
        .expect("eval_thin_qr_design_matrix");
        assert_eq!(eval_xc.len(), n * kc);
        for idx in 0..eval_xc.len() {
            assert!(
                (eval_xc[idx] - xc_eff[idx]).abs() < 1e-13,
                "Xc[{idx}] mismatch: got {}, expected {}",
                eval_xc[idx],
                xc_eff[idx]
            );
        }

        let report =
            stan_scaled_thin_qr(&xc_eff, n, kc, ThinQrConfig::default()).expect("stan_scaled_qr");
        assert!(report.is_ill_conditioned);
        assert!(
            report.max_abs_col_corr > 0.98,
            "expected collinear r > 0.98, got {}",
            report.max_abs_col_corr
        );

        let qr_post = ReducedPosterior::bind(qr_plan.clone(), &bound).expect("bind qr");
        let raw_post = ReducedPosterior::bind(raw_plan, &bound).expect("bind raw");
        let post_model = post_density_as_model(&qr_plan);
        let ref_data = bound_to_ref_data(&bound);
        let ref_pre = RefInterpreter::new(&model);
        let ref_post = RefInterpreter::new(&post_model);

        // Parameter order in b6.1: [b/b_theta (2), Intercept (1), log_sigma (1)].
        for probe_idx in 0..4 {
            let s = f64::from(probe_idx) * 0.31 - 0.45;
            let q_qr = vec![0.4 + s, -0.35 + 0.5 * s, 9.8 + s, -0.25 + 0.2 * s];
            let theta = &q_qr[0..kc];
            let intercept = q_qr[kc];
            let log_sigma = q_qr[kc + 1];
            let sigma = log_sigma.exp();

            let beta = thin_qr_reconstruct_beta(&report.r_ast_inv, kc, theta);
            let mut q_raw = q_qr.clone();
            q_raw[0..kc].copy_from_slice(&beta);

            let (lp_qr, g_qr) = eval_val_grad(&qr_post, &q_qr);
            let (lp_raw, g_raw) = eval_val_grad(&raw_post, &q_raw);

            // 1. Exact Jacobian-adjusted log-density equivalence vs enable_thin_qr=false (< 1e-10).
            let expected_lp = lp_raw + report.log_abs_det_inv;
            assert!(
                (lp_qr - expected_lp).abs() < 1e-10,
                "prior_only={prior_only} probe={probe_idx}: qr={lp_qr} expected={expected_lp} diff={:.3e}",
                (lp_qr - expected_lp).abs()
            );

            // 2. Analytic gradient vs central FD (< 1e-7).
            let fd_g = central_fd_grad(&qr_post, &q_qr, 1e-6);
            for d in 0..q_qr.len() {
                let err = (g_qr[d] - fd_g[d]).abs();
                let scale = 1.0_f64.max(fd_g[d].abs());
                assert!(
                    err <= 1e-7 * scale,
                    "prior_only={prior_only} probe={probe_idx} dim={d}: analytic={} fd={} err={err:.3e}",
                    g_qr[d],
                    fd_g[d]
                );
            }

            // 3. Exact gradient chain rule against raw posterior (< 1e-9).
            assert!((g_qr[kc] - g_raw[kc]).abs() < 1e-9);
            assert!((g_qr[kc + 1] - g_raw[kc + 1]).abs() < 1e-9);
            for k_idx in 0..kc {
                let mut exp_gk = 0.0;
                for i in 0..=k_idx {
                    exp_gk += report.r_ast_inv[i * kc + k_idx] * g_raw[i];
                }
                assert!(
                    (g_qr[k_idx] - exp_gk).abs() < 1e-9,
                    "theta[{k_idx}] grad chain rule mismatch: qr={} exp={exp_gk}",
                    g_qr[k_idx]
                );
            }

            // 4. Exact RefInterpreter parity (post compiled vs post ref, and pre ref + log|det R^-1|).
            let post_params = ParamEnv::new()
                .with_reals(&qr.theta_name, theta.to_vec())
                .with_real("Intercept", intercept)
                .with_real("sigma", sigma);
            let ref_post_lp = ref_post
                .eval_log_density(&ref_data, &post_params)
                .as_finite()
                .expect("ref post finite");
            // Compiled posterior includes Pass 6 bijector log-Jacobian (`+ log_sigma` for `sigma: positive`).
            let compiled_constrained_lp = lp_qr - log_sigma;
            assert!(
                (compiled_constrained_lp - ref_post_lp).abs() < 1e-10,
                "RefInterpreter post parity mismatch: compiled={compiled_constrained_lp} ref={ref_post_lp}"
            );

            let pre_params = ParamEnv::new()
                .with_reals("b", beta.clone())
                .with_real("Intercept", intercept)
                .with_real("sigma", sigma);
            let ref_pre_lp = ref_pre
                .eval_log_density(&ref_data, &pre_params)
                .as_finite()
                .expect("ref pre finite");
            assert!(
                (ref_post_lp - (ref_pre_lp + report.log_abs_det_inv)).abs() < 1e-10,
                "RefInterpreter change-of-variables mismatch: post={ref_post_lp} pre+jac={}",
                ref_pre_lp + report.log_abs_det_inv
            );

            // 5. Exact Reconstructor recovery of `b` AND `emit b_Intercept = Intercept - dot(means_X, b)`.
            let expected_b_intercept = intercept - (means_x[0] * beta[0] + means_x[1] * beta[1]);
            let draw = qr_post.reconstruct(&q_qr, 7).expect("reconstruct");
            let rec_b = &draw.values["b"];
            assert_eq!(rec_b.len(), kc);
            for j in 0..kc {
                assert!(
                    (rec_b[j] - beta[j]).abs() < 1e-11,
                    "reconstructed b[{j}] mismatch: got={} expected={}",
                    rec_b[j],
                    beta[j]
                );
            }
            let rec_b_int = draw.values["b_Intercept"][0];
            assert!(
                (rec_b_int - expected_b_intercept).abs() < 1e-11,
                "reconstructed b_Intercept mismatch: got={rec_b_int} expected={expected_b_intercept}"
            );

            // 6. Flat zero-alloc reconstruction parity for `b` and `b_Intercept`.
            let flat_targets = [
                ("b", 0usize),
                ("b", 1usize),
                ("Intercept", 0usize),
                ("sigma", 0usize),
                ("b_Intercept", 0usize),
            ];
            let flat_plan = qr_post
                .compile_flat_reconstruct_plan(&flat_targets, &[])
                .expect("flat plan");
            let mut flat_scratch = ReconstructScratch::default();
            let mut out_row = vec![0.0_f64; flat_plan.out_dim()];
            qr_post
                .reconstruct_flat_into(&q_qr, 7, &flat_plan, &mut flat_scratch, &mut out_row)
                .expect("flat recon");
            assert!((out_row[0] - beta[0]).abs() < 1e-11);
            assert!((out_row[1] - beta[1]).abs() < 1e-11);
            assert!((out_row[2] - intercept).abs() < 1e-11);
            assert!((out_row[3] - sigma).abs() < 1e-11);
            assert!((out_row[4] - expected_b_intercept).abs() < 1e-11);
        }
    }
}

#[test]
fn issue_425_polynomial_p5_and_bspline_p17_centered_xc_regressions() {
    let model = parse_model(BRMS_B6_1_SRC, "m_ch06_01_b6_1");

    // Case A: Degree-5 polynomial regression (Ch07:b7.2–b7.5 style, P = 5, N = 40).
    let n_poly = 40;
    let p_poly = 5;
    let k_poly = p_poly + 1;
    let mut x_poly = vec![0.0_f64; n_poly * k_poly];
    let mut y_poly = vec![0.0_f64; n_poly];
    for i in 0..n_poly {
        let u = 0.2 + 1.6 * (i as f64) / ((n_poly - 1) as f64);
        x_poly[i * k_poly] = 1.0;
        let mut pow_u = u;
        for j in 1..=p_poly {
            x_poly[i * k_poly + j] = pow_u;
            pow_u *= u;
        }
        y_poly[i] = 1.0 + 0.5 * u - 0.3 * u * u + 0.1 * ((i as f64) * 0.7).sin();
    }

    // Case B: 17-column overlapping B-spline-like basis (Ch04:b4.8 style, P = 17, N = 80).
    let n_spl = 80;
    let p_spl = 17;
    let k_spl = p_spl + 1;
    let mut x_spl = vec![0.0_f64; n_spl * k_spl];
    let mut y_spl = vec![0.0_f64; n_spl];
    for i in 0..n_spl {
        let t = (i as f64) / ((n_spl - 1) as f64);
        x_spl[i * k_spl] = 1.0;
        for j in 0..p_spl {
            let knot = (j as f64) / ((p_spl - 1) as f64);
            let diff = (t - knot) / 0.09;
            x_spl[i * k_spl + 1 + j] = (-0.5 * diff * diff).exp();
        }
        y_spl[i] = 5.0 + 1.2 * (3.0 * t).sin() + 0.2 * (7.0 * t).cos();
    }

    for (label, n, p, x_mat, y_vec) in [
        ("poly_p5", n_poly, p_poly, x_poly, y_poly),
        ("bspline_p17", n_spl, p_spl, x_spl, y_spl),
    ] {
        let k = p + 1;
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_dim("K", k)
            .with_dim("Kc", p)
            .with_reals("Y", y_vec)
            .with_reals("X", x_mat.clone())
            .with_ints("prior_only", vec![0]);

        let qr_plan = compile_plan_with_data(&model, CompileOptions::default(), &bound)
            .unwrap_or_else(|e| panic!("{label} qr compile failed: {e}"));
        assert_eq!(
            qr_plan.thin_qr_rewrites.len(),
            1,
            "{label}: expected pass5.thin_qr to fire"
        );
        qr_plan.replay_certificates().expect("TCB cert replay");

        let qr = &qr_plan.thin_qr_rewrites[0];
        let xc_eff = eval_thin_qr_design_matrix(
            &qr_plan.pre_density,
            qr.design_var,
            qr.obs_dim,
            qr.pred_dim,
            qr.transposed,
            &bound,
        )
        .expect("eval Xc");
        let report = stan_scaled_thin_qr(&xc_eff, n, p, ThinQrConfig::default()).expect("qr");
        assert!(
            report.cond_est > 5.0 || report.max_abs_col_corr > 0.25,
            "{label}: expected ill-conditioned Xc (cond={}, corr={})",
            report.cond_est,
            report.max_abs_col_corr
        );
        // Verify Q_ast^T Q_ast == (N - 1) I_P (dramatic conditioning improvement -> cond(Q_ast) == 1).
        for a in 0..p {
            for b in 0..p {
                let mut dot = 0.0;
                for i in 0..n {
                    dot += report.q_ast[i * p + a] * report.q_ast[i * p + b];
                }
                let expected = if a == b { (n - 1) as f64 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-10,
                    "{label}: Q_ast^T Q_ast[{a},{b}] = {dot}, expected {expected}"
                );
            }
        }

        let raw_plan = compile_plan(&model, CompileOptions::default().with_thin_qr(false))
            .expect("raw compile");
        let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
        let raw_post = ReducedPosterior::bind(raw_plan, &bound).expect("bind raw");

        // Choose an interior `beta_probe` and map `theta = R_ast @ beta_probe`.
        let beta_probe: Vec<f64> = (0..p)
            .map(|j| 0.35 * ((j as f64) * 0.7 - 0.5).sin())
            .collect();
        let mut q_qr = vec![0.0_f64; p + 2];
        for i in 0..p {
            let mut s = 0.0;
            for j in i..p {
                s += report.r_ast[i * p + j] * beta_probe[j];
            }
            q_qr[i] = s;
        }
        q_qr[p] = 5.0; // Intercept
        q_qr[p + 1] = -0.3; // log_sigma

        let beta = thin_qr_reconstruct_beta(&report.r_ast_inv, p, &q_qr[..p]);
        let mut q_raw = q_qr.clone();
        q_raw[..p].copy_from_slice(&beta);

        let (lp_qr, g_qr) = eval_val_grad(&qr_post, &q_qr);
        let (lp_raw, g_raw) = eval_val_grad(&raw_post, &q_raw);
        let expected_lp = lp_raw + report.log_abs_det_inv;
        assert!(
            (lp_qr - expected_lp).abs() < 1e-10,
            "{label}: logp parity mismatch qr={lp_qr} expected={expected_lp} diff={:.3e}",
            (lp_qr - expected_lp).abs()
        );

        // Exact gradient chain rule: d/d theta = R_ast^{-T} d/d beta (< 1e-9).
        for k_idx in 0..p {
            let mut exp_gk = 0.0;
            for i in 0..=k_idx {
                exp_gk += report.r_ast_inv[i * p + k_idx] * g_raw[i];
            }
            assert!(
                (g_qr[k_idx] - exp_gk).abs() <= 1e-9 * 1.0_f64.max(exp_gk.abs()),
                "{label}: theta[{k_idx}] chain-rule mismatch qr={} exp={exp_gk}",
                g_qr[k_idx]
            );
        }

        let fd_g = central_fd_grad(&qr_post, &q_qr, 1e-5);
        for d in 0..q_qr.len() {
            let err = (g_qr[d] - fd_g[d]).abs();
            let scale = 1.0_f64.max(fd_g[d].abs());
            assert!(
                err <= 1e-7 * scale,
                "{label}: dim={d} analytic={} fd={} err={err:.3e}",
                g_qr[d],
                fd_g[d]
            );
        }

        // Exact reconstruction of `b` and `b_Intercept`.
        let mut means_x = vec![0.0; p];
        for j in 0..p {
            for i in 0..n {
                means_x[j] += x_mat[i * k + 1 + j];
            }
            means_x[j] /= n as f64;
        }
        let expected_b_int = q_qr[p] - means_x.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>();
        let draw = qr_post.reconstruct(&q_qr, 11).expect("reconstruct");
        for j in 0..p {
            assert!((draw.values["b"][j] - beta[j]).abs() < 1e-10);
        }
        assert!((draw.values["b_Intercept"][0] - expected_b_int).abs() < 1e-10);
    }
}

#[test]
fn issue_425_vector_transposed_and_standard_deterministic_xc_forms() {
    let vector_b_at_xc = r#"
module test.issue_425_vec_b_xc

model vec_b_xc[N, seq K, seq Kc](Y: real[N], X: real[N, K]) {
    means_X = scan_all j in Kc init 0 with |s| { mean(transpose(X)[j + 1]) }
    Xc = scan_all j in Kc init zeros(N) with |s| { transpose(X)[j + 1] - means_X[j] }
    b: real[Kc] ~ normal(0.0, 5.0)
    Intercept: real ~ normal(0.0, 10.0)
    sigma: positive ~ exponential(1.0)
    eta = b @ Xc
    plate i in N {
        observe Y[i] ~ normal(Intercept + eta[i], sigma)
    }
}
"#;
    let vector_transpose_xc_at_b = r#"
module test.issue_425_vec_txc_b

model vec_txc_b[N, seq K, seq Kc](Y: real[N], X: real[N, K]) {
    means_X = scan_all j in Kc init 0 with |s| { mean(transpose(X)[j + 1]) }
    Xc = scan_all j in Kc init zeros(N) with |s| { transpose(X)[j + 1] - means_X[j] }
    b: real[Kc] ~ normal(0.0, 5.0)
    Intercept: real ~ normal(0.0, 10.0)
    sigma: positive ~ exponential(1.0)
    eta = transpose(Xc) @ b
    plate i in N {
        observe Y[i] ~ normal(Intercept + eta[i], sigma)
    }
}
"#;
    let standard_det_xc = r#"
module test.issue_425_std_det_xc

model std_det_xc[N, seq K, seq Kc](Y: real[N], X: real[N, K]) {
    means_X = scan_all j in Kc init 0 with |s| { mean(transpose(X)[j + 1]) }
    Xc_t = scan_all j in Kc init zeros(N) with |s| { transpose(X)[j + 1] - means_X[j] }
    Xc = transpose(Xc_t)
    b: real[Kc] ~ normal(0.0, 5.0)
    Intercept: real ~ normal(0.0, 10.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe Y[i] ~ normal(Intercept + Xc[i] @ b, sigma)
    }
}
"#;

    let n = 40;
    let kc = 2;
    let (full_bound, _, xc_eff) = make_brms_collinear_data(n, 0.98, 0);
    let report = stan_scaled_thin_qr(&xc_eff, n, kc, ThinQrConfig::default()).expect("qr");
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", 3)
        .with_dim("Kc", kc)
        .with_reals("Y", full_bound.reals["Y"].clone())
        .with_reals("X", full_bound.reals["X"].clone());

    for (name, src, expect_transposed) in [
        ("vec_b_xc", vector_b_at_xc, true),
        ("vec_txc_b", vector_transpose_xc_at_b, true),
        ("std_det_xc", standard_det_xc, false),
    ] {
        let model = parse_model(src, name);
        let qr_plan =
            compile_plan_with_data(&model, CompileOptions::default(), &bound).expect("qr compile");
        assert_eq!(
            qr_plan.thin_qr_rewrites.len(),
            1,
            "{name}: expected pass5.thin_qr to fire"
        );
        assert_eq!(qr_plan.thin_qr_rewrites[0].transposed, expect_transposed);
        qr_plan.replay_certificates().expect("cert replay");

        let raw_plan = compile_plan(&model, CompileOptions::default().with_thin_qr(false))
            .expect("raw compile");
        let qr_post = ReducedPosterior::bind(qr_plan, &bound).expect("bind qr");
        let raw_post = ReducedPosterior::bind(raw_plan, &bound).expect("bind raw");

        let q_qr = vec![0.3, -0.4, 2.1, -0.2];
        let beta = thin_qr_reconstruct_beta(&report.r_ast_inv, kc, &q_qr[..kc]);
        let mut q_raw = q_qr.clone();
        q_raw[..kc].copy_from_slice(&beta);

        let (lp_qr, g_qr) = eval_val_grad(&qr_post, &q_qr);
        let (lp_raw, _) = eval_val_grad(&raw_post, &q_raw);
        assert!(
            (lp_qr - (lp_raw + report.log_abs_det_inv)).abs() < 1e-10,
            "{name}: logp parity mismatch"
        );
        let fd_g = central_fd_grad(&qr_post, &q_qr, 1e-6);
        for d in 0..q_qr.len() {
            assert!(
                (g_qr[d] - fd_g[d]).abs() <= 1e-7 * 1.0_f64.max(fd_g[d].abs()),
                "{name}: FD grad mismatch at dim {d}"
            );
        }
    }
}

#[test]
fn issue_425_negative_controls_param_dep_wide_rank_deficient_and_single_col() {
    // 1. Deterministic `Xc` depending on a `Param` MUST NEVER fire `thin_qr`!
    let param_dep_src = r#"
module test.issue_425_param_dep

model param_dep_xc[N, seq K, seq Kc](Y: real[N], X: real[N, K]) {
    shift: real ~ normal(0.0, 1.0)
    Xc = scan_all j in Kc init zeros(N) with |s| { transpose(X)[j + 1] - shift }
    b: real[Kc] ~ normal(0.0, 5.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe Y[i] ~ normal(b @ Xc[i], sigma)
    }
}
"#;
    let param_model = parse_model(param_dep_src, "param_dep_xc");
    let (full_bound, _, _) = make_brms_collinear_data(24, 0.99, 0);
    let bound_24 = BoundData::new()
        .with_dim("N", 24)
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_reals("Y", full_bound.reals["Y"].clone())
        .with_reals("X", full_bound.reals["X"].clone());
    let plan_param = compile_plan_with_data(&param_model, CompileOptions::default(), &bound_24)
        .expect("compile param_dep");
    assert!(
        plan_param.thin_qr_rewrites.is_empty(),
        "Param-dependent deterministic Xc must NEVER trigger pass5.thin_qr"
    );

    // 2. Wide `P > N` (`N = 3, Kc = 4, K = 5`) declines cleanly and falls back to exact `pre`.
    let b6_model = parse_model(BRMS_B6_1_SRC, "m_ch06_01_b6_1");
    let wide_bound = BoundData::new()
        .with_dim("N", 3)
        .with_dim("K", 5)
        .with_dim("Kc", 4)
        .with_reals("Y", vec![1.0, 2.0, 3.0])
        .with_reals(
            "X",
            vec![
                1.0, 0.1, 0.2, 0.3, 0.4, 1.0, 0.5, 0.6, 0.7, 0.8, 1.0, 0.9, 1.0, 1.1, 1.2,
            ],
        )
        .with_ints("prior_only", vec![0]);
    let wide_plan =
        compile_plan_with_data(&b6_model, CompileOptions::default(), &wide_bound).expect("wide");
    assert!(wide_plan.thin_qr_rewrites.is_empty());
    assert!(
        wide_plan
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_THIN_QR && d.status == DecisionStatus::Refused),
        "wide P > N must emit Refused thin_qr decision"
    );
    let wide_raw =
        compile_plan(&b6_model, CompileOptions::default().with_thin_qr(false)).expect("wide raw");
    let wide_p1 = ReducedPosterior::bind(wide_plan, &wide_bound).expect("bind wide");
    let wide_p2 = ReducedPosterior::bind(wide_raw, &wide_bound).expect("bind wide raw");
    let q_wide = [0.1, -0.2, 0.3, -0.4, 1.5, -0.1];
    let (lp1, _) = eval_val_grad(&wide_p1, &q_wide);
    let (lp2, _) = eval_val_grad(&wide_p2, &q_wide);
    assert!((lp1 - lp2).abs() < 1e-12);

    // 3. Rank-deficient `Xc` (col 2 == 2 * col 1) declines cleanly and falls back to exact `pre`.
    let n_rd = 16;
    let mut x_rd = vec![0.0_f64; n_rd * 3];
    for i in 0..n_rd {
        let v = (i as f64) * 0.3 + 1.0;
        x_rd[i * 3] = 1.0;
        x_rd[i * 3 + 1] = v;
        x_rd[i * 3 + 2] = 2.0 * v + 5.0; // linearly dependent after centering!
    }
    let rd_bound = BoundData::new()
        .with_dim("N", n_rd)
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_reals("Y", vec![1.0; n_rd])
        .with_reals("X", x_rd)
        .with_ints("prior_only", vec![0]);
    let rd_plan =
        compile_plan_with_data(&b6_model, CompileOptions::default(), &rd_bound).expect("rd");
    assert!(rd_plan.thin_qr_rewrites.is_empty());
    assert!(
        rd_plan
            .decisions
            .iter()
            .any(|d| d.rule.0 == RULE_THIN_QR && d.status == DecisionStatus::Refused),
        "rank-deficient Xc must emit Refused thin_qr decision"
    );

    // 4. Single-column `Kc == 1` declines cleanly consistently with existing `min_p = 2` policy.
    let n_s = 12;
    let mut x_s = vec![0.0_f64; n_s * 2];
    for i in 0..n_s {
        x_s[i * 2] = 1.0;
        x_s[i * 2 + 1] = (i as f64) * 0.4;
    }
    let single_bound = BoundData::new()
        .with_dim("N", n_s)
        .with_dim("K", 2)
        .with_dim("Kc", 1)
        .with_reals("Y", vec![0.5; n_s])
        .with_reals("X", x_s)
        .with_ints("prior_only", vec![0]);
    let single_plan = compile_plan_with_data(&b6_model, CompileOptions::default(), &single_bound)
        .expect("single");
    assert!(
        single_plan.thin_qr_rewrites.is_empty(),
        "Kc == 1 must decline thin_qr consistently with min_p = 2 policy"
    );
}
