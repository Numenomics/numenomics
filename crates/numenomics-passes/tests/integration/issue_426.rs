//! Regression & soundness tests for GitHub Issue #426:
//! 1. Pass 4 `conjugate_beta_binomial` & `conjugate_gamma_poisson` on `brms` 1-column
//!    `zeros(N) + X @ b` (`K == 1`, `X[i, 0] == 1.0`) with `| mi(prior_only != 0)`
//!    (`Ch02:b2.1`, `Ch03:b3.1`).
//! 2. Pass 5 `partial_center` on `brms` non-centered hierarchical GLMMs (`z_1[M_1, N_1]` with
//!    `M_1 == 1` and 1D `z_1[N_1]`, `r_1_1 = sd_1[0] * z_1([0])`, `r_1_1[J_1[i]] * Z_1_1[i]`,
//!    `binomial_logit` / `bernoulli_logit` / `poisson_log`, `| mi(prior_only != 0)`).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_raw_string_hashes,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::common::{fd_grad_value_only as central_fd_grad, parse_model};
use numenomics_cert::{
    CertWitness, ConjugateObsAccess, RULE_CONJUGATE_BETA_BINOMIAL, RULE_CONJUGATE_GAMMA_POISSON,
    RULE_PARTIAL_CENTER, RewriteCertificate, THEOREM_PARTIAL_CENTER, verify_certificate,
};
use numenomics_core::special::lgamma;
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    AblatablePass, BoundData, CompileOptions, ReconstructScratch, ReducedPosterior, ReducedScratch,
    compile_plan_with_data,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

/// Verbatim `Ch02:b2.1` / `Ch03:b3.1` `brms` Beta-Binomial model (Issue #426).
const BRMS_B2_1_SRC: &str = r#"
module test.issue_426_b2_1

model m_ch02_01_b2_1[N, K](Y: int[N], trials: int[N], X: real[N, K], prior_only: int) {
    mu = zeros(N)
    plate i in K {
        b[i]: unit ~ beta(1, 1)
    }
    mu_2 = mu + X @ b
    plate i in N {
        observe Y[i] ~ binomial(trials[i], mu_2[i]) | mi(prior_only != 0)
    }
}
"#;

/// Analogous `brms` 1-column `zeros(N) + X @ b` Gamma-Poisson model.
const BRMS_GAMMA_POISSON_SRC: &str = r#"
module test.issue_426_gamma_poisson

model m_brms_gamma_poisson[N, K](Y: int[N], X: real[N, K], prior_only: int) {
    mu = zeros(N)
    plate i in K {
        b[i]: positive ~ gamma(2.5, 1.5)
    }
    mu_2 = mu + X @ b
    plate i in N {
        observe Y[i] ~ poisson(mu_2[i]) | mi(prior_only != 0)
    }
}
"#;

/// Row-dot `X[i] @ b` Beta-Binomial form.
const BRMS_ROW_DOT_BETA_BINOM_SRC: &str = r#"
module test.issue_426_row_dot

model m_brms_row_dot[N, K](Y: int[N], trials: int[N], X: real[N, K], prior_only: int) {
    plate i in K {
        b[i]: unit ~ beta(2, 3)
    }
    plate i in N {
        observe Y[i] ~ binomial(trials[i], X[i] @ b) | mi(prior_only != 0)
    }
}
"#;

/// Transposed `X: real[K, N]` row-dot `b @ X[i]` Beta-Binomial with per-row missingness mask.
const BRMS_TRANSPOSED_ROW_DOT_MASKED_SRC: &str = r#"
module test.issue_426_transposed_masked

model m_brms_transposed_masked[N, K](
    Y: int[N],
    trials: int[N],
    X: real[K, N],
    is_missing: int[N]
) {
    plate i in K {
        b[i]: unit ~ beta(2, 3)
    }
    plate i in N {
        observe Y[i] ~ binomial(trials[i], b @ X[i]) | mi(is_missing[i] != 0)
    }
}
"#;

/// Non-Beta prior negative control.
const BRMS_NON_BETA_PRIOR_SRC: &str = r#"
module test.issue_426_non_beta

model m_brms_non_beta[N, K](Y: int[N], trials: int[N], X: real[N, K], prior_only: int) {
    mu = zeros(N)
    plate i in K {
        b[i]: unit ~ normal(0.5, 0.2)
    }
    mu_2 = mu + X @ b
    plate i in N {
        observe Y[i] ~ binomial(trials[i], mu_2[i]) | mi(prior_only != 0)
    }
}
"#;

/// `Ch13:b13.2`-style `brms` Binomial-logit hierarchical GLMM (2D `z_1[M_1, N_1]` with `M_1 == 1`).
const BRMS_B13_2_SRC: &str = r#"
module test.issue_426_b13_2

model m_ch13_02_b13_2[N, seq M_1, N_1](
    Y: int[N],
    trials: int[N],
    J_1: index[N_1][N],
    Z_1_1: real[N],
    prior_only: int
) {
    Intercept ~ normal(0, 1.5)
    plate i in M_1 {
        sd_1[i]: positive ~ exponential(1)
    }
    plate i in M_1 {
        plate j in N_1 {
            z_1[i, j] ~ normal(0, 1)
        }
    }
    r_1_1 = sd_1[0] * z_1[0]
    mu_2 = zeros(N) + Intercept
    plate i in N {
        observe Y[i] ~ binomial_logit(trials[i], mu_2[i] + r_1_1[J_1[i]] * Z_1_1[i]) | mi(prior_only != 0)
    }
}
"#;

/// 1D `z_1[N_1]` + crossed random effects + Poisson-log `brms` GLMM.
const BRMS_CROSSED_POISSON_1D_SRC: &str = r#"
module test.issue_426_crossed_poisson

model m_brms_crossed_poisson[N, seq M_1, N_1, N_2](
    Y: int[N],
    J_1: index[N_1][N],
    Z_1_1: real[N],
    J_2: index[N_2][N],
    Z_2_1: real[N],
    prior_only: int
) {
    Intercept ~ normal(0, 1.5)
    plate i in M_1 {
        sd_1[i]: positive ~ exponential(1)
    }
    sd_2: positive ~ exponential(1)
    plate j in N_1 {
        z_1[j] ~ normal(0, 1)
    }
    plate j in N_2 {
        z_2[j] ~ normal(0, 1)
    }
    r_1_1 = sd_1[0] * z_1
    r_2_1 = sd_2 * z_2
    plate i in N {
        observe Y[i] ~ poisson_log(Intercept + r_1_1[J_1[i]] * Z_1_1[i] + r_2_1[J_2[i]] * Z_2_1[i]) | mi(prior_only != 0)
    }
}
"#;

/// Negative control: parameter-dependent `Z_1_1` multiplier MUST decline `partial_center`.
const BRMS_PARAM_Z_DECLINE_SRC: &str = r#"
module test.issue_426_param_z

model m_brms_param_z[N, seq M_1, N_1](
    Y: int[N],
    trials: int[N],
    J_1: index[N_1][N],
    prior_only: int
) {
    Intercept ~ normal(0, 1.5)
    plate i in M_1 {
        sd_1[i]: positive ~ exponential(1)
    }
    plate i in N {
        z_param[i] ~ normal(1, 0.2)
    }
    plate i in M_1 {
        plate j in N_1 {
            z_1[i, j] ~ normal(0, 1)
        }
    }
    r_1_1 = sd_1[0] * z_1[0]
    plate i in N {
        observe Y[i] ~ binomial_logit(trials[i], Intercept + r_1_1[J_1[i]] * z_param[i]) | mi(prior_only != 0)
    }
}
"#;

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

fn eval_val_grad(post: &ReducedPosterior, q: &[f64]) -> (f64, Vec<f64>) {
    let mut g = vec![0.0_f64; q.len()];
    let mut scratch = ReducedScratch::default();
    match post.eval_value_grad(q, &mut g, &mut scratch) {
        Outcome::Finite(lp) => (lp, g),
        other => panic!("expected Finite outcome, got {other:?}"),
    }
}

fn log_beta(a: f64, b: f64) -> f64 {
    lgamma(a) + lgamma(b) - lgamma(a + b)
}

fn analytical_beta_binomial_log_pmf(alpha: f64, beta: f64, ys: &[i64], trials: &[i64]) -> f64 {
    let mut sum_y = 0.0;
    let mut sum_f = 0.0;
    let mut log_choose = 0.0;
    for (&y, &n) in ys.iter().zip(trials) {
        let yf = y as f64;
        let nf = n as f64;
        let ff = nf - yf;
        sum_y += yf;
        sum_f += ff;
        log_choose += lgamma(nf + 1.0) - lgamma(yf + 1.0) - lgamma(ff + 1.0);
    }
    log_choose + log_beta(alpha + sum_y, beta + sum_f) - log_beta(alpha, beta)
}

fn analytical_gamma_poisson_log_pmf(alpha: f64, rate: f64, ys: &[i64]) -> f64 {
    let mut sum_y = 0.0;
    let mut sum_log_fact = 0.0;
    for &y in ys {
        let yf = y as f64;
        sum_y += yf;
        sum_log_fact += lgamma(yf + 1.0);
    }
    let e_tot = ys.len() as f64;
    -sum_log_fact + lgamma(alpha + sum_y) - lgamma(alpha) + alpha * rate.ln()
        - (alpha + sum_y) * (rate + e_tot).ln()
}

#[test]
fn issue_426_brms_b2_1_beta_binomial_collapses_dim_1_to_0_and_matches_analytical() {
    let model = parse_model(BRMS_B2_1_SRC, "m_ch02_01_b2_1");
    for prior_only in [0_i64, 1_i64] {
        let mut data = BoundData::new();
        data.dim_sizes.insert("N".into(), 1);
        data.dim_sizes.insert("K".into(), 1);
        data.ints.insert("Y".into(), vec![24]);
        data.ints.insert("trials".into(), vec![36]);
        data.reals.insert("X".into(), vec![1.0]);
        data.ints.insert("prior_only".into(), vec![prior_only]);

        let opts = CompileOptions::default();
        let plan = compile_plan_with_data(&model, opts, &data).expect("compile b2.1");

        assert_eq!(
            plan.conjugate_eliminations.len(),
            1,
            "b2.1 (prior_only={prior_only}) must fire Pass 4 conjugate_beta_binomial"
        );
        let conj = &plan.conjugate_eliminations[0];
        assert_eq!(conj.certificate.rule_id, RULE_CONJUGATE_BETA_BINOMIAL);
        verify_certificate(&plan.pre_density, &plan.post_constrained, &conj.certificate)
            .expect("TCB verify_certificate must pass");

        let post = ReducedPosterior::bind(plan.clone(), &data).expect("bind reduced");
        assert_eq!(post.layout().total_dim, 0, "b2.1 must collapse dim 1 -> 0");

        let (lp_marg, grad) = eval_val_grad(&post, &[]);
        assert_eq!(grad.len(), 0);

        let expected_marg = if prior_only == 0 {
            analytical_beta_binomial_log_pmf(1.0, 1.0, &[24], &[36])
        } else {
            0.0
        };
        assert!(
            (lp_marg - expected_marg).abs() < 1e-12,
            "prior_only={prior_only}: marginal logp {lp_marg} != analytical {expected_marg}"
        );

        // Exact Bayes-factorization parity against RefInterpreter AND uncollapsed (`Conjugate` ablated).
        let uncollapsed_plan = compile_plan_with_data(
            &model,
            opts.with_ablated_pass(AblatablePass::Conjugate),
            &data,
        )
        .expect("compile uncollapsed");
        assert!(uncollapsed_plan.conjugate_eliminations.is_empty());
        let uncollapsed =
            ReducedPosterior::bind(uncollapsed_plan, &data).expect("bind uncollapsed");
        assert_eq!(uncollapsed.layout().total_dim, 1);

        let ref_data = bound_to_ref_data(&data);
        let ref_interp = RefInterpreter::new(&model);

        for seed in [11_u64, 42, 1337, 9999] {
            let (name, b_vals, log_cond) = post
                .conditional_conjugate_draw_log_density(&[], 0, seed)
                .expect("conditional draw");
            assert_eq!(name, "b");
            assert_eq!(b_vals.len(), 1, "b must reconstruct with shape [1]");
            let p = b_vals[0];
            assert!(p > 0.0 && p < 1.0);

            let mut params = ParamEnv::new();
            params.reals.insert("b".into(), b_vals.clone());
            let Outcome::Finite(lp_ref) = ref_interp.eval_log_density(&ref_data, &params) else {
                panic!("RefInterpreter expected Finite");
            };
            assert!(
                ((lp_marg + log_cond) - lp_ref).abs() < 1e-10,
                "prior_only={prior_only}, seed={seed}: Bayes factorization mismatch: marg={lp_marg} + cond={log_cond} != ref={lp_ref}"
            );

            // Also verify parity against `enable_conjugate = false` at the exact constrained point `p`.
            let q_u = (p / (1.0 - p)).ln();
            let log_bij_jac = p.ln() + (1.0 - p).ln();
            let (lp_uncollapsed_u, _) = eval_val_grad(&uncollapsed, &[q_u]);
            let lp_uncollapsed_c = lp_uncollapsed_u - log_bij_jac;
            assert!(
                ((lp_marg + log_cond) - lp_uncollapsed_c).abs() < 1e-10,
                "prior_only={prior_only}: parity vs uncollapsed failed"
            );
        }

        // Verify reconstructed posterior mean & variance across draws match analytical Beta(a', b').
        let (a_post, b_post): (f64, f64) = if prior_only == 0 {
            (1.0 + 24.0, 1.0 + 12.0)
        } else {
            (1.0, 1.0)
        };
        let exact_mean = a_post / (a_post + b_post);
        let exact_var = (a_post * b_post) / ((a_post + b_post).powi(2) * (a_post + b_post + 1.0));

        // Verify Reconstructor exact draw density matches analytical Beta(a_post, b_post) to < 1e-12.
        let mut draw_sum = 0.0;
        let mut draw_sq = 0.0;
        let n_draws = 4000usize;
        for s in 0..n_draws {
            let draw = post.reconstruct(&[], s as u64 + 1).expect("reconstruct");
            let b_vec = &draw.values["b"];
            assert_eq!(b_vec.len(), 1);
            let p = b_vec[0];
            draw_sum += p;
            draw_sq += p * p;

            let (_, b_cond, log_cond) = post
                .conditional_conjugate_draw_log_density(&[], 0, s as u64 + 1)
                .expect("cond density");
            let p_c = b_cond[0];
            let expected_cond = (a_post - 1.0) * p_c.ln() + (b_post - 1.0) * (1.0 - p_c).ln()
                - log_beta(a_post, b_post);
            assert!(
                (log_cond - expected_cond).abs() < 1e-10,
                "conditional Beta density mismatch: got {log_cond}, expected {expected_cond}"
            );
        }
        let emp_mean = draw_sum / (n_draws as f64);
        let emp_var = draw_sq / (n_draws as f64) - emp_mean * emp_mean;
        assert!(
            (emp_mean - exact_mean).abs() < 0.015,
            "prior_only={prior_only}: empirical mean {emp_mean} far from {exact_mean}"
        );
        assert!(
            (emp_var - exact_var).abs() < 0.01,
            "prior_only={prior_only}: empirical var {emp_var} far from {exact_var}"
        );
    }
}

#[test]
fn issue_426_brms_gamma_poisson_and_row_dot_collapse_dim_1_to_0() {
    // 1. Multi-row `zeros(N) + X @ b` Gamma-Poisson (`N = 4, K = 1`).
    let gp_model = parse_model(BRMS_GAMMA_POISSON_SRC, "m_brms_gamma_poisson");
    for prior_only in [0_i64, 1_i64] {
        let mut data = BoundData::new();
        data.dim_sizes.insert("N".into(), 4);
        data.dim_sizes.insert("K".into(), 1);
        data.ints.insert("Y".into(), vec![3, 7, 2, 5]);
        data.reals.insert("X".into(), vec![1.0, 1.0, 1.0, 1.0]);
        data.ints.insert("prior_only".into(), vec![prior_only]);

        let plan = compile_plan_with_data(&gp_model, CompileOptions::default(), &data)
            .expect("compile gamma-poisson");
        assert_eq!(plan.conjugate_eliminations.len(), 1);
        assert_eq!(
            plan.conjugate_eliminations[0].certificate.rule_id,
            RULE_CONJUGATE_GAMMA_POISSON
        );
        verify_certificate(
            &plan.pre_density,
            &plan.post_constrained,
            &plan.conjugate_eliminations[0].certificate,
        )
        .expect("TCB verify_certificate must pass");

        let post = ReducedPosterior::bind(plan, &data).expect("bind gp");
        assert_eq!(
            post.layout().total_dim,
            0,
            "Gamma-Poisson 1-col X @ b must collapse dim 1 -> 0"
        );

        let (lp_marg, _) = eval_val_grad(&post, &[]);
        let expected_marg = if prior_only == 0 {
            analytical_gamma_poisson_log_pmf(2.5, 1.5, &[3, 7, 2, 5])
        } else {
            0.0
        };
        assert!(
            (lp_marg - expected_marg).abs() < 1e-12,
            "prior_only={prior_only}: GP marginal {lp_marg} != {expected_marg}"
        );

        let ref_data = bound_to_ref_data(&data);
        let ref_interp = RefInterpreter::new(&gp_model);
        let (name, b_vals, log_cond) = post
            .conditional_conjugate_draw_log_density(&[], 0, 77)
            .expect("gp cond draw");
        assert_eq!(name, "b");
        assert_eq!(b_vals.len(), 1);
        let mut params = ParamEnv::new();
        params.reals.insert("b".into(), b_vals);
        let Outcome::Finite(lp_ref) = ref_interp.eval_log_density(&ref_data, &params) else {
            panic!("RefInterpreter expected Finite");
        };
        assert!(((lp_marg + log_cond) - lp_ref).abs() < 1e-10);
    }

    // 2. Direct row-dot `X[i] @ b` Beta-Binomial (`N = 3, K = 1`).
    let rd_model = parse_model(BRMS_ROW_DOT_BETA_BINOM_SRC, "m_brms_row_dot");
    let mut rd_data = BoundData::new();
    rd_data.dim_sizes.insert("N".into(), 3);
    rd_data.dim_sizes.insert("K".into(), 1);
    rd_data.ints.insert("Y".into(), vec![4, 8, 5]);
    rd_data.ints.insert("trials".into(), vec![10, 12, 8]);
    rd_data.reals.insert("X".into(), vec![1.0, 1.0, 1.0]);
    rd_data.ints.insert("prior_only".into(), vec![0]);

    let rd_plan = compile_plan_with_data(&rd_model, CompileOptions::default(), &rd_data)
        .expect("compile row-dot");
    assert_eq!(rd_plan.conjugate_eliminations.len(), 1);
    let rd_post = ReducedPosterior::bind(rd_plan, &rd_data).expect("bind row-dot");
    assert_eq!(rd_post.layout().total_dim, 0);
    let (lp_marg, _) = eval_val_grad(&rd_post, &[]);
    let expected = analytical_beta_binomial_log_pmf(2.0, 3.0, &[4, 8, 5], &[10, 12, 8]);
    assert!((lp_marg - expected).abs() < 1e-12);

    // 3. Transposed `X: real[K, N]` row-dot `b @ X[i]` with mixed per-row missingness mask
    //    `is_missing = [0, 1, 0, 1, 0]` (masked rows carry out-of-range counts to verify NaN/mask safety).
    let tr_model = parse_model(
        BRMS_TRANSPOSED_ROW_DOT_MASKED_SRC,
        "m_brms_transposed_masked",
    );
    let mut tr_data = BoundData::new();
    tr_data.dim_sizes.insert("N".into(), 5);
    tr_data.dim_sizes.insert("K".into(), 1);
    tr_data.ints.insert("Y".into(), vec![3, 999, 7, 999, 2]);
    tr_data.ints.insert("trials".into(), vec![10, 5, 12, 5, 8]);
    tr_data
        .reals
        .insert("X".into(), vec![1.0, 1.0, 1.0, 1.0, 1.0]);
    tr_data
        .ints
        .insert("is_missing".into(), vec![0, 1, 0, 1, 0]);

    let tr_plan = compile_plan_with_data(&tr_model, CompileOptions::default(), &tr_data)
        .expect("compile transposed masked");
    assert_eq!(tr_plan.conjugate_eliminations.len(), 1);
    let tr_conj = &tr_plan.conjugate_eliminations[0];
    assert!(
        matches!(
            tr_conj.obs_factors[0].access,
            ConjugateObsAccess::UnitDesignCol {
                transposed: true,
                ..
            }
        ),
        "expected UnitDesignCol with transposed=true, got {:?}",
        tr_conj.obs_factors[0].access
    );
    verify_certificate(
        &tr_plan.pre_density,
        &tr_plan.post_constrained,
        &tr_conj.certificate,
    )
    .expect("TCB verify_certificate must pass for transposed masked UnitDesignCol");

    let tr_post = ReducedPosterior::bind(tr_plan, &tr_data).expect("bind transposed masked");
    assert_eq!(tr_post.layout().total_dim, 0);
    let (tr_lp_marg, _) = eval_val_grad(&tr_post, &[]);
    // Only unmasked rows [0, 2, 4] contribute: Y = [3, 7, 2], trials = [10, 12, 8].
    let tr_expected = analytical_beta_binomial_log_pmf(2.0, 3.0, &[3, 7, 2], &[10, 12, 8]);
    assert!(
        (tr_lp_marg - tr_expected).abs() < 1e-12,
        "transposed masked marginal {tr_lp_marg} != {tr_expected}"
    );

    let ref_data = bound_to_ref_data(&tr_data);
    let ref_interp = RefInterpreter::new(&tr_model);
    let (name, b_vals, log_cond) = tr_post
        .conditional_conjugate_draw_log_density(&[], 0, 123)
        .expect("transposed masked cond draw");
    assert_eq!(name, "b");
    assert_eq!(b_vals.len(), 1);
    let mut params = ParamEnv::new();
    params.reals.insert("b".into(), b_vals);
    let Outcome::Finite(lp_ref) = ref_interp.eval_log_density(&ref_data, &params) else {
        panic!("RefInterpreter expected Finite");
    };
    assert!(
        ((tr_lp_marg + log_cond) - lp_ref).abs() < 1e-10,
        "transposed masked Bayes factorization mismatch: {} != {lp_ref}",
        tr_lp_marg + log_cond
    );
}

#[test]
fn issue_426_part1_negative_controls_and_bind_time_fail_closed() {
    let model = parse_model(BRMS_B2_1_SRC, "m_ch02_01_b2_1");

    // 1. `K == 2` cleanly declines without error.
    let mut k2_data = BoundData::new();
    k2_data.dim_sizes.insert("N".into(), 2);
    k2_data.dim_sizes.insert("K".into(), 2);
    k2_data.ints.insert("Y".into(), vec![3, 4]);
    k2_data.ints.insert("trials".into(), vec![10, 10]);
    k2_data.reals.insert("X".into(), vec![1.0, 1.0, 1.0, 1.0]);
    k2_data.ints.insert("prior_only".into(), vec![0]);
    let k2_plan =
        compile_plan_with_data(&model, CompileOptions::default(), &k2_data).expect("compile K=2");
    assert!(
        k2_plan.conjugate_eliminations.is_empty(),
        "K == 2 must decline conjugate_beta_binomial"
    );

    // 2. Non-unit `X = [[2.0]]` cleanly declines without error.
    let mut non_unit_data = BoundData::new();
    non_unit_data.dim_sizes.insert("N".into(), 1);
    non_unit_data.dim_sizes.insert("K".into(), 1);
    non_unit_data.ints.insert("Y".into(), vec![24]);
    non_unit_data.ints.insert("trials".into(), vec![36]);
    non_unit_data.reals.insert("X".into(), vec![2.0]);
    non_unit_data.ints.insert("prior_only".into(), vec![0]);
    let non_unit_plan = compile_plan_with_data(&model, CompileOptions::default(), &non_unit_data)
        .expect("compile X=2");
    assert!(
        non_unit_plan.conjugate_eliminations.is_empty(),
        "X = [[2.0]] must decline conjugate_beta_binomial"
    );

    // 3. Non-Beta prior cleanly declines without error.
    let non_beta_model = parse_model(BRMS_NON_BETA_PRIOR_SRC, "m_brms_non_beta");
    let mut unit_data = BoundData::new();
    unit_data.dim_sizes.insert("N".into(), 1);
    unit_data.dim_sizes.insert("K".into(), 1);
    unit_data.ints.insert("Y".into(), vec![24]);
    unit_data.ints.insert("trials".into(), vec![36]);
    unit_data.reals.insert("X".into(), vec![1.0]);
    unit_data.ints.insert("prior_only".into(), vec![0]);
    let non_beta_plan =
        compile_plan_with_data(&non_beta_model, CompileOptions::default(), &unit_data)
            .expect("compile non-beta");
    assert!(
        non_beta_plan.conjugate_eliminations.is_empty(),
        "non-Beta prior must decline conjugate_beta_binomial"
    );

    // 4. Bind-time fail-closed guard: plan compiled for `K=1, X=[[1.0]]` MUST fail to bind
    //    when given mismatched `X = [[2.0]]` or `K = 2`!
    let valid_plan = compile_plan_with_data(&model, CompileOptions::default(), &unit_data)
        .expect("compile b2.1");
    assert_eq!(valid_plan.conjugate_eliminations.len(), 1);
    assert!(
        ReducedPosterior::bind(valid_plan.clone(), &non_unit_data).is_err(),
        "binding UnitDesignCol plan to X=[[2.0]] must fail closed"
    );
    assert!(
        ReducedPosterior::bind(valid_plan, &k2_data).is_err(),
        "binding UnitDesignCol plan to K=2 must fail closed"
    );
}

#[test]
fn issue_426_brms_b13_2_binomial_logit_partial_center_fires_with_exact_parity() {
    let model = parse_model(BRMS_B13_2_SRC, "m_ch13_02_b13_2");
    // 12 tanks with strongly varying trial counts (sparse n=4, medium n=16, dense n=60)
    // and varying survival counts (mimicking Ch13:b13.2 reedfrogs).
    let n = 12usize;
    let trials = vec![4, 4, 6, 8, 16, 16, 20, 25, 45, 50, 60, 60];
    let y = vec![3, 1, 5, 4, 12, 5, 16, 10, 38, 15, 32, 48];
    let j_1: Vec<i64> = (0..12_i64).collect();
    let z_1_1 = vec![1.0; n];

    let mut data = BoundData::new();
    data.dim_sizes.insert("N".into(), n);
    data.dim_sizes.insert("M_1".into(), 1);
    data.dim_sizes.insert("N_1".into(), n);
    data.ints.insert("Y".into(), y);
    data.ints.insert("trials".into(), trials);
    data.ints.insert("J_1".into(), j_1);
    data.reals.insert("Z_1_1".into(), z_1_1);
    data.ints.insert("prior_only".into(), vec![0]);

    let opts = CompileOptions::default();
    let plan = compile_plan_with_data(&model, opts, &data).expect("compile b13.2");
    assert_eq!(
        plan.partial_centerings.len(),
        1,
        "Pass 5 partial_center must fire on brms b13.2 Binomial-logit GLMM"
    );
    let pc = &plan.partial_centerings[0];
    assert_eq!(pc.certificate.rule_id, RULE_PARTIAL_CENTER);
    assert!(pc.from_non_centered);
    assert!(pc.unit_leading_dim.is_some());
    assert!(pc.scaled_det_var.is_some());
    verify_certificate(&plan.pre_density, &plan.post_constrained, &pc.certificate)
        .expect("TCB verify_certificate must pass for brms non-centered partial_center");

    assert_eq!(pc.alphas.len(), n);
    let min_a = pc.alphas.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = pc.alphas.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        min_a > 0.0 && max_a < 1.0 && (max_a - min_a) > 0.15,
        "expected non-trivial varying per-group alphas across sparse vs dense tanks, got {:?}",
        pc.alphas
    );
    // Sparse tank (n=4) must have strictly larger alpha (more non-centered) than dense tank (n=60).
    assert!(
        pc.alphas[0] > pc.alphas[10],
        "sparse tank alpha {} should exceed dense tank alpha {}",
        pc.alphas[0],
        pc.alphas[10]
    );

    let post_pc = ReducedPosterior::bind(plan.clone(), &data).expect("bind pc");
    let baseline_plan = compile_plan_with_data(&model, opts.with_partial_centering(false), &data)
        .expect("compile baseline");
    assert!(baseline_plan.partial_centerings.is_empty());
    let post_base = ReducedPosterior::bind(baseline_plan, &data).expect("bind baseline");
    assert_eq!(post_pc.layout().total_dim, post_base.layout().total_dim);

    // Probe parameter vector: [Intercept, log(sd_1[0]), z_1_pc[0..12]]
    let mut q_pc = vec![0.0_f64; post_pc.layout().total_dim];
    q_pc[0] = 0.35; // Intercept
    q_pc[1] = -0.4; // log(sd_1[0]) => sd_1[0] = exp(-0.4)
    for g in 0..n {
        q_pc[2 + g] = -0.6 + 0.11 * (g as f64);
    }

    // 1. Exact analytic gradient parity vs central finite differences (< 1e-7).
    let (lp_pc, grad_pc) = eval_val_grad(&post_pc, &q_pc);
    let fd_grad = central_fd_grad(&post_pc, &q_pc, 1e-6);
    for (i, (&ga, &gf)) in grad_pc.iter().zip(&fd_grad).enumerate() {
        let diff = (ga - gf).abs();
        let tol = 1e-7 * (1.0 + gf.abs());
        assert!(
            diff < tol,
            "b13.2 grad[{i}] mismatch: analytic={ga}, fd={gf}, diff={diff:.3e}"
        );
    }

    // 2. Exact Jacobian-adjusted density parity vs `enable_partial_centering = false` (< 1e-10)
    //    AND exact `Reconstructor` + zero-alloc `reconstruct_flat_into` recovery of `z_1`!
    let sd_1 = q_pc[1].exp();
    let draw = post_pc.reconstruct(&q_pc, 1).expect("reconstruct");
    let z_1_rec = &draw.values["z_1"];
    assert_eq!(z_1_rec.len(), n);

    let flat_targets: Vec<(&str, usize)> = (0..n).map(|g| ("z_1", g)).collect();
    let flat_plan = post_pc
        .compile_flat_reconstruct_plan(&flat_targets, &[])
        .expect("prepare flat reconstruct");
    let mut flat_scratch = ReconstructScratch::default();
    let mut flat_out = vec![0.0_f64; flat_plan.out_dim()];
    post_pc
        .reconstruct_flat_into(&q_pc, 1, &flat_plan, &mut flat_scratch, &mut flat_out)
        .expect("flat reconstruct");
    assert_eq!(&flat_out[..n], z_1_rec.as_slice());

    let mut q_base = vec![0.0_f64; post_base.layout().total_dim];
    q_base[0] = q_pc[0];
    q_base[1] = q_pc[1];
    let mut expected_log_jac = 0.0_f64;
    for g in 0..n {
        let one_m_a = 1.0 - pc.alphas[g];
        let z_expected = sd_1.powf(-one_m_a) * q_pc[2 + g];
        assert!(
            (z_1_rec[g] - z_expected).abs() < 1e-12,
            "reconstructed z_1[{g}]={} != expected {z_expected}",
            z_1_rec[g]
        );
        q_base[2 + g] = z_expected;
        expected_log_jac -= one_m_a * sd_1.ln();
    }

    let nc_jac = post_pc.non_center_jacobian(&q_pc).expect("nc jacobian");
    assert!(
        (nc_jac - expected_log_jac).abs() < 1e-12,
        "non_center_jacobian {nc_jac} != expected {expected_log_jac}"
    );

    let (lp_base, _) = eval_val_grad(&post_base, &q_base);
    assert!(
        (lp_pc - (lp_base + expected_log_jac)).abs() < 1e-10,
        "b13.2 Jacobian-adjusted parity vs baseline failed: lp_pc={lp_pc}, lp_base+jac={}",
        lp_base + expected_log_jac
    );

    // 3. Exact `RefInterpreter` parity (< 1e-10) on original model!
    let ref_data = bound_to_ref_data(&data);
    let mut ref_params = ParamEnv::new();
    ref_params.reals.insert("Intercept".into(), vec![q_pc[0]]);
    ref_params.reals.insert("sd_1".into(), vec![sd_1]);
    ref_params.reals.insert("z_1".into(), z_1_rec.clone());
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("RefInterpreter expected Finite");
    };
    // Add Pass 6 bijector Jacobian for `sd_1` (`ln(sd_1) = q_pc[1]`).
    let total_ref = lp_ref + q_pc[1] + expected_log_jac;
    assert!(
        (lp_pc - total_ref).abs() < 1e-10,
        "b13.2 RefInterpreter parity failed: lp_pc={lp_pc}, lp_ref+bij+pc_jac={total_ref}"
    );

    // 4. `prior_only == 1` (all observations masked => zero Fisher info => already non-centered):
    //    `partial_center` cleanly declines no-op rewrite!
    let mut prior_only_data = data;
    prior_only_data.ints.insert("prior_only".into(), vec![1]);
    let po_plan = compile_plan_with_data(&model, opts, &prior_only_data).expect("compile po");
    assert!(
        po_plan.partial_centerings.is_empty(),
        "prior_only == 1 has zero active observations and should keep pure non-centered form"
    );
}

#[test]
fn issue_426_brms_1d_and_crossed_poisson_glmm_with_non_unit_data_z() {
    let model = parse_model(BRMS_CROSSED_POISSON_1D_SRC, "m_brms_crossed_poisson");
    let n = 16usize;
    let n_1 = 4usize;
    let n_2 = 4usize;
    let mut data = BoundData::new();
    data.dim_sizes.insert("N".into(), n);
    data.dim_sizes.insert("M_1".into(), 1);
    data.dim_sizes.insert("N_1".into(), n_1);
    data.dim_sizes.insert("N_2".into(), n_2);
    data.ints.insert(
        "Y".into(),
        vec![1, 2, 0, 1, 8, 12, 9, 11, 2, 3, 15, 18, 0, 1, 20, 22],
    );
    data.ints.insert(
        "J_1".into(),
        vec![0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
    );
    data.ints.insert(
        "J_2".into(),
        vec![0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3],
    );
    // General `Stage::Data` varying-slope covariates (not constant 1.0!).
    data.reals.insert(
        "Z_1_1".into(),
        vec![
            0.5, 0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0,
        ],
    );
    data.reals.insert("Z_2_1".into(), vec![1.0; n]);
    data.ints.insert("prior_only".into(), vec![0]);

    let opts = CompileOptions::default();
    let plan = compile_plan_with_data(&model, opts, &data).expect("compile crossed poisson");
    assert_eq!(
        plan.partial_centerings.len(),
        2,
        "Pass 5 partial_center must fire on BOTH crossed non-centered 1D random-effect blocks"
    );
    plan.replay_certificates()
        .expect("all emitted certificates must replay through TCB");

    let post_pc = ReducedPosterior::bind(plan.clone(), &data).expect("bind crossed pc");
    let q: Vec<f64> = (0..post_pc.layout().total_dim)
        .map(|i| -0.3 + 0.08 * (i as f64))
        .collect();

    // Analytic gradient parity vs central FD (< 1e-7).
    let (lp_pc, grad_pc) = eval_val_grad(&post_pc, &q);
    let fd_grad = central_fd_grad(&post_pc, &q, 1e-6);
    for (i, (&ga, &gf)) in grad_pc.iter().zip(&fd_grad).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "crossed poisson grad[{i}] mismatch: analytic={ga}, fd={gf}"
        );
    }

    // RefInterpreter exact parity (< 1e-10).
    let draw = post_pc.reconstruct(&q, 1).expect("reconstruct crossed");
    let nc_jac = post_pc.non_center_jacobian(&q).expect("nc_jac");
    let ref_data = bound_to_ref_data(&data);
    let mut ref_params = ParamEnv::new();
    ref_params
        .reals
        .insert("Intercept".into(), draw.values["Intercept"].clone());
    ref_params
        .reals
        .insert("sd_1".into(), draw.values["sd_1"].clone());
    ref_params
        .reals
        .insert("sd_2".into(), draw.values["sd_2"].clone());
    ref_params
        .reals
        .insert("z_1".into(), draw.values["z_1"].clone());
    ref_params
        .reals
        .insert("z_2".into(), draw.values["z_2"].clone());
    let Outcome::Finite(lp_ref) =
        RefInterpreter::new(&model).eval_log_density(&ref_data, &ref_params)
    else {
        panic!("RefInterpreter expected Finite");
    };
    let sd_1 = draw.values["sd_1"][0];
    let sd_2 = draw.values["sd_2"][0];
    let total_ref = lp_ref + sd_1.ln() + sd_2.ln() + nc_jac;
    assert!(
        (lp_pc - total_ref).abs() < 1e-10,
        "crossed poisson RefInterpreter parity failed: lp_pc={lp_pc}, expected={total_ref}"
    );
}

#[test]
fn issue_426_part2_negative_controls_and_forged_tcb_witness_rejection() {
    // 1. Parameter-dependent `Z_1_1` (`z_param[i]`) cleanly declines `partial_center`.
    let param_z_model = parse_model(BRMS_PARAM_Z_DECLINE_SRC, "m_brms_param_z");
    let mut pz_data = BoundData::new();
    pz_data.dim_sizes.insert("N".into(), 6);
    pz_data.dim_sizes.insert("M_1".into(), 1);
    pz_data.dim_sizes.insert("N_1".into(), 6);
    pz_data.ints.insert("Y".into(), vec![3, 8, 12, 18, 22, 30]);
    pz_data
        .ints
        .insert("trials".into(), vec![10, 15, 20, 30, 40, 50]);
    pz_data.ints.insert("J_1".into(), vec![0, 1, 2, 3, 4, 5]);
    pz_data.ints.insert("prior_only".into(), vec![0]);

    let pz_plan = compile_plan_with_data(&param_z_model, CompileOptions::default(), &pz_data)
        .expect("compile param_z");
    assert!(
        pz_plan.partial_centerings.is_empty(),
        "parameter-dependent Z_1_1 MUST decline Pass 5 partial_center"
    );

    // 2. `M_1 == 2` cleanly declines `partial_center`.
    let b13_model = parse_model(BRMS_B13_2_SRC, "m_ch13_02_b13_2");
    let mut m2_data = BoundData::new();
    m2_data.dim_sizes.insert("N".into(), 4);
    m2_data.dim_sizes.insert("M_1".into(), 2);
    m2_data.dim_sizes.insert("N_1".into(), 4);
    m2_data.ints.insert("Y".into(), vec![3, 8, 12, 18]);
    m2_data.ints.insert("trials".into(), vec![10, 15, 20, 30]);
    m2_data.ints.insert("J_1".into(), vec![0, 1, 2, 3]);
    m2_data.reals.insert("Z_1_1".into(), vec![1.0; 4]);
    m2_data.ints.insert("prior_only".into(), vec![0]);
    let m2_plan = compile_plan_with_data(&b13_model, CompileOptions::default(), &m2_data)
        .expect("compile M_1=2");
    assert!(
        m2_plan.partial_centerings.is_empty(),
        "M_1 == 2 MUST decline Pass 5 partial_center"
    );

    // 3. Forged TCB PartialCenterWitness mutants MUST be rejected by `verify_certificate`!
    let mut m1_data = m2_data.clone();
    m1_data.dim_sizes.insert("M_1".into(), 1);
    let valid_plan = compile_plan_with_data(&b13_model, CompileOptions::default(), &m1_data)
        .expect("compile valid b13.2");
    let pc = &valid_plan.partial_centerings[0];
    let CertWitness::PartialCenter(base_w) = &pc.certificate.witness else {
        panic!("expected PartialCenterWitness");
    };

    // Mutant A: flip `from_non_centered` to `false` on a non-centered rewrite -> REJECTED!
    let mut w_flip = base_w.clone();
    w_flip.from_non_centered = false;
    let cert_flip = RewriteCertificate::seal(
        RULE_PARTIAL_CENTER,
        THEOREM_PARTIAL_CENTER,
        valid_plan.pre_density.model_hash,
        valid_plan.pre_density.content_hash(),
        valid_plan.post_constrained.content_hash(),
        CertWitness::PartialCenter(w_flip),
    );
    assert!(
        verify_certificate(
            &valid_plan.pre_density,
            &valid_plan.post_constrained,
            &cert_flip
        )
        .is_err(),
        "TCB must reject forged from_non_centered=false witness"
    );

    // Mutant B: drop `scaled_det_var` while leaving `r_1_1` modified in `post` -> REJECTED!
    let mut w_no_det = base_w.clone();
    w_no_det.scaled_det_var = None;
    let cert_no_det = RewriteCertificate::seal(
        RULE_PARTIAL_CENTER,
        THEOREM_PARTIAL_CENTER,
        valid_plan.pre_density.model_hash,
        valid_plan.pre_density.content_hash(),
        valid_plan.post_constrained.content_hash(),
        CertWitness::PartialCenter(w_no_det),
    );
    assert!(
        verify_certificate(
            &valid_plan.pre_density,
            &valid_plan.post_constrained,
            &cert_no_det
        )
        .is_err(),
        "TCB must reject forged witness omitting modified scaled_det_var"
    );

    // Mutant C: bind valid M_1==1 plan against M_1==2 data -> REJECTED at bind time!
    assert!(
        ReducedPosterior::bind(valid_plan, &m2_data).is_err(),
        "binding M_1==1 partial_center plan to M_1==2 data must fail closed"
    );
}
