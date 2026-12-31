//! Exhaustive `v0.10.0` Tier 1 Tracks T1.6 & T1.7 parity, extreme-tail stability,
//! domain-rejection, and 4th-order central finite-difference AD verification suite.

#![allow(clippy::too_many_lines, clippy::cast_precision_loss)]

use numenomics_model::{DistFamily, Outcome, Posterior, SourceSpan, check_model};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::math::scalar_dist_logp;
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn fd_grad(post: &ReducedPosterior, q: &[f64], base_h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        let h = base_h * q[i].abs().max(1.0);
        qp[i] = q[i] + h;
        let Outcome::Finite(p1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(m1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] + 2.0 * h;
        let Outcome::Finite(p2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +2h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] - 2.0 * h;
        let Outcome::Finite(m2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -2h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i];
        out[i] = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * h);
    }
    out
}

fn ref_unconstrained_lp(
    model: &numenomics_model::Model,
    post: &ReducedPosterior,
    data: &DataEnv,
    q: &[f64],
) -> Outcome {
    let (_, jac) = post.forward_transform(q).expect("forward_transform");
    let draw = post.reconstruct(q, 0).expect("reconstruct");
    let param_env = ParamEnv {
        reals: draw.values,
        discrete: BTreeMap::new(),
    };
    let interp = RefInterpreter::new(model);
    match interp.eval_log_density(data, &param_env) {
        Outcome::Finite(lp) => Outcome::Finite(lp + jac),
        other => other,
    }
}

fn assert_compiled_ref_and_ad_parity(
    src: &str,
    model_name: &str,
    bound: &BoundData,
    data_env: &DataEnv,
    q_points: &[Vec<f64>],
    fd_h: f64,
    grad_tol: f64,
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name))
        .unwrap_or_else(|e| panic!("compile `{model_name}` failed: {e}"));
    check_model(&model).unwrap_or_else(|e| panic!("check `{model_name}` failed: {e:?}"));
    let plan = compile_plan(&model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("plan `{model_name}` failed: {e}"));
    let post = ReducedPosterior::bind(plan, bound)
        .unwrap_or_else(|e| panic!("bind `{model_name}` failed: {e}"));
    assert!(
        post.direct_compiled_density().is_some(),
        "`{model_name}` must lower directly to CompiledDensity"
    );
    let mut ev = post.evaluator();
    for (idx, q) in q_points.iter().enumerate() {
        let mut grad = vec![0.0; q.len()];
        let comp = ev.value_grad(q, &mut grad);
        let reference = ref_unconstrained_lp(&model, &post, data_env, q);
        let (Outcome::Finite(c_lp), Outcome::Finite(r_lp)) = (comp.clone(), reference.clone())
        else {
            panic!("`{model_name}` pt[{idx}] q={q:?}: comp={comp:?}, ref={reference:?}");
        };
        let lp_tol = 1e-10 * (1.0 + r_lp.abs());
        assert!(
            (c_lp - r_lp).abs() <= lp_tol,
            "`{model_name}` pt[{idx}] lp mismatch: comp={c_lp}, ref={r_lp}, diff={}",
            (c_lp - r_lp).abs()
        );
        let fd = fd_grad(&post, q, fd_h);
        for (j, (&ag, &fg)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                ag.is_finite(),
                "`{model_name}` pt[{idx}] grad[{j}] non-finite: {ag}"
            );
            let tol = grad_tol * (1.0 + fg.abs());
            assert!(
                (ag - fg).abs() <= tol,
                "`{model_name}` pt[{idx}] grad[{j}] mismatch: ad={ag}, fd={fg}, diff={}",
                (ag - fg).abs()
            );
        }
    }
}

#[test]
fn t1_6_mv_student_t_and_chol_exact_parity_and_domain_guards() {
    // 1. Exact covariance vs Cholesky equivalence (`mvStudentT_chol_logPdf_eq`) + AD parity.
    let src_cov = r"
model mvt_cov[D](y: real[D], L_data: real[D, D]) {
    nu: positive ~ gamma(4.0, 1.0)
    mu: real[D] ~ normal(0.0, 2.0)
    Sigma = lower_self_transpose(L_data)
    observe y ~ mv_student_t(nu, mu, Sigma)
}
";
    let src_chol = r"
model mvt_chol[D](y: real[D], L_data: real[D, D]) {
    nu: positive ~ gamma(4.0, 1.0)
    mu: real[D] ~ normal(0.0, 2.0)
    observe y ~ mv_student_t_chol(nu, mu, L_data)
}
";
    let l_data = vec![1.5, 0.0, 0.0, 0.4, 1.1, 0.0, -0.3, 0.5, 0.9];
    let y = vec![0.7, -1.2, 2.1];
    let bound = BoundData::new()
        .with_dim("D", 3)
        .with_reals("y", y.clone())
        .with_reals("L_data", l_data.clone());
    let data_env = DataEnv::new()
        .with_dim("D", 3)
        .with_reals("y", y)
        .with_reals("L_data", l_data);
    let q_pts = vec![
        vec![1.2, 0.3, -0.5, 0.8],
        vec![-0.4, -1.1, 0.7, -0.2],
        vec![2.5, 0.0, 0.0, 0.0],
    ];
    assert_compiled_ref_and_ad_parity(src_cov, "mvt_cov", &bound, &data_env, &q_pts, 1e-4, 1e-7);
    assert_compiled_ref_and_ad_parity(src_chol, "mvt_chol", &bound, &data_env, &q_pts, 1e-4, 1e-7);

    // Pointwise equality between mv_student_t(nu, mu, L L^T) and mv_student_t_chol(nu, mu, L).
    let reg = ModuleRegistry::new();
    let m_cov = compile_source(src_cov, &reg, Some("mvt_cov")).unwrap();
    let m_chol = compile_source(src_chol, &reg, Some("mvt_chol")).unwrap();
    let p_cov = ReducedPosterior::bind(
        compile_plan(&m_cov, CompileOptions::default()).unwrap(),
        &bound,
    )
    .unwrap();
    let p_chol = ReducedPosterior::bind(
        compile_plan(&m_chol, CompileOptions::default()).unwrap(),
        &bound,
    )
    .unwrap();
    let mut e_cov = p_cov.evaluator();
    let mut e_chol = p_chol.evaluator();
    for q in &q_pts {
        let mut g1 = vec![0.0; q.len()];
        let mut g2 = vec![0.0; q.len()];
        let Outcome::Finite(v1) = e_cov.value_grad(q, &mut g1) else {
            panic!("cov failed");
        };
        let Outcome::Finite(v2) = e_chol.value_grad(q, &mut g2) else {
            panic!("chol failed");
        };
        assert!((v1 - v2).abs() < 1e-12, "cov={v1} vs chol={v2}");
        for (a, b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() < 1e-11, "grad mismatch: {a} vs {b}");
        }
    }

    // 2. Dynamic `L` with `chol_corr` + positive scale vector (AD wrt L, mu, nu).
    let src_dyn = r"
model mvt_dyn[D](y: real[D]) {
    nu: positive ~ gamma(3.0, 0.5)
    mu: real[D] ~ normal(0.0, 2.0)
    tau: positive[D] ~ exponential(1.0)
    L_omega: chol_corr[D] ~ lkj_corr_chol(2.0)
    L = diag_pre_multiply(tau, L_omega)
    observe y ~ mv_student_t_chol(nu, mu, L)
}
";
    let b_dyn = BoundData::new()
        .with_dim("D", 3)
        .with_reals("y", vec![0.4, -0.9, 1.3]);
    let d_dyn = DataEnv::new()
        .with_dim("D", 3)
        .with_reals("y", vec![0.4, -0.9, 1.3]);
    let q_dyn = vec![vec![1.0, 0.2, -0.3, 0.4, 0.1, -0.2, 0.3, 0.25, -0.15, 0.4]];
    assert_compiled_ref_and_ad_parity(src_dyn, "mvt_dyn", &b_dyn, &d_dyn, &q_dyn, 1e-4, 1e-7);

    // 3. Domain rejection: singular / non-positive-diagonal L rejected as OutsideSupport in BOTH ref & compiled!
    let src_bad_l = r"
model mvt_bad_l[D](y: real[D]) {
    d0 ~ normal(0.0, 2.0)
    L = vec_like(y, d0, 0.0)
    L_mat = diag(L)
    observe y ~ mv_student_t_chol(4.0, zeros(D), L_mat)
}
";
    let reg = ModuleRegistry::new();
    let m_bad = compile_source(src_bad_l, &reg, Some("mvt_bad_l")).unwrap();
    let b_bad = BoundData::new()
        .with_dim("D", 2)
        .with_reals("y", vec![0.5, -0.2]);
    let d_bad = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("y", vec![0.5, -0.2]);
    let p_bad = ReducedPosterior::bind(
        compile_plan(&m_bad, CompileOptions::default()).unwrap(),
        &b_bad,
    )
    .unwrap();
    let mut e_bad = p_bad.evaluator();
    for bad_d0 in [0.0, -0.5] {
        let mut g = [0.0];
        let c = e_bad.value_grad(&[bad_d0], &mut g);
        let r = ref_unconstrained_lp(&m_bad, &p_bad, &d_bad, &[bad_d0]);
        assert!(
            matches!(c, Outcome::OutsideSupport),
            "compiled must reject L_00={bad_d0}, got {c:?}"
        );
        assert!(
            matches!(r, Outcome::OutsideSupport),
            "ref must reject L_00={bad_d0}, got {r:?}"
        );
    }
}

#[test]
fn t1_6_beta_proportion_logistic_gumbel_pareto_parity_and_extreme_tails() {
    // 1. beta_proportion(mu, kappa): lpdf + lcdf/lccdf + near mu -> 0, 1 + equivalence with Beta.
    let src_bp = r"
model bp_m[N](y: real[N]) {
    mu: unit ~ beta_proportion(0.4, 5.0)
    kappa: positive ~ gamma(2.0, 0.5)
    plate i in N {
        observe y[i] ~ beta_proportion(mu, kappa) | trunc(0.05, 0.95)
    }
}
";
    let b_bp = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y", vec![0.2, 0.55, 0.85]);
    let d_bp = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y", vec![0.2, 0.55, 0.85]);
    assert_compiled_ref_and_ad_parity(
        src_bp,
        "bp_m",
        &b_bp,
        &d_bp,
        &[vec![0.0, 1.5], vec![-4.0, 2.0], vec![4.0, 0.5]],
        1e-4,
        1e-6,
    );

    // Extreme near-boundary mu -> 1e-6 and 1 - 1e-6: exact match with Beta(mu*kappa, (1-mu)*kappa).
    let site = SourceSpan::SYNTHETIC;
    for &mu in &[1e-6, 0.25, 0.5, 1.0 - 1e-6] {
        let kappa = 12.0;
        let x = 0.37;
        let Outcome::Finite(lp_bp) =
            scalar_dist_logp(DistFamily::BetaProportion, x, &[mu, kappa], site)
        else {
            panic!("beta_proportion finite at mu={mu}");
        };
        let Outcome::Finite(lp_b) =
            scalar_dist_logp(DistFamily::Beta, x, &[mu * kappa, (1.0 - mu) * kappa], site)
        else {
            panic!("beta finite at mu={mu}");
        };
        assert!((lp_bp - lp_b).abs() < 1e-11, "mu={mu}: {lp_bp} vs {lp_b}");
    }

    // 2. logistic(mu, s): lpdf + trunc/cens + extreme tail stability at |z| = 500!
    let src_log = r"
model log_m(y: real) {
    mu ~ logistic(0.0, 2.0)
    s: positive ~ exponential(1.0)
    observe y ~ logistic(mu, s)
    observe 1.5 ~ logistic(mu, s) | cens(1.5, _)
    observe -2.0 ~ logistic(mu, s) | cens(_, -2.0)
}
";
    let b_log = BoundData::new().with_reals("y", vec![0.7]);
    let d_log = DataEnv::new().with_real("y", 0.7);
    assert_compiled_ref_and_ad_parity(
        src_log,
        "log_m",
        &b_log,
        &d_log,
        &[vec![0.3, 0.2], vec![-1.5, -0.4], vec![2.2, 0.8]],
        1e-4,
        1e-7,
    );

    // Extreme tail |z| = 500 for logistic (both +500 and -500) must be finite with exact AD!
    let src_log_tail = r"
model log_tail(y: real) {
    mu ~ normal(0.0, 1000.0)
    s: positive ~ exponential(1.0)
    observe y ~ logistic(mu, s)
}
";
    for y_val in [500.0_f64, -500.0_f64] {
        let b = BoundData::new().with_reals("y", vec![y_val]);
        let d = DataEnv::new().with_real("y", y_val);
        assert_compiled_ref_and_ad_parity(
            src_log_tail,
            "log_tail",
            &b,
            &d,
            &[vec![0.0, 0.0]],
            1e-4,
            1e-7,
        );
    }

    // 3. gumbel(mu, beta): lpdf + trunc/cens + extreme tail stability at z = +500, -500, and -800 guard!
    let src_gum = r"
model gum_m(y: real) {
    mu ~ gumbel(0.0, 2.0)
    beta: positive ~ exponential(1.0)
    observe y ~ gumbel(mu, beta)
    observe 1.2 ~ gumbel(mu, beta) | cens(1.2, _)
    observe -0.8 ~ gumbel(mu, beta) | cens(_, -0.8)
    observe 0.5 ~ gumbel(mu, beta) | trunc(-2.0, 4.0)
}
";
    let b_gum = BoundData::new().with_reals("y", vec![0.4]);
    let d_gum = DataEnv::new().with_real("y", 0.4);
    assert_compiled_ref_and_ad_parity(
        src_gum,
        "gum_m",
        &b_gum,
        &d_gum,
        &[vec![0.2, 0.1], vec![-1.0, 0.5], vec![1.5, -0.3]],
        1e-4,
        1e-7,
    );

    // Gumbel extreme tail z = +500 (right tail, finite & exact AD) and z = -500 (finite in f64)
    // and z = -800 (overflow guard -> clean non-NaN rejection).
    let src_gum_tail = r"
model gum_tail(y: real) {
    mu ~ normal(0.0, 1000.0)
    observe y ~ gumbel(mu, 1.0)
}
";
    let b_g500 = BoundData::new().with_reals("y", vec![500.0]);
    let d_g500 = DataEnv::new().with_real("y", 500.0);
    assert_compiled_ref_and_ad_parity(
        src_gum_tail,
        "gum_tail",
        &b_g500,
        &d_g500,
        &[vec![0.0]],
        1e-4,
        1e-7,
    );
    // At z = -500: exp(500) = 1.403e217 is finite in f64!
    let Outcome::Finite(g_neg500) = scalar_dist_logp(DistFamily::Gumbel, -500.0, &[0.0, 1.0], site)
    else {
        panic!("gumbel at z=-500 should be finite in f64");
    };
    assert!(g_neg500.is_finite() && g_neg500 < -1e216);
    // At z = -800: overflow-safe guard produces clean -inf (no NaN).
    let reg = ModuleRegistry::new();
    let m_gt = compile_source(src_gum_tail, &reg, Some("gum_tail")).unwrap();
    let p_g800 = ReducedPosterior::bind(
        compile_plan(&m_gt, CompileOptions::default()).unwrap(),
        &BoundData::new().with_reals("y", vec![-800.0]),
    )
    .unwrap();
    let mut e_g800 = p_g800.evaluator();
    let mut g = [0.0];
    let o_g800 = e_g800.value_grad(&[0.0], &mut g);
    assert!(
        matches!(o_g800, Outcome::OutsideSupport),
        "gumbel z=-800 must cleanly reject without NaN, got {o_g800:?}"
    );

    // 4. pareto(x_m, alpha): boundary x == x_m accepted (exact ln(alpha) - ln(x_m)), x < x_m rejected!
    let src_par = r"
model par_m(y: real) {
    alpha: positive ~ gamma(2.0, 1.0)
    observe y ~ pareto(2.0, alpha)
}
";
    let b_par_eq = BoundData::new().with_reals("y", vec![2.0]);
    let d_par_eq = DataEnv::new().with_real("y", 2.0);
    assert_compiled_ref_and_ad_parity(
        src_par,
        "par_m",
        &b_par_eq,
        &d_par_eq,
        &[vec![0.5], vec![1.2]],
        1e-4,
        1e-7,
    );
    let m_par = compile_source(src_par, &reg, Some("par_m")).unwrap();
    let p_par_lt = ReducedPosterior::bind(
        compile_plan(&m_par, CompileOptions::default()).unwrap(),
        &BoundData::new().with_reals("y", vec![1.999]),
    )
    .unwrap();
    let mut e_par_lt = p_par_lt.evaluator();
    let mut g = [0.0];
    assert!(matches!(
        e_par_lt.value_grad(&[0.5], &mut g),
        Outcome::OutsideSupport
    ));
}

#[test]
fn t1_6_zero_inflated_and_hurdle_parity_normalization_and_extreme_rates() {
    let site = SourceSpan::SYNTHETIC;
    // 1. Exact PMF normalization sum_{k=0..80} p(k) == 1.0 for all 4 discrete mixture families
    //    (proving hurdle families ALWAYS include the 1/(1 - p(0)) zero-truncation factor!).
    let cases: &[(DistFamily, &[f64])] = &[
        (DistFamily::ZeroInflatedPoisson, &[0.3, 2.5]),
        (DistFamily::ZeroInflatedPoisson, &[0.7, 1e-12]),
        (DistFamily::ZeroInflatedNegBinomial, &[0.35, 3.0, 2.0]),
        (DistFamily::HurdlePoisson, &[0.25, 2.5]),
        (DistFamily::HurdlePoisson, &[0.4, 1e-12]),
        (DistFamily::HurdlePoisson, &[0.4, 25.0]),
        (DistFamily::HurdleNegBinomial, &[0.3, 3.0, 2.0]),
        (DistFamily::HurdleNegBinomial, &[0.3, 1e-12, 2.0]),
    ];
    for &(fam, args) in cases {
        let mut total = 0.0_f64;
        for k in 0..=200 {
            let Outcome::Finite(lp) = scalar_dist_logp(fam, f64::from(k), args, site) else {
                panic!("{} failed at k={k}, args={args:?}", fam.as_str());
            };
            total += lp.exp();
        }
        assert!(
            (total - 1.0).abs() < 1e-12,
            "{} args={args:?} PMF sum={total} != 1.0",
            fam.as_str()
        );
    }

    // 2. CompiledDensity == RefInterpreter == FD AD parity across y=0 and y>0 + extreme lambda!
    let src_zi_h = r"
model zi_hurdle[N](y: int[N]) {
    theta_zip: unit ~ beta(2.0, 3.0)
    lam_zip: positive ~ gamma(2.0, 1.0)
    theta_zinb: unit ~ beta(2.0, 3.0)
    mu_zinb: positive ~ gamma(3.0, 1.0)
    phi_zinb: positive ~ gamma(2.0, 1.0)
    theta_hp: unit ~ beta(2.0, 3.0)
    lam_hp: positive ~ gamma(2.0, 1.0)
    theta_hnb: unit ~ beta(2.0, 3.0)
    mu_hnb: positive ~ gamma(3.0, 1.0)
    phi_hnb: positive ~ gamma(2.0, 1.0)
    plate i in N {
        observe y[i] ~ zero_inflated_poisson(theta_zip, lam_zip)
        observe y[i] ~ zero_inflated_neg_binomial(theta_zinb, mu_zinb, phi_zinb)
        observe y[i] ~ hurdle_poisson(theta_hp, lam_hp)
        observe y[i] ~ hurdle_neg_binomial(theta_hnb, mu_hnb, phi_hnb)
    }
}
";
    let ys = vec![0i64, 0, 1, 3, 7];
    let bound = BoundData::new().with_dim("N", 5).with_ints("y", ys.clone());
    let data_env = DataEnv::new().with_dim("N", 5).with_ints("y", ys);
    assert_compiled_ref_and_ad_parity(
        src_zi_h,
        "zi_hurdle",
        &bound,
        &data_env,
        &[
            vec![-0.5, 0.8, -0.3, 1.1, 0.5, -0.7, 0.9, -0.2, 1.2, 0.4],
            vec![0.8, -0.4, 0.6, 0.2, -0.5, 0.4, -0.3, 0.5, 0.1, -0.2],
        ],
        1e-4,
        1e-7,
    );

    // 3. Extreme hurdle_poisson rates: lambda = 1e-12 and lambda = 100.0 (compiled + ref + AD parity!).
    let src_hp_ext = r"
model hp_ext(y: int) {
    theta: unit ~ beta(2.0, 2.0)
    lam: positive ~ log_normal(0.0, 15.0)
    observe y ~ hurdle_poisson(theta, lam)
}
";
    let b_hp1 = BoundData::new().with_ints("y", vec![1]);
    let d_hp1 = DataEnv::new().with_ints("y", vec![1]);
    assert_compiled_ref_and_ad_parity(
        src_hp_ext,
        "hp_ext",
        &b_hp1,
        &d_hp1,
        &[
            vec![0.0, (1e-12_f64).ln()], // lambda = 1e-12
            vec![0.0, (100.0_f64).ln()], // lambda = 100
        ],
        1e-5,
        1e-5,
    );
}

#[test]
fn t1_7_all_linalg_and_array_ops_exact_ref_compiled_and_ad_parity() {
    let src = r"
model linalg_all[D, C](X: real[D, C], b: real[D], B: real[D, C]) {
    s: positive[D] ~ exponential(1.0)
    v: real[D] ~ normal(0.0, 1.0)
    L_corr: chol_corr[D] ~ lkj_corr_chol(2.0)
    L = diag_pre_multiply(s, L_corr)
    A = lower_self_transpose(L)
    L_rec = cholesky(A)
    sol_v = solve_lower(L_rec, b)
    sol_m = solve_lower(L_rec, B)
    ld = log_determinant(A)
    qf_v = quad_form(A, b)
    qf_m = quad_form(A, B)
    t_cp = tcrossprod(X)
    cp = crossprod(X)
    dp = diag_post_multiply(X, ones(C))
    tr_a = trace(A)
    dg_a = diagonal(A)
    cs_v = cumulative_sum(v)
    var_v = variance(v)
    sd_v = sd(v)
    w_eig = eigenvalues_sym(A)
    V_eig = eigenvectors_sym(A)
    // Sign-invariant spectral reconstruction: V * diag(w) * V' == A
    spec_tr = sum(square(V_eig @ b))
    hy = sum(hypot(v, s))
    fl = sum(floor(v))
    ce = sum(ceil(v))

    potential(s, v, L_corr) +=
        -0.1 * sum(square(sol_v))
        - 0.05 * sum(square(sol_m))
        - 0.2 * ld
        - 0.05 * qf_v
        - 0.02 * trace(qf_m)
        - 0.01 * trace(t_cp)
        - 0.01 * trace(cp)
        - 0.01 * sum(dp)
        - 0.05 * tr_a
        - 0.05 * sum(dg_a)
        - 0.05 * sum(square(cs_v))
        - 0.1 * var_v
        - 0.1 * sd_v
        - 0.05 * sum(w_eig)
        - 0.05 * spec_tr
        - 0.1 * hy
        - 0.01 * fl
        - 0.01 * ce
}
";
    let x_mat = vec![1.0, -0.5, 0.3, 1.2, -0.8, 0.7];
    let b_vec = vec![0.4, -0.9, 1.1];
    let b_mat = vec![0.2, 0.7, -0.5, 0.8, 1.0, -0.3];
    let bound = BoundData::new()
        .with_dim("D", 3)
        .with_dim("C", 2)
        .with_reals("X", x_mat.clone())
        .with_reals("b", b_vec.clone())
        .with_reals("B", b_mat.clone());
    let data_env = DataEnv::new()
        .with_dim("D", 3)
        .with_dim("C", 2)
        .with_reals("X", x_mat)
        .with_reals("b", b_vec)
        .with_reals("B", b_mat);
    // Avoid integer v[0] where floor/ceil jump.
    let q_pts = vec![
        vec![0.1, -0.2, 0.3, 0.35, -0.7, 1.2, 0.2, -0.3, 0.4],
        vec![-0.3, 0.4, -0.1, -1.35, 0.8, -0.4, -0.25, 0.35, -0.15],
    ];
    assert_compiled_ref_and_ad_parity(src, "linalg_all", &bound, &data_env, &q_pts, 1e-4, 1e-6);
}

#[test]
fn t1_7_linalg_domain_and_static_dimension_rejections() {
    let reg = ModuleRegistry::new();

    // 1. Static check_model rejects mismatched DimIds cleanly.
    let bad_dim_models = [
        r"model m[A, B](M: real[A, B]) { x ~ normal(0.0, 1.0)
          potential(x) += trace(M) }",
        r"model m[A, B](L: real[A, A], b: real[B]) { x ~ normal(0.0, 1.0)
          potential(x) += sum(solve_lower(L, b)) }",
        r"model m[A, B](v: real[A], M: real[B, A]) { x ~ normal(0.0, 1.0)
          potential(x) += sum(diag_pre_multiply(v, M)) }",
        r"model m[A, B](M: real[A, B], v: real[A]) { x ~ normal(0.0, 1.0)
          potential(x) += sum(diag_post_multiply(M, v)) }",
        r"model m[A, B](K: real[A, B]) { x ~ normal(0.0, 1.0)
          potential(x) += log_determinant(K) }",
    ];
    for (idx, src) in bad_dim_models.iter().enumerate() {
        assert!(
            compile_source(src, &reg, Some("m")).is_err(),
            "bad_dim_models[{idx}] must fail Pass 0 check_model"
        );
    }

    // 2. Runtime domain rejection: non-SPD matrix in `log_determinant` and non-positive diagonal
    //    in `solve_lower` reject cleanly in BOTH RefInterpreter and CompiledDensity!
    let src_bad_spd = r"
model bad_spd[D](y: real[D]) {
    d0 ~ normal(0.0, 2.0)
    M = diag(vec_like(y, d0, 1.0))
    potential(d0) += -0.5 * log_determinant(M)
}
";
    let m_spd = compile_source(src_bad_spd, &reg, Some("bad_spd")).unwrap();
    let b_spd = BoundData::new()
        .with_dim("D", 2)
        .with_reals("y", vec![1.0, 2.0]);
    let d_spd = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("y", vec![1.0, 2.0]);
    let p_spd = ReducedPosterior::bind(
        compile_plan(&m_spd, CompileOptions::default()).unwrap(),
        &b_spd,
    )
    .unwrap();
    let mut e_spd = p_spd.evaluator();
    let mut g = [0.0];
    assert!(matches!(
        e_spd.value_grad(&[-1.0], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&m_spd, &p_spd, &d_spd, &[-1.0]),
        Outcome::OutsideSupport
    ));

    let src_bad_sl = r"
model bad_sl[D](y: real[D]) {
    d0 ~ normal(0.0, 2.0)
    L = diag(vec_like(y, d0, 1.0))
    potential(d0) += -0.5 * sum(square(solve_lower(L, y)))
}
";
    let m_sl = compile_source(src_bad_sl, &reg, Some("bad_sl")).unwrap();
    let p_sl = ReducedPosterior::bind(
        compile_plan(&m_sl, CompileOptions::default()).unwrap(),
        &b_spd,
    )
    .unwrap();
    let mut e_sl = p_sl.evaluator();
    for bad in [0.0, -0.5] {
        assert!(matches!(
            e_sl.value_grad(&[bad], &mut g),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ref_unconstrained_lp(&m_sl, &p_sl, &d_spd, &[bad]),
            Outcome::OutsideSupport
        ));
    }

    // 3. Overflow-safe `hypot(1e200, 1e200)` stays finite (naive sqrt(a^2 + b^2) overflows to +inf).
    let src_hy = r"
model hy_big(scale: real) {
    a ~ normal(0.0, 1.0)
    h = hypot(scale * (1.0 + 0.01 * a), scale * (1.0 - 0.01 * a))
    potential(a) += -1e-200 * h
}
";
    let b_hy = BoundData::new().with_reals("scale", vec![1e200]);
    let d_hy = DataEnv::new().with_real("scale", 1e200);
    assert_compiled_ref_and_ad_parity(src_hy, "hy_big", &b_hy, &d_hy, &[vec![0.25]], 1e-4, 1e-6);
}
