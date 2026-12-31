//! Exhaustive `v0.10.0` Tier 1 Tracks T1.6 & T1.7 parity, extreme-tail stability,
//! domain-rejection, and 4th-order central finite-difference AD verification suite.

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]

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

    // Dynamic-only bad diagonal: `L = diag([d0, 1.0])` is valid for `d0 > 0` and rejected for
    // `d0 in [0.0, -0.5, f64::INFINITY]`.
    let src_dyn_bad_l = r"
model mvt_dyn_bad_l[D](y: real[D]) {
    d0 ~ normal(0.0, 2.0)
    L = vec_like(y, d0, 1.0)
    L_mat = diag(L)
    observe y ~ mv_student_t_chol(4.0, zeros(D), L_mat)
}
";
    let m_dyn_bad = compile_source(src_dyn_bad_l, &reg, Some("mvt_dyn_bad_l")).unwrap();
    let p_dyn_bad = ReducedPosterior::bind(
        compile_plan(&m_dyn_bad, CompileOptions::default()).unwrap(),
        &b_bad,
    )
    .unwrap();
    let mut e_dyn_bad = p_dyn_bad.evaluator();
    let mut g_ok = [0.0];
    let c_ok = e_dyn_bad.value_grad(&[1.5], &mut g_ok);
    let r_ok = ref_unconstrained_lp(&m_dyn_bad, &p_dyn_bad, &d_bad, &[1.5]);
    match (c_ok, r_ok) {
        (Outcome::Finite(vc), Outcome::Finite(vr)) => {
            assert!(
                (vc - vr).abs() < 1e-12,
                "mvt_dyn_bad_l valid d0=1.5 mismatch: c={vc} vs r={vr}"
            );
        }
        other => panic!("mvt_dyn_bad_l valid d0=1.5 expected Finite, got {other:?}"),
    }
    for bad_d0 in [0.0, -0.5, f64::INFINITY] {
        let mut g = [0.0];
        let c = e_dyn_bad.value_grad(&[bad_d0], &mut g);
        if bad_d0.is_finite() {
            assert!(
                matches!(c, Outcome::OutsideSupport),
                "compiled must reject dynamic L_00={bad_d0}, got {c:?}"
            );
            let r = ref_unconstrained_lp(&m_dyn_bad, &p_dyn_bad, &d_bad, &[bad_d0]);
            assert!(
                matches!(r, Outcome::OutsideSupport),
                "ref must reject dynamic L_00={bad_d0}, got {r:?}"
            );
        } else {
            assert!(
                !matches!(c, Outcome::Finite(_)),
                "compiled must reject non-finite dynamic L_00={bad_d0}, got {c:?}"
            );
        }
    }

    // Overflowing dynamic diagonal `L_00 = exp(u)` at finite `u = 1000.0` -> `+inf` on tape:
    // MUST be rejected by `AssertPosFinite` in compiled and rejected in ref!
    let src_dyn_inf_l = r"
model mvt_dyn_inf_l[D](y: real[D]) {
    u ~ normal(0.0, 2.0)
    L = vec_like(y, exp(u), 1.0)
    L_mat = diag(L)
    observe y ~ mv_student_t_chol(4.0, zeros(D), L_mat)
}
";
    let m_dyn_inf = compile_source(src_dyn_inf_l, &reg, Some("mvt_dyn_inf_l")).unwrap();
    let p_dyn_inf = ReducedPosterior::bind(
        compile_plan(&m_dyn_inf, CompileOptions::default()).unwrap(),
        &b_bad,
    )
    .unwrap();
    let mut e_dyn_inf = p_dyn_inf.evaluator();
    let mut g_inf = [0.0];
    let c_inf = e_dyn_inf.value_grad(&[1000.0], &mut g_inf);
    let r_inf = ref_unconstrained_lp(&m_dyn_inf, &p_dyn_inf, &d_bad, &[1000.0]);
    assert!(
        matches!(c_inf, Outcome::OutsideSupport),
        "compiled must reject overflowing dynamic L_00=exp(1000), got {c_inf:?}"
    );
    assert!(
        !matches!(r_inf, Outcome::Finite(_)),
        "ref must reject overflowing dynamic L_00=exp(1000), got {r_inf:?}"
    );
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
    // Singular diagonal (0.0) MUST be rejected in both evaluators.
    assert!(matches!(
        e_sl.value_grad(&[0.0], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&m_sl, &p_sl, &d_spd, &[0.0]),
        Outcome::OutsideSupport
    ));
    // Negative nonzero diagonal (-0.5) MUST be accepted cleanly (P2 #6) with exact parity & AD!
    assert_compiled_ref_and_ad_parity(
        src_bad_sl,
        "bad_sl",
        &b_spd,
        &d_spd,
        &[vec![-0.5], vec![-2.0]],
        1e-4,
        1e-7,
    );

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

#[test]
fn t1_6_t1_7_astra_r1_correctness_and_stability_regressions() {
    let reg = ModuleRegistry::new();
    let site = SourceSpan::SYNTHETIC;

    // [P1 #3] Exact non-negative integer enforcement for all 4 count mixtures in BOTH
    // CompiledDensity and RefInterpreter (constant data AND dynamic values):
    // 0.5, -1e-10, -1.0, and 1.0 + 1e-13 MUST be rejected as OutsideSupport.
    let bad_counts = [0.5_f64, -1e-10, -1.0, 1.0 + 1e-13];
    let mixture_models = [
        (
            "zip_obs",
            r"model zip_obs(y: real) {
                x ~ normal(0.0, 1.0)
                observe y ~ zero_inflated_poisson(0.3, exp(x))
            }",
        ),
        (
            "zinb_obs",
            r"model zinb_obs(y: real) {
                x ~ normal(0.0, 1.0)
                observe y ~ zero_inflated_neg_binomial(0.3, exp(x), 2.0)
            }",
        ),
        (
            "hp_obs",
            r"model hp_obs(y: real) {
                x ~ normal(0.0, 1.0)
                observe y ~ hurdle_poisson(0.3, exp(x))
            }",
        ),
        (
            "hnb_obs",
            r"model hnb_obs(y: real) {
                x ~ normal(0.0, 1.0)
                observe y ~ hurdle_neg_binomial(0.3, exp(x), 2.0)
            }",
        ),
    ];
    for (name, src) in mixture_models {
        let m = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&m, CompileOptions::default()).expect("plan");
        for &bad_y in &bad_counts {
            let b = BoundData::new().with_reals("y", vec![bad_y]);
            let d = DataEnv::new().with_real("y", bad_y);
            let p = ReducedPosterior::bind(plan.clone(), &b).expect("bind");
            let mut ev = p.evaluator();
            let mut g = [0.0];
            let co = ev.value_grad(&[0.2], &mut g);
            let ro = ref_unconstrained_lp(&m, &p, &d, &[0.2]);
            assert!(
                matches!(co, Outcome::OutsideSupport),
                "{name} compiled must reject y={bad_y}, got {co:?}"
            );
            assert!(
                matches!(ro, Outcome::OutsideSupport),
                "{name} ref must reject y={bad_y}, got {ro:?}"
            );
        }
    }

    // [P1 #4] Sign-sensitive eigenvector parity (`x * sum(eigenvectors_sym(A))` on A=[[3,1],[1,2]]
    // AND dynamic symmetric A) between CompiledDensity and RefInterpreter + FD AD parity!
    let src_eig_sign = r"
model eig_sign[D](A: real[D, D]) {
    x ~ normal(0.0, 1.0)
    V = eigenvectors_sym(A)
    potential(x) += x * sum(V)
}
";
    let a_sign = vec![3.0, 1.0, 1.0, 2.0];
    let b_eig = BoundData::new()
        .with_dim("D", 2)
        .with_reals("A", a_sign.clone());
    let d_eig = DataEnv::new().with_dim("D", 2).with_reals("A", a_sign);
    assert_compiled_ref_and_ad_parity(
        src_eig_sign,
        "eig_sign",
        &b_eig,
        &d_eig,
        &[vec![0.7], vec![-1.2]],
        1e-4,
        1e-7,
    );

    // [P2 #8] Tiny-scale symmetric matrix `[[0, 1e-16], [1e-16, 0]]`: Ref Jacobi matches Compiled
    // eigenvalues `[-1e-16, 1e-16]` and canonical-sign eigenvectors.
    let (tiny_vals, tiny_vecs) =
        numenomics_ref::math::symmetric_eigen_jacobi(2, &[0.0, 1e-16, 1e-16, 0.0])
            .expect("jacobi on tiny scale");
    assert!(
        (tiny_vals[0] + 1e-16).abs() < 1e-30,
        "tiny_vals={tiny_vals:?}"
    );
    assert!(
        (tiny_vals[1] - 1e-16).abs() < 1e-30,
        "tiny_vals={tiny_vals:?}"
    );
    assert!(
        tiny_vecs[0] > 0.0 && tiny_vecs[1] > 0.0,
        "canonical signs: {tiny_vecs:?}"
    );
    let src_eig_tiny = r"
model eig_tiny[seq D](A: real[D, D]) {
    x ~ normal(0.0, 1.0)
    w = eigenvalues_sym(A)
    V = eigenvectors_sym(A)
    potential(x) += x * (1e16 * (w[1] - w[0]) + sum(V))
}
";
    let a_tiny = vec![0.0, 1e-16, 1e-16, 0.0];
    let b_tiny = BoundData::new()
        .with_dim("D", 2)
        .with_reals("A", a_tiny.clone());
    let d_tiny = DataEnv::new().with_dim("D", 2).with_reals("A", a_tiny);
    assert_compiled_ref_and_ad_parity(
        src_eig_tiny,
        "eig_tiny",
        &b_tiny,
        &d_tiny,
        &[vec![0.5]],
        1e-4,
        1e-7,
    );

    // [P2 #5] `mv_student_t` / `mv_student_t_chol` at huge `nu = 1e12, 1e16, 1e18` (even d=2 and odd d=3):
    // zero lgamma cancellation (matches exact MVN limit to O(1/nu)) + Ref==Compiled + FD AD parity!
    for &nu_big in &[1e12_f64, 1e16, 1e18] {
        // Even d = 2
        let src_mvt2 = r"
model mvt_big2[D](nu: real, y: real[D], L: real[D, D]) {
    mu: real[D] ~ normal(0.0, 2.0)
    observe y ~ mv_student_t_chol(nu, mu, L)
}
";
        let b2 = BoundData::new()
            .with_dim("D", 2)
            .with_reals("nu", vec![nu_big])
            .with_reals("y", vec![0.0, 0.0])
            .with_reals("L", vec![1.0, 0.0, 0.0, 1.0]);
        let d2 = DataEnv::new()
            .with_dim("D", 2)
            .with_real("nu", nu_big)
            .with_reals("y", vec![0.0, 0.0])
            .with_reals("L", vec![1.0, 0.0, 0.0, 1.0]);
        assert_compiled_ref_and_ad_parity(
            src_mvt2,
            "mvt_big2",
            &b2,
            &d2,
            &[vec![0.0, 0.0], vec![0.4, -0.7]],
            1e-4,
            1e-7,
        );
        let Outcome::Finite(lp2) = numenomics_ref::math::mv_student_t_chol_logp(
            &[0.0, 0.0],
            nu_big,
            &[0.0, 0.0],
            &[1.0, 0.0, 0.0, 1.0],
            site,
        ) else {
            panic!("mv_student_t_chol d=2 nu={nu_big} must be finite");
        };
        let expected_mvn2 = -(2.0 * std::f64::consts::PI).ln();
        assert!(
            (lp2 - expected_mvn2).abs() < 1e-12,
            "d=2 nu={nu_big}: lp={lp2} vs expected={expected_mvn2}"
        );

        // Odd d = 3
        let b3 = BoundData::new()
            .with_dim("D", 3)
            .with_reals("nu", vec![nu_big])
            .with_reals("y", vec![0.5, -0.3, 0.8])
            .with_reals("L", vec![1.0, 0.0, 0.0, 0.2, 0.9, 0.0, -0.1, 0.3, 0.8]);
        let d3 = DataEnv::new()
            .with_dim("D", 3)
            .with_real("nu", nu_big)
            .with_reals("y", vec![0.5, -0.3, 0.8])
            .with_reals("L", vec![1.0, 0.0, 0.0, 0.2, 0.9, 0.0, -0.1, 0.3, 0.8]);
        assert_compiled_ref_and_ad_parity(
            src_mvt2,
            "mvt_big2",
            &b3,
            &d3,
            &[vec![0.1, -0.2, 0.3]],
            1e-4,
            1e-7,
        );
        let Outcome::Finite(lp3) = numenomics_ref::math::mv_student_t_chol_logp(
            &[0.0, 0.0, 0.0],
            nu_big,
            &[0.0, 0.0, 0.0],
            &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            site,
        ) else {
            panic!("mv_student_t_chol d=3 nu={nu_big} must be finite");
        };
        let expected_mvn3 = -1.5 * (2.0 * std::f64::consts::PI).ln();
        assert!(
            (lp3 - expected_mvn3).abs() < 1e-10,
            "d=3 nu={nu_big}: lp={lp3} vs expected={expected_mvn3}"
        );
    }

    // Overflow-safe `||w|| = 1e150` in `mv_student_t_chol` (naive squaring overflows to +inf).
    let Outcome::Finite(lp_big_w) = numenomics_ref::math::mv_student_t_chol_logp(
        &[1e150, -1e150],
        5.0,
        &[0.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
        site,
    ) else {
        panic!("mv_student_t_chol with ||w||~1e150 must remain finite");
    };
    assert!(lp_big_w.is_finite() && lp_big_w < -2000.0);

    // Dynamic `nu` crossing direct (<100) and Stirling (>=100) branches for odd d=3 with FD AD parity.
    let src_mvt_nu = r"
model mvt_nu_dyn[D](y: real[D], Sigma: real[D, D]) {
    nu: positive ~ gamma(2.0, 0.01)
    mu: real[D] ~ normal(0.0, 2.0)
    observe y ~ mv_student_t(nu, mu, Sigma)
}
";
    let b_nu = BoundData::new()
        .with_dim("D", 3)
        .with_reals("y", vec![0.4, -0.6, 0.9])
        .with_reals(
            "Sigma",
            vec![1.2, 0.2, -0.1, 0.2, 0.9, 0.15, -0.1, 0.15, 1.1],
        );
    let d_nu = DataEnv::new()
        .with_dim("D", 3)
        .with_reals("y", vec![0.4, -0.6, 0.9])
        .with_reals(
            "Sigma",
            vec![1.2, 0.2, -0.1, 0.2, 0.9, 0.15, -0.1, 0.15, 1.1],
        );
    assert_compiled_ref_and_ad_parity(
        src_mvt_nu,
        "mvt_nu_dyn",
        &b_nu,
        &d_nu,
        &[
            vec![50.0_f64.ln(), 0.1, -0.2, 0.3],  // direct branch (nu = 50)
            vec![150.0_f64.ln(), 0.1, -0.2, 0.3], // Stirling branch (nu = 150)
        ],
        1e-4,
        1e-7,
    );

    // [P2 #6] 1x1 negative-diagonal `solve_lower([[-2]], [4]) == [-2]`.
    let src_sl_neg = r"
model sl_neg[seq D](L: real[D, D], b: real[D]) {
    x ~ normal(0.0, 1.0)
    u = solve_lower(L, b)
    potential(x) += x * u[0]
}
";
    let b_sln = BoundData::new()
        .with_dim("D", 1)
        .with_reals("L", vec![-2.0])
        .with_reals("b", vec![4.0]);
    let d_sln = DataEnv::new()
        .with_dim("D", 1)
        .with_reals("L", vec![-2.0])
        .with_reals("b", vec![4.0]);
    assert_compiled_ref_and_ad_parity(
        src_sl_neg,
        "sl_neg",
        &b_sln,
        &d_sln,
        &[vec![1.0]],
        1e-4,
        1e-7,
    );
    let m_sln = compile_source(src_sl_neg, &reg, Some("sl_neg")).expect("compile");
    let p_sln = ReducedPosterior::bind(
        compile_plan(&m_sln, CompileOptions::default()).expect("plan"),
        &b_sln,
    )
    .expect("bind");
    let mut ev_sln = p_sln.evaluator();
    let mut g_sln = [0.0];
    let Outcome::Finite(lp_sln) = ev_sln.value_grad(&[1.0], &mut g_sln) else {
        panic!("solve_lower([[-2]], [4]) must be finite");
    };
    // d/dx [normal(x | 0, 1) + x * (-2.0)] at x = 1.0 is -1.0 + (-2.0) = -3.0.
    assert!(
        (g_sln[0] + 3.0).abs() < 1e-12,
        "g_sln={g_sln:?}, lp={lp_sln}"
    );

    // [P2 #9] Gumbel at z = -709.0, beta = 1.0 MUST return finite -8.2184e307 in BOTH evaluators
    // (no premature hard cutoff at -709.0), while z = -710.0 rejects cleanly as OutsideSupport.
    let src_gum709 = r"
model gum_709(y: real) {
    mu ~ normal(0.0, 1000.0)
    observe y ~ gumbel(mu, 1.0)
}
";
    let m_g709 = compile_source(src_gum709, &reg, Some("gum_709")).expect("compile");
    let plan_g709 = compile_plan(&m_g709, CompileOptions::default()).expect("plan");
    let p_g709 = ReducedPosterior::bind(
        plan_g709.clone(),
        &BoundData::new().with_reals("y", vec![-709.0]),
    )
    .expect("bind");
    let d_g709 = DataEnv::new().with_real("y", -709.0);
    let mut ev_g709 = p_g709.evaluator();
    let mut g_g709 = [0.0];
    let Outcome::Finite(c_g709) = ev_g709.value_grad(&[0.0], &mut g_g709) else {
        panic!("compiled gumbel at z=-709.0 must be finite");
    };
    let Outcome::Finite(r_g709) = ref_unconstrained_lp(&m_g709, &p_g709, &d_g709, &[0.0]) else {
        panic!("ref gumbel at z=-709.0 must be finite");
    };
    let expected_g709 = -(-709.0 + 709.0_f64.exp());
    assert!(
        (c_g709 - r_g709).abs() / r_g709.abs() < 1e-12
            && (c_g709 - expected_g709).abs() / expected_g709.abs() < 1e-12,
        "gumbel z=-709 mismatch: compiled={c_g709:e}, ref={r_g709:e}, expected={expected_g709:e}"
    );
    let p_g710 = ReducedPosterior::bind(plan_g709, &BoundData::new().with_reals("y", vec![-710.0]))
        .expect("bind");
    let d_g710 = DataEnv::new().with_real("y", -710.0);
    let mut ev_g710 = p_g710.evaluator();
    assert!(matches!(
        ev_g710.value_grad(&[0.0], &mut g_g709),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&m_g709, &p_g710, &d_g710, &[0.0]),
        Outcome::OutsideSupport
    ));

    // [P2 #10] Pareto CDF & lpdf cancellation immediately above m:
    // m = 1e10, x = 10000000000.000002, alpha = 1.0 => lcdf ~= -36.19564736404237!
    let src_par_near = r"
model par_near(m: real, x: real) {
    alpha: positive ~ gamma(2.0, 1.0)
    observe x ~ pareto(m, alpha) | cens(_, x)
}
";
    let m_val = 1e10_f64;
    let x_val = 10_000_000_000.000_002_f64;
    let b_pn = BoundData::new()
        .with_reals("m", vec![m_val])
        .with_reals("x", vec![x_val]);
    let d_pn = DataEnv::new().with_real("m", m_val).with_real("x", x_val);
    assert_compiled_ref_and_ad_parity(
        src_par_near,
        "par_near",
        &b_pn,
        &d_pn,
        &[vec![0.0]], // unconstrained 0.0 => alpha = exp(0) = 1.0
        1e-4,
        1e-7,
    );
    let Outcome::Finite(lcdf_ref) = numenomics_ref::math::scalar_dist_cens_logp(
        DistFamily::Pareto,
        &[m_val, 1.0],
        None,
        Some(x_val),
        site,
    ) else {
        panic!("pareto lcdf must be finite");
    };
    assert!(
        (lcdf_ref - (-36.195_647_364_042_37)).abs() < 1e-8,
        "pareto near-m lcdf={lcdf_ref}"
    );
}

#[test]
fn cholesky_off_diagonal_read_preserves_dynamic_symmetry_guard_parity() {
    // Regression for P1-1: reading ONLY off-diagonal `L[1, 0]` (or upper `L[0, 1]`) from
    // `cholesky(A)` must NOT allow DCE to drop the symmetry check on non-symmetric dynamic `A`.
    let reg = ModuleRegistry::new();
    let src = r"
model chol_offdiag[seq D]() {
    A: real[D, D] ~ flat()
    L = cholesky(A)
    potential(A) += -0.5 * square(L[1, 0]) - 0.5 * log(2.0 * 3.141592653589793)
}
";
    let model = compile_source(src, &reg, Some("chol_offdiag")).expect("compile");
    let bound = BoundData::new().with_dim("D", 2);
    let data = DataEnv::new().with_dim("D", 2);
    let post = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("plan"),
        &bound,
    )
    .expect("bind");

    // Non-symmetric dynamic `A = [[1.0, 99.0], [0.5, 1.0]]` must return OutsideSupport in BOTH.
    let asym_q = [1.0, 99.0, 0.5, 1.0];
    let mut ev = post.evaluator();
    let mut g = [0.0; 4];
    let compiled_asym = ev.value_grad(&asym_q, &mut g);
    let ref_asym = ref_unconstrained_lp(&model, &post, &data, &asym_q);
    assert!(
        matches!(compiled_asym, Outcome::OutsideSupport),
        "CompiledDensity must reject non-symmetric A when only L[1, 0] is read, got {compiled_asym:?}"
    );
    assert!(
        matches!(ref_asym, Outcome::OutsideSupport),
        "RefInterpreter must reject non-symmetric A, got {ref_asym:?}"
    );

    // Symmetric PD control `A = [[1.0, 0.5], [0.5, 1.0]]` must agree in value and gradient.
    let sym_q = [1.0, 0.5, 0.5, 1.0];
    let Outcome::Finite(c_lp) = ev.value_grad(&sym_q, &mut g) else {
        panic!("CompiledDensity must accept symmetric PD A");
    };
    let Outcome::Finite(r_lp) = ref_unconstrained_lp(&model, &post, &data, &sym_q) else {
        panic!("RefInterpreter must accept symmetric PD A");
    };
    assert!(
        (c_lp - r_lp).abs() < 1e-12,
        "symmetric A parity mismatch: compiled={c_lp}, ref={r_lp}"
    );
    // `L[1, 0] = A[1, 0] / sqrt(A[0, 0]) = 0.5`, so `d/dA[1, 0] (-0.5 * L[1,0]^2) = -0.5`,
    // `d/dA[0, 0] = +0.5 * 0.25 = +0.125`, and `d/dA[0, 1] = d/dA[1, 1] = 0.0`.
    assert!((g[0] - 0.125).abs() < 1e-12, "g[0]={}", g[0]);
    assert!(g[1].abs() < 1e-12, "g[1]={}", g[1]);
    assert!((g[2] - (-0.5)).abs() < 1e-12, "g[2]={}", g[2]);
    assert!(g[3].abs() < 1e-12, "g[3]={}", g[3]);

    // Upper-zero read `L[0, 1]` must also retain `sym_guard` on non-symmetric dynamic `A`.
    let src_upper = r"
model chol_upper[seq D]() {
    A: real[D, D] ~ flat()
    L = cholesky(A)
    potential(A) += -0.5 * square(L[0, 1])
}
";
    let m_up = compile_source(src_upper, &reg, Some("chol_upper")).expect("compile");
    let p_up = ReducedPosterior::bind(
        compile_plan(&m_up, CompileOptions::default()).expect("plan"),
        &bound,
    )
    .expect("bind");
    let mut ev_up = p_up.evaluator();
    assert!(matches!(
        ev_up.value_grad(&asym_q, &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&m_up, &p_up, &data, &asym_q),
        Outcome::OutsideSupport
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn neg_binomial_zinb_hnb_extreme_phi_over_mu_compiled_ref_parity() {
    // Regression for Astra P1 #1 & P1 #2:
    // 1. At `x = 1, phi = 1e200, mu = 1e-200`, both CompiledDensity and RefInterpreter must
    //    match the TRUE analytic Poisson-limit log probabilities (no `lgamma(x+phi)-lgamma(phi)`
    //    cancellation and no `phi/mu` overflow):
    //      NB2:       ln(1e-200)          = -460.51701859880916
    //      ZINB:      ln(0.7) + ln(1e-200)= -460.8736935427479
    //      Hurdle NB: ln(0.7)             = -0.35667494393873245
    //    Note: `q = [ln(mu), ln(phi)]` has `log_jac = ln(mu) + ln(phi) = 0.0`.
    let reg = ModuleRegistry::new();
    let mu = 1e-200_f64;
    let phi = 1e200_f64;
    let theta = 0.3_f64;
    let expected_nb = mu.ln();
    let expected_zinb = (-theta).ln_1p() + mu.ln();
    let expected_hurdle = (-theta).ln_1p();

    let models = [
        (
            "nb2_extreme",
            r"
model nb2_extreme(y: real) {
    mu: positive ~ flat()
    phi: positive ~ flat()
    observe y ~ neg_binomial_2(mu, phi)
}
",
            expected_nb,
        ),
        (
            "zinb_extreme",
            r"
model zinb_extreme(y: real) {
    mu: positive ~ flat()
    phi: positive ~ flat()
    observe y ~ zero_inflated_neg_binomial(0.3, mu, phi)
}
",
            expected_zinb,
        ),
        (
            "hnb_extreme",
            r"
model hnb_extreme(y: real) {
    mu: positive ~ flat()
    phi: positive ~ flat()
    observe y ~ hurdle_neg_binomial(0.3, mu, phi)
}
",
            expected_hurdle,
        ),
    ];

    let q = [mu.ln(), phi.ln()];
    let bound = BoundData::new().with_reals("y", vec![1.0]);
    let data = DataEnv::new().with_real("y", 1.0);

    for (name, src, expected) in models {
        let m = compile_source(src, &reg, Some(name)).expect("compile");
        let p = ReducedPosterior::bind(
            compile_plan(&m, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = p.evaluator();
        let mut g = [0.0; 2];
        let Outcome::Finite(c_lp) = ev.value_grad(&q, &mut g) else {
            panic!("{name}: CompiledDensity must be finite at phi=1e200, mu=1e-200");
        };
        let Outcome::Finite(r_lp) = ref_unconstrained_lp(&m, &p, &data, &q) else {
            panic!("{name}: RefInterpreter must be finite at phi=1e200, mu=1e-200");
        };
        assert!(
            (c_lp - expected).abs() <= 1e-11,
            "{name}: compiled={c_lp} vs true analytic={expected}"
        );
        assert!(
            (r_lp - expected).abs() <= 1e-11,
            "{name}: ref={r_lp} vs true analytic={expected}"
        );
        assert!(
            g.iter().all(|v| v.is_finite()),
            "{name}: gradients must remain finite at phi=1e200, mu=1e-200, got {g:?}"
        );
    }

    // 2. Finite-difference gradient + Ref parity at moderate & large `phi` (`phi = 1e12`):
    //    `(x = 1, mu = 1.5, phi = 1e12)`, `(x = 3, mu = 1.5, phi = 1e12)`, and
    //    `(x = 1, mu = 1e-6, phi = 1e12)`.
    for (name, src, _) in models {
        for &(y_val, mu_val, phi_val) in &[
            (1.0_f64, 1.5_f64, 1e12_f64),
            (3.0, 1.5, 1e12),
            (1.0, 1e-6, 1e12),
            (2.0, 1.5, 5.0),
        ] {
            let b = BoundData::new().with_reals("y", vec![y_val]);
            let d = DataEnv::new().with_real("y", y_val);
            assert_compiled_ref_and_ad_parity(
                src,
                name,
                &b,
                &d,
                &[vec![mu_val.ln(), phi_val.ln()]],
                1e-4,
                1e-6,
            );
        }
    }

    // 3. Astra P1 #2: plain `NegBinomial2` at `x = 0, mu = 1.0, phi = 1e20` MUST evaluate to
    //    `-1.0` (not `0.0`) with exact AD gradient `-1.0` w.r.t. `mu`!
    let nb2_zero_src = r"
model nb2_zero_large_phi(y: real, phi: real) {
    mu ~ flat()
    observe y ~ neg_binomial_2(mu, phi)
}
";
    let m_z = compile_source(nb2_zero_src, &reg, Some("nb2_zero_large_phi")).expect("compile");
    let b_z = BoundData::new()
        .with_reals("y", vec![0.0])
        .with_reals("phi", vec![1e20]);
    let d_z = DataEnv::new().with_real("y", 0.0).with_real("phi", 1e20);
    let p_z = ReducedPosterior::bind(
        compile_plan(&m_z, CompileOptions::default()).expect("plan"),
        &b_z,
    )
    .expect("bind");
    let mut ev_z = p_z.evaluator();
    let mut g_z = [0.0; 1];
    let Outcome::Finite(c_z) = ev_z.value_grad(&[1.0], &mut g_z) else {
        panic!("nb2(0 | 1.0, 1e20) compiled must be finite");
    };
    let Outcome::Finite(r_z) = ref_unconstrained_lp(&m_z, &p_z, &d_z, &[1.0]) else {
        panic!("nb2(0 | 1.0, 1e20) ref must be finite");
    };
    assert!((c_z - (-1.0)).abs() < 1e-13, "compiled nb2 zero={c_z}");
    assert!((r_z - (-1.0)).abs() < 1e-13, "ref nb2 zero={r_z}");
    assert!(
        (g_z[0] - (-1.0)).abs() < 1e-13,
        "compiled nb2 zero grad_mu={} (expected -1.0)",
        g_z[0]
    );

    // 4. NegBinomial2Log cancellation-free parity & exact AD gradients at extreme tails:
    //    (y = 0, eta = 0.0, phi = 1e20) -> lp = -1.0, grad_eta = -1.0;
    //    (y = 1, eta = ln(1e-200), phi = 1e200) -> lp = ln(1e-200), grad_eta = 1.0.
    let nb2_log_src = r"
model nb2_log_extreme(y: real, phi: real) {
    eta ~ flat()
    observe y ~ neg_binomial_2_log(eta, phi)
}
";
    let m_nbl = compile_source(nb2_log_src, &reg, Some("nb2_log_extreme")).expect("compile");
    let plan_nbl = compile_plan(&m_nbl, CompileOptions::default()).expect("plan");

    // Case (a): (y = 0, eta = 0.0, phi = 1e20)
    let b_nbl_0 = BoundData::new()
        .with_reals("y", vec![0.0])
        .with_reals("phi", vec![1e20]);
    let d_nbl_0 = DataEnv::new().with_real("y", 0.0).with_real("phi", 1e20);
    let p_nbl_0 = ReducedPosterior::bind(plan_nbl.clone(), &b_nbl_0).expect("bind");
    assert!(
        p_nbl_0.direct_compiled_density().is_some(),
        "nb2_log_extreme must lower directly to CompiledDensity"
    );
    let mut ev_nbl_0 = p_nbl_0.evaluator();
    let mut g_nbl_0 = [0.0; 1];
    let Outcome::Finite(c_nbl_0) = ev_nbl_0.value_grad(&[0.0], &mut g_nbl_0) else {
        panic!("nb2_log(0 | 0.0, 1e20) compiled must be finite");
    };
    let Outcome::Finite(r_nbl_0) = ref_unconstrained_lp(&m_nbl, &p_nbl_0, &d_nbl_0, &[0.0]) else {
        panic!("nb2_log(0 | 0.0, 1e20) ref must be finite");
    };
    assert!(
        (c_nbl_0 - (-1.0)).abs() < 1e-13,
        "compiled nb2_log(0 | 0, 1e20)={c_nbl_0} (expected -1.0)"
    );
    assert!(
        (r_nbl_0 - (-1.0)).abs() < 1e-13,
        "ref nb2_log(0 | 0, 1e20)={r_nbl_0} (expected -1.0)"
    );
    assert!(
        (g_nbl_0[0] - (-1.0)).abs() < 1e-13,
        "compiled nb2_log(0 | 0, 1e20) grad_eta={} (expected -1.0)",
        g_nbl_0[0]
    );

    // Case (b): (y = 1, eta = ln(1e-200), phi = 1e200)
    let eta_tiny = 1e-200_f64.ln();
    let b_nbl_1 = BoundData::new()
        .with_reals("y", vec![1.0])
        .with_reals("phi", vec![1e200]);
    let d_nbl_1 = DataEnv::new().with_real("y", 1.0).with_real("phi", 1e200);
    let p_nbl_1 = ReducedPosterior::bind(plan_nbl, &b_nbl_1).expect("bind");
    let mut ev_nbl_1 = p_nbl_1.evaluator();
    let mut g_nbl_1 = [0.0; 1];
    let Outcome::Finite(c_nbl_1) = ev_nbl_1.value_grad(&[eta_tiny], &mut g_nbl_1) else {
        panic!("nb2_log(1 | ln(1e-200), 1e200) compiled must be finite");
    };
    let Outcome::Finite(r_nbl_1) = ref_unconstrained_lp(&m_nbl, &p_nbl_1, &d_nbl_1, &[eta_tiny])
    else {
        panic!("nb2_log(1 | ln(1e-200), 1e200) ref must be finite");
    };
    assert!(
        (c_nbl_1 - eta_tiny).abs() < 1e-11,
        "compiled nb2_log(1 | ln(1e-200), 1e200)={c_nbl_1} vs {eta_tiny}"
    );
    assert!(
        (c_nbl_1 - r_nbl_1).abs() < 1e-11,
        "compiled={c_nbl_1} vs ref={r_nbl_1}"
    );
    assert!(
        (g_nbl_1[0] - 1.0).abs() < 1e-12,
        "compiled nb2_log(1 | ln(1e-200), 1e200) grad_eta={} (expected 1.0)",
        g_nbl_1[0]
    );

    // Case (c): full AD + FD parity across moderate and large phi regimes for NegBinomial2Log.
    let nb2_log_both_src = r"
model nb2_log_both(y: real) {
    eta ~ normal(0.0, 2.0)
    phi: positive ~ log_normal(0.0, 10.0)
    observe y ~ neg_binomial_2_log(eta, phi)
}
";
    for (y_val, eta_val, phi_val) in [
        (0.0_f64, -0.5_f64, 2.0_f64),
        (1.0, 1.2, 3.5),
        (5.0, 2.0, 1e6),
        (3.0, -1.5, 1e8),
    ] {
        let b = BoundData::new().with_reals("y", vec![y_val]);
        let d = DataEnv::new().with_real("y", y_val);
        assert_compiled_ref_and_ad_parity(
            nb2_log_both_src,
            "nb2_log_both",
            &b,
            &d,
            &[vec![eta_val, phi_val.ln()]],
            1e-4,
            1e-6,
        );
    }
}
