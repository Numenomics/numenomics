//! Regression, parity, and adversarial soundness tests for `#334` Item #1 (eliminating
//! per-element `CondBranch` support guards on plated non-Normal/Bernoulli families) and
//! `Stage::Data` `ArrayMap` constant folding in `ProgramBuilder::call`.

use std::collections::BTreeMap;

use numenomics_model::{Model, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};

fn compile_and_bind(src: &str, name: &str, bound: &BoundData) -> (Model, ReducedPosterior) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(name)).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    (model, post)
}

fn ref_unconstrained_lp(
    model: &Model,
    post: &ReducedPosterior,
    data: &DataEnv,
    q: &[f64],
) -> Outcome {
    let Ok((_, jac)) = post.forward_transform(q) else {
        return Outcome::OutsideSupport;
    };
    let Ok(draw) = post.reconstruct(q, 0) else {
        return Outcome::OutsideSupport;
    };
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

fn fd_grad(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut scratch = ReducedScratch::default();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = post.eval_value_grad(&qp, &mut dummy, &mut scratch) else {
            panic!("plus eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = post.eval_value_grad(&qp, &mut dummy, &mut scratch) else {
            panic!("minus eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
}

fn assert_full_parity(
    src: &str,
    name: &str,
    bound: &BoundData,
    data_env: &DataEnv,
    q: &[f64],
    expect_max_scalar_cb: usize,
    expect_max_batch_cb: usize,
) {
    let (model, post) = compile_and_bind(src, name, bound);
    let cd = post
        .direct_compiled_density()
        .expect("expected direct compiled density");
    let cb = cd.cond_branch_summary();
    assert!(
        cb.scalar_count <= expect_max_scalar_cb,
        "{name}: expected <= {expect_max_scalar_cb} scalar CondBranches, got {cb:?}"
    );
    assert!(
        cb.batch_count <= expect_max_batch_cb,
        "{name}: expected <= {expect_max_batch_cb} batched CondBranches, got {cb:?}"
    );

    let mut scratch = ReducedScratch::default();
    let mut grad = vec![0.0_f64; q.len()];
    let Outcome::Finite(lp_val) = post.eval_value(q, &mut scratch) else {
        panic!("{name}: expected finite eval_value");
    };
    let Outcome::Finite(lp_vg) = post.eval_value_grad(q, &mut grad, &mut scratch) else {
        panic!("{name}: expected finite eval_value_grad");
    };
    assert!(
        (lp_val - lp_vg).abs() <= 1e-12 * (1.0 + lp_vg.abs()),
        "{name}: eval_value={lp_val} != eval_value_grad={lp_vg}"
    );

    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, data_env, q) else {
        panic!("{name}: expected finite RefInterpreter logp");
    };
    assert!(
        (lp_vg - ref_lp).abs() <= 1e-11 * (1.0 + ref_lp.abs()),
        "{name}: compiled={lp_vg:.15} vs ref={ref_lp:.15}"
    );

    let fd = fd_grad(&post, q, 1e-6);
    for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() <= 1e-5 * (1.0 + gf.abs()),
            "{name} grad[{i}]: analytic={ga:.10}, fd={gf:.10}"
        );
    }

    // Verify exact HVP matches finite-difference directional gradient whenever supported.
    let v: Vec<f64> = (0..q.len())
        .map(|i| if i % 2 == 0 { 0.3 } else { -0.2 })
        .collect();
    let mut hvp = vec![0.0_f64; q.len()];
    if let Some(Outcome::Finite(hlp)) = post.eval_hvp(q, &v, &mut hvp, &mut scratch) {
        assert!((hlp - lp_vg).abs() <= 1e-12 * (1.0 + lp_vg.abs()));
        let eps = 1e-6;
        let qp: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a + eps * b).collect();
        let qm: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a - eps * b).collect();
        let (mut gp, mut gm) = (vec![0.0; q.len()], vec![0.0; q.len()]);
        post.eval_value_grad(&qp, &mut gp, &mut scratch);
        post.eval_value_grad(&qm, &mut gm, &mut scratch);
        for i in 0..q.len() {
            let fd_h = (gp[i] - gm[i]) / (2.0 * eps);
            assert!(
                (hvp[i] - fd_h).abs() <= 1e-4 * (1.0 + fd_h.abs()),
                "{name} hvp[{i}]: analytic={:.10}, fd={fd_h:.10}",
                hvp[i]
            );
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn plated_non_normal_families_eliminate_cond_branches_and_match_ref() {
    // Non-SIMD-aligned plate size (N = 137) exercises both SIMD body and scalar tail.
    let n = 137_usize;
    let x: Vec<f64> = (0..n)
        .map(|i| -1.5 + 3.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let y_counts: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i * 7 + 3) % 12).expect("fits i64"))
        .collect();
    let n_trials: Vec<i64> = (0..n)
        .map(|i| 12 + i64::try_from(i % 5).expect("fits i64"))
        .collect();
    let y_pos: Vec<f64> = (0..n)
        .map(|i| 0.2 + 3.5 * ((i as f64) * 0.618_033_988_75).fract())
        .collect();
    let y_unit: Vec<f64> = (0..n)
        .map(|i| 0.05 + 0.90 * ((i as f64) * 0.618_033_988_75 + 0.13).fract())
        .collect();
    let y_real: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * ((i as f64) * 0.618_033_988_75 + 0.27).fract())
        .collect();
    let y_cat: Vec<i64> = (0..n)
        .map(|i| i64::try_from((i * 3 + 1) % 5).expect("fits i64"))
        .collect();

    assert_full_parity(
        r"
model poisson_glm[N](x: real[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    plate i in N { observe y[i] ~ poisson(exp(a + b * x[i])) }
}
",
        "poisson_glm",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("y", y_counts.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("y", y_counts.clone()),
        &[0.5, 0.3],
        0,
        0,
    );

    assert_full_parity(
        r"
model gamma_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    shape: positive ~ exponential(1)
    plate i in N { observe y[i] ~ gamma(shape, shape * exp(-(a + b * x[i]))) }
}
",
        "gamma_reg",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_pos.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_pos.clone()),
        &[0.4, -0.2, 0.7],
        0,
        0,
    );

    assert_full_parity(
        r"
model beta_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    phi: positive ~ exponential(1)
    plate i in N {
        mu_i = inv_logit(a + b * x[i])
        observe y[i] ~ beta(phi * mu_i, phi * (1 - mu_i))
    }
}
",
        "beta_reg",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_unit.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_unit),
        &[0.1, 0.6, 1.2],
        0,
        0,
    );

    assert_full_parity(
        r"
model student_t_reg[N](x: real[N], y: real[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    nu: positive ~ gamma(2, 0.1)
    plate i in N { observe y[i] ~ student_t(nu, a + b * x[i], sigma) }
}
",
        "student_t_reg",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_real.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y_real.clone()),
        &[0.2, 0.4, -0.3, 1.5],
        0,
        1,
    );

    // 0 scalar CondBranches (support guards hoisted); at most 3 batched CondBranches for the
    // cancellation-free `NegBinomial2Log` numerical-stability switches (`log_p0` Poisson limit,
    // `log_harm`, and large-`phi` rising-factorial asymptotic).
    assert_full_parity(
        r"
model neg_binom2_log_reg[N](x: real[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    phi: positive ~ exponential(1)
    plate i in N { observe y[i] ~ neg_binomial_2_log(a + b * x[i], phi) }
}
",
        "neg_binom2_log_reg",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("y", y_counts.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("y", y_counts.clone()),
        &[0.8, 0.25, 0.5],
        0,
        3,
    );

    assert_full_parity(
        r"
model binomial_reg[N](x: real[N], trials: int[N], y: int[N]) {
    a ~ normal(0, 5)
    b ~ normal(0, 5)
    plate i in N { observe y[i] ~ binomial(trials[i], inv_logit(a + b * x[i])) }
}
",
        "binomial_reg",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("trials", n_trials.clone())
            .with_ints("y", y_counts.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("trials", n_trials)
            .with_ints("y", y_counts),
        &[-0.3, 0.5],
        0,
        0,
    );

    assert_full_parity(
        r"
model exp_weibull_ln_ig_lap_cauchy[N](y_pos: real[N], y_real: real[N]) {
    rate: positive ~ gamma(2, 1)
    alpha: positive ~ exponential(1)
    sigma: positive ~ exponential(1)
    mu ~ normal(0, 2)
    plate i in N {
        observe y_pos[i] ~ exponential(rate)
        observe y_pos[i] ~ weibull(alpha, sigma)
        observe y_pos[i] ~ log_normal(mu, sigma)
        observe y_pos[i] ~ inv_gamma(alpha, rate)
        observe y_pos[i] ~ half_normal(sigma)
        observe y_real[i] ~ laplace(mu, sigma)
        observe y_real[i] ~ cauchy(mu, sigma)
    }
}
",
        "exp_weibull_ln_ig_lap_cauchy",
        &BoundData::new()
            .with_dim("N", n)
            .with_reals("y_pos", y_pos.clone())
            .with_reals("y_real", y_real.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_reals("y_pos", y_pos)
            .with_reals("y_real", y_real),
        &[0.1, 0.4, -0.2, 0.3],
        0,
        1,
    );

    assert_full_parity(
        r"
model categorical_plated[N, K](y: int[N]) {
    p: simplex[K] ~ dirichlet(ones(K))
    plate i in N { observe y[i] ~ categorical(p) }
}
",
        "categorical_plated",
        &BoundData::new()
            .with_dim("N", n)
            .with_dim("K", 5)
            .with_ints("y", y_cat.clone()),
        &DataEnv::new()
            .with_dim("N", n)
            .with_dim("K", 5)
            .with_ints("y", y_cat),
        &[0.2, -0.3, 0.4, -0.1],
        1,
        0,
    );

    // Plated Dirichlet observations (data simplex verified at bind time -> 0 CondBranches).
    let n_dir = 32_usize;
    let k_dir = 6_usize;
    let mut y_dir = Vec::with_capacity(n_dir * k_dir);
    for r in 0..n_dir {
        let mut raw = Vec::with_capacity(k_dir);
        let mut s = 0.0;
        for j in 0..k_dir {
            let v = 0.5 + (((r * 13 + j * 7 + 1) % 23) as f64) * 0.1;
            raw.push(v);
            s += v;
        }
        for v in raw {
            y_dir.push(v / s);
        }
    }
    assert_full_parity(
        r"
model dirichlet_plated[N, K](y: real[N, K]) {
    alpha: positive[K] ~ exponential(1)
    plate i in N { observe y[i] ~ dirichlet(alpha) }
}
",
        "dirichlet_plated",
        &BoundData::new()
            .with_dim("N", n_dir)
            .with_dim("K", k_dir)
            .with_reals("y", y_dir.clone()),
        &DataEnv::new()
            .with_dim("N", n_dir)
            .with_dim("K", k_dir)
            .with_reals("y", y_dir),
        &[0.1, -0.2, 0.3, 0.0, -0.4, 0.2],
        0,
        0,
    );

    // LkjCorrChol: 0 scalar CondBranches, at most 1 fused CondBranchBatch for unit row norms.
    assert_full_parity(
        r"
model lkj_k5[K] {
    eta: positive ~ gamma(2, 1)
    L: chol_corr[K] ~ lkj_corr_chol(eta)
}
",
        "lkj_k5",
        &BoundData::new().with_dim("K", 5),
        &DataEnv::new().with_dim("K", 5),
        &[0.5, -0.3, 0.2, 0.1, -0.4, 0.3, 0.0, -0.1, 0.2, -0.2, 0.4],
        0,
        1,
    );

    // MvNormal with Stage::Data constant covariance -> Cholesky folds at compile time!
    let k_mvn = 12_usize;
    let mut cov = vec![0.0_f64; k_mvn * k_mvn];
    for i in 0..k_mvn {
        for j in 0..k_mvn {
            let d = (i as f64 - j as f64) * 0.3;
            cov[i * k_mvn + j] = (-0.5 * d * d).exp() + if i == j { 0.15 } else { 0.0 };
        }
    }
    let y_mvn: Vec<f64> = (0..k_mvn).map(|i| -1.0 + 0.2 * (i as f64)).collect();
    let q_mvn: Vec<f64> = (0..k_mvn).map(|i| -0.5 + 0.1 * (i as f64)).collect();
    let mvn_src = r"
model mvn_const_cov[K](y: real[K], cov: real[K, K]) {
    mu: real[K] ~ normal(0, 5)
    observe y ~ mv_normal(mu, cov)
}
";
    let mvn_bound = BoundData::new()
        .with_dim("K", k_mvn)
        .with_reals("y", y_mvn.clone())
        .with_reals("cov", cov.clone());
    assert_full_parity(
        mvn_src,
        "mvn_const_cov",
        &mvn_bound,
        &DataEnv::new()
            .with_dim("K", k_mvn)
            .with_reals("y", y_mvn)
            .with_reals("cov", cov),
        &q_mvn,
        0,
        0,
    );
    let (_, mvn_post) = compile_and_bind(mvn_src, "mvn_const_cov", &mvn_bound);
    let mvn_ops = mvn_post
        .direct_compiled_density()
        .expect("compiled")
        .stats()
        .operations;
    // Without Stage::Data Cholesky folding, K=12 emits K*(K+1)/2 + K*K > 100 ops;
    // with folding, only SolveLower + quadratic form remain (24 scalar ops).
    assert!(
        mvn_ops <= 32,
        "expected constant Cholesky to fold out of MvNormal(K=12), got {mvn_ops} ops"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn adversarial_out_of_support_underflow_and_unverified_data_fail_closed() {
    let mut scratch = ReducedScratch::default();

    // 1. Unconstrained (`flat()`) parameters out of support: exact OutsideSupport + zero grad.
    let unconstrained_cases: Vec<(&str, &str, BoundData, Vec<Vec<f64>>)> = vec![
        (
            "gamma_bad_params",
            r"
model gamma_bad_params[N](y: real[N]) {
    a ~ flat()
    b ~ flat()
    plate i in N { observe y[i] ~ gamma(a, b) }
}
",
            BoundData::new()
                .with_dim("N", 4)
                .with_reals("y", vec![0.5, 1.2, 2.3, 0.8]),
            vec![
                vec![0.0, 1.0],
                vec![-0.0, 1.0],
                vec![-1.5, 1.0],
                vec![1.0, 0.0],
                vec![1.0, -2.0],
            ],
        ),
        (
            "beta_bad_params",
            r"
model beta_bad_params[N](y: real[N]) {
    a ~ flat()
    b ~ flat()
    plate i in N { observe y[i] ~ beta(a, b) }
}
",
            BoundData::new()
                .with_dim("N", 3)
                .with_reals("y", vec![0.2, 0.5, 0.8]),
            vec![vec![0.0, 2.0], vec![2.0, -1.0], vec![-0.5, -0.5]],
        ),
        (
            "student_t_bad_params",
            r"
model student_t_bad_params[N](y: real[N]) {
    nu ~ flat()
    mu ~ flat()
    s ~ flat()
    plate i in N { observe y[i] ~ student_t(nu, mu, s) }
}
",
            BoundData::new()
                .with_dim("N", 4)
                .with_reals("y", vec![-1.0, 0.0, 0.5, 2.0]),
            vec![
                vec![0.0, 0.0, 1.0],
                vec![-3.0, 0.0, 1.0],
                vec![4.0, 0.0, 0.0],
                vec![4.0, 0.0, -1.0],
            ],
        ),
        (
            "bernoulli_bad_p",
            r"
model bernoulli_bad_p[N](y: int[N]) {
    p ~ flat()
    plate i in N { observe y[i] ~ bernoulli(p) }
}
",
            BoundData::new()
                .with_dim("N", 4)
                .with_ints("y", vec![0, 1, 1, 0]),
            vec![vec![0.0], vec![-0.1], vec![1.0], vec![1.5]],
        ),
        (
            "uniform_bad_bounds",
            r"
model uniform_bad_bounds(y: real) {
    a ~ flat()
    b ~ flat()
    observe y ~ uniform(a, b)
}
",
            BoundData::new().with_reals("y", vec![0.5]),
            vec![
                vec![1.0, 1.0], // b == a
                vec![2.0, 1.0], // b < a
                vec![0.6, 2.0], // y < a
                vec![0.0, 0.4], // y > b
            ],
        ),
    ];

    for (name, src, bound, bad_points) in unconstrained_cases {
        let (_, post) = compile_and_bind(src, name, &bound);
        for q in bad_points {
            let mut grad = vec![42.0; q.len()];
            assert_eq!(
                post.eval_value(&q, &mut scratch),
                Outcome::OutsideSupport,
                "{name}: eval_value at {q:?} must return OutsideSupport"
            );
            assert_eq!(
                post.eval_value_grad(&q, &mut grad, &mut scratch),
                Outcome::OutsideSupport,
                "{name}: eval_value_grad at {q:?} must return OutsideSupport"
            );
            assert_eq!(grad, vec![0.0; q.len()], "{name}: grad must be zeroed");
        }
    }

    // 2. IEEE-754 exp underflow (`exp(-1000) == 0.0`) and overflow (`exp(1000) == +inf`)
    //    on plated Poisson(exp(eta)) MUST NOT be dropped or return finite!
    let pois_src = r"
model poisson_exp_underflow[N](y: int[N]) {
    eta ~ flat()
    plate i in N { observe y[i] ~ poisson(exp(eta)) }
}
";
    let (_, pois_post) = compile_and_bind(
        pois_src,
        "poisson_exp_underflow",
        &BoundData::new()
            .with_dim("N", 4)
            .with_ints("y", vec![0, 1, 2, 0]),
    );
    for bad_eta in [-1000.0_f64, 1000.0_f64] {
        let mut grad = [9.0];
        assert_eq!(
            pois_post.eval_value(&[bad_eta], &mut scratch),
            Outcome::OutsideSupport,
            "poisson(exp({bad_eta})) eval_value must reject underflow/overflow"
        );
        assert_eq!(
            pois_post.eval_value_grad(&[bad_eta], &mut grad, &mut scratch),
            Outcome::OutsideSupport,
            "poisson(exp({bad_eta})) eval_value_grad must reject underflow/overflow"
        );
        assert_eq!(grad, [0.0]);
    }

    // 3. `#338`: Never trust unverified `VarKind::Data` declared supports — actually check bound
    //    data values at bind time and fail closed (`OutsideSupport`) on out-of-support data!
    let data_violation_cases: Vec<(&str, &str, BoundData, Vec<f64>)> = vec![
        (
            "gamma_declared_pos_data_zero",
            r"
model gamma_declared_pos_data_zero[N](y: positive[N]) {
    a: positive ~ exponential(1)
    b: positive ~ exponential(1)
    plate i in N { observe y[i] ~ gamma(a, b) }
}
",
            BoundData::new()
                .with_dim("N", 3)
                .with_reals("y", vec![1.0, 0.0, 2.0]),
            vec![0.0, 0.0],
        ),
        (
            "exp_declared_pos_data_neg",
            r"
model exp_declared_pos_data_neg[N](y: positive[N]) {
    r: positive ~ exponential(1)
    plate i in N { observe y[i] ~ exponential(r) }
}
",
            BoundData::new()
                .with_dim("N", 3)
                .with_reals("y", vec![1.0, -0.25, 2.0]),
            vec![0.0],
        ),
        (
            "beta_declared_unit_data_boundary_one",
            r"
model beta_declared_unit_data_boundary_one[N](y: unit[N]) {
    a: positive ~ exponential(1)
    b: positive ~ exponential(1)
    plate i in N { observe y[i] ~ beta(a, b) }
}
",
            BoundData::new()
                .with_dim("N", 3)
                .with_reals("y", vec![0.3, 1.0, 0.6]),
            vec![0.0, 0.0],
        ),
        (
            "dirichlet_off_simplex_data",
            r"
model dirichlet_off_simplex_data[K](y: real[K]) {
    alpha: positive[K] ~ exponential(1)
    observe y ~ dirichlet(alpha)
}
",
            BoundData::new()
                .with_dim("K", 3)
                .with_reals("y", vec![0.3, 0.3, 0.3]), // sums to 0.9 != 1.0
            vec![0.0, 0.0, 0.0],
        ),
    ];

    for (name, src, bound, q) in data_violation_cases {
        let (_, post) = compile_and_bind(src, name, &bound);
        let mut grad = vec![7.0; q.len()];
        assert_eq!(
            post.eval_value(&q, &mut scratch),
            Outcome::OutsideSupport,
            "{name}: out-of-support bound data must fail closed in eval_value"
        );
        assert_eq!(
            post.eval_value_grad(&q, &mut grad, &mut scratch),
            Outcome::OutsideSupport,
            "{name}: out-of-support bound data must fail closed in eval_value_grad"
        );
        assert_eq!(grad, vec![0.0; q.len()]);
    }

    // 4. `| weight(0.0)` MUST NOT mask an out-of-support parameter!
    let zero_w_src = r"
model zero_weight_guard(y: real) {
    a ~ flat()
    b ~ flat()
    observe y ~ gamma(a, b) | weight(0.0)
}
";
    let (_, zw_post) = compile_and_bind(
        zero_w_src,
        "zero_weight_guard",
        &BoundData::new().with_reals("y", vec![1.5]),
    );
    let mut zw_g = [3.0, 3.0];
    assert_eq!(
        zw_post.eval_value_grad(&[-1.0, 1.0], &mut zw_g, &mut scratch),
        Outcome::OutsideSupport,
        "weight(0.0) must not mask out-of-support gamma parameter"
    );
    assert_eq!(zw_g, [0.0, 0.0]);
    assert!(
        zw_post
            .eval_value_grad(&[2.0, 1.5], &mut zw_g, &mut scratch)
            .as_finite()
            .is_some()
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_p1_dynamic_extreme_bounds_and_static_invalid_trunc_and_p2_edge_parity() {
    let mut scratch = ReducedScratch::default();

    // P1 #1: Dynamic ordered bounds `hi = 1e308, lo = -1e308` (`hi - lo = +inf` in IEEE-754)
    // MUST NOT falsely trigger OutsideSupport in two-sided `cens(lo, hi)` or `trunc(lo, hi)`.
    let cens_extreme_src = r"
model cens_extreme_bounds {
    lo ~ flat()
    hi ~ flat()
    x ~ normal(0, 1) | cens(lo, hi)
}
";
    let (cens_model, cens_post) =
        compile_and_bind(cens_extreme_src, "cens_extreme_bounds", &BoundData::new());
    let q_cens = [-1e308_f64, 1e308_f64, 0.25];
    let mut g_cens = [0.0; 3];
    let Outcome::Finite(lp_cens) = cens_post.eval_value_grad(&q_cens, &mut g_cens, &mut scratch)
    else {
        panic!("cens(-1e308, 1e308) must accept finite ordered bounds");
    };
    let Outcome::Finite(ref_cens) =
        ref_unconstrained_lp(&cens_model, &cens_post, &DataEnv::new(), &q_cens)
    else {
        panic!("RefInterpreter must accept cens(-1e308, 1e308)");
    };
    assert!(
        (lp_cens - ref_cens).abs() <= 1e-12 * (1.0 + ref_cens.abs()),
        "cens(-1e308, 1e308) mismatch: compiled={lp_cens} ref={ref_cens}"
    );
    // Reversed huge bounds still reject cleanly.
    let mut g_rev = [9.0; 3];
    assert_eq!(
        cens_post.eval_value_grad(&[1e308, -1e308, 0.25], &mut g_rev, &mut scratch),
        Outcome::OutsideSupport
    );
    assert_eq!(g_rev, [0.0; 3]);

    let trunc_extreme_src = r"
model trunc_extreme_bounds {
    lo ~ flat()
    hi ~ flat()
    x ~ normal(0, 1) | trunc(lo, hi)
}
";
    let (trunc_model, trunc_post) =
        compile_and_bind(trunc_extreme_src, "trunc_extreme_bounds", &BoundData::new());
    let q_trunc = [-1e308_f64, 1e308_f64, 0.25];
    let mut g_trunc = [0.0; 3];
    let Outcome::Finite(lp_trunc) =
        trunc_post.eval_value_grad(&q_trunc, &mut g_trunc, &mut scratch)
    else {
        panic!("trunc(-1e308, 1e308) must accept finite ordered bounds");
    };
    let Outcome::Finite(ref_trunc) =
        ref_unconstrained_lp(&trunc_model, &trunc_post, &DataEnv::new(), &q_trunc)
    else {
        panic!("RefInterpreter must accept trunc(-1e308, 1e308)");
    };
    assert!(
        (lp_trunc - ref_trunc).abs() <= 1e-12 * (1.0 + ref_trunc.abs()),
        "trunc(-1e308, 1e308) mismatch: compiled={lp_trunc} ref={ref_trunc}"
    );

    // P1 #2: Statically invalid truncation bounds (`trunc(1, 1)` equal and `trunc(2, 1)` reversed)
    // on a dynamic outcome MUST compile cleanly and evaluate to `OutsideSupport` with zero grad,
    // matching `RefInterpreter`.
    for (name, lo_c, hi_c) in [
        ("trunc_equal_bounds", 1.0_f64, 1.0_f64),
        ("trunc_reversed_bounds", 2.0_f64, 1.0_f64),
    ] {
        let src = format!(
            r"
model {name} {{
    x ~ normal(0, 1) | trunc({lo_c}, {hi_c})
}}
"
        );
        let (model, post) = compile_and_bind(&src, name, &BoundData::new());
        for &xv in &[0.5_f64, 1.0, 1.5, 2.5] {
            let mut g = [7.0];
            assert_eq!(
                post.eval_value(&[xv], &mut scratch),
                Outcome::OutsideSupport,
                "{name} eval_value at x={xv} must be OutsideSupport"
            );
            assert_eq!(
                post.eval_value_grad(&[xv], &mut g, &mut scratch),
                Outcome::OutsideSupport,
                "{name} eval_value_grad at x={xv} must be OutsideSupport"
            );
            assert_eq!(g, [0.0]);
            assert_eq!(
                ref_unconstrained_lp(&model, &post, &DataEnv::new(), &[xv]),
                Outcome::OutsideSupport,
                "{name} RefInterpreter at x={xv} must be OutsideSupport"
            );
        }
    }

    // P2 #3a: Mixed-lane Cauchy (around `1e50`) and Student-t (around `1e50 * sqrt(nu)`)
    // exercising BOTH `then` (large-tail) and `else` (small-tail) lanes inside one
    // `CondBranchBatch`.
    let y_mixed_cauchy = vec![0.5, -2.0, 2e50, -3e50, 1e20, 5e50];
    assert_full_parity(
        r"
model mixed_lane_cauchy[N](y: real[N]) {
    mu ~ normal(0, 2)
    s: positive ~ exponential(1)
    plate i in N { observe y[i] ~ cauchy(mu, s) }
}
",
        "mixed_lane_cauchy",
        &BoundData::new()
            .with_dim("N", y_mixed_cauchy.len())
            .with_reals("y", y_mixed_cauchy.clone()),
        &DataEnv::new()
            .with_dim("N", y_mixed_cauchy.len())
            .with_reals("y", y_mixed_cauchy),
        &[0.15, 0.0], // s = exp(0) = 1.0 -> |z| crosses 1e50
        0,
        1,
    );

    let y_mixed_st = vec![0.5, -1.5, 4e50, -6e50, 1e10, 8e50];
    assert_full_parity(
        r"
model mixed_lane_student_t[N](y: real[N]) {
    mu ~ normal(0, 2)
    s: positive ~ exponential(1)
    nu: positive ~ gamma(2, 0.5)
    plate i in N { observe y[i] ~ student_t(nu, mu, s) }
}
",
        "mixed_lane_student_t",
        &BoundData::new()
            .with_dim("N", y_mixed_st.len())
            .with_reals("y", y_mixed_st.clone()),
        &DataEnv::new()
            .with_dim("N", y_mixed_st.len())
            .with_reals("y", y_mixed_st),
        &[0.2, 0.0, 1.386_294_361_119_890_6], // s=1, nu=4 -> thresh = 2e50
        0,
        1,
    );

    // P2 #3b: Masked invalid observations (`| mi(mask)`) with NaN and negative values in
    // masked-out slots of plated positive/unit distributions must succeed and match ref.
    let y_mi_pos = vec![0.8, f64::NAN, 1.7, -5.0, 0.0, 2.4];
    let mask_mi = vec![0_i64, 1, 0, 1, 1, 0];
    assert_full_parity(
        r"
model masked_invalid_gamma_exp[N](y: real[N], is_miss: bool[N]) {
    a: positive ~ exponential(1)
    b: positive ~ exponential(1)
    plate i in N {
        observe y[i] ~ gamma(a, b) | mi(is_miss[i])
        observe y[i] ~ exponential(b) | mi(is_miss[i])
    }
}
",
        "masked_invalid_gamma_exp",
        &BoundData::new()
            .with_dim("N", y_mi_pos.len())
            .with_reals("y", y_mi_pos.clone())
            .with_ints("is_miss", mask_mi.clone()),
        &DataEnv::new()
            .with_dim("N", y_mi_pos.len())
            .with_reals("y", y_mi_pos)
            .with_ints("is_miss", mask_mi),
        &[0.4, -0.3],
        0,
        0,
    );

    // P2 #3c: Truncation and censoring boundary values (`x == lo`, `x == hi` accepted;
    // `x < lo`, `x > hi` rejected; positive-support `cens(lo <= 0, hi > 0)` accepted).
    let trunc_bnd_src = r"
model trunc_boundary {
    x ~ normal(0.0, 1.0) | trunc(-1.0, 2.0)
}
";
    let (tb_model, tb_post) = compile_and_bind(trunc_bnd_src, "trunc_boundary", &BoundData::new());
    for &xv in &[-1.0_f64, 0.5, 2.0] {
        let mut g = [0.0];
        let Outcome::Finite(lp) = tb_post.eval_value_grad(&[xv], &mut g, &mut scratch) else {
            panic!("trunc(-1, 2) must accept boundary/interior x={xv}");
        };
        let Outcome::Finite(ref_lp) =
            ref_unconstrained_lp(&tb_model, &tb_post, &DataEnv::new(), &[xv])
        else {
            panic!("ref must accept trunc(-1, 2) at x={xv}");
        };
        assert!((lp - ref_lp).abs() <= 1e-12 * (1.0 + ref_lp.abs()));
    }
    for &xv in &[-1.000_001_f64, 2.000_001_f64] {
        let mut g = [5.0];
        assert_eq!(
            tb_post.eval_value_grad(&[xv], &mut g, &mut scratch),
            Outcome::OutsideSupport
        );
        assert_eq!(g, [0.0]);
        assert_eq!(
            ref_unconstrained_lp(&tb_model, &tb_post, &DataEnv::new(), &[xv]),
            Outcome::OutsideSupport
        );
    }

    // Positive-support censoring with `lo <= 0` and `hi > 0` matches `RefInterpreter`.
    assert_full_parity(
        r"
model exp_cens_lo_nonpos(y: real) {
    rate: positive ~ gamma(2, 1)
    observe y ~ exponential(rate) | cens(-0.5, 1.5)
}
",
        "exp_cens_lo_nonpos",
        &BoundData::new().with_reals("y", vec![0.5]),
        &DataEnv::new().with_reals("y", vec![0.5]),
        &[0.3],
        0,
        0,
    );

    // Astra R2 P1: General dynamic `witness_gt(lhs, rhs)` MUST reject `(+inf, finite)`,
    // `(finite, -inf)`, and `(+inf, -inf)` while keeping `(0.0, 0.0)` rejected, `(0.0, 1.0)`
    // smooth for value/grad/HVP at `0.0`, and `(-1e308, 1e308)` accepted without overflow.
    let cens_inf_src = r"
model cens_inf_witness_gt {
    u_lo ~ flat()
    u_hi ~ flat()
    lo = select(u_lo < -500.0, -exp(-u_lo), u_lo)
    hi = select(u_hi > 500.0, exp(u_hi), u_hi)
    x ~ normal(0, 1) | cens(lo, hi)
}
";
    let (_, cens_inf_post) =
        compile_and_bind(cens_inf_src, "cens_inf_witness_gt", &BoundData::new());
    for (label, q_bad) in [
        ("(+inf, 0.0)", [0.0_f64, 1000.0, 0.2]),
        ("(0.0, -inf)", [-1000.0_f64, 0.0, 0.2]),
        ("(+inf, -inf)", [-1000.0_f64, 1000.0, 0.2]),
        ("(0.0, 0.0)", [0.0_f64, 0.0, 0.2]),
    ] {
        let mut g = [9.0; 3];
        assert_eq!(
            cens_inf_post.eval_value(&q_bad, &mut scratch),
            Outcome::OutsideSupport,
            "dynamic witness_gt {label}: eval_value must reject"
        );
        assert_eq!(
            cens_inf_post.eval_value_grad(&q_bad, &mut g, &mut scratch),
            Outcome::OutsideSupport,
            "dynamic witness_gt {label}: eval_value_grad must reject"
        );
        assert_eq!(g, [0.0; 3], "dynamic witness_gt {label}: grad must be zero");
    }

    // Verify `assert_finite_expr(0.0)` inside `witness_gt` is clean for value, grad, and exact
    // HVP when an active dynamic operand sits right at `0.0` (`lo = 0.0, hi = 1.5`).
    let trunc_zero_src = r"
model trunc_zero_bound_hvp {
    lo ~ normal(0, 2)
    hi ~ normal(2, 2)
    x ~ normal(0, 1) | trunc(lo, hi)
}
";
    // 4 scalar CondBranches: `x < lo`, `x > hi`, dynamic `witness_gt(hi, lo)`, plus the
    // deep-tail upper/lower `log_diff_exp` switch (`lcdf(lo) > -ln 2`).
    assert_full_parity(
        trunc_zero_src,
        "trunc_zero_bound_hvp",
        &BoundData::new(),
        &DataEnv::new(),
        &[0.0, 1.5, 0.5],
        4,
        0,
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn ranged_plated_select_multi_shape_parity_hvp_and_compiled_density() {
    let src = r"
model plated_dyn_select[N](x: real[N], y: real[N]) {
    a ~ normal(0, 2)
    b ~ normal(0, 2)
    log_s ~ normal(0, 1)
    s = exp(log_s)
    plate i in N {
        r = (y[i] - (a + b * x[i])) / s
        potential(a, b, log_s) += select(
            r > 0.0,
            -0.5 * r * r - log_s,
            -1.5 * (log1p(exp(-r)) - 0.6931471805599453 + 0.5 * r) - 0.5 * r * r - log_s
        )
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("plated_dyn_select")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

    let q = [0.25_f64, -0.35, 0.15];
    let v = [0.4_f64, -0.25, 0.3];

    for n in [1_usize, 32, 137, 512, 2048] {
        let x: Vec<f64> = (0..n)
            .map(|i| {
                if n == 1 {
                    0.5
                } else {
                    -1.5 + 3.0 * (i as f64) / ((n - 1) as f64)
                }
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.3 - 0.4 * x[i] + if i % 2 == 0 { 0.7 } else { -0.8 })
            .collect();
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y.clone());
        let data_env = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x)
            .with_reals("y", y);

        let post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind");
        let direct_cd = post
            .direct_compiled_density()
            .expect("expected direct CompiledDensity on ReducedPosterior");
        let cb = direct_cd.cond_branch_summary();
        assert_eq!(cb.scalar_count, 0, "N={n}: expected 0 scalar CondBranches");
        assert_eq!(cb.batch_count, 0, "N={n}: expected 0 CondBranchBatches");
        assert!(
            cb.select_batch_count >= 1 && cb.max_select_lanes >= n,
            "N={n}: expected ranged SelectBatch with >= {n} lanes, got {cb:?}"
        );

        // Verify `ModelGraph::compile_density()` succeeds cleanly with ZERO fallback!
        let mg = post
            .build_model_graph(&bound, "num")
            .expect("expected ModelGraph for plated_dyn_select");
        let mg_cd = mg
            .compile_density()
            .expect("ModelGraph::compile_density() must succeed without ReducedPosterior fallback");
        let mg_summary = mg_cd.cond_branch_summary();
        assert_eq!(
            mg_summary.scalar_count, 0,
            "N={n}: MG expected 0 scalar CondBranches"
        );
        assert_eq!(
            mg_summary.batch_count, 0,
            "N={n}: MG expected 0 CondBranchBatches"
        );
        assert_eq!(
            mg_summary.select_batch_count, 1,
            "N={n}: MG expected 1 fused SelectBatch, got {mg_summary:?}"
        );
        assert_eq!(
            mg_summary.max_select_lanes, n,
            "N={n}: MG expected SelectBatch with {n} lanes, got {mg_summary:?}"
        );

        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data_env, &q) else {
            panic!("N={n}: expected finite RefInterpreter lp");
        };

        let mut r_sc = ReducedScratch::default();
        let mut g_red = vec![0.0_f64; 3];
        let Outcome::Finite(lp_red) = post.eval_value_grad(&q, &mut g_red, &mut r_sc) else {
            panic!("N={n}: expected finite ReducedPosterior lp");
        };
        assert!(
            (lp_red - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()),
            "N={n}: ReducedPosterior lp={lp_red:.15} vs ref={ref_lp:.15}"
        );

        let mut cd_sc = numenomics_ir::DensityScratch::default();
        let mut g_cd = vec![0.0_f64; 3];
        let lp_cd = mg_cd.log_density_grad(&q, &mut g_cd, &mut cd_sc);
        assert!(
            (lp_cd - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()),
            "N={n}: ModelGraph CompiledDensity lp={lp_cd:.15} vs ref={ref_lp:.15}"
        );
        for d in 0..3 {
            assert!(
                (g_cd[d] - g_red[d]).abs() <= 1e-13 * (1.0 + g_red[d].abs()),
                "N={n}: grad[{d}] mg_cd={} vs red={}",
                g_cd[d],
                g_red[d]
            );
        }

        // Exact HVP parity on BOTH ReducedPosterior and ModelGraph::CompiledDensity vs central FD!
        let mut hvp_red = vec![0.0_f64; 3];
        let Outcome::Finite(hvp_lp_red) = post
            .eval_hvp(&q, &v, &mut hvp_red, &mut r_sc)
            .expect("ReducedPosterior must support exact HVP")
        else {
            panic!("N={n}: expected finite ReducedPosterior HVP");
        };
        assert!((hvp_lp_red - lp_red).abs() <= 1e-13 * (1.0 + lp_red.abs()));

        let mut hvp_cd = vec![0.0_f64; 3];
        let hvp_lp_cd = mg_cd
            .log_density_hvp(&q, &v, &mut hvp_cd, &mut cd_sc)
            .expect("ModelGraph CompiledDensity must support exact HVP");
        assert!((hvp_lp_cd - lp_cd).abs() <= 1e-13 * (1.0 + lp_cd.abs()));
        for d in 0..3 {
            assert!(
                (hvp_cd[d] - hvp_red[d]).abs() <= 1e-13 * (1.0 + hvp_red[d].abs()),
                "N={n}: hvp[{d}] mg_cd={} vs red={}",
                hvp_cd[d],
                hvp_red[d]
            );
        }

        let fd = fd_grad(&post, &q, 1e-6);
        let eps = 1e-6;
        let qp: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a + eps * b).collect();
        let qm: Vec<f64> = q.iter().zip(&v).map(|(a, b)| a - eps * b).collect();
        let (mut gp, mut gm) = (vec![0.0; 3], vec![0.0; 3]);
        post.eval_value_grad(&qp, &mut gp, &mut r_sc);
        post.eval_value_grad(&qm, &mut gm, &mut r_sc);
        for d in 0..3 {
            assert!(
                (g_red[d] - fd[d]).abs() <= 1e-6 * (1.0 + fd[d].abs()),
                "N={n}: grad[{d}] analytic={} vs fd={}",
                g_red[d],
                fd[d]
            );
            let fd_h = (gp[d] - gm[d]) / (2.0 * eps);
            assert!(
                (hvp_red[d] - fd_h).abs() <= 1e-5 * (1.0 + fd_h.abs()),
                "N={n}: hvp[{d}] analytic={} vs fd={fd_h}",
                hvp_red[d]
            );
        }
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn ranged_plated_select_adversarial_ties_nan_one_sided_and_unsafe_untaken_branches() {
    let reg = ModuleRegistry::new();
    let n = 64_usize;
    let x: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();

    // 1. Exact ties at branch threshold (r == 0.0) with asymmetric value & slope + all-one-side!
    let tie_src = r"
model tie_asym_select[N](x: real[N], y: real[N]) {
    a ~ normal(0, 10)
    b ~ normal(0, 10)
    plate i in N {
        r = y[i] - (a + b * x[i])
        potential(a, b) += select(
            r > 0.0,
            2.5 * r - 0.5 * r * r + 1.0,
            -3.0 * r - 2.0 * r * r - 4.0
        )
    }
}
";
    let tie_model = compile_source(tie_src, &reg, Some("tie_asym_select")).expect("compile");
    let tie_plan = compile_plan(&tie_model, CompileOptions::default()).expect("plan");

    let tie_cases: [(&str, Vec<f64>, [f64; 2]); 3] = [
        ("exact_ties_zero", vec![0.0; n], [0.0, 0.0]), // r == 0.0 on EVERY lane -> strictly takes else (-4.0, slope -3.0)!
        ("all_gt_zero", vec![10.0; n], [0.1, 0.2]),
        ("all_le_zero", vec![-10.0; n], [0.1, 0.2]),
    ];
    for (label, y, q) in tie_cases {
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y.clone());
        let data_env = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y);
        let post = ReducedPosterior::bind(tie_plan.clone(), &bound).expect("bind");
        let mg_cd = post
            .build_model_graph(&bound, "num")
            .expect("mg")
            .compile_density()
            .expect("mg compile_density");

        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&tie_model, &post, &data_env, &q) else {
            panic!("{label}: expected finite ref_lp");
        };
        let mut r_sc = ReducedScratch::default();
        let mut cd_sc = numenomics_ir::DensityScratch::default();
        let (mut g_red, mut g_cd) = (vec![0.0; 2], vec![0.0; 2]);
        let Outcome::Finite(lp_red) = post.eval_value_grad(&q, &mut g_red, &mut r_sc) else {
            panic!("{label}: expected finite red");
        };
        let lp_cd = mg_cd.log_density_grad(&q, &mut g_cd, &mut cd_sc);
        assert!(
            (lp_red - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()),
            "{label}: lp_red={lp_red} vs ref={ref_lp}"
        );
        assert!(
            (lp_cd - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()),
            "{label}: lp_cd={lp_cd} vs ref={ref_lp}"
        );
        for d in 0..2 {
            assert!(
                (g_red[d] - g_cd[d]).abs() <= 1e-13 * (1.0 + g_red[d].abs()),
                "{label}: grad[{d}] red={} cd={}",
                g_red[d],
                g_cd[d]
            );
        }
        if label == "exact_ties_zero" {
            // At a=0, b=0, y=0: r=0 -> else arm `-3*r - 2*r^2 - 4`:
            // d/da = sum_i (-3)*(-1) = +3*N (prior grad at 0 is 0); d/db = sum_i 3*x[i] = 0!
            assert!(
                (g_red[0] - 3.0 * (n as f64)).abs() <= 1e-12,
                "exact tie must take else arm slope (+3*N), got {}",
                g_red[0]
            );
            assert!(
                g_red[1].abs() <= 1e-12,
                "exact tie d/db expected 0, got {}",
                g_red[1]
            );
            // Exact HVP at exact tie: d^2/da^2 = -4*N (else arm) - 1/100 (prior)!
            let mut hvp_red = vec![0.0; 2];
            let mut hvp_cd = vec![0.0; 2];
            let _ = post
                .eval_hvp(&q, &[1.0, 0.0], &mut hvp_red, &mut r_sc)
                .expect("hvp red");
            let _ = mg_cd
                .log_density_hvp(&q, &[1.0, 0.0], &mut hvp_cd, &mut cd_sc)
                .expect("hvp cd");
            let want_h0 = -4.0 * (n as f64) - 0.01;
            assert!(
                (hvp_red[0] - want_h0).abs() <= 1e-12,
                "exact tie HVP red={} vs want={want_h0}",
                hvp_red[0]
            );
            assert!(
                (hvp_cd[0] - want_h0).abs() <= 1e-12,
                "exact tie HVP cd={} vs want={want_h0}",
                hvp_cd[0]
            );
        }

        // NaN parameter (condition becomes NaN) -> MUST reject cleanly with zero grad!
        let mut g_nan = [99.0; 2];
        assert!(matches!(
            post.eval_value_grad(&[f64::NAN, 0.1], &mut g_nan, &mut r_sc),
            Outcome::OutsideSupport | Outcome::Fault { .. }
        ));
        assert_eq!(g_nan, [0.0; 2]);
        let mut g_nan_cd = [99.0; 2];
        assert_eq!(
            mg_cd.log_density_grad(&[f64::NAN, 0.1], &mut g_nan_cd, &mut cd_sc),
            f64::NEG_INFINITY
        );
        assert_eq!(g_nan_cd, [0.0; 2]);
    }

    // 2. Unselected branches containing `log(negative)`, `1.0 / 0.0`, `sqrt(negative)`,
    //    `exp(1000.0)` overflow, AND `r = 1e200` `0 * Inf` polynomial overflow!
    //    MUST NOT poison value, grad, or HVP on ANY lane!
    let unsafe_untaken_cases = [
        (
            "untaken_log_negative",
            r"
model untaken_log_negative[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, -0.5 * r * r, log(-r - 5.0))
    }
}
",
            vec![5.0_f64; n],
            [1.0_f64], // all r = 6 > 0, so untaken else has log(-11)!!
        ),
        (
            "untaken_div_zero_interior",
            r"
model untaken_div_zero_interior[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r >= 0.0, -0.5 * r * r, 1.0 / 0.0)
    }
}
",
            vec![1.0_f64; n],
            [0.5_f64], // r = 1.5 > 0, untaken else has 1.0 / 0.0 (central FD stays in r > 0)
        ),
        (
            "untaken_sqrt_negative",
            r"
model untaken_sqrt_negative[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, -0.5 * r * r, sqrt(-r - 1.0))
    }
}
",
            vec![2.0_f64; n],
            [0.5_f64], // r = 2.5 > 0, untaken else has sqrt(-3.5)!!
        ),
        (
            "untaken_exp_overflow",
            r"
model untaken_exp_overflow[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, -0.5 * r * r, exp(1000.0 + r))
    }
}
",
            vec![3.0_f64; n],
            [0.25_f64], // r = 3.25 > 0, untaken else has exp(1003.25) = +Inf!!
        ),
        (
            "untaken_mixed_log_safe_on_taken",
            r"
model untaken_mixed_log_safe_on_taken[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, log(r) - 0.5 * r * r, log(-r + 0.5) - r * r)
    }
}
",
            x.clone(),
            [0.2_f64], // mixed lanes: r > 0 has r > 0, r <= 0 has -r + 0.5 > 0, untaken sides negative!
        ),
    ];

    for (name, src, x_vec, q) in unsafe_untaken_cases {
        let m = compile_source(src, &reg, Some(name)).expect("compile");
        let p = compile_plan(&m, CompileOptions::default()).expect("plan");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x_vec.clone());
        let data_env = DataEnv::new().with_dim("N", n).with_reals("x", x_vec);
        let post = ReducedPosterior::bind(p, &bound).expect("bind");

        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m, &post, &data_env, &q) else {
            panic!("{name}: expected finite ref_lp");
        };
        let mut r_sc = ReducedScratch::default();
        let mut grad = vec![0.0; 1];
        let Outcome::Finite(lp) = post.eval_value_grad(&q, &mut grad, &mut r_sc) else {
            panic!("{name}: unselected fault poisoned eval_value_grad!");
        };
        assert!(
            (lp - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()),
            "{name}: lp={lp} vs ref={ref_lp}"
        );
        assert!(grad[0].is_finite(), "{name}: grad poisoned: {}", grad[0]);
        let fd = fd_grad(&post, &q, 1e-6);
        assert!(
            (grad[0] - fd[0]).abs() <= 1e-5 * (1.0 + fd[0].abs()),
            "{name}: grad={} vs fd={}",
            grad[0],
            fd[0]
        );
        let mut hvp = vec![0.0; 1];
        let Outcome::Finite(hlp) = post
            .eval_hvp(&q, &[1.0], &mut hvp, &mut r_sc)
            .expect("expected exact HVP")
        else {
            panic!("{name}: unselected fault poisoned eval_hvp!");
        };
        assert!((hlp - lp).abs() <= 1e-13 * (1.0 + lp.abs()));
        assert!(hvp[0].is_finite(), "{name}: HVP poisoned: {}", hvp[0]);
        let (mut gp, mut gm) = (vec![0.0; 1], vec![0.0; 1]);
        let eps = 1e-6;
        post.eval_value_grad(&[q[0] + eps], &mut gp, &mut r_sc);
        post.eval_value_grad(&[q[0] - eps], &mut gm, &mut r_sc);
        let fd_h = (gp[0] - gm[0]) / (2.0 * eps);
        assert!(
            (hvp[0] - fd_h).abs() <= 1e-4 * (1.0 + fd_h.abs()),
            "{name}: hvp={} vs fd_h={fd_h}",
            hvp[0]
        );
    }

    // 2b. Exact tie `r == 0.0` where untaken branch is `1.0 / 0.0` (`r >= 0.0` takes then):
    //     verify exact analytic value, grad, and HVP directly at `r == 0.0`!
    {
        let tie_div0_src = r"
model untaken_div_zero_tie[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r >= 0.0, -0.5 * r * r, 1.0 / 0.0)
    }
}
";
        let m = compile_source(tie_div0_src, &reg, Some("untaken_div_zero_tie")).expect("compile");
        let p = compile_plan(&m, CompileOptions::default()).expect("plan");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", vec![0.0; n]);
        let data_env = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", vec![0.0; n]);
        let post = ReducedPosterior::bind(p, &bound).expect("bind");
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m, &post, &data_env, &[0.0]) else {
            panic!("untaken_div_zero_tie: expected finite ref_lp");
        };
        let mut r_sc = ReducedScratch::default();
        let mut grad = [99.0_f64; 1];
        let Outcome::Finite(lp) = post.eval_value_grad(&[0.0], &mut grad, &mut r_sc) else {
            panic!("untaken_div_zero_tie: 1.0 / 0.0 in untaken branch poisoned exact tie!");
        };
        assert!((lp - ref_lp).abs() <= 1e-13 * (1.0 + ref_lp.abs()));
        assert!(
            grad[0].abs() <= 1e-13,
            "expected grad 0 at r=0, got {}",
            grad[0]
        );
        let mut hvp = [99.0_f64; 1];
        let Outcome::Finite(hlp) = post
            .eval_hvp(&[0.0], &[1.0], &mut hvp, &mut r_sc)
            .expect("hvp")
        else {
            panic!("untaken_div_zero_tie: 1.0 / 0.0 poisoned HVP at exact tie!");
        };
        assert!((hlp - lp).abs() <= 1e-13 * (1.0 + lp.abs()));
        let want_h = -(n as f64) - 1.0 / 25.0;
        assert!(
            (hvp[0] - want_h).abs() <= 1e-12,
            "untaken_div_zero_tie HVP={} vs want={want_h}",
            hvp[0]
        );
    }

    // 3. Selected branch containing `log(negative)` MUST reject cleanly (not silently masked)!
    let sel_fault_src = r"
model selected_log_negative[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, log(-r - 1.0), -0.5 * r * r)
    }
}
";
    let sf_m = compile_source(sel_fault_src, &reg, Some("selected_log_negative")).expect("compile");
    let sf_p = compile_plan(&sf_m, CompileOptions::default()).expect("plan");
    let sf_bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", vec![2.0; n]);
    let sf_post = ReducedPosterior::bind(sf_p, &sf_bound).expect("bind");
    let mut sf_sc = ReducedScratch::default();
    let mut sf_g = [99.0; 1];
    assert_eq!(
        sf_post.eval_value_grad(&[1.0], &mut sf_g, &mut sf_sc),
        Outcome::OutsideSupport,
        "selected log(negative) must reject cleanly"
    );
    assert_eq!(sf_g, [0.0]);

    // 4. Extreme finite `r = 1e200` in unselected polynomial `0.5 * (r * r)` + `softplus(r*r - r*r)`:
    //    MUST NOT trigger `0.0 * Inf = NaN` in either ReducedPosterior or ModelGraph::CompiledDensity!
    let huge_src = r"
model huge_untaken_poly[N](x: real[N]) {
    a ~ flat()
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, -0.5 * x[i] * x[i], 0.5 * (r * r) + softplus(r * r - r * r))
    }
}
";
    let hm = compile_source(huge_src, &reg, Some("huge_untaken_poly")).expect("compile");
    let hp = compile_plan(&hm, CompileOptions::default()).expect("plan");
    let h_bound = BoundData::new()
        .with_dim("N", 8)
        .with_reals("x", vec![1.0; 8]);
    let h_post = ReducedPosterior::bind(hp, &h_bound).expect("bind");
    let h_mg_cd = h_post
        .build_model_graph(&h_bound, "num")
        .expect("mg")
        .compile_density()
        .expect("mg compile_density");
    let mut h_sc = ReducedScratch::default();
    let mut h_cd_sc = numenomics_ir::DensityScratch::default();
    let (mut hg, mut hg_cd) = ([99.0; 1], [99.0; 1]);
    let Outcome::Finite(hlp) = h_post.eval_value_grad(&[1e200], &mut hg, &mut h_sc) else {
        panic!("huge finite untaken poly poisoned ReducedPosterior!");
    };
    let hlp_cd = h_mg_cd.log_density_grad(&[1e200], &mut hg_cd, &mut h_cd_sc);
    assert!((hlp - (-4.0)).abs() <= 1e-12, "hlp={hlp}");
    assert!((hlp_cd - (-4.0)).abs() <= 1e-12, "hlp_cd={hlp_cd}");
    assert_eq!(hg, [0.0], "0 * Inf leaked into ReducedPosterior grad!");
    assert_eq!(hg_cd, [0.0], "0 * Inf leaked into CompiledDensity grad!");

    // 5. Non-maskable untaken constant overflow `(1e200 + r) * (1e200 + r)` MUST fail closed
    //    to `CondBranch` and still evaluate cleanly without poisoning!
    let fc_src = r"
model fail_closed_const_overflow[N](x: real[N]) {
    a ~ normal(0, 5)
    plate i in N {
        r = a + x[i]
        potential(a) += select(r > 0.0, -0.5 * r * r, (1e200 + r) * (1e200 + r))
    }
}
";
    let fcm = compile_source(fc_src, &reg, Some("fail_closed_const_overflow")).expect("compile");
    let fcp = compile_plan(&fcm, CompileOptions::default()).expect("plan");
    let fc_bound = BoundData::new()
        .with_dim("N", 16)
        .with_reals("x", vec![2.0; 16]);
    let fc_post = ReducedPosterior::bind(fcp, &fc_bound).expect("bind");
    let fc_cb = fc_post
        .direct_compiled_density()
        .expect("cd")
        .cond_branch_summary();
    assert!(
        fc_cb.batch_count > 0 || fc_cb.scalar_count > 0,
        "non-finite untaken witness must fail closed to CondBranch, got {fc_cb:?}"
    );
    let mut fc_g = [99.0; 1];
    let Outcome::Finite(fc_lp) = fc_post.eval_value_grad(&[1.0], &mut fc_g, &mut h_sc) else {
        panic!("fail-closed CondBranch must evaluate cleanly when untaken overflows");
    };
    assert!(fc_lp.is_finite() && fc_g[0].is_finite());
}

#[test]
fn ranged_plated_select_const_computed_run_parity() {
    let reg = ModuleRegistry::new();

    // P1 #1 end-to-end: 2-lane plated select whose `then` arm evaluates to `[0.0, -a]`
    // (constant lane 0 followed immediately by computed lane 1 -> contiguous `Index::Run`
    // spanning `[const, computed]`). Verify exact non-zero grad across all backends + FD.
    let src = r"
model select_const_computed_run[N](w: real[N]) {
    a ~ flat()
    plate i in N {
        potential(a) += select(a > 0.0, w[i] * (-a), 0.0)
    }
}
";
    let m = compile_source(src, &reg, Some("select_const_computed_run")).expect("compile");
    let p = compile_plan(&m, CompileOptions::default()).expect("plan");
    let bound = BoundData::new()
        .with_dim("N", 2)
        .with_reals("w", vec![0.0, 1.0]);
    let data_env = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("w", vec![0.0, 1.0]);
    let post = ReducedPosterior::bind(p, &bound).expect("bind");
    let mg_cd = post
        .build_model_graph(&bound, "num")
        .expect("mg")
        .compile_density()
        .expect("mg compile_density");
    let q = [2.5_f64];
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m, &post, &data_env, &q) else {
        panic!("ref_lp must be finite");
    };
    let mut r_sc = ReducedScratch::default();
    let mut cd_sc = numenomics_ir::DensityScratch::default();
    let (mut g_red, mut g_cd) = ([99.0], [99.0]);
    let Outcome::Finite(lp_red) = post.eval_value_grad(&q, &mut g_red, &mut r_sc) else {
        panic!("ReducedPosterior must be finite");
    };
    let lp_cd = mg_cd.log_density_grad(&q, &mut g_cd, &mut cd_sc);
    let h = 1e-6;
    let Outcome::Finite(lp_p) = post.eval_value(&[q[0] + h], &mut r_sc) else {
        panic!("fd+");
    };
    let Outcome::Finite(lp_m) = post.eval_value(&[q[0] - h], &mut r_sc) else {
        panic!("fd-");
    };
    let fd = (lp_p - lp_m) / (2.0 * h);
    assert!((lp_red - ref_lp).abs() <= 1e-13);
    assert!((lp_cd - ref_lp).abs() <= 1e-13);
    assert!((g_red[0] - (-1.0)).abs() <= 1e-13, "g_red={}", g_red[0]);
    assert!((g_cd[0] - (-1.0)).abs() <= 1e-13, "g_cd={}", g_cd[0]);
    assert!(
        (g_red[0] - fd).abs() <= 1e-8,
        "g_red={} vs fd={fd}",
        g_red[0]
    );
}

#[test]
fn ranged_plated_select_nested_cond_branch_overflow_guard() {
    let reg = ModuleRegistry::new();

    // P1 #2: Outer `CondBranchBatch` containing inner plated `SelectBatch` with unchecked
    // `Mul` (`(r * r) * r`) and `Square` (`r * r`) evaluated at `r = [1e200, -1.0]` / `[1e200, -2.0]`.
    // Both lanes enter the outer `then` branch (which runs as a fused SoA `CondBranchBatch`),
    // lane 1 keeps the inner reverse op live while lane 0 has `g == 0.0` and `r * r == Inf`.
    // MUST NOT poison grad or HVP with `0.0 * Inf = NaN`!
    for (name, inner_else, q_pt, want_lp, want_grad, want_hvp) in [
        (
            "nested_cb_select_mul_overflow",
            "(r[i] * r[i]) * r[i]",
            [1e200_f64, -1.0],
            -1.0_f64,
            [0.0_f64, 3.0],
            [0.0_f64, -6.0],
        ),
        (
            "nested_cb_select_square_overflow",
            "r[i] * r[i]",
            [1e200_f64, -2.0],
            4.0_f64,
            [0.0_f64, -4.0],
            [0.0_f64, 2.0],
        ),
    ] {
        let src = format!(
            r"
model {name}[N] {{
    r: real[N] ~ flat()
    plate i in N {{
        potential(r) += select(r[i] > -100.0, select(r[i] > 0.0, 0.0, {inner_else}), 1.0 / 0.0)
    }}
}}
"
        );
        let m = compile_source(&src, &reg, Some(name)).expect("compile");
        let p = compile_plan(&m, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_dim("N", 2);
        let data_env = DataEnv::new().with_dim("N", 2);
        let post = ReducedPosterior::bind(p, &bound).expect("bind");
        let cb = post
            .direct_compiled_density()
            .expect("cd")
            .cond_branch_summary();
        assert!(
            cb.batch_count >= 1,
            "{name}: expected fused outer CondBranchBatch, got {cb:?}"
        );
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m, &post, &data_env, &q_pt) else {
            panic!("{name}: RefInterpreter must be finite at {q_pt:?}");
        };
        let mut r_sc = ReducedScratch::default();
        let mut grad = [99.0; 2];
        let Outcome::Finite(lp) = post.eval_value_grad(&q_pt, &mut grad, &mut r_sc) else {
            panic!("{name}: outer CondBranchBatch + inner SelectBatch poisoned value!");
        };
        assert!(
            (lp - ref_lp).abs() <= 1e-13 && (lp - want_lp).abs() <= 1e-13,
            "{name}: lp={lp} ref={ref_lp} want={want_lp}"
        );
        for d in 0..2 {
            assert!(
                grad[d].is_finite() && (grad[d] - want_grad[d]).abs() <= 1e-12,
                "{name}: grad[{d}]={} vs want={}",
                grad[d],
                want_grad[d]
            );
        }
        let mut hvp = [99.0; 2];
        let Outcome::Finite(hlp) = post
            .eval_hvp(&q_pt, &[1.0, 1.0], &mut hvp, &mut r_sc)
            .expect("hvp")
        else {
            panic!("{name}: HVP poisoned!");
        };
        assert!((hlp - lp).abs() <= 1e-13);
        for d in 0..2 {
            assert!(
                hvp[d].is_finite() && (hvp[d] - want_hvp[d]).abs() <= 1e-12,
                "{name}: hvp[{d}]={} vs want={}",
                hvp[d],
                want_hvp[d]
            );
        }
    }
}

#[test]
fn ranged_plated_select_signed_zero_and_nan_parity() {
    let reg = ModuleRegistry::new();

    // P1 #3: Signed-zero (`+0.0` vs `-0.0`) and `NaN` comparison parity across all 6 operators
    // (`<`, `<=`, `>`, `>=`, `==`, `!=`) with asymmetric arms across `RefInterpreter`,
    // `ReducedPosterior`, and `ModelGraph::CompiledDensity`.
    let ops = [
        ("lt", "<"),
        ("le", "<="),
        ("gt", ">"),
        ("ge", ">="),
        ("eq", "=="),
        ("ne", "!="),
    ];
    let zero_pairs = [
        (0.0_f64, 0.0_f64),
        (-0.0_f64, 0.0_f64),
        (0.0_f64, -0.0_f64),
        (-0.0_f64, -0.0_f64),
    ];
    for (op_name, op_sym) in ops {
        let src = format!(
            r"
model signed_zero_{op_name}[N](rhs: real[N]) {{
    lhs: real[N] ~ flat()
    plate i in N {{
        potential(lhs) += select(lhs[i] {op_sym} rhs[i], 3.0 + 2.0 * lhs[i], -7.0 - 5.0 * lhs[i])
    }}
}}
"
        );
        let m =
            compile_source(&src, &reg, Some(&format!("signed_zero_{op_name}"))).expect("compile");
        let p = compile_plan(&m, CompileOptions::default()).expect("plan");
        let rhs_vec: Vec<f64> = zero_pairs.iter().map(|&(_, b)| b).collect();
        let lhs_vec: Vec<f64> = zero_pairs.iter().map(|&(a, _)| a).collect();
        let bound = BoundData::new()
            .with_dim("N", zero_pairs.len())
            .with_reals("rhs", rhs_vec.clone());
        let data_env = DataEnv::new()
            .with_dim("N", zero_pairs.len())
            .with_reals("rhs", rhs_vec);
        let post = ReducedPosterior::bind(p, &bound).expect("bind");
        let mg_cd = post
            .build_model_graph(&bound, "num")
            .expect("mg")
            .compile_density()
            .expect("mg compile_density");

        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m, &post, &data_env, &lhs_vec) else {
            panic!("signed_zero_{op_name}: RefInterpreter must be finite on signed zeros");
        };
        let mut r_sc = ReducedScratch::default();
        let mut cd_sc = numenomics_ir::DensityScratch::default();
        let mut g_red = vec![99.0; zero_pairs.len()];
        let mut g_cd = vec![99.0; zero_pairs.len()];
        let Outcome::Finite(lp_red) = post.eval_value_grad(&lhs_vec, &mut g_red, &mut r_sc) else {
            panic!("signed_zero_{op_name}: ReducedPosterior must be finite on signed zeros");
        };
        let lp_cd = mg_cd.log_density_grad(&lhs_vec, &mut g_cd, &mut cd_sc);

        // Expected IEEE-754 branch outcome for all 4 signed-zero pairs (`-0.0 == +0.0` is true).
        let take_then = matches!(op_name, "le" | "ge" | "eq");
        let want_lp = if take_then { 12.0 } else { -28.0 };
        let want_g = if take_then { 2.0 } else { -5.0 };
        assert!(
            (ref_lp - want_lp).abs() <= 1e-13,
            "signed_zero_{op_name}: ref_lp={ref_lp} vs want={want_lp}"
        );
        assert!(
            (lp_red - ref_lp).abs() <= 1e-13,
            "signed_zero_{op_name}: lp_red={lp_red} vs ref={ref_lp}"
        );
        assert!(
            (lp_cd - ref_lp).abs() <= 1e-13,
            "signed_zero_{op_name}: lp_cd={lp_cd} vs ref={ref_lp}"
        );
        for l in 0..zero_pairs.len() {
            assert!(
                (g_red[l] - want_g).abs() <= 1e-13 && (g_cd[l] - want_g).abs() <= 1e-13,
                "signed_zero_{op_name}[{l}]: g_red={} g_cd={} want={want_g}",
                g_red[l],
                g_cd[l]
            );
        }

        // NaN operand in condition MUST reject (non-finite) on all three backends.
        let mut nan_lhs = lhs_vec.clone();
        nan_lhs[1] = f64::NAN;
        let ref_nan = ref_unconstrained_lp(&m, &post, &data_env, &nan_lhs);
        assert!(
            !matches!(ref_nan, Outcome::Finite(_)),
            "signed_zero_{op_name}: RefInterpreter must reject NaN condition, got {ref_nan:?}"
        );
        let post_nan = post.eval_value_grad(&nan_lhs, &mut g_red, &mut r_sc);
        assert!(
            !matches!(post_nan, Outcome::Finite(_)),
            "signed_zero_{op_name}: ReducedPosterior must reject NaN condition, got {post_nan:?}"
        );
        let cd_nan = mg_cd.log_density_grad(&nan_lhs, &mut g_cd, &mut cd_sc);
        assert!(
            !cd_nan.is_finite(),
            "signed_zero_{op_name}: CompiledDensity must reject NaN condition, got {cd_nan}"
        );
    }
}
