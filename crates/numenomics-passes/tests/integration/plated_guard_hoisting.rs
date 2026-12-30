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
        0,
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
    assert_full_parity(
        trunc_zero_src,
        "trunc_zero_bound_hvp",
        &BoundData::new(),
        &DataEnv::new(),
        &[0.0, 1.5, 0.5],
        3,
        0,
    );
}
