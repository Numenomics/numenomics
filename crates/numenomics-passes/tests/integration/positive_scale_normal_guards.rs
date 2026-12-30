//! Parity and adversarial edge-case tests for strengthened `is_positive_expr`
//! and `lower_normal_lpdf_call` guard elision.
//!
//! Covers:
//! 1. Exact value + analytic/FD gradient parity between `CompiledDensity` and
//!    `RefInterpreter` on `low_dim_gauss_mix`, `stochastic_volatility`, and `garch11`
//!    shapes, plus `Deterministic` positive scales (`exp`, `softplus`, `log1p_exp`).
//! 2. Adversarial underflow (`sd = exp(-1000.0) == 0.0`), overflow (`sd = exp(1000.0) == +inf`),
//!    zero-residual underflow (`y == mu`, `sd == 0.0`), and `NaN` both at top-level
//!    `potential += normal_lpdf(...)` and inside `log_mix(theta, normal_lpdf(...), normal_lpdf(...))`.
//! 3. Non-positive scale counterexamples (`sd ~ flat()`) remain guarded and rejected.

use numenomics_model::{Model, Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

fn fd_grad(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("plus eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("minus eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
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

fn assert_parity_and_fd(
    src: &str,
    model_name: &str,
    bound: &BoundData,
    data_env: &DataEnv,
    points: &[Vec<f64>],
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name)).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    let mut ev = post.evaluator();
    let mut scratch = ReducedScratch::default();

    for q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(val_only) = post.eval_value(q, &mut scratch) else {
            panic!("expected finite compiled value for {model_name} at q={q:?}");
        };
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled value_grad for {model_name} at q={q:?}");
        };
        assert!(
            (val_only - compiled_lp).abs() < 1e-12,
            "{model_name}: value ({val_only}) != value_grad ({compiled_lp})"
        );
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, data_env, q) else {
            panic!("expected finite ref logp for {model_name} at q={q:?}");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "{model_name} at {q:?}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let fd = fd_grad(&post, q, 1e-6);
        for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (ga - gf).abs() < 1e-5 * (1.0 + gf.abs()),
                "{model_name} at {q:?} coord {i}: analytic={ga:.10}, fd={gf:.10}"
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn positive_scale_shapes_value_and_grad_parity() {
    // 1. `low_dim_gauss_mix`: `log_mix` + `normal_lpdf` with positive vector `sigma`.
    let mix_src = r"
model low_dim_gauss_mix[N, seq K = 2](y: real[N]) {
    mu: ordered[K] ~ normal(0, 2)
    sigma: positive[K] ~ half_normal(2)
    theta: unit ~ beta(5, 5)
    plate n in N {
        potential(theta, mu, sigma) += log_mix(
            theta,
            normal_lpdf(y[n], mu[0], sigma[0]),
            normal_lpdf(y[n], mu[1], sigma[1])
        )
    }
}
";
    let y_mix = vec![-2.1, -1.7, 0.2, 1.9, 2.3, -0.5];
    assert_parity_and_fd(
        mix_src,
        "low_dim_gauss_mix",
        &BoundData::new()
            .with_dim("N", y_mix.len())
            .with_reals("y", y_mix.clone()),
        &DataEnv::new()
            .with_dim("N", y_mix.len())
            .with_reals("y", y_mix),
        &[
            vec![0.1, 0.4, -0.3, 0.2, 0.0],
            vec![-0.8, 1.1, 0.5, -0.7, -0.6],
        ],
    );

    // 2. `stochastic_volatility`: `observe y[t] ~ normal(0, exp(0.5 * h[t]))`.
    let sv_src = r"
model stochastic_volatility[seq T](y: real[T]) {
    mu ~ normal(0, 2)
    phi_unit: unit ~ beta(18, 2)
    sigma: positive ~ exponential(2)
    h_std: real[T] ~ normal(0, 1)
    phi = 2 * phi_unit - 1
    h0 = mu + h_std[0] * sigma / sqrt(4 * phi_unit * (1 - phi_unit))
    h = scan_all t in T init h0 with |prev| {
        select(t == 0, h0, mu + phi * (prev - mu) + h_std[t] * sigma)
    }
    plate t in T {
        observe y[t] ~ normal(0, exp(0.5 * h[t]))
    }
}
";
    let y_sv = vec![0.4, -1.2, 0.8, -0.3, 1.5, -0.7];
    assert_parity_and_fd(
        sv_src,
        "stochastic_volatility",
        &BoundData::new()
            .with_dim("T", y_sv.len())
            .with_reals("y", y_sv.clone()),
        &DataEnv::new()
            .with_dim("T", y_sv.len())
            .with_reals("y", y_sv),
        &[vec![-0.2, 1.5, -0.5, 0.1, -0.3, 0.2, -0.1, 0.4, -0.2]],
    );

    // 3. `garch11`: `Scan` + `Select` + `Sqrt(alpha0 + alpha1*(y[t-1]-mu)^2 + beta1*prev^2)`.
    let garch_src = r"
model garch11[seq T](y: real[T], sigma1: positive) {
    mu ~ flat()
    alpha0: positive ~ flat()
    alpha1: unit ~ flat()
    beta1: interval(0, 1 - alpha1) ~ flat()
    sigma = scan_all t in T init sigma1 with |prev_s| {
        select(
            t == 0,
            sigma1,
            sqrt(alpha0 + alpha1 * (y[t - 1] - mu) ^ 2 + beta1 * prev_s ^ 2)
        )
    }
    plate t in T {
        observe y[t] ~ normal(mu, sigma[t])
    }
}
";
    let y_garch = vec![5.0, 5.4, 4.1, 6.2, 4.8, 5.1];
    assert_parity_and_fd(
        garch_src,
        "garch11",
        &BoundData::new()
            .with_dim("T", y_garch.len())
            .with_reals("y", y_garch.clone())
            .with_reals("sigma1", vec![1.2]),
        &DataEnv::new()
            .with_dim("T", y_garch.len())
            .with_reals("y", y_garch)
            .with_reals("sigma1", vec![1.2]),
        &[vec![4.9, 0.1, -0.4, 0.2], vec![5.2, -0.5, 0.3, -0.7]],
    );

    // 4. `Deterministic` positive scales (`exp`, `softplus`, `log1p_exp`) in `normal_lpdf`.
    let det_src = r"
model det_pos_lpdf[N](y: real[N]) {
    a ~ normal(0, 1)
    b ~ normal(0, 1)
    c ~ normal(0, 1)
    s1 = exp(a)
    s2 = softplus(b)
    s3 = log1p_exp(c)
    potential(a, b, c) += normal_lpdf(y, 0.0, s1)
        + normal_lpdf(y, 0.0, s2)
        + normal_lpdf(y, 0.0, s3)
}
";
    let y_det = vec![-0.5, 0.0, 0.7, 1.2];
    assert_parity_and_fd(
        det_src,
        "det_pos_lpdf",
        &BoundData::new()
            .with_dim("N", y_det.len())
            .with_reals("y", y_det.clone()),
        &DataEnv::new()
            .with_dim("N", y_det.len())
            .with_reals("y", y_det),
        &[vec![0.2, -0.3, 0.5], vec![-1.1, 0.8, -0.7]],
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn normal_lpdf_underflow_overflow_and_log_mix_edge_parity() {
    let reg = ModuleRegistry::new();

    // (A) Top-level `normal_lpdf(y, mu, exp(log_sd))`:
    //   - `log_sd = -1000.0` (underflow to `0.0`), both `y != mu` and `y == mu`:
    //     BOTH CompiledDensity (`value` and `value_grad`) and RefInterpreter return `OutsideSupport`.
    //   - `log_sd = +1000.0` (overflow to `+inf`), both `y != mu` and `y == mu`:
    //     BOTH reject (CompiledDensity -> `OutsideSupport`, RefInterpreter -> `Fault(Infinity)`).
    let top_src = r"
model top_exp_lpdf(y: real) {
    mu ~ flat()
    log_sd ~ flat()
    potential(mu, log_sd) += normal_lpdf(y, mu, exp(log_sd))
}
";
    let top_model = compile_source(top_src, &reg, Some("top_exp_lpdf")).expect("compile");
    for y in [1.0_f64, 0.0_f64] {
        let bound = BoundData::new().with_reals("y", vec![y]);
        let data = DataEnv::new().with_real("y", y);
        let plan = compile_plan(&top_model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();

        // Underflow (`sd = exp(-1000.0) == 0.0`) with `mu = 0.0` covers both `y != mu` and `y == mu`.
        let q_under = [0.0, -1000.0];
        let mut g = [1.0, 1.0];
        assert!(
            matches!(
                post.eval_value(&q_under, &mut scratch),
                Outcome::OutsideSupport
            ),
            "top-level underflow value (y={y}) must be OutsideSupport"
        );
        assert!(
            matches!(ev.value_grad(&q_under, &mut g), Outcome::OutsideSupport),
            "top-level underflow value_grad (y={y}) must be OutsideSupport"
        );
        assert_eq!(g, [0.0, 0.0]);
        assert!(
            matches!(
                ref_unconstrained_lp(&top_model, &post, &data, &q_under),
                Outcome::OutsideSupport
            ),
            "ref top-level underflow (y={y}) must be OutsideSupport"
        );

        // Overflow (`sd = exp(1000.0) == +inf`).
        let q_over = [0.0, 1000.0];
        let mut g = [1.0, 1.0];
        assert!(
            matches!(
                post.eval_value(&q_over, &mut scratch),
                Outcome::OutsideSupport
            ),
            "top-level overflow value (y={y}) must reject"
        );
        assert!(
            matches!(ev.value_grad(&q_over, &mut g), Outcome::OutsideSupport),
            "top-level overflow value_grad (y={y}) must reject"
        );
        assert_eq!(g, [0.0, 0.0]);
        assert!(
            !matches!(
                ref_unconstrained_lp(&top_model, &post, &data, &q_over),
                Outcome::Finite(_)
            ),
            "ref top-level overflow (y={y}) must reject"
        );
    }

    // (B) Inside `log_mix(0.5, normal_lpdf(y, mu1, exp(log_sd1)), normal_lpdf(y, 0.0, 1.0))`
    // with `flat()` priors so ONLY the mixture branch touches `log_sd1`!
    //   - Underflow `log_sd1 = -1000.0` (both `y != mu1` and `y == mu1`):
    //     `raw = NaN` propagates through `log_mix` -> `OutsideSupport` in BOTH `value` and
    //     `value_grad`, matching `RefInterpreter`'s `OutsideSupport`!
    //   - Overflow `log_sd1 = +1000.0` (both `y != mu1` and `y == mu1`):
    //     `0.0 * (+inf) = NaN` propagates through `log_mix` -> `OutsideSupport` in BOTH
    //     `value` and `value_grad` (NEVER swallowed into a finite value!), matching
    //     `RefInterpreter`'s rejection!
    let mix_exp_src = r"
model mix_exp_lpdf(y: real) {
    mu1 ~ flat()
    log_sd1 ~ flat()
    potential(mu1, log_sd1) += log_mix(
        0.5,
        normal_lpdf(y, mu1, exp(log_sd1)),
        normal_lpdf(y, 0.0, 1.0)
    )
}
";
    let mix_model = compile_source(mix_exp_src, &reg, Some("mix_exp_lpdf")).expect("compile");
    for y in [1.0_f64, 0.0_f64] {
        let bound = BoundData::new().with_reals("y", vec![y]);
        let data = DataEnv::new().with_real("y", y);
        let plan = compile_plan(&mix_model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();

        // Sanity: finite point matches RefInterpreter to <1e-12.
        let q_ok = [0.3, -0.2];
        let mut g_ok = [0.0, 0.0];
        let Outcome::Finite(c_lp) = ev.value_grad(&q_ok, &mut g_ok) else {
            panic!("expected finite mix_exp_lpdf at finite point");
        };
        let Outcome::Finite(r_lp) = ref_unconstrained_lp(&mix_model, &post, &data, &q_ok) else {
            panic!("expected finite ref mix_exp_lpdf at finite point");
        };
        assert!((c_lp - r_lp).abs() < 1e-12);

        // Underflow (`sd1 = exp(-1000.0) == 0.0`).
        let q_under = [0.0, -1000.0];
        let mut g = [1.0, 1.0];
        assert!(
            matches!(
                post.eval_value(&q_under, &mut scratch),
                Outcome::OutsideSupport
            ),
            "log_mix underflow value (y={y}) must be OutsideSupport"
        );
        assert!(
            matches!(ev.value_grad(&q_under, &mut g), Outcome::OutsideSupport),
            "log_mix underflow value_grad (y={y}) must be OutsideSupport"
        );
        assert_eq!(g, [0.0, 0.0]);
        assert!(
            matches!(
                ref_unconstrained_lp(&mix_model, &post, &data, &q_under),
                Outcome::OutsideSupport
            ),
            "ref log_mix underflow (y={y}) must be OutsideSupport"
        );

        // Overflow (`sd1 = exp(1000.0) == +inf`).
        let q_over = [0.0, 1000.0];
        let mut g = [1.0, 1.0];
        assert!(
            matches!(
                post.eval_value(&q_over, &mut scratch),
                Outcome::OutsideSupport
            ),
            "log_mix overflow value (y={y}) must NOT be swallowed into Finite"
        );
        assert!(
            matches!(ev.value_grad(&q_over, &mut g), Outcome::OutsideSupport),
            "log_mix overflow value_grad (y={y}) must NOT be swallowed into Finite"
        );
        assert_eq!(g, [0.0, 0.0]);
        assert!(
            !matches!(
                ref_unconstrained_lp(&mix_model, &post, &data, &q_over),
                Outcome::Finite(_)
            ),
            "ref log_mix overflow (y={y}) must reject"
        );
    }

    // (C) Same `log_mix` check with a `positive` state parameter (`LowerExp` bijector)
    // and flat prior: `u = -1000.0` (underflow) and `u = +1000.0` (overflow) must BOTH
    // reject cleanly in `value`, `value_grad`, and `RefInterpreter`.
    let mix_pos_src = r"
model mix_pos_lpdf(y: real) {
    sd1: positive ~ flat()
    potential(sd1) += log_mix(
        0.5,
        normal_lpdf(y, 0.0, sd1),
        normal_lpdf(y, 0.0, 1.0)
    )
}
";
    let mix_pos_model = compile_source(mix_pos_src, &reg, Some("mix_pos_lpdf")).expect("compile");
    let bound_pos = BoundData::new().with_reals("y", vec![0.5]);
    let data_pos = DataEnv::new().with_real("y", 0.5);
    let post_pos = ReducedPosterior::bind(
        compile_plan(&mix_pos_model, CompileOptions::default()).expect("plan"),
        &bound_pos,
    )
    .expect("bind");
    let mut ev_pos = post_pos.evaluator();
    let mut scratch_pos = ReducedScratch::default();
    for extreme_u in [-1000.0_f64, 1000.0_f64] {
        let q = [extreme_u];
        let mut g = [1.0];
        assert!(
            matches!(
                post_pos.eval_value(&q, &mut scratch_pos),
                Outcome::OutsideSupport
            ),
            "mix_pos_lpdf value at u={extreme_u} must reject"
        );
        assert!(
            matches!(ev_pos.value_grad(&q, &mut g), Outcome::OutsideSupport),
            "mix_pos_lpdf value_grad at u={extreme_u} must reject"
        );
        assert_eq!(g, [0.0]);
        assert!(
            !matches!(
                ref_unconstrained_lp(&mix_pos_model, &post_pos, &data_pos, &q),
                Outcome::Finite(_)
            ),
            "ref mix_pos_lpdf at u={extreme_u} must reject"
        );
    }

    // (D) Vectorized `normal_lpdf` inside `log_mix` (both scalar-`sd` and vector-`sd` paths)
    // rejects overflow/underflow cleanly.
    let mix_vec_src = r"
model mix_vec_lpdf[N](y: real[N]) {
    log_sd: real[N] ~ flat()
    potential(log_sd) += log_mix(
        0.5,
        normal_lpdf(y, 0.0, exp(log_sd)),
        normal_lpdf(y, 0.0, 1.0)
    )
}
";
    let mix_vec_model = compile_source(mix_vec_src, &reg, Some("mix_vec_lpdf")).expect("compile");
    let bound_v = BoundData::new()
        .with_dim("N", 2)
        .with_reals("y", vec![0.0, 1.0]);
    let data_v = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("y", vec![0.0, 1.0]);
    let post_v = ReducedPosterior::bind(
        compile_plan(&mix_vec_model, CompileOptions::default()).expect("plan"),
        &bound_v,
    )
    .expect("bind");
    let mut ev_v = post_v.evaluator();
    let mut scratch_v = ReducedScratch::default();
    for q in [[0.0, -1000.0], [0.0, 1000.0]] {
        let mut g = [1.0, 1.0];
        assert!(matches!(
            post_v.eval_value(&q, &mut scratch_v),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ev_v.value_grad(&q, &mut g),
            Outcome::OutsideSupport
        ));
        assert_eq!(g, [0.0, 0.0]);
        assert!(!matches!(
            ref_unconstrained_lp(&mix_vec_model, &post_v, &data_v, &q),
            Outcome::Finite(_)
        ));
    }

    // (E) Non-positive scale counterexample (`sd ~ flat()`): NOT provably positive, so
    // `CondBranch` guards stay in place and reject `sd <= 0`.
    let unguarded_src = r"
model unguarded_sd_lpdf() {
    x ~ flat()
    sd ~ flat()
    potential(x, sd) += normal_lpdf(x, 0.0, sd)
}
";
    let unguarded_model =
        compile_source(unguarded_src, &reg, Some("unguarded_sd_lpdf")).expect("compile");
    let post_u = ReducedPosterior::bind(
        compile_plan(&unguarded_model, CompileOptions::default()).expect("plan"),
        &BoundData::new(),
    )
    .expect("bind");
    let mut ev_u = post_u.evaluator();
    let mut scratch_u = ReducedScratch::default();
    for bad_sd in [0.0, -0.5, -10.0] {
        let q = [0.2, bad_sd];
        let mut g = [1.0, 1.0];
        assert!(matches!(
            post_u.eval_value(&q, &mut scratch_u),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ev_u.value_grad(&q, &mut g),
            Outcome::OutsideSupport
        ));
        assert_eq!(g, [0.0, 0.0]);
        assert!(matches!(
            ref_unconstrained_lp(&unguarded_model, &post_u, &DataEnv::new(), &q),
            Outcome::OutsideSupport
        ));
    }

    // (F) Valid positive subnormal scale (`exp(-730.0) > 0`) with zero residual stays finite
    // and matches `RefInterpreter` (the branchless domain witness must not reject subnormals).
    {
        let bound_sub = BoundData::new().with_reals("y", vec![0.0]);
        let data_sub = DataEnv::new().with_real("y", 0.0);
        let post_sub = ReducedPosterior::bind(
            compile_plan(&top_model, CompileOptions::default()).expect("plan"),
            &bound_sub,
        )
        .expect("bind");
        let mut ev_sub = post_sub.evaluator();
        let mut scratch_sub = ReducedScratch::default();
        let q_sub = [0.0, -730.0];
        let mut g_sub = [0.0, 0.0];
        let Outcome::Finite(val_sub) = post_sub.eval_value(&q_sub, &mut scratch_sub) else {
            panic!("valid subnormal scale must remain finite in eval_value");
        };
        let Outcome::Finite(vg_sub) = ev_sub.value_grad(&q_sub, &mut g_sub) else {
            panic!("valid subnormal scale must remain finite in value_grad");
        };
        let Outcome::Finite(ref_sub) =
            ref_unconstrained_lp(&top_model, &post_sub, &data_sub, &q_sub)
        else {
            panic!("valid subnormal scale must remain finite in RefInterpreter");
        };
        // `exp(-730.0)` is a subnormal with only ~21 bits of mantissa (~5e-7 rounding in
        // `RefInterpreter`'s `exp(-730).ln()`), whereas `CompiledDensity` folds `ln(exp(u)) -> u`.
        assert!((val_sub - vg_sub).abs() < 1e-12);
        assert!((vg_sub - ref_sub).abs() < 1e-5);
        assert!((g_sub[1] + 1.0).abs() < 1e-12);
    }

    // (G) NaN input rejected consistently.
    let q_nan = [0.0, f64::NAN];
    let mut g_nan = [1.0, 1.0];
    assert!(!matches!(
        post_u.eval_value(&q_nan, &mut scratch_u),
        Outcome::Finite(_)
    ));
    assert!(!matches!(
        ev_u.value_grad(&q_nan, &mut g_nan),
        Outcome::Finite(_)
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_review_regressions_all_six_counterexamples() {
    let reg = ModuleRegistry::new();

    // 1a (P0): `s = select(z > 0.0, y, -1.0)` (inherits `y`'s `positive` support in syntax)
    // in `normal_lpdf(0, 0, s) - normal_lpdf(0, 1, s)` MUST reject at `y = 1, z = -1`.
    {
        let src = r"
model select_neg_scale() {
    y: positive ~ flat()
    z ~ flat()
    s = select(z > 0.0, y, -1.0)
    potential(y, z) += normal_lpdf(0.0, 0.0, s) - normal_lpdf(0.0, 1.0, s)
}
";
        let model = compile_source(src, &reg, Some("select_neg_scale")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        // `y = exp(0.0) = 1.0`, `z = -1.0` -> `s = -1.0` -> MUST reject!
        let q = [0.0, -1.0];
        let mut g = [1.0, 1.0];
        assert!(
            matches!(post.eval_value(&q, &mut scratch), Outcome::OutsideSupport),
            "select(z>0, y, -1.0) value must be OutsideSupport"
        );
        assert!(
            matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport),
            "select(z>0, y, -1.0) value_grad must be OutsideSupport"
        );
        assert_eq!(g, [0.0, 0.0]);
        assert!(matches!(
            ref_unconstrained_lp(&model, &post, &DataEnv::new(), &q),
            Outcome::OutsideSupport
        ));
    }

    // 1b (P0): `s: positive = z` (deterministic support annotation must NOT override failed init proof).
    {
        let src = r"
model det_pos_annot() {
    z ~ flat()
    s: positive = z
    potential(z) += normal_lpdf(0.0, 0.0, s) - normal_lpdf(0.0, 1.0, s)
}
";
        let model = compile_source(src, &reg, Some("det_pos_annot")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        for bad_z in [-1.0_f64, 0.0_f64] {
            let q = [bad_z];
            let mut g = [1.0];
            assert!(matches!(
                post.eval_value(&q, &mut scratch),
                Outcome::OutsideSupport
            ));
            assert!(matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport));
            assert_eq!(g, [0.0]);
            assert!(matches!(
                ref_unconstrained_lp(&model, &post, &DataEnv::new(), &q),
                Outcome::OutsideSupport
            ));
        }
    }

    // 1c (P0): Negative supplied `positive` data multiplied by `exp(z)` MUST NOT trust unchecked data Support.
    {
        let src = r"
model neg_pos_data(s_data: positive) {
    z ~ flat()
    s = s_data * exp(z)
    potential(z) += normal_lpdf(0.0, 0.0, s) - normal_lpdf(0.0, 1.0, s)
}
";
        let model = compile_source(src, &reg, Some("neg_pos_data")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_reals("s_data", vec![-2.0]);
        let data = DataEnv::new().with_real("s_data", -2.0);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        let q = [0.0];
        let mut g = [1.0];
        assert!(matches!(
            post.eval_value(&q, &mut scratch),
            Outcome::OutsideSupport
        ));
        assert!(matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport));
        assert_eq!(g, [0.0]);
        assert!(matches!(
            ref_unconstrained_lp(&model, &post, &data, &q),
            Outcome::OutsideSupport
        ));
    }

    // 2a (P1): Negative objective coefficients (`0.0 - normal_lpdf(...)`) and cancellation
    // (`normal_lpdf(y, 0, exp(z)) - normal_lpdf(y, 1, exp(z))`) MUST NOT defeat `AssertPosFinite`.
    for (name, src) in [
        (
            "neg_normal_lpdf",
            r"
model neg_normal_lpdf(y: real) {
    z ~ flat()
    potential(z) += 0.0 - normal_lpdf(y, 0.0, exp(z))
}
",
        ),
        (
            "diff_normal_lpdf",
            r"
model diff_normal_lpdf(y: real) {
    z ~ flat()
    potential(z) += normal_lpdf(y, 0.0, exp(z)) - normal_lpdf(y, 1.0, exp(z))
}
",
        ),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_reals("y", vec![1.0]);
        let data = DataEnv::new().with_real("y", 1.0);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();

        // Finite point matches RefInterpreter + FD.
        let q_ok = [0.3];
        let mut g_ok = [0.0];
        let Outcome::Finite(c_lp) = ev.value_grad(&q_ok, &mut g_ok) else {
            panic!("{name} finite eval failed");
        };
        let Outcome::Finite(r_lp) = ref_unconstrained_lp(&model, &post, &data, &q_ok) else {
            panic!("{name} ref eval failed");
        };
        assert!((c_lp - r_lp).abs() < 1e-12);
        let fd = fd_grad(&post, &q_ok, 1e-6);
        assert!((g_ok[0] - fd[0]).abs() < 1e-5 * (1.0 + fd[0].abs()));

        // Overflow (`z = 1000`) and underflow (`z = -1000`) MUST both reject!
        for extreme_z in [1000.0_f64, -1000.0_f64] {
            let q = [extreme_z];
            let mut g = [1.0];
            assert!(
                matches!(post.eval_value(&q, &mut scratch), Outcome::OutsideSupport),
                "{name} value at z={extreme_z} must reject"
            );
            assert!(
                matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport),
                "{name} value_grad at z={extreme_z} must reject"
            );
            assert_eq!(g, [0.0]);
            assert!(!matches!(
                ref_unconstrained_lp(&model, &post, &data, &q),
                Outcome::Finite(_)
            ));
        }
    }

    // 2b (P1): Single-obs fast Normal `observe y ~ normal(0, exp(z))` at `z = ±1000` MUST reject.
    {
        let src = r"
model single_obs_fast_normal(y: real) {
    z ~ flat()
    observe y ~ normal(0.0, exp(z))
}
";
        let model = compile_source(src, &reg, Some("single_obs_fast_normal")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_reals("y", vec![1.0]);
        let data = DataEnv::new().with_real("y", 1.0);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        for extreme_z in [1000.0_f64, -1000.0_f64] {
            let q = [extreme_z];
            let mut g = [1.0];
            assert!(
                matches!(post.eval_value(&q, &mut scratch), Outcome::OutsideSupport),
                "single-obs observe normal at z={extreme_z} value must reject"
            );
            assert!(
                matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport),
                "single-obs observe normal at z={extreme_z} value_grad must reject"
            );
            assert_eq!(g, [0.0]);
            assert!(!matches!(
                ref_unconstrained_lp(&model, &post, &data, &q),
                Outcome::Finite(_)
            ));
        }
    }

    // 3 (P1): Shared tiny scale `N=2, y=[0,0], z=-460` (`sigma^2` underflows to `0.0`)
    // MUST stay finite (`918.1621229335907`, `grad = [-2.0]`), matching `RefInterpreter`.
    {
        let src = r"
model shared_tiny_sigma[N](y: real[N]) {
    z ~ flat()
    plate i in N {
        observe y[i] ~ normal(0.0, exp(z))
    }
}
";
        let model = compile_source(src, &reg, Some("shared_tiny_sigma")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new()
            .with_dim("N", 2)
            .with_reals("y", vec![0.0, 0.0]);
        let data = DataEnv::new()
            .with_dim("N", 2)
            .with_reals("y", vec![0.0, 0.0]);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        let q = [-460.0];
        let mut g = [0.0];
        let Outcome::Finite(val_only) = post.eval_value(&q, &mut scratch) else {
            panic!("shared tiny sigma value must be finite at z=-460");
        };
        let Outcome::Finite(vg_lp) = ev.value_grad(&q, &mut g) else {
            panic!("shared tiny sigma value_grad must be finite at z=-460");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("shared tiny sigma ref must be finite at z=-460");
        };
        assert!((val_only - vg_lp).abs() < 1e-12);
        assert!(
            (vg_lp - ref_lp).abs() < 1e-10,
            "compiled={vg_lp} ref={ref_lp}"
        );
        assert!((g[0] - (-2.0)).abs() < 1e-12, "grad={}", g[0]);

        // Also verify shared overflow `z = 1000` rejects cleanly.
        let mut g_over = [1.0];
        assert!(matches!(
            post.eval_value(&[1000.0], &mut scratch),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ev.value_grad(&[1000.0], &mut g_over),
            Outcome::OutsideSupport
        ));
        assert_eq!(g_over, [0.0]);
    }

    // 4 (P1): Dynamic positive `select(z > 0.0, 1.0, 2.0)` as Normal scale MUST bind cleanly
    // (never fail with `scale is not known to lie in [0, inf]`) and match `RefInterpreter` + FD.
    {
        let src = r"
model dynamic_select_pos_scale[N](y: real[N]) {
    mu ~ normal(0.0, 5.0)
    z ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ normal(mu, select(z > 0.0, 1.0, 2.0))
    }
}
";
        let y = vec![-0.3, 0.7, 1.2];
        assert_parity_and_fd(
            src,
            "dynamic_select_pos_scale",
            &BoundData::new()
                .with_dim("N", y.len())
                .with_reals("y", y.clone()),
            &DataEnv::new().with_dim("N", y.len()).with_reals("y", y),
            &[vec![0.4, 1.0], vec![0.4, -1.0]],
        );
    }

    // 5 (P1): 32 left-associated `+ 1.0` terms on unconstrained `z` MUST compile/bind in O(N) time.
    {
        let mut expr = String::from("z");
        for _ in 0..32 {
            expr = format!("({expr} + 1.0)");
        }
        let src = format!(
            "model deep_add_chain(y: real) {{\n    z ~ normal(0.0, 1.0)\n    observe y ~ normal(0.0, {expr})\n}}\n"
        );
        let t0 = std::time::Instant::now();
        let model = compile_source(&src, &reg, Some("deep_add_chain")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new().with_reals("y", vec![0.5]);
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let elapsed = t0.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "32-term left-associated + 1.0 chain took {elapsed:?} (expected O(N))"
        );
        // Verify guarded evaluation works for both positive (`z = 0` -> `32 > 0`) and negative (`z = -40` -> `-8 <= 0`).
        let mut ev = post.evaluator();
        let mut g = [0.0];
        assert!(matches!(ev.value_grad(&[0.0], &mut g), Outcome::Finite(_)));
        assert!(matches!(
            ev.value_grad(&[-40.0], &mut g),
            Outcome::OutsideSupport
        ));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_delta_review_regressions_all_four_counterexamples() {
    let reg = ModuleRegistry::new();

    // 1 (P0): Negative/zero scales inside `log_mix` MUST return `OutsideSupport`, NEVER `Finite`,
    // across `s: positive = z`, `select(z > 0, y, -1.0)`, and negative supplied `positive` data.
    {
        let src_det = r"
model log_mix_det_neg() {
    z ~ flat()
    s: positive = z
    potential(z) += log_mix(0.5, normal_lpdf(0.0, 0.0, s), 0.0)
}
";
        let model = compile_source(src_det, &reg, Some("log_mix_det_neg")).expect("compile");
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &BoundData::new(),
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        for bad_z in [-1.0_f64, 0.0_f64] {
            let q = [bad_z];
            let mut g = [1.0];
            assert!(
                matches!(post.eval_value(&q, &mut scratch), Outcome::OutsideSupport),
                "log_mix(s: positive = z) value at z={bad_z} must be OutsideSupport"
            );
            assert!(
                matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport),
                "log_mix(s: positive = z) value_grad at z={bad_z} must be OutsideSupport"
            );
            assert_eq!(g, [0.0]);
            assert!(matches!(
                ref_unconstrained_lp(&model, &post, &DataEnv::new(), &q),
                Outcome::OutsideSupport
            ));
        }

        let src_sel = r"
model log_mix_select_neg() {
    y: positive ~ flat()
    z ~ flat()
    s = select(z > 0.0, y, -1.0)
    potential(y, z) += log_mix(0.5, normal_lpdf(0.0, 0.0, s), 0.0)
}
";
        let m_sel = compile_source(src_sel, &reg, Some("log_mix_select_neg")).expect("compile");
        let p_sel = ReducedPosterior::bind(
            compile_plan(&m_sel, CompileOptions::default()).expect("plan"),
            &BoundData::new(),
        )
        .expect("bind");
        let mut ev_sel = p_sel.evaluator();
        let mut g2 = [1.0, 1.0];
        assert!(matches!(
            p_sel.eval_value(&[0.0, -1.0], &mut scratch),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ev_sel.value_grad(&[0.0, -1.0], &mut g2),
            Outcome::OutsideSupport
        ));
        assert_eq!(g2, [0.0, 0.0]);

        let src_data = r"
model log_mix_neg_data(s_data: positive) {
    z ~ flat()
    potential(z) += log_mix(0.5, normal_lpdf(0.0, 0.0, s_data * exp(z)), 0.0)
}
";
        let m_data = compile_source(src_data, &reg, Some("log_mix_neg_data")).expect("compile");
        let p_data = ReducedPosterior::bind(
            compile_plan(&m_data, CompileOptions::default()).expect("plan"),
            &BoundData::new().with_reals("s_data", vec![-2.0]),
        )
        .expect("bind");
        let mut ev_data = p_data.evaluator();
        let mut g1 = [1.0];
        assert!(matches!(
            p_data.eval_value(&[0.0], &mut scratch),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ev_data.value_grad(&[0.0], &mut g1),
            Outcome::OutsideSupport
        ));
        assert_eq!(g1, [0.0]);
    }

    // 2 (P1): `0.0 * L` and `L - L` (with `L = normal_lpdf(y, 0.0, exp(z))`) MUST harvest
    // nested `AssertPosFinite` witnesses in `linearize` and reject at `z = ±1000`.
    for (name, src) in [
        (
            "zero_times_lpdf",
            r"
model zero_times_lpdf(y: real) {
    z ~ flat()
    lp = normal_lpdf(y, 0.0, exp(z))
    potential(z) += 0.0 * lp
}
",
        ),
        (
            "lpdf_minus_self",
            r"
model lpdf_minus_self(y: real) {
    z ~ flat()
    lp = normal_lpdf(y, 0.0, exp(z))
    potential(z) += lp - lp
}
",
        ),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![1.0]);
        let data = DataEnv::new().with_real("y", 1.0);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();

        // Valid finite `z = 0.5` evaluates to `0.0` with zero gradient.
        let mut g_ok = [1.0];
        let Outcome::Finite(v_ok) = ev.value_grad(&[0.5], &mut g_ok) else {
            panic!("{name} finite eval failed");
        };
        assert!(v_ok.abs() < 1e-12);
        assert!(g_ok[0].abs() < 1e-12);

        // Overflow (`z = 1000`) and underflow (`z = -1000`) MUST both reject!
        for extreme_z in [1000.0_f64, -1000.0_f64] {
            let q = [extreme_z];
            let mut g = [1.0];
            assert!(
                matches!(post.eval_value(&q, &mut scratch), Outcome::OutsideSupport),
                "{name} value at z={extreme_z} must reject"
            );
            assert!(
                matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport),
                "{name} value_grad at z={extreme_z} must reject"
            );
            assert_eq!(g, [0.0]);
            assert!(!matches!(
                ref_unconstrained_lp(&model, &post, &data, &q),
                Outcome::Finite(_)
            ));
        }
    }

    // 3 (P1): Shared-scale Gaussian with tiny residuals `N=2, y=[1e-200, 2e-200]`
    // (both fixed `mu = 0` and free `mu`) at `z = -460` and `z = -740` MUST preserve
    // un-squared residuals without underflow and match `RefInterpreter` + exact gradients.
    {
        let src_fixed = r"
model tiny_y_fixed_mu[N](y: real[N]) {
    z ~ flat()
    plate i in N {
        observe y[i] ~ normal(0.0, exp(z))
    }
}
";
        let y = vec![1e-200_f64, 2e-200_f64];
        let bound = BoundData::new().with_dim("N", 2).with_reals("y", y.clone());
        let data = DataEnv::new().with_dim("N", 2).with_reals("y", y.clone());
        let model = compile_source(src_fixed, &reg, Some("tiny_y_fixed_mu")).expect("compile");
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();

        for z in [-460.0_f64, -740.0_f64] {
            let sigma = z.exp();
            let z_sq = (y[0] / sigma).powi(2) + (y[1] / sigma).powi(2);
            let expected_dz = z_sq - 2.0;
            let mut g = [0.0];
            let Outcome::Finite(val_only) = post.eval_value(&[z], &mut scratch) else {
                panic!("tiny_y_fixed_mu value failed at z={z}");
            };
            let Outcome::Finite(vg_lp) = ev.value_grad(&[z], &mut g) else {
                panic!("tiny_y_fixed_mu value_grad failed at z={z}");
            };
            let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &[z]) else {
                panic!("tiny_y_fixed_mu ref failed at z={z}");
            };
            assert!((val_only - vg_lp).abs() <= 1e-12 * (1.0 + vg_lp.abs()));
            assert!(
                (vg_lp - ref_lp).abs() <= 1e-5 * (1.0 + ref_lp.abs()),
                "tiny_y_fixed_mu z={z}: compiled={vg_lp} ref={ref_lp}"
            );
            assert!(
                (g[0] - expected_dz).abs() <= 1e-10 * (1.0 + expected_dz.abs()),
                "tiny_y_fixed_mu z={z}: grad={} expected={expected_dz}",
                g[0]
            );
        }

        // Same tiny residuals with free `mu` (verifies within-cell variance is not lost to underflow!).
        let src_free = r"
model tiny_y_free_mu[N](y: real[N]) {
    mu ~ flat()
    z ~ flat()
    plate i in N {
        observe y[i] ~ normal(mu, exp(z))
    }
}
";
        let m_free = compile_source(src_free, &reg, Some("tiny_y_free_mu")).expect("compile");
        let p_free = ReducedPosterior::bind(
            compile_plan(&m_free, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev_free = p_free.evaluator();
        let q = [0.0, -460.0];
        let sigma = (-460.0_f64).exp();
        let z_sq = (y[0] / sigma).powi(2) + (y[1] / sigma).powi(2);
        let expected_dz = z_sq - 2.0;
        let expected_dmu = ((y[0] / sigma) + (y[1] / sigma)) / sigma;
        let mut g = [0.0, 0.0];
        let Outcome::Finite(vg_lp) = ev_free.value_grad(&q, &mut g) else {
            panic!("tiny_y_free_mu value_grad failed at z=-460");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m_free, &p_free, &data, &q) else {
            panic!("tiny_y_free_mu ref failed at z=-460");
        };
        assert!(
            (vg_lp - ref_lp).abs() < 1e-10,
            "tiny_y_free_mu: compiled={vg_lp} ref={ref_lp}"
        );
        assert!(
            (g[0] - expected_dmu).abs() <= 1e-10 * expected_dmu.abs(),
            "tiny_y_free_mu dmu={} expected={expected_dmu}",
            g[0]
        );
        assert!(
            (g[1] - expected_dz).abs() <= 1e-10 * (1.0 + expected_dz.abs()),
            "tiny_y_free_mu dz={} expected={expected_dz}",
            g[1]
        );
    }

    // 4 (P1): Subnormal scale adjoints in shared-scale Gaussian (`N=2, y=[0, 0], z=-740`)
    // MUST stay finite in BOTH `eval_value` and `value_grad` with exact `grad = [-2.0]`!
    {
        let src = r"
model shared_subnormal_sigma[N](y: real[N]) {
    z ~ flat()
    plate i in N {
        observe y[i] ~ normal(0.0, exp(z))
    }
}
";
        let model = compile_source(src, &reg, Some("shared_subnormal_sigma")).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", 2)
            .with_reals("y", vec![0.0, 0.0]);
        let data = DataEnv::new()
            .with_dim("N", 2)
            .with_reals("y", vec![0.0, 0.0]);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut scratch = ReducedScratch::default();
        let q = [-740.0];
        let mut g = [0.0];
        let Outcome::Finite(val_only) = post.eval_value(&q, &mut scratch) else {
            panic!("shared subnormal sigma value failed at z=-740");
        };
        let Outcome::Finite(vg_lp) = ev.value_grad(&q, &mut g) else {
            panic!("shared subnormal sigma value_grad must NOT overflow at z=-740");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("shared subnormal sigma ref failed at z=-740");
        };
        assert!((val_only - vg_lp).abs() < 1e-12);
        // `exp(-740)` is a subnormal with ~10 bits of mantissa (~5e-3 rounding in `RefInterpreter`),
        // while `CompiledDensity` folds `ln(exp(-740)) -> -740.0` exactly.
        assert!(
            (vg_lp - ref_lp).abs() < 1e-2,
            "compiled={vg_lp} ref={ref_lp}"
        );
        assert!((g[0] - (-2.0)).abs() < 1e-12, "grad={}", g[0]);
    }
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
fn branchless_cond_free_lognormal_qr_and_binomial_logit_parity() {
    let reg = ModuleRegistry::new();

    // 1. LogNormal regression (`N = 200`): direct `IrFactorKind::LogNormal` unlocks O(N)->O(d^2)
    // QR reduction with ZERO CondBranch ops, < 1e-10 RefInterpreter parity, and exact negative-y fallback!
    {
        let n = 200_usize;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 - 100.0) * 0.02).collect();
        let y: Vec<f64> = x.iter().map(|&xi| (1.5 + 0.4 * xi).exp()).collect();
        let src = r"
model ln_qr[N](x: real[N], y: real[N]) {
    alpha ~ normal(0.0, 5.0)
    beta ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe y[i] ~ log_normal(alpha + beta * x[i], sigma)
    }
}
";
        let model = compile_source(src, &reg, Some("ln_qr")).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y.clone());
        let data = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let cd = post.direct_compiled_density().expect("direct compiled");
        let cb = cd.cond_branch_summary();
        assert_eq!(cb.scalar_count + cb.batch_count, 0, "expected 0 CondBranch");
        assert!(
            cd.stats().operations <= 16,
            "expected LogNormal QR reduction to collapse N=200 ops, got {}",
            cd.stats().operations
        );
        let q = [1.2, 0.35, -0.4];
        let mut g = [0.0; 3];
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
            panic!("LogNormal QR eval failed");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("LogNormal ref failed");
        };
        assert!(
            (lp - ref_lp).abs() <= 1e-10 * (1.0 + ref_lp.abs()),
            "LogNormal QR parity mismatch: {lp} vs {ref_lp}"
        );

        // Non-positive observed `y <= 0` must fall back cleanly to OutsideSupport (never panic/NaN).
        let mut y_bad = vec![1.0; n];
        y_bad[17] = 0.0;
        let bound_bad = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x)
            .with_reals("y", y_bad);
        let post_bad = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound_bad,
        )
        .expect("bind bad");
        let mut ev_bad = post_bad.evaluator();
        assert!(matches!(
            ev_bad.value_grad(&q, &mut g),
            Outcome::OutsideSupport
        ));
    }

    // 2. BinomialLogit regression (`N = 100`): direct `IrFactorKind::BinomialLogit` unlocks
    // `ConstMatMul` GLM fusion with ZERO CondBranch ops and exact RefInterpreter parity!
    {
        let n = 100_usize;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 - 50.0) * 0.03).collect();
        let trials: Vec<i64> = (0..n).map(|i| 10 + (i % 7) as i64).collect();
        let y: Vec<i64> = trials.iter().map(|&ni| ni / 2).collect();
        let src = r"
model binom_glm[N](x: real[N], trials: int[N], y: int[N]) {
    alpha ~ normal(0.0, 2.0)
    beta ~ normal(0.0, 2.0)
    plate i in N {
        observe y[i] ~ binomial_logit(trials[i], alpha + beta * x[i])
    }
}
";
        let model = compile_source(src, &reg, Some("binom_glm")).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_ints("trials", trials.clone())
            .with_ints("y", y.clone());
        let data = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x)
            .with_ints("trials", trials)
            .with_ints("y", y);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let cd = post.direct_compiled_density().expect("direct compiled");
        let cb = cd.cond_branch_summary();
        assert_eq!(cb.scalar_count + cb.batch_count, 0, "expected 0 CondBranch");
        let q = [0.25, -0.4];
        let mut g = [0.0; 2];
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
            panic!("BinomialLogit eval failed");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("BinomialLogit ref failed");
        };
        assert!(
            (lp - ref_lp).abs() <= 1e-10 * (1.0 + ref_lp.abs()),
            "BinomialLogit parity mismatch: {lp} vs {ref_lp}"
        );
    }

    // 3. StudentT & Beta regression: ZERO CondBranch ops + extreme tail |z| ~ 1e80 overflow-free!
    {
        let n = 64_usize;
        let x: Vec<f64> = (0..n).map(|i| (i as f64 - 32.0) * 0.05).collect();
        let y: Vec<f64> = x.iter().map(|&xi| 0.3 * xi + 0.1).collect();
        let src = r"
model st_branchless[N](x: real[N], y: real[N]) {
    alpha ~ normal(0.0, 5.0)
    beta ~ normal(0.0, 2.0)
    sigma: positive ~ half_normal(2.0)
    nu: positive ~ gamma(2.0, 0.1)
    plate i in N {
        observe y[i] ~ student_t(nu, alpha + beta * x[i], sigma)
    }
}
";
        let model = compile_source(src, &reg, Some("st_branchless")).expect("compile");
        let bound = BoundData::new()
            .with_dim("N", n)
            .with_reals("x", x.clone())
            .with_reals("y", y.clone());
        let data = DataEnv::new()
            .with_dim("N", n)
            .with_reals("x", x)
            .with_reals("y", y);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let cd = post.direct_compiled_density().expect("direct compiled");
        let cb = cd.cond_branch_summary();
        assert_eq!(cb.scalar_count + cb.batch_count, 0, "expected 0 CondBranch");
        let q_ext = [0.1, 1e80, -0.3, 1.4];
        let mut g = [0.0; 4];
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&q_ext, &mut g) else {
            panic!("StudentT extreme tail overflowed");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q_ext) else {
            panic!("StudentT extreme tail ref failed");
        };
        assert!(
            (lp - ref_lp).abs() <= 1e-10 * (1.0 + ref_lp.abs()),
            "StudentT extreme tail mismatch: {lp} vs {ref_lp}"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn guard_edge_cases_gev_infinite_params_and_nonconst_cens() {
    let reg = ModuleRegistry::new();

    // 1. GEV nested guard: |xi| < 1e-8 (Gumbel branch), valid xi != 0, and 1 + xi*z <= 0 (OutsideSupport).
    {
        let src = r"
model gev_edge(y: real) {
    mu ~ normal(0.0, 5.0)
    sigma: positive ~ half_normal(2.0)
    xi ~ normal(0.0, 1.0)
    observe y ~ gen_extreme_value(mu, sigma, xi)
}
";
        let model = compile_source(src, &reg, Some("gev_edge")).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![2.5]);
        let data = DataEnv::new().with_real("y", 2.5);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];
        // (a) Gumbel limit |xi| < 1e-8
        for q in [[0.2, 0.1, 1e-12], [0.2, 0.1, 0.35], [0.2, 0.1, -0.15]] {
            let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
                panic!("GEV valid point {q:?} failed");
            };
            let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
                panic!("GEV ref valid point {q:?} failed");
            };
            assert!(
                (lp - ref_lp).abs() <= 1e-9 * (1.0 + ref_lp.abs()),
                "GEV mismatch at {q:?}: {lp} vs {ref_lp}"
            );
        }
        // (b) Outside GEV support: 1 + xi*(y - mu)/sigma <= 0 with xi = -1.0, mu = 0.0, sigma = 1.0, y = 2.5
        let q_out = [0.0, 0.0, -1.0];
        let out_c = ev.value_grad(&q_out, &mut g);
        let out_r = ref_unconstrained_lp(&model, &post, &data, &q_out);
        assert!(
            matches!(out_c, Outcome::OutsideSupport) && matches!(out_r, Outcome::OutsideSupport),
            "GEV outside support mismatch: compiled={out_c:?}, ref={out_r:?}"
        );
        assert_eq!(g, [0.0; 3]);
    }

    // 2. Infinite parameter (`exp(1000.0) == +inf`) on StudentT, Gamma, and Beta must reject cleanly.
    for (name, src) in [
        (
            "st_inf",
            r"
model st_inf(y: real) {
    mu ~ flat()
    log_s ~ flat()
    observe y ~ student_t(4.0, mu, exp(log_s))
}
",
        ),
        (
            "gamma_inf",
            r"
model gamma_inf(y: real) {
    log_a ~ flat()
    log_b ~ flat()
    observe y ~ gamma(exp(log_a), exp(log_b))
}
",
        ),
        (
            "beta_inf",
            r"
model beta_inf(y: real) {
    log_a ~ flat()
    log_b ~ flat()
    observe y ~ beta(exp(log_a), exp(log_b))
}
",
        ),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![0.4]);
        let data = DataEnv::new().with_real("y", 0.4);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [1.0; 2];
        let q_inf = [0.0, 1000.0];
        let out_c = ev.value_grad(&q_inf, &mut g);
        let out_r = ref_unconstrained_lp(&model, &post, &data, &q_inf);
        assert!(
            !matches!(out_c, Outcome::Finite(_)) && !matches!(out_r, Outcome::Finite(_)),
            "{name} infinite param must reject: compiled={out_c:?}, ref={out_r:?}"
        );
        assert_eq!(g, [0.0; 2]);
    }

    // 3. Non-constant censoring bounds on Exponential (incl. `lo <= 0` valid clamped interval and
    //    `hi <= 0` outside support): `scalar_lcdf_clamped` must return `-inf`, never `NaN`!
    {
        let src = r"
model exp_cens_dyn(y_dummy: real) {
    rate: positive ~ half_normal(2.0)
    lo ~ normal(0.0, 2.0)
    hi ~ normal(2.0, 2.0)
    observe y_dummy ~ exponential(rate) | cens(lo, hi)
}
";
        let model = compile_source(src, &reg, Some("exp_cens_dyn")).expect("compile");
        let bound = BoundData::new().with_reals("y_dummy", vec![0.5]);
        let data = DataEnv::new().with_real("y_dummy", 0.5);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];
        // (a) `lo < 0 < hi`: valid clamped interval `P(0 < X <= hi)`!
        // (b) `0 < lo < hi`: interior interval `P(lo < X <= hi)`!
        for q in [[0.1, -0.5, 1.5], [0.1, 0.4, 1.5]] {
            let Outcome::Finite(lp) = ev.value_grad(&q, &mut g) else {
                panic!("exp_cens_dyn valid point {q:?} failed");
            };
            let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
                panic!("exp_cens_dyn ref valid point {q:?} failed");
            };
            assert!(
                (lp - ref_lp).abs() <= 1e-10 * (1.0 + ref_lp.abs()),
                "exp_cens_dyn mismatch at {q:?}: {lp} vs {ref_lp}"
            );
        }
        // (c) `lo < hi <= 0`: outside support -> must reject identically to RefInterpreter.
        let q_out = [0.1, -1.5, -0.2];
        let out_c = ev.value_grad(&q_out, &mut g);
        let out_r = ref_unconstrained_lp(&model, &post, &data, &q_out);
        assert!(
            matches!(out_c, Outcome::OutsideSupport) && matches!(out_r, Outcome::OutsideSupport),
            "exp_cens_dyn hi<=0 mismatch: compiled={out_c:?}, ref={out_r:?}"
        );
        assert_eq!(g, [0.0; 3]);
    }

    // 4. `weight(0.0)` with outside-support parameter must still reject identically to RefInterpreter.
    {
        let src = r"
model weight_zero_edge(y: real) {
    mu ~ flat()
    log_s ~ flat()
    observe y ~ student_t(4.0, mu, exp(log_s)) | weight(0.0)
}
";
        let model = compile_source(src, &reg, Some("weight_zero_edge")).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![1.0]);
        let data = DataEnv::new().with_real("y", 1.0);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [1.0; 2];
        let q_under = [0.0, -1000.0];
        let out_c = ev.value_grad(&q_under, &mut g);
        let out_r = ref_unconstrained_lp(&model, &post, &data, &q_under);
        assert!(
            matches!(out_c, Outcome::OutsideSupport) && matches!(out_r, Outcome::OutsideSupport),
            "weight(0.0) underflow mismatch: compiled={out_c:?}, ref={out_r:?}"
        );
        assert_eq!(g, [0.0; 2]);
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn beta_complement_sum_hoisting_and_extreme_logit_parity() {
    let reg = ModuleRegistry::new();
    let n = 64_usize;
    let x: Vec<f64> = (0..n).map(|i| (i as f64 - 32.0) * 0.05).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.1 + 0.8 * ((i as f64 + 0.5) / n as f64))
        .collect();
    let src = r"
model beta_prop[N](x: real[N], y: real[N]) {
    alpha ~ normal(0.0, 2.0)
    beta ~ normal(0.0, 2.0)
    kappa: positive ~ exponential(0.5)
    plate i in N {
        observe y[i] ~ beta(kappa * inv_logit(alpha + beta * x[i]), kappa * (1.0 - inv_logit(alpha + beta * x[i])))
    }
}
";
    let model = compile_source(src, &reg, Some("beta_prop")).expect("compile");
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let data = DataEnv::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("y", y);
    let post = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("plan"),
        &bound,
    )
    .expect("bind");
    let cd = post.direct_compiled_density().expect("direct compiled");
    // Without complement-sum hoisting, `N = 64` emits ~772 ops (`a + b` + 3*N `lgamma`);
    // with hoisting, `lgamma(kappa)` runs ONCE (`<= 660` ops) and 0 `CondBranch`es!
    assert_eq!(
        cd.cond_branch_summary().scalar_count + cd.cond_branch_summary().batch_count,
        0
    );
    assert!(
        cd.stats().operations <= 660,
        "expected hoisted lgamma(kappa) (<= 660 ops), got {}",
        cd.stats().operations
    );
    // 1. Interior parity + FD gradient parity.
    assert_parity_and_fd(
        src,
        "beta_prop",
        &bound,
        &data,
        &[vec![0.1, -0.4, 1.2], vec![-1.5, 0.8, 0.2]],
    );
    // 2. Extreme logits (`alpha = +50` => `inv_logit == 1.0`, `b == 0.0`; `alpha = -1000` =>
    //    `inv_logit == 0.0`, `a == 0.0`) AND extreme `kappa` (`-1000`, `+1000`) MUST reject
    //    identically to `RefInterpreter`!
    let mut ev = post.evaluator();
    let mut g = [1.0; 3];
    for q_bad in [
        [50.0, 0.0, 1.0],
        [-1000.0, 0.0, 1.0],
        [0.0, 0.0, -1000.0],
        [0.0, 0.0, 1000.0],
    ] {
        let out_c = ev.value_grad(&q_bad, &mut g);
        let out_r = ref_unconstrained_lp(&model, &post, &data, &q_bad);
        assert!(
            !matches!(out_c, Outcome::Finite(_)) && !matches!(out_r, Outcome::Finite(_)),
            "beta_prop extreme point {q_bad:?} mismatch: compiled={out_c:?}, ref={out_r:?}"
        );
        assert_eq!(g, [0.0; 3]);
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn astra_pr354_r1_regressions_student_t_lognormal_and_binomial_logit() {
    let reg = ModuleRegistry::new();

    // P1.2a: Student-t extreme tail `z = 1e300, nu = 1e-20` -> exact finite logp & grad parity
    // vs `RefInterpreter` (no `z / sqrt(nu) -> +inf` overflow).
    {
        let src = r"
model st_extreme_tail(y: real) {
    nu: positive ~ flat()
    mu ~ flat()
    sigma: positive ~ flat()
    observe y ~ student_t(nu, mu, sigma)
}
";
        let model = compile_source(src, &reg, Some("st_extreme_tail")).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![1e300]);
        let data = DataEnv::new().with_real("y", 1e300);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let q = [1e-20_f64.ln(), 0.0, 1.0_f64.ln()];
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];
        let lp_c = ev
            .value_grad(&q, &mut g)
            .as_finite()
            .expect("StudentT z=1e300, nu=1e-20 must be finite");
        let lp_r = ref_unconstrained_lp(&model, &post, &data, &q)
            .as_finite()
            .expect("RefInterpreter finite");
        assert!(
            (lp_c - lp_r).abs() <= 1e-10 * lp_r.abs().max(1.0),
            "StudentT z=1e300, nu=1e-20 lp mismatch: compiled={lp_c} ref={lp_r}"
        );
        assert!(g.iter().all(|v| v.is_finite()), "non-finite grad: {g:?}");
        // Central FD check wrt `log(nu)` and `log(sigma)`.
        let h = 1e-6;
        for coord in [0_usize, 2] {
            let mut qp = q;
            let mut qm = q;
            qp[coord] += h;
            qm[coord] -= h;
            let lp_p = ref_unconstrained_lp(&model, &post, &data, &qp)
                .as_finite()
                .unwrap();
            let lp_m = ref_unconstrained_lp(&model, &post, &data, &qm)
                .as_finite()
                .unwrap();
            let fd = (lp_p - lp_m) / (2.0 * h);
            assert!(
                (g[coord] - fd).abs() <= 1e-5 * fd.abs().max(1.0),
                "StudentT extreme tail grad[{coord}] mismatch: got={} fd={fd}",
                g[coord]
            );
        }
    }

    // P1.2b: Student-t large `sigma = 1e200, nu = 1e250` (`x = 2e200, mu = 0` -> `z = 2.0`),
    // where `sigma * sqrt(nu)` would overflow to `+inf`. Must match `RefInterpreter` & FD!
    {
        let src = r"
model st_large_scale_nu(y: real) {
    nu: positive ~ flat()
    mu ~ flat()
    sigma: positive ~ flat()
    observe y ~ student_t(nu, mu, sigma)
}
";
        let model = compile_source(src, &reg, Some("st_large_scale_nu")).expect("compile");
        let bound = BoundData::new().with_reals("y", vec![2e200]);
        let data = DataEnv::new().with_real("y", 2e200);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        let q = [1e250_f64.ln(), 0.0, 1e200_f64.ln()];
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];
        let lp_c = ev
            .value_grad(&q, &mut g)
            .as_finite()
            .expect("StudentT sigma=1e200, nu=1e250 must be finite");
        let lp_r = ref_unconstrained_lp(&model, &post, &data, &q)
            .as_finite()
            .expect("RefInterpreter finite");
        assert!(
            (lp_c - lp_r).abs() <= 1e-10 * lp_r.abs().max(1.0),
            "StudentT sigma=1e200, nu=1e250 lp mismatch: compiled={lp_c} ref={lp_r}"
        );
        // At `z = 2.0`, `d(lp)/d(log sigma) = -1 + 1 (Jacobian) + z^2 = +4.0`!
        let h = 1e-6;
        let mut qp = q;
        let mut qm = q;
        qp[2] += h;
        qm[2] -= h;
        let fd_sig = (ref_unconstrained_lp(&model, &post, &data, &qp)
            .as_finite()
            .unwrap()
            - ref_unconstrained_lp(&model, &post, &data, &qm)
                .as_finite()
                .unwrap())
            / (2.0 * h);
        assert!(
            (g[2] - fd_sig).abs() <= 1e-5 * fd_sig.abs().max(1.0),
            "StudentT sigma=1e200, nu=1e250 grad[log_sigma] mismatch: got={} fd={fd_sig}",
            g[2]
        );
    }

    // P1.3: `LogNormal` dynamic outcome `y_dyn: positive` (`y = exp(u)`) and wider-support
    // `y_real: real` MUST reject at `u = -1000` (`exp(-1000) == 0.0`), `u = 1000`
    // (`exp(1000) == +inf`), and `y_real <= 0` identically to `RefInterpreter` (both single and
    // plated multi-obs QR-reduced paths).
    {
        let src = r"
model ln_dyn_single() {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    y_dyn: positive ~ log_normal(mu, sigma)
}
";
        let model = compile_source(src, &reg, Some("ln_dyn_single")).expect("compile");
        let bound = BoundData::new();
        let data = DataEnv::new();
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        assert_parity_and_fd(src, "ln_dyn_single", &bound, &data, &[vec![0.2, -0.3, 0.4]]);
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];
        for bad_u in [-1000.0_f64, 1000.0] {
            let out = ev.value_grad(&[0.2, -0.3, bad_u], &mut g);
            let out_r = ref_unconstrained_lp(&model, &post, &data, &[0.2, -0.3, bad_u]);
            if bad_u < 0.0 {
                assert!(
                    matches!(out, Outcome::OutsideSupport),
                    "ln_dyn_single at u={bad_u} must return OutsideSupport, got {out:?}"
                );
            } else {
                assert!(
                    !matches!(out, Outcome::Finite(_)) && !matches!(out_r, Outcome::Finite(_)),
                    "ln_dyn_single at u={bad_u} must reject identically to ref: compiled={out:?} ref={out_r:?}"
                );
            }
            assert!(g.iter().all(|v| v.is_finite()), "non-finite grad: {g:?}");
        }
    }
    {
        let src = r"
model ln_dyn_plated[N]() {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        y_dyn[i]: positive ~ log_normal(mu, sigma)
    }
}
";
        let model = compile_source(src, &reg, Some("ln_dyn_plated")).expect("compile");
        let bound = BoundData::new().with_dim("N", 4);
        let data = DataEnv::new().with_dim("N", 4);
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan"),
            &bound,
        )
        .expect("bind");
        assert_parity_and_fd(
            src,
            "ln_dyn_plated",
            &bound,
            &data,
            &[vec![0.2, -0.3, 0.1, -0.2, 0.4, 0.7]],
        );
        let mut ev = post.evaluator();
        let mut g = [0.0; 6];
        for bad_u in [-1000.0_f64, 1000.0] {
            let q = [0.2, -0.3, 0.1, bad_u, 0.4, 0.7];
            let out = ev.value_grad(&q, &mut g);
            let out_r = ref_unconstrained_lp(&model, &post, &data, &q);
            if bad_u < 0.0 {
                assert!(
                    matches!(out, Outcome::OutsideSupport),
                    "ln_dyn_plated at u={bad_u} must return OutsideSupport, got {out:?}"
                );
            } else {
                assert!(
                    !matches!(out, Outcome::Finite(_)) && !matches!(out_r, Outcome::Finite(_)),
                    "ln_dyn_plated at u={bad_u} must reject identically to ref: compiled={out:?} ref={out_r:?}"
                );
            }
            assert!(g.iter().all(|v| v.is_finite()), "non-finite grad: {g:?}");
        }
    }

    // P1.4: `BinomialLogit` boundary cancellation at `y = n = 2, eta = 1e308` and
    // `y = 0, n = 2, eta = -1e308` (both scalar and `N = 100` fused `ConstMatMul` GLM paths).
    {
        let src = r"
model binom_edge(y: int, trials: int) {
    eta ~ flat()
    observe y ~ binomial_logit(trials, eta)
}
";
        let model = compile_source(src, &reg, Some("binom_edge")).expect("compile");
        for (y, trials, eta) in [(2_i64, 2_i64, 1e308_f64), (0, 2, -1e308)] {
            let bound = BoundData::new()
                .with_ints("y", vec![y])
                .with_ints("trials", vec![trials]);
            let post = ReducedPosterior::bind(
                compile_plan(&model, CompileOptions::default()).expect("plan"),
                &bound,
            )
            .expect("bind");
            let mut ev = post.evaluator();
            let mut g = [1.0];
            let lp = ev
                .value_grad(&[eta], &mut g)
                .as_finite()
                .expect("BinomialLogit boundary must be finite 0.0, not NaN");
            assert_eq!(lp, 0.0, "y={y} trials={trials} eta={eta:e}");
            assert_eq!(g[0], 0.0, "grad y={y} trials={trials} eta={eta:e}");
        }
    }
    {
        let n = 100_usize;
        let x: Vec<f64> = (0..n).map(|i| 0.5 + 0.01 * (i as f64)).collect();
        let src = r"
model binom_glm_edge[N](x: real[N], trials: int[N], y: int[N]) {
    a ~ flat()
    b ~ flat()
    plate i in N {
        observe y[i] ~ binomial_logit(trials[i], a + b * x[i])
    }
}
";
        let model = compile_source(src, &reg, Some("binom_glm_edge")).expect("compile");
        for (y_val, a_val) in [(2_i64, 1e308_f64), (0, -1e308)] {
            let bound = BoundData::new()
                .with_dim("N", n)
                .with_reals("x", x.clone())
                .with_ints("trials", vec![2; n])
                .with_ints("y", vec![y_val; n]);
            let post = ReducedPosterior::bind(
                compile_plan(&model, CompileOptions::default()).expect("plan"),
                &bound,
            )
            .expect("bind");
            let mut ev = post.evaluator();
            let mut g = [1.0; 2];
            let lp = ev
                .value_grad(&[a_val, 0.0], &mut g)
                .as_finite()
                .expect("fused BinomialLogit boundary must be finite 0.0");
            assert_eq!(lp, 0.0);
            assert_eq!(g, [0.0, 0.0]);
        }
    }
}
