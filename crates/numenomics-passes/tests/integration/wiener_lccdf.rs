//! End-to-end integration tests for Lean-backed right-censored Wiener first-passage
//! survival (`wiener_lccdf`, `Numenomics/pudding#156`):
//! 1. `.num` surface syntax `wiener_lccdf(y, alpha, tau, beta, delta)` and right-censored
//!    `y ~ wiener(alpha, tau, beta, delta) | cens(lo=...)` pass `check_model` and lower to
//!    `CompiledDensity`.
//! 2. Exact `RefInterpreter == CompiledDensity` value parity (`< 1e-10`) and central
//!    finite-difference gradient parity (`< 1e-7`) across all 4 parameters
//!    `(alpha, tau, beta, delta)`, across small-time, crossover (`u = 0.25`), large-time,
//!    extreme drift (`|mu| = 100+`), and extreme starting bias (`beta = 0.01`, `0.99`).
//! 3. Exact normalization of the right-censored Wiener + lapse mixture:
//!    `int_tau^{T_max} (f_upper(t) + f_lower(t)) dt + exp(wiener_lccdf(T_max, ...)) == 1.0`
//!    to `< 1e-11` across multiple `(alpha, tau, beta, delta, T_max)` regimes, and exact
//!    mixture normalization with zero `log(0)`/`NaN` cliffs.

use numenomics_ir::quadrature;
use numenomics_ir::wiener::{Boundary, wiener_lccdf, wiener_lpdf_boundary};
use numenomics_model::{Outcome, Posterior, check_model};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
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

fn assert_parity_and_fd(
    src: &str,
    model_name: &str,
    bound: &BoundData,
    data_env: &DataEnv,
    points: &[Vec<f64>],
    val_tol: f64,
    grad_tol: f64,
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name)).expect("compile");
    check_model(&model).expect("check_model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    let mut ev = post.evaluator();

    for q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(lp_compiled) = ev.value_grad(q, &mut grad) else {
            panic!("compiled eval failed at q={q:?}");
        };
        let Outcome::Finite(lp_ref) = ref_unconstrained_lp(&model, &post, data_env, q) else {
            panic!("ref eval failed at q={q:?}");
        };
        let vtol = val_tol * (1.0 + lp_ref.abs());
        assert!(
            (lp_compiled - lp_ref).abs() < vtol,
            "value mismatch at q={q:?}: compiled={lp_compiled} ref={lp_ref} diff={}",
            (lp_compiled - lp_ref).abs()
        );

        let h = if lp_ref.abs() > 100.0 { 1e-5 } else { 1e-6 };
        let fd = fd_grad(&post, q, h);
        for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
            let gtol = grad_tol * (1.0 + f.abs()) + 1e-10 * lp_ref.abs();
            assert!(
                (g - f).abs() < gtol,
                "grad[{i}] mismatch at q={q:?}: compiled={g} fd={f} diff={}",
                (g - f).abs()
            );
        }
    }
}

#[test]
fn wiener_lccdf_kernel_and_right_censored_lapse_mixture_parity_and_gradients() {
    let src = r"
model WienerRightCensoredLapse[N_u, N_l, N_c](
    rt_u: real[N_u],
    rt_l: real[N_l],
    t_max: real[N_c]
) {
    alpha: positive ~ log_normal(0.0, 0.5)
    tau_raw: unit ~ beta(2.0, 5.0)
    tau = 0.25 * tau_raw
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 2.0)
    eps_raw: unit ~ beta(1.0, 9.0)
    eps = 0.5 * eps_raw
    p_to: unit ~ beta(2.0, 6.0)

    plate i in N_u {
        observe rt_u[i] ~ wiener(alpha, tau, beta, delta)
    }
    plate j in N_l {
        observe rt_l[j] ~ wiener(alpha, tau, 1.0 - beta, -delta)
    }
    plate k in N_c {
        potential(alpha, tau_raw, beta, delta, eps_raw, p_to) +=
            log_mix(eps, log(p_to), wiener_lccdf(t_max[k], alpha, tau, beta, delta))
    }
}
";

    let bound = BoundData::new()
        .with_dim("N_u", 2)
        .with_dim("N_l", 2)
        .with_dim("N_c", 3)
        .with_reals("rt_u", vec![0.45, 0.92])
        .with_reals("rt_l", vec![0.52, 1.10])
        // Span small-time, crossover (u ~ 0.25), and large-time censoring times
        .with_reals("t_max", vec![0.35, 0.65, 2.0]);

    let data_env = DataEnv::new()
        .with_dim("N_u", 2)
        .with_dim("N_l", 2)
        .with_dim("N_c", 3)
        .with_reals("rt_u", vec![0.45, 0.92])
        .with_reals("rt_l", vec![0.52, 1.10])
        .with_reals("t_max", vec![0.35, 0.65, 2.0]);

    let points = vec![
        vec![0.1, -0.3, 0.0, 1.2, -2.0, -1.0],
        vec![0.4, -0.8, -0.7, -2.5, -1.5, 0.4],
        vec![-0.2, 0.2, 0.9, 0.0, -2.5, -0.2],
        // Extreme drift regime (|delta * alpha| > 100) and near-boundary beta
        vec![0.7, -0.5, -3.5, 60.0, -2.0, -0.5],
        vec![0.7, -0.5, 3.5, -60.0, -2.0, -0.5],
    ];

    assert_parity_and_fd(
        src,
        "WienerRightCensoredLapse",
        &bound,
        &data_env,
        &points,
        1e-10,
        1e-7,
    );
}

#[test]
fn wiener_right_censored_modifier_parity_and_gradients() {
    let src = r"
model WienerCensMod[N](t_max: real[N]) {
    alpha: positive ~ log_normal(0.0, 0.5)
    tau_raw: unit ~ beta(2.0, 5.0)
    tau = 0.2 * tau_raw
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 2.0)

    plate i in N {
        observe t_max[i] ~ wiener(alpha, tau, beta, delta) | cens(t_max[i], _)
    }
}
";

    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("t_max", vec![0.35, 0.55, 1.8]);
    let data_env = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("t_max", vec![0.35, 0.55, 1.8]);

    let points = vec![
        vec![0.1, 0.0, 0.0, 1.5],
        vec![0.3, -0.5, -0.8, -3.0],
        vec![-0.1, 0.4, 0.8, 0.0],
    ];

    assert_parity_and_fd(
        src,
        "WienerCensMod",
        &bound,
        &data_env,
        &points,
        1e-11,
        1e-8,
    );
}

#[test]
fn wiener_censored_lapse_mixture_integrates_to_exact_one() {
    // Mirrors Lean `NumenomicsPPL.WienerSurvival.wiener_lapse_mixture_proper`:
    //   (1 - eps) * (int_tau^{T_max} (f_u + f_l) dt + S(T_max))
    // + eps * (int_tau^{T_max} (1 - p_to) / (T_max - tau) dt + p_to) == 1.0
    let regimes = [
        (1.2, 0.2, 0.5, 0.0, 0.4, 0.1, 0.25),
        (1.5, 0.1, 0.3, 2.0, 0.9, 0.05, 0.4),
        (0.9, 0.15, 0.8, -1.8, 1.5, 0.2, 0.1),
        (1.8, 0.0, 0.05, 4.0, 0.6, 0.15, 0.5),
    ];
    for (alpha, tau, beta, delta, t_max, eps, p_to) in regimes {
        let wiener_hit = quadrature::integrate_adaptive(
            |rt| {
                let fu = wiener_lpdf_boundary(rt, alpha, tau, beta, delta, Boundary::Upper).exp();
                let fl = wiener_lpdf_boundary(rt, alpha, tau, beta, delta, Boundary::Lower).exp();
                fu + fl
            },
            tau + 1e-9,
            t_max,
            1e-13,
        );
        let wiener_surv = wiener_lccdf(t_max, alpha, tau, beta, delta).exp();
        assert!(
            (wiener_hit + wiener_surv - 1.0).abs() < 1e-11,
            "pure Wiener normalization failed: hit={wiener_hit} surv={wiener_surv}"
        );

        let lapse_hit = 1.0 - p_to; // integral of 2 * ((1 - p_to) / (2 * (t_max - tau))) over (tau, t_max]
        let mix_hit = (1.0 - eps) * wiener_hit + eps * lapse_hit;
        let mix_timeout = (1.0 - eps) * wiener_surv + eps * p_to;
        assert!(
            (mix_hit + mix_timeout - 1.0).abs() < 1e-11,
            "censored + lapse mixture normalization failed: hit={mix_hit} timeout={mix_timeout}"
        );
        assert!(mix_timeout > 0.0 && mix_timeout.ln().is_finite());
    }
}

#[test]
fn wiener_right_censored_tau_zero_parity_and_gradients() {
    let src = r"
model WienerCensTauZero[N](t_max: real[N]) {
    alpha: positive ~ log_normal(0.0, 0.5)
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 2.0)

    plate i in N {
        observe t_max[i] ~ wiener(alpha, 0.0, beta, delta) | cens(t_max[i], _)
    }
}
";
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("t_max", vec![0.15, 0.55, 1.8]);
    let data_env = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("t_max", vec![0.15, 0.55, 1.8]);
    let points = vec![
        vec![0.1, 0.0, 1.5],
        vec![0.3, -0.8, -3.0],
        vec![-0.1, 0.8, 0.0],
    ];
    assert_parity_and_fd(
        src,
        "WienerCensTauZero",
        &bound,
        &data_env,
        &points,
        1e-11,
        1e-8,
    );
}

#[test]
fn wiener_truncation_is_refused_consistently() {
    let src = r"
model WienerTrunc(y: real) {
    alpha: positive ~ log_normal(0.0, 0.5)
    tau: positive ~ log_normal(-2.0, 0.3)
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 2.0)
    observe y ~ wiener(alpha, tau, beta, delta) | trunc(0.3, _)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("WienerTrunc")).expect("compile");
    check_model(&model).expect("check_model");
    // Bound ReducedPosterior (CompiledDensity / fallback) must refuse truncation on defective
    // upper-boundary wiener consistently with RefInterpreter.
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let bound = BoundData::new().with_reals("y", vec![0.6]);
    if let Ok(post) = ReducedPosterior::bind(plan, &bound) {
        let mut ev = post.evaluator();
        let mut grad = vec![0.0; 4];
        let compiled_out = ev.value_grad(&[0.2, -2.0, 0.0, 1.0], &mut grad);
        assert!(
            matches!(compiled_out, Outcome::Fault { .. }),
            "expected ReducedPosterior Fault on wiener | trunc, got {compiled_out:?}"
        );
    }
    // RefInterpreter must also refuse truncation on defective upper-boundary wiener.
    let data = DataEnv::new().with_real("y", 0.6);
    let params = ParamEnv::new()
        .with_real("alpha", 1.2)
        .with_real("tau", 0.1)
        .with_real("beta", 0.5)
        .with_real("delta", 1.0);
    let out = RefInterpreter::new(&model).eval_log_density(&data, &params);
    assert!(
        matches!(out, Outcome::Fault { .. }),
        "expected RefInterpreter Fault on wiener | trunc, got {out:?}"
    );
}

#[test]
fn wiener_lccdf_a1_zero_boundary_and_extreme_c_shift_parity_and_fd() {
    let src = r"
model WienerEdge(t_max: real) {
    alpha: positive ~ log_normal(0.0, 1.0)
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 10000.0)
    potential(alpha, beta, delta) += wiener_lccdf(t_max, alpha, 0.0, beta, delta)
}
";
    // 1. Exact `a1 == 0.0` sign-flip boundary: u = 0.125, w = 0.5, mu = 4.0
    //    (alpha = 1.0 => log(alpha) = 0.0; beta = 0.5 => logit(beta) = 0.0; delta = 4.0),
    //    plus symmetric `a0 == 0.0` boundary (mu = -4.0).
    let bound_boundary = BoundData::new().with_reals("t_max", vec![0.125]);
    let data_boundary = DataEnv::new().with_real("t_max", 0.125);
    assert_parity_and_fd(
        src,
        "WienerEdge",
        &bound_boundary,
        &data_boundary,
        &[vec![0.0, 0.0, 4.0], vec![0.0, 0.0, -4.0]],
        1e-11,
        1e-7,
    );

    // 2. Extreme small-time / large-drift c_shift underflow regime:
    //    u = 1e-4, w = 0.5, mu = +1e4 and mu = -1e4 (and straddling mu = 0.0).
    let bound_extreme = BoundData::new().with_reals("t_max", vec![1e-4]);
    let data_extreme = DataEnv::new().with_real("t_max", 1e-4);
    assert_parity_and_fd(
        src,
        "WienerEdge",
        &bound_extreme,
        &data_extreme,
        &[
            vec![0.0, 0.0, 1e4],
            vec![0.0, 0.0, -1e4],
            vec![0.0, 0.0, 0.0],
        ],
        1e-10,
        1e-6,
    );
}

#[test]
fn wiener_lccdf_binary64_cancellation_regressions() {
    // Astra R1 binary64 catastrophic-cancellation regressions at tiny u, huge |mu| where
    // `mu * (1 - w) - 0.5 * mu^2 * u - d^2 / (2u)` previously cancelled to -262144 or +524288.
    let src_ultra = r"
model WienerUltra(t_max: real) {
    alpha: positive ~ log_normal(0.0, 1.0)
    beta: unit ~ beta(2.0, 2.0)
    delta: real ~ normal(0.0, 1.0e25)
    potential(alpha, beta, delta) += wiener_lccdf(t_max, alpha, 0.0, beta, delta)
}
";
    let reg = ModuleRegistry::new();
    let ultra_model = compile_source(src_ultra, &reg, Some("WienerUltra")).expect("compile");
    check_model(&ultra_model).expect("check_model");
    for (u_val, mu_val, expect_near_neg_ln2) in [
        (1.8e-22_f64, 6.944_444_444_444_444e21_f64, false),
        (7e-23_f64, 7.142_857_142_857_143e21_f64, true),
        (3e-23_f64, 1.666_666_666_666_666_4e22_f64, true),
    ] {
        let bound_u = BoundData::new().with_reals("t_max", vec![u_val]);
        let data_u = DataEnv::new().with_real("t_max", u_val);
        let plan_u = compile_plan(&ultra_model, CompileOptions::default()).expect("plan");
        let post_u = ReducedPosterior::bind(plan_u, &bound_u).expect("bind");
        let mut ev = post_u.evaluator();
        let q = [0.0, 0.0, mu_val];
        let mut grad = [0.0; 3];
        let Outcome::Finite(lp_compiled) = ev.value_grad(&q, &mut grad) else {
            panic!("compiled eval failed at u={u_val:e}, mu={mu_val:e}");
        };
        let Outcome::Finite(lp_ref) = ref_unconstrained_lp(&ultra_model, &post_u, &data_u, &q)
        else {
            panic!("ref eval failed at u={u_val:e}, mu={mu_val:e}");
        };
        assert!(
            (lp_compiled - lp_ref).abs() < 1e-10 * (1.0 + lp_ref.abs()),
            "compiled vs ref mismatch at u={u_val:e}, mu={mu_val:e}: compiled={lp_compiled} ref={lp_ref}"
        );
        // Also verify standalone `numenomics_ir::wiener` value and exact forward-mode Dual
        // derivatives match compiled reverse-mode AD to machine precision (< 1e-10 relative).
        let ir_val = wiener_lccdf(u_val, 1.0, 0.0, 0.5, mu_val);
        assert!(ir_val.is_finite() && ir_val <= 0.0);
        if expect_near_neg_ln2 {
            assert!(
                (ir_val - (-std::f64::consts::LN_2)).abs() < 1e-4,
                "expected ir wiener_lccdf near -ln(2) at u={u_val:e}, mu={mu_val:e}, got {ir_val}"
            );
        }
        let t_c = numenomics_ir::scalar::Dual::constant(u_val);
        let d_alpha = numenomics_ir::wiener::wiener_lccdf_decision_time(
            &t_c,
            &numenomics_ir::scalar::Dual::seed(1.0, 1.0),
            &numenomics_ir::scalar::Dual::constant(0.5),
            &numenomics_ir::scalar::Dual::constant(mu_val),
        )
        .expect("dual alpha")
        .d;
        let d_beta = numenomics_ir::wiener::wiener_lccdf_decision_time(
            &t_c,
            &numenomics_ir::scalar::Dual::constant(1.0),
            &numenomics_ir::scalar::Dual::seed(0.5, 0.25),
            &numenomics_ir::scalar::Dual::constant(mu_val),
        )
        .expect("dual beta")
        .d;
        let d_delta = numenomics_ir::wiener::wiener_lccdf_decision_time(
            &t_c,
            &numenomics_ir::scalar::Dual::constant(1.0),
            &numenomics_ir::scalar::Dual::constant(0.5),
            &numenomics_ir::scalar::Dual::seed(mu_val, 1.0),
        )
        .expect("dual delta")
        .d - mu_val / 1.0e50;
        for (i, (&g, exact)) in grad.iter().zip([d_alpha, d_beta, d_delta]).enumerate() {
            let rel_err = (g - exact).abs() / (1.0 + exact.abs());
            assert!(
                rel_err < 1e-10,
                "exact Dual grad[{i}] mismatch at u={u_val:e}, mu={mu_val:e}: compiled={g} exact={exact} rel_err={rel_err}"
            );
        }

        // Coordinate-scaled central FD check (at a1 ~ 0 with u ~ 1e-23, the IEEE-754 floor of
        // any central FD stencil on `0.5 - mu*u` is `(ulp(0.5)/sqrt(2u))^(2/3) ~ 3e-4`; away
        // from the boundary at u = 1.8e-22, mu*u = 1.25, central FD matches to < 1e-6).
        let (steps, fd_tol) = if expect_near_neg_ln2 {
            ([2e-13_f64, 4e-13_f64, 2e9_f64], 2e-3_f64)
        } else {
            ([1e-6_f64, 1e-6_f64, 1e15_f64], 1e-6_f64)
        };
        let mut dummy = [0.0; 3];
        for (i, &h) in steps.iter().enumerate() {
            let mut qp = q;
            qp[i] = q[i] + h;
            let Outcome::Finite(plus) = ev.value_grad(&qp, &mut dummy) else {
                panic!("plus eval failed at u={u_val:e} coord {i}");
            };
            qp[i] = q[i] - h;
            let Outcome::Finite(minus) = ev.value_grad(&qp, &mut dummy) else {
                panic!("minus eval failed at u={u_val:e} coord {i}");
            };
            let fd = (plus - minus) / (2.0 * h);
            let rel_err = (grad[i] - fd).abs() / (1.0 + fd.abs());
            assert!(
                rel_err < fd_tol,
                "grad[{i}] FD mismatch at u={u_val:e}, mu={mu_val:e}: compiled={} fd={fd} rel_err={rel_err}",
                grad[i]
            );
        }
    }
}
