//! Integration tests for native `CompiledDensity` lowering of built-in explicit RK45
//! ODE kernels `ode_rk45_sir` and `ode_rk45_one_comp_mm`:
//! - 3-state SIR (`y0 = [S, I, R]`, `theta = [beta, gamma, N]`) with full AD gradients
//! - 1-state non-autonomous and 2-state autonomous `ode_rk45_one_comp_mm` (including non-zero `t0`
//!   and stiff-initial-transient step-size recovery)
//! - explicit 7-argument `(y0, t0, ts, theta, rtol, atol, max_steps)` vs 4-argument defaults
//! - `ModelGraph` & Pass 4 parameter dependency tracking for parameters used ONLY in `theta` or `y0`
//! - domain violation / non-finite handling (`N <= 0`, `K_m + C <= 0`) returning `OutsideSupport`
//!   with zeroed gradient.

use numenomics_model::{FaultKind, Model, Outcome, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::{BTreeMap, BTreeSet};

fn ref_unconstrained_lp(
    model: &Model,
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

fn central_fd4_compiled(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(p1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled +h eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(m1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled -h eval failed at coord {i}");
        };
        qp[i] = q[i] + 2.0 * h;
        let Outcome::Finite(p2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled +2h eval failed at coord {i}");
        };
        qp[i] = q[i] - 2.0 * h;
        let Outcome::Finite(m2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled -2h eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * h);
    }
    out
}

fn central_fd_ref(
    model: &Model,
    post: &ReducedPosterior,
    data: &DataEnv,
    q: &[f64],
    h: f64,
) -> Vec<f64> {
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = ref_unconstrained_lp(model, post, data, &qp) else {
            panic!("ref +h eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ref_unconstrained_lp(model, post, data, &qp) else {
            panic!("ref -h eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
}

/// 3-state `ode_rk45_sir` with BOTH active `y0 = [S, I, R]` and active `theta = [beta, gamma, N]`:
/// verifies density parity against `RefInterpreter`, analytic AD gradient parity against both
/// 4th-order central FD and `RefInterpreter` FD, plus rejection of invalid `(y0, theta)` arities.
#[test]
#[allow(clippy::too_many_lines)]
fn ode_rk45_sir_compiled_matches_ref_and_fd_and_rejects_bad_arities() {
    let reg = ModuleRegistry::new();
    let src = r"
model sir_full[seq Time, seq State = 3, seq Param = 3](
    t0: real,
    ts: real[Time],
    cases: int[Time],
    recovered_obs: real[Time]
) {
    y_init: positive[State] ~ log_normal(1.0, 1.0)
    theta: positive[Param] ~ log_normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
        observe recovered_obs[t] ~ normal(sol[t, 2], sigma)
    }
}
";
    let model = compile_source(src, &reg, Some("sir_full")).expect("compile sir_full");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan sir_full");
    let bound = BoundData::new()
        .with_dim("Time", 4)
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0, 3.0])
        .with_ints("cases", vec![3, 8, 22, 45])
        .with_reals("recovered_obs", vec![0.6, 2.1, 9.5, 25.0]);
    let data = DataEnv::new()
        .with_dim("Time", 4)
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0, 2.0, 3.0])
        .with_ints("cases", vec![3, 8, 22, 45])
        .with_reals("recovered_obs", vec![0.6, 2.1, 9.5, 25.0]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind sir_full");

    // q = [log(S0), log(I0), log(R0), log(beta), log(gamma), log(N), log(sigma)]
    let q = vec![
        762.0_f64.ln(),
        1.0_f64.ln(),
        0.5_f64.ln(),
        2.0_f64.ln(),
        0.5_f64.ln(),
        763.5_f64.ln(),
        0.5_f64.ln(),
    ];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(clp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("sir_full compiled finite");
    };
    let Outcome::Finite(rlp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("sir_full ref finite");
    };
    assert!(
        (clp - rlp).abs() < 1e-8 * (1.0 + rlp.abs()),
        "sir_full density mismatch: compiled={clp:.15} ref={rlp:.15} diff={:.3e}",
        (clp - rlp).abs()
    );

    let fd4 = central_fd4_compiled(&post, &q, 1e-4);
    for (i, (&ga, &gf)) in grad.iter().zip(&fd4).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "sir_full compiled FD4 coord {i}: analytic={ga:.12} fd4={gf:.12}"
        );
    }

    let ref_fd = central_fd_ref(&model, &post, &data, &q, 1e-6);
    for (i, (&ga, &gf)) in grad.iter().zip(&ref_fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-5 * (1.0 + gf.abs()),
            "sir_full ref FD coord {i}: analytic={ga:.12} ref_fd={gf:.12}"
        );
    }

    // Invalid arities: y0 len != 3 or theta len != 3 must fail cleanly at bind time.
    let bad_y0_src = r"
model sir_bad_y0[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], theta: real[Param], y: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time { observe y[t] ~ normal(sol[t, 0], sigma) }
}
";
    let m_bad = compile_source(bad_y0_src, &reg, Some("sir_bad_y0")).expect("compile");
    let p_bad = compile_plan(&m_bad, CompileOptions::default()).expect("plan");
    let b_bad = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![10.0, 1.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0, 2.0])
        .with_reals("theta", vec![2.0, 0.5, 11.0])
        .with_reals("y", vec![8.0, 6.0]);
    let err = ReducedPosterior::bind(p_bad, &b_bad).expect_err("y0 len 2 must be rejected");
    assert!(
        err.contains("y0 len 3 and theta len 3"),
        "unexpected error: {err}"
    );
}

/// Both variants of `ode_rk45_one_comp_mm`:
/// - 2-state autonomous (`y0 = [D, C]`, `theta = [k_a, K_m, V_m]`)
/// - 1-state non-autonomous (`y0 = [C]`, `theta = [k_a, K_m, V_m, D0]`) with non-zero `t0 = 0.5`
///
/// Verifies:
/// 1. Both variants match `RefInterpreter` and 4th-order central FD gradients.
/// 2. 1-state and 2-state agree on the central concentration log-density and gradients wrt
///    `(k_a, K_m, V_m, D0)` at the same `(t0, ts)`.
/// 3. Stiff-initial-transient regression (`y0 = [1, 1]`, `theta = [1, 0.1, 20]`) succeeds via
///    `AssertPosFinite`-triggered RK45 step-size reduction and matches `RefInterpreter`.
/// 4. Invalid `(y0.len(), theta.len())` arities are rejected cleanly at bind time.
#[test]
#[allow(clippy::too_many_lines)]
fn ode_rk45_one_comp_mm_1state_and_2state_match_ref_each_other_and_fd() {
    let reg = ModuleRegistry::new();

    // 2-state autonomous model where D0 = y_init[0] and theta = [k_a, K_m, V_m] are parameters.
    let src_2d = r"
model mm_2d[seq Time, seq State = 2, seq Param = 3](
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    d0: positive ~ log_normal(3.0, 1.0)
    c0: positive ~ log_normal(-1.0, 1.0)
    theta: positive[Param] ~ log_normal(0.5, 1.0)
    sigma: positive ~ exponential(1.0)
    y_init = vec_like(zeros(State), d0, c0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 1]), sigma)
    }
}
";
    // 1-state non-autonomous model with the exact same parameters (d0, c0, theta = [k_a, K_m, V_m, d0], sigma).
    let src_1d = r"
model mm_1d[seq Time, seq State = 1, seq Param = 3, seq Param4 = 4](
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    d0: positive ~ log_normal(3.0, 1.0)
    c0: positive ~ log_normal(-1.0, 1.0)
    theta: positive[Param] ~ log_normal(0.5, 1.0)
    sigma: positive ~ exponential(1.0)
    y_init = vec_like(zeros(State), c0)
    theta4 = vec_like(zeros(Param4), theta[0], theta[1], theta[2], d0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta4)
    plate t in Time {
        observe obs[t] ~ log_normal(log(sol[t, 0]), sigma)
    }
}
";
    // Non-zero t0 = 0.5 specifically exercises `exp(-k_a * (t - t0))` in the 1-state variant.
    let bound = BoundData::new()
        .with_dim("Time", 4)
        .with_reals("t0", vec![0.5])
        .with_reals("ts", vec![1.0, 1.5, 2.5, 4.5])
        .with_reals("obs", vec![11.0, 16.5, 19.0, 15.5]);
    let data = DataEnv::new()
        .with_dim("Time", 4)
        .with_real("t0", 0.5)
        .with_reals("ts", vec![1.0, 1.5, 2.5, 4.5])
        .with_reals("obs", vec![11.0, 16.5, 19.0, 15.5]);

    let m2 = compile_source(src_2d, &reg, Some("mm_2d")).expect("compile mm_2d");
    let p2 = ReducedPosterior::bind(
        compile_plan(&m2, CompileOptions::default()).expect("plan mm_2d"),
        &bound,
    )
    .expect("bind mm_2d");

    let m1 = compile_source(src_1d, &reg, Some("mm_1d")).expect("compile mm_1d");
    let p1 = ReducedPosterior::bind(
        compile_plan(&m1, CompileOptions::default()).expect("plan mm_1d"),
        &bound,
    )
    .expect("bind mm_1d");

    // q = [log(d0), log(c0), log(k_a), log(K_m), log(V_m), log(sigma)]
    let q = vec![
        30.0_f64.ln(),
        0.5_f64.ln(),
        1.2_f64.ln(),
        5.0_f64.ln(),
        2.5_f64.ln(),
        0.25_f64.ln(),
    ];
    let mut g2 = vec![0.0; q.len()];
    let mut g1 = vec![0.0; q.len()];
    let Outcome::Finite(lp2) = p2.evaluator().value_grad(&q, &mut g2) else {
        panic!("mm_2d finite");
    };
    let Outcome::Finite(lp1) = p1.evaluator().value_grad(&q, &mut g1) else {
        panic!("mm_1d finite");
    };
    let Outcome::Finite(ref2) = ref_unconstrained_lp(&m2, &p2, &data, &q) else {
        panic!("mm_2d ref finite");
    };
    let Outcome::Finite(ref1) = ref_unconstrained_lp(&m1, &p1, &data, &q) else {
        panic!("mm_1d ref finite");
    };

    assert!(
        (lp2 - ref2).abs() < 1e-8 * (1.0 + ref2.abs()),
        "mm_2d compiled vs ref: {lp2:.15} vs {ref2:.15}"
    );
    assert!(
        (lp1 - ref1).abs() < 1e-8 * (1.0 + ref1.abs()),
        "mm_1d compiled vs ref: {lp1:.15} vs {ref1:.15}"
    );
    assert!(
        (lp1 - lp2).abs() < 1e-8 * (1.0 + lp2.abs()),
        "mm_1d vs mm_2d compiled: {lp1:.15} vs {lp2:.15}"
    );

    let fd2 = central_fd4_compiled(&p2, &q, 1e-4);
    let fd1 = central_fd4_compiled(&p1, &q, 1e-4);
    for i in 0..q.len() {
        assert!(
            (g2[i] - fd2[i]).abs() < 1e-7 * (1.0 + fd2[i].abs()),
            "mm_2d FD4 coord {i}: analytic={:.12} fd4={:.12}",
            g2[i],
            fd2[i]
        );
        assert!(
            (g1[i] - fd1[i]).abs() < 1e-7 * (1.0 + fd1[i].abs()),
            "mm_1d FD4 coord {i}: analytic={:.12} fd4={:.12}",
            g1[i],
            fd1[i]
        );
        assert!(
            (g1[i] - g2[i]).abs() < 1e-6 * (1.0 + g2[i].abs()),
            "mm_1d vs mm_2d grad coord {i}: 1d={:.12} 2d={:.12}",
            g1[i],
            g2[i]
        );
    }

    // Stiff-initial-transient 2D regression (`y0 = [1, 1]`, `theta = [1, 0.1, 20]`):
    // fixed initial h0 = 0.1 overshoots `K_m + C <= 0` on an intermediate RK45 stage;
    // `AssertPosFinite` must cause step-size reduction and converge cleanly.
    let stiff_src = r"
model mm_stiff[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    obs: real[Time]
) {
    theta: positive[Param] ~ log_normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time {
        observe obs[t] ~ normal(sol[t, 1], sigma)
    }
}
";
    let m_stiff = compile_source(stiff_src, &reg, Some("mm_stiff")).expect("compile mm_stiff");
    let b_stiff = BoundData::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![1.0, 1.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("obs", vec![0.05, 0.02, 0.01]);
    let d_stiff = DataEnv::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![1.0, 1.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("obs", vec![0.05, 0.02, 0.01]);
    let p_stiff = ReducedPosterior::bind(
        compile_plan(&m_stiff, CompileOptions::default()).expect("plan mm_stiff"),
        &b_stiff,
    )
    .expect("bind mm_stiff");
    let q_stiff = vec![1.0_f64.ln(), 0.1_f64.ln(), 20.0_f64.ln(), 0.2_f64.ln()];
    let mut g_stiff = vec![0.0; q_stiff.len()];
    let Outcome::Finite(lp_stiff) = p_stiff.evaluator().value_grad(&q_stiff, &mut g_stiff) else {
        panic!("mm_stiff must recover via step-size reduction");
    };
    let Outcome::Finite(ref_stiff) = ref_unconstrained_lp(&m_stiff, &p_stiff, &d_stiff, &q_stiff)
    else {
        panic!("mm_stiff ref finite");
    };
    assert!(
        (lp_stiff - ref_stiff).abs() < 1e-7 * (1.0 + ref_stiff.abs()),
        "mm_stiff compiled vs ref: {lp_stiff:.15} vs {ref_stiff:.15}"
    );
    let fd_stiff = central_fd4_compiled(&p_stiff, &q_stiff, 1e-4);
    for (i, (&ga, &gf)) in g_stiff.iter().zip(&fd_stiff).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
            "mm_stiff FD4 coord {i}: analytic={ga:.12} fd4={gf:.12}"
        );
    }

    // Invalid arity: (y0 len 2, theta len 4) must be rejected cleanly at bind time.
    let bad_mm_src = r"
model mm_bad[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State], t0: real, ts: real[Time], theta: real[Param], y: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time { observe y[t] ~ normal(sol[t, 0], sigma) }
}
";
    let m_bad = compile_source(bad_mm_src, &reg, Some("mm_bad")).expect("compile");
    let p_bad = compile_plan(&m_bad, CompileOptions::default()).expect("plan");
    let b_bad = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![10.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0, 2.0])
        .with_reals("theta", vec![1.0, 2.0, 3.0, 4.0])
        .with_reals("y", vec![1.0, 2.0]);
    let err = ReducedPosterior::bind(p_bad, &b_bad).expect_err("(2, 4) arity must be rejected");
    assert!(
        err.contains("(y0 len 2, theta len 3) or (y0 len 1, theta len 4)"),
        "unexpected error: {err}"
    );
}

/// Explicit 7-argument `(y0, t0, ts, theta, rtol, atol, max_steps)` vs 4-argument defaults
/// for BOTH `ode_rk45_sir` and `ode_rk45_one_comp_mm`:
/// - 4-arg matches 7-arg with canonical defaults `(1e-10, 1e-12, 100000)` bit-for-bit
/// - tight 7-arg tolerances `(1e-12, 1e-13, 200000)` match `RefInterpreter` to `< 1e-10`
/// - tiny `max_steps = 1` produces `OutsideSupport` with zeroed grad (and `BudgetExceeded` in Ref)
/// - invalid tolerance arguments are rejected at compile / bind time.
#[test]
#[allow(clippy::too_many_lines)]
fn builtin_ode_rk45_7arg_tolerances_vs_4arg_defaults_and_validation() {
    let reg = ModuleRegistry::new();

    // --- SIR 4-arg vs 7-arg ---
    let sir_tpl = |call: &str| {
        format!(
            r"
model sir_tol[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], cases: int[Time]
) {{
    theta: positive[Param] ~ log_normal(0.0, 1.0)
    sol = {call}
    plate t in Time {{ observe cases[t] ~ poisson(sol[t, 1]) }}
}}
"
        )
    };
    let sir_bound = BoundData::new()
        .with_dim("Time", 4)
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
        .with_ints("cases", vec![3, 8, 20, 45]);
    let sir_data = DataEnv::new()
        .with_dim("Time", 4)
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![1.0, 2.0, 3.0, 4.0])
        .with_ints("cases", vec![3, 8, 20, 45]);
    let q_sir = vec![2.0_f64.ln(), 0.5_f64.ln(), 763.0_f64.ln()];

    let sir_mod4 = compile_source(
        &sir_tpl("ode_rk45_sir(y_init, t0, ts, theta)"),
        &reg,
        Some("sir_tol"),
    )
    .expect("sir 4-arg");
    let sir_post4 = ReducedPosterior::bind(
        compile_plan(&sir_mod4, CompileOptions::default()).expect("plan sir 4-arg"),
        &sir_bound,
    )
    .expect("bind sir 4-arg");
    let sir_mod_def = compile_source(
        &sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-10, 1e-12, 100000)"),
        &reg,
        Some("sir_tol"),
    )
    .expect("sir 7-arg default");
    let sir_post_def = ReducedPosterior::bind(
        compile_plan(&sir_mod_def, CompileOptions::default()).expect("plan sir default"),
        &sir_bound,
    )
    .expect("bind sir default");
    let mut sir_grad4 = vec![0.0; 3];
    let mut sir_grad_def = vec![0.0; 3];
    let Outcome::Finite(sir_lp4) = sir_post4.evaluator().value_grad(&q_sir, &mut sir_grad4) else {
        panic!("sir 4-arg finite");
    };
    let Outcome::Finite(sir_lp_def) = sir_post_def
        .evaluator()
        .value_grad(&q_sir, &mut sir_grad_def)
    else {
        panic!("sir 7-arg default finite");
    };
    assert_eq!(
        sir_lp4, sir_lp_def,
        "SIR 4-arg vs 7-arg default value mismatch"
    );
    assert_eq!(
        sir_grad4, sir_grad_def,
        "SIR 4-arg vs 7-arg default grad mismatch"
    );

    // Tight 7-arg tolerances match RefInterpreter to < 1e-10.
    let sir_mod_tight = compile_source(
        &sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-12, 1e-13, 200000)"),
        &reg,
        Some("sir_tol"),
    )
    .expect("sir 7-arg tight");
    let sir_post_tight = ReducedPosterior::bind(
        compile_plan(&sir_mod_tight, CompileOptions::default()).expect("plan sir tight"),
        &sir_bound,
    )
    .expect("bind sir tight");
    let mut sir_grad_tight = vec![0.0; 3];
    let Outcome::Finite(sir_lp_tight) = sir_post_tight
        .evaluator()
        .value_grad(&q_sir, &mut sir_grad_tight)
    else {
        panic!("sir 7-arg tight finite");
    };
    let Outcome::Finite(sir_ref_tight) =
        ref_unconstrained_lp(&sir_mod_tight, &sir_post_tight, &sir_data, &q_sir)
    else {
        panic!("sir 7-arg tight ref finite");
    };
    assert!(
        (sir_lp_tight - sir_ref_tight).abs() < 1e-10 * (1.0 + sir_ref_tight.abs()),
        "SIR 7-arg tight compiled={sir_lp_tight:.15} vs ref={sir_ref_tight:.15}"
    );

    // Step-budget exhaustion (max_steps = 1) returns OutsideSupport with zeroed grad.
    let sir_mod_budget = compile_source(
        &sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-10, 1e-12, 1)"),
        &reg,
        Some("sir_tol"),
    )
    .expect("sir max_steps=1");
    let sir_post_budget = ReducedPosterior::bind(
        compile_plan(&sir_mod_budget, CompileOptions::default()).expect("plan sir budget"),
        &sir_bound,
    )
    .expect("bind sir budget");
    let mut sir_grad_budget = vec![99.0; 3];
    assert_eq!(
        sir_post_budget
            .evaluator()
            .value_grad(&q_sir, &mut sir_grad_budget),
        Outcome::OutsideSupport
    );
    assert_eq!(sir_grad_budget, vec![0.0; 3]);
    assert!(matches!(
        ref_unconstrained_lp(&sir_mod_budget, &sir_post_budget, &sir_data, &q_sir),
        Outcome::Fault {
            kind: FaultKind::BudgetExceeded,
            ..
        }
    ));

    // --- one_comp_mm 4-arg vs 7-arg ---
    let mm_tpl = |call: &str| {
        format!(
            r"
model mm_tol[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], obs: real[Time]
) {{
    theta: positive[Param] ~ log_normal(0.5, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = {call}
    plate t in Time {{ observe obs[t] ~ log_normal(log(sol[t, 1]), sigma) }}
}}
"
        )
    };
    let mm_bound = BoundData::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![30.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("obs", vec![10.0, 15.0, 18.0]);
    let mm_data = DataEnv::new()
        .with_dim("Time", 3)
        .with_reals("y_init", vec![30.0, 0.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("obs", vec![10.0, 15.0, 18.0]);
    let q_mm = vec![1.2_f64.ln(), 5.0_f64.ln(), 2.5_f64.ln(), 0.25_f64.ln()];

    let mm_mod4 = compile_source(
        &mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta)"),
        &reg,
        Some("mm_tol"),
    )
    .expect("mm 4-arg");
    let mm_post4 = ReducedPosterior::bind(
        compile_plan(&mm_mod4, CompileOptions::default()).expect("plan mm 4-arg"),
        &mm_bound,
    )
    .expect("bind mm 4-arg");
    let mm_mod_def = compile_source(
        &mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-10, 1e-12, 100000)"),
        &reg,
        Some("mm_tol"),
    )
    .expect("mm 7-arg default");
    let mm_post_def = ReducedPosterior::bind(
        compile_plan(&mm_mod_def, CompileOptions::default()).expect("plan mm default"),
        &mm_bound,
    )
    .expect("bind mm default");
    let mut mm_grad4 = vec![0.0; 4];
    let mut mm_grad_def = vec![0.0; 4];
    let Outcome::Finite(mm_lp4) = mm_post4.evaluator().value_grad(&q_mm, &mut mm_grad4) else {
        panic!("mm 4-arg finite");
    };
    let Outcome::Finite(mm_lp_def) = mm_post_def.evaluator().value_grad(&q_mm, &mut mm_grad_def)
    else {
        panic!("mm 7-arg default finite");
    };
    assert_eq!(
        mm_lp4, mm_lp_def,
        "MM 4-arg vs 7-arg default value mismatch"
    );
    assert_eq!(
        mm_grad4, mm_grad_def,
        "MM 4-arg vs 7-arg default grad mismatch"
    );

    let mm_mod_tight = compile_source(
        &mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-12, 1e-13, 200000)"),
        &reg,
        Some("mm_tol"),
    )
    .expect("mm 7-arg tight");
    let mm_post_tight = ReducedPosterior::bind(
        compile_plan(&mm_mod_tight, CompileOptions::default()).expect("plan mm tight"),
        &mm_bound,
    )
    .expect("bind mm tight");
    let mut mm_grad_tight = vec![0.0; 4];
    let Outcome::Finite(mm_lp_tight) = mm_post_tight
        .evaluator()
        .value_grad(&q_mm, &mut mm_grad_tight)
    else {
        panic!("mm 7-arg tight finite");
    };
    let Outcome::Finite(mm_ref_tight) =
        ref_unconstrained_lp(&mm_mod_tight, &mm_post_tight, &mm_data, &q_mm)
    else {
        panic!("mm 7-arg tight ref finite");
    };
    assert!(
        (mm_lp_tight - mm_ref_tight).abs() < 1e-10 * (1.0 + mm_ref_tight.abs()),
        "MM 7-arg tight compiled={mm_lp_tight:.15} vs ref={mm_ref_tight:.15}"
    );

    // Invalid tolerance arguments rejected cleanly at compile time for both kernels.
    for bad in [
        sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 0.0, 1e-12, 1000)"),
        sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-10, -1e-12, 1000)"),
        sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-10, 1e-12, 0)"),
        sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, 1e-10, 1e-12, 1.5)"),
        sir_tpl("ode_rk45_sir(y_init, t0, ts, theta, theta[0], 1e-12, 1000)"),
        mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, -1e-6, 1e-12, 1000)"),
        mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-10, 0.0, 1000)"),
        mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-10, 1e-12, -2)"),
        mm_tpl("ode_rk45_one_comp_mm(y_init, t0, ts, theta, 1e-10, theta[0], 1000)"),
    ] {
        assert!(
            compile_source(&bad, &reg, None).is_err(),
            "expected compile rejection for invalid tolerances"
        );
    }
}

/// Parameter dependency tracking in `ModelGraph` and Pass 4:
/// - Case 1: parameter `alpha[j]` used ONLY in `theta` of `ode_rk45_sir` (plus a direct
///   conjugate Gaussian observation) must NOT be eliminated by Pass 4 or `ModelGraph` Schur,
///   and the ODE likelihood factors must carry all `alpha` slots.
/// - Case 2: parameter `init_lat[j]` used ONLY in `y0` of `ode_rk45_one_comp_mm` (with
///   `mu = sol + offset_data` and a direct conjugate observation) must NOT be eliminated by
///   Pass 4 or `ModelGraph` Schur, and the ODE likelihood factors must carry all `init_lat` slots.
#[test]
#[allow(clippy::too_many_lines)]
fn builtin_ode_rk45_model_graph_tracks_theta_only_and_y0_only_parameters() {
    let reg = ModuleRegistry::new();

    // Case 1: `alpha` enters `ode_rk45_sir` ONLY via `theta` (and also has a conjugate normal obs).
    let src_theta_only = r"
model mg_sir_theta[G, N, seq Time, seq State = 3, seq Param = 3](
    g: index[G][N],
    y_dir: real[N],
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_ode: real[Time]
) {
    mu ~ normal(0.0, 2.0)
    plate j in G {
        alpha[j] ~ normal(mu, 1.0)
    }
    plate i in N {
        observe y_dir[i] ~ normal(alpha[g[i]], 1.0)
    }
    theta = vec_like(zeros(Param), exp(sum(alpha)), 0.5, 763.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate k in Time {
        observe y_ode[k] ~ normal(sol[k, 1], 1.0)
    }
}
";
    let model_th = compile_source(src_theta_only, &reg, Some("mg_sir_theta")).expect("compile");
    let plan_th = compile_plan(&model_th, CompileOptions::default()).expect("plan");
    assert!(
        plan_th.eliminations.is_empty() && plan_th.multi_obs_eliminations.is_empty(),
        "Pass 4 must not eliminate `alpha` used in ode_rk45_sir `theta`"
    );
    let b_th = BoundData::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_dim("Time", 3)
        .with_ints("g", vec![0, 0, 1, 1])
        .with_reals("y_dir", vec![0.1, -0.2, 0.3, 0.2])
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("y_ode", vec![2.0, 4.0, 10.0]);
    let post_th = ReducedPosterior::bind(plan_th, &b_th).expect("bind mg_sir_theta");
    let graph_th = post_th
        .build_model_graph(&b_th, "num")
        .expect("build_model_graph mg_sir_theta");

    let alpha_block = graph_th
        .graph
        .blocks()
        .iter()
        .find(|b| b.name == "alpha")
        .expect("block `alpha` in ModelGraph");
    let alpha_slots: BTreeSet<usize> = alpha_block.slots().collect();
    assert_eq!(alpha_slots.len(), 2);
    assert!(
        graph_th
            .schur_blocks
            .iter()
            .all(|sb| sb.elim_coords.iter().all(|c| !alpha_slots.contains(c))),
        "ModelGraph Schur must not eliminate `alpha` used in ode_rk45_sir `theta`: {:?}",
        graph_th.schur_blocks
    );
    let ode_factors_th: Vec<_> = graph_th
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(f.kind, numenomics_ir::graph::FactorKind::OpaqueLeaf(_))
                && alpha_slots.iter().all(|s| f.slots.contains(s))
        })
        .collect();
    assert_eq!(
        ode_factors_th.len(),
        3,
        "expected 3 OpaqueLeaf factors depending on all `alpha` slots, got {}",
        ode_factors_th.len()
    );

    // Case 2: `init_lat` enters `ode_rk45_one_comp_mm` ONLY via `y0` (plus `mu = sol + offset_data`
    // and a conjugate observation).
    let src_y0_only = r"
model mg_mm_y0[G, N, seq Time, seq State = 2, seq Param = 3](
    g: index[G][N],
    y_dir: real[N],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    offset_data: real[Time, State],
    y_ode: real[Time, State]
) {
    mu ~ normal(0.0, 2.0)
    plate j in G {
        init_lat[j] ~ normal(mu, 1.0)
    }
    plate i in N {
        observe y_dir[i] ~ normal(init_lat[g[i]], 1.0)
    }
    y_init = vec_like(zeros(State), exp(sum(init_lat)) + 10.0, 0.5)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    pred = sol + offset_data
    plate k in Time {
        plate s in State {
            observe y_ode[k, s] ~ normal(pred[k, s], 1.0)
        }
    }
}
";
    let model_y0 = compile_source(src_y0_only, &reg, Some("mg_mm_y0")).expect("compile");
    let plan_y0 = compile_plan(&model_y0, CompileOptions::default()).expect("plan");
    assert!(
        plan_y0.eliminations.is_empty() && plan_y0.multi_obs_eliminations.is_empty(),
        "Pass 4 must not eliminate `init_lat` used in ode_rk45_one_comp_mm `y0`"
    );
    let b_y0 = BoundData::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_dim("Time", 2)
        .with_ints("g", vec![0, 0, 1, 1])
        .with_reals("y_dir", vec![0.2, -0.1, 0.4, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.5])
        .with_reals("theta", vec![1.2, 5.0, 2.5])
        .with_reals("offset_data", vec![0.1, 0.2, 0.3, 0.4])
        .with_reals("y_ode", vec![8.0, 4.0, 4.0, 6.0]);
    let post_y0 = ReducedPosterior::bind(plan_y0, &b_y0).expect("bind mg_mm_y0");
    let graph_y0 = post_y0
        .build_model_graph(&b_y0, "num")
        .expect("build_model_graph mg_mm_y0");

    let y0_block = graph_y0
        .graph
        .blocks()
        .iter()
        .find(|b| b.name == "init_lat")
        .expect("block `init_lat` in ModelGraph");
    let y0_slots: BTreeSet<usize> = y0_block.slots().collect();
    assert_eq!(y0_slots.len(), 2);
    assert!(
        graph_y0
            .schur_blocks
            .iter()
            .all(|sb| sb.elim_coords.iter().all(|c| !y0_slots.contains(c))),
        "ModelGraph Schur must not eliminate `init_lat` used in ode_rk45_one_comp_mm `y0`: {:?}",
        graph_y0.schur_blocks
    );
    let ode_factors_y0: Vec<_> = graph_y0
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(f.kind, numenomics_ir::graph::FactorKind::OpaqueLeaf(_))
                && y0_slots.iter().all(|s| f.slots.contains(s))
        })
        .collect();
    assert_eq!(
        ode_factors_y0.len(),
        4,
        "expected 4 OpaqueLeaf factors (Time=2 x State=2) depending on all `init_lat` slots, got {}",
        ode_factors_y0.len()
    );

    // Case 3: parameter `beta_only` has ONLY its prior and enters ONLY `theta` of `ode_rk45_sir`
    // (no direct observation at all). Must NOT be eliminated and must appear in ODE OpaqueLeaf slots.
    let src_prior_ode_only = r"
model mg_sir_prior_only[G, seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    offset_data: real[Time],
    y_ode: real[Time]
) {
    plate j in G {
        beta_only[j] ~ normal(0.0, 2.0)
    }
    theta = vec_like(zeros(Param), exp(sum(beta_only)), 0.5, 763.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate k in Time {
        observe y_ode[k] ~ normal(sol[k, 1] + offset_data[k], 1.0)
    }
}
";
    let model_po =
        compile_source(src_prior_ode_only, &reg, Some("mg_sir_prior_only")).expect("compile");
    let plan_po = compile_plan(&model_po, CompileOptions::default()).expect("plan");
    assert!(plan_po.eliminations.is_empty() && plan_po.multi_obs_eliminations.is_empty());
    let b_po = BoundData::new()
        .with_dim("G", 2)
        .with_dim("Time", 3)
        .with_reals("y_init", vec![762.0, 1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("offset_data", vec![0.1, 0.2, 0.3])
        .with_reals("y_ode", vec![2.0, 4.0, 10.0]);
    let post_po = ReducedPosterior::bind(plan_po, &b_po).expect("bind mg_sir_prior_only");
    let graph_po = post_po
        .build_model_graph(&b_po, "num")
        .expect("build_model_graph mg_sir_prior_only");
    let po_block = graph_po
        .graph
        .blocks()
        .iter()
        .find(|b| b.name == "beta_only")
        .expect("block `beta_only` in ModelGraph");
    let po_slots: BTreeSet<usize> = po_block.slots().collect();
    assert_eq!(po_slots.len(), 2);
    assert!(
        graph_po
            .schur_blocks
            .iter()
            .all(|sb| sb.elim_coords.iter().all(|c| !po_slots.contains(c))),
        "ModelGraph Schur must not eliminate `beta_only`"
    );
    let po_ode_factors: Vec<_> = graph_po
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(f.kind, numenomics_ir::graph::FactorKind::OpaqueLeaf(_))
                && po_slots.iter().all(|s| f.slots.contains(s))
        })
        .collect();
    assert_eq!(po_ode_factors.len(), 3);
}

/// Domain error / non-finite handling:
/// - `ode_rk45_sir` with `N <= 0` (`N = 0.0` and `N = -5.0`)
/// - `ode_rk45_one_comp_mm` 2-state with `K_m + C <= 0` (`K_m + C = 0.0` and `K_m + C = -1.0`)
/// - `ode_rk45_one_comp_mm` 1-state with `K_m + C <= 0` (`K_m + C = 0.0` and `K_m + C = -1.0`)
///
/// Every violation must return `Outcome::OutsideSupport` with zeroed gradient in `CompiledDensity`,
/// matching `Outcome::Fault { kind: FaultKind::DomainError }` in `RefInterpreter`, while valid
/// interior points on the exact same compiled evaluator return `Outcome::Finite`.
#[test]
#[allow(clippy::too_many_lines)]
fn builtin_ode_rk45_domain_violations_return_outside_support_with_zero_grad() {
    let reg = ModuleRegistry::new();

    // 1. SIR with unconstrained population N parameter
    let sir_dom_src = r"
model sir_dom[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], obs: real[Time]
) {
    theta: real[Param] ~ normal(1.0, 5.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time { observe obs[t] ~ normal(sol[t, 1], 1.0) }
}
";
    let m_sir = compile_source(sir_dom_src, &reg, Some("sir_dom")).expect("compile sir_dom");
    let b_sir = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![90.0, 10.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![15.0, 20.0]);
    let d_sir = DataEnv::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![90.0, 10.0, 0.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![15.0, 20.0]);
    let p_sir = ReducedPosterior::bind(
        compile_plan(&m_sir, CompileOptions::default()).expect("plan sir_dom"),
        &b_sir,
    )
    .expect("bind sir_dom");

    for bad_n in [0.0, -5.0] {
        let q = [1.5, 0.4, bad_n];
        let mut grad = [42.0; 3];
        assert_eq!(
            p_sir.evaluator().value_grad(&q, &mut grad),
            Outcome::OutsideSupport,
            "SIR N={bad_n} must return OutsideSupport"
        );
        assert_eq!(grad, [0.0; 3], "SIR N={bad_n} must zero gradient");
        assert!(matches!(
            ref_unconstrained_lp(&m_sir, &p_sir, &d_sir, &q),
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            }
        ));
    }
    let mut g_ok = [0.0; 3];
    assert!(matches!(
        p_sir.evaluator().value_grad(&[1.5, 0.4, 100.0], &mut g_ok),
        Outcome::Finite(v) if v.is_finite()
    ));

    // 2. one_comp_mm 2-state with unconstrained K_m parameter
    let mm2_dom_src = r"
model mm2_dom[seq Time, seq State = 2, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], obs: real[Time]
) {
    theta: real[Param] ~ normal(2.0, 5.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time { observe obs[t] ~ normal(sol[t, 1], 1.0) }
}
";
    let m_mm2 = compile_source(mm2_dom_src, &reg, Some("mm2_dom")).expect("compile mm2_dom");
    let b_mm2 = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![10.0, 1.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![3.0, 4.0]);
    let d_mm2 = DataEnv::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![10.0, 1.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![3.0, 4.0]);
    let p_mm2 = ReducedPosterior::bind(
        compile_plan(&m_mm2, CompileOptions::default()).expect("plan mm2_dom"),
        &b_mm2,
    )
    .expect("bind mm2_dom");

    // C0 = 1.0, so K_m = -1.0 -> K_m + C0 = 0.0, K_m = -2.0 -> K_m + C0 = -1.0.
    for bad_km in [-1.0, -2.0] {
        let q = [1.2, bad_km, 2.5];
        let mut grad = [42.0; 3];
        assert_eq!(
            p_mm2.evaluator().value_grad(&q, &mut grad),
            Outcome::OutsideSupport,
            "2-state MM K_m={bad_km} (K_m + C0 <= 0) must return OutsideSupport"
        );
        assert_eq!(grad, [0.0; 3]);
        assert!(matches!(
            ref_unconstrained_lp(&m_mm2, &p_mm2, &d_mm2, &q),
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            }
        ));
    }
    let mut g_mm2_ok = [0.0; 3];
    assert!(matches!(
        p_mm2.evaluator().value_grad(&[1.2, 5.0, 2.5], &mut g_mm2_ok),
        Outcome::Finite(v) if v.is_finite()
    ));

    // 3. one_comp_mm 1-state with unconstrained K_m parameter
    let mm1_dom_src = r"
model mm1_dom[seq Time, seq State = 1, seq Param = 4](
    y_init: real[State], t0: real, ts: real[Time], obs: real[Time]
) {
    theta: real[Param] ~ normal(2.0, 5.0)
    sol = ode_rk45_one_comp_mm(y_init, t0, ts, theta)
    plate t in Time { observe obs[t] ~ normal(sol[t, 0], 1.0) }
}
";
    let m_mm1 = compile_source(mm1_dom_src, &reg, Some("mm1_dom")).expect("compile mm1_dom");
    let b_mm1 = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![1.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![3.0, 4.0]);
    let d_mm1 = DataEnv::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![1.0])
        .with_real("t0", 0.0)
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("obs", vec![3.0, 4.0]);
    let p_mm1 = ReducedPosterior::bind(
        compile_plan(&m_mm1, CompileOptions::default()).expect("plan mm1_dom"),
        &b_mm1,
    )
    .expect("bind mm1_dom");

    for bad_km in [-1.0, -2.5] {
        let q = [1.2, bad_km, 2.5, 10.0];
        let mut grad = [42.0; 4];
        assert_eq!(
            p_mm1.evaluator().value_grad(&q, &mut grad),
            Outcome::OutsideSupport,
            "1-state MM K_m={bad_km} (K_m + C0 <= 0) must return OutsideSupport"
        );
        assert_eq!(grad, [0.0; 4]);
        assert!(matches!(
            ref_unconstrained_lp(&m_mm1, &p_mm1, &d_mm1, &q),
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            }
        ));
    }
    let mut g_mm1_ok = [0.0; 4];
    assert!(matches!(
        p_mm1
            .evaluator()
            .value_grad(&[1.2, 5.0, 2.5, 10.0], &mut g_mm1_ok),
        Outcome::Finite(v) if v.is_finite()
    ));

    // 4. Data-constant domain violation (`active = [false, false]` value-only path) also returns
    //    `Outcome::OutsideSupport` cleanly (e.g., SIR with data `N = 0.0`).
    let sir_data_dom_src = r"
model sir_data_dom[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State], t0: real, ts: real[Time], theta: real[Param], obs: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time { observe obs[t] ~ normal(sol[t, 1], sigma) }
}
";
    let m_sd = compile_source(sir_data_dom_src, &reg, Some("sir_data_dom")).expect("compile");
    let b_sd = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![90.0, 10.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("theta", vec![1.5, 0.4, 0.0])
        .with_reals("obs", vec![15.0, 20.0]);
    let p_sd = ReducedPosterior::bind(
        compile_plan(&m_sd, CompileOptions::default()).expect("plan"),
        &b_sd,
    )
    .expect("bind");
    let mut g_sd = [7.0];
    assert_eq!(
        p_sd.evaluator().value_grad(&[0.0], &mut g_sd),
        Outcome::OutsideSupport
    );
    assert_eq!(g_sd, [0.0]);

    // 5. Value-only path (`eval_value` -> `GRAD = false`) preserves exact bit-for-bit target
    //    density identity with `eval_value_grad` (`GRAD = true`) AND exact `OutsideSupport`
    //    domain-violation parity across SIR and 1D/2D Michaelis-Menten.
    let mut scratch = numenomics_passes::ReducedScratch::default();
    for bad_n in [0.0, -5.0] {
        assert_eq!(
            p_sir.eval_value(&[1.5, 0.4, bad_n], &mut scratch),
            Outcome::OutsideSupport,
            "SIR value-only N={bad_n} must return OutsideSupport"
        );
    }
    let mut g_sir_val = [0.0; 3];
    let Outcome::Finite(lp_sir_g) =
        p_sir.eval_value_grad(&[1.5, 0.4, 100.0], &mut g_sir_val, &mut scratch)
    else {
        panic!("SIR interior value_grad finite");
    };
    let Outcome::Finite(lp_sir_v) = p_sir.eval_value(&[1.5, 0.4, 100.0], &mut scratch) else {
        panic!("SIR interior value-only finite");
    };
    assert_eq!(
        lp_sir_v.to_bits(),
        lp_sir_g.to_bits(),
        "SIR value-only vs value_grad must be bit-identical: {lp_sir_v:.15} vs {lp_sir_g:.15}"
    );

    for bad_km in [-1.0, -2.5] {
        assert_eq!(
            p_mm2.eval_value(&[1.2, bad_km, 2.5], &mut scratch),
            Outcome::OutsideSupport,
            "2-state MM value-only K_m={bad_km} must return OutsideSupport"
        );
        assert_eq!(
            p_mm1.eval_value(&[1.2, bad_km, 2.5, 10.0], &mut scratch),
            Outcome::OutsideSupport,
            "1-state MM value-only K_m={bad_km} must return OutsideSupport"
        );
    }
    let mut g_mm2_val = [0.0; 3];
    let Outcome::Finite(lp_mm2_g) =
        p_mm2.eval_value_grad(&[1.2, 5.0, 2.5], &mut g_mm2_val, &mut scratch)
    else {
        panic!("2-state MM interior value_grad finite");
    };
    let Outcome::Finite(lp_mm2_v) = p_mm2.eval_value(&[1.2, 5.0, 2.5], &mut scratch) else {
        panic!("2-state MM interior value-only finite");
    };
    assert_eq!(
        lp_mm2_v.to_bits(),
        lp_mm2_g.to_bits(),
        "2-state MM value-only vs value_grad must be bit-identical: {lp_mm2_v:.15} vs {lp_mm2_g:.15}"
    );
    let mut g_mm1_val = [0.0; 4];
    let Outcome::Finite(lp_mm1_g) =
        p_mm1.eval_value_grad(&[1.2, 5.0, 2.5, 10.0], &mut g_mm1_val, &mut scratch)
    else {
        panic!("1-state MM interior value_grad finite");
    };
    let Outcome::Finite(lp_mm1_v) = p_mm1.eval_value(&[1.2, 5.0, 2.5, 10.0], &mut scratch) else {
        panic!("1-state MM interior value-only finite");
    };
    assert_eq!(
        lp_mm1_v.to_bits(),
        lp_mm1_g.to_bits(),
        "1-state MM value-only vs value_grad must be bit-identical: {lp_mm1_v:.15} vs {lp_mm1_g:.15}"
    );
    assert_eq!(
        p_sd.eval_value(&[0.0], &mut scratch),
        Outcome::OutsideSupport,
        "data-constant SIR value-only must return OutsideSupport"
    );
}

/// Regression test for detailed-balance target identity across mixed-mode callers
/// (`eval_value` / `GRAD=false` vs `eval_value_grad` / `GRAD=true`):
///
/// 1. Long-horizon `sir_3s3p` (`T = 50`) must return bit-identical log-densities in
///    `eval_value` and `eval_value_grad` (no sensitivity-error-norm drift).
/// 2. Near the `max_steps` failure boundary, `eval_value` and `eval_value_grad` must agree
///    exactly on support classification (`OutsideSupport` vs `Finite(lp)` with identical bits).
#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn builtin_ode_rk45_value_only_matches_value_grad_exact_and_near_max_steps() {
    let reg = ModuleRegistry::new();
    let sir_t50_src = r"
model sir_t50[seq Time, seq State = 3, seq Param = 3](
    t0: real,
    ts: real[Time],
    cases: int[Time],
    recovered_obs: real[Time]
) {
    y_init: positive[State] ~ log_normal(1.0, 1.0)
    theta: positive[Param] ~ log_normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
        observe recovered_obs[t] ~ normal(sol[t, 2], sigma)
    }
}
";
    let t_len = 50_usize;
    let m_sir = compile_source(sir_t50_src, &reg, Some("sir_t50")).expect("compile sir_t50");
    let plan = compile_plan(&m_sir, CompileOptions::default()).expect("plan sir_t50");
    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_reals("t0", vec![0.0])
        .with_reals("ts", (1..=t_len).map(|i| 0.25 * (i as f64)).collect())
        .with_ints(
            "cases",
            (0..t_len)
                .map(|i| 3 + i64::try_from(i).expect("fits") * 2)
                .collect(),
        )
        .with_reals(
            "recovered_obs",
            (0..t_len).map(|i| 1.0 + (i as f64) * 1.5).collect(),
        );
    let post = ReducedPosterior::bind(plan, &bound).expect("bind sir_t50");
    let q = [
        762.0_f64.ln(),
        1.0_f64.ln(),
        0.5_f64.ln(),
        2.0_f64.ln(),
        0.5_f64.ln(),
        763.5_f64.ln(),
        0.5_f64.ln(),
    ];
    let mut grad = [0.0_f64; 7];
    let mut scratch = numenomics_passes::ReducedScratch::default();
    let Outcome::Finite(lp_g) = post.eval_value_grad(&q, &mut grad, &mut scratch) else {
        panic!("sir_t50 eval_value_grad must be finite");
    };
    let Outcome::Finite(lp_v) = post.eval_value(&q, &mut scratch) else {
        panic!("sir_t50 eval_value must be finite");
    };
    assert_eq!(
        lp_v.to_bits(),
        lp_g.to_bits(),
        "sir_3s3p T=50 eval_value ({lp_v:.15}) vs eval_value_grad ({lp_g:.15}) drifted by {:.3e}",
        (lp_v - lp_g).abs()
    );

    // Support-classification parity near `max_steps`: sweep tight step budgets spanning
    // rejection (`OutsideSupport`) and acceptance (`Finite`) on the same SIR ODE.
    let mut saw_outside = false;
    let mut saw_finite = false;
    for max_steps in [1_usize, 2, 5, 10, 20, 50, 200] {
        let src = format!(
            r"
model sir_cap[seq Time, seq State = 3, seq Param = 3](
    t0: real,
    ts: real[Time],
    cases: int[Time],
    recovered_obs: real[Time]
) {{
    y_init: positive[State] ~ log_normal(1.0, 1.0)
    theta: positive[Param] ~ log_normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_sir(y_init, t0, ts, theta, 1e-6, 1e-6, {max_steps})
    plate t in Time {{
        observe cases[t] ~ poisson(sol[t, 1])
        observe recovered_obs[t] ~ normal(sol[t, 2], sigma)
    }}
}}
"
        );
        let m_cap = compile_source(&src, &reg, Some("sir_cap")).expect("compile sir_cap");
        let p_cap = ReducedPosterior::bind(
            compile_plan(&m_cap, CompileOptions::default()).expect("plan sir_cap"),
            &BoundData::new()
                .with_dim("Time", 2)
                .with_reals("t0", vec![0.0])
                .with_reals("ts", vec![2.0, 5.0])
                .with_ints("cases", vec![10, 30])
                .with_reals("recovered_obs", vec![5.0, 25.0]),
        )
        .expect("bind sir_cap");
        let mut g_cap = [0.0_f64; 7];
        let out_g = p_cap.eval_value_grad(&q, &mut g_cap, &mut scratch);
        let out_v = p_cap.eval_value(&q, &mut scratch);
        match (out_v, out_g) {
            (Outcome::OutsideSupport, Outcome::OutsideSupport) => {
                saw_outside = true;
            }
            (Outcome::Finite(lv), Outcome::Finite(lg)) => {
                saw_finite = true;
                assert_eq!(
                    lv.to_bits(),
                    lg.to_bits(),
                    "max_steps={max_steps}: eval_value ({lv:.15}) != eval_value_grad ({lg:.15})"
                );
            }
            (v, g) => {
                panic!(
                    "max_steps={max_steps}: support mismatch between eval_value ({v:?}) and eval_value_grad ({g:?})"
                );
            }
        }
    }
    assert!(
        saw_outside && saw_finite,
        "max_steps sweep must cross the support boundary (saw_outside={saw_outside}, saw_finite={saw_finite})"
    );
}
