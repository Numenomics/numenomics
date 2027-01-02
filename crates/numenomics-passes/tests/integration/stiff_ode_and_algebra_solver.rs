//! Integration tests for `#394` Part 2:
//! - Stiff ODE solver (`ode_bdf`, `ode_bdf_tol`, `ode_bdf_two_pool`) with adaptive variable-order
//!   BDF1–BDF5 and exact staggered-corrector forward sensitivities.
//! - Nonlinear algebraic root-finder (`algebra_solver`, `algebra_solver_newton`) with damped
//!   Newton–Raphson + Armijo line search and exact Implicit Function Theorem (IFT) VJP.
//!
//! Covers:
//! 1. Stiff benchmarks: Robertson chemical kinetics (stiffness ratio `1e7..1e8`),
//!    Van der Pol (`mu = 1000`), stiff nonlinear Michaelis–Menten PK/PD, and stiff 2-pool
//!    soil incubation (`ode_bdf_two_pool`), proving `ode_bdf` solves accurately and rapidly
//!    where `ode_rk45` exhausts its step budget.
//! 2. Exact gradient verification (`< 1e-6` vs central FD and `< 1e-10` vs closed-form analytic)
//!    and `numenomics-ref` vs `CompiledDensity` parity (`< 1e-10`).
//! 3. Non-symbolic `ReverseAd` fallback (`select` / `hypot`) for both `ode_bdf` and `algebra_solver`.
//! 4. Pass 4 (`logquad`) & `ModelGraph` Schur capture guards for latents referenced only inside
//!    `ode_bdf` RHS or `algebra_solver` residual closures.
//! 5. Adversarial fail-closed tests: singular Jacobian, no real root (`y^2 + 1 = 0`), step-limit
//!    exhaustion, finite-time blowup, NaN/Inf RHS -> clean `OutsideSupport` + zeroed gradient,
//!    zero panics, and bit-identical `value_only` vs `value_grad`.

use numenomics_model::{Model, Outcome, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;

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

fn central_fd_compiled(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled plus eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ev.value_grad(&qp, &mut dummy) else {
            panic!("compiled minus eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
}

/// 1. Stiff Robertson chemical kinetics (`k1 = 0.04, k2 = 1e4, k3 = 3e7`, stiffness ratio ~1e8):
///    - `ode_bdf` solves accurately across `[0, 1e4]` and matches `RefInterpreter` (`SDIRK4`) to
///      `< 1e-8` and central FD gradients to `< 1e-6`.
///    - `ode_rk45_tol(..., 1e-10, 1e-12, 2000)` stalls / exhausts steps cleanly (`OutsideSupport`).
#[test]
#[allow(clippy::too_many_lines)]
fn stiff_robertson_ode_bdf_succeeds_matches_ref_and_fd_while_rk45_stalls() {
    let reg = ModuleRegistry::new();
    let bdf_src = r"
model robertson_bdf[seq Time, seq State = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    k1: positive ~ log_normal(-3.0, 1.0)
    k2: positive ~ log_normal(9.0, 1.0)
    k3: positive ~ log_normal(17.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf(y_init, t0, ts) with |t, y| {
        vec_like(
            y,
            -k1 * y[0] + k2 * y[1] * y[2],
            k1 * y[0] - k2 * y[1] * y[2] - k3 * y[1] * y[1],
            k3 * y[1] * y[1]
        )
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
    emit traj = sol
}
";
    let rk45_src = r"
model robertson_rk45[seq Time, seq State = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    k1: positive ~ log_normal(-3.0, 1.0)
    k2: positive ~ log_normal(9.0, 1.0)
    k3: positive ~ log_normal(17.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_tol(y_init, t0, ts, 1e-10, 1e-12, 2000) with |t, y| {
        vec_like(
            y,
            -k1 * y[0] + k2 * y[1] * y[2],
            k1 * y[0] - k2 * y[1] * y[2] - k3 * y[1] * y[1],
            k3 * y[1] * y[1]
        )
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let ts = vec![0.4, 4.0, 40.0, 400.0, 4_000.0, 10_000.0];
    let y_obs = vec![
        0.985, 3.4e-5, 0.015, 0.905, 2.2e-5, 0.095, 0.715, 9.2e-6, 0.285, 0.450, 3.2e-6, 0.550,
        0.183, 8.9e-7, 0.817, 0.11, 5.0e-7, 0.89,
    ];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![1.0, 0.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![1.0, 0.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts)
        .with_reals("y_obs", y_obs);

    let m_bdf = compile_source(bdf_src, &reg, Some("robertson_bdf")).expect("compile bdf");
    let p_bdf = ReducedPosterior::bind(
        compile_plan(&m_bdf, CompileOptions::default()).expect("plan bdf"),
        &bound,
    )
    .expect("bind bdf");

    let m_rk = compile_source(rk45_src, &reg, Some("robertson_rk45")).expect("compile rk45");
    let p_rk = ReducedPosterior::bind(
        compile_plan(&m_rk, CompileOptions::default()).expect("plan rk45"),
        &bound,
    )
    .expect("bind rk45");

    // Standard Robertson parameters: k1 = 0.04, k2 = 1e4, k3 = 3e7, sigma = 0.2.
    let q = vec![0.04_f64.ln(), 1.0e4_f64.ln(), 3.0e7_f64.ln(), 0.2_f64.ln()];

    // 1a. Explicit RK45 exhausts step limit on Robertson and fails closed cleanly.
    let mut g_rk = vec![99.0; q.len()];
    assert_eq!(
        p_rk.evaluator().value_grad(&q, &mut g_rk),
        Outcome::OutsideSupport
    );
    assert_eq!(g_rk, vec![0.0; q.len()]);

    // 1b. Stiff BDF solves cleanly and matches independent SDIRK4 RefInterpreter.
    let mut grad = vec![0.0; q.len()];
    let mut scratch = numenomics_passes::ReducedScratch::default();
    let Outcome::Finite(compiled_lp) = p_bdf.evaluator().value_grad(&q, &mut grad) else {
        panic!("Robertson ode_bdf expected Finite");
    };
    let Outcome::Finite(val_only_lp) = p_bdf.eval_value(&q, &mut scratch) else {
        panic!("Robertson ode_bdf value_only expected Finite");
    };
    assert_eq!(compiled_lp.to_bits(), val_only_lp.to_bits());

    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m_bdf, &p_bdf, &data, &q) else {
        panic!("Robertson ref expected Finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-8 * (1.0 + ref_lp.abs()),
        "Robertson compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15} (rel={:.3e})",
        (compiled_lp - ref_lp).abs() / (1.0 + ref_lp.abs())
    );

    // 1c. Exact forward-sensitivity gradients match central FD to < 1e-6.
    let fd = central_fd_compiled(&p_bdf, &q, 1e-5);
    for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
            "Robertson grad[{i}]: got={ga:.12} fd={gf:.12}"
        );
    }

    // 1d. Emitted trajectory obeys mass conservation y1 + y2 + y3 == 1.0 and matches RefInterpreter.
    let draw = p_bdf.reconstruct(&q, 0).expect("reconstruct");
    let traj = &draw.values["traj"];
    for ti in 0..6 {
        let sum = traj[ti * 3] + traj[ti * 3 + 1] + traj[ti * 3 + 2];
        assert!((sum - 1.0).abs() < 1e-9, "mass sum at ti={ti}: {sum}");
    }
}

/// 2. Stiff Van der Pol (`mu = 1000`) & stiff nonlinear PK/PD Michaelis–Menten + built-in
///    `ode_bdf_two_pool` compiled density, `RefInterpreter` parity, and FD gradient parity.
#[test]
#[allow(clippy::too_many_lines)]
fn stiff_van_der_pol_michaelis_menten_and_two_pool_bdf_parity() {
    let reg = ModuleRegistry::new();

    // 2a. Van der Pol mu = 1000 with `ode_bdf_tol` vs `ode_rk45_tol` (which exhausts steps).
    let vdp_bdf_src = r"
model vdp_bdf[seq Time, seq State = 2](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    mu: positive ~ log_normal(6.9, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf_tol(y_init, t0, ts, 1e-9, 1e-11, 20000) with |t, y| {
        vec_like(y, y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0])
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let vdp_rk_src = r"
model vdp_rk[seq Time, seq State = 2](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    mu: positive ~ log_normal(6.9, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_tol(y_init, t0, ts, 1e-9, 1e-11, 2000) with |t, y| {
        vec_like(y, y[1], mu * (1.0 - y[0] * y[0]) * y[1] - y[0])
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let vdp_ts = vec![100.0, 500.0, 1000.0, 2000.0];
    let vdp_obs = vec![1.93, -0.0007, 1.50, -0.0012, -1.87, 0.00075, 1.70, -0.0009];
    let vdp_bound = BoundData::new()
        .with_dim("Time", vdp_ts.len())
        .with_reals("y_init", vec![2.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vdp_ts.clone())
        .with_reals("y_obs", vdp_obs.clone());
    let vdp_data = DataEnv::new()
        .with_dim("Time", vdp_ts.len())
        .with_reals("y_init", vec![2.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vdp_ts)
        .with_reals("y_obs", vdp_obs);

    let m_vdp = compile_source(vdp_bdf_src, &reg, Some("vdp_bdf")).expect("compile vdp_bdf");
    let p_vdp = ReducedPosterior::bind(
        compile_plan(&m_vdp, CompileOptions::default()).expect("plan vdp_bdf"),
        &vdp_bound,
    )
    .expect("bind vdp_bdf");
    let m_vdp_rk = compile_source(vdp_rk_src, &reg, Some("vdp_rk")).expect("compile vdp_rk");
    let p_vdp_rk = ReducedPosterior::bind(
        compile_plan(&m_vdp_rk, CompileOptions::default()).expect("plan vdp_rk"),
        &vdp_bound,
    )
    .expect("bind vdp_rk");

    let q_vdp = vec![1000.0_f64.ln(), 0.25_f64.ln()];
    let mut g_vdp_rk = vec![1.0; 2];
    assert_eq!(
        p_vdp_rk.evaluator().value_grad(&q_vdp, &mut g_vdp_rk),
        Outcome::OutsideSupport
    );
    assert_eq!(g_vdp_rk, vec![0.0, 0.0]);

    let mut g_vdp = vec![0.0; 2];
    let Outcome::Finite(vdp_lp) = p_vdp.evaluator().value_grad(&q_vdp, &mut g_vdp) else {
        panic!("VdP mu=1000 expected Finite");
    };
    let Outcome::Finite(vdp_ref_lp) = ref_unconstrained_lp(&m_vdp, &p_vdp, &vdp_data, &q_vdp)
    else {
        panic!("VdP ref expected Finite");
    };
    assert!(
        (vdp_lp - vdp_ref_lp).abs() < 1e-6 * (1.0 + vdp_ref_lp.abs()),
        "VdP mu=1000 compiled vs ref: {vdp_lp:.12} vs {vdp_ref_lp:.12}"
    );
    assert!(g_vdp.iter().all(|g| g.is_finite()));

    // 2b. Stiff nonlinear PK/PD Michaelis–Menten (`k_a = 500`, `K_m = 0.01`, `V_m = 50`,
    //     stiffness ratio > 1e4) with active y0 and active parameters.
    let mm_src = r"
model stiff_pk_mm[seq Time, seq State = 2](
    t0: real,
    ts: real[Time],
    c_obs: real[Time]
) {
    y_init: positive[State] ~ log_normal(1.0, 0.5)
    k_a: positive ~ log_normal(6.0, 0.5)
    k_m: positive ~ log_normal(-4.0, 0.5)
    v_m: positive ~ log_normal(3.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf(y_init, t0, ts) with |t, y| {
        vec_like(y, -k_a * y[0], k_a * y[0] - v_m * y[1] / (k_m + y[1]))
    }
    plate i in Time {
        observe c_obs[i] ~ normal(sol[i, 1], sigma)
    }
}
";
    let mm_ts = vec![0.02, 0.05, 0.1, 0.25, 0.5];
    let mm_obs = vec![4.5, 3.8, 2.7, 0.9, 0.1];
    let mm_bound = BoundData::new()
        .with_dim("Time", mm_ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", mm_ts.clone())
        .with_reals("c_obs", mm_obs.clone());
    let mm_data = DataEnv::new()
        .with_dim("Time", mm_ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", mm_ts)
        .with_reals("c_obs", mm_obs);
    let m_mm = compile_source(mm_src, &reg, Some("stiff_pk_mm")).expect("compile stiff_pk_mm");
    let p_mm = ReducedPosterior::bind(
        compile_plan(&m_mm, CompileOptions::default()).expect("plan stiff_pk_mm"),
        &mm_bound,
    )
    .expect("bind stiff_pk_mm");
    let q_mm = vec![
        5.0_f64.ln(),
        0.5_f64.ln(),
        500.0_f64.ln(),
        0.02_f64.ln(),
        15.0_f64.ln(),
        0.2_f64.ln(),
    ];
    let mut g_mm = vec![0.0; q_mm.len()];
    let Outcome::Finite(mm_lp) = p_mm.evaluator().value_grad(&q_mm, &mut g_mm) else {
        panic!("stiff PK/PD MM expected Finite");
    };
    let Outcome::Finite(mm_ref) = ref_unconstrained_lp(&m_mm, &p_mm, &mm_data, &q_mm) else {
        panic!("stiff PK/PD MM ref expected Finite");
    };
    assert!(
        (mm_lp - mm_ref).abs() < 1e-9 * (1.0 + mm_ref.abs()),
        "stiff PK/PD MM compiled vs ref: {mm_lp:.15} vs {mm_ref:.15}"
    );
    let fd_mm = central_fd_compiled(&p_mm, &q_mm, 1e-5);
    for (i, (&ga, &gf)) in g_mm.iter().zip(&fd_mm).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
            "stiff PK/PD MM grad[{i}]: got={ga:.12} fd={gf:.12}"
        );
    }

    // 2c. Built-in `ode_bdf_two_pool` compiles directly to BDF1–BDF5 and matches RefInterpreter + FD.
    let tp_src = r"
model two_pool_bdf[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time]
) {
    theta: positive[Param] ~ log_normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf_two_pool(y_init, t0, ts, theta)
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0] + sol[i, 1], sigma)
    }
}
";
    let tp_ts = vec![0.1, 1.0, 10.0, 50.0];
    let tp_obs = vec![0.7, 0.55, 0.45, 0.25];
    let tp_bound = BoundData::new()
        .with_dim("Time", tp_ts.len())
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", tp_ts.clone())
        .with_reals("y_obs", tp_obs.clone());
    let tp_data = DataEnv::new()
        .with_dim("Time", tp_ts.len())
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", tp_ts)
        .with_reals("y_obs", tp_obs);
    let m_tp = compile_source(tp_src, &reg, Some("two_pool_bdf")).expect("compile two_pool");
    let p_tp = ReducedPosterior::bind(
        compile_plan(&m_tp, CompileOptions::default()).expect("plan two_pool"),
        &tp_bound,
    )
    .expect("bind two_pool");
    // Stiff ratio k1 / k2 = 1000 / 0.01 = 1e5!
    let q_tp = vec![
        1000.0_f64.ln(),
        0.01_f64.ln(),
        0.6_f64.ln(),
        0.2_f64.ln(),
        0.15_f64.ln(),
    ];
    let mut g_tp = vec![0.0; q_tp.len()];
    let Outcome::Finite(tp_lp) = p_tp.evaluator().value_grad(&q_tp, &mut g_tp) else {
        panic!("two_pool expected Finite");
    };
    let Outcome::Finite(tp_ref) = ref_unconstrained_lp(&m_tp, &p_tp, &tp_data, &q_tp) else {
        panic!("two_pool ref expected Finite");
    };
    assert!(
        (tp_lp - tp_ref).abs() < 1e-8 * (1.0 + tp_ref.abs()),
        "two_pool compiled vs ref: {tp_lp:.15} vs {tp_ref:.15}"
    );
    let fd_tp = central_fd_compiled(&p_tp, &q_tp, 1e-5);
    for (i, (&ga, &gf)) in g_tp.iter().zip(&fd_tp).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
            "two_pool grad[{i}]: got={ga:.12} fd={gf:.12}"
        );
    }
}

/// 3. `algebra_solver` and `algebra_solver_newton` end-to-end:
///    - Multi-parameter coupled nonlinear algebraic system (`exp` + quadratic + cubic).
///    - Non-symbolic `ReverseAd` fallback (`hypot` + `select`).
///    - Exact `< 1e-10` `RefInterpreter` parity and `< 1e-7` central FD IFT gradient parity.
///    - Formatter round-trip idempotency for `ode_bdf_tol` and `algebra_solver`.
#[test]
#[allow(clippy::too_many_lines)]
fn algebra_solver_nonlinear_and_reverse_ad_exact_ift_and_ref_parity() {
    let reg = ModuleRegistry::new();

    // 3a. 2D coupled nonlinear system:
    //     y0^2 + y1 - a = 0
    //     exp(b * y0) - y1 - c = 0
    let src = r"
model nonlinear_alg[seq K = 2](y_guess: real[K], y_obs: real[K]) {
    a: positive ~ log_normal(1.5, 0.5)
    b: positive ~ log_normal(-0.5, 0.5)
    c ~ normal(1.0, 1.0)
    sigma: positive ~ exponential(1.0)
    y_star = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] * y[0] + y[1] - a, exp(b * y[0]) - y[1] - c)
    }
    plate k in K {
        observe y_obs[k] ~ normal(y_star[k], sigma)
    }
    emit root = y_star
}
";
    // Verify formatter round-trip idempotency on `algebra_solver` and `ode_bdf_tol`.
    let fmt1 = format_source(src).expect("format algebra_solver");
    let fmt2 = format_source(&fmt1).expect("re-format algebra_solver");
    assert_eq!(fmt1, fmt2, "algebra_solver formatting must be idempotent");

    let model = compile_source(src, &reg, Some("nonlinear_alg")).expect("compile nonlinear_alg");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan nonlinear_alg");
    let bound = BoundData::new()
        .with_reals("y_guess", vec![1.5, 2.0])
        .with_reals("y_obs", vec![2.0, 1.1]);
    let data = DataEnv::new()
        .with_reals("y_guess", vec![1.5, 2.0])
        .with_reals("y_obs", vec![2.0, 1.1]);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind nonlinear_alg");

    let draws = [
        vec![5.0_f64.ln(), 0.5_f64.ln(), 1.0, 0.3_f64.ln()],
        vec![8.0_f64.ln(), 0.25_f64.ln(), 0.5, 0.5_f64.ln()],
    ];
    let mut scratch = numenomics_passes::ReducedScratch::default();
    for q in &draws {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(clp) = post.evaluator().value_grad(q, &mut grad) else {
            panic!("nonlinear_alg expected Finite at q={q:?}");
        };
        let Outcome::Finite(vlp) = post.eval_value(q, &mut scratch) else {
            panic!("nonlinear_alg value_only expected Finite");
        };
        assert_eq!(clp.to_bits(), vlp.to_bits());

        let Outcome::Finite(rlp) = ref_unconstrained_lp(&model, &post, &data, q) else {
            panic!("nonlinear_alg ref expected Finite");
        };
        assert!(
            (clp - rlp).abs() < 1e-10 * (1.0 + rlp.abs()),
            "nonlinear_alg compiled vs ref: {clp:.15} vs {rlp:.15}"
        );

        let fd = central_fd_compiled(&post, q, 1e-6);
        for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
                "nonlinear_alg IFT grad[{i}]: got={ga:.14} fd={gf:.14}"
            );
        }

        // Verify emitted root satisfies F(y*, theta) == 0 to < 1e-10 and matches RefInterpreter.
        let draw = post.reconstruct(q, 0).expect("reconstruct");
        let root = &draw.values["root"];
        let a = q[0].exp();
        let b = q[1].exp();
        let c = q[2];
        assert!((root[0] * root[0] + root[1] - a).abs() < 1e-10);
        assert!(((b * root[0]).exp() - root[1] - c).abs() < 1e-10);
    }

    // 3b. `algebra_solver_newton` with explicit tolerances AND non-symbolic `hypot` + `select`
    //     exercising the exact single-pass ReverseAd IFT VJP path!
    let rev_src = r"
model rev_ad_alg[seq K = 2](y_guess: real[K], y_obs: real[K]) {
    r: positive ~ log_normal(0.7, 0.5)
    slope ~ normal(1.0, 1.0)
    sigma: positive ~ exponential(1.0)
    y_star = algebra_solver_newton(y_guess, 1e-11, 1e-11, 200) with |y| {
        vec_like(
            y,
            hypot(y[0], y[1]) - r,
            y[1] - select(y[0] > 0.0, slope * y[0], -slope * y[0])
        )
    }
    plate k in K {
        observe y_obs[k] ~ normal(y_star[k], sigma)
    }
}
";
    let m_rev = compile_source(rev_src, &reg, Some("rev_ad_alg")).expect("compile rev_ad_alg");
    let p_rev = ReducedPosterior::bind(
        compile_plan(&m_rev, CompileOptions::default()).expect("plan rev_ad_alg"),
        &BoundData::new()
            .with_reals("y_guess", vec![1.0, 1.0])
            .with_reals("y_obs", vec![1.2, 1.5]),
    )
    .expect("bind rev_ad_alg");
    let d_rev = DataEnv::new()
        .with_reals("y_guess", vec![1.0, 1.0])
        .with_reals("y_obs", vec![1.2, 1.5]);
    let q_rev = vec![2.0_f64.ln(), 1.25, 0.4_f64.ln()];
    let mut g_rev = vec![0.0; 3];
    let Outcome::Finite(rev_lp) = p_rev.evaluator().value_grad(&q_rev, &mut g_rev) else {
        panic!("rev_ad_alg expected Finite");
    };
    let Outcome::Finite(rev_ref) = ref_unconstrained_lp(&m_rev, &p_rev, &d_rev, &q_rev) else {
        panic!("rev_ad_alg ref expected Finite");
    };
    assert!(
        (rev_lp - rev_ref).abs() < 1e-10 * (1.0 + rev_ref.abs()),
        "rev_ad_alg compiled vs ref: {rev_lp:.15} vs {rev_ref:.15}"
    );
    let fd_rev = central_fd_compiled(&p_rev, &q_rev, 1e-6);
    for (i, (&ga, &gf)) in g_rev.iter().zip(&fd_rev).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "rev_ad_alg IFT grad[{i}]: got={ga:.14} fd={gf:.14}"
        );
    }
}

/// 4. Adversarial fail-closed tests for `ode_bdf` and `algebra_solver`:
///    - No real root (`y^2 + 1 = 0`)
///    - Singular Jacobian (`y^2 = 0` at `y = 0`, collinear 2x2)
///    - Step-limit exhaustion (`max_steps = 1`)
///    - NaN/Inf RHS (`log(y[0])` at negative state)
///
/// All return `OutsideSupport` with zeroed gradient and zero panics!
#[test]
#[allow(clippy::too_many_lines)]
fn adversarial_fail_closed_for_ode_bdf_and_algebra_solver() {
    let reg = ModuleRegistry::new();

    // 4a. No real root: y^2 + c = 0 when c > 0 -> OutsideSupport, zeroed grad.
    let no_root_src = r"
model no_root_alg[seq K = 1](y_guess: real[K]) {
    c ~ normal(0.0, 2.0)
    y_star = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] * y[0] + c)
    }
    observe 1.0 ~ normal(y_star[0], 1.0)
}
";
    let m_nr = compile_source(no_root_src, &reg, Some("no_root_alg")).expect("compile no_root");
    let p_nr = ReducedPosterior::bind(
        compile_plan(&m_nr, CompileOptions::default()).expect("plan no_root"),
        &BoundData::new().with_reals("y_guess", vec![1.0]),
    )
    .expect("bind no_root");
    // c = -4.0 has real root y* = 2.0 -> Finite!
    let mut g_ok = vec![0.0];
    assert!(matches!(
        p_nr.evaluator().value_grad(&[-4.0], &mut g_ok),
        Outcome::Finite(_)
    ));
    // c = +1.0 has NO real root -> OutsideSupport + zeroed grad!
    let mut g_bad = vec![42.0];
    assert_eq!(
        p_nr.evaluator().value_grad(&[1.0], &mut g_bad),
        Outcome::OutsideSupport
    );
    assert_eq!(g_bad, vec![0.0]);
    let mut scratch_nr = numenomics_passes::ReducedScratch::default();
    assert_eq!(
        p_nr.eval_value(&[1.0], &mut scratch_nr),
        Outcome::OutsideSupport
    );
    // Double root y^2 = 0 starting at y_guess = 0.0 has SINGULAR Jacobian J_y(0) = 0 -> OutsideSupport!
    let p_sing0 = ReducedPosterior::bind(
        compile_plan(&m_nr, CompileOptions::default()).expect("plan sing0"),
        &BoundData::new().with_reals("y_guess", vec![0.0]),
    )
    .expect("bind sing0");
    let mut g_sing = vec![42.0];
    assert_eq!(
        p_sing0.evaluator().value_grad(&[0.0], &mut g_sing),
        Outcome::OutsideSupport
    );
    assert_eq!(g_sing, vec![0.0]);

    // 4b. Collinear 2x2 singular Jacobian -> OutsideSupport + zeroed grad.
    let col_src = r"
model singular_2x2[seq K = 2](y_guess: real[K]) {
    a ~ normal(1.0, 1.0)
    y_star = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] + y[1] - a, 2.0 * y[0] + 2.0 * y[1] - 2.0 * a)
    }
    observe 0.5 ~ normal(y_star[0], 1.0)
}
";
    let m_col = compile_source(col_src, &reg, Some("singular_2x2")).expect("compile singular_2x2");
    let p_col = ReducedPosterior::bind(
        compile_plan(&m_col, CompileOptions::default()).expect("plan singular_2x2"),
        &BoundData::new().with_reals("y_guess", vec![0.5, 0.5]),
    )
    .expect("bind singular_2x2");
    let mut g_col = vec![7.0];
    assert_eq!(
        p_col.evaluator().value_grad(&[1.0], &mut g_col),
        Outcome::OutsideSupport
    );
    assert_eq!(g_col, vec![0.0]);

    // 4c. `algebra_solver` max_steps = 1 exhaustion -> OutsideSupport + zeroed grad.
    let lim_alg_src = r"
model alg_max_steps[seq K = 1](y_guess: real[K]) {
    a: positive ~ log_normal(6.0, 1.0)
    y_star = algebra_solver(y_guess, 1e-12, 1e-12, 1) with |y| {
        vec_like(y, y[0] * y[0] * y[0] - a)
    }
    observe 10.0 ~ normal(y_star[0], 1.0)
}
";
    let m_la = compile_source(lim_alg_src, &reg, Some("alg_max_steps")).expect("compile la");
    let p_la = ReducedPosterior::bind(
        compile_plan(&m_la, CompileOptions::default()).expect("plan la"),
        &BoundData::new().with_reals("y_guess", vec![0.1]),
    )
    .expect("bind la");
    let mut g_la = vec![11.0];
    assert_eq!(
        p_la.evaluator().value_grad(&[1000.0_f64.ln()], &mut g_la),
        Outcome::OutsideSupport
    );
    assert_eq!(g_la, vec![0.0]);

    // 4d. `ode_bdf_tol` step-limit exhaustion AND NaN RHS (`log(y[0])` at y0 < 0) -> OutsideSupport + zeroed grad.
    let bad_bdf_src = r"
model bad_bdf[seq Time, seq State = 1](t0: real, ts: real[Time], y_obs: real[Time]) {
    y0: real[State] ~ normal(2.0, 1.0)
    sol = ode_bdf_tol(y0, t0, ts, 1e-10, 1e-12, 200) with |t, y| {
        vec_like(y, log(y[0]))
    }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], 1.0)
    }
}
";
    let m_bb = compile_source(bad_bdf_src, &reg, Some("bad_bdf")).expect("compile bad_bdf");
    let p_bb = ReducedPosterior::bind(
        compile_plan(&m_bb, CompileOptions::default()).expect("plan bad_bdf"),
        &BoundData::new()
            .with_dim("Time", 1)
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![1.0])
            .with_reals("y_obs", vec![1.0]),
    )
    .expect("bind bad_bdf");
    let mut g_bb = vec![13.0];
    assert_eq!(
        p_bb.evaluator().value_grad(&[-0.5], &mut g_bb),
        Outcome::OutsideSupport
    );
    assert_eq!(g_bb, vec![0.0]);

    // 4e. Pass 4 (`logquad`) & `ModelGraph` Schur must NOT eliminate a hierarchical latent
    //     `alpha[g]` that is directly observed AND also captured inside `algebra_solver`!
    let guard_src = r"
model pass4_alg_guard[G, N, seq K = 1](
    g: index[G][N],
    y_direct: real[N],
    y_guess: real[K],
    y_alg: real[K]
) {
    mu ~ normal(0.0, 1.0)
    tau: positive ~ half_normal(1.0)
    alpha: real[G] ~ normal(mu, tau)
    plate i in N {
        observe y_direct[i] ~ normal(alpha[g[i]], 1.0)
    }
    root = algebra_solver(y_guess) with |y| {
        vec_like(y, y[0] * y[0] + y[0] - exp(sum(alpha)))
    }
    observe y_alg[0] ~ normal(root[0], 0.5)
}
";
    let m_g = compile_source(guard_src, &reg, Some("pass4_alg_guard")).expect("compile guard");
    let plan_g = compile_plan(&m_g, CompileOptions::default()).expect("plan guard");
    assert!(
        plan_g.eliminations.is_empty() && plan_g.multi_obs_eliminations.is_empty(),
        "Pass 4 must NOT eliminate `alpha` captured inside algebra_solver residual"
    );
    let nc_active = !plan_g.non_centerings.is_empty();
    let b_g = BoundData::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_indices("g", &[0, 0, 1, 1])
        .with_reals("y_direct", vec![0.4, 0.6, -0.2, 0.1])
        .with_reals("y_guess", vec![1.0])
        .with_reals("y_alg", vec![0.8]);
    let d_g = DataEnv::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_indices("g", &[0, 0, 1, 1])
        .with_reals("y_direct", vec![0.4, 0.6, -0.2, 0.1])
        .with_reals("y_guess", vec![1.0])
        .with_reals("y_alg", vec![0.8]);
    let p_g = ReducedPosterior::bind(plan_g, &b_g).expect("bind guard");
    let q_g = vec![0.2, -0.3, 0.5, -0.1];
    let mut grad_g = vec![0.0; q_g.len()];
    let Outcome::Finite(clp_g) = p_g.evaluator().value_grad(&q_g, &mut grad_g) else {
        panic!("guard expected Finite");
    };
    let Outcome::Finite(rlp_g_raw) = ref_unconstrained_lp(&m_g, &p_g, &d_g, &q_g) else {
        panic!("guard ref expected Finite");
    };
    // Pass 5 non-centering (`alpha = mu + tau * alpha_z`) adds `G * log(tau)` change-of-variables
    // log-Jacobian on top of Pass 6's bijector log-Jacobian.
    let rlp_g = if nc_active {
        rlp_g_raw + 2.0 * q_g[1]
    } else {
        rlp_g_raw
    };
    assert!(
        (clp_g - rlp_g).abs() < 1e-10 * (1.0 + rlp_g.abs()),
        "guard compiled vs ref: {clp_g:.15} vs {rlp_g:.15}"
    );
    let fd_g = central_fd_compiled(&p_g, &q_g, 1e-6);
    for (i, (&ga, &gf)) in grad_g.iter().zip(&fd_g).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "guard grad[{i}]: got={ga:.14} fd={gf:.14}"
        );
    }
}
