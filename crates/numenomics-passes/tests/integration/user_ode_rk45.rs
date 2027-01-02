//! Integration tests for `Numenomics/numenomics#202`:
//! General lowering of user-defined symbolic `ode_rk45.user:*` dynamics into
//! `CompiledDensity` with exact forward sensitivities, `RefInterpreter` parity,
//! closed-form & central finite-difference gradient parity, tolerance propagation,
//! and graceful domain/NaN/stiff divergence handling.

use numenomics_core::special::HALF_LN_2PI;
use numenomics_model::{
    Atom, ExprKind, Literal, Model, Outcome, Posterior, SourceSpan, parse_user_ode_kernel,
};
use numenomics_passes::{BoundData, CompileOptions, CompiledPlan, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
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
            panic!("ref plus eval failed at coord {i}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ref_unconstrained_lp(model, post, data, &qp) else {
            panic!("ref minus eval failed at coord {i}");
        };
        qp[i] = q[i];
        out[i] = (plus - minus) / (2.0 * h);
    }
    out
}

fn normal_lpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -HALF_LN_2PI - sigma.ln() - 0.5 * z * z
}

/// 1D exponential decay `dy/dt = -rate * y` with BOTH active initial state `y0` and active
/// parameter `k` routed through a deterministic variable `rate = k + 0.1` (`ts[0] > t0`).
/// Verifies `< 1e-10` parity against closed-form analytic density + gradient, `RefInterpreter`,
/// and central finite differences.
#[test]
#[allow(clippy::too_many_lines)]
fn user_ode_1d_exponential_decay_exact_analytic_ref_and_fd_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
model exp_decay[seq Time, seq State = 1](
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    y_init: positive[State] ~ log_normal(0.5, 0.5)
    k: positive ~ log_normal(-0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    rate = k + 0.1
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -rate * state[0])
    }
    plate i in Time {
        observe y_obs[i, 0] ~ normal(sol[i, 0], sigma)
    }
    emit traj = sol
}
";
    let model = compile_source(src, &reg, Some("exp_decay")).expect("compile exp_decay");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan exp_decay");

    let t0 = 0.25_f64;
    let ts = vec![0.5, 1.0, 2.0, 4.0];
    let y_obs = vec![2.4, 1.6, 0.7, 0.15];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![t0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![t0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());

    let post = ReducedPosterior::bind(plan, &bound).expect("bind exp_decay");
    let mut ev = post.evaluator();

    let draws = [
        vec![1.1, -0.4, -1.2],
        vec![0.3, 0.2, -0.7],
        vec![-0.2, -1.1, -0.5],
    ];
    for q in &draws {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled_lp at q={q:?}");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, q) else {
            panic!("expected finite ref_lp at q={q:?}");
        };

        // Closed-form analytic unconstrained log-density and exact gradient:
        // q = [u_y0, u_k, u_sigma] with LowerExp(0) bijectors => y0=e^u0, k=e^u1, sigma=e^u2,
        // log|det J| = u0 + u1 + u2.
        // LogNormal(x; mu, s) + log|dx/du| = Normal(u; mu, s) (u = log x cancel!).
        let (u0, u1, u2) = (q[0], q[1], q[2]);
        let (y0, k, sigma) = (u0.exp(), u1.exp(), u2.exp());
        let rate = k + 0.1;

        // Priors + Jacobians:
        let mut exact_lp = normal_lpdf(u0, 0.5, 0.5) + normal_lpdf(u1, -0.5, 0.5) + (-sigma) + u2;
        let mut exact_g = [-(u0 - 0.5) / 0.25, -(u1 + 0.5) / 0.25, -sigma + 1.0];

        for (&t, &yo) in ts.iter().zip(&y_obs) {
            let dt = t - t0;
            let mu = y0 * (-rate * dt).exp();
            let resid = yo - mu;
            exact_lp += normal_lpdf(yo, mu, sigma);
            let d_lp_d_mu = resid / (sigma * sigma);
            exact_g[0] += d_lp_d_mu * mu; // d(mu)/du0 = mu
            exact_g[1] += d_lp_d_mu * (-dt * mu * k); // d(mu)/du1 = -dt * mu * k
            exact_g[2] += -1.0 + (resid * resid) / (sigma * sigma); // d/du2
        }

        assert!(
            (compiled_lp - exact_lp).abs() < 1e-10 * (1.0 + exact_lp.abs()),
            "1D decay compiled vs exact: {compiled_lp:.15} vs {exact_lp:.15}"
        );
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
            "1D decay compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15} (rel={:.3e})",
            (compiled_lp - ref_lp).abs() / (1.0 + ref_lp.abs())
        );
        for i in 0..3 {
            assert!(
                (grad[i] - exact_g[i]).abs() < 1e-10 * (1.0 + exact_g[i].abs()),
                "1D decay grad[{i}] vs exact: {:.15} vs {:.15}",
                grad[i],
                exact_g[i]
            );
        }

        // Central FD against both CompiledDensity and RefInterpreter.
        let fd_c = central_fd_compiled(&post, q, 1e-5);
        let fd_r = central_fd_ref(&model, &post, &data, q, 1e-5);
        for i in 0..3 {
            assert!(
                (grad[i] - fd_c[i]).abs() < 1e-7 * (1.0 + fd_c[i].abs()),
                "1D decay grad[{i}] vs compiled FD: {:.12} vs {:.12}",
                grad[i],
                fd_c[i]
            );
            assert!(
                (grad[i] - fd_r[i]).abs() < 1e-7 * (1.0 + fd_r[i].abs()),
                "1D decay grad[{i}] vs ref FD: {:.12} vs {:.12}",
                grad[i],
                fd_r[i]
            );
        }
    }

    // Verify `emit traj = sol` evaluates cleanly through EmitsEvaluator and matches RefInterpreter.
    let draw = post.reconstruct(&draws[0], 0).expect("reconstruct");
    let compiled_traj = draw.values.get("traj").expect("emitted traj");
    let ref_params = ParamEnv {
        reals: draw.values.clone(),
        discrete: BTreeMap::new(),
    };
    let ref_emits = RefInterpreter::new(&model)
        .eval_emits(&data, &ref_params)
        .expect("ref emits");
    let ref_traj = &ref_emits["traj"];
    assert_eq!(compiled_traj.len(), ts.len());
    for (i, (&c, &r)) in compiled_traj.iter().zip(ref_traj).enumerate() {
        assert!((c - r).abs() < 1e-10, "emit traj[{i}]: {c} vs {r}");
    }
}

/// 2D damped harmonic oscillator (underdamped `0 < zeta < 1`) with active `y0`, `omega`, `zeta`
/// AND a non-autonomous cosine-forced variant testing explicit `t` dependence in the closure.
#[test]
#[allow(clippy::too_many_lines)]
fn user_ode_2d_damped_harmonic_oscillator_exact_ref_and_fd_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
model damped_osc[seq Time, seq State = 2](
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    y_init: real[State] ~ normal(0.0, 2.0)
    omega: positive ~ log_normal(0.5, 0.5)
    zeta: unit ~ beta(2.0, 4.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, y| {
        vec_like(
            y,
            y[1],
            -(omega * omega) * y[0] - 2.0 * zeta * omega * y[1]
        )
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let model = compile_source(src, &reg, Some("damped_osc")).expect("compile osc");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan osc");

    let ts = vec![0.5, 1.0, 1.5, 2.5];
    let y_obs = vec![0.8, -1.1, -0.3, -0.9, -0.6, 0.4, 0.2, 0.3];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());

    let post = ReducedPosterior::bind(plan, &bound).expect("bind osc");
    let mut ev = post.evaluator();

    // q = [x0, v0, log(omega), logit(zeta), log(sigma)]
    let q = vec![1.2, -0.5, 0.6, -0.8, -1.0];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
        panic!("expected finite compiled_lp");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("expected finite ref_lp");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "2D osc compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15} (rel={:.3e})",
        (compiled_lp - ref_lp).abs() / (1.0 + ref_lp.abs())
    );

    // Closed-form analytic solution for underdamped oscillator:
    // x(t) = e^(-zeta*w*t) * (x0 cos(wd t) + ((v0 + zeta*w*x0)/wd) sin(wd t))
    // v(t) = x'(t)
    let eval_exact_lp = |qv: &[f64]| -> f64 {
        let (x0, v0) = (qv[0], qv[1]);
        let omega = qv[2].exp();
        let zeta = 1.0 / (1.0 + (-qv[3]).exp());
        let omz = 1.0 / (1.0 + qv[3].exp());
        let sigma = qv[4].exp();
        let wd = omega * (1.0 - zeta * zeta).sqrt();
        // Priors + bijector log-Jacobians:
        // y_init ~ normal(0, 2)
        // omega ~ log_normal(0.5, 0.5) => normal(log omega; 0.5, 0.5)
        // zeta ~ beta(2, 4) with log_beta(2, 4) = ln(1!*3!/5!) = -ln(20), plus log(zeta*(1-zeta))
        // sigma ~ exponential(1) => -sigma + log(sigma)
        let mut lp = normal_lpdf(x0, 0.0, 2.0)
            + normal_lpdf(v0, 0.0, 2.0)
            + normal_lpdf(qv[2], 0.5, 0.5)
            + (20.0_f64.ln() + zeta.ln() + 3.0 * omz.ln() + zeta.ln() + omz.ln())
            + (-sigma + qv[4]);
        let amp_cos = x0;
        let amp_sin = (v0 + zeta * omega * x0) / wd;
        for (i, &t) in ts.iter().enumerate() {
            let decay = (-zeta * omega * t).exp();
            let (sin_wt, cos_wt) = (wd * t).sin_cos();
            let xt = decay * (amp_cos * cos_wt + amp_sin * sin_wt);
            let vt = decay
                * ((-zeta * omega * amp_cos + wd * amp_sin) * cos_wt
                    + (-zeta * omega * amp_sin - wd * amp_cos) * sin_wt);
            lp += normal_lpdf(y_obs[2 * i], xt, sigma);
            lp += normal_lpdf(y_obs[2 * i + 1], vt, sigma);
        }
        lp
    };
    let exact_lp = eval_exact_lp(&q);
    assert!(
        (compiled_lp - exact_lp).abs() < 1e-10,
        "2D osc compiled vs exact: {compiled_lp:.15} vs {exact_lp:.15}"
    );

    // 4th-order Richardson FD on closed-form exact_lp (accurate to ~1e-13) vs CompiledDensity grad!
    let h = 1e-4;
    for i in 0..q.len() {
        let mut qp1 = q.clone();
        let mut qm1 = q.clone();
        let mut qp2 = q.clone();
        let mut qm2 = q.clone();
        qp1[i] += h;
        qm1[i] -= h;
        qp2[i] += 2.0 * h;
        qm2[i] -= 2.0 * h;
        let exact_g = (-eval_exact_lp(&qp2) + 8.0 * eval_exact_lp(&qp1)
            - 8.0 * eval_exact_lp(&qm1)
            + eval_exact_lp(&qm2))
            / (12.0 * h);
        assert!(
            (grad[i] - exact_g).abs() < 1e-10 * (1.0 + exact_g.abs()),
            "2D osc grad[{i}] vs exact: {:.15} vs {exact_g:.15}",
            grad[i]
        );
    }

    // Non-autonomous forced oscillator exercising explicit `t` in the RHS closure.
    let forced_src = r"
model forced_osc[seq Time, seq State = 2](
    t0: real,
    ts: real[Time],
    y_obs: real[Time, State]
) {
    y_init: real[State] ~ normal(0.0, 2.0)
    omega: positive ~ log_normal(0.3, 0.5)
    amp ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, y| {
        vec_like(
            y,
            y[1],
            -(omega * omega) * y[0] - 0.4 * y[1] + amp * cos(1.5 * t)
        )
    }
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let fm = compile_source(forced_src, &reg, Some("forced_osc")).expect("compile forced");
    let fp = ReducedPosterior::bind(
        compile_plan(&fm, CompileOptions::default()).expect("plan forced"),
        &bound,
    )
    .expect("bind forced");
    let fq = vec![0.5, -0.3, 0.4, 0.8, -0.9];
    let mut fgrad = vec![0.0; fq.len()];
    let Outcome::Finite(forced_compiled_lp) = fp.evaluator().value_grad(&fq, &mut fgrad) else {
        panic!("forced finite");
    };
    let Outcome::Finite(forced_ref_lp) = ref_unconstrained_lp(&fm, &fp, &data, &fq) else {
        panic!("forced ref finite");
    };
    assert!(
        (forced_compiled_lp - forced_ref_lp).abs() < 1e-10 * (1.0 + forced_ref_lp.abs()),
        "forced osc compiled vs ref: {forced_compiled_lp:.15} vs {forced_ref_lp:.15} (rel={:.3e})",
        (forced_compiled_lp - forced_ref_lp).abs() / (1.0 + forced_ref_lp.abs())
    );
    let ffd = central_fd_compiled(&fp, &fq, 1e-5);
    for i in 0..fq.len() {
        assert!(
            (fgrad[i] - ffd[i]).abs() < 1e-7 * (1.0 + ffd[i].abs()),
            "forced osc grad[{i}]: {:.12} vs fd={:.12}",
            fgrad[i],
            ffd[i]
        );
    }
}

/// 2D Lotka-Volterra written as a user closure matches built-in `ode_rk45_lotka_volterra`
/// to `< 1e-12` in BOTH log-density AND every gradient coordinate, and agrees with
/// `RefInterpreter` and central finite differences.
#[test]
#[allow(clippy::too_many_lines)]
fn user_ode_2d_lotka_volterra_matches_builtin_and_ref_and_fd() {
    let reg = ModuleRegistry::new();
    let user_src = r"
model lv_user[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    potential(theta) += normal_lpdf(theta[0], 1, 0.5)
        + normal_lpdf(theta[2], 1, 0.5)
        + normal_lpdf(theta[1], 0.05, 0.05)
        + normal_lpdf(theta[3], 0.05, 0.05)
    z = ode_rk45(z_init, 0.0, ts) with |t, state| {
        vec_like(
            state,
            theta[0] * state[0] - theta[1] * state[0] * state[1],
            theta[3] * state[0] * state[1] - theta[2] * state[1]
        )
    }
    plate k in S {
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }
    }
}
";
    let builtin_src = r"
model lv_builtin[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    potential(theta) += normal_lpdf(theta[0], 1, 0.5)
        + normal_lpdf(theta[2], 1, 0.5)
        + normal_lpdf(theta[1], 0.05, 0.05)
        + normal_lpdf(theta[3], 0.05, 0.05)
    z = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta)
    plate k in S {
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }
    }
}
";

    let m_user = compile_source(user_src, &reg, Some("lv_user")).expect("compile lv_user");
    let m_builtin =
        compile_source(builtin_src, &reg, Some("lv_builtin")).expect("compile lv_builtin");

    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("ts", vec![1.0, 2.0, 3.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8, 77.4, 35.2]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("ts", vec![1.0, 2.0, 3.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8, 77.4, 35.2]);

    let p_user = ReducedPosterior::bind(
        compile_plan(&m_user, CompileOptions::default()).expect("plan lv_user"),
        &bound,
    )
    .expect("bind lv_user");
    let p_builtin = ReducedPosterior::bind(
        compile_plan(&m_builtin, CompileOptions::default()).expect("plan lv_builtin"),
        &bound,
    )
    .expect("bind lv_builtin");

    let draws = [
        vec![-0.5, -3.5, -0.2, -3.6, 3.4, 1.4, -1.2, -1.1],
        vec![-0.6, -3.6, -0.15, -3.7, 3.5, 1.6, -1.3, -1.3],
    ];
    let mut ev_user = p_user.evaluator();
    let mut ev_builtin = p_builtin.evaluator();
    for q in &draws {
        let mut g_user = vec![0.0; q.len()];
        let mut g_builtin = vec![0.0; q.len()];
        let Outcome::Finite(lp_user) = ev_user.value_grad(q, &mut g_user) else {
            panic!("lv_user finite");
        };
        let Outcome::Finite(lp_builtin) = ev_builtin.value_grad(q, &mut g_builtin) else {
            panic!("lv_builtin finite");
        };
        assert!(
            (lp_user - lp_builtin).abs() < 1e-12,
            "LV user vs builtin lp: {lp_user:.15} vs {lp_builtin:.15}"
        );
        for (i, (&gu, &gb)) in g_user.iter().zip(&g_builtin).enumerate() {
            assert!(
                (gu - gb).abs() < 1e-11 * (1.0 + gb.abs()),
                "LV user vs builtin grad[{i}]: {gu:.15} vs {gb:.15}"
            );
        }

        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m_user, &p_user, &data, q) else {
            panic!("lv_user ref finite");
        };
        assert!(
            (lp_user - ref_lp).abs() < 1e-9,
            "LV user compiled vs ref: {lp_user:.15} vs {ref_lp:.15}"
        );

        let fd = central_fd_compiled(&p_user, q, 1e-5);
        for (i, (&ga, &gf)) in g_user.iter().zip(&fd).enumerate() {
            assert!(
                (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
                "LV user grad[{i}] vs FD: {ga:.12} vs {gf:.12}"
            );
        }
    }
}

/// 3D compartment PK model (gut -> central -> peripheral) with nonlinear Michaelis-Menten
/// elimination (exercising division `/` with `AssertPosFinite` guards inside the RHS Jacobian).
#[test]
fn user_ode_3d_compartment_pk_nonlinear_ref_and_fd_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
model pk_3comp[seq Time, seq Comp = 3](
    t0: real,
    ts: real[Time],
    c_obs: real[Time]
) {
    dose: positive ~ log_normal(4.0, 0.3)
    k_a: positive ~ log_normal(0.2, 0.4)
    k_12: positive ~ log_normal(-1.0, 0.4)
    k_21: positive ~ log_normal(-1.2, 0.4)
    v_max: positive ~ log_normal(1.5, 0.4)
    k_m: positive ~ log_normal(2.0, 0.4)
    sigma: positive ~ exponential(1.0)
    y_init = vec_like(zeros(Comp), dose, 0.0, 0.0)
    sol = ode_rk45(y_init, t0, ts) with |t, y| {
        vec_like(
            y,
            -k_a * y[0],
            k_a * y[0] - k_12 * y[1] + k_21 * y[2] - v_max * y[1] / (k_m + y[1]),
            k_12 * y[1] - k_21 * y[2]
        )
    }
    plate i in Time {
        observe c_obs[i] ~ normal(sol[i, 1], sigma)
    }
}
";
    let model = compile_source(src, &reg, Some("pk_3comp")).expect("compile pk_3comp");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan pk_3comp");

    let ts = vec![0.25, 0.5, 1.0, 2.0, 4.0];
    let c_obs = vec![12.0, 20.5, 28.0, 24.0, 14.5];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("c_obs", c_obs.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts)
        .with_reals("c_obs", c_obs);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind pk_3comp");
    let mut ev = post.evaluator();

    let q = vec![4.1, 0.1, -0.9, -1.3, 1.4, 2.1, -0.5];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
        panic!("pk_3comp finite");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("pk_3comp ref finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "3D PK compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15} (rel={:.3e})",
        (compiled_lp - ref_lp).abs() / (1.0 + ref_lp.abs())
    );

    let fd_c = central_fd_compiled(&post, &q, 1e-5);
    let fd_r = central_fd_ref(&model, &post, &data, &q, 1e-5);
    for i in 0..q.len() {
        assert!(
            (grad[i] - fd_c[i]).abs() < 1e-7 * (1.0 + fd_c[i].abs()),
            "3D PK grad[{i}] vs compiled FD: {:.12} vs {:.12}",
            grad[i],
            fd_c[i]
        );
        assert!(
            (grad[i] - fd_r[i]).abs() < 1e-7 * (1.0 + fd_r[i].abs()),
            "3D PK grad[{i}] vs ref FD: {:.12} vs {:.12}",
            grad[i],
            fd_r[i]
        );
    }
}

/// Piecewise non-symbolic RHS using `select` (`CondBranch`) and `abs` exercises the exact
/// `RhsJacobian::ReverseAd` sensitivity path through `CompiledDensity`.
#[test]
fn user_ode_piecewise_select_and_abs_reverse_ad_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
model piecewise_ode[seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time]
) {
    infusion: positive ~ log_normal(0.5, 0.5)
    k_lin: positive ~ log_normal(-0.5, 0.5)
    k_quad: positive ~ log_normal(-1.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, y| {
        vec_like(
            y,
            select(t < 1.0, infusion * pow(1.0 - t, 4.0), 0.0) - k_lin * y[0] - k_quad * abs(y[0]) * y[0]
        )
    }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], sigma)
    }
}
";
    let model = compile_source(src, &reg, Some("piecewise_ode")).expect("compile piecewise");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan piecewise");

    let ts = vec![0.4, 0.8, 1.5, 2.5];
    let y_obs = vec![0.6, 0.9, 0.5, 0.2];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![0.2])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y_obs", y_obs.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![0.2])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts)
        .with_reals("y_obs", y_obs);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind piecewise");
    let q = vec![0.4, -0.6, -1.4, -0.8];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(compiled_lp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("piecewise finite");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("piecewise ref finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "piecewise compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15}"
    );
    let fd = central_fd_compiled(&post, &q, 1e-5);
    for i in 0..q.len() {
        assert!(
            (grad[i] - fd[i]).abs() < 1e-7 * (1.0 + fd[i].abs()),
            "piecewise grad[{i}] vs FD: {:.12} vs {:.12}",
            grad[i],
            fd[i]
        );
    }
}

/// Fast log-decay (`y' = -10 * y * log(y)`) with data-only `y_init` (`active == [false, false]`)
/// exercises non-finite intermediate trial-step recovery and matches exact analytic + `RefInterpreter`.
#[test]
fn user_ode_fast_log_decay_and_inactive_sensitivities_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
model fast_log_decay[seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -10.0 * state[0] * log(state[0]))
    }
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ normal(sol[i, s], sigma)
        }
    }
}
";
    let model = compile_source(src, &reg, Some("fast_log_decay")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let ts = vec![0.05, 0.1, 0.25, 0.5, 1.0];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![4.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y", vec![1.5; ts.len()]);
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![4.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts)
        .with_reals("y", vec![1.5; 5]);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind fast_log_decay");
    let q = vec![-1.2];
    let mut grad = vec![0.0; 1];
    let Outcome::Finite(compiled_lp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("fast_log_decay finite");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("fast_log_decay ref finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-10 * (1.0 + ref_lp.abs()),
        "fast_log_decay compiled vs ref: {compiled_lp:.15} vs {ref_lp:.15} (rel={:.3e})",
        (compiled_lp - ref_lp).abs() / (1.0 + ref_lp.abs())
    );
}

/// Graceful error handling (no panics, no silent NaNs, zeroed gradients on rejection):
/// - Finite-time blowup (`y' = y^2`, blows up before `t = 2.0`)
/// - Extreme stiff divergence / overflow (`y' = 1e4 * y` over `t = 1.0`)
/// - Domain singularity at `t0` (`y' = log(y)` with `y0 < 0`)
/// - Stiff `ode_bdf` user closure rejected loudly at bind time
/// - Invalid time grid (`ts` decreasing or `< t0`) rejected loudly at bind time
/// - Direct IR 6-arg `ode_rk45.user:0` tolerance propagation (tight tol -> `< 1e-10` FD parity,
///   tiny `max_steps` -> clean `OutsideSupport`, invalid tolerances -> clean bind error)
#[test]
#[allow(clippy::too_many_lines)]
fn user_ode_graceful_error_handling_stiff_rejection_and_tolerance_propagation() {
    let reg = ModuleRegistry::new();

    // 1. Finite-time blowup: y' = y^2 with y0 = exp(u) > 0.5 blows up at t = 1/y0 < 2.0.
    let blowup_src = r"
model blowup[seq Time, seq State = 1](t0: real, ts: real[Time], y_obs: real[Time]) {
    y0: positive[State] ~ log_normal(0.0, 1.0)
    sol = ode_rk45(y0, t0, ts) with |t, y| { vec_like(y, y[0] * y[0]) }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], 1.0)
    }
}
";
    let m_bu = compile_source(blowup_src, &reg, Some("blowup")).expect("compile blowup");
    let b_bu = BoundData::new()
        .with_dim("Time", 1)
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![2.0])
        .with_reals("y_obs", vec![1.0]);
    let p_bu = ReducedPosterior::bind(
        compile_plan(&m_bu, CompileOptions::default()).expect("plan blowup"),
        &b_bu,
    )
    .expect("bind blowup");
    let mut ev_bu = p_bu.evaluator();
    // y0 = exp(0.0) = 1.0 -> blows up at t = 1.0 < 2.0.
    let mut grad = vec![99.0];
    let out = ev_bu.value_grad(&[0.0], &mut grad);
    assert_eq!(out, Outcome::OutsideSupport);
    assert_eq!(grad, vec![0.0]);
    // y0 = exp(-1.5) ~= 0.223 -> blows up at t ~= 4.48 > 2.0, so t = 2.0 is finite!
    let mut grad_ok = vec![0.0];
    assert!(matches!(
        ev_bu.value_grad(&[-1.5], &mut grad_ok),
        Outcome::Finite(v) if v.is_finite()
    ));

    // 2. Extreme stiff/explosive divergence: y' = rate * y with rate = 1e4 overflows exp(1e4).
    let stiff_div_src = r"
model stiff_div[seq Time, seq State = 1](t0: real, ts: real[Time], y_obs: real[Time]) {
    rate ~ normal(0.0, 1.0)
    y0: real[State] ~ normal(1.0, 1.0)
    sol = ode_rk45(y0, t0, ts) with |t, y| { vec_like(y, rate * y[0]) }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], 1.0)
    }
}
";
    let m_sd = compile_source(stiff_div_src, &reg, Some("stiff_div")).expect("compile stiff_div");
    let b_sd = BoundData::new()
        .with_dim("Time", 1)
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0])
        .with_reals("y_obs", vec![1.0]);
    let p_sd = ReducedPosterior::bind(
        compile_plan(&m_sd, CompileOptions::default()).expect("plan stiff_div"),
        &b_sd,
    )
    .expect("bind stiff_div");
    let mut ev_sd = p_sd.evaluator();
    let mut g_sd = vec![42.0, 42.0];
    assert_eq!(
        ev_sd.value_grad(&[1.0e4, 1.0], &mut g_sd),
        Outcome::OutsideSupport
    );
    assert_eq!(g_sd, vec![0.0, 0.0]);
    // Extreme negative stiffness (-1e7) exhausts step budget cleanly without panic or NaN.
    let mut g_neg = vec![42.0, 42.0];
    assert_eq!(
        ev_sd.value_grad(&[-1.0e7, 1.0], &mut g_neg),
        Outcome::OutsideSupport
    );
    assert_eq!(g_neg, vec![0.0, 0.0]);

    // 3. Domain singularity at t0: y' = log(y[0]) with y0 < 0 -> OutsideSupport, zeroed grad.
    let dom_src = r"
model dom_ode[seq Time, seq State = 1](t0: real, ts: real[Time], y_obs: real[Time]) {
    y0: real[State] ~ normal(2.0, 1.0)
    sol = ode_rk45(y0, t0, ts) with |t, y| { vec_like(y, log(y[0])) }
    plate i in Time {
        observe y_obs[i] ~ normal(sol[i, 0], 1.0)
    }
}
";
    let m_dom = compile_source(dom_src, &reg, Some("dom_ode")).expect("compile dom_ode");
    let p_dom = ReducedPosterior::bind(
        compile_plan(&m_dom, CompileOptions::default()).expect("plan dom_ode"),
        &b_sd,
    )
    .expect("bind dom_ode");
    let mut g_dom = vec![7.0];
    assert_eq!(
        p_dom.evaluator().value_grad(&[-0.5], &mut g_dom),
        Outcome::OutsideSupport
    );
    assert_eq!(g_dom, vec![0.0]);

    // 4. Stiff user `ode_bdf` now compiles natively to BDF1–BDF5 with exact forward sensitivities
    //    and matches `RefInterpreter` and central FD gradients.
    let bdf_src = r"
model stiff_bdf[seq Time, seq State = 2](y_init: real[State], t0: real, ts: real[Time], y: real[Time]) {
    k: positive ~ exponential(1.0)
    sol = ode_bdf(y_init, t0, ts) with |t, y| { vec_like(y, -k * y[0], k * y[0] - 0.01 * y[1]) }
    plate i in Time {
        observe y[i] ~ normal(sol[i, 0] + sol[i, 1], 1.0)
    }
}
";
    let m_bdf = compile_source(bdf_src, &reg, Some("stiff_bdf")).expect("compile stiff_bdf");
    let plan_bdf = compile_plan(&m_bdf, CompileOptions::default()).expect("plan stiff_bdf");
    let b_bdf = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("y", vec![0.8, 0.5]);
    let d_bdf = DataEnv::new()
        .with_dim("Time", 2)
        .with_reals("y_init", vec![1.0, 0.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("y", vec![0.8, 0.5]);
    let p_bdf = ReducedPosterior::bind(plan_bdf, &b_bdf).expect("bind stiff ode_bdf.user:*");
    let q_bdf = vec![4.0_f64.ln()]; // k = 4.0 (400x stiffness ratio vs 0.01)
    let mut g_bdf = vec![0.0];
    let Outcome::Finite(lp_bdf) = p_bdf.evaluator().value_grad(&q_bdf, &mut g_bdf) else {
        panic!("expected finite stiff ode_bdf lp");
    };
    let Outcome::Finite(ref_bdf) = ref_unconstrained_lp(&m_bdf, &p_bdf, &d_bdf, &q_bdf) else {
        panic!("expected finite stiff ode_bdf ref lp");
    };
    assert!(
        (lp_bdf - ref_bdf).abs() < 1e-10 * (1.0 + ref_bdf.abs()),
        "stiff ode_bdf compiled vs ref: {lp_bdf:.15} vs {ref_bdf:.15}"
    );
    let fd_bdf = central_fd_compiled(&p_bdf, &q_bdf, 1e-5);
    assert!(
        (g_bdf[0] - fd_bdf[0]).abs() < 1e-7 * (1.0 + fd_bdf[0].abs()),
        "stiff ode_bdf grad: {:.12} vs fd={:.12}",
        g_bdf[0],
        fd_bdf[0]
    );

    // 5. Invalid time grids rejected loudly at bind time.
    let plan_dom = compile_plan(&m_dom, CompileOptions::default()).expect("plan dom");
    let bad_ts_decreasing = BoundData::new()
        .with_dim("Time", 2)
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![1.0, 0.5])
        .with_reals("y_obs", vec![1.0, 1.0]);
    assert!(ReducedPosterior::bind(plan_dom.clone(), &bad_ts_decreasing).is_err());
    let bad_ts_before_t0 = BoundData::new()
        .with_dim("Time", 1)
        .with_reals("t0", vec![1.0])
        .with_reals("ts", vec![0.5])
        .with_reals("y_obs", vec![1.0]);
    assert!(ReducedPosterior::bind(plan_dom, &bad_ts_before_t0).is_err());

    // 6. 6-arg tolerance propagation on `ode_rk45.user:*` via `CompiledPlan::post_constrained`:
    //    tight tolerances (`1e-13, 1e-14, 200_000`) achieve `< 1e-10` 4th-order central FD parity,
    //    tiny `max_steps = 1` returns `OutsideSupport` with zeroed grad (no panic / no NaN),
    //    and invalid tolerances (`rtol <= 0`, `atol <= 0`, `max_steps = 0`, fractional `max_steps`)
    //    are rejected loudly at bind time.
    let lv_src = r"
model lv_6arg[N, seq S = 2, seq P = 4](ts: real[N], y_init: positive[S], y: positive[N, S]) {
    theta: positive[P] ~ log_normal(-1.0, 1.0)
    z_init: positive[S] ~ log_normal(2.0, 1.0)
    sigma: positive ~ exponential(1.0)
    z = ode_rk45(z_init, 0.0, ts) with |t, state| {
        vec_like(
            state,
            theta[0] * state[0] - theta[1] * state[0] * state[1],
            theta[3] * state[0] * state[1] - theta[2] * state[1]
        )
    }
    plate n in N {
        plate k in S {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma)
        }
    }
}
";
    let m_lv = compile_source(lv_src, &reg, Some("lv_6arg")).expect("compile lv_6arg");
    let base_plan = compile_plan(
        &m_lv,
        CompileOptions {
            optimize: 0,
            ..CompileOptions::default()
        },
    )
    .expect("plan lv_6arg");
    let lv_bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("ts", vec![1.0, 2.0, 3.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8, 77.4, 35.2]);

    let with_user_ode_tols = |plan: &CompiledPlan, rtol: f64, atol: f64, max_steps: f64| {
        let mut p = plan.clone();
        let sp = SourceSpan::SYNTHETIC;
        let rel_tol_expr = p.post_constrained.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(rtol)),
                dims: Vec::new(),
            },
            sp,
        );
        let abs_tol_expr = p.post_constrained.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(atol)),
                dims: Vec::new(),
            },
            sp,
        );
        let max_steps_expr = p.post_constrained.exprs.push(
            ExprKind::Atom {
                atom: Atom::Const(Literal::Real(max_steps)),
                dims: Vec::new(),
            },
            sp,
        );
        let mut patched = false;
        for dv in &mut p.post_constrained.deterministic_vars {
            if let Some(init_id) = dv.init
                && let Some(ExprKind::Call { kernel, args }) = p
                    .post_constrained
                    .exprs
                    .get(init_id)
                    .map(|n| &n.kind)
                    .cloned()
                && parse_user_ode_kernel(&kernel.0).is_some()
            {
                let mut new_args = args;
                new_args.extend([rel_tol_expr, abs_tol_expr, max_steps_expr]);
                let new_id = p.post_constrained.exprs.push(
                    ExprKind::Call {
                        kernel,
                        args: new_args,
                    },
                    sp,
                );
                dv.init = Some(new_id);
                patched = true;
            }
        }
        assert!(patched, "expected user ODE call in plan.post_constrained");
        p.pre_density = p.post_constrained.clone();
        p
    };

    // Tight tolerances (`optimize: 0` uses constrained coordinates): 4th-order central FD matches
    // analytic gradient to < 1e-10!
    let p_tight = ReducedPosterior::bind(
        with_user_ode_tols(&base_plan, 1e-13, 1e-14, 200_000.0),
        &lv_bound,
    )
    .expect("bind tight 6-arg");
    let q_lv = vec![0.55, 0.028, 0.84, 0.026, 30.0, 4.0, 0.25];
    let mut g_tight = vec![0.0; q_lv.len()];
    let out_tight = p_tight.evaluator().value_grad(&q_lv, &mut g_tight);
    let Outcome::Finite(lp_tight) = out_tight else {
        panic!("tight 6-arg expected Finite, got {out_tight:?}");
    };
    assert!(lp_tight.is_finite());
    let mut ev_t = p_tight.evaluator();
    let mut dummy = vec![0.0; q_lv.len()];
    for i in 0..q_lv.len() {
        let hi = 5e-4 * q_lv[i].abs().clamp(1e-2, 1.0);
        let mut qp1 = q_lv.clone();
        let mut qm1 = q_lv.clone();
        let mut qp2 = q_lv.clone();
        let mut qm2 = q_lv.clone();
        qp1[i] += hi;
        qm1[i] -= hi;
        qp2[i] += 2.0 * hi;
        qm2[i] -= 2.0 * hi;
        let (Outcome::Finite(p2), Outcome::Finite(p1), Outcome::Finite(m1), Outcome::Finite(m2)) = (
            ev_t.value_grad(&qp2, &mut dummy),
            ev_t.value_grad(&qp1, &mut dummy),
            ev_t.value_grad(&qm1, &mut dummy),
            ev_t.value_grad(&qm2, &mut dummy),
        ) else {
            panic!("tight FD eval failed");
        };
        let fd4 = (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * hi);
        assert!(
            (g_tight[i] - fd4).abs() < 1e-10 * (1.0 + fd4.abs()),
            "LV tight 6-arg coord {i}: grad={:.14} fd4={fd4:.14}",
            g_tight[i]
        );
    }

    // Tiny max_steps = 1: graceful OutsideSupport with zeroed grad.
    let p_tiny =
        ReducedPosterior::bind(with_user_ode_tols(&base_plan, 1e-10, 1e-12, 1.0), &lv_bound)
            .expect("bind tiny max_steps");
    let mut g_tiny = vec![123.0; q_lv.len()];
    assert_eq!(
        p_tiny.evaluator().value_grad(&q_lv, &mut g_tiny),
        Outcome::OutsideSupport
    );
    assert_eq!(g_tiny, vec![0.0; q_lv.len()]);

    // Invalid tolerances rejected cleanly at bind time.
    for (rtol, atol, ms) in [
        (0.0, 1e-12, 1000.0),
        (-1e-6, 1e-12, 1000.0),
        (1e-6, 0.0, 1000.0),
        (1e-6, -1e-12, 1000.0),
        (1e-6, 1e-12, 0.0),
        (1e-6, 1e-12, -5.0),
        (1e-6, 1e-12, 1.5),
    ] {
        assert!(
            ReducedPosterior::bind(with_user_ode_tols(&base_plan, rtol, atol, ms), &lv_bound)
                .is_err(),
            "expected bind rejection for (rtol={rtol}, atol={atol}, max_steps={ms})"
        );
    }
}

/// Plate-indexed user ODE (`ode_rk45` inside `plate g in Group` capturing `k[g]`) and
/// custom function + custom dist + user ODE (`corpus.custom_ext` pattern) compile and match
/// `RefInterpreter` and central FD gradients.
#[test]
#[allow(clippy::too_many_lines)]
fn user_ode_custom_fn_dist_and_plated_capture_parity() {
    let reg = ModuleRegistry::new();
    let src = r"
fn shift_lin(x: real, b: real) -> real {
    return x + b
}

dist shifted_gauss(mu: real, sigma: real) |y| {
    return -0.5 * square((y - mu) / sigma) - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model custom_fn_dist_ode[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    offset ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(
            state,
            theta[0] * state[0] - theta[1] * state[0] * state[1],
            theta[3] * state[0] * state[1] - theta[2] * state[1]
        )
    }
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ shifted_gauss(shift_lin(sol[i, s], offset), sigma)
        }
    }
}
";
    let model = compile_source(src, &reg, Some("custom_fn_dist_ode")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let ts = vec![1.0, 2.0, 3.0];
    let y = vec![47.2, 6.1, 70.2, 9.8, 77.4, 35.2];
    let bound = BoundData::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts.clone())
        .with_reals("y", y.clone());
    let data = DataEnv::new()
        .with_dim("Time", ts.len())
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", ts)
        .with_reals("y", y);
    let post = ReducedPosterior::bind(plan, &bound).expect("bind custom_fn_dist_ode");
    let q = vec![-0.6, -3.6, -0.2, -3.65, 0.25, -0.5];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(clp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("custom_fn_dist_ode finite");
    };
    let Outcome::Finite(rlp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("custom_fn_dist_ode ref finite");
    };
    assert!(
        (clp - rlp).abs() < 1e-9 * (1.0 + rlp.abs()),
        "custom_fn_dist_ode compiled vs ref: {clp:.15} vs {rlp:.15} (rel={:.3e})",
        (clp - rlp).abs() / (1.0 + rlp.abs())
    );
    let fd = central_fd_compiled(&post, &q, 1e-5);
    for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
            "custom_fn_dist_ode grad[{i}]: {ga:.12} vs fd={gf:.12}"
        );
    }

    // Plated user ODE: `ode_rk45` inside `plate g in Group` capturing plate-indexed `k[g]`.
    let plated_src = r"
model plated_ode[Group, seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Group, Time]
) {
    k: positive[Group] ~ log_normal(-0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    plate g in Group {
        sol_g = ode_rk45(y_init, t0, ts) with |t, s| {
            vec_like(s, -k[g] * s[0])
        }
        plate i in Time {
            observe y_obs[g, i] ~ normal(sol_g[i, 0], sigma)
        }
    }
}
";
    let m_pl = compile_source(plated_src, &reg, Some("plated_ode")).expect("compile plated_ode");
    let p_pl = ReducedPosterior::bind(
        compile_plan(&m_pl, CompileOptions::default()).expect("plan plated_ode"),
        &BoundData::new()
            .with_dim("Group", 2)
            .with_dim("Time", 3)
            .with_reals("y_init", vec![2.0])
            .with_reals("t0", vec![0.0])
            .with_reals("ts", vec![0.5, 1.0, 2.0])
            .with_reals("y_obs", vec![1.5, 1.1, 0.6, 1.2, 0.7, 0.25]),
    )
    .expect("bind plated_ode");
    let d_pl = DataEnv::new()
        .with_dim("Group", 2)
        .with_dim("Time", 3)
        .with_reals("y_init", vec![2.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("y_obs", vec![1.5, 1.1, 0.6, 1.2, 0.7, 0.25]);
    let q_pl = vec![-0.7, 0.1, -1.0];
    let mut g_pl = vec![0.0; q_pl.len()];
    let Outcome::Finite(pl_c) = p_pl.evaluator().value_grad(&q_pl, &mut g_pl) else {
        panic!("plated_ode finite");
    };
    let Outcome::Finite(pl_r) = ref_unconstrained_lp(&m_pl, &p_pl, &d_pl, &q_pl) else {
        panic!("plated_ode ref finite");
    };
    assert!(
        (pl_c - pl_r).abs() < 1e-10 * (1.0 + pl_r.abs()),
        "plated_ode compiled vs ref: {pl_c:.15} vs {pl_r:.15}"
    );
    let fd_pl = central_fd_compiled(&p_pl, &q_pl, 1e-5);
    for (i, (&ga, &gf)) in g_pl.iter().zip(&fd_pl).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "plated_ode grad[{i}]: {ga:.12} vs fd={gf:.12}"
        );
    }
}

/// Pass 4 (`logquad`) must NOT eliminate a hierarchical latent `alpha[j] ~ normal(mu, tau)`
/// that is directly observed AND also referenced only inside an `ode_rk45.user:*` RHS closure.
#[test]
fn pass4_skips_latent_referenced_only_inside_user_ode_rhs() {
    let reg = ModuleRegistry::new();
    let src = r"
model pass4_ode_guard[G, N, seq Time, seq State = 1](
    g: index[G][N],
    y_direct: real[N],
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_ode: real[Time]
) {
    mu ~ normal(0.0, 1.0)
    tau: positive ~ half_normal(1.0)
    sigma_d: positive ~ half_normal(1.0)
    sigma_ode: positive ~ half_normal(1.0)
    plate j in G {
        alpha[j] ~ normal(mu, tau)
    }
    plate i in N {
        observe y_direct[i] ~ normal(alpha[g[i]], sigma_d)
    }
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -exp(sum(alpha)) * state[0])
    }
    plate k in Time {
        observe y_ode[k] ~ normal(sol[k, 0], sigma_ode)
    }
}
";
    let model = compile_source(src, &reg, Some("pass4_ode_guard")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert!(
        plan.eliminations.is_empty() && plan.multi_obs_eliminations.is_empty(),
        "Pass 4 must skip eliminating `alpha` when referenced in UserOdeDef::rhs"
    );
    assert!(
        !plan.post_constrained.user_odes.is_empty(),
        "Density<Constrained> must carry UserOdeDef metadata"
    );

    let bound = BoundData::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_dim("Time", 3)
        .with_ints("g", vec![0, 0, 1, 1])
        .with_reals("y_direct", vec![-0.4, -0.6, 0.2, 0.1])
        .with_reals("y_init", vec![2.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("y_ode", vec![1.5, 1.1, 0.6]);
    let data = DataEnv::new()
        .with_dim("G", 2)
        .with_dim("N", 4)
        .with_dim("Time", 3)
        .with_ints("g", vec![0, 0, 1, 1])
        .with_reals("y_direct", vec![-0.4, -0.6, 0.2, 0.1])
        .with_reals("y_init", vec![2.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("y_ode", vec![1.5, 1.1, 0.6]);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind pass4_ode_guard");
    // q = [mu, log(tau), log(sigma_d), log(sigma_ode), z_alpha[0], z_alpha[1]]
    // Pass 5 non-centers `alpha[0..G]` with scale `tau = exp(q[1])`, contributing
    // `G * ln(tau) = 2 * q[1]` to the reference density Jacobian.
    let q = vec![0.1, -0.3, -0.5, -0.4, -0.5, 0.2];
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(clp) = post.evaluator().value_grad(&q, &mut grad) else {
        panic!("pass4_ode_guard finite");
    };
    let Outcome::Finite(rlp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("pass4_ode_guard ref finite");
    };
    let nc_jac = 2.0 * q[1];
    assert!(
        (clp - (rlp + nc_jac)).abs() < 1e-10 * (1.0 + (rlp + nc_jac).abs()),
        "pass4_ode_guard compiled vs ref+nc_jac: {clp:.15} vs {:.15}",
        rlp + nc_jac
    );
    let fd = central_fd_compiled(&post, &q, 1e-5);
    for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-7 * (1.0 + gf.abs()),
            "pass4_ode_guard grad[{i}]: {ga:.12} vs fd={gf:.12}"
        );
    }
}

/// Regression (#301 Re-Check C): `ModelGraph` (`runtime/model_graph.rs`) must capture slot
/// dependencies from `UserOdeDef::rhs` in `lower_call`, `expr_references_var`, and
/// `collect_direct_vars`, preserve the 2D `[Time, State]` ODE shape, keep the likelihood factor
/// for `mu = sol + offset_data`, and refuse to certify bogus Schur elimination blocks on `a`.
#[test]
#[allow(clippy::too_many_lines)]
fn model_graph_tracks_user_ode_rhs_deps_blocks_bogus_schur_and_keeps_likelihood_factor() {
    let reg = ModuleRegistry::new();

    // Case 1: `a` is ONLY referenced inside `ode_rk45.user:*` RHS (`sum(a)`), and the likelihood
    // uses `mu = sol + offset_data` with constant `sigma = 1.0`. Without RHS dependency tracking,
    // `sol` has empty deps and `mu = sol + offset_data` silently drops the likelihood factor!
    let src_mu = r"
model mg_ode_mu[G, seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    offset_data: real[Time, State],
    y_obs: real[Time, State]
) {
    plate j in G {
        a[j] ~ normal(0.0, 2.0)
    }
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -exp(sum(a)) * state[0])
    }
    mu = sol + offset_data
    plate i in Time {
        plate s in State {
            observe y_obs[i, s] ~ normal(mu[i, s], 1.0)
        }
    }
}
";
    let model_mu = compile_source(src_mu, &reg, Some("mg_ode_mu")).expect("compile mg_ode_mu");
    let plan_mu = compile_plan(&model_mu, CompileOptions::default()).expect("plan mg_ode_mu");
    let bound_mu = BoundData::new()
        .with_dim("G", 3)
        .with_dim("Time", 3)
        .with_reals("y_init", vec![2.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0, 2.0])
        .with_reals("offset_data", vec![0.1, 0.2, 0.3])
        .with_reals("y_obs", vec![1.6, 1.3, 0.9]);
    let post_mu = ReducedPosterior::bind(plan_mu, &bound_mu).expect("bind mg_ode_mu");
    let mg_mu = post_mu
        .build_model_graph(&bound_mu, "num")
        .expect("build_model_graph for mg_ode_mu");

    let a_block = mg_mu
        .graph
        .blocks()
        .iter()
        .find(|b| b.name == "a")
        .expect("block `a` in ModelGraph");
    let a_slots: std::collections::BTreeSet<usize> = a_block.slots().collect();
    assert_eq!(a_slots.len(), 3);

    // Schur must NOT eliminate `a` because `a` enters the nonlinear ODE RHS.
    assert!(
        mg_mu
            .schur_blocks
            .iter()
            .all(|sb| sb.elim_coords.iter().all(|c| !a_slots.contains(c))),
        "Schur must not eliminate `a` used in UserOdeDef::rhs: {:?}",
        mg_mu.schur_blocks
    );

    // The `mu = sol + offset_data` likelihood must survive as OpaqueLeaf factors depending on ALL
    // slots of `a` (not silently dropped!).
    let opaque_ode_factors: Vec<_> = mg_mu
        .graph
        .factors()
        .iter()
        .filter(|f| {
            matches!(f.kind, numenomics_ir::graph::FactorKind::OpaqueLeaf(_))
                && a_slots.iter().all(|s| f.slots.contains(s))
        })
        .collect();
    assert_eq!(
        opaque_ode_factors.len(),
        3,
        "expected 3 OpaqueLeaf likelihood factors (one per time point) depending on all `a` slots, got {}",
        opaque_ode_factors.len()
    );

    // Case 2: `a` ALSO has a direct conjugate Gaussian observation (`observe y_dir ~ normal(a, 1)`)
    // plus the ODE observation via `sum(a)` in `UserOdeDef::rhs`. Neither Pass 4 nor ModelGraph
    // Schur may eliminate `a`!
    let src_schur = r"
model mg_ode_schur[G, N, seq Time, seq State = 1](
    g: index[G][N],
    y_dir: real[N],
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y_obs: real[Time]
) {
    mu ~ normal(0.0, 2.0)
    plate j in G {
        a[j] ~ normal(mu, 1.0)
    }
    plate i in N {
        observe y_dir[i] ~ normal(a[g[i]], 1.0)
    }
    sol = ode_rk45(y_init, t0, ts) with |t, state| {
        vec_like(state, -exp(sum(a)) * state[0])
    }
    plate k in Time {
        observe y_obs[k] ~ normal(sol[k, 0], 1.0)
    }
}
";
    let model_sc =
        compile_source(src_schur, &reg, Some("mg_ode_schur")).expect("compile mg_ode_schur");
    let plan_sc = compile_plan(&model_sc, CompileOptions::default()).expect("plan mg_ode_schur");
    assert!(plan_sc.eliminations.is_empty());
    let bound_sc = BoundData::new()
        .with_dim("G", 3)
        .with_dim("N", 6)
        .with_dim("Time", 2)
        .with_ints("g", vec![0, 0, 1, 1, 2, 2])
        .with_reals("y_dir", vec![0.1, -0.2, 0.3, 0.2, -0.1, 0.0])
        .with_reals("y_init", vec![2.0])
        .with_reals("t0", vec![0.0])
        .with_reals("ts", vec![0.5, 1.0])
        .with_reals("y_obs", vec![1.5, 1.1]);
    let post_sc = ReducedPosterior::bind(plan_sc, &bound_sc).expect("bind mg_ode_schur");
    let mg_sc = post_sc
        .build_model_graph(&bound_sc, "num")
        .expect("build_model_graph for mg_ode_schur");

    let a_block_sc = mg_sc
        .graph
        .blocks()
        .iter()
        .find(|b| b.name == "a")
        .expect("block `a` in mg_ode_schur");
    let a_slots_sc: std::collections::BTreeSet<usize> = a_block_sc.slots().collect();
    assert!(
        mg_sc
            .schur_blocks
            .iter()
            .all(|sb| sb.elim_coords.iter().all(|c| !a_slots_sc.contains(c))),
        "ModelGraph Schur must NOT eliminate `a` when `a` enters UserOdeDef::rhs: {:?}",
        mg_sc.schur_blocks
    );
    assert!(
        mg_sc.graph.factors().iter().any(|f| {
            matches!(f.kind, numenomics_ir::graph::FactorKind::OpaqueLeaf(_))
                && a_slots_sc.iter().all(|s| f.slots.contains(s))
        }),
        "expected OpaqueLeaf ODE factor referencing all slots of `a`"
    );
}
