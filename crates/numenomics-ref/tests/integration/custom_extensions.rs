//! Custom extensibility conformance suite:
//! 1. Pure user-defined `fn` (same-file, cross-module import, inside `plate`, recursion & purity rejection).
//! 2. User-defined custom `dist` (`bayesfam`-style `logit_normal` with `~`, `observe`, `| weight`, `| mi`).
//! 3. User-defined symbolic ODE RHS (`ode_rk45` Lotka-Volterra & stiff `ode_bdf` 2-pool).
//! 4. Comment-preserving canonical formatter with strict idempotence and hash parity.

use numenomics_model::{FileId, Outcome};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source, parse_file};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn expect_finite(outcome: Outcome, label: &str) -> f64 {
    match outcome {
        Outcome::Finite(v) => v,
        other => panic!("{label}: expected Finite, got {other:?}"),
    }
}

fn normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * z * z - sigma.ln() - 0.5 * TAU.ln()
}

fn exp_logpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

fn logit_normal_logpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y / (1.0 - y)).ln();
    -0.5 * ((z - mu) / sigma).powi(2) - sigma.ln() - 0.5 * TAU.ln() - y.ln() - (-y).ln_1p()
}

/// Exact matrix exponential `exp(t * A) * y0` for a 2×2 matrix `[a00, a01, a10, a11]`
/// with distinct real eigenvalues.
fn exact_linear2_exp(mat: [f64; 4], y0: [f64; 2], t: f64) -> [f64; 2] {
    let [a00, a01, a10, a11] = mat;
    let trace = a00 + a11;
    let disc = ((a00 - a11).powi(2) + 4.0 * a01 * a10).sqrt();
    let l1 = f64::midpoint(trace, disc);
    let l2 = 0.5 * (trace - disc);
    let e1 = (l1 * t).exp();
    let e2 = (l2 * t).exp();
    let c0 = (l1 * e2 - l2 * e1) / (l1 - l2);
    let c1 = (e1 - e2) / (l1 - l2);
    [
        (c0 + c1 * a00) * y0[0] + (c1 * a01) * y0[1],
        (c1 * a10) * y0[0] + (c0 + c1 * a11) * y0[1],
    ]
}

fn check_roundtrip_and_compile(
    src: &str,
    registry: &ModuleRegistry,
    entry: Option<&str>,
) -> numenomics_model::Model {
    let m1 = compile_source(src, registry, entry).expect("compile original");
    let fmt1 = format_source(src).expect("format pass 1");
    let fmt2 = format_source(&fmt1).expect("format pass 2");
    assert_eq!(fmt1, fmt2, "formatter must be strictly idempotent");
    let m2 = compile_source(&fmt1, registry, entry).expect("compile formatted");
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "formatter round-trip must preserve Model::content_hash()"
    );
    m1
}

// ============================================================================
// 1. Pure User-Defined Functions (`fn`) + Cross-Module Imports + Cycles
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn custom_fn_and_cross_module_import() {
    let lib_src = r"
module math.transforms

fn scaled_logit(x: real, s: real) -> real {
    z = logit(x)
    return z / s
}
";
    let main_src = r"
import math.transforms as tx

fn shift_and_scale(u, offset) {
    tx.scaled_logit(u, 2.0) + offset
}

model fn_demo[Obs](p: real[Obs], y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in Obs {
        eta = shift_and_scale(p[i], mu)
        observe y[i] ~ normal(eta, sigma)
    }
    emit offset_check = tx.scaled_logit(0.75, 1.5)
}
";
    let mut reg = ModuleRegistry::new();
    reg.register(parse_file(lib_src, FileId(1)).expect("parse lib"));

    let model = check_roundtrip_and_compile(main_src, &reg, Some("fn_demo"));
    let p = vec![0.2, 0.5, 0.8];
    let y = vec![-0.4, 0.3, 1.1];
    let mu = 0.25_f64;
    let sigma = 0.6_f64;

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), p.len())]),
        reals: BTreeMap::from([("p".into(), p.clone()), ("y".into(), y.clone())]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("mu".into(), vec![mu]), ("sigma".into(), vec![sigma])]),
        discrete: BTreeMap::new(),
    };

    let interp = RefInterpreter::new(&model);
    let lp = expect_finite(interp.eval_log_density(&data, &params), "fn_demo");
    let mut expected = normal_logpdf(mu, 0.0, 2.0) + exp_logpdf(sigma, 1.0);
    for (&pi, &yi) in p.iter().zip(&y) {
        let eta = (pi / (1.0 - pi)).ln() / 2.0 + mu;
        expected += normal_logpdf(yi, eta, sigma);
    }
    assert_close(lp, expected, 1e-12, "fn_demo log-density");

    let emits = interp.eval_emits(&data, &params).expect("fn_demo emits");
    assert_close(
        emits["offset_check"][0],
        (0.75_f64 / 0.25_f64).ln() / 1.5,
        1e-12,
        "fn_demo emit",
    );

    // Direct self-recursion must be rejected cleanly.
    let direct_rec = r"
fn loop_fn(x: real) -> real {
    return loop_fn(x)
}

model bad(y: real) {
    observe y ~ normal(loop_fn(0.0), 1.0)
}
";
    let err = compile_source(direct_rec, &reg, Some("bad")).expect_err("must reject recursion");
    assert!(
        matches!(err, CompileError::Lower(_)),
        "unexpected error: {err:?}"
    );

    // Mutual recursion cycle must be rejected cleanly.
    let mutual_rec = r"
fn ping(x: real) -> real {
    return pong(x)
}

fn pong(x: real) -> real {
    return ping(x)
}

model bad_mutual(y: real) {
    observe y ~ normal(ping(0.0), 1.0)
}
";
    let err =
        compile_source(mutual_rec, &reg, Some("bad_mutual")).expect_err("must reject mutual cycle");
    assert!(
        matches!(err, CompileError::Lower(_)),
        "unexpected error: {err:?}"
    );

    // Pure `fn` must reject stochastic `observe` and `~`.
    let impure_obs = r"
fn bad_obs(x: real) -> real {
    observe x ~ normal(0.0, 1.0)
    return x
}
model m(y: real) {
    observe y ~ normal(bad_obs(0.0), 1.0)
}
";
    assert!(compile_source(impure_obs, &reg, Some("m")).is_err());

    let impure_sample = r"
fn bad_sample(x: real) -> real {
    z ~ normal(x, 1.0)
    return z
}
model m(y: real) {
    observe y ~ normal(bad_sample(0.0), 1.0)
}
";
    assert!(compile_source(impure_sample, &reg, Some("m")).is_err());
}

// ============================================================================
// 2. Custom `dist` (`bayesfam`-style `logit_normal`) + Modifiers
// ============================================================================

#[test]
fn custom_dist_bayesfam_logit_normal_and_modifiers() {
    let lib_src = r"
module bayesfam.custom

dist logit_normal(mu: real, sigma: real) |y| {
    z = logit(y)
    return -0.5 * ((z - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793) - log(y) - log1p(-y)
}
";
    let main_src = r"
import bayesfam.custom as bf

model logit_norm_demo[Obs](
    y: real[Obs],
    w: real[Obs],
    miss: bool[Obs]
) {
    mu ~ normal(0.0, 3.0)
    sigma: positive ~ exponential(1.0)
    p: unit ~ bf.logit_normal(mu, sigma)
    plate i in Obs {
        observe y[i] ~ bf.logit_normal(p, sigma) | weight(w[i])
        observe y[i] ~ bf.logit_normal(mu, sigma) | mi(miss[i])
    }
}
";
    let mut reg = ModuleRegistry::new();
    reg.register(parse_file(lib_src, FileId(2)).expect("parse bayesfam lib"));

    let model = check_roundtrip_and_compile(main_src, &reg, Some("logit_norm_demo"));
    let y = vec![0.15, 0.45, 0.82];
    let w = vec![2.0, 0.5, 1.25];
    let miss = vec![0_i64, 1_i64, 0_i64];
    let mu = -0.3_f64;
    let sigma = 0.7_f64;
    let p = 0.6_f64;

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), y.len())]),
        reals: BTreeMap::from([("y".into(), y.clone()), ("w".into(), w.clone())]),
        ints: BTreeMap::from([("miss".into(), miss.clone())]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("mu".into(), vec![mu]),
            ("sigma".into(), vec![sigma]),
            ("p".into(), vec![p]),
        ]),
        discrete: BTreeMap::new(),
    };

    let interp = RefInterpreter::new(&model);
    let lp = expect_finite(interp.eval_log_density(&data, &params), "logit_norm_demo");
    let mut expected =
        normal_logpdf(mu, 0.0, 3.0) + exp_logpdf(sigma, 1.0) + logit_normal_logpdf(p, mu, sigma);
    for ((&yi, &wi), &mi) in y.iter().zip(&w).zip(&miss) {
        expected += wi * logit_normal_logpdf(yi, p, sigma);
        if mi == 0 {
            expected += logit_normal_logpdf(yi, mu, sigma);
        }
    }
    assert_close(lp, expected, 1e-12, "logit_norm_demo exact logp");

    // Latent `p: unit` still enforces Unit interval support.
    let mut bad_params = params;
    bad_params.reals.insert("p".into(), vec![1.2]);
    assert_eq!(
        interp.eval_log_density(&data, &bad_params),
        Outcome::OutsideSupport
    );
}

// ============================================================================
// 3. User-Defined Symbolic ODE RHS (`ode_rk45` & Stiff `ode_bdf`)
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn user_defined_symbolic_ode_rk45_and_bdf() {
    let reg = ModuleRegistry::new();

    // Lotka-Volterra: user symbolic RHS vs built-in `ode_rk45_lotka_volterra`
    let lv_user_src = r"
model lv_user[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, state| { vec_like(state, theta[0] * state[0] - theta[1] * state[0] * state[1], theta[3] * state[0] * state[1] - theta[2] * state[1]) }
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ log_normal(log(sol[i, s]), sigma)
        }
    }
    emit traj = sol
}
";
    let lv_builtin_src = r"
model lv_builtin[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_lotka_volterra(y_init, t0, ts, theta)
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ log_normal(log(sol[i, s]), sigma)
        }
    }
    emit traj = sol
}
";
    let user_lv = check_roundtrip_and_compile(lv_user_src, &reg, Some("lv_user"));
    let builtin_lv = check_roundtrip_and_compile(lv_builtin_src, &reg, Some("lv_builtin"));

    let ts: Vec<f64> = (1..=12).map(f64::from).collect();
    let y0 = [30.0_f64, 4.0_f64];
    let theta = [0.55, 0.028, 0.84, 0.026];
    let y_obs = vec![20.0_f64; ts.len() * 2];

    let lv_data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), ts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), y0.to_vec()),
            ("t0".into(), vec![0.0]),
            ("ts".into(), ts),
            ("y".into(), y_obs),
        ]),
        ints: BTreeMap::new(),
    };
    let lv_params = ParamEnv {
        reals: BTreeMap::from([
            ("theta".into(), theta.to_vec()),
            ("sigma".into(), vec![0.25]),
        ]),
        discrete: BTreeMap::new(),
    };

    let lp_user = expect_finite(
        RefInterpreter::new(&user_lv).eval_log_density(&lv_data, &lv_params),
        "lv_user",
    );
    let lp_builtin = expect_finite(
        RefInterpreter::new(&builtin_lv).eval_log_density(&lv_data, &lv_params),
        "lv_builtin",
    );
    // Built-in `ode_rk45_lotka_volterra` uses the Boost/Stan coupled-sensitivity controller
    // (`solve_dopri5_boost`) to match CompiledDensity/Stan step-for-step, whereas user symbolic
    // `ode_rk45` uses the scale-aware controller (`solve_dopri5`); at default `rtol = 1e-10` over
    // `t = 0..12` the two independent RK45 controllers agree to ~1e-8.
    assert_close(lp_user, lp_builtin, 1e-7, "LV user vs built-in logp");

    let traj_user = &RefInterpreter::new(&user_lv)
        .eval_emits(&lv_data, &lv_params)
        .expect("user lv emits")["traj"];
    let traj_builtin = &RefInterpreter::new(&builtin_lv)
        .eval_emits(&lv_data, &lv_params)
        .expect("builtin lv emits")["traj"];
    for (i, (&u, &b)) in traj_user.iter().zip(traj_builtin).enumerate() {
        assert_close(u, b, 1e-7, &format!("LV user vs built-in traj[{i}]"));
    }

    // Stiff 2-pool ODE (`k1 / k2 = 1000`): user symbolic `ode_bdf` vs exact matrix exponential
    let stiff_src = r"
model stiff_user[seq Time, seq State = 2](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    k1: real,
    k2: real,
    alpha21: real,
    alpha12: real,
    evolved: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf(y_init, t0, ts) with |t, y| { vec_like(y, -k1 * y[0] + alpha12 * k2 * y[1], alpha21 * k1 * y[0] - k2 * y[1]) }
    plate i in Time {
        observe evolved[i] ~ normal(sol[i, 0] + sol[i, 1], sigma)
    }
    emit traj = sol
}
";
    let stiff_model = check_roundtrip_and_compile(stiff_src, &reg, Some("stiff_user"));

    let (k1, k2, alpha21, alpha12) = (10.0_f64, 0.01_f64, 0.6_f64, 0.25_f64);
    let mat = [-k1, alpha12 * k2, alpha21 * k1, -k2];
    let sy0 = [1.0_f64, 0.5_f64];
    let sts = vec![0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0];
    let evolved = vec![0.5_f64; sts.len()];

    let stiff_data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), sts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), sy0.to_vec()),
            ("t0".into(), vec![0.0]),
            ("ts".into(), sts.clone()),
            ("k1".into(), vec![k1]),
            ("k2".into(), vec![k2]),
            ("alpha21".into(), vec![alpha21]),
            ("alpha12".into(), vec![alpha12]),
            ("evolved".into(), evolved),
        ]),
        ints: BTreeMap::new(),
    };
    let stiff_params = ParamEnv {
        reals: BTreeMap::from([("sigma".into(), vec![0.2])]),
        discrete: BTreeMap::new(),
    };

    let stiff_interp = RefInterpreter::new(&stiff_model);
    let stiff_traj = &stiff_interp
        .eval_emits(&stiff_data, &stiff_params)
        .expect("stiff user emits")["traj"];
    for (i, pair) in stiff_traj.as_chunks::<2>().0.iter().enumerate() {
        let exact = exact_linear2_exp(mat, sy0, sts[i]);
        assert_close(
            pair[0],
            exact[0],
            1e-7,
            &format!("stiff pool 1 at t={}", sts[i]),
        );
        assert_close(
            pair[1],
            exact[1],
            1e-7,
            &format!("stiff pool 2 at t={}", sts[i]),
        );
    }
    let _ = expect_finite(
        stiff_interp.eval_log_density(&stiff_data, &stiff_params),
        "stiff_user logp",
    );
}

// ============================================================================
// 4. Comment-Preserving Canonical Formatter
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn formatter_preserves_comments_idempotently() {
    let commented = r"
// File header comment
# Secondary hash header
module demo.comments // module note

// Helper function doc
fn double_shift(x: real, b: real) -> real { // fn open
    // scale first
    y = 2.0 * x  // doubled
    return y + b # shift
    // end of fn
}

// Custom distribution doc
dist shifted_normal(mu: real, sigma: real) |y| {
    # standard normal kernel
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

// Main hierarchical model
model commented_model[Obs](
    // covariate vector
    x: real[Obs], // x values
    y: real[Obs], # response values
    offset: real // scalar offset
) {
    // grand mean prior
    mu ~ normal(0.0, 5.0) // grand mean
    sigma: positive ~ exponential(1.0) # observation noise
    plate i in Obs { // observation loop
        // linear predictor
        eta = double_shift(x[i], offset) // shifted
        observe y[i] ~ shifted_normal(mu + eta, sigma) # likelihood
        // end of plate body
    } // end of plate
    // end of model body
}
// EOF comment
# final hash comment
";

    let uncommented = r"
module demo.comments

fn double_shift(x: real, b: real) -> real {
    y = 2.0 * x
    return y + b
}

dist shifted_normal(mu: real, sigma: real) |y| {
    return -0.5 * ((y - mu) / sigma)^2 - log(sigma) - 0.5 * log(2.0 * 3.141592653589793)
}

model commented_model[Obs](
    x: real[Obs],
    y: real[Obs],
    offset: real
) {
    mu ~ normal(0.0, 5.0)
    sigma: positive ~ exponential(1.0)
    plate i in Obs {
        eta = double_shift(x[i], offset)
        observe y[i] ~ shifted_normal(mu + eta, sigma)
    }
}
";

    let fmt1 = format_source(commented).expect("format commented pass 1");
    let fmt2 = format_source(&fmt1).expect("format commented pass 2");
    assert_eq!(
        fmt1, fmt2,
        "comment-preserving formatter must be idempotent"
    );

    for expected_comment in [
        "// File header comment",
        "# Secondary hash header",
        "// module note",
        "// Helper function doc",
        "// fn open",
        "// scale first",
        "// doubled",
        "# shift",
        "// end of fn",
        "// Custom distribution doc",
        "# standard normal kernel",
        "// Main hierarchical model",
        "// covariate vector",
        "// x values",
        "# response values",
        "// scalar offset",
        "// grand mean prior",
        "// grand mean",
        "# observation noise",
        "// observation loop",
        "// linear predictor",
        "// shifted",
        "# likelihood",
        "// end of plate body",
        "// end of plate",
        "// end of model body",
        "// EOF comment",
        "# final hash comment",
    ] {
        assert!(
            fmt1.contains(expected_comment),
            "missing comment `{expected_comment}` in formatted output:\n{fmt1}"
        );
    }

    assert!(
        fmt1.contains("mu ~ normal(0.0, 5.0)  // grand mean"),
        "expected inline trailing comment on same line separated by two spaces:\n{fmt1}"
    );
    assert!(
        fmt1.contains("observe y[i] ~ shifted_normal(mu + eta, sigma)  # likelihood"),
        "expected inline hash trailing comment on same line separated by two spaces:\n{fmt1}"
    );

    let reg = ModuleRegistry::new();
    let m_orig = compile_source(commented, &reg, Some("commented_model")).expect("orig");
    let m_fmt = compile_source(&fmt1, &reg, Some("commented_model")).expect("fmt");
    let m_plain = compile_source(uncommented, &reg, Some("commented_model")).expect("plain");
    assert_eq!(m_orig.content_hash(), m_fmt.content_hash());
    assert_eq!(m_orig.content_hash(), m_plain.content_hash());
}

#[test]
fn user_ode_rk45_fast_log_decay_uses_scale_aware_initial_step() {
    // Regression: `y' = -10 * y * log(y)` with `y0 = 4` has initial slope `-55.45`;
    // a fixed `h0 = 0.1` step overshoots to `y < 0` on stage 2 and hits `log` DomainError,
    // whereas scale-aware DOPRI5 succeeds and matches exact `y(t) = exp(ln(4) * exp(-10 t))`.
    let reg = ModuleRegistry::new();
    let src = r"
model fast_log_decay[seq Time, seq State = 1](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45(y_init, t0, ts) with |t, state| { vec_like(state, -10.0 * state[0] * log(state[0])) }
    plate i in Time {
        plate s in State {
            observe y[i, s] ~ normal(sol[i, s], sigma)
        }
    }
    emit traj = sol
}
";
    let model = check_roundtrip_and_compile(src, &reg, Some("fast_log_decay"));
    let ts = vec![0.05, 0.1, 0.25, 0.5, 1.0];
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), ts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), vec![4.0]),
            ("t0".into(), vec![0.0]),
            ("ts".into(), ts.clone()),
            ("y".into(), vec![1.5; ts.len()]),
        ]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("sigma".into(), vec![0.2])]),
        discrete: BTreeMap::new(),
    };
    let interp = RefInterpreter::new(&model);
    let lp = expect_finite(interp.eval_log_density(&data, &params), "fast_log_decay");
    assert!(lp.is_finite());
    let traj = &interp.eval_emits(&data, &params).expect("emits")["traj"];
    for (i, (&got, &t)) in traj.iter().zip(&ts).enumerate() {
        let exact = (4.0_f64.ln() * (-10.0 * t).exp()).exp();
        assert_close(
            got,
            exact,
            1e-8,
            &format!("fast_log_decay traj[{i}] at t={t}"),
        );
    }
}
