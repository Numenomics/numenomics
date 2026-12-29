//! Solvers and time-series conformance suite:
//! Final ~5% of `posteriordb` and cognitive `brms` models:
//! 1. `wiener` first-passage time (Navarro & Fuss 2009)
//! 2. `hudson_lynx_hare` (`ode_rk45_lotka_volterra`) and `sir` (`ode_rk45_sir`)
//! 3. `one_comp_mm_elim_abs` (`ode_rk45_one_comp_mm`) and stiff `soil_incubation` (`ode_bdf_two_pool`)
//! 4. `arK` (`AR(2)` multi-lag guarded indexing), `arma11`, and `garch11` (vector-carry `scan_all`)

use numenomics_model::{
    CheckErrorKind, DimId, DistFamily, FaultKind, Outcome, SourceSpan, check_model,
};
use numenomics_ref::math::{scalar_dist_logp, wiener_logp};
use numenomics_ref::ode::{eval_ode_kernel, eval_ode_kernel_with_active};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter, Tensor};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

fn check_roundtrip_and_compile(src: &str, entry: &str) -> numenomics_model::Model {
    let reg = ModuleRegistry::new();
    let m1 = compile_source(src, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e}"));
    let fmt1 = format_source(src).unwrap_or_else(|e| panic!("failed to format `{entry}`: {e}"));
    let fmt2 = format_source(&fmt1).unwrap_or_else(|e| panic!("failed to reformat `{entry}`: {e}"));
    assert_eq!(fmt1, fmt2, "formatter not idempotent on `{entry}`");

    let m2 = compile_source(&fmt1, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile formatted `{entry}`: {e}"));
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "formatted round-trip changed canonical Model IR hash on `{entry}`"
    );
    assert!(check_model(&m1).is_ok(), "Pass 0 check failed on `{entry}`");
    m1
}

fn expect_finite(outcome: Outcome, label: &str) -> f64 {
    match outcome {
        Outcome::Finite(v) => v,
        other => panic!("{label}: expected Outcome::Finite, got {other:?}"),
    }
}

fn normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn log_normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let lx = x.ln();
    -lx + normal_logpdf(lx, mu, sigma)
}

fn exp_logpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

/// Independent brute-force large-time Fourier series reference for `wiener_lpdf`.
fn wiener_large_time_ref(y: f64, alpha: f64, tau: f64, beta: f64, delta: f64) -> f64 {
    let elapsed = y - tau;
    let t_star = elapsed / (alpha * alpha);
    let w = 1.0 - beta;
    let mut sum = 0.0_f64;
    for k in 1..=200 {
        let kf = f64::from(k);
        let term = kf * (kf * PI * w).sin() * (-0.5 * kf * kf * PI * PI * t_star).exp();
        sum += term;
        if kf > 10.0 && (-0.5 * kf * kf * PI * PI * t_star).exp() < 1e-18 {
            break;
        }
    }
    let f0 = PI * sum;
    f0.ln() + delta * alpha * w - 0.5 * delta * delta * elapsed - 2.0 * alpha.ln()
}

/// Exact analytical solution of the 2x2 linear ODE `dy/dt = A y` via eigenvalues (distinct real roots).
fn exact_linear2_exp(mat: [f64; 4], y0: [f64; 2], dt: f64) -> [f64; 2] {
    let [a, b, c, d] = mat;
    let trace = a + d;
    let det = a * d - b * c;
    let disc = (trace * trace - 4.0 * det).sqrt();
    let lam1 = f64::midpoint(trace, disc);
    let lam2 = 0.5 * (trace - disc);
    let e1 = (lam1 * dt).exp();
    let e2 = (lam2 * dt).exp();
    // Sylvester's formula: exp(A dt) = e1 * (A - lam2 I)/(lam1 - lam2) + e2 * (A - lam1 I)/(lam2 - lam1)
    let inv = 1.0 / (lam1 - lam2);
    let m00 = inv * (e1 * (a - lam2) - e2 * (a - lam1));
    let m01 = inv * (e1 * b - e2 * b);
    let m10 = inv * (e1 * c - e2 * c);
    let m11 = inv * (e1 * (d - lam2) - e2 * (d - lam1));
    [m00 * y0[0] + m01 * y0[1], m10 * y0[0] + m11 * y0[1]]
}

// ============================================================================
// 1. Cognitive `brms`: Wiener First-Passage Time Distribution
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn wiener_navarro_fuss_parity_symmetry_and_roundtrip() {
    let site = SourceSpan::SYNTHETIC;

    // Cross-check small-time and large-time branches against independent Fourier series.
    let cases = [
        (0.55, 1.5, 0.25, 0.45, 1.2),  // t* = 0.1333 (small-time branch)
        (0.60, 1.5, 0.25, 0.72, -0.8), // t* = 0.1556 (small-time, w < 0.5)
        (0.60, 1.5, 0.25, 0.15, 0.5),  // t* = 0.1556 (small-time, w > 0.5)
        (0.95, 1.2, 0.20, 0.50, 0.0),  // t* = 0.5208 (large-time branch)
        (1.80, 1.6, 0.30, 0.65, -0.6), // t* = 0.5859 (large-time branch)
        (0.80, 1.1, 0.10, 0.92, 0.9),  // t* = 0.5785 (large-time, beta near 1)
    ];
    for (y, alpha, tau, beta, delta) in cases {
        let actual = expect_finite(wiener_logp(y, alpha, tau, beta, delta, site), "wiener_logp");
        let expected = wiener_large_time_ref(y, alpha, tau, beta, delta);
        assert_close(
            actual,
            expected,
            1e-12,
            &format!("wiener({y}, {alpha}, {tau}, {beta}, {delta})"),
        );

        let via_dist = expect_finite(
            scalar_dist_logp(DistFamily::Wiener, y, &[alpha, tau, beta, delta], site),
            "scalar_dist_logp(Wiener)",
        );
        assert_close(via_dist, actual, 1e-15, "dist dispatch matches direct");
    }

    // Drift-sign reflection identity at beta = 0.5:
    // log f(y; alpha, tau, 0.5, delta) - log f(y; alpha, tau, 0.5, -delta) == delta * alpha.
    let (y, alpha, tau, delta) = (0.85, 1.4, 0.2, 1.3);
    let lp_pos = expect_finite(wiener_logp(y, alpha, tau, 0.5, delta, site), "pos");
    let lp_neg = expect_finite(wiener_logp(y, alpha, tau, 0.5, -delta, site), "neg");
    assert_close(lp_pos - lp_neg, delta * alpha, 1e-12, "drift flip identity");

    // Integrated hitting probability normalization:
    // ∫_tau^∞ [f(y; alpha, tau, beta, delta) + f(y; alpha, tau, 1-beta, -delta)] dy == 1.0
    // and ∫_tau^∞ f(y; alpha, tau, beta, delta) dy == (1 - exp(-2*d*a*b)) / (1 - exp(-2*d*a)).
    let (alpha, tau, beta, delta) = (1.5, 0.25, 0.4, 0.8);
    let (u_min, u_max, n) = (-12.0_f64, 6.0_f64, 4_000_usize);
    #[allow(clippy::cast_precision_loss)]
    let du = (u_max - u_min) / (n as f64);
    let mut p_up = 0.0_f64;
    let mut p_lo = 0.0_f64;
    for i in 0..=n {
        #[allow(clippy::cast_precision_loss)]
        let u = u_min + (i as f64) * du;
        let t = u.exp();
        let wgt = if i == 0 || i == n { 0.5 } else { 1.0 };
        p_up += wgt
            * (expect_finite(wiener_logp(tau + t, alpha, tau, beta, delta, site), "up") + u).exp();
        p_lo += wgt
            * (expect_finite(
                wiener_logp(tau + t, alpha, tau, 1.0 - beta, -delta, site),
                "lo",
            ) + u)
                .exp();
    }
    p_up *= du;
    p_lo *= du;
    let exact_up =
        (1.0 - (-2.0 * delta * alpha * beta).exp()) / (1.0 - (-2.0 * delta * alpha).exp());
    assert_close(p_up, exact_up, 1e-10, "upper hitting prob");
    assert_close(p_up + p_lo, 1.0, 1e-10, "upper + lower == 1");

    // OutsideSupport checks
    assert_eq!(
        wiener_logp(0.25, 1.5, 0.25, 0.5, 0.0, site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        wiener_logp(0.10, 1.5, 0.25, 0.5, 0.0, site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        wiener_logp(0.80, 0.0, 0.25, 0.5, 0.0, site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        wiener_logp(0.80, 1.5, 0.25, 0.0, 0.0, site),
        Outcome::OutsideSupport
    );
    assert_eq!(
        wiener_logp(0.80, 1.5, 0.25, 1.0, 0.0, site),
        Outcome::OutsideSupport
    );

    // Full `.num` parse / format / hash round-trip & eval
    let src = r"
model ddm[Obs](rt: real[Obs], resp: int[Obs]) {
    alpha: positive ~ normal(1.5, 0.5)
    tau: positive ~ normal(0.2, 0.1)
    beta: unit ~ beta(2.0, 2.0)
    delta ~ normal(0.0, 1.0)
    plate i in Obs {
        observe rt[i] ~ wiener(alpha, tau, select(resp[i] == 1, beta, 1.0 - beta), select(resp[i] == 1, delta, -delta))
    }
}
";
    let model = check_roundtrip_and_compile(src, "ddm");
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Obs".into(), 2)]),
        reals: BTreeMap::from([("rt".into(), vec![0.65, 0.90])]),
        ints: BTreeMap::from([("resp".into(), vec![1, 0])]),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("alpha".into(), vec![1.5]),
            ("tau".into(), vec![0.25]),
            ("beta".into(), vec![0.55]),
            ("delta".into(), vec![0.8]),
        ]),
        discrete: BTreeMap::new(),
    };
    let lp = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "ddm eval",
    );
    let lp_obs0 = expect_finite(wiener_logp(0.65, 1.5, 0.25, 0.55, 0.8, site), "obs0");
    let lp_obs1 = expect_finite(wiener_logp(0.90, 1.5, 0.25, 0.45, -0.8, site), "obs1");
    let expected_prior = normal_logpdf(1.5, 1.5, 0.5)
        + normal_logpdf(0.25, 0.2, 0.1)
        + (6.0_f64 * 0.55 * 0.45).ln()
        + normal_logpdf(0.8, 0.0, 1.0);
    assert_close(
        lp,
        expected_prior + lp_obs0 + lp_obs1,
        1e-12,
        "ddm exact logp",
    );
}

// ============================================================================
// 2. `hudson_lynx_hare` (`ode_rk45_lotka_volterra`) & `sir` (`ode_rk45_sir`)
// ============================================================================

#[test]
fn ode_lotka_volterra_first_integral_and_num_roundtrip() {
    let src = r"
model hudson_lynx_hare[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    y: real[Time, State]
) {
    theta: positive[Param] ~ normal(0.5, 0.5)
    sigma: positive ~ exponential(1.0)
    sol = ode_rk45_lotka_volterra(y_init, t0, ts, theta)
    plate t in Time {
        plate s in State {
            observe y[t, s] ~ log_normal(log(sol[t, s]), sigma)
        }
    }
}
";
    let model = check_roundtrip_and_compile(src, "hudson_lynx_hare");
    let ts: Vec<f64> = (1..=12).map(f64::from).collect();
    let y0 = [30.0_f64, 4.0_f64];
    let theta = [0.55, 0.028, 0.84, 0.026];
    let y_obs = vec![20.0_f64; ts.len() * 2];

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), ts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), y0.to_vec()),
            ("t0".into(), vec![0.0]),
            ("ts".into(), ts.clone()),
            ("y".into(), y_obs.clone()),
        ]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("theta".into(), theta.to_vec()),
            ("sigma".into(), vec![0.25]),
        ]),
        discrete: BTreeMap::new(),
    };
    let interp = RefInterpreter::new(&model);
    let lp = expect_finite(interp.eval_log_density(&data, &params), "lynx_hare");
    assert!(lp.is_finite());

    // Verify Hamiltonian first integral conservation:
    // H(u, v) = delta*u - gamma*ln(u) + beta*v - alpha*ln(v)
    let [alpha, beta, gamma, delta] = theta;
    let h0 = delta * y0[0] - gamma * y0[0].ln() + beta * y0[1] - alpha * y0[1].ln();
    let sol = eval_ode_kernel_with_active(
        "ode_rk45_lotka_volterra",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![2], &y0),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
            Tensor::from_f64(vec![DimId(2)], vec![4], &theta),
        ],
        [false, true],
        SourceSpan::SYNTHETIC,
    )
    .expect("rk45 lv solve");
    let sol_vals = sol.to_f64_vec(SourceSpan::SYNTHETIC).expect("vals");
    for (i, pair) in sol_vals.as_chunks::<2>().0.iter().enumerate() {
        let (u, v) = (pair[0], pair[1]);
        let h_i = delta * u - gamma * u.ln() + beta * v - alpha * v.ln();
        assert_close(h_i, h0, 1e-8, &format!("LV first integral at t={}", ts[i]));
    }

    // Verify exact log-density matches direct sum over ODE solution
    let mut expected = exp_logpdf(0.25, 1.0);
    for &th in &theta {
        expected += normal_logpdf(th, 0.5, 0.5);
    }
    for (obs, pred) in y_obs.iter().zip(&sol_vals) {
        expected += log_normal_logpdf(*obs, pred.ln(), 0.25);
    }
    assert_close(lp, expected, 1e-12, "lynx_hare exact logp");
}

#[test]
fn ode_sir_conservation_and_non_increasing_ts_fault() {
    let src = r"
model sir_model[seq Time, seq State = 3, seq Param = 3](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    cases: int[Time]
) {
    sol = ode_rk45_sir(y_init, t0, ts, theta)
    plate t in Time {
        observe cases[t] ~ poisson(sol[t, 1])
    }
}
";
    let model = check_roundtrip_and_compile(src, "sir_model");
    let pop = 763.0_f64;
    let y0 = [762.0_f64, 1.0, 0.0];
    let theta = [2.0_f64, 0.5, pop];
    let ts: Vec<f64> = (1..=14).map(f64::from).collect();

    let sol = eval_ode_kernel(
        "ode_rk45_sir",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![3], &y0),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
            Tensor::from_f64(vec![DimId(2)], vec![3], &theta),
        ],
        SourceSpan::SYNTHETIC,
    )
    .expect("sir solve");
    let vals = sol.to_f64_vec(SourceSpan::SYNTHETIC).expect("vals");
    for (i, row) in vals.as_chunks::<3>().0.iter().enumerate() {
        let total = row[0] + row[1] + row[2];
        assert_close(
            total,
            pop,
            1e-9,
            &format!("SIR conservation at t={}", ts[i]),
        );
        assert!(row[0] >= 0.0 && row[1] >= 0.0 && row[2] >= 0.0);
    }

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), ts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), y0.to_vec()),
            ("t0".into(), vec![0.0]),
            ("ts".into(), ts),
            ("theta".into(), theta.to_vec()),
        ]),
        ints: BTreeMap::from([("cases".into(), vec![5; 14])]),
    };
    let lp = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &ParamEnv::default()),
        "sir eval",
    );
    assert!(lp.is_finite());

    // Non-increasing ts must produce Outcome::Fault(DomainError)
    let bad = eval_ode_kernel(
        "ode_rk45_sir",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![3], &y0),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![3], &[1.0, 3.0, 2.0]),
            Tensor::from_f64(vec![DimId(2)], vec![3], &theta),
        ],
        SourceSpan::SYNTHETIC,
    );
    assert!(matches!(
        bad,
        Err(Outcome::Fault {
            kind: FaultKind::DomainError,
            ..
        })
    ));
}

// ============================================================================
// 3. `one_comp_mm_elim_abs` & Stiff `soil_incubation` (`ode_bdf_two_pool`)
// ============================================================================

#[test]
fn ode_one_comp_mm_1d_matches_2d_autonomous() {
    let ts = vec![0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0];
    let (k_a, k_m, v_m, d0) = (1.2_f64, 5.0_f64, 2.5_f64, 30.0_f64);

    let sol_1d = eval_ode_kernel(
        "ode_rk45_one_comp_mm",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![1], &[0.0]),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
            Tensor::from_f64(vec![DimId(2)], vec![4], &[k_a, k_m, v_m, d0]),
        ],
        SourceSpan::SYNTHETIC,
    )
    .expect("1d mm solve")
    .to_f64_vec(SourceSpan::SYNTHETIC)
    .expect("1d vals");

    let sol_2d = eval_ode_kernel(
        "ode_rk45_one_comp_mm",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![2], &[d0, 0.0]),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
            Tensor::from_f64(vec![DimId(2)], vec![3], &[k_a, k_m, v_m]),
        ],
        SourceSpan::SYNTHETIC,
    )
    .expect("2d mm solve")
    .to_f64_vec(SourceSpan::SYNTHETIC)
    .expect("2d vals");

    for (i, row2) in sol_2d.as_chunks::<2>().0.iter().enumerate() {
        assert_close(
            row2[0],
            d0 * (-k_a * ts[i]).exp(),
            1e-9,
            &format!("depot decay at t={}", ts[i]),
        );
        assert_close(
            sol_1d[i],
            row2[1],
            1e-9 * (1.0 + row2[1].abs()),
            &format!("1D vs 2D central conc at t={}", ts[i]),
        );
    }

    // Regression: stiff-initial-transient 2D `one_comp_mm` (`y0 = [1, 1]`, `theta = [1, 0.1, 20]`)
    // requires scale-aware initial step sizing (fixed `h0 = 0.1` overshoots `K_m + C <= 0` on stage 2).
    let stiff_ts = vec![0.5, 1.0, 2.0, 5.0];
    let stiff_sol = eval_ode_kernel(
        "ode_rk45_one_comp_mm",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![2], &[1.0, 1.0]),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![stiff_ts.len()], &stiff_ts),
            Tensor::from_f64(vec![DimId(2)], vec![3], &[1.0, 0.1, 20.0]),
        ],
        SourceSpan::SYNTHETIC,
    )
    .expect("2d mm stiff initial transient must succeed")
    .to_f64_vec(SourceSpan::SYNTHETIC)
    .expect("2d stiff vals");
    assert_eq!(stiff_sol.len(), stiff_ts.len() * 2);
    assert!(
        stiff_sol.iter().all(|v| v.is_finite() && *v > 0.0),
        "expected strictly positive finite trajectory, got {stiff_sol:?}"
    );
}

#[test]
fn ode_bdf_two_pool_stiff_matches_matrix_exponential() {
    let src = r"
model soil_incubation[seq Time, seq State = 2, seq Param = 4](
    y_init: real[State],
    t0: real,
    ts: real[Time],
    theta: real[Param],
    evolved: real[Time]
) {
    sigma: positive ~ exponential(1.0)
    sol = ode_bdf_two_pool(y_init, t0, ts, theta)
    plate t in Time {
        observe evolved[t] ~ normal(sol[t, 0] + sol[t, 1], sigma)
    }
}
";
    let model = check_roundtrip_and_compile(src, "soil_incubation");

    // Stiff eigenvalue ratio k1 / k2 = 1000
    let (k1, k2, alpha21, alpha12) = (10.0_f64, 0.01_f64, 0.6_f64, 0.25_f64);
    let mat = [-k1, alpha12 * k2, alpha21 * k1, -k2];
    let y0 = [1.0_f64, 0.5_f64];
    let ts = vec![0.01, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0];

    let sol = eval_ode_kernel(
        "ode_bdf_two_pool",
        &[
            Tensor::from_f64(vec![DimId(1)], vec![2], &y0),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
            Tensor::from_f64(vec![DimId(2)], vec![4], &[k1, k2, alpha21, alpha12]),
        ],
        SourceSpan::SYNTHETIC,
    )
    .expect("stiff two-pool solve")
    .to_f64_vec(SourceSpan::SYNTHETIC)
    .expect("stiff vals");

    for (i, row) in sol.as_chunks::<2>().0.iter().enumerate() {
        let exact = exact_linear2_exp(mat, y0, ts[i]);
        assert_close(
            row[0],
            exact[0],
            1e-7,
            &format!("stiff pool 1 at t={}", ts[i]),
        );
        assert_close(
            row[1],
            exact[1],
            1e-7,
            &format!("stiff pool 2 at t={}", ts[i]),
        );
    }

    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), ts.len())]),
        reals: BTreeMap::from([
            ("y_init".into(), y0.to_vec()),
            ("t0".into(), vec![0.0]),
            ("ts".into(), ts.clone()),
            ("theta".into(), vec![k1, k2, alpha21, alpha12]),
            ("evolved".into(), vec![1.0; ts.len()]),
        ]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("sigma".into(), vec![0.1])]),
        discrete: BTreeMap::new(),
    };
    let lp = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "soil_incubation eval",
    );
    assert!(lp.is_finite());
}

// ============================================================================
// 4. `arK` (AR(2) multi-lag N30), `arma11`, and `garch11` (vector-carry `scan_all`)
// ============================================================================

#[test]
fn ar2_multilag_guard_accepts_safe_and_rejects_underguarded_n30() {
    let good_src = r"
model ar2[seq Time](y: real[Time]) {
    alpha ~ normal(0.0, 1.0)
    beta1 ~ normal(0.0, 1.0)
    beta2 ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        mu_t = select(t >= 2, alpha + beta1 * y[t - 1] + beta2 * y[t - 2], 0.0)
        observe y[t] ~ normal(mu_t, sigma)
    }
}
";
    let model = check_roundtrip_and_compile(good_src, "ar2");
    let y = vec![0.2, -0.5, 0.4, 0.1, -0.3, 0.6];
    let (alpha, beta1, beta2, sigma) = (0.1, 0.5, -0.25, 0.8);
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), y.len())]),
        reals: BTreeMap::from([("y".into(), y.clone())]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("alpha".into(), vec![alpha]),
            ("beta1".into(), vec![beta1]),
            ("beta2".into(), vec![beta2]),
            ("sigma".into(), vec![sigma]),
        ]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "ar2 eval",
    );
    let mut expected = normal_logpdf(alpha, 0.0, 1.0)
        + normal_logpdf(beta1, 0.0, 1.0)
        + normal_logpdf(beta2, 0.0, 1.0)
        + exp_logpdf(sigma, 1.0);
    for t in 0..y.len() {
        let mu = if t >= 2 {
            alpha + beta1 * y[t - 1] + beta2 * y[t - 2]
        } else {
            0.0
        };
        expected += normal_logpdf(y[t], mu, sigma);
    }
    assert_close(actual, expected, 1e-12, "ar2 exact logp");

    // Under-guarded AR(2): select(t >= 1, ... y[t - 2] ...) must fail with N30 counterexample t = 1!
    let bad_src = r"
model ar2_bad[seq Time](y: real[Time]) {
    alpha ~ normal(0.0, 1.0)
    beta1 ~ normal(0.0, 1.0)
    beta2 ~ normal(0.0, 1.0)
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        mu_t = select(t >= 1, alpha + beta1 * y[t - 1] + beta2 * y[t - 2], 0.0)
        observe y[t] ~ normal(mu_t, sigma)
    }
}
";
    let reg = ModuleRegistry::new();
    let errs = match compile_source(bad_src, &reg, Some("ar2_bad")) {
        Err(CompileError::Check(errs)) => errs,
        other => panic!("expected Check error rejecting under-guarded y[t - 2], got {other:?}"),
    };
    let n30 = errs
        .iter()
        .find(|e| e.kind == CheckErrorKind::UnguardedIndex)
        .expect("expected N30 UnguardedIndex");
    assert_eq!(
        n30.to_json(),
        "{\"status\":\"refused\",\"code\":\"N30\",\"counterexample\":{\"Time\":1},\"missing_fact\":\"2 <= Time\"}"
    );
}

#[test]
fn arma11_vector_carry_scan_all_matches_recurrence() {
    let src = r"
model arma11[seq Time, seq State = 2](y: real[Time]) {
    mu ~ normal(0.0, 1.0)
    phi ~ normal(0.0, 0.5)
    theta ~ normal(0.0, 0.5)
    sigma: positive ~ exponential(1.0)
    states = scan_all t in Time init zeros(State) with |s| {
        vec_like(
            s,
            select(t > 0, mu + phi * y[t - 1] + theta * s[1], mu),
            y[t] - select(t > 0, mu + phi * y[t - 1] + theta * s[1], mu)
        )
    }
    plate t in Time {
        observe y[t] ~ normal(states[t, 0], sigma)
    }
}
";
    let model = check_roundtrip_and_compile(src, "arma11");
    let y = vec![0.4, -0.2, 0.7, 0.3, -0.6, 0.1, 0.5];
    let (mu, phi, theta, sigma) = (0.15, 0.6, -0.35, 0.7);
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), y.len())]),
        reals: BTreeMap::from([("y".into(), y.clone())]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("mu".into(), vec![mu]),
            ("phi".into(), vec![phi]),
            ("theta".into(), vec![theta]),
            ("sigma".into(), vec![sigma]),
        ]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "arma11 eval",
    );

    let mut expected = normal_logpdf(mu, 0.0, 1.0)
        + normal_logpdf(phi, 0.0, 0.5)
        + normal_logpdf(theta, 0.0, 0.5)
        + exp_logpdf(sigma, 1.0);
    let mut eps_prev = 0.0_f64;
    for t in 0..y.len() {
        let nu_t = if t > 0 {
            mu + phi * y[t - 1] + theta * eps_prev
        } else {
            mu
        };
        let eps_t = y[t] - nu_t;
        expected += normal_logpdf(y[t], nu_t, sigma);
        eps_prev = eps_t;
    }
    assert_close(actual, expected, 1e-12, "arma11 exact logp");
}

#[test]
fn garch11_vector_carry_scan_all_matches_recurrence() {
    let src = r"
model garch11[seq Time, seq State = 2](y: real[Time], sigma1: real) {
    mu ~ normal(0.0, 1.0)
    alpha0: positive ~ exponential(1.0)
    alpha1: unit ~ beta(2.0, 5.0)
    beta1: unit ~ beta(5.0, 2.0)
    states = scan_all t in Time init zeros(State) with |s| {
        vec_like(
            s,
            select(t > 0, alpha0 + alpha1 * square(s[1]) + beta1 * s[0], square(sigma1)),
            y[t] - mu
        )
    }
    plate t in Time {
        observe y[t] ~ normal(mu, sqrt(states[t, 0]))
    }
}
";
    let model = check_roundtrip_and_compile(src, "garch11");
    let y = vec![0.5, -1.2, 0.3, 1.8, -0.7, 0.2, 0.9];
    let sigma1 = 0.6_f64;
    let (mu, alpha0, alpha1, beta1) = (0.05, 0.1, 0.2, 0.65);
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("Time".into(), y.len())]),
        reals: BTreeMap::from([("y".into(), y.clone()), ("sigma1".into(), vec![sigma1])]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([
            ("mu".into(), vec![mu]),
            ("alpha0".into(), vec![alpha0]),
            ("alpha1".into(), vec![alpha1]),
            ("beta1".into(), vec![beta1]),
        ]),
        discrete: BTreeMap::new(),
    };
    let actual = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "garch11 eval",
    );

    let beta_prior = |x: f64, a: f64, b: f64| {
        numenomics_ref::math::lgamma(a + b)
            - numenomics_ref::math::lgamma(a)
            - numenomics_ref::math::lgamma(b)
            + (a - 1.0) * x.ln()
            + (b - 1.0) * (-x).ln_1p()
    };
    let mut expected = normal_logpdf(mu, 0.0, 1.0)
        + exp_logpdf(alpha0, 1.0)
        + beta_prior(alpha1, 2.0, 5.0)
        + beta_prior(beta1, 5.0, 2.0);
    let mut s2_prev = 0.0_f64;
    let mut eps_prev = 0.0_f64;
    for (t, &yt) in y.iter().enumerate() {
        let s2_t = if t > 0 {
            alpha0 + alpha1 * eps_prev * eps_prev + beta1 * s2_prev
        } else {
            sigma1 * sigma1
        };
        let eps_t = yt - mu;
        expected += normal_logpdf(yt, mu, s2_t.sqrt());
        s2_prev = s2_t;
        eps_prev = eps_t;
    }
    assert_close(actual, expected, 1e-12, "garch11 exact logp");
}

#[test]
#[allow(clippy::too_many_lines)]
fn log_add_exp_math_and_ref_interpreter_edge_cases_and_broadcasting() {
    use numenomics_ref::math::log_add_exp;
    use std::f64::consts::LN_2;

    // Exact edge cases in `numenomics_ref::math::log_add_exp`
    assert!(log_add_exp(f64::NAN, 0.0).is_nan());
    assert!(log_add_exp(0.0, f64::NAN).is_nan());
    assert!(log_add_exp(f64::NAN, f64::INFINITY).is_nan());
    assert!(log_add_exp(f64::NEG_INFINITY, f64::NAN).is_nan());
    assert_eq!(
        log_add_exp(f64::NEG_INFINITY, f64::NEG_INFINITY),
        f64::NEG_INFINITY
    );
    assert_eq!(log_add_exp(f64::NEG_INFINITY, -5.0), -5.0);
    assert_eq!(log_add_exp(3.25, f64::NEG_INFINITY), 3.25);
    assert_eq!(log_add_exp(f64::INFINITY, f64::INFINITY), f64::INFINITY);
    assert_eq!(log_add_exp(f64::INFINITY, f64::NEG_INFINITY), f64::INFINITY);
    assert_eq!(log_add_exp(f64::NEG_INFINITY, f64::INFINITY), f64::INFINITY);
    assert_eq!(log_add_exp(f64::INFINITY, -1000.0), f64::INFINITY);
    assert_eq!(log_add_exp(-1000.0, f64::INFINITY), f64::INFINITY);
    assert_close(
        log_add_exp(1000.0, 1000.0),
        1000.0 + LN_2,
        1e-12,
        "large pos",
    );
    assert_close(
        log_add_exp(-1000.0, -1000.0),
        -1000.0 + LN_2,
        1e-12,
        "large neg",
    );
    assert_close(log_add_exp(1000.0, -1000.0), 1000.0, 1e-12, "wide pos");
    assert_close(log_add_exp(-1000.0, 1000.0), 1000.0, 1e-12, "wide commuted");

    // RefInterpreter scalar + vector broadcasting and extreme values
    let src = r"
model lae_test[N](a: real[N], b: real[N]) {
    x ~ normal(0, 1)
    v1 = log_add_exp(a, b)
    v2 = log_add_exp(a, x)
    v3 = log_add_exp(x, b)
    potential(x) += sum(v1) + sum(v2) + sum(v3)
}
";
    let model = check_roundtrip_and_compile(src, "lae_test");
    let a = vec![1000.0, -1000.0, 1.5];
    let b = vec![1000.0, -1000.0, -2.5];
    let x = 0.75;
    let data = DataEnv {
        dim_sizes: BTreeMap::from([("N".into(), 3)]),
        reals: BTreeMap::from([("a".into(), a.clone()), ("b".into(), b.clone())]),
        ints: BTreeMap::new(),
    };
    let params = ParamEnv {
        reals: BTreeMap::from([("x".into(), vec![x])]),
        discrete: BTreeMap::new(),
    };
    let got = expect_finite(
        RefInterpreter::new(&model).eval_log_density(&data, &params),
        "lae_test",
    );
    let mut expected = normal_logpdf(x, 0.0, 1.0);
    for i in 0..3 {
        expected += log_add_exp(a[i], b[i]) + log_add_exp(a[i], x) + log_add_exp(x, b[i]);
    }
    assert_close(got, expected, 1e-11, "lae_test exact");

    // Edge-case fault classification in RefInterpreter:
    // (-inf, -inf) -> Infinity fault (not NaN), (+inf, +inf) -> Infinity fault (not NaN),
    // (-inf, finite) -> finite, (NaN, finite) -> NaN fault.
    let edge_src = r"
model lae_edge(a: real, b: real) {
    x ~ normal(0, 1)
    potential(x) += log_add_exp(a, b)
}
";
    let edge_model = check_roundtrip_and_compile(edge_src, "lae_edge");
    let edge_interp = RefInterpreter::new(&edge_model);
    let p0 = ParamEnv {
        reals: BTreeMap::from([("x".into(), vec![0.0])]),
        discrete: BTreeMap::new(),
    };
    let eval_edge = |a: f64, b: f64| {
        let d = DataEnv {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::from([("a".into(), vec![a]), ("b".into(), vec![b])]),
            ints: BTreeMap::new(),
        };
        edge_interp.eval_log_density(&d, &p0)
    };
    assert!(matches!(
        eval_edge(f64::NAN, 1.0),
        Outcome::Fault {
            kind: FaultKind::NaN,
            ..
        }
    ));
    assert!(matches!(
        eval_edge(f64::NEG_INFINITY, f64::NEG_INFINITY),
        Outcome::Fault {
            kind: FaultKind::Infinity,
            ..
        }
    ));
    assert!(matches!(
        eval_edge(f64::INFINITY, f64::INFINITY),
        Outcome::Fault {
            kind: FaultKind::Infinity,
            ..
        }
    ));
    let fin_neg_inf = expect_finite(eval_edge(f64::NEG_INFINITY, 2.5), "(-inf, 2.5)");
    assert_close(
        fin_neg_inf,
        normal_logpdf(0.0, 0.0, 1.0) + 2.5,
        1e-12,
        "(-inf, 2.5)",
    );
}

#[test]
fn ode_lotka_volterra_optional_tolerances_and_invalid_rejection() {
    let ts: Vec<f64> = (1..=6).map(f64::from).collect();
    let y0 = [30.0_f64, 4.0_f64];
    let theta = [0.55, 0.028, 0.84, 0.026];

    let base_args = vec![
        Tensor::from_f64(vec![DimId(1)], vec![2], &y0),
        Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
        Tensor::from_f64(vec![DimId(0)], vec![ts.len()], &ts),
        Tensor::from_f64(vec![DimId(2)], vec![4], &theta),
    ];
    let sol4 = eval_ode_kernel("ode_rk45_lotka_volterra", &base_args, SourceSpan::SYNTHETIC)
        .expect("4-arg lv");

    let mut args7 = base_args.clone();
    args7.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-10)));
    args7.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-12)));
    args7.push(Tensor::scalar(numenomics_ref::Scalar::Int(100_000)));
    let sol7 = eval_ode_kernel("ode_rk45_lotka_volterra", &args7, SourceSpan::SYNTHETIC)
        .expect("7-arg lv matching defaults");

    let v4 = sol4.to_f64_vec(SourceSpan::SYNTHETIC).expect("v4");
    let v7 = sol7.to_f64_vec(SourceSpan::SYNTHETIC).expect("v7");
    assert_eq!(
        v4, v7,
        "7-arg explicit defaults must match 4-arg bit-for-bit"
    );

    // Step-limit enforcement
    let mut low_steps = base_args.clone();
    low_steps.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-10)));
    low_steps.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-12)));
    low_steps.push(Tensor::scalar(numenomics_ref::Scalar::Int(1)));
    assert!(matches!(
        eval_ode_kernel("ode_rk45_lotka_volterra", &low_steps, SourceSpan::SYNTHETIC),
        Err(Outcome::Fault {
            kind: FaultKind::BudgetExceeded,
            ..
        })
    ));

    // Invalid tolerance / max_steps rejections at runtime
    for (rtol, atol, max_steps) in [
        (0.0, 1e-3, 500.0),
        (-1e-5, 1e-3, 500.0),
        (1e-5, 0.0, 500.0),
        (1e-5, -1e-3, 500.0),
        (1e-5, 1e-3, 0.0),
        (1e-5, 1e-3, -10.0),
        (1e-5, 1e-3, 2.5),
    ] {
        let mut bad = base_args.clone();
        bad.push(Tensor::scalar(numenomics_ref::Scalar::Real(rtol)));
        bad.push(Tensor::scalar(numenomics_ref::Scalar::Real(atol)));
        bad.push(Tensor::scalar(numenomics_ref::Scalar::Real(max_steps)));
        assert!(
            matches!(
                eval_ode_kernel("ode_rk45_lotka_volterra", &bad, SourceSpan::SYNTHETIC),
                Err(Outcome::Fault {
                    kind: FaultKind::DomainError,
                    ..
                })
            ),
            "expected DomainError for ({rtol}, {atol}, {max_steps})"
        );
    }

    // Verify 7-arg optional tolerances on `ode_rk45_sir` and `ode_rk45_one_comp_mm` (1D & 2D).
    let extra_cases: &[(&str, &[f64], &[f64])] = &[
        ("ode_rk45_sir", &[762.0, 1.0, 0.0], &[2.0, 0.5, 763.0]),
        ("ode_rk45_one_comp_mm", &[30.0, 0.0], &[1.2, 5.0, 2.5]),
        ("ode_rk45_one_comp_mm", &[0.0], &[1.2, 5.0, 2.5, 30.0]),
    ];
    for &(kernel, ky0, ktheta) in extra_cases {
        let b4 = vec![
            Tensor::from_f64(vec![DimId(1)], vec![ky0.len()], ky0),
            Tensor::scalar(numenomics_ref::Scalar::Real(0.0)),
            Tensor::from_f64(vec![DimId(0)], vec![3], &[0.5, 1.0, 2.0]),
            Tensor::from_f64(vec![DimId(2)], vec![ktheta.len()], ktheta),
        ];
        let s4 = eval_ode_kernel(kernel, &b4, SourceSpan::SYNTHETIC)
            .expect("4-arg")
            .to_f64_vec(SourceSpan::SYNTHETIC)
            .expect("s4");
        let mut b7 = b4.clone();
        b7.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-10)));
        b7.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-12)));
        b7.push(Tensor::scalar(numenomics_ref::Scalar::Int(100_000)));
        let s7 = eval_ode_kernel(kernel, &b7, SourceSpan::SYNTHETIC)
            .expect("7-arg default")
            .to_f64_vec(SourceSpan::SYNTHETIC)
            .expect("s7");
        assert_eq!(s4, s7, "{kernel}: 7-arg default must match 4-arg");

        let mut b1 = b4;
        b1.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-10)));
        b1.push(Tensor::scalar(numenomics_ref::Scalar::Real(1e-12)));
        b1.push(Tensor::scalar(numenomics_ref::Scalar::Int(1)));
        assert!(matches!(
            eval_ode_kernel(kernel, &b1, SourceSpan::SYNTHETIC),
            Err(Outcome::Fault {
                kind: FaultKind::BudgetExceeded,
                ..
            })
        ));
    }
}

#[test]
fn ode_time_grid_allows_repeated_times_and_rejects_t0_le_ts0() {
    // Stan/compiled ODE contract: `ts` must be non-empty, `ts[0] > t0`, and `ts[i] >= ts[i - 1]`.
    // Repeated output times such as `[1.0, 2.0, 2.0]` are valid and produce bit-identical states.
    let kernels: &[(&str, &[f64], &[f64])] = &[
        (
            "ode_rk45_lotka_volterra",
            &[30.0, 4.0],
            &[0.55, 0.028, 0.84, 0.026],
        ),
        ("ode_rk45_sir", &[762.0, 1.0, 0.0], &[2.0, 0.5, 763.0]),
        ("ode_rk45_one_comp_mm", &[10.0, 0.0], &[1.2, 2.5, 1.8]),
        ("ode_bdf_two_pool", &[1.0, 0.0], &[1.5, 0.05, 0.4, 0.1]),
    ];

    for &(kernel, y0, theta) in kernels {
        let state_dim = y0.len();
        let solve = |t0: f64, ts: &[f64]| {
            eval_ode_kernel(
                kernel,
                &[
                    Tensor::from_f64(vec![DimId(1)], vec![state_dim], y0),
                    Tensor::scalar(numenomics_ref::Scalar::Real(t0)),
                    Tensor::from_f64(vec![DimId(0)], vec![ts.len()], ts),
                    Tensor::from_f64(vec![DimId(2)], vec![theta.len()], theta),
                ],
                SourceSpan::SYNTHETIC,
            )
        };

        let base_vals = solve(0.0, &[1.0, 2.0])
            .unwrap_or_else(|e| panic!("{kernel} [1.0, 2.0] failed: {e:?}"))
            .to_f64_vec(SourceSpan::SYNTHETIC)
            .expect("base_vals");
        let repeated_vals = solve(0.0, &[1.0, 2.0, 2.0])
            .unwrap_or_else(|e| panic!("{kernel} [1.0, 2.0, 2.0] failed: {e:?}"))
            .to_f64_vec(SourceSpan::SYNTHETIC)
            .expect("repeated_vals");
        assert_eq!(repeated_vals.len(), 3 * state_dim, "{kernel}");
        assert_eq!(
            repeated_vals[0..state_dim],
            base_vals[0..state_dim],
            "{kernel}"
        );
        assert_eq!(
            repeated_vals[state_dim..2 * state_dim],
            base_vals[state_dim..2 * state_dim],
            "{kernel}"
        );
        assert_eq!(
            repeated_vals[2 * state_dim..3 * state_dim],
            base_vals[state_dim..2 * state_dim],
            "{kernel}: repeated output time must match identically"
        );

        // Reject ts[0] == t0, ts[0] < t0, empty ts, and strictly decreasing ts.
        for bad_ts in [
            &[0.0, 1.0][..],
            &[-0.5, 1.0][..],
            &[][..],
            &[1.0, 2.0, 1.5][..],
        ] {
            assert!(
                matches!(
                    solve(0.0, bad_ts),
                    Err(Outcome::Fault {
                        kind: FaultKind::DomainError,
                        ..
                    })
                ),
                "{kernel}: expected DomainError for ts={bad_ts:?} with t0=0.0"
            );
        }
    }
}
