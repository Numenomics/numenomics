//! The contracts of [`numenomics_core::special`]: accuracy against 60-digit reference values and
//! the values at the edges of the domain.
//!
//! Also runs under Miri, which perturbs the last bits of `exp`, `ln` and the like at random on every
//! call. There each bound is [`SLACK`] times wider, and an identity that holds bit for bit in a
//! native build is checked to within that slack ([`check_same`]).

#[allow(clippy::unreadable_literal, clippy::approx_constant)]
#[rustfmt::skip]
mod reference;

use numenomics_core::special::{
    beta_inc, cauchit_inv, digamma, erf, erfc, gamma_p, gamma_q, lgamma, ln_gamma_q, log_add_exp,
    log_diff_exp, log_sigmoid, log_softplus, log_sum_exp, log1p_sq, log1p_sq_div, normal_cdf,
    normal_lccdf, normal_lcdf, normal_quantile, polygamma, sigmoid, softplus, softplus_and_sigmoid,
};

const EPS: f64 = f64::EPSILON;
const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

/// Factor on every error bound: Miri's perturbation of a call to `exp` or `ln` is several `eps`.
const SLACK: f64 = if cfg!(miri) { 32.0 } else { 1.0 };

/// Checks `|got - want| <= SLACK * bound`, plus two subnormal units.
#[track_caller]
fn check(name: &str, at: &[f64], got: f64, want: f64, bound: f64) {
    let error = (got - want).abs();
    let bound = SLACK * bound;
    assert!(
        error <= bound + 1e-323,
        "{name}({at:?}) = {got:e}, want {want:e}: error {error:e} exceeds {bound:e}"
    );
}

/// Checks an identity that holds bit for bit when `exp` and `ln` are functions of their argument.
#[track_caller]
#[allow(clippy::float_cmp)]
fn check_same(name: &str, at: &[f64], left: f64, right: f64) {
    if cfg!(miri) && left != right {
        check(name, at, left, right, EPS * right.abs());
    } else {
        assert_eq!(left, right, "{name}({at:?})");
    }
}

/// Checks a table of rows `[x, value]` with a bound relative to the value.
#[track_caller]
fn check_relative(name: &str, f: fn(f64) -> f64, table: &[[f64; 2]], bound: f64) {
    for &[x, want] in table {
        check(name, &[x], f(x), want, bound * want.abs());
    }
}

#[test]
fn logistic_functions() {
    check_relative("softplus", softplus, &reference::SOFTPLUS, 4.0 * EPS);
    check_relative("sigmoid", sigmoid, &reference::SIGMOID, 4.0 * EPS);
    for [x, want] in reference::SOFTPLUS {
        check(
            "log_sigmoid",
            &[-x],
            log_sigmoid(-x),
            -want,
            4.0 * EPS * want,
        );
        let both = softplus_and_sigmoid(x);
        check_same("softplus_and_sigmoid.1", &[x], both.1, sigmoid(x));
        check(
            "softplus_and_sigmoid.0",
            &[x],
            both.0,
            want,
            4.0 * EPS * want,
        );
    }
    assert_eq!(softplus_and_sigmoid(-INF), (0.0, 0.0));
    assert_eq!(softplus_and_sigmoid(INF), (INF, 1.0));
    assert_eq!(sigmoid(0.0), 0.5);
    assert_eq!(log_sigmoid(-INF), -INF);
    assert_eq!(log_sigmoid(INF), 0.0);
    assert!(softplus(NAN).is_nan() && sigmoid(NAN).is_nan() && log_sigmoid(NAN).is_nan());
    // The tail reaches the subnormal range instead of being cut off.
    assert!(softplus(-740.0) > 0.0 && sigmoid(-740.0) > 0.0);
}

#[test]
fn log_add_exp_values_and_edges() {
    for [a, b, want] in reference::LOG_ADD_EXP {
        let scale = a.abs().max(b.abs()).max(1.0);
        check(
            "log_add_exp",
            &[a, b],
            log_add_exp(a, b),
            want,
            4.0 * EPS * scale,
        );
        check(
            "log_add_exp swapped",
            &[a, b],
            log_add_exp(b, a),
            want,
            4.0 * EPS * scale,
        );
    }
    for x in [-INF, -1e308, -1.0, 0.0, 7.5, INF] {
        assert_eq!(log_add_exp(x, -INF), x);
        assert_eq!(log_add_exp(-INF, x), x);
        assert_eq!(log_add_exp(x, INF), INF);
        assert_eq!(log_add_exp(INF, x), INF);
        assert!(log_add_exp(x, NAN).is_nan() && log_add_exp(NAN, x).is_nan());
    }
}

#[test]
fn log_sum_exp_values_and_edges() {
    assert_eq!(log_sum_exp(&[]), -INF);
    assert_eq!(log_sum_exp(&[-INF, -INF]), -INF);
    assert_eq!(log_sum_exp(&[-INF, 3.0]), 3.0);
    assert_eq!(log_sum_exp(&[INF, -INF, 1.0, INF]), INF);
    for other in [-INF, 0.0, INF] {
        assert!(log_sum_exp(&[other, NAN]).is_nan(), "{other}");
        assert!(log_sum_exp(&[NAN, other]).is_nan(), "{other}");
    }
    for [a, b, want] in reference::LOG_ADD_EXP {
        let bound = 6.0 * EPS + EPS * a.max(b).abs();
        check("log_sum_exp", &[a, b], log_sum_exp(&[a, b]), want, bound);
    }
    // n equal terms give `x + ln n`, for any shift `x`.
    for n in [1_u32, 2, 7, 100] {
        for x in [-1e5, -745.0, 0.0, 710.0, 1e5] {
            let want = x + f64::from(n).ln();
            let bound = (f64::from(n) + 4.0) * EPS + 2.0 * EPS * f64::abs(x);
            let got = log_sum_exp(&vec![x; n as usize]);
            check("log_sum_exp", &[x, f64::from(n)], got, want, bound);
        }
    }
}

/// Terms far below a maximum of zero are the whole result, so the error is relative to it.
#[test]
fn log_space_sums_keep_small_terms() {
    let small = [
        (-40.0, 4.248_354_255_291_589e-18),
        (-708.1, 2.992_797_719_829_191_7e-308),
    ];
    for (x, want) in small {
        let bound = 4.0 * EPS * want;
        check("log_add_exp", &[0.0, x], log_add_exp(0.0, x), want, bound);
        check("log_add_exp", &[x, 0.0], log_add_exp(x, 0.0), want, bound);
        check(
            "log_sum_exp",
            &[0.0, x],
            log_sum_exp(&[0.0, x]),
            want,
            bound,
        );
        check(
            "log_sum_exp",
            &[x, 0.0],
            log_sum_exp(&[x, 0.0]),
            want,
            bound,
        );
    }
    // The tail reaches the subnormal range instead of being cut off.
    assert!(log_add_exp(0.0, -740.0) > 0.0 && log_sum_exp(&[0.0, -740.0]) > 0.0);
    let xs = [-40.0, 0.0, -41.0];
    let want = 5.811_236_444_626_578e-18;
    check("log_sum_exp", &xs, log_sum_exp(&xs), want, 6.0 * EPS * want);
}

#[test]
fn log_diff_exp_values_and_edges() {
    for [a, b, want] in reference::LOG_DIFF_EXP {
        let bound = 4.0 * EPS * a.abs().max(1.0) + EPS * (a - b) / (a - b).exp_m1();
        check("log_diff_exp", &[a, b], log_diff_exp(a, b), want, bound);
    }
    for x in [-INF, -3.0, 0.0, 1e300, INF] {
        assert_eq!(log_diff_exp(x, x), -INF, "{x}");
        assert!(log_diff_exp(x, NAN).is_nan() && log_diff_exp(NAN, x).is_nan());
    }
    assert_eq!(log_diff_exp(2.0, -INF), 2.0);
    assert_eq!(log_diff_exp(INF, 2.0), INF);
    assert_eq!(log_diff_exp(INF, -INF), INF);
    assert!(log_diff_exp(1.0, 2.0).is_nan());
}

#[test]
fn error_function() {
    check_relative("erf", erf, &reference::ERF, 8.0 * EPS);
    check_relative("erfc", erfc, &reference::ERFC, 16.0 * EPS);
    assert_eq!((erf(-INF), erf(0.0), erf(INF)), (-1.0, 0.0, 1.0));
    assert_eq!((erfc(-INF), erfc(0.0), erfc(INF)), (2.0, 1.0, 0.0));
    assert!(erf(-0.0).is_sign_negative());
    assert!(erf(NAN).is_nan() && erfc(NAN).is_nan());
    assert!(erfc(27.2) > 0.0);
    assert_eq!(erfc(27.3), 0.0);
}

#[test]
fn normal_distribution_function() {
    check_relative("normal_cdf", normal_cdf, &reference::NORMAL_CDF, 16.0 * EPS);
    check_relative(
        "normal_lcdf",
        normal_lcdf,
        &reference::NORMAL_LCDF,
        16.0 * EPS,
    );
    // The upper tail, where the result is about `-Phi(-x)`.
    for (x, want) in [
        (5.0, -2.866_516_129_637_636e-7),
        (10.0, -7.619_853_024_160_525e-24),
        (30.0, -4.906_713_927_148_187e-198),
        (37.0, -5.725_571_222_524_577e-300),
    ] {
        check(
            "normal_lcdf",
            &[x],
            normal_lcdf(x),
            want,
            16.0 * EPS * -want,
        );
    }
    assert_eq!(
        (normal_cdf(-INF), normal_cdf(0.0), normal_cdf(INF)),
        (0.0, 0.5, 1.0)
    );
    assert_eq!((normal_lcdf(-INF), normal_lcdf(INF)), (-INF, 0.0));
    check_same(
        "normal_lccdf",
        &[-2.5],
        normal_lccdf(-2.5),
        normal_lcdf(2.5),
    );
    assert!(normal_cdf(NAN).is_nan() && normal_lcdf(NAN).is_nan() && normal_lccdf(NAN).is_nan());
    assert!(normal_cdf(-38.4) > 0.0);
    assert_eq!(normal_cdf(-38.6), 0.0);
}

#[test]
fn normal_quantile_values_and_edges() {
    check_relative(
        "normal_quantile",
        normal_quantile,
        &reference::NORMAL_QUANTILE,
        8.0 * EPS,
    );
    // Odd about 1/2, wherever `1 - p` is exact.
    for k in 1..64 {
        let p = f64::from(k) / 128.0;
        check_same(
            "normal_quantile",
            &[p],
            normal_quantile(1.0 - p),
            -normal_quantile(p),
        );
    }
    for p in [-INF, -1e-300, 0.0] {
        assert_eq!(normal_quantile(p), -INF);
    }
    for p in [1.0, 1.0 + EPS, INF] {
        assert_eq!(normal_quantile(p), INF);
    }
    assert!(normal_quantile(NAN).is_nan());
}

#[test]
fn gamma_function() {
    for [x, want] in reference::LGAMMA {
        check(
            "lgamma",
            &[x],
            lgamma(x),
            want,
            32.0 * EPS * want.abs().max(1.0),
        );
    }
    for [x, want] in reference::LGAMMA_NEGATIVE {
        check(
            "lgamma",
            &[x],
            lgamma(x),
            want,
            32.0 * EPS * ((1.0 - x) * (3.0 - x).ln()).max(want.abs()),
        );
    }
    for x in [-INF, -7.0, -1.0, -0.0, 0.0, INF, 1e306] {
        assert_eq!(lgamma(x), INF, "{x}");
    }
    assert!(lgamma(NAN).is_nan());
    for [n, x, want] in reference::POLYGAMMA {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let got = polygamma(n as u32, x);
        let floor = if n == 0.0 { 1.0 } else { 0.0 };
        check(
            "polygamma",
            &[n, x],
            got,
            want,
            64.0 * EPS * want.abs().max(floor),
        );
    }
    check_same("digamma", &[3.5], digamma(3.5), polygamma(0, 3.5));
    assert_eq!((digamma(INF), polygamma(1, INF)), (INF, 0.0));
    for (n, x) in [(0, 0.0), (0, -1.5), (1, -INF), (2, NAN), (7, 1.0)] {
        assert!(polygamma(n, x).is_nan(), "{n} {x}");
    }
}

#[test]
fn incomplete_gamma_function() {
    for ([a, x, ln_q], [.., p]) in reference::LN_GAMMA_Q.into_iter().zip(reference::GAMMA_P) {
        let q = ln_q.exp();
        check(
            "ln_gamma_q",
            &[a, x],
            ln_gamma_q(a, x),
            ln_q,
            1e-13 * (1.0 + ln_q.abs()),
        );
        let bound = |t: f64| {
            if t > 0.5 {
                1e-13
            } else {
                1e-13 * t * (1.0 - t.max(1e-320).ln())
            }
        };
        check("gamma_p", &[a, x], gamma_p(a, x), p, bound(p));
        check("gamma_q", &[a, x], gamma_q(a, x), q, bound(q));
    }
    for a in [0.5, 3.0, 1e4] {
        for x in [-INF, -1.0, 0.0] {
            check_same("gamma_p", &[a, x], gamma_p(a, x), 0.0);
            check_same("gamma_q", &[a, x], gamma_q(a, x), 1.0);
            check_same("ln_gamma_q", &[a, x], ln_gamma_q(a, x), 0.0);
        }
        check_same("gamma_p", &[a, INF], gamma_p(a, INF), 1.0);
        check_same("gamma_q", &[a, INF], gamma_q(a, INF), 0.0);
        check_same("ln_gamma_q", &[a, INF], ln_gamma_q(a, INF), -INF);
    }
    for (a, x) in [(0.0, 1.0), (-1.0, 1.0), (INF, 1.0), (NAN, 1.0), (1.0, NAN)] {
        assert!(gamma_p(a, x).is_nan() && gamma_q(a, x).is_nan() && ln_gamma_q(a, x).is_nan());
    }
}

#[test]
fn incomplete_beta_function() {
    for [a, b, x, y, want] in reference::BETA_INC {
        let got = beta_inc(a, b, x, y);
        let bound = if want > 0.5 { 1e-10 } else { 1e-10 * want };
        check("beta_inc", &[a, b, x, y], got, want, bound);
        assert!((got + beta_inc(b, a, y, x) - 1.0).abs() < 1e-10);
    }
    assert_eq!(
        (beta_inc(2.0, 3.0, 0.0, 1.0), beta_inc(2.0, 3.0, 1.0, 0.0)),
        (0.0, 1.0)
    );
    for (a, b, x) in [
        (0.0, 1.0, 0.5),
        (1.0, -1.0, 0.5),
        (NAN, 1.0, 0.5),
        (1.0, INF, 0.5),
        (1.0, 1.0, NAN),
    ] {
        assert!(beta_inc(a, b, x, 1.0 - x).is_nan(), "{a} {b} {x}");
    }
}

#[test]
fn herbie_audited_kernels_extremes() {
    // `cauchit_inv`: negative-tail cancellation-free identity down to `-1e200`.
    let inv_pi = core::f64::consts::FRAC_1_PI;
    for x in [-1e10_f64, -1e14, -1e16, -1e200] {
        let got = cauchit_inv(x);
        let want = (-1.0 / x) * inv_pi;
        check("cauchit_inv", &[x], got, want, 4.0 * EPS * want);
        assert!(got > 0.0 && got < 0.5, "cauchit_inv({x}) = {got}");
    }
    assert_eq!(cauchit_inv(-INF), 0.0);
    assert_eq!(cauchit_inv(0.0), 0.5);
    assert_eq!(cauchit_inv(INF), 1.0);
    assert!(cauchit_inv(NAN).is_nan());

    // `log_softplus`: finite and exact across subnormal and extreme negative tails.
    for x in [-1e100_f64, -730.0, -40.0, -37.5] {
        assert_eq!(log_softplus(x), x, "log_softplus({x})");
    }
    for x in [-36.5_f64, -1.0, 0.0, 1.0, 36.5] {
        let want = softplus(x).ln();
        check(
            "log_softplus",
            &[x],
            log_softplus(x),
            want,
            4.0 * EPS * want.abs().max(1.0),
        );
    }
    check_same(
        "log_softplus",
        &[730.0],
        log_softplus(730.0),
        730.0_f64.ln(),
    );
    assert_eq!(log_softplus(-INF), -INF);
    assert_eq!(log_softplus(INF), INF);
    assert!(log_softplus(NAN).is_nan());

    // `log1p_sq` and `log1p_sq_div`: overflow-free for `|z| > 1.34e154`.
    for z in [-1e300_f64, -1e200, -1e155, 1e155, 1e200, 1e300] {
        let want = 2.0 * z.abs().ln();
        check("log1p_sq", &[z], log1p_sq(z), want, 4.0 * EPS * want);
    }
    for (z, nu) in [
        (1e200_f64, 1.0_f64),
        (-1e200, 3.0),
        (1e200, 1e250),
        (1e100, 1e-100),
        (1e-10, 0.05),
    ] {
        let got = log1p_sq_div(z, nu);
        assert!(
            got.is_finite() && got >= 0.0,
            "log1p_sq_div({z}, {nu}) = {got}"
        );
    }
    let want_200_250 = 2.0 * 1e200_f64.ln() - 1e250_f64.ln();
    check(
        "log1p_sq_div",
        &[1e200, 1e250],
        log1p_sq_div(1e200, 1e250),
        want_200_250,
        4.0 * EPS * want_200_250,
    );
    assert!(log1p_sq(NAN).is_nan());
    assert!(log1p_sq_div(1.0, 0.0).is_nan());
    assert!(log1p_sq_div(1.0, -1.0).is_nan());
    assert!(log1p_sq_div(NAN, 1.0).is_nan());
}
