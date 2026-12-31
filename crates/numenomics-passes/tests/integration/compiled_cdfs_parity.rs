//! Exhaustive `v0.10.0` Tier 1 Track T1.3 parity & AD verification matrix across ALL 11
//! target families (`student_t`, `half_student_t`, `gamma`, `inv_gamma`, `beta`, `cauchy`,
//! `laplace`, `uniform`, `poisson`, `binomial`, `neg_binomial_2`):
//!
//! 1. Left / right / two-sided truncation (`| trunc(...)`)
//! 2. Left / right / interval censoring (`| cens(...)`)
//! 3. Out-of-support boundary clamping edge cases (`<= 0`, `>= 1`, `>= n`, inverted intervals)
//! 4. Deep-tail log-space stability (where naive `log(1 - cdf)` underflows to `-inf`)
//! 5. Exact discrete truncated PMF normalization (`sum_{k=L}^{U} p_trunc(k) == 1.0`)
//! 6. Plated `CompiledDensity` compilation (`direct_compiled_density().is_some()`) with exact
//!    `RefInterpreter == CompiledDensity` log-density parity (`<= 1e-12` rel/abs) and exact
//!    reverse-mode AD gradient parity (`<= 1e-8` rel/abs vs 4th-order central finite differences).

#![allow(clippy::too_many_lines)]

use numenomics_model::{Outcome, Posterior, check_model};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

/// 4th-order central finite difference on `CompiledDensity` in unconstrained space.
fn fd_grad_with_h(post: &ReducedPosterior, q: &[f64], base_h: f64) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        let h = base_h * q[i].abs().max(1.0);
        qp[i] = q[i] + h;
        let Outcome::Finite(p1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(m1) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] + 2.0 * h;
        let Outcome::Finite(p2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd +2h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i] - 2.0 * h;
        let Outcome::Finite(m2) = ev.value_grad(&qp, &mut dummy) else {
            panic!("fd -2h failed at coord {i}, q={q:?}");
        };
        qp[i] = q[i];
        out[i] = (8.0 * (p1 - m1) - (p2 - m2)) / (12.0 * h);
    }
    out
}

fn fd_grad(post: &ReducedPosterior, q: &[f64]) -> Vec<f64> {
    fd_grad_with_h(post, q, 1e-4)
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

fn compile_and_bind(
    src: &str,
    name: &str,
    require_direct_compiled: bool,
) -> (numenomics_model::Model, ReducedPosterior) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(name)).expect("compile_source");
    check_model(&model).expect("check_model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    if require_direct_compiled {
        assert!(
            post.direct_compiled_density().is_some(),
            "model `{name}` must lower directly to CompiledDensity without fallback"
        );
    }
    (model, post)
}

/// Verifies `RefInterpreter == CompiledDensity` (`<= 1e-12` rel/abs) AND exact AD gradient
/// (`<= 1e-8` rel/abs vs 4th-order central FD) at every unconstrained point in `points`.
fn assert_finite_parity_and_grad(label: &str, src: &str, points: &[&[f64]]) {
    let (model, post) = compile_and_bind(src, "M", true);
    let data = DataEnv::new();
    let mut ev = post.evaluator();
    for &q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(lp_c) = ev.value_grad(q, &mut grad) else {
            panic!("[{label}] compiled eval was not Finite at q={q:?}\nsrc:\n{src}");
        };
        let Outcome::Finite(lp_r) = ref_unconstrained_lp(&model, &post, &data, q) else {
            panic!("[{label}] ref eval was not Finite at q={q:?}\nsrc:\n{src}");
        };
        let vtol = 1e-12 * (1.0 + lp_r.abs());
        assert!(
            (lp_c - lp_r).abs() <= vtol,
            "[{label}] logp parity mismatch at q={q:?}: compiled={lp_c:.16e}, ref={lp_r:.16e}, diff={:.3e} > tol={vtol:.3e}",
            (lp_c - lp_r).abs()
        );

        let fd = fd_grad(&post, q);
        for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                g.is_finite(),
                "[{label}] non-finite grad[{i}]={g} at q={q:?}"
            );
            let gtol = 1e-8 * (1.0 + f.abs()) + 1e-10 * lp_r.abs();
            assert!(
                (g - f).abs() <= gtol,
                "[{label}] grad[{i}] mismatch at q={q:?}: compiled={g:.12e}, fd={f:.12e}, diff={:.3e} > tol={gtol:.3e}",
                (g - f).abs()
            );
        }
    }
}

/// Verifies BOTH `RefInterpreter` and `CompiledDensity` return `Outcome::OutsideSupport`
/// (with zero gradient on the compiled path and never NaN).
fn assert_outside_support_parity(label: &str, src: &str, q: &[f64]) {
    let (model, post) = compile_and_bind(src, "M", false);
    let data = DataEnv::new();
    let mut ev = post.evaluator();
    let mut grad = vec![123.0; q.len()];
    let c_out = ev.value_grad(q, &mut grad);
    let r_out = ref_unconstrained_lp(&model, &post, &data, q);
    assert!(
        matches!(c_out, Outcome::OutsideSupport),
        "[{label}] expected CompiledDensity OutsideSupport at q={q:?}, got {c_out:?}\nsrc:\n{src}"
    );
    assert!(
        matches!(r_out, Outcome::OutsideSupport),
        "[{label}] expected RefInterpreter OutsideSupport at q={q:?}, got {r_out:?}\nsrc:\n{src}"
    );
    assert!(
        grad.iter().all(|&g| g == 0.0),
        "[{label}] expected zero grad on OutsideSupport, got {grad:?}"
    );
}

/// Evaluates `CompiledDensity` logp (without prior jacobian if caller subtracts) and asserts
/// exact match against `RefInterpreter` and an expected closed-form target.
fn assert_exact_clamped_value(label: &str, src: &str, q: &[f64], expected_factor_lp: f64) {
    let (model, post) = compile_and_bind(src, "M", true);
    let data = DataEnv::new();
    let mut ev = post.evaluator();
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(lp_c) = ev.value_grad(q, &mut grad) else {
        panic!("[{label}] compiled eval was not Finite at q={q:?}\nsrc:\n{src}");
    };
    let Outcome::Finite(lp_r) = ref_unconstrained_lp(&model, &post, &data, q) else {
        panic!("[{label}] ref eval was not Finite at q={q:?}\nsrc:\n{src}");
    };
    let vtol = 1e-12 * (1.0 + lp_r.abs());
    assert!(
        (lp_c - lp_r).abs() <= vtol,
        "[{label}] clamped parity mismatch: compiled={lp_c:.16e} vs ref={lp_r:.16e}"
    );
    // Also verify prior-only model + expected_factor_lp == lp_c.
    let prior_only = src
        .lines()
        .filter(|l| !l.trim_start().starts_with("observe "))
        .collect::<Vec<_>>()
        .join("\n");
    let (_, prior_post) = compile_and_bind(&prior_only, "M", false);
    let mut prior_ev = prior_post.evaluator();
    let mut pgrad = vec![0.0; q.len()];
    let Outcome::Finite(lp_prior) = prior_ev.value_grad(q, &mut pgrad) else {
        panic!("[{label}] prior-only eval failed");
    };
    let got_factor = lp_c - lp_prior;
    assert!(
        (got_factor - expected_factor_lp).abs() <= 1e-12 * (1.0 + expected_factor_lp.abs()),
        "[{label}] factor logp mismatch: got={got_factor:.16e}, expected={expected_factor_lp:.16e}"
    );
    let fd = fd_grad(&post, q);
    for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (g - f).abs() <= 1e-8 * (1.0 + f.abs()),
            "[{label}] clamped grad[{i}] mismatch: compiled={g:.12e} vs fd={f:.12e}"
        );
    }
}

// ============================================================================
// 1. student_t(nu, mu, sigma)
// ============================================================================

#[test]
fn parity_student_t_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[1.2, 0.3, 0.2], &[0.1, -0.7, -0.4], &[3.5, 1.1, 0.5]];

    // Left / right / two-sided truncation (observed + latent truncated prior)
    for (tag, obs) in [
        (
            "trunc_lo",
            "observe 1.5 ~ student_t(nu, mu, sigma) | trunc(0.0, _)",
        ),
        (
            "trunc_hi",
            "observe -0.5 ~ student_t(nu, mu, sigma) | trunc(_, 2.0)",
        ),
        (
            "trunc_both",
            "observe 0.8 ~ student_t(nu, mu, sigma) | trunc(-1.0, 2.5)",
        ),
        // Left / right / interval censoring (lower & upper halves)
        (
            "cens_lo",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(1.2, _)",
        ),
        (
            "cens_hi",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(_, -0.8)",
        ),
        (
            "cens_iv_mid",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(-1.0, 2.0)",
        ),
        (
            "cens_iv_upper",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(3.0, 5.0)",
        ),
        (
            "cens_iv_lower",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(-5.0, -3.0)",
        ),
        // Deep tails (where naive log(1 - cdf) underflows to -inf)
        (
            "deep_right",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(1000.0, _)",
        ),
        (
            "deep_left",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(_, -1000.0)",
        ),
        (
            "deep_iv_upper",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(50.0, 60.0)",
        ),
        (
            "deep_iv_lower",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(-60.0, -50.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             nu: positive ~ exponential(0.5)\n\
             mu ~ normal(0, 2)\n\
             sigma: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("student_t/{tag}"), &src, pts);
    }

    // Large-nu Hill (1970) regime parity & gradient
    let hill_src = r"
model M() {
    nu: positive ~ normal(1000000.0, 100000.0) | trunc(100000.0, _)
    mu ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    observe 0.0 ~ student_t(nu, mu, sigma) | cens(2.5, _)
    observe 0.0 ~ student_t(nu, mu, sigma) | cens(-2.0, 3.0)
}";
    assert_finite_parity_and_grad(
        "student_t/hill_large_nu",
        hill_src,
        &[&[1e6_f64.ln(), 0.2, 0.3]],
    );

    // Out-of-support edge cases
    for (tag, obs) in [
        (
            "trunc_below",
            "observe -0.5 ~ student_t(nu, mu, sigma) | trunc(0.0, _)",
        ),
        (
            "trunc_above",
            "observe 3.0 ~ student_t(nu, mu, sigma) | trunc(_, 2.0)",
        ),
        (
            "cens_inverted",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(2.0, 1.0)",
        ),
        (
            "cens_equal",
            "observe 0.0 ~ student_t(nu, mu, sigma) | cens(1.0, 1.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             nu: positive ~ exponential(0.5)\n\
             mu ~ normal(0, 2)\n\
             sigma: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("student_t/{tag}"), &src, &[1.2, 0.3, 0.2]);
    }
}

// ============================================================================
// 2. half_student_t(nu, sigma)
// ============================================================================

#[test]
fn parity_half_student_t_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[1.2, 0.2], &[0.3, -0.5], &[2.8, 0.7]];

    for (tag, obs) in [
        (
            "trunc_lo",
            "observe 2.0 ~ half_student_t(nu, sigma) | trunc(0.5, _)",
        ),
        (
            "trunc_hi",
            "observe 1.2 ~ half_student_t(nu, sigma) | trunc(_, 3.0)",
        ),
        (
            "trunc_both",
            "observe 1.5 ~ half_student_t(nu, sigma) | trunc(0.5, 3.0)",
        ),
        (
            "trunc_clamped_lo",
            "observe 1.5 ~ half_student_t(nu, sigma) | trunc(-2.0, 3.0)",
        ),
        (
            "cens_lo",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(1.5, _)",
        ),
        (
            "cens_hi",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(_, 2.0)",
        ),
        (
            "cens_iv",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(0.5, 3.0)",
        ),
        (
            "cens_iv_clamp_lo",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(-1.0, 2.5)",
        ),
        (
            "deep_right",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(1000.0, _)",
        ),
        (
            "deep_left",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(_, 1e-10)",
        ),
        (
            "deep_iv_upper",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(50.0, 60.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             nu: positive ~ exponential(0.5)\n\
             sigma: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("half_student_t/{tag}"), &src, pts);
    }

    // Exact clamped values at natural support lower endpoint 0
    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(-1.0, _)",
            0.0,
        ),
        (
            "cens_lo_zero",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(0.0, _)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             nu: positive ~ exponential(0.5)\n\
             sigma: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(
            &format!("half_student_t/{tag}"),
            &src,
            &[1.2, 0.2],
            expected,
        );
    }

    // Out-of-support clamping edge cases
    for (tag, obs) in [
        (
            "cens_hi_zero",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(_, 0.0)",
        ),
        (
            "cens_hi_neg",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(_, -1.0)",
        ),
        (
            "cens_iv_below",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(-3.0, -0.5)",
        ),
        (
            "cens_iv_to_zero",
            "observe 0.0 ~ half_student_t(nu, sigma) | cens(-2.0, 0.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             nu: positive ~ exponential(0.5)\n\
             sigma: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("half_student_t/{tag}"), &src, &[1.2, 0.2]);
    }
}

// ============================================================================
// 3. gamma(alpha, beta)
// ============================================================================

#[test]
fn parity_gamma_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[0.8, 0.2], &[-0.5, -0.3], &[2.2, 0.5]];

    for (tag, obs) in [
        ("trunc_lo", "observe 2.0 ~ gamma(a, b) | trunc(0.5, _)"),
        ("trunc_hi", "observe 1.2 ~ gamma(a, b) | trunc(_, 4.0)"),
        ("trunc_both", "observe 1.8 ~ gamma(a, b) | trunc(0.5, 4.0)"),
        (
            "trunc_clamp_lo",
            "observe 1.8 ~ gamma(a, b) | trunc(-1.0, 4.0)",
        ),
        ("cens_lo", "observe 0.0 ~ gamma(a, b) | cens(2.5, _)"),
        ("cens_hi", "observe 0.0 ~ gamma(a, b) | cens(_, 2.0)"),
        ("cens_iv", "observe 0.0 ~ gamma(a, b) | cens(0.8, 4.0)"),
        (
            "cens_iv_clamp_lo",
            "observe 0.0 ~ gamma(a, b) | cens(-2.0, 2.5)",
        ),
        // Deep tails where naive log(1 - cdf) underflows to -inf
        ("deep_right", "observe 0.0 ~ gamma(a, b) | cens(200.0, _)"),
        ("deep_left", "observe 0.0 ~ gamma(a, b) | cens(_, 1e-8)"),
        (
            "deep_iv_upper",
            "observe 0.0 ~ gamma(a, b) | cens(60.0, 70.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("gamma/{tag}"), &src, pts);
    }

    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0.0 ~ gamma(a, b) | cens(-1.0, _)",
            0.0,
        ),
        (
            "cens_lo_zero",
            "observe 0.0 ~ gamma(a, b) | cens(0.0, _)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(&format!("gamma/{tag}"), &src, &[0.8, 0.2], expected);
    }

    for (tag, obs) in [
        ("cens_hi_zero", "observe 0.0 ~ gamma(a, b) | cens(_, 0.0)"),
        ("cens_hi_neg", "observe 0.0 ~ gamma(a, b) | cens(_, -1.0)"),
        (
            "cens_iv_below",
            "observe 0.0 ~ gamma(a, b) | cens(-3.0, -0.5)",
        ),
        (
            "cens_inverted",
            "observe 0.0 ~ gamma(a, b) | cens(3.0, 1.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("gamma/{tag}"), &src, &[0.8, 0.2]);
    }
}

// ============================================================================
// 4. inv_gamma(alpha, beta)
// ============================================================================

#[test]
fn parity_inv_gamma_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[0.8, 0.3], &[-0.3, -0.2], &[1.9, 0.6]];

    for (tag, obs) in [
        ("trunc_lo", "observe 2.0 ~ inv_gamma(a, b) | trunc(0.5, _)"),
        ("trunc_hi", "observe 1.2 ~ inv_gamma(a, b) | trunc(_, 4.0)"),
        (
            "trunc_both",
            "observe 1.5 ~ inv_gamma(a, b) | trunc(0.5, 4.0)",
        ),
        (
            "trunc_clamp_lo",
            "observe 1.5 ~ inv_gamma(a, b) | trunc(-1.0, 4.0)",
        ),
        ("cens_lo", "observe 0.0 ~ inv_gamma(a, b) | cens(2.0, _)"),
        ("cens_hi", "observe 0.0 ~ inv_gamma(a, b) | cens(_, 1.5)"),
        ("cens_iv", "observe 0.0 ~ inv_gamma(a, b) | cens(0.5, 3.5)"),
        (
            "cens_iv_clamp_lo",
            "observe 0.0 ~ inv_gamma(a, b) | cens(-1.0, 2.0)",
        ),
        // Deep tails in BOTH directions (tiny x -> beta/x huge, huge x -> beta/x tiny)
        ("deep_right", "observe 0.0 ~ inv_gamma(a, b) | cens(1e8, _)"),
        ("deep_left", "observe 0.0 ~ inv_gamma(a, b) | cens(_, 0.01)"),
        (
            "deep_iv_upper",
            "observe 0.0 ~ inv_gamma(a, b) | cens(100.0, 200.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("inv_gamma/{tag}"), &src, pts);
    }

    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0.0 ~ inv_gamma(a, b) | cens(-1.0, _)",
            0.0,
        ),
        (
            "cens_lo_zero",
            "observe 0.0 ~ inv_gamma(a, b) | cens(0.0, _)",
            0.0,
        ),
        (
            "cens_lo_subnormal_overflow_ratio",
            "observe 0.0 ~ inv_gamma(2.0, 1.0) | cens(1e-310, _)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(&format!("inv_gamma/{tag}"), &src, &[0.8, 0.3], expected);
    }

    for (tag, obs) in [
        (
            "cens_hi_zero",
            "observe 0.0 ~ inv_gamma(a, b) | cens(_, 0.0)",
        ),
        (
            "cens_hi_neg",
            "observe 0.0 ~ inv_gamma(a, b) | cens(_, -0.5)",
        ),
        (
            "cens_iv_below",
            "observe 0.0 ~ inv_gamma(a, b) | cens(-2.0, 0.0)",
        ),
        (
            "cens_hi_subnormal_overflow_ratio",
            "observe 0.0 ~ inv_gamma(2.0, 1.0) | cens(_, 1e-310)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("inv_gamma/{tag}"), &src, &[0.8, 0.3]);
    }
}

// ============================================================================
// 5. beta(alpha, beta)
// ============================================================================

#[test]
fn parity_beta_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[0.8, 1.1], &[-0.4, 0.5], &[2.3, 1.7]];

    for (tag, obs) in [
        ("trunc_lo", "observe 0.5 ~ beta(a, b) | trunc(0.2, _)"),
        ("trunc_hi", "observe 0.5 ~ beta(a, b) | trunc(_, 0.8)"),
        ("trunc_both", "observe 0.5 ~ beta(a, b) | trunc(0.2, 0.8)"),
        (
            "trunc_clamp_lo",
            "observe 0.5 ~ beta(a, b) | trunc(-0.5, 0.8)",
        ),
        (
            "trunc_clamp_hi",
            "observe 0.5 ~ beta(a, b) | trunc(0.2, 1.5)",
        ),
        (
            "trunc_clamp_both",
            "observe 0.5 ~ beta(a, b) | trunc(-0.5, 1.5)",
        ),
        ("cens_lo", "observe 0.5 ~ beta(a, b) | cens(0.65, _)"),
        ("cens_hi", "observe 0.5 ~ beta(a, b) | cens(_, 0.35)"),
        ("cens_iv", "observe 0.5 ~ beta(a, b) | cens(0.2, 0.8)"),
        (
            "cens_iv_clamp_lo",
            "observe 0.5 ~ beta(a, b) | cens(-0.5, 0.6)",
        ),
        (
            "cens_iv_clamp_hi",
            "observe 0.5 ~ beta(a, b) | cens(0.4, 1.5)",
        ),
        // Deep tails near 0 and 1
        ("deep_right", "observe 0.5 ~ beta(a, b) | cens(0.999999, _)"),
        ("deep_left", "observe 0.5 ~ beta(a, b) | cens(_, 1e-10)"),
        (
            "deep_iv_upper",
            "observe 0.5 ~ beta(a, b) | cens(0.999, 0.9999)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("beta/{tag}"), &src, pts);
    }

    // Clamped to log(1) = 0.0
    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0.5 ~ beta(a, b) | cens(-0.5, _)",
            0.0,
        ),
        (
            "cens_lo_zero",
            "observe 0.5 ~ beta(a, b) | cens(0.0, _)",
            0.0,
        ),
        (
            "cens_hi_one",
            "observe 0.5 ~ beta(a, b) | cens(_, 1.0)",
            0.0,
        ),
        (
            "cens_hi_above",
            "observe 0.5 ~ beta(a, b) | cens(_, 1.5)",
            0.0,
        ),
        (
            "cens_iv_full",
            "observe 0.5 ~ beta(a, b) | cens(-0.5, 1.5)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(&format!("beta/{tag}"), &src, &[0.8, 1.1], expected);
    }

    // Clamped to OutsideSupport
    for (tag, obs) in [
        ("cens_lo_one", "observe 0.5 ~ beta(a, b) | cens(1.0, _)"),
        ("cens_lo_above", "observe 0.5 ~ beta(a, b) | cens(1.5, _)"),
        ("cens_hi_zero", "observe 0.5 ~ beta(a, b) | cens(_, 0.0)"),
        ("cens_hi_neg", "observe 0.5 ~ beta(a, b) | cens(_, -0.2)"),
        (
            "cens_iv_below",
            "observe 0.5 ~ beta(a, b) | cens(-1.0, 0.0)",
        ),
        ("cens_iv_above", "observe 0.5 ~ beta(a, b) | cens(1.0, 2.0)"),
    ] {
        let src = format!(
            "model M() {{\n\
             a: positive ~ exponential(0.5)\n\
             b: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("beta/{tag}"), &src, &[0.8, 1.1]);
    }
}

// ============================================================================
// 6. cauchy(loc, scale)
// ============================================================================

#[test]
fn parity_cauchy_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[0.3, 0.2], &[-1.2, -0.4], &[2.5, 0.8]];

    for (tag, obs) in [
        ("trunc_lo", "observe 1.2 ~ cauchy(loc, s) | trunc(-1.0, _)"),
        ("trunc_hi", "observe 0.5 ~ cauchy(loc, s) | trunc(_, 2.0)"),
        (
            "trunc_both",
            "observe 0.5 ~ cauchy(loc, s) | trunc(-1.0, 2.0)",
        ),
        ("cens_lo", "observe 0.0 ~ cauchy(loc, s) | cens(1.5, _)"),
        ("cens_hi", "observe 0.0 ~ cauchy(loc, s) | cens(_, -0.5)"),
        ("cens_iv", "observe 0.0 ~ cauchy(loc, s) | cens(-1.0, 2.0)"),
        // Deep tails where naive 0.5 - atan(z)/pi cancels completely
        ("deep_right", "observe 0.0 ~ cauchy(loc, s) | cens(1e12, _)"),
        ("deep_left", "observe 0.0 ~ cauchy(loc, s) | cens(_, -1e12)"),
        (
            "deep_iv_upper",
            "observe 0.0 ~ cauchy(loc, s) | cens(1e6, 2e6)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             loc ~ normal(0, 2)\n\
             s: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("cauchy/{tag}"), &src, pts);
    }

    let inv_src = r"
model M() {
    loc ~ normal(0, 2)
    s: positive ~ exponential(1)
    observe 0.0 ~ cauchy(loc, s) | cens(2.0, 1.0)
}";
    assert_outside_support_parity("cauchy/cens_inverted", inv_src, &[0.3, 0.2]);
}

// ============================================================================
// 7. laplace(mu, b)
// ============================================================================

#[test]
fn parity_laplace_trunc_cens_edges_and_deep_tails() {
    let pts: &[&[f64]] = &[&[0.4, 0.2], &[-1.1, -0.3], &[1.8, 0.6]];

    for (tag, obs) in [
        ("trunc_lo", "observe 1.0 ~ laplace(mu, b) | trunc(-0.5, _)"),
        ("trunc_hi", "observe 0.5 ~ laplace(mu, b) | trunc(_, 2.5)"),
        (
            "trunc_both",
            "observe 0.8 ~ laplace(mu, b) | trunc(-0.5, 2.5)",
        ),
        ("cens_lo", "observe 0.0 ~ laplace(mu, b) | cens(1.5, _)"),
        ("cens_hi", "observe 0.0 ~ laplace(mu, b) | cens(_, -0.5)"),
        ("cens_iv", "observe 0.0 ~ laplace(mu, b) | cens(-0.5, 2.5)"),
        // Deep tails (naive log(1 - cdf) underflows to -inf)
        (
            "deep_right",
            "observe 0.0 ~ laplace(mu, b) | cens(200.0, _)",
        ),
        (
            "deep_left",
            "observe 0.0 ~ laplace(mu, b) | cens(_, -200.0)",
        ),
        (
            "deep_iv_upper",
            "observe 0.0 ~ laplace(mu, b) | cens(80.0, 90.0)",
        ),
        (
            "deep_iv_lower",
            "observe 0.0 ~ laplace(mu, b) | cens(-90.0, -80.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             mu ~ normal(0, 2)\n\
             b: positive ~ exponential(1)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("laplace/{tag}"), &src, pts);
    }

    let inv_src = r"
model M() {
    mu ~ normal(0, 2)
    b: positive ~ exponential(1)
    observe 0.0 ~ laplace(mu, b) | cens(2.0, 1.0)
}";
    assert_outside_support_parity("laplace/cens_inverted", inv_src, &[0.4, 0.2]);
}

// ============================================================================
// 8. uniform(lo, hi)
// ============================================================================

#[test]
fn parity_uniform_trunc_cens_edges_and_deep_tails() {
    // Active parameter bounds: lo ~ normal(0, 1), width: positive ~ exponential(0.5), hi = lo + width.
    // At q = [0.0, ln(4.0)], (lo, hi) = (0.0, 4.0); at q = [-0.5, ln(5.0)], (lo, hi) = (-0.5, 4.5).
    let pts: &[&[f64]] = &[&[0.0, 4.0_f64.ln()], &[-0.5, 5.0_f64.ln()]];

    for (tag, obs) in [
        (
            "trunc_lo",
            "observe 2.0 ~ uniform(lo, lo + w) | trunc(0.5, _)",
        ),
        (
            "trunc_hi",
            "observe 1.5 ~ uniform(lo, lo + w) | trunc(_, 2.5)",
        ),
        (
            "trunc_both",
            "observe 1.5 ~ uniform(lo, lo + w) | trunc(0.5, 2.5)",
        ),
        (
            "trunc_clamp_lo",
            "observe 1.5 ~ uniform(lo, lo + w) | trunc(-5.0, 2.5)",
        ),
        (
            "trunc_clamp_hi",
            "observe 1.5 ~ uniform(lo, lo + w) | trunc(0.5, 10.0)",
        ),
        (
            "trunc_clamp_both",
            "observe 1.5 ~ uniform(lo, lo + w) | trunc(-5.0, 10.0)",
        ),
        (
            "cens_lo",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(1.2, _)",
        ),
        (
            "cens_hi",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(_, 1.5)",
        ),
        (
            "cens_iv",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(0.8, 2.2)",
        ),
        (
            "cens_iv_clamp_lo",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(-5.0, 1.5)",
        ),
        (
            "cens_iv_clamp_hi",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(1.2, 10.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lo ~ normal(0, 1)\n\
             w: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("uniform/{tag}"), &src, pts);
    }

    // Deep near-endpoint tails (1e-4 and 1e-6 inside support boundary).
    for (tag, obs, fd_h) in [
        (
            "deep_near_hi_1e4",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(3.9999, _)",
            1e-7,
        ),
        (
            "deep_near_lo_1e4",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(_, 0.0001)",
            1e-7,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lo ~ normal(0, 1)\n\
             w: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        let (model, post) = compile_and_bind(&src, "M", true);
        let data = DataEnv::new();
        let mut ev = post.evaluator();
        let q = [0.0, 4.0_f64.ln()];
        let mut grad = [0.0, 0.0];
        let Outcome::Finite(lp_c) = ev.value_grad(&q, &mut grad) else {
            panic!("[uniform/{tag}] compiled eval failed");
        };
        let Outcome::Finite(lp_r) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("[uniform/{tag}] ref eval failed");
        };
        assert!((lp_c - lp_r).abs() <= 1e-12 * (1.0 + lp_r.abs()));
        let fd = fd_grad_with_h(&post, &q, fd_h);
        for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (g - f).abs() <= 1e-8 * (1.0 + f.abs()),
                "[uniform/{tag}] grad[{i}] mismatch: {g:.12e} vs {f:.12e}"
            );
        }
    }
    // Ultra-close 1e-6 endpoint check against exact analytical derivative (beyond FD resolution).
    let ultra_src = r"
model M() {
    lo ~ normal(0, 1)
    w: positive ~ exponential(0.5)
    observe 1.0 ~ uniform(lo, lo + w) | cens(3.999999, _)
}";
    let (umodel, upost) = compile_and_bind(ultra_src, "M", true);
    let mut uev = upost.evaluator();
    let uq = [0.0, 4.0_f64.ln()];
    let mut ugrad = [0.0, 0.0];
    let Outcome::Finite(ulp_c) = uev.value_grad(&uq, &mut ugrad) else {
        panic!("[uniform/deep_near_hi_1e6] compiled eval failed");
    };
    let Outcome::Finite(ulp_r) = ref_unconstrained_lp(&umodel, &upost, &DataEnv::new(), &uq) else {
        panic!("[uniform/deep_near_hi_1e6] ref eval failed");
    };
    assert!((ulp_c - ulp_r).abs() <= 1e-12 * (1.0 + ulp_r.abs()));
    let eps_rem = 4.0 - 3.999_999;
    let exact_g_lo = 1.0 / eps_rem; // d/dlo [ln(lo + w - c) - ln(w) - 0.5 lo^2] at lo=0
    let exact_g_logw = 4.0 / eps_rem - 1.0 - 0.5 * 4.0 + 1.0; // + d/d(log w) [-0.5*w + log w]
    assert!(
        (ugrad[0] - exact_g_lo).abs() <= 1e-12 * exact_g_lo,
        "[uniform/deep_near_hi_1e6] grad[0]: {} vs exact {exact_g_lo}",
        ugrad[0]
    );
    assert!(
        (ugrad[1] - exact_g_logw).abs() <= 1e-12 * exact_g_logw,
        "[uniform/deep_near_hi_1e6] grad[1]: {} vs exact {exact_g_logw}",
        ugrad[1]
    );

    for (tag, obs, expected) in [
        (
            "cens_lo_below",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(-5.0, _)",
            0.0,
        ),
        (
            "cens_hi_above",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(_, 10.0)",
            0.0,
        ),
        (
            "cens_iv_full",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(-5.0, 10.0)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lo ~ normal(0, 1)\n\
             w: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(
            &format!("uniform/{tag}"),
            &src,
            &[0.0, 4.0_f64.ln()],
            expected,
        );
    }

    for (tag, obs) in [
        (
            "cens_lo_above",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(10.0, _)",
        ),
        (
            "cens_hi_below",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(_, -5.0)",
        ),
        (
            "cens_iv_below",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(-5.0, -1.0)",
        ),
        (
            "cens_iv_above",
            "observe 1.0 ~ uniform(lo, lo + w) | cens(10.0, 12.0)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lo ~ normal(0, 1)\n\
             w: positive ~ exponential(0.5)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("uniform/{tag}"), &src, &[0.0, 4.0_f64.ln()]);
    }
}

// ============================================================================
// 9. poisson(lambda)
// ============================================================================

#[test]
fn parity_poisson_trunc_cens_edges_deep_tails_and_normalization() {
    let pts: &[&[f64]] = &[&[0.5], &[1.6], &[2.5]];

    for (tag, obs) in [
        ("trunc_zero", "observe 2 ~ poisson(lam) | trunc(1, _)"),
        ("trunc_hi", "observe 2 ~ poisson(lam) | trunc(_, 5)"),
        ("trunc_both", "observe 3 ~ poisson(lam) | trunc(1, 5)"),
        ("trunc_clamp_lo", "observe 2 ~ poisson(lam) | trunc(-2, 5)"),
        ("trunc_lo_zero", "observe 0 ~ poisson(lam) | trunc(0, _)"),
        ("cens_lo", "observe 0 ~ poisson(lam) | cens(4, _)"),
        ("cens_lo_frac", "observe 0 ~ poisson(lam) | cens(4.7, _)"),
        ("cens_hi", "observe 0 ~ poisson(lam) | cens(_, 3)"),
        ("cens_hi_frac", "observe 0 ~ poisson(lam) | cens(_, 3.9)"),
        ("cens_iv", "observe 0 ~ poisson(lam) | cens(1, 5)"),
        ("cens_iv_clamp_lo", "observe 0 ~ poisson(lam) | cens(-2, 3)"),
        // Deep tails where naive log(1 - cdf) underflows to -inf
        ("deep_right", "observe 0 ~ poisson(lam) | cens(150, _)"),
        ("deep_iv_upper", "observe 0 ~ poisson(lam) | cens(80, 90)"),
    ] {
        let src = format!(
            "model M() {{\n\
             lam: positive ~ exponential(0.2)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("poisson/{tag}"), &src, pts);
    }

    // Exact clamped values & single-point truncation normalization (`logp == 0`)
    for (tag, obs, expected) in [
        ("cens_lo_neg", "observe 0 ~ poisson(lam) | cens(-1, _)", 0.0),
        (
            "cens_lo_neg_frac",
            "observe 0 ~ poisson(lam) | cens(-0.1, _)",
            0.0,
        ),
        (
            "trunc_single_point",
            "observe 3 ~ poisson(lam) | trunc(3, 3)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lam: positive ~ exponential(0.2)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(&format!("poisson/{tag}"), &src, &[1.5], expected);
    }

    // Out-of-support edge cases
    for (tag, obs) in [
        ("cens_hi_neg", "observe 0 ~ poisson(lam) | cens(_, -1)"),
        (
            "cens_hi_neg_frac",
            "observe 0 ~ poisson(lam) | cens(_, -0.1)",
        ),
        ("cens_iv_below", "observe 0 ~ poisson(lam) | cens(-3, -1)"),
        (
            "cens_iv_no_int",
            "observe 0 ~ poisson(lam) | cens(1.2, 1.8)",
        ),
        (
            "trunc_empty_frac",
            "observe 2 ~ poisson(lam) | trunc(2.2, 2.8)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             lam: positive ~ exponential(0.2)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("poisson/{tag}"), &src, &[1.5]);
    }

    // Exact discrete PMF normalization check: sum_{k=2}^{6} exp(logp_trunc(k)) == 1.0!
    let prior_src = "model M() { lam: positive ~ exponential(0.2) }";
    let (_, prior_post) = compile_and_bind(prior_src, "M", false);
    let mut prior_ev = prior_post.evaluator();
    let mut g = [0.0];
    let Outcome::Finite(lp_prior) = prior_ev.value_grad(&[1.4], &mut g) else {
        panic!("prior eval failed");
    };
    let mut mass = 0.0;
    for k in 2..=6 {
        let src = format!(
            "model M() {{\n\
             lam: positive ~ exponential(0.2)\n\
             observe {k} ~ poisson(lam) | trunc(2, 6)\n\
             }}"
        );
        let (_, post) = compile_and_bind(&src, "M", true);
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&[1.4], &mut g) else {
            panic!("trunc poisson eval failed at k={k}");
        };
        mass += (lp - lp_prior).exp();
    }
    assert!(
        (mass - 1.0).abs() < 1e-13,
        "truncated Poisson(2..=6) PMF sum = {mass:.16} != 1.0"
    );
}

// ============================================================================
// 10. binomial(n, p)
// ============================================================================

#[test]
fn parity_binomial_trunc_cens_edges_deep_tails_and_normalization() {
    let pts: &[&[f64]] = &[&[-1.1], &[0.0], &[0.9]];

    for (tag, obs) in [
        ("trunc_zero", "observe 3 ~ binomial(10, p) | trunc(1, _)"),
        ("trunc_hi", "observe 3 ~ binomial(10, p) | trunc(_, 7)"),
        ("trunc_both", "observe 4 ~ binomial(10, p) | trunc(2, 7)"),
        (
            "trunc_clamp_both",
            "observe 4 ~ binomial(10, p) | trunc(-1, 12)",
        ),
        ("cens_lo", "observe 0 ~ binomial(10, p) | cens(6, _)"),
        ("cens_lo_frac", "observe 0 ~ binomial(10, p) | cens(6.8, _)"),
        ("cens_hi", "observe 0 ~ binomial(10, p) | cens(_, 3)"),
        ("cens_iv", "observe 0 ~ binomial(10, p) | cens(2, 7)"),
        (
            "cens_iv_clamp_lo",
            "observe 0 ~ binomial(10, p) | cens(-2, 4)",
        ),
        (
            "cens_iv_clamp_hi",
            "observe 0 ~ binomial(10, p) | cens(4, 15)",
        ),
        // Deep tails where naive log(1 - cdf) underflows to -inf
        ("deep_right", "observe 0 ~ binomial(200, p) | cens(170, _)"),
        ("deep_left", "observe 0 ~ binomial(200, p) | cens(_, 10)"),
        (
            "deep_iv_upper",
            "observe 0 ~ binomial(200, p) | cens(160, 175)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             p: unit ~ beta(2, 2)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("binomial/{tag}"), &src, pts);
    }

    // Exact clamped values at 0 and n endpoints + single-point truncation
    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0 ~ binomial(10, p) | cens(-1, _)",
            0.0,
        ),
        (
            "cens_hi_n",
            "observe 0 ~ binomial(10, p) | cens(_, 10)",
            0.0,
        ),
        (
            "cens_hi_above_n",
            "observe 0 ~ binomial(10, p) | cens(_, 15)",
            0.0,
        ),
        (
            "cens_iv_full",
            "observe 0 ~ binomial(10, p) | cens(-2, 15)",
            0.0,
        ),
        (
            "trunc_top_single",
            "observe 10 ~ binomial(10, p) | trunc(10, _)",
            0.0,
        ),
        (
            "trunc_mid_single",
            "observe 4 ~ binomial(10, p) | trunc(4, 4)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             p: unit ~ beta(2, 2)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(&format!("binomial/{tag}"), &src, &[0.3], expected);
    }

    // Out-of-support edge cases
    for (tag, obs) in [
        ("cens_lo_n", "observe 0 ~ binomial(10, p) | cens(10, _)"),
        (
            "cens_lo_above_n",
            "observe 0 ~ binomial(10, p) | cens(12, _)",
        ),
        ("cens_hi_neg", "observe 0 ~ binomial(10, p) | cens(_, -1)"),
        (
            "cens_iv_above_n",
            "observe 0 ~ binomial(10, p) | cens(10, 15)",
        ),
        (
            "cens_iv_below_0",
            "observe 0 ~ binomial(10, p) | cens(-3, -1)",
        ),
        (
            "trunc_above_n",
            "observe 10 ~ binomial(10, p) | trunc(11, _)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             p: unit ~ beta(2, 2)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("binomial/{tag}"), &src, &[0.3]);
    }

    // Exact discrete PMF normalization check: sum_{k=2}^{7} exp(logp_trunc(k)) == 1.0!
    let prior_src = "model M() { p: unit ~ beta(2, 2) }";
    let (_, prior_post) = compile_and_bind(prior_src, "M", false);
    let mut prior_ev = prior_post.evaluator();
    let mut g = [0.0];
    let Outcome::Finite(lp_prior) = prior_ev.value_grad(&[-0.4], &mut g) else {
        panic!("prior eval failed");
    };
    let mut mass = 0.0;
    for k in 2..=7 {
        let src = format!(
            "model M() {{\n\
             p: unit ~ beta(2, 2)\n\
             observe {k} ~ binomial(10, p) | trunc(2, 7)\n\
             }}"
        );
        let (_, post) = compile_and_bind(&src, "M", true);
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&[-0.4], &mut g) else {
            panic!("trunc binomial eval failed at k={k}");
        };
        mass += (lp - lp_prior).exp();
    }
    assert!(
        (mass - 1.0).abs() < 1e-13,
        "truncated Binomial(10, p; 2..=7) PMF sum = {mass:.16} != 1.0"
    );
}

// ============================================================================
// 11. neg_binomial_2(mu, phi)
// ============================================================================

#[test]
fn parity_neg_binomial_2_trunc_cens_edges_deep_tails_and_normalization() {
    let pts: &[&[f64]] = &[&[1.1, 1.4], &[0.3, -0.5], &[2.2, 3.0]];

    for (tag, obs) in [
        (
            "trunc_zero",
            "observe 3 ~ neg_binomial_2(mu, phi) | trunc(1, _)",
        ),
        (
            "trunc_hi",
            "observe 2 ~ neg_binomial_2(mu, phi) | trunc(_, 6)",
        ),
        (
            "trunc_both",
            "observe 4 ~ neg_binomial_2(mu, phi) | trunc(2, 6)",
        ),
        (
            "trunc_clamp_lo",
            "observe 3 ~ neg_binomial_2(mu, phi) | trunc(-2, 6)",
        ),
        (
            "trunc_lo_zero",
            "observe 0 ~ neg_binomial_2(mu, phi) | trunc(0, _)",
        ),
        (
            "cens_lo",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(5, _)",
        ),
        (
            "cens_lo_frac",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(5.8, _)",
        ),
        (
            "cens_hi",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(_, 3)",
        ),
        (
            "cens_iv",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(1, 6)",
        ),
        (
            "cens_iv_clamp_lo",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(-2, 4)",
        ),
        // Deep tails where naive log(1 - cdf) underflows to -inf
        (
            "deep_right",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(500, _)",
        ),
        (
            "deep_iv_upper",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(100, 120)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             mu: positive ~ exponential(0.2)\n\
             phi: positive ~ exponential(0.3)\n\
             {obs}\n\
             }}"
        );
        assert_finite_parity_and_grad(&format!("neg_binomial_2/{tag}"), &src, pts);
    }

    // Extreme ratio (phi = 1e6 >> mu = 2): cancellation-free `log_inc_beta_ratio`!
    let ratio_src = r"
model M() {
    mu: positive ~ exponential(0.5)
    phi: positive ~ exponential(1e-7)
    observe 0 ~ neg_binomial_2(mu, phi) | cens(20, _)
    observe 0 ~ neg_binomial_2(mu, phi) | cens(_, 3)
}";
    assert_finite_parity_and_grad(
        "neg_binomial_2/extreme_ratio",
        ratio_src,
        &[&[2.0_f64.ln(), 1e6_f64.ln()]],
    );

    // Exact clamped values & single-point truncation
    for (tag, obs, expected) in [
        (
            "cens_lo_neg",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(-1, _)",
            0.0,
        ),
        (
            "trunc_single_point",
            "observe 3 ~ neg_binomial_2(mu, phi) | trunc(3, 3)",
            0.0,
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             mu: positive ~ exponential(0.2)\n\
             phi: positive ~ exponential(0.3)\n\
             {obs}\n\
             }}"
        );
        assert_exact_clamped_value(
            &format!("neg_binomial_2/{tag}"),
            &src,
            &[1.1, 1.4],
            expected,
        );
    }

    // Out-of-support edge cases
    for (tag, obs) in [
        (
            "cens_hi_neg",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(_, -1)",
        ),
        (
            "cens_iv_below",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(-3, -1)",
        ),
        (
            "cens_iv_no_int",
            "observe 0 ~ neg_binomial_2(mu, phi) | cens(2.1, 2.9)",
        ),
    ] {
        let src = format!(
            "model M() {{\n\
             mu: positive ~ exponential(0.2)\n\
             phi: positive ~ exponential(0.3)\n\
             {obs}\n\
             }}"
        );
        assert_outside_support_parity(&format!("neg_binomial_2/{tag}"), &src, &[1.1, 1.4]);
    }

    // Exact discrete PMF normalization check: sum_{k=1}^{8} exp(logp_trunc(k)) == 1.0!
    let prior_src =
        "model M() { mu: positive ~ exponential(0.2)\n phi: positive ~ exponential(0.3) }";
    let (_, prior_post) = compile_and_bind(prior_src, "M", false);
    let mut prior_ev = prior_post.evaluator();
    let mut g = [0.0, 0.0];
    let Outcome::Finite(lp_prior) = prior_ev.value_grad(&[1.1, 1.4], &mut g) else {
        panic!("prior eval failed");
    };
    let mut mass = 0.0;
    for k in 1..=8 {
        let src = format!(
            "model M() {{\n\
             mu: positive ~ exponential(0.2)\n\
             phi: positive ~ exponential(0.3)\n\
             observe {k} ~ neg_binomial_2(mu, phi) | trunc(1, 8)\n\
             }}"
        );
        let (_, post) = compile_and_bind(&src, "M", true);
        let mut ev = post.evaluator();
        let Outcome::Finite(lp) = ev.value_grad(&[1.1, 1.4], &mut g) else {
            panic!("trunc neg_binomial_2 eval failed at k={k}");
        };
        mass += (lp - lp_prior).exp();
    }
    assert!(
        (mass - 1.0).abs() < 1e-13,
        "truncated NegBin2(1..=8) PMF sum = {mass:.16} != 1.0"
    );
}

// ============================================================================
// Plated combined multi-family test (all 11 families in one plated model)
// ============================================================================

#[test]
fn parity_plated_mixed_all_11_families_trunc_and_cens() {
    let src = r"
model AllEleven[N](
    y_t: real[N],
    y_ht: real[N],
    y_g: real[N],
    y_ig: real[N],
    y_b: real[N],
    y_c: real[N],
    y_l: real[N],
    y_u: real[N],
    y_p: int[N],
    y_bin: int[N],
    y_nb: int[N],
) {
    nu: positive ~ exponential(0.3)
    mu ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    a: positive ~ exponential(0.5)
    b: positive ~ exponential(0.5)
    p: unit ~ beta(2, 2)
    lo ~ normal(0, 1)
    w: positive ~ exponential(0.5)
    plate i in N {
        observe y_t[i] ~ student_t(nu, mu, sigma) | trunc(-2.0, 4.0)
        observe y_ht[i] ~ half_student_t(nu, sigma) | cens(y_ht[i], _)
        observe y_g[i] ~ gamma(a, b) | trunc(0.2, 6.0)
        observe y_ig[i] ~ inv_gamma(a, b) | cens(_, y_ig[i])
        observe y_b[i] ~ beta(a, b) | trunc(0.05, 0.95)
        observe y_c[i] ~ cauchy(mu, sigma) | cens(-1.0, y_c[i])
        observe y_l[i] ~ laplace(mu, sigma) | trunc(-3.0, 3.0)
        observe y_u[i] ~ uniform(lo, lo + w) | trunc(0.2, 2.5)
        observe y_p[i] ~ poisson(a) | trunc(1, 8)
        observe y_bin[i] ~ binomial(10, p) | cens(y_bin[i], _)
        observe y_nb[i] ~ neg_binomial_2(a, b) | cens(_, y_nb[i])
    }
}";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("AllEleven")).expect("compile");
    check_model(&model).expect("check_model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y_t", vec![-0.5, 0.8, 2.1])
        .with_reals("y_ht", vec![0.4, 1.5, 3.2])
        .with_reals("y_g", vec![0.5, 1.8, 3.5])
        .with_reals("y_ig", vec![0.6, 1.4, 2.9])
        .with_reals("y_b", vec![0.2, 0.5, 0.8])
        .with_reals("y_c", vec![0.5, 1.5, 4.0])
        .with_reals("y_l", vec![-1.2, 0.3, 1.9])
        .with_reals("y_u", vec![0.6, 1.2, 2.1])
        .with_ints("y_p", vec![1, 3, 6])
        .with_ints("y_bin", vec![2, 5, 8])
        .with_ints("y_nb", vec![0, 2, 5]);

    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y_t", vec![-0.5, 0.8, 2.1])
        .with_reals("y_ht", vec![0.4, 1.5, 3.2])
        .with_reals("y_g", vec![0.5, 1.8, 3.5])
        .with_reals("y_ig", vec![0.6, 1.4, 2.9])
        .with_reals("y_b", vec![0.2, 0.5, 0.8])
        .with_reals("y_c", vec![0.5, 1.5, 4.0])
        .with_reals("y_l", vec![-1.2, 0.3, 1.9])
        .with_reals("y_u", vec![0.6, 1.2, 2.1])
        .with_ints("y_p", vec![1, 3, 6])
        .with_ints("y_bin", vec![2, 5, 8])
        .with_ints("y_nb", vec![0, 2, 5]);

    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    assert!(post.direct_compiled_density().is_some());

    let q = vec![1.2, 0.3, 0.2, 0.9, 0.6, -0.2, -0.2, 4.0_f64.ln()];
    let mut ev = post.evaluator();
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(lp_c) = ev.value_grad(&q, &mut grad) else {
        panic!("plated compiled eval failed");
    };
    let Outcome::Finite(lp_r) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("plated ref eval failed");
    };
    assert!(
        (lp_c - lp_r).abs() <= 1e-12 * (1.0 + lp_r.abs()),
        "plated parity mismatch: compiled={lp_c:.16e} ref={lp_r:.16e}"
    );
    let fd = fd_grad(&post, &q);
    for (i, (&g, &f)) in grad.iter().zip(&fd).enumerate() {
        assert!(
            (g - f).abs() <= 1e-8 * (1.0 + f.abs()) + 1e-10 * lp_r.abs(),
            "plated grad[{i}] mismatch: compiled={g:.12e} fd={f:.12e}"
        );
    }
}
