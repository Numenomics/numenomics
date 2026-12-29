//! Regression tests for Numenomics/numenomics#216:
//! 1. `kumaraswamy(a, b)` in `CompiledDensity` (observed + latent unit bijector + support guards).
//! 2. `pow(x, a)`, `atan(...)`, `cauchit_inv(...)`, `tan_half_inv(...)` in `CompiledDensity`
//!    (exact parity with `RefInterpreter` and finite-difference gradients).
//! 3. Pass 0 / lowering compile-time rejection of unknown functions (`totally_made_up_fn`,
//!    `asin`, `acos`, `rayleigh_cdf`, `erf`, `erfc`) while allowing `<dist>_rng` inside `emit`.
//! 4. Chained distribution modifiers (`| cens(...) | weight(...)`, `| trunc(...) | weight(...)`,
//!    `| mi(...) | cens(...) | weight(...)`, custom `dist`, formatter round-trip, duplicate &
//!    conflicting modifier rejection, `RefInterpreter == CompiledDensity`, and FD gradients).

use numenomics_model::{
    Atom, Bounds, CheckErrorKind, DistFamily, DistModifier, ExprKind, FactorKind, FactorRole,
    KernelId, Literal, Model, Outcome, Posterior, SourceSpan, Stage, Support, Ty, VarKind,
    check_model,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source, parse_file};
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
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name)).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    let mut ev = post.evaluator();

    for q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled logp at q={q:?}");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, data_env, q) else {
            panic!("expected finite ref logp at q={q:?}");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10,
            "{model_name} at {q:?}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let fd = fd_grad(&post, q, 1e-6);
        for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (ga - gf).abs() < 1e-6 * (1.0 + gf.abs()),
                "{model_name} at {q:?} coord {i}: analytic={ga:.10}, fd={gf:.10}"
            );
        }
    }
}

#[test]
fn kumaraswamy_observed_and_latent_parity_and_guards() {
    let src = r"
model kum_model[Obs](y: real[Obs], z: real) {
    a: positive ~ exponential(1.0)
    b: positive ~ exponential(1.0)
    p: unit ~ kumaraswamy(a, b)
    plate i in Obs {
        observe y[i] ~ kumaraswamy(a, b)
    }
    observe z ~ normal(p, 1.0)
}
";
    let bound = BoundData::new()
        .with_dim("Obs", 3)
        .with_reals("y", vec![0.15, 0.55, 0.92])
        .with_reals("z", vec![0.4]);
    let data = DataEnv::new()
        .with_dim("Obs", 3)
        .with_reals("y", vec![0.15, 0.55, 0.92])
        .with_reals("z", vec![0.4]);
    assert_parity_and_fd(
        src,
        "kum_model",
        &bound,
        &data,
        &[
            vec![0.3, 0.7, -0.4],
            vec![-0.5, 1.1, 0.8],
            vec![1.2, -0.3, 4.0],
        ],
    );

    // Out-of-support observations (y <= 0 or y >= 1) must yield OutsideSupport (`-inf`),
    // matching `RefInterpreter`.
    let obs_src = r"
model kum_obs(y: real) {
    a: positive ~ exponential(1.0)
    b: positive ~ exponential(1.0)
    observe y ~ kumaraswamy(a, b)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(obs_src, &reg, Some("kum_obs")).expect("compile");
    for bad_y in [0.0, -0.1, 1.0, 1.5] {
        let bound_bad = BoundData::new().with_reals("y", vec![bad_y]);
        let data_bad = DataEnv::new().with_reals("y", vec![bad_y]);
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &bound_bad).expect("bind");
        let mut ev = post.evaluator();
        let q = [0.2, 0.3];
        let mut g = [0.0, 0.0];
        assert!(matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport));
        assert!(matches!(
            ref_unconstrained_lp(&model, &post, &data_bad, &q),
            Outcome::OutsideSupport
        ));
    }
}

#[test]
fn trig_atan_and_pow_compiled_density_parity_and_fd() {
    // Exact minimal reproducer from issue #216 + cauchit_inv & tan_half_inv + Stan asin rewrite.
    let src = r"
model trig_and_pow[Obs](x: real[Obs], y: real[Obs]) {
    a: positive ~ exponential(1)
    plate i in Obs {
        mu_i = atan(pow(x[i], a)) + cauchit_inv(a - 1.0) + 0.1 * tan_half_inv(x[i] - a)
        observe y[i] ~ normal(mu_i, 1.0)
    }
}
";
    let bound = BoundData::new()
        .with_dim("Obs", 3)
        .with_reals("x", vec![0.4, 1.5, 2.3])
        .with_reals("y", vec![0.2, 1.1, 1.7]);
    let data = DataEnv::new()
        .with_dim("Obs", 3)
        .with_reals("x", vec![0.4, 1.5, 2.3])
        .with_reals("y", vec![0.2, 1.1, 1.7]);

    assert_parity_and_fd(
        src,
        "trig_and_pow",
        &bound,
        &data,
        &[vec![-0.4], vec![0.0], vec![0.8]],
    );

    // Also verify Stan's `asin(u) -> atan(u / sqrt(1 - square(u)))` pattern with dynamic parameter.
    let asin_src = r"
model stan_asin_pattern[Obs](y: real[Obs]) {
    u: interval(-0.9, 0.9) ~ normal(0.0, 1.0)
    plate i in Obs {
        observe y[i] ~ normal(atan(u / sqrt(1.0 - square(u))), 0.5)
    }
}
";
    let bound2 = BoundData::new()
        .with_dim("Obs", 2)
        .with_reals("y", vec![0.25, -0.1]);
    let data2 = DataEnv::new()
        .with_dim("Obs", 2)
        .with_reals("y", vec![0.25, -0.1]);
    assert_parity_and_fd(
        asin_src,
        "stan_asin_pattern",
        &bound2,
        &data2,
        &[vec![-0.6], vec![0.1], vec![0.9]],
    );
}

#[test]
fn unknown_functions_rejected_at_compile_time_and_check_model() {
    let reg = ModuleRegistry::new();
    for bad_call in [
        "totally_made_up_fn(x[i])",
        "asin(x[i])",
        "acos(x[i])",
        "rayleigh_cdf(x[i], a)",
        "erf(x[i])",
        "erfc(x[i])",
    ] {
        let src = format!(
            "model bad[Obs](x: real[Obs], y: real[Obs]) {{\n\
             a: positive ~ exponential(1)\n\
             plate i in Obs {{\n\
                 observe y[i] ~ normal({bad_call}, 1.0)\n\
             }}\n\
             }}\n"
        );
        let err = compile_source(&src, &reg, Some("bad"))
            .expect_err(&format!("expected compile rejection for `{bad_call}`"));
        let msg = err.to_string();
        assert!(
            msg.contains("unknown function"),
            "expected `unknown function` diagnostic for `{bad_call}`, got: {msg}"
        );
    }

    // `<dist>_rng` is valid in `emit`, rejected on deterministic bindings and inside `observe`.
    let ok_emit = r"
model ok_rng[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
    emit yrep = normal_rng(mu, 1)
}
";
    compile_source(ok_emit, &reg, Some("ok_rng")).expect("normal_rng in emit must compile");

    let bad_rng_in_det = r"
model bad_rng_det[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    z = normal_rng(mu, 1.0)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1)
    }
    emit yrep = z
}
";
    let err = compile_source(bad_rng_in_det, &reg, Some("bad_rng_det"))
        .expect_err("normal_rng in deterministic binding must be rejected at compile time");
    assert!(
        err.to_string().contains("StageViolation") || err.to_string().contains("Draw"),
        "expected StageViolation for deterministic *_rng binding, got: {err}"
    );

    let bad_rng_in_obs = r"
model bad_rng_obs[Obs](y: real[Obs]) {
    mu ~ normal(0, 1)
    plate i in Obs {
        observe y[i] ~ normal(normal_rng(mu, 1), 1)
    }
}
";
    assert!(
        compile_source(bad_rng_in_obs, &reg, Some("bad_rng_obs")).is_err(),
        "normal_rng inside observe must be rejected at compile time"
    );
}

#[test]
fn direct_ir_unknown_kernel_rejected_by_check_model() {
    let mut model = Model::new("direct_unknown_kernel", None, SourceSpan::SYNTHETIC);
    let mu = model.add_var(
        "mu",
        VarKind::Param,
        Ty::scalar_real(Stage::Param),
        None,
        SourceSpan::SYNTHETIC,
    );
    let mu_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(mu),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let one = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let bogus = model.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new("totally_made_up_fn"),
            args: vec![mu_ref],
        },
        SourceSpan::SYNTHETIC,
    );
    model.add_factor(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: mu_ref,
            args: vec![bogus, one],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    let errs = check_model(&model).expect_err("Pass 0 must reject unknown kernel call");
    assert!(
        errs.iter()
            .any(|e| e.kind == CheckErrorKind::UnknownRef
                && e.message.contains("totally_made_up_fn")),
        "expected UnknownRef diagnostic for totally_made_up_fn, got: {errs:?}"
    );
}

#[test]
fn chained_cens_and_weight_modifiers_roundtrip_parity_and_fd() {
    let src = "model weighted_survival[NObs, NCens](\n    t_obs: real[NObs],\n    w_obs: real[NObs],\n    t_cens: real[NCens],\n    w_cens: real[NCens],\n) {\n    rate: positive ~ gamma(2.0, 1.0)\n    plate i in NObs {\n        observe t_obs[i] ~ exponential(rate) | weight(w_obs[i])\n    }\n    plate j in NCens {\n        observe t_cens[j] ~ exponential(rate) | cens(t_cens[j], _) | weight(w_cens[j])\n    }\n}\n";

    // Formatter round-trip must preserve chained `| cens(...) | weight(...)`.
    let formatted = format_source(src).expect("format");
    assert_eq!(formatted, src, "formatter round-trip mismatch");
    let ast1 = parse_file(src, numenomics_model::FileId(0)).expect("parse1");
    let ast2 = parse_file(&formatted, numenomics_model::FileId(0)).expect("parse2");
    assert_eq!(ast1, ast2);

    let bound = BoundData::new()
        .with_dim("NObs", 2)
        .with_dim("NCens", 2)
        .with_reals("t_obs", vec![0.8, 1.4])
        .with_reals("w_obs", vec![1.0, 2.5])
        .with_reals("t_cens", vec![1.2, 2.0])
        .with_reals("w_cens", vec![1.5, 0.5]);
    let data = DataEnv::new()
        .with_dim("NObs", 2)
        .with_dim("NCens", 2)
        .with_reals("t_obs", vec![0.8, 1.4])
        .with_reals("w_obs", vec![1.0, 2.5])
        .with_reals("t_cens", vec![1.2, 2.0])
        .with_reals("w_cens", vec![1.5, 0.5]);

    assert_parity_and_fd(
        src,
        "weighted_survival",
        &bound,
        &data,
        &[vec![-0.4], vec![0.2], vec![0.9]],
    );

    // Reversed modifier order `| weight(...) | cens(...)` must produce identical content_hash
    // and identical log-density & gradient.
    let reversed = src.replace(
        "| cens(t_cens[j], _) | weight(w_cens[j])",
        "| weight(w_cens[j]) | cens(t_cens[j], _)",
    );
    let reg = ModuleRegistry::new();
    let m1 = compile_source(src, &reg, Some("weighted_survival")).expect("m1");
    let m2 = compile_source(&reversed, &reg, Some("weighted_survival")).expect("m2");
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "canonical modifier ordering must give identical content_hash"
    );
    let p1 = ReducedPosterior::bind(
        compile_plan(&m1, CompileOptions::default()).expect("p1"),
        &bound,
    )
    .expect("b1");
    let p2 = ReducedPosterior::bind(
        compile_plan(&m2, CompileOptions::default()).expect("p2"),
        &bound,
    )
    .expect("b2");
    let mut e1 = p1.evaluator();
    let mut e2 = p2.evaluator();
    let mut g1 = [0.0];
    let mut g2 = [0.0];
    let Outcome::Finite(lp1) = e1.value_grad(&[0.3], &mut g1) else {
        panic!("expected finite lp1");
    };
    let Outcome::Finite(lp2) = e2.value_grad(&[0.3], &mut g2) else {
        panic!("expected finite lp2");
    };
    assert!((lp1 - lp2).abs() < 1e-12, "lp1={lp1} lp2={lp2}");
    assert!((g1[0] - g2[0]).abs() < 1e-12, "g1={} g2={}", g1[0], g2[0]);
}

#[test]
fn chained_trunc_mi_and_weight_modifiers_parity_and_edge_cases() {
    let src = r"
model chained_trunc_mi[N](y: real[N], miss: bool[N], w: real[N]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | mi(miss[i]) | trunc(0.0, 5.0) | weight(w[i])
    }
}
";
    // Include a missing observation with an out-of-truncation sentinel (-99.0, must be skipped
    // cleanly with 0 contribution!) and a zero-weight observation inside [0, 5].
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, -99.0, 3.4])
        .with_ints("miss", vec![0, 1, 0])
        .with_reals("w", vec![2.0, 1.0, 0.0]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, -99.0, 3.4])
        .with_bools("miss", &[false, true, false])
        .with_reals("w", vec![2.0, 1.0, 0.0]);

    assert_parity_and_fd(
        src,
        "chained_trunc_mi",
        &bound,
        &data,
        &[vec![0.5, 0.2], vec![2.1, -0.3]],
    );

    // Out-of-truncation observation must still be OutsideSupport even with weight = 0!
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("chained_trunc_mi")).expect("compile");
    let bound_out = BoundData::new()
        .with_dim("N", 1)
        .with_reals("y", vec![-1.0])
        .with_ints("miss", vec![0])
        .with_reals("w", vec![0.0]);
    let data_out = DataEnv::new()
        .with_dim("N", 1)
        .with_reals("y", vec![-1.0])
        .with_bools("miss", &[false])
        .with_reals("w", vec![0.0]);
    let post = ReducedPosterior::bind(
        compile_plan(&model, CompileOptions::default()).expect("plan"),
        &bound_out,
    )
    .expect("bind");
    let mut ev = post.evaluator();
    let mut g = [0.0, 0.0];
    assert!(matches!(
        ev.value_grad(&[0.5, 0.2], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&model, &post, &data_out, &[0.5, 0.2]),
        Outcome::OutsideSupport
    ));
}

#[test]
fn duplicate_and_conflicting_chained_modifiers_are_rejected() {
    let reg = ModuleRegistry::new();
    let cases = [
        (
            "observe y[i] ~ exponential(rate) | cens(y[i], _) | cens(y[i], _)",
            "duplicate `cens`",
        ),
        (
            "observe y[i] ~ exponential(rate) | trunc(0.0, _) | trunc(1.0, _)",
            "duplicate `trunc`",
        ),
        (
            "observe y[i] ~ exponential(rate) | weight(w[i]) | weight(w[i])",
            "duplicate `weight`",
        ),
        (
            "observe y[i] ~ exponential(rate) | mi(m[i]) | mi(m[i])",
            "duplicate `mi`",
        ),
        (
            "observe y[i] ~ exponential(rate) | trunc(0.0, _) | cens(y[i], _)",
            "cannot be combined",
        ),
    ];
    for (stmt, needle) in cases {
        let src = format!(
            "model bad_mod[N](y: real[N], w: real[N], m: bool[N]) {{\n\
             rate: positive ~ exponential(1.0)\n\
             plate i in N {{\n\
                 {stmt}\n\
             }}\n\
             }}\n"
        );
        let err = compile_source(&src, &reg, Some("bad_mod"))
            .expect_err(&format!("expected rejection for `{stmt}`"));
        assert!(
            err.to_string().contains(needle),
            "expected `{needle}` in error for `{stmt}`, got: {err}"
        );
    }
}

#[test]
fn direct_ir_conflicting_modifier_chain_is_rejected_by_check_model() {
    let mut model = Model::new("direct_chain_conflict", None, SourceSpan::SYNTHETIC);
    let zero_bound = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let rate = model.add_var(
        "rate",
        VarKind::Param,
        Ty {
            dtype: numenomics_model::Dtype::Real,
            dims: Vec::new(),
            support: Support::Lower(zero_bound),
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let rate_ref = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(rate),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let y = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let lo = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.5)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    model.add_factor_with_modifier(
        Vec::new(),
        FactorKind::Dist {
            family: DistFamily::Exponential,
            value: y,
            args: vec![rate_ref],
            role: FactorRole::Observed,
        },
        Some(DistModifier::Chain(vec![
            DistModifier::Trunc(Bounds {
                lo: Some(lo),
                hi: None,
            }),
            DistModifier::Cens(Bounds {
                lo: Some(lo),
                hi: None,
            }),
        ])),
        SourceSpan::SYNTHETIC,
    );
    let errs = check_model(&model).expect_err("direct IR trunc+cens must fail check_model");
    assert!(
        errs.iter()
            .any(|e| e.kind == CheckErrorKind::InvalidDist
                && e.message.contains("cannot be combined")),
        "expected InvalidDist for trunc+cens, got: {errs:?}"
    );
}

#[test]
fn cauchit_inv_extreme_negative_tail_avoids_cancellation() {
    // Use a flat prior so the log-density is purely `log(cauchit_inv(eta))` and is never
    // masked by a huge `-0.5 * eta^2` prior term at `|eta| = 1e10..1e17`.
    let src = r"
model cauchit_tail(y: real) {
    eta ~ flat()
    observe y ~ bernoulli(cauchit_inv(eta))
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("cauchit_tail")).expect("compile");
    let bound = BoundData::new().with_reals("y", vec![1.0]);
    let data = DataEnv::new().with_reals("y", vec![1.0]);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let mut ev = post.evaluator();

    // -1e10, -1e14 and -1e16 are the points of #270, where `0.5 + atan(x) / pi` is off by
    // 2e-7, 6e-3 and infinity.
    for eta in [-1e10_f64, -1e12, -1e14, -1e15, -1e16, -1e17] {
        let q = [eta];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
            panic!("cauchit_inv({eta}) cancelled or returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("ref cauchit_inv({eta}) returned non-finite");
        };
        let exact_lp = ((-1.0 / eta).atan() / std::f64::consts::PI).ln();
        assert!(
            (compiled_lp - exact_lp).abs() < 1e-10,
            "eta={eta}: compiled={compiled_lp:.12} exact={exact_lp:.12}"
        );
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-10,
            "eta={eta}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let exact_grad = 1.0 / ((1.0 + eta * eta) * (-1.0 / eta).atan());
        assert!(
            grad[0].is_finite() && (grad[0] - exact_grad).abs() < 1e-10 * exact_grad.abs(),
            "eta={eta}: compiled_grad={:.12e} exact_grad={exact_grad:.12e}",
            grad[0]
        );
    }

    // Also verify smooth parity & FD gradient across the `x = -1` branch seam.
    assert_parity_and_fd(
        src,
        "cauchit_tail",
        &bound,
        &data,
        &[vec![-5.0], vec![-1.001], vec![-0.999], vec![0.5]],
    );
}

#[test]
fn cauchy_and_student_t_extreme_z_overflow_free_parity() {
    let cauchy_src = r"
model cauchy_extreme(y: real) {
    mu ~ normal(0.0, 1.0)
    observe y ~ cauchy(mu, 1.0)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(cauchy_src, &reg, Some("cauchy_extreme")).expect("compile");
    for y_obs in [1e155_f64, -1e200, 1e200] {
        let bound = BoundData::new().with_reals("y", vec![y_obs]);
        let data = DataEnv::new().with_reals("y", vec![y_obs]);
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let q = [0.25];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
            panic!("cauchy(y={y_obs:e}) overflowed or returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("ref cauchy(y={y_obs:e}) returned non-finite");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
            "cauchy y={y_obs:e}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        // True grad w.r.t. mu is -mu + 2*(y - mu)/(1 + (y - mu)^2) ≈ -0.25.
        assert!(
            grad[0].is_finite() && (grad[0] + 0.25).abs() < 1e-12,
            "cauchy y={y_obs:e}: unexpected grad {}",
            grad[0]
        );
    }

    let t_src = r"
model student_t_extreme(y: real, nu: real) {
    mu ~ normal(0.0, 1.0)
    observe y ~ student_t(nu, mu, 1.0)
}
";
    let t_model = compile_source(t_src, &reg, Some("student_t_extreme")).expect("compile");
    for (y_obs, nu) in [(1e200_f64, 3.0_f64), (-1e200, 1.0), (1e200, 1e250)] {
        let bound = BoundData::new()
            .with_reals("y", vec![y_obs])
            .with_reals("nu", vec![nu]);
        let data = DataEnv::new()
            .with_reals("y", vec![y_obs])
            .with_reals("nu", vec![nu]);
        let plan = compile_plan(&t_model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let q = [0.5];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
            panic!("student_t(y={y_obs:e}, nu={nu:e}) overflowed or returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&t_model, &post, &data, &q) else {
            panic!("ref student_t(y={y_obs:e}, nu={nu:e}) returned non-finite");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
            "student_t y={y_obs:e}, nu={nu:e}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let z = y_obs - q[0];
        let want_grad = -q[0] + (nu + 1.0) / z;
        assert!(
            grad[0].is_finite() && (grad[0] - want_grad).abs() < 1e-10 * (1.0 + want_grad.abs()),
            "student_t y={y_obs:e}, nu={nu:e}: got grad {}, want {want_grad:e}",
            grad[0]
        );
    }
}

#[test]
fn softplus_subnormal_tail_parity_and_finite_grad() {
    let src = r"
model softplus_tail() {
    eta ~ normal(0.0, 1000.0)
    potential(eta) += -softplus(eta)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("softplus_tail")).expect("compile");
    let bound = BoundData::new();
    let data = DataEnv::new();
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let mut ev = post.evaluator();
    for eta in [-730.0_f64, -715.0, -708.5, -50.0, 50.0, 730.0] {
        let q = [eta];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
            panic!("softplus({eta}) returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
            panic!("ref softplus({eta}) returned non-finite");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
            "eta={eta}: compiled={compiled_lp:.15} ref={ref_lp:.15}"
        );
        assert!(
            grad[0].is_finite(),
            "eta={eta}: non-finite grad {}",
            grad[0]
        );
    }
}

#[test]
fn latent_cauchy_and_student_t_priors_overflow_free_parity() {
    let reg = ModuleRegistry::new();
    let bound = BoundData::new();
    let data = DataEnv::new();

    // Latent Cauchy prior at t = 1e160 (previously overflowed `z * z` in `runtime/priors.rs`).
    let cauchy_src = r"
model latent_cauchy() {
    t ~ cauchy(0.0, 1.0)
}
";
    let c_model = compile_source(cauchy_src, &reg, Some("latent_cauchy")).expect("compile");
    let c_plan = compile_plan(&c_model, CompileOptions::default()).expect("plan");
    let c_post = ReducedPosterior::bind(c_plan, &bound).expect("bind");
    let mut c_ev = c_post.evaluator();
    for t_val in [-1e160_f64, 1e160] {
        let q = [t_val];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = c_ev.value_grad(&q, &mut grad) else {
            panic!("latent cauchy(t={t_val:e}) returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&c_model, &c_post, &data, &q) else {
            panic!("ref latent cauchy(t={t_val:e}) returned non-finite");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
            "latent cauchy t={t_val:e}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let want_grad = -2.0 / t_val;
        assert!(
            grad[0].is_finite() && (grad[0] - want_grad).abs() <= 1e-12 * want_grad.abs(),
            "latent cauchy t={t_val:e}: grad={:e} want={want_grad:e}",
            grad[0]
        );
    }

    // Latent Student-t(3, 0, 1) prior at t = 1e160 (also checks exact derivative parity).
    let t_src = r"
model latent_student_t() {
    t ~ student_t(3.0, 0.0, 1.0)
}
";
    let t_model = compile_source(t_src, &reg, Some("latent_student_t")).expect("compile");
    let t_plan = compile_plan(&t_model, CompileOptions::default()).expect("plan");
    let t_post = ReducedPosterior::bind(t_plan, &bound).expect("bind");
    let mut t_ev = t_post.evaluator();
    for t_val in [-1e160_f64, 1e160] {
        let q = [t_val];
        let mut grad = [0.0];
        let Outcome::Finite(compiled_lp) = t_ev.value_grad(&q, &mut grad) else {
            panic!("latent student_t(t={t_val:e}) returned non-finite");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&t_model, &t_post, &data, &q) else {
            panic!("ref latent student_t(t={t_val:e}) returned non-finite");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
            "latent student_t t={t_val:e}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let want_grad = -4.0 / t_val;
        assert!(
            grad[0].is_finite() && (grad[0] - want_grad).abs() <= 1e-12 * want_grad.abs(),
            "latent student_t t={t_val:e}: grad={:e} want={want_grad:e}",
            grad[0]
        );
    }
}

#[test]
fn cauchy_tiny_sigma_div_reverse_ad_overflow_free() {
    // Regression for `BinOp::Div` reverse-mode AD overflow when `y = 1, sigma = 1e-155`
    // (`-(a / b) / b` overflowed to `-inf`; scaling `t = g / b` first keeps grad finite & exact).
    let src = r"
model cauchy_tiny_sigma(y: real) {
    sigma: positive ~ log_normal(0.0, 1000.0)
    observe y ~ cauchy(0.0, sigma)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("cauchy_tiny_sigma")).expect("compile");
    let bound = BoundData::new().with_reals("y", vec![1.0]);
    let data = DataEnv::new().with_reals("y", vec![1.0]);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let mut ev = post.evaluator();

    let u = (1e-155_f64).ln();
    let q = [u];
    let mut grad = [0.0];
    let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
        panic!("cauchy(0, 1e-155) returned non-finite");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("ref cauchy(0, 1e-155) returned non-finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
        "cauchy tiny sigma: compiled={compiled_lp:.12} ref={ref_lp:.12}"
    );
    // In log-scale `u = ln(sigma)`:
    // logp_obs = -ln(pi) - u - ln(1 + exp(-2u)) ≈ -ln(pi) + u  => d(logp_obs)/du ≈ +1.0
    // logp_prior(u) + log|J| = const - 0.5 * (u / 1000)^2       => d/du = -u / 1e6.
    let want_grad = 1.0 - u / 1e6;
    assert!(
        grad[0].is_finite() && (grad[0] - want_grad).abs() < 1e-10,
        "cauchy tiny sigma: grad={:.12} want={want_grad:.12}",
        grad[0]
    );
}

#[test]
fn branch_lane_softplus_and_sigmoid_preserve_subnormal_tail() {
    // Exercises `plate_batch.rs` (`CondBranchBatch` lane evaluation, N >= 16) at `eta = -730.0`.
    let src = r"
model branch_softplus[N]() {
    plate i in N {
        eta[i] ~ normal(0.0, 1000.0)
        potential(eta) += select(eta[i] < 0.0, -softplus(eta[i]) - sigmoid(eta[i]), -eta[i])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("branch_softplus")).expect("compile");
    let n = 20usize;
    let bound = BoundData::new().with_dim("N", n);
    let data = DataEnv::new().with_dim("N", n);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &bound).expect("bind");
    let mut ev = post.evaluator();

    let mut q = vec![-730.0_f64; n];
    q[1] = -715.0;
    q[2] = -50.0;
    q[3] = 5.0;
    let mut grad = vec![0.0_f64; n];
    let Outcome::Finite(compiled_lp) = ev.value_grad(&q, &mut grad) else {
        panic!("branch_softplus returned non-finite");
    };
    let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, &data, &q) else {
        panic!("ref branch_softplus returned non-finite");
    };
    assert!(
        (compiled_lp - ref_lp).abs() < 1e-11 * (1.0 + ref_lp.abs()),
        "branch_softplus: compiled={compiled_lp:.12} ref={ref_lp:.12}"
    );
    for (i, &g) in grad.iter().enumerate() {
        assert!(g.is_finite(), "branch_softplus grad[{i}] non-finite: {g}");
    }
    // At eta[0] = -730.0, normal prior grad is -eta / 1e6 and softplus+sigmoid grad is ~ -2*exp(-730).
    let want_g0 = -q[0] / 1e6 - 2.0 * q[0].exp();
    assert!(
        (grad[0] - want_g0).abs() <= 1e-12 * want_g0.abs(),
        "branch_softplus grad[0] = {}, want {want_g0}",
        grad[0]
    );
}
