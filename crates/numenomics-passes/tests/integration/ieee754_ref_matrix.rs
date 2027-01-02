//! Layer 2: Exhaustive IEEE-754 edge-value matrix across `RefInterpreter` vs
//! `CompiledDensity` (unoptimized & Pass 1–5 optimized) and `eval_hvp` for all
//! scalar `MapOp`s in `numenomics-model`.

use numenomics_model::{
    Atom, Dtype, ExprKind, FactorKind, MapOp, Model, Outcome, Posterior, PotentialRole, SourceSpan,
    Stage, Support, Ty, VarKind,
};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::BTreeMap;

const EDGE_GRID: [f64; 23] = [
    0.0,
    -0.0,
    1e-308,
    -1e-308,
    1e-160,
    -1e-160,
    1e-6,
    -1e-6,
    0.5,
    -0.5,
    1.0,
    -1.0,
    30.0,
    -30.0,
    40.0,
    -40.0,
    1000.0,
    -1000.0,
    1e160,
    -1e160,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NAN,
];

const UNARY_MAP_OPS: [MapOp; 26] = [
    MapOp::Neg,
    MapOp::Exp,
    MapOp::Log,
    MapOp::Log1p,
    MapOp::Sqrt,
    MapOp::Abs,
    MapOp::Tanh,
    MapOp::Sigmoid,
    MapOp::Softplus,
    MapOp::Logit,
    MapOp::Sin,
    MapOp::Cos,
    MapOp::Square,
    MapOp::Inv,
    MapOp::Relu,
    MapOp::Atan,
    MapOp::Expm1,
    MapOp::Lgamma,
    MapOp::Log1pExp,
    MapOp::NormalCdf,
    MapOp::PhiApprox,
    MapOp::Erfcx,
    MapOp::LogBesselI0,
    MapOp::CauchitInv,
    MapOp::CloglogInv,
    MapOp::TanHalfInv,
];

const BINARY_MAP_OPS: [MapOp; 7] = [
    MapOp::Add,
    MapOp::Sub,
    MapOp::Mul,
    MapOp::Div,
    MapOp::Pow,
    MapOp::LogAddExp,
    MapOp::LogDiffExp,
];

fn build_unary_model(op: MapOp) -> Model {
    let mut m = Model::new("u", None, SourceSpan::SYNTHETIC);
    let x = m.add_var(
        "x",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let rx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let out = m
        .exprs
        .push(ExprKind::Map { op, args: vec![rx] }, SourceSpan::SYNTHETIC);
    m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: out,
            scope: vec![x],
            role: PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );
    m
}

fn build_binary_model(op: MapOp) -> Model {
    let mut m = Model::new("b", None, SourceSpan::SYNTHETIC);
    let a = m.add_var(
        "a",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let b = m.add_var(
        "b",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: Vec::new(),
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let ra = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(a),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let rb = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(b),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let out = m.exprs.push(
        ExprKind::Map {
            op,
            args: vec![ra, rb],
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: out,
            scope: vec![a, b],
            role: PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );
    m
}

fn check_point(
    label: &str,
    model: &Model,
    post_opt: &ReducedPosterior,
    post_raw: &ReducedPosterior,
    q: &[f64],
    param_names: &[&str],
) -> Vec<String> {
    let mut errs = Vec::new();
    let interp = RefInterpreter::new(model);
    let data = DataEnv::new();
    let mut reals = BTreeMap::new();
    for (&name, &val) in param_names.iter().zip(q) {
        reals.insert(name.to_string(), vec![val]);
    }
    let params = ParamEnv {
        reals,
        discrete: BTreeMap::new(),
    };

    let ref_out = interp.eval_log_density(&data, &params);
    let mut ev_opt = post_opt.evaluator();
    let mut ev_raw = post_raw.evaluator();
    let (mut g_opt, mut g_raw) = (vec![0.0; q.len()], vec![0.0; q.len()]);
    let opt_out = ev_opt.value_grad(q, &mut g_opt);
    let raw_out = ev_raw.value_grad(q, &mut g_raw);

    // Note: `CompiledDensity::log_density_grad` returns `OutsideSupport` if the VALUE is finite
    // while the GRADIENT overflows to infinity (e.g., `sqrt(1e-308)` where `d/dx = 5e153` or
    // `ln(1e-308)` where `d/dx = 1e308` is fine, or `1/x` at `1e-160` where `d/dx = -inf`).
    // Compare primal-only `CompiledDensity::log_density` against `RefInterpreter` for outcome class!
    let mut sc = numenomics_ir::DensityScratch::default();
    let primal_opt = post_opt
        .direct_compiled_density()
        .map(|cd| cd.log_density(q, &mut sc));

    match (&ref_out, primal_opt) {
        (Outcome::Finite(rv), Some(cv)) => {
            if cv.is_finite() {
                // Tight relative tolerance with only a subnormal ULP floor (`1e-320`) so
                // tiny-value cancellation (e.g. `tanh(1e-308) == 0.0`) is NEVER silently accepted.
                let tol = 1e-320 + 1e-10 * rv.abs().max(cv.abs());
                if (rv - cv).abs() > tol {
                    errs.push(format!(
                        "{label} q={q:?}: value mismatch ref={rv:.15e} compiled={cv:.15e}"
                    ));
                }
            } else {
                errs.push(format!(
                    "{label} q={q:?}: ref=Finite({rv:e}) vs compiled_primal={cv:e}"
                ));
            }
        }
        (Outcome::OutsideSupport | Outcome::Fault { .. }, Some(cv)) if cv.is_finite() => {
            errs.push(format!(
                "{label} q={q:?}: ref={ref_out:?} vs compiled_primal=Finite({cv:e})"
            ));
        }
        _ => {}
    }

    // Opt vs raw compiled density must always agree.
    match (&opt_out, &raw_out) {
        (Outcome::Finite(vo), Outcome::Finite(vr)) => {
            let tol = 1e-11 * vo.abs().max(vr.abs());
            if (vo - vr).abs() > tol {
                errs.push(format!("{label} q={q:?}: opt={vo:e} vs raw={vr:e}"));
            }
        }
        (Outcome::Finite(vo), other) => {
            errs.push(format!(
                "{label} q={q:?}: opt=Finite({vo:e}) vs raw={other:?}"
            ));
        }
        (other, Outcome::Finite(vr)) => {
            errs.push(format!(
                "{label} q={q:?}: opt={other:?} vs raw=Finite({vr:e})"
            ));
        }
        _ => {}
    }

    // HVP must never panic, must reject non-finite inputs, must agree on primal when finite,
    // and must match central finite-difference HVP components on smooth finite inputs.
    let v: Vec<f64> = (0..q.len())
        .map(|i| 0.5 + 0.13 * f64::from(u32::try_from(i).unwrap_or(0)))
        .collect();
    let mut hvp_out = vec![0.0; q.len()];
    let mut rsc = ReducedScratch::default();
    let hvp_res = post_opt.eval_hvp(q, &v, &mut hvp_out, &mut rsc);
    if !q.iter().all(|x| x.is_finite()) {
        if let Some(Outcome::Finite(hlp)) = hvp_res {
            errs.push(format!(
                "{label} q={q:?}: non-finite input returned Finite HVP ({hlp:e})"
            ));
        }
        return errs;
    }
    if let Some(Outcome::Finite(hlp)) = hvp_res {
        if let Outcome::Finite(vo) = opt_out {
            let tol = 1e-10 * vo.abs().max(hlp.abs());
            if (hlp - vo).abs() > tol {
                errs.push(format!("{label} q={q:?}: hvp lp={hlp:e} vs opt={vo:e}"));
            }
        }
        for (i, &hi) in hvp_out.iter().enumerate() {
            if !hi.is_finite() {
                errs.push(format!(
                    "{label} q={q:?}: non-finite hvp[{i}]={hi:e} despite Finite outcome"
                ));
            }
        }
        check_hvp_components_fd(label, &mut *ev_opt, q, &v, &hvp_out, &mut errs);
    }
    errs
}

fn check_hvp_components_fd(
    label: &str,
    ev: &mut dyn numenomics_model::Evaluator,
    q: &[f64],
    v: &[f64],
    hvp_out: &[f64],
    errs: &mut Vec<String>,
) {
    if !q
        .iter()
        .all(|&x| x.is_finite() && x.abs() <= 1e4 && (x == 0.0 || x.abs() >= 1e-6))
    {
        return;
    }
    let min_nz = q
        .iter()
        .copied()
        .filter(|&x| x != 0.0)
        .map(f64::abs)
        .fold(1.0_f64, f64::min);
    let h = (1e-5 * min_nz).clamp(1e-10, 1e-5);
    let Some(fd_h) = central_fd_hvp(ev, q, v, h) else {
        return;
    };
    let Some(fd_h2) = central_fd_hvp(ev, q, v, 0.5 * h) else {
        return;
    };
    // Skip non-smooth kinks (`abs(0)`, `relu(0)`, `cauchit_inv(-1)`) or extreme cancellation
    // where step `h` and `h/2` central differences disagree.
    for i in 0..q.len() {
        let fd_scale = 1.0 + fd_h[i].abs().max(fd_h2[i].abs());
        if (fd_h[i] - fd_h2[i]).abs() > 1e-3 * fd_scale {
            continue;
        }
        let tol = 1e-3 * (1.0 + hvp_out[i].abs().max(fd_h2[i].abs()));
        if (hvp_out[i] - fd_h2[i]).abs() > tol {
            errs.push(format!(
                "{label} q={q:?}: HVP[{i}] mismatch exact={:.10e} fd={:.10e} (fd_h={:.10e})",
                hvp_out[i], fd_h2[i], fd_h[i]
            ));
        }
    }
}

fn central_fd_hvp(
    ev: &mut dyn numenomics_model::Evaluator,
    q: &[f64],
    v: &[f64],
    h: f64,
) -> Option<Vec<f64>> {
    let n = q.len();
    let qp: Vec<f64> = q.iter().zip(v).map(|(&x, &vi)| x + h * vi).collect();
    let qm: Vec<f64> = q.iter().zip(v).map(|(&x, &vi)| x - h * vi).collect();
    let (mut gp, mut gm) = (vec![0.0; n], vec![0.0; n]);
    if !matches!(ev.value_grad(&qp, &mut gp), Outcome::Finite(_))
        || !matches!(ev.value_grad(&qm, &mut gm), Outcome::Finite(_))
    {
        return None;
    }
    let fd: Vec<f64> = gp
        .iter()
        .zip(&gm)
        .map(|(&p, &m)| (p - m) / (2.0 * h))
        .collect();
    fd.iter().all(|x| x.is_finite()).then_some(fd)
}

#[test]
fn unary_map_ops_ref_vs_compiled_edge_matrix() {
    let mut all_errs = Vec::new();
    for op in UNARY_MAP_OPS {
        let model = build_unary_model(op);
        let plan_opt = compile_plan(&model, CompileOptions::default()).expect("plan_opt");
        let plan_raw = compile_black_box(&model).expect("plan_raw");
        let bound = BoundData::new();
        let Ok(post_opt) = ReducedPosterior::bind(plan_opt, &bound) else {
            // Explicitly unsupported in CompiledDensity lowering (e.g. LogBesselI0).
            assert!(
                matches!(op, MapOp::LogBesselI0),
                "unexpected bind failure for {op:?}"
            );
            continue;
        };
        let post_raw = ReducedPosterior::bind(plan_raw, &bound).expect("bind raw");

        for &x in &EDGE_GRID {
            all_errs.extend(check_point(
                &format!("{op:?}"),
                &model,
                &post_opt,
                &post_raw,
                &[x],
                &["x"],
            ));
        }
    }
    assert!(
        all_errs.is_empty(),
        "Found {} unary Ref↔Compiled IEEE-754 edge mismatches:\n{}",
        all_errs.len(),
        all_errs.join("\n")
    );
}

#[test]
fn binary_map_ops_ref_vs_compiled_edge_matrix() {
    let mut all_errs = Vec::new();
    for op in BINARY_MAP_OPS {
        let model = build_binary_model(op);
        let plan_opt = compile_plan(&model, CompileOptions::default()).expect("plan_opt");
        let plan_raw = compile_black_box(&model).expect("plan_raw");
        let bound = BoundData::new();
        let post_opt = ReducedPosterior::bind(plan_opt, &bound).expect("bind opt");
        let post_raw = ReducedPosterior::bind(plan_raw, &bound).expect("bind raw");

        for &a in &EDGE_GRID {
            for &b in &EDGE_GRID {
                // Dynamic `a ^ b` is lowered via `exp(b * ln(a))`, defined on `a > 0`.
                if op == MapOp::Pow && a.is_finite() && a <= 0.0 && b.is_finite() {
                    continue;
                }
                all_errs.extend(check_point(
                    &format!("{op:?}"),
                    &model,
                    &post_opt,
                    &post_raw,
                    &[a, b],
                    &["a", "b"],
                ));
            }
        }
    }
    assert!(
        all_errs.is_empty(),
        "Found {} binary Ref↔Compiled IEEE-754 edge mismatches:\n{}",
        all_errs.len(),
        all_errs.join("\n")
    );
}

#[test]
fn lgamma_negative_primal_matches_ref_and_grad_regression() {
    // Regression: `CompiledDensity::log_density` previously evaluated `ln|Gamma(x)|`
    // for negative non-integer `x` while `RefInterpreter` and `log_density_grad` rejected it.
    let model = build_unary_model(MapOp::Lgamma);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let cd = post.direct_compiled_density().expect("direct cd");
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut grad = [0.0];
    for &x in &[-0.5, -1e-6, -1e-160, -1e-308, 0.0, -0.0] {
        assert_eq!(cd.log_density(&[x], &mut sc), f64::NEG_INFINITY, "x={x:e}");
        assert_eq!(
            cd.log_density_grad(&[x], &mut grad, &mut sc),
            f64::NEG_INFINITY,
            "grad x={x:e}"
        );
    }
    let lp_pos = cd.log_density(&[0.5], &mut sc);
    assert!(lp_pos.is_finite() && (lp_pos - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-13);
}

#[test]
fn tanh_tiny_and_subnormal_no_cancellation_regression() {
    // Regression: `ProgramBuilder::linearize` previously split `-1.0` out of
    // `2 * sigmoid(2 * x) - 1`, breaking `match_tanh` fusion and cancelling `tanh(1e-308)` to `0.0`.
    let model = build_unary_model(MapOp::Tanh);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let cd = post.direct_compiled_density().expect("direct cd");
    let mut sc = numenomics_ir::DensityScratch::default();
    let mut rsc = ReducedScratch::default();
    for &x in &[
        1e-308_f64, -1e-308, 1e-160, -1e-160, 1e-20, -1e-20, 1e-8, -1e-8,
    ] {
        let exact = x.tanh();
        let lp = cd.log_density(&[x], &mut sc);
        assert!(
            (lp - exact).abs() <= 1e-12 * exact.abs(),
            "tanh({x:e}): compiled={lp:e} vs exact={exact:e}"
        );
        let mut grad = [0.0];
        let lpg = cd.log_density_grad(&[x], &mut grad, &mut sc);
        assert!(
            (lpg - exact).abs() <= 1e-12 * exact.abs(),
            "tanh grad lp({x:e}): compiled={lpg:e} vs exact={exact:e}"
        );
        let exact_d1 = 1.0 - exact * exact;
        assert!(
            (grad[0] - exact_d1).abs() <= 1e-12,
            "tanh d1({x:e}): compiled={:e} vs exact={exact_d1:e}",
            grad[0]
        );
        let mut hvp = [0.0];
        let Some(Outcome::Finite(hlp)) = post.eval_hvp(&[x], &[1.0], &mut hvp, &mut rsc) else {
            panic!("expected finite HVP for tanh({x:e})");
        };
        assert!((hlp - exact).abs() <= 1e-12 * exact.abs());
        let exact_d2 = -2.0 * exact * exact_d1;
        assert!(
            (hvp[0] - exact_d2).abs() <= 1e-12 * exact_d2.abs().max(1e-320),
            "tanh d2({x:e}): compiled={:e} vs exact={exact_d2:e}",
            hvp[0]
        );
    }
}

#[test]
fn log_mix_ref_vs_compiled_edge_matrix() {
    let mut m = Model::new("lmix", None, SourceSpan::SYNTHETIC);
    let ty = Ty {
        dtype: Dtype::Real,
        dims: Vec::new(),
        support: Support::Real,
        stage: Stage::Param,
    };
    let vp = m.add_var("p", VarKind::Param, ty.clone(), None, SourceSpan::SYNTHETIC);
    let va = m.add_var("a", VarKind::Param, ty.clone(), None, SourceSpan::SYNTHETIC);
    let vb = m.add_var("b", VarKind::Param, ty, None, SourceSpan::SYNTHETIC);
    let rp = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vp),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let ra = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(va),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let rb = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vb),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let expr = m.exprs.push(
        ExprKind::Map {
            op: MapOp::LogMix,
            args: vec![rp, ra, rb],
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr,
            scope: vec![vp, va, vb],
            role: PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );

    let plan_opt = compile_plan(&m, CompileOptions::default()).expect("plan_opt");
    let plan_raw = compile_black_box(&m).expect("plan_raw");
    let bound = BoundData::new();
    let post_opt = ReducedPosterior::bind(plan_opt, &bound).expect("bind opt");
    let post_raw = ReducedPosterior::bind(plan_raw, &bound).expect("bind raw");

    let p_grid = [-1.0, -0.0, 0.0, 1e-308, 1e-6, 0.5, 1.0 - 1e-6, 1.0, 1.5];
    let lp_grid = [-1e160, -1000.0, -40.0, -1.0, 0.0, 1.0, 40.0, 1000.0, 1e160];
    let mut errs = Vec::new();
    for &p in &p_grid {
        for &a in &lp_grid {
            for &b in &lp_grid {
                errs.extend(check_point(
                    "LogMix",
                    &m,
                    &post_opt,
                    &post_raw,
                    &[p, a, b],
                    &["p", "a", "b"],
                ));
            }
        }
    }
    assert!(
        errs.is_empty(),
        "Found {} LogMix Ref↔Compiled edge mismatches:\n{}",
        errs.len(),
        errs.join("\n")
    );
}

#[test]
fn log_mix_subnormal_weight_no_cancellation_regression() {
    // Regression: `numenomics_ref::math::log_sum_exp` previously computed `m + (1.0 + rest).ln()`,
    // dropping `rest = p * exp(lp1)` when `p = 1e-308` and returning `-1e-308` (wrong sign!)
    // instead of `m + rest.ln_1p() = +2.35e-291` / `+1.72e-308`.
    let mut m = Model::new("lmix_sub", None, SourceSpan::SYNTHETIC);
    let ty = Ty {
        dtype: Dtype::Real,
        dims: Vec::new(),
        support: Support::Real,
        stage: Stage::Param,
    };
    let vp = m.add_var("p", VarKind::Param, ty.clone(), None, SourceSpan::SYNTHETIC);
    let va = m.add_var("a", VarKind::Param, ty.clone(), None, SourceSpan::SYNTHETIC);
    let vb = m.add_var("b", VarKind::Param, ty, None, SourceSpan::SYNTHETIC);
    let rp = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vp),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let ra = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(va),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let rb = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(vb),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let expr = m.exprs.push(
        ExprKind::Map {
            op: MapOp::LogMix,
            args: vec![rp, ra, rb],
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr,
            scope: vec![vp, va, vb],
            role: PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );
    let plan = compile_plan(&m, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let cd = post.direct_compiled_density().expect("cd");
    let mut sc = numenomics_ir::DensityScratch::default();

    for (p, a, b, expected) in [
        (1e-308_f64, 40.0_f64, 0.0_f64, 1e-308 * 40.0_f64.exp()),
        (1e-308, 1.0, 0.0, 1e-308 * (1.0_f64.exp() - 1.0)),
        (1e-308, -1.0, 0.0, 1e-308 * ((-1.0_f64).exp() - 1.0)),
    ] {
        let mut reals = BTreeMap::new();
        reals.insert("p".to_string(), vec![p]);
        reals.insert("a".to_string(), vec![a]);
        reals.insert("b".to_string(), vec![b]);
        let Outcome::Finite(rv) = RefInterpreter::new(&m).eval_log_density(
            &DataEnv::new(),
            &ParamEnv {
                reals,
                discrete: BTreeMap::new(),
            },
        ) else {
            panic!("expected finite ref value");
        };
        let cv = cd.log_density(&[p, a, b], &mut sc);
        assert!(
            (rv - expected).abs() <= 1e-10 * expected.abs(),
            "ref log_mix({p:e}, {a}, {b})={rv:e} vs expected={expected:e}"
        );
        assert!(
            (cv - expected).abs() <= 1e-10 * expected.abs(),
            "compiled log_mix({p:e}, {a}, {b})={cv:e} vs expected={expected:e}"
        );
    }
}

#[test]
fn erfcx_compiled_grad_and_hvp_exact_across_origin_and_tails() {
    let model = build_unary_model(MapOp::Erfcx);
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let mut ev = post.evaluator();
    let mut rsc = ReducedScratch::default();
    let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;

    let asym_pos = |x: f64| -> (f64, f64, f64) {
        let inv_2x2 = 1.0 / (2.0 * x * x);
        let mut s_f = 0.0;
        let mut s_d1 = 0.0;
        let mut s_d2 = 0.0;
        let mut dfact_prev = 1.0; // (2k - 1)!! with (-1)!! = 1
        let mut pow = 1.0;
        for k in 0..12_u32 {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            let dfact_cur = dfact_prev * f64::from(2 * k + 1); // (2k + 1)!!
            s_f += sign * dfact_prev * pow;
            s_d1 += sign * dfact_cur * pow;
            s_d2 += sign * f64::from(k + 1) * dfact_cur * pow;
            dfact_prev = dfact_cur;
            pow *= inv_2x2;
        }
        (
            inv_sqrt_pi * s_f / x,
            -inv_sqrt_pi * s_d1 / (x * x),
            2.0 * inv_sqrt_pi * s_d2 / (x * x * x),
        )
    };

    let f_neg20 = numenomics_core::special::erfcx(-20.0);
    let d1_neg20 = -40.0 * f_neg20 - std::f64::consts::FRAC_2_SQRT_PI;
    let d2_neg20 = 2.0 * f_neg20 - 40.0 * d1_neg20;
    let (f_pos20, d1_pos20, d2_pos20) = asym_pos(20.0);
    let (f_pos100, d1_pos100, d2_pos100) = asym_pos(100.0);

    let cases = [
        (0.0_f64, 1.0_f64, -std::f64::consts::FRAC_2_SQRT_PI, 2.0_f64),
        (-20.0, f_neg20, d1_neg20, d2_neg20),
        (20.0, f_pos20, d1_pos20, d2_pos20),
        (100.0, f_pos100, d1_pos100, d2_pos100),
    ];

    for (x, exp_val, exp_g, exp_h) in cases {
        let mut grad = [0.0_f64];
        let mut hvp = [0.0_f64];
        let Outcome::Finite(val) = ev.value_grad(&[x], &mut grad) else {
            panic!("expected Finite value_grad at x={x}");
        };
        let Some(Outcome::Finite(val_h)) = post.eval_hvp(&[x], &[1.0], &mut hvp, &mut rsc) else {
            panic!("expected Finite eval_hvp at x={x}");
        };
        assert!(val.is_finite() && val_h.is_finite(), "non-finite at x={x}");
        assert!(
            (val - exp_val).abs() <= 1e-12 * exp_val.abs().max(1.0),
            "erfcx({x}) val={val:e} expected={exp_val:e}"
        );
        assert!(
            (grad[0] - exp_g).abs() <= 1e-11 * exp_g.abs().max(1.0),
            "erfcx'({x}) grad={:e} expected={exp_g:e}",
            grad[0]
        );
        assert!(
            (hvp[0] - exp_h).abs() <= 1e-10 * exp_h.abs().max(1.0),
            "erfcx''({x}) hvp={:e} expected={exp_h:e}",
            hvp[0]
        );
    }
}

#[test]
fn pareto_censoring_and_truncation_clamp_at_lower_bound_m() {
    use numenomics_syntax::{ModuleRegistry, lower_file, parse_file};

    let cases: [(&str, Option<f64>); 9] = [
        // Right censoring: lo <= m gives log S(lo) = 0.0; lo > m gives alpha*(ln m - ln lo)
        (
            "model m() { a: positive ~ exponential(1)\n observe 1.0 ~ pareto(2.0, 3.0) | cens(1.0, _) }",
            Some(0.0),
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 2.0 ~ pareto(2.0, 3.0) | cens(2.0, _) }",
            Some(0.0),
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 4.0 ~ pareto(2.0, 3.0) | cens(4.0, _) }",
            Some(3.0 * (2.0_f64.ln() - 4.0_f64.ln())),
        ),
        // Left censoring: hi <= m is OutsideSupport; hi > m gives log(1 - (m/hi)^alpha)
        (
            "model m() { a: positive ~ exponential(1)\n observe 1.0 ~ pareto(2.0, 3.0) | cens(_, 1.0) }",
            None,
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 2.0 ~ pareto(2.0, 3.0) | cens(_, 2.0) }",
            None,
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 4.0 ~ pareto(2.0, 3.0) | cens(_, 4.0) }",
            Some((1.0 - (2.0_f64 / 4.0).powf(3.0)).ln()),
        ),
        // Interval censoring crossing m (lo < m < hi) gives log F(hi) without NaN;
        // interval entirely below m (hi <= m) gives OutsideSupport; interval above m gives log(S(lo) - S(hi))
        (
            "model m() { a: positive ~ exponential(1)\n observe 3.0 ~ pareto(2.0, 3.0) | cens(1.0, 4.0) }",
            Some((1.0 - (2.0_f64 / 4.0).powf(3.0)).ln()),
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 1.5 ~ pareto(2.0, 3.0) | cens(0.5, 2.0) }",
            None,
        ),
        (
            "model m() { a: positive ~ exponential(1)\n observe 4.0 ~ pareto(2.0, 3.0) | trunc(1.0, 5.0) }",
            Some(
                3.0_f64.ln() + 3.0 * 2.0_f64.ln()
                    - 4.0 * 4.0_f64.ln()
                    - (1.0 - (2.0_f64 / 5.0).powf(3.0)).ln(),
            ),
        ),
    ];

    for (idx, (src, expected_obs)) in cases.iter().enumerate() {
        let ast = parse_file(src, numenomics_model::FileId(0)).expect("parse");
        let model = lower_file(&ast, &ModuleRegistry::new(), None).expect("lower");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
        let mut ev = post.evaluator();
        let mut grad = [0.0_f64];
        // Evaluate at a = 1.0 (u = 0.0 -> log_jac = 0.0, prior = -1.0)
        let ref_out = RefInterpreter::new(&model).eval_log_density(
            &DataEnv::new(),
            &ParamEnv {
                reals: BTreeMap::from([("a".to_owned(), vec![1.0])]),
                discrete: BTreeMap::new(),
            },
        );
        let comp_out = ev.value_grad(&[0.0], &mut grad);
        if let Some(obs_lp) = expected_obs {
            let want = -1.0 + obs_lp;
            let Outcome::Finite(rv) = ref_out else {
                panic!("case {idx}: expected Finite ref, got {ref_out:?}");
            };
            let Outcome::Finite(cv) = comp_out else {
                panic!("case {idx}: expected Finite compiled, got {comp_out:?}");
            };
            assert!(
                (rv - want).abs() <= 1e-12,
                "case {idx}: ref={rv} want={want}"
            );
            assert!(
                (cv - want).abs() <= 1e-12,
                "case {idx}: compiled={cv} want={want}"
            );
            assert!(
                (cv - rv).abs() <= 1e-12,
                "case {idx}: compiled={cv} != ref={rv}"
            );
        } else {
            assert_eq!(ref_out, Outcome::OutsideSupport, "case {idx} ref");
            assert_eq!(comp_out, Outcome::OutsideSupport, "case {idx} compiled");
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn bessel_ive_value_grad_hvp_and_fail_closed() {
    use numenomics_syntax::{ModuleRegistry, lower_file, parse_file};

    let src = r"
model bessel_test(order: int) {
    x ~ normal(0.0, 10.0)
    potential(x) += bessel_ive(order, x)
}
";
    let ast = parse_file(src, numenomics_model::FileId(0)).expect("parse");
    let model = lower_file(&ast, &ModuleRegistry::new(), None).expect("lower");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

    let xs = [-12.0_f64, -0.7, 0.0, 1e-4, 0.7, 3.5, 15.0, 45.0, 500.0];
    for order in [0_i64, 1, 2, 5, 19] {
        let mut bd = BoundData::new();
        bd.ints.insert("order".to_owned(), vec![order]);

        let post = ReducedPosterior::bind(plan.clone(), &bd).expect("bind");
        let mut rsc = ReducedScratch::default();
        let mut ev = post.evaluator();
        let mut grad = [0.0_f64];
        let mut hvp = [0.0_f64];
        let data_env = DataEnv {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::new(),
            ints: BTreeMap::from([("order".to_owned(), vec![order])]),
        };

        for &x in &xs {
            let ref_out = RefInterpreter::new(&model).eval_log_density(
                &data_env,
                &ParamEnv {
                    reals: BTreeMap::from([("x".to_owned(), vec![x])]),
                    discrete: BTreeMap::new(),
                },
            );
            let comp_out = ev.value_grad(&[x], &mut grad);
            let (Outcome::Finite(rv), Outcome::Finite(cv)) = (&ref_out, &comp_out) else {
                panic!("order={order}, x={x}: non-finite ref={ref_out:?}, comp={comp_out:?}");
            };
            let (rv, cv) = (*rv, *cv);
            assert!(
                (cv - rv).abs() <= 1e-12 * rv.abs().max(1.0),
                "order={order}, x={x}: comp={cv} != ref={rv}"
            );

            // Check analytic grad and HVP against central FD away from the |x| kink at x=0.
            if x.abs() >= 0.5 {
                let h = 1e-6 * x.abs().max(1.0);
                let mut gp = [0.0_f64];
                let mut gm = [0.0_f64];
                let Outcome::Finite(vp) = ev.value_grad(&[x + h], &mut gp) else {
                    panic!("order={order}, x+h non-finite");
                };
                let Outcome::Finite(vm) = ev.value_grad(&[x - h], &mut gm) else {
                    panic!("order={order}, x-h non-finite");
                };
                let fd_g = (vp - vm) / (2.0 * h);
                let fd_h = (gp[0] - gm[0]) / (2.0 * h);
                assert!(
                    (grad[0] - fd_g).abs() <= 1e-7 * fd_g.abs().max(1.0),
                    "order={order}, x={x}: grad={} != fd_g={fd_g}",
                    grad[0]
                );
                let hvp_out = post.eval_hvp(&[x], &[1.0], &mut hvp, &mut rsc);
                assert!(
                    matches!(hvp_out, Some(Outcome::Finite(_))),
                    "order={order}, x={x}: hvp non-finite: {hvp_out:?}"
                );
                assert!(
                    (hvp[0] - fd_h).abs() <= 1e-6 * fd_h.abs().max(1.0),
                    "order={order}, x={x}: hvp={} != fd_h={fd_h}",
                    hvp[0]
                );
            }
        }
    }

    // Fail-closed: dynamic parameter order `v` must be rejected at lowering/bind time.
    let dyn_src = r"
model bessel_dyn() {
    v ~ normal(0.0, 1.0)
    potential(v) += bessel_ive(v, 1.5)
}
";
    let ast_dyn = parse_file(dyn_src, numenomics_model::FileId(0)).expect("parse dyn");
    let model_dyn = lower_file(&ast_dyn, &ModuleRegistry::new(), None).expect("lower dyn");
    let plan_dyn = compile_plan(&model_dyn, CompileOptions::default()).expect("plan dyn");
    let err_dyn = ReducedPosterior::bind(plan_dyn, &BoundData::new())
        .expect_err("dynamic bessel_ive order must fail closed");
    assert!(
        err_dyn.contains("constant integer order"),
        "unexpected error for dynamic order: {err_dyn}"
    );

    // Fail-closed: non-integer constant order `v` must be rejected at lowering/bind time.
    let frac_src = r"
model bessel_frac() {
    x ~ normal(0.0, 1.0)
    potential(x) += bessel_ive(1.5, x)
}
";
    let ast_frac = parse_file(frac_src, numenomics_model::FileId(0)).expect("parse frac");
    let model_frac = lower_file(&ast_frac, &ModuleRegistry::new(), None).expect("lower frac");
    let plan_frac = compile_plan(&model_frac, CompileOptions::default()).expect("plan frac");
    let err_frac = ReducedPosterior::bind(plan_frac, &BoundData::new())
        .expect_err("fractional bessel_ive order must fail closed");
    assert!(
        err_frac.contains("integer order"),
        "unexpected error for fractional order: {err_frac}"
    );

    // P2(c): both-constant invalid order must fail closed instead of folding to NaN!
    for bad_const_src in [
        r"
model bessel_const_frac() {
    x ~ normal(0.0, 1.0)
    potential(x) += bessel_ive(1.5, 2.0)
}
",
        r"
model bessel_const_oob() {
    x ~ normal(0.0, 1.0)
    potential(x) += bessel_ive(10001.0, 2.0)
}
",
    ] {
        let ast_bad = parse_file(bad_const_src, numenomics_model::FileId(0)).expect("parse bad");
        let model_bad = lower_file(&ast_bad, &ModuleRegistry::new(), None).expect("lower bad");
        let plan_bad = compile_plan(&model_bad, CompileOptions::default()).expect("plan bad");
        let err_bad = ReducedPosterior::bind(plan_bad, &BoundData::new())
            .expect_err("both-constant invalid bessel_ive order must fail closed");
        assert!(
            err_bad.contains("integer order"),
            "unexpected error for both-constant invalid order: {err_bad}"
        );
    }

    // P1 + P2(g): independent Debye steepest-descent RefInterpreter vs Olver/Miller/Hankel CompiledDensity
    // across moderate and large (order, x) up to (10000, 1e8) and x=1e308.
    let ref_pairs: &[(i64, f64)] = &[
        (0, 1e308),
        (30, 25.0),
        (50, 100.0),
        (100, 500.0),
        (1_000, 2.5e6),
        (10_000, 1e8),
    ];
    let src_data_x = r"
model bessel_large(order: int, xval: real) {
    theta ~ normal(0.0, 1.0)
    potential(theta) += bessel_ive(order, xval + 0.0 * theta)
}
";
    let ast_lg = parse_file(src_data_x, numenomics_model::FileId(0)).expect("parse lg");
    let model_lg = lower_file(&ast_lg, &ModuleRegistry::new(), None).expect("lower lg");
    let plan_lg = compile_plan(&model_lg, CompileOptions::default()).expect("plan lg");
    for &(order, xval) in ref_pairs {
        let mut bd = BoundData::new();
        bd.ints.insert("order".to_owned(), vec![order]);
        bd.reals.insert("xval".to_owned(), vec![xval]);
        let post = ReducedPosterior::bind(plan_lg.clone(), &bd).expect("bind lg");
        let mut ev = post.evaluator();
        let mut g = [0.0_f64];
        let Outcome::Finite(cv) = ev.value_grad(&[0.0], &mut g) else {
            panic!("compiled non-finite at ({order}, {xval:e})");
        };
        let data_env = DataEnv {
            dim_sizes: BTreeMap::new(),
            reals: BTreeMap::from([("xval".to_owned(), vec![xval])]),
            ints: BTreeMap::from([("order".to_owned(), vec![order])]),
        };
        let Outcome::Finite(rv) = RefInterpreter::new(&model_lg).eval_log_density(
            &data_env,
            &ParamEnv {
                reals: BTreeMap::from([("theta".to_owned(), vec![0.0])]),
                discrete: BTreeMap::new(),
            },
        ) else {
            panic!("ref non-finite at ({order}, {xval:e})");
        };
        assert!(
            (cv - rv).abs() <= 1e-11 * rv.abs().max(1.0),
            "independent ref vs compiled mismatch at ({order}, {xval:e}): comp={cv:.15}, ref={rv:.15}"
        );
    }
}
