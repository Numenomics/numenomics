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
            // Explicitly unsupported in CompiledDensity lowering (e.g. Erfcx, LogBesselI0).
            assert!(
                matches!(op, MapOp::Erfcx | MapOp::LogBesselI0),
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
