//! Shared integration test helpers for `numenomics-passes`.

use numenomics_model::{Model, Outcome, Posterior, check_model};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;
use std::f64::consts::PI;

#[track_caller]
pub fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

#[track_caller]
pub fn parse_model(src: &str, entry: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e:?}"))
}

#[track_caller]
pub fn parse_default_model(src: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), None)
        .unwrap_or_else(|e| panic!("failed to compile model: {e:?}"))
}

#[track_caller]
pub fn compile_and_bind(
    src: &str,
    entry: Option<&str>,
    bound: &BoundData,
) -> (Model, ReducedPosterior) {
    let model = match entry {
        Some(name) => parse_model(src, name),
        None => parse_default_model(src),
    };
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind posterior");
    (model, post)
}

#[track_caller]
pub fn ref_unconstrained_lp(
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

/// Like [`ref_unconstrained_lp`], but maps `forward_transform`/`reconstruct` errors to
/// [`Outcome::OutsideSupport`] for callers probing adversarial out-of-support points.
#[track_caller]
pub fn ref_unconstrained_lp_checked(
    model: &Model,
    post: &ReducedPosterior,
    data: &DataEnv,
    q: &[f64],
) -> Outcome {
    let Ok((_, jac)) = post.forward_transform(q) else {
        return Outcome::OutsideSupport;
    };
    let Ok(draw) = post.reconstruct(q, 0) else {
        return Outcome::OutsideSupport;
    };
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

/// 2nd-order central finite difference on `ReducedPosterior` using the value-only compiled path
/// (`eval_value` + `ReducedScratch`) to cross-check value-only vs analytic gradient parity.
#[track_caller]
pub fn fd_grad_value_only(post: &ReducedPosterior, q: &[f64], eps: f64) -> Vec<f64> {
    let mut fd = vec![0.0_f64; q.len()];
    let mut q_plus = q.to_vec();
    let mut q_minus = q.to_vec();
    let mut scratch = ReducedScratch::default();
    for i in 0..q.len() {
        q_plus[i] = q[i] + eps;
        q_minus[i] = q[i] - eps;
        let lp_p = match post.eval_value(&q_plus, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("FD +eps failed at {i}: {other:?}"),
        };
        let lp_m = match post.eval_value(&q_minus, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("FD -eps failed at {i}: {other:?}"),
        };
        fd[i] = (lp_p - lp_m) / (2.0 * eps);
        q_plus[i] = q[i];
        q_minus[i] = q[i];
    }
    fd
}

/// 2nd-order central finite difference on `ReducedPosterior` in unconstrained space.
#[track_caller]
pub fn fd_grad(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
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

/// 4th-order Richardson central finite difference on `ReducedPosterior` in unconstrained space.
#[track_caller]
pub fn fd_grad4(post: &ReducedPosterior, q: &[f64], base_h: f64, scale_by_q: bool) -> Vec<f64> {
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; q.len()];
    let mut out = vec![0.0; q.len()];
    let mut qp = q.to_vec();
    for i in 0..q.len() {
        let h = if scale_by_q {
            base_h * q[i].abs().max(1.0)
        } else {
            base_h
        };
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

/// 2nd-order central finite difference on `RefInterpreter` in unconstrained space.
#[track_caller]
pub fn central_fd_ref(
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

#[track_caller]
pub fn check_central_fd_gradients(
    posterior: &ReducedPosterior,
    q: &[f64],
    eps: f64,
    tol: f64,
    scale_rel: bool,
) {
    let mut grad_analytic = vec![0.0_f64; q.len()];
    let mut eval = posterior.evaluator();
    let _val = eval
        .value_grad(q, &mut grad_analytic)
        .as_finite()
        .expect("finite logp");

    let fd = fd_grad(posterior, q, eps);
    for (coord, (&ga, &gf)) in grad_analytic.iter().zip(&fd).enumerate() {
        let bound = if scale_rel {
            tol * (1.0 + gf.abs())
        } else {
            tol
        };
        assert_close(
            ga,
            gf,
            bound,
            &format!("analytic vs central FD grad[{coord}]"),
        );
    }
}

/// 4-point Richardson central difference gradient parity check.
#[track_caller]
pub fn assert_fd_grad_parity(post: &ReducedPosterior, q: &[f64], tol: f64, label: &str) {
    let d = q.len();
    let mut eval = post.evaluator();
    let mut grad = vec![0.0; d];
    let Outcome::Finite(lp0) = eval.value_grad(q, &mut grad) else {
        panic!("{label}: expected finite value_grad at {q:?}");
    };
    assert!(lp0.is_finite(), "{label}: non-finite lp {lp0}");

    let base_eps = 1e-4_f64;
    let mut q_probe = q.to_vec();
    let mut g_tmp = vec![0.0; d];
    for j in 0..d {
        let eps = base_eps * (1.0 + 1e-4 * q[j].abs());
        let mut eval_at = |x_val: f64| -> f64 {
            q_probe[j] = x_val;
            let Outcome::Finite(lp) = eval.value_grad(&q_probe, &mut g_tmp) else {
                panic!("{label}: non-finite probe at coord {j} x={x_val}");
            };
            q_probe[j] = q[j];
            lp
        };
        let xp1 = q[j] + eps;
        let h = xp1 - q[j];
        let fm2 = eval_at(q[j] - 2.0 * h);
        let fm1 = eval_at(q[j] - h);
        let fp1 = eval_at(q[j] + h);
        let fp2 = eval_at(q[j] + 2.0 * h);
        let fd = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h);
        let err = (grad[j] - fd).abs();
        let scale = 1.0_f64.max(fd.abs());
        assert!(
            err <= tol * scale,
            "{label}: grad[{j}] mismatch: analytic={} fd={fd} err={err:.3e} (tol={:.1e})",
            grad[j],
            tol * scale
        );
    }
}

/// Exact tolerance and step configuration for [`assert_parity_and_fd`].
#[derive(Clone, Copy, Debug)]
pub struct ParityCheckOpts {
    pub val_tol: f64,
    pub grad_tol: f64,
    pub scale_val_tol: bool,
    pub value_only_abs_tol: Option<f64>,
    pub adaptive_fd_step: bool,
    pub grad_lp_floor: f64,
}

/// Verifies `CompiledDensity` == `RefInterpreter` value parity and central FD gradient parity
/// across `points`.
#[track_caller]
pub fn assert_parity_and_fd(
    src: &str,
    model_name: &str,
    bound: &BoundData,
    data_env: &DataEnv,
    points: &[Vec<f64>],
    opts: ParityCheckOpts,
) {
    let model = parse_model(src, model_name);
    check_model(&model).expect("check_model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    let mut ev = post.evaluator();
    let mut scratch = ReducedScratch::default();

    for q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled value_grad for {model_name} at q={q:?}");
        };
        if let Some(abs_tol) = opts.value_only_abs_tol {
            let Outcome::Finite(val_only) = post.eval_value(q, &mut scratch) else {
                panic!("expected finite compiled value for {model_name} at q={q:?}");
            };
            assert!(
                (val_only - compiled_lp).abs() < abs_tol,
                "{model_name}: value ({val_only}) != value_grad ({compiled_lp})"
            );
        }
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, data_env, q) else {
            panic!("expected finite ref logp for {model_name} at q={q:?}");
        };
        let vtol = if opts.scale_val_tol {
            opts.val_tol * (1.0 + ref_lp.abs())
        } else {
            opts.val_tol
        };
        assert!(
            (compiled_lp - ref_lp).abs() < vtol,
            "{model_name} at {q:?}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let h = if opts.adaptive_fd_step && ref_lp.abs() > 100.0 {
            1e-5
        } else {
            1e-6
        };
        let fd = fd_grad(&post, q, h);
        for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
            let gtol = opts.grad_tol * (1.0 + gf.abs()) + opts.grad_lp_floor * ref_lp.abs();
            assert!(
                (ga - gf).abs() < gtol,
                "{model_name} at {q:?} coord {i}: analytic={ga:.10}, fd={gf:.10}"
            );
        }
    }
}

fn cholesky_lower_test(dim: usize, mat: &[f64]) -> Vec<f64> {
    let mut chol = vec![0.0_f64; dim * dim];
    for row in 0..dim {
        for col in 0..=row {
            let mut sum = mat[row * dim + col];
            for mid in 0..col {
                sum -= chol[row * dim + mid] * chol[col * dim + mid];
            }
            if row == col {
                assert!(sum > 0.0, "expected SPD precision matrix");
                chol[row * dim + row] = sum.sqrt();
            } else {
                chol[row * dim + col] = sum / chol[col * dim + col];
            }
        }
    }
    chol
}

/// Evaluates `sum_g log N(beta_g | mean_g, P_g^{-1})` from exact conditional `(mean_g, P_g)`.
pub fn conditional_mv_logp(dim: usize, beta_flat: &[f64], moments: &[(Vec<f64>, Vec<f64>)]) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let const_term = -0.5 * (dim as f64) * (2.0 * PI).ln();
    let mut total = 0.0_f64;
    for (grp, (mean, prec)) in moments.iter().enumerate() {
        let beta_g = &beta_flat[grp * dim..(grp + 1) * dim];
        let chol = cholesky_lower_test(dim, prec);
        let log_det_half: f64 = (0..dim).map(|d| chol[d * dim + d].ln()).sum();
        let diff: Vec<f64> = beta_g.iter().zip(mean).map(|(&b, &m)| b - m).collect();
        let mut quad = 0.0_f64;
        for row in 0..dim {
            for col in 0..dim {
                quad += diff[row] * prec[row * dim + col] * diff[col];
            }
        }
        total += const_term + log_det_half - 0.5 * quad;
    }
    total
}
