//! Deterministic `SplitMix64` RNG and universal differential oracles for Layer 1 fuzzing.

use numenomics_model::{
    Atom, ExprId, ExprKind, Literal, Model, Outcome, Posterior, Support, VarKind, check_model,
};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::BTreeMap;

/// Deterministic zero-dependency `SplitMix64` PRNG.
#[derive(Clone, Debug)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub(crate) fn gen_range(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        #[allow(clippy::cast_possible_truncation)]
        let idx = (self.next_u64() % (upper as u64)) as usize;
        idx
    }

    pub(crate) fn gen_bool(&mut self, num: usize, den: usize) -> bool {
        self.gen_range(den) < num
    }

    pub(crate) fn choose<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.gen_range(items.len())]
    }
}

/// Number of fuzz cases per suite (`Model`-API and `.num`), defaulting to 250 each (500 total).
pub(crate) fn fuzz_cases_per_suite() -> usize {
    let total = std::env::var("NUMENOMICS_FUZZ_CASES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n >= 2)
        .unwrap_or(500);
    total.div_ceil(2)
}

pub(crate) struct OracleSummary {
    pub(crate) passed_check: bool,
}

fn eval_points_for_dim(dim: usize) -> Vec<(bool, Vec<f64>)> {
    let make = |f: fn(usize) -> f64| -> Vec<f64> { (0..dim).map(f).collect() };
    vec![
        // Typical finite points (with distinct per-coord perturbations to avoid accidental ties)
        (
            true,
            make(|i| 0.25 + 0.03 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| -0.25 - 0.02 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| 1.0 + 0.07 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| -1.0 - 0.05 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| 3.0 - 0.09 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| -3.0 + 0.08 * f64::from(u32::try_from(i).unwrap_or(0))),
        ),
        (
            true,
            make(|i| {
                let s = 0.43 + 0.03 * f64::from(u32::try_from(i).unwrap_or(0));
                if i % 2 == 0 { s } else { -s - 0.18 }
            }),
        ),
        // Boundary & extreme domain points
        (false, vec![0.0; dim]),
        (false, vec![-0.0; dim]),
        (false, vec![-1.0; dim]),
        (false, vec![1e-160; dim]),
        (false, vec![1e160; dim]),
    ]
}

fn has_pass34_marginalization(post: &ReducedPosterior) -> bool {
    let p = post.plan();
    !p.hmm_marginals.is_empty()
        || !p.eliminations.is_empty()
        || !p.multi_obs_eliminations.is_empty()
        || !p.mv_eliminations.is_empty()
        || !p.nc_mv_eliminations.is_empty()
        || !p.dense_gp_eliminations.is_empty()
}

fn ref_unconstrained_outcome(
    model: &Model,
    post: &ReducedPosterior,
    data_env: &DataEnv,
    q: &[f64],
) -> Option<(Outcome, BTreeMap<String, Vec<f64>>)> {
    let (_, jac) = post.forward_transform(q).ok()?;
    let nc_jac = post.non_center_jacobian(q).ok()?;
    let draw = post.reconstruct(q, 0).ok()?;
    let compiled_values = draw.values.clone();
    let param_env = ParamEnv {
        reals: draw.values,
        discrete: BTreeMap::new(),
    };
    let interp = RefInterpreter::new(model);
    let out = match interp.eval_log_density(data_env, &param_env) {
        Outcome::Finite(lp) => {
            let total = lp + jac + nc_jac;
            if total.is_finite() {
                Outcome::Finite(total)
            } else {
                Outcome::OutsideSupport
            }
        }
        other => other,
    };
    Some((out, compiled_values))
}

fn check_emits_parity(
    ctx: &str,
    model: &Model,
    post: &ReducedPosterior,
    data_env: &DataEnv,
    q: &[f64],
    compiled_emits: &BTreeMap<String, Vec<f64>>,
) {
    if model.emits.is_empty() {
        return;
    }
    let Ok(draw) = post.reconstruct(q, 0) else {
        return;
    };
    let param_env = ParamEnv {
        reals: draw.values,
        discrete: BTreeMap::new(),
    };
    let interp = RefInterpreter::new(model);
    if let Ok(ref_emits) = interp.eval_emits(data_env, &param_env) {
        for (name, rvals) in &ref_emits {
            let cvals = compiled_emits
                .get(name)
                .unwrap_or_else(|| panic!("{ctx}: missing emit `{name}` in compiled draw"));
            assert_eq!(
                cvals.len(),
                rvals.len(),
                "{ctx}: emit `{name}` len mismatch"
            );
            for (k, (&cv, &rv)) in cvals.iter().zip(rvals).enumerate() {
                if rv.is_finite() {
                    let tol = 1e-7 * (1.0 + rv.abs().max(cv.abs()));
                    assert!(
                        cv.is_finite() && (cv - rv).abs() <= tol,
                        "{ctx}: emit `{name}[{k}]` compiled={cv:e} vs ref={rv:e}"
                    );
                }
            }
        }
    }
}

fn check_fd_grad(ctx: &str, post: &ReducedPosterior, q: &[f64], lp: f64, grad: &[f64]) {
    let dim = q.len();
    if dim == 0 || lp.abs() > 1e12 {
        return;
    }
    let mut ev = post.evaluator();
    let mut dummy = vec![0.0; dim];
    let mut qp = q.to_vec();
    let h = 1e-6;
    for i in 0..dim {
        if !grad[i].is_finite() || grad[i].abs() > 1e10 {
            continue;
        }
        let step = h * (1.0 + q[i].abs());
        qp[i] = q[i] + step;
        let Outcome::Finite(f_plus) = ev.value_grad(&qp, &mut dummy) else {
            qp[i] = q[i];
            continue;
        };
        qp[i] = q[i] - step;
        let Outcome::Finite(f_minus) = ev.value_grad(&qp, &mut dummy) else {
            qp[i] = q[i];
            continue;
        };
        qp[i] = q[i];

        let fd_right = (f_plus - lp) / step;
        let fd_left = (lp - f_minus) / step;
        let kink_scale = 1.0 + fd_right.abs().max(fd_left.abs());
        // Skip coordinates sitting on a non-differentiable kink (e.g. abs(0) or select jump).
        if (fd_right - fd_left).abs() > 1e-2 * kink_scale {
            continue;
        }
        let fd = (f_plus - f_minus) / (2.0 * step);
        let tol = 1e-3 * (1.0 + grad[i].abs().max(fd.abs()));
        assert!(
            (grad[i] - fd).abs() <= tol,
            "{ctx}: grad[{i}] mismatch analytic={:.10e} fd={:.10e} (lp={lp:.10e})",
            grad[i],
            fd
        );
    }
}

fn check_hvp_parity(ctx: &str, post: &ReducedPosterior, q: &[f64], lp: f64, grad: &[f64]) {
    let dim = q.len();
    if dim == 0 || lp.abs() > 1e12 {
        return;
    }
    let Some(cd) = post.direct_compiled_density() else {
        return;
    };
    if !cd.supports_hvp() {
        return;
    }
    let v: Vec<f64> = (0..dim)
        .map(|i| 0.37 * (f64::from(u32::try_from(i + 1).unwrap_or(1))).sin() + 0.51)
        .collect();
    let mut hvp = vec![0.0; dim];
    let mut rsc = ReducedScratch::default();
    let Some(hvp_outcome) = post.eval_hvp(q, &v, &mut hvp, &mut rsc) else {
        return;
    };
    let Outcome::Finite(hlp) = hvp_outcome else {
        panic!("{ctx}: eval_hvp returned {hvp_outcome:?} while value_grad returned Finite({lp:e})");
    };
    let lp_tol = 1e-7 * (1.0 + lp.abs().max(hlp.abs()));
    assert!(
        (hlp - lp).abs() <= lp_tol,
        "{ctx}: hvp lp={hlp:e} vs grad lp={lp:e}"
    );

    // Central FD of `value_grad` along `v` at `h` and `h/2` to filter out kinks / branch flips.
    let mut ev = post.evaluator();
    let mut eval_g = |step: f64| -> Option<(Vec<f64>, Vec<f64>)> {
        let qp: Vec<f64> = q.iter().zip(&v).map(|(&qi, &vi)| qi + step * vi).collect();
        let qm: Vec<f64> = q.iter().zip(&v).map(|(&qi, &vi)| qi - step * vi).collect();
        let (mut gp, mut gm) = (vec![0.0; dim], vec![0.0; dim]);
        if let (Outcome::Finite(_), Outcome::Finite(_)) =
            (ev.value_grad(&qp, &mut gp), ev.value_grad(&qm, &mut gm))
        {
            Some((gp, gm))
        } else {
            None
        }
    };
    let h = 1e-5;
    let (Some((gp1, gm1)), Some((gp2, gm2))) = (eval_g(h), eval_g(0.5 * h)) else {
        return;
    };
    for i in 0..dim {
        if !hvp[i].is_finite() || hvp[i].abs() > 1e9 {
            continue;
        }
        // Skip isolated-point discontinuities (e.g. `select(x == 0.25, ...)` evaluated right at 0.25)
        // where `grad(q)` jumps relative to the midpoint of `grad(q ± h*v)`.
        let g_mid = f64::midpoint(gp2[i], gm2[i]);
        if (grad[i] - g_mid).abs() > 1e-3 * (1.0 + grad[i].abs().max(g_mid.abs())) {
            continue;
        }
        let fd1 = (gp1[i] - gm1[i]) / (2.0 * h);
        let fd2 = (gp2[i] - gm2[i]) / h;
        let smooth_scale = 1.0 + fd1.abs().max(fd2.abs());
        if (fd1 - fd2).abs() > 1e-2 * smooth_scale {
            // Crossing a select boundary or 2nd-order kink within ±h*v.
            continue;
        }
        let tol = 1e-3 * (1.0 + hvp[i].abs().max(fd2.abs()));
        assert!(
            (hvp[i] - fd2).abs() <= tol,
            "{ctx}: hvp[{i}] mismatch ad={:.10e} fd={:.10e} (fd1={:.10e})",
            hvp[i],
            fd2,
            fd1
        );
    }
}

fn verify_posterior(
    seed: u64,
    label: &str,
    tag: &str,
    model: &Model,
    post: &ReducedPosterior,
    data_env: &DataEnv,
) {
    let dim = post.layout().total_dim;
    let is_marginalized = has_pass34_marginalization(post);
    let mut ev = post.evaluator();
    let mut cd_sc = numenomics_ir::DensityScratch::default();

    for (is_typical, q) in eval_points_for_dim(dim) {
        let ctx = format!("[seed={seed:#x} {tag}] {label} q={q:?}");
        let mut grad = vec![0.0; dim];
        let compiled_out = ev.value_grad(&q, &mut grad);

        if !is_marginalized {
            let primal = post
                .direct_compiled_density()
                .map(|cd| cd.log_density(&q, &mut cd_sc));
            if let Some((ref_out, compiled_emits)) =
                ref_unconstrained_outcome(model, post, data_env, &q)
            {
                match (&ref_out, primal, &compiled_out) {
                    (Outcome::Finite(rv), Some(cv), _) => {
                        let tol = 1e-7 * (1.0 + rv.abs().max(cv.abs()));
                        assert!(
                            cv.is_finite() && (cv - rv).abs() <= tol,
                            "{ctx}: Ref=Finite({rv:.12e}) vs Compiled primal={cv:.12e}"
                        );
                        if let Outcome::Finite(cg) = compiled_out {
                            assert!(
                                (cg - rv).abs() <= tol,
                                "{ctx}: Ref=Finite({rv:.12e}) vs Compiled value_grad={cg:.12e}"
                            );
                        }
                        if is_typical {
                            check_emits_parity(&ctx, model, post, data_env, &q, &compiled_emits);
                        }
                    }
                    (Outcome::Finite(rv), None, Outcome::Finite(cg)) => {
                        let tol = 1e-7 * (1.0 + rv.abs().max(cg.abs()));
                        assert!(
                            (cg - rv).abs() <= tol,
                            "{ctx}: Ref=Finite({rv:.12e}) vs Specialized={cg:.12e}"
                        );
                    }
                    (Outcome::OutsideSupport | Outcome::Fault { .. }, Some(cv), _) => {
                        let allowed_inf_rescue = matches!(
                            ref_out,
                            Outcome::Fault {
                                kind: numenomics_model::FaultKind::Infinity
                                    | numenomics_model::FaultKind::DivisionByZero,
                                ..
                            }
                        ) && (!is_typical
                            || !post.plan().fp_stabilizations.is_empty());
                        if !allowed_inf_rescue {
                            assert!(
                                !cv.is_finite(),
                                "{ctx}: Ref={ref_out:?} vs Compiled primal=Finite({cv:.12e})"
                            );
                            assert!(
                                !matches!(compiled_out, Outcome::Finite(_)),
                                "{ctx}: Ref={ref_out:?} vs Compiled value_grad={compiled_out:?}"
                            );
                        }
                    }
                    (
                        Outcome::OutsideSupport | Outcome::Fault { .. },
                        None,
                        Outcome::Finite(cg),
                    ) => {
                        panic!("{ctx}: Ref={ref_out:?} vs Specialized=Finite({cg:.12e})");
                    }
                    _ => {}
                }
            }
        }

        if is_typical && let Outcome::Finite(lp) = compiled_out {
            check_fd_grad(&ctx, post, &q, lp, &grad);
            check_hvp_parity(&ctx, post, &q, lp, &grad);
        }
    }
}

/// Runs Oracles 1, 2, and 3 on a generated `Model`.
pub(crate) fn verify_model_all_oracles(
    seed: u64,
    label: &str,
    model: &Model,
    bound: &BoundData,
    data_env: &DataEnv,
) -> OracleSummary {
    if check_model(model).is_err() {
        assert!(
            compile_plan(model, CompileOptions::default()).is_err(),
            "[seed={seed:#x}] {label}: compile_plan succeeded despite check_model Err"
        );
        assert!(
            compile_black_box(model).is_err(),
            "[seed={seed:#x}] {label}: compile_black_box succeeded despite check_model Err"
        );
        return OracleSummary {
            passed_check: false,
        };
    }

    let plan_raw = compile_black_box(model)
        .unwrap_or_else(|e| panic!("[seed={seed:#x}] {label}: compile_black_box failed: {e}"));
    let plan_opt = compile_plan(model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("[seed={seed:#x}] {label}: compile_plan failed: {e}"));
    plan_opt
        .replay_certificates()
        .unwrap_or_else(|e| panic!("[seed={seed:#x}] {label}: replay_certificates failed: {e}"));

    let post_raw = ReducedPosterior::bind(plan_raw, bound);
    let post_opt = ReducedPosterior::bind(plan_opt, bound);

    match (&post_raw, &post_opt) {
        (Ok(pr), Ok(po)) => {
            verify_posterior(seed, label, "raw", model, pr, data_env);
            verify_posterior(seed, label, "opt", model, po, data_env);
            // Also exercise Layer-2 ModelGraph lifting (must never panic and dim must match).
            if let Some(mg) = po.build_model_graph(bound, "fuzz") {
                assert_eq!(
                    mg.dim,
                    po.layout().total_dim,
                    "[seed={seed:#x}] {label}: ModelGraph dim mismatch"
                );
            }
        }
        (Ok(_), Err(e)) => {
            panic!("[seed={seed:#x}] {label}: raw bound ok but opt failed to bind: {e}");
        }
        (Err(e), Ok(_)) => {
            panic!("[seed={seed:#x}] {label}: opt bound ok but raw failed to bind: {e}");
        }
        (Err(e_raw), Err(e_opt)) => {
            // If `check_model` succeeded and `RefInterpreter` evaluates the model to a finite
            // log-density on any interior parameter point, BOTH compiled plans failing to bind
            // is a real lowering regression — never silently swallow it!
            let interp = RefInterpreter::new(model);
            for probe_seed in [0.42_f64, -0.42_f64, 1.25_f64] {
                let probe = build_finite_probe_params(model, bound, probe_seed);
                let ref_out = interp.eval_log_density(data_env, &probe);
                assert!(
                    !matches!(ref_out, Outcome::Finite(_)),
                    "[seed={seed:#x}] {label}: RefInterpreter succeeded ({ref_out:?}) at probe={probe_seed} \
                     but BOTH compiled plans failed to bind!\n  raw: {e_raw}\n  opt: {e_opt}"
                );
            }
        }
    }

    OracleSummary { passed_check: true }
}

fn const_bound_value(model: &Model, expr: ExprId) -> Option<f64> {
    match model.exprs.get(expr).map(|n| &n.kind)? {
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(v)),
            ..
        } => Some(*v),
        ExprKind::Atom {
            atom: Atom::Const(Literal::Int(i)),
            ..
        } =>
        {
            #[allow(clippy::cast_precision_loss)]
            Some(*i as f64)
        }
        _ => None,
    }
}

#[allow(clippy::too_many_lines)]
fn build_finite_probe_params(model: &Model, bound: &BoundData, real_val: f64) -> ParamEnv {
    let dim_sizes: BTreeMap<_, _> = model
        .dims
        .iter()
        .filter_map(|d| bound.dim_sizes.get(&d.name).map(|&sz| (d.id, sz)))
        .collect();
    let mut reals = BTreeMap::new();
    let mut discrete = BTreeMap::new();
    for v in &model.vars {
        if v.kind != VarKind::Param {
            continue;
        }
        let shape: Vec<usize> =
            v.ty.dims
                .iter()
                .map(|d| dim_sizes.get(d).copied().unwrap_or(1))
                .collect();
        let len: usize = shape
            .iter()
            .product::<usize>()
            .max(usize::from(shape.is_empty()));
        match v.ty.support {
            Support::Finite(_) => {
                discrete.insert(v.name.clone(), vec![0_usize; len]);
            }
            Support::Real => {
                let vals: Vec<f64> = (0..len)
                    .map(|i| real_val + 0.03 * f64::from(u32::try_from(i).unwrap_or(0)))
                    .collect();
                reals.insert(v.name.clone(), vals);
            }
            Support::Lower(lo) => {
                let base = const_bound_value(model, lo).unwrap_or(0.0);
                let shift = real_val.abs().max(0.25);
                let vals: Vec<f64> = (0..len)
                    .map(|i| base + shift + 0.03 * f64::from(u32::try_from(i).unwrap_or(0)))
                    .collect();
                reals.insert(v.name.clone(), vals);
            }
            Support::Upper(hi) => {
                let base = const_bound_value(model, hi).unwrap_or(0.0);
                let shift = real_val.abs().max(0.25);
                let vals: Vec<f64> = (0..len)
                    .map(|i| base - shift - 0.03 * f64::from(u32::try_from(i).unwrap_or(0)))
                    .collect();
                reals.insert(v.name.clone(), vals);
            }
            Support::Interval(lo, hi) => {
                let a = const_bound_value(model, lo).unwrap_or(0.0);
                let b = const_bound_value(model, hi).unwrap_or(a + 1.0);
                let frac = if real_val >= 0.0 { 0.6 } else { 0.4 };
                let mid = a + frac * (b - a);
                reals.insert(v.name.clone(), vec![mid; len]);
            }
            Support::Ordered(d) => {
                let k = dim_sizes.get(&d).copied().unwrap_or(1).max(1);
                let rows = len / k;
                let mut vals = Vec::with_capacity(len);
                for _ in 0..rows {
                    for j in 0..k {
                        vals.push(real_val + 0.2 * f64::from(u32::try_from(j).unwrap_or(0)));
                    }
                }
                reals.insert(v.name.clone(), vals);
            }
            Support::PositiveOrdered(d) => {
                let k = dim_sizes.get(&d).copied().unwrap_or(1).max(1);
                let rows = len / k;
                let mut vals = Vec::with_capacity(len);
                let base = real_val.abs() + 0.5;
                for _ in 0..rows {
                    for j in 0..k {
                        vals.push(base + 0.2 * f64::from(u32::try_from(j).unwrap_or(0)));
                    }
                }
                reals.insert(v.name.clone(), vals);
            }
            Support::Simplex(d) => {
                let k = dim_sizes.get(&d).copied().unwrap_or(1).max(1);
                #[allow(clippy::cast_precision_loss)]
                let p = 1.0 / (k as f64);
                reals.insert(v.name.clone(), vec![p; len]);
            }
            Support::ZeroSum(_) => {
                reals.insert(v.name.clone(), vec![0.0; len]);
            }
            Support::UnitVector(d) => {
                let k = dim_sizes.get(&d).copied().unwrap_or(1).max(1);
                let rows = len / k;
                let mut vals = vec![0.0; len];
                for r in 0..rows {
                    vals[r * k] = 1.0;
                }
                reals.insert(v.name.clone(), vals);
            }
            Support::CholCorr(d) | Support::Spd(d) => {
                let n = dim_sizes.get(&d).copied().unwrap_or(1).max(1);
                let count = len / (n * n).max(1);
                let mut vals = vec![0.0; len];
                for b in 0..count {
                    for i in 0..n {
                        vals[b * n * n + i * n + i] = 1.0;
                    }
                }
                reals.insert(v.name.clone(), vals);
            }
            Support::CholCov(r, c) => {
                let m = dim_sizes.get(&r).copied().unwrap_or(1).max(1);
                let n = dim_sizes.get(&c).copied().unwrap_or(1).max(1);
                let count = len / (m * n).max(1);
                let mut vals = vec![0.0; len];
                for b in 0..count {
                    for i in 0..m.min(n) {
                        vals[b * m * n + i * n + i] = 1.0;
                    }
                }
                reals.insert(v.name.clone(), vals);
            }
        }
    }
    ParamEnv { reals, discrete }
}
