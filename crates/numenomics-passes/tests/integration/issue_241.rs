//! Regression tests for Numenomics/numenomics#241:
//! 1. Canonical built-in `*_lpdf` density kernels (`normal_lpdf`, `mv_normal_lpdf`,
//!    `mv_normal_chol_lpdf`, `mv_student_t_lpdf`, `mv_normal_mix_lpdf`,
//!    `mv_student_t_mix_lpdf`) compile through `numenomics-syntax` and Pass 0
//!    `check_model`, and evaluate with exact `RefInterpreter == CompiledDensity`
//!    value parity and central finite-difference gradient agreement.
//! 2. Exact `#241` reproducers from `apin/models/num/*.num` (`arma11`,
//!    `lotka_volterra`, `low_dim_gauss_mix`, `exact_bimodal_2d`, `exact_funnel_10d`,
//!    `exact_multimodal_4d`, `exact_student_t_4d`, `ill_cond_gaussian_100d`,
//!    `student_t_mix_10d`) compile and evaluate cleanly.
//! 3. `#216` unknown-function rejection (`nonexistent_fn`, `bogus_lpdf`,
//!    `bogus_lpmf`, `bogus_lcdf`, `bogus_lccdf`) plus strict arity and `DimId`
//!    checking remain enforced in both `numenomics-syntax` and Pass 0 `check_model`.

use numenomics_model::{
    Atom, CheckErrorKind, DensityKernel, DimKind, DistFamily, ExprKind, FactorKind, FactorRole,
    KernelId, Literal, Model, Outcome, Posterior, Size, SourceSpan, Stage, Support, Ty, VarKind,
    check_model,
};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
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
    val_tol: f64,
    grad_tol: f64,
) {
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some(model_name)).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, bound).expect("bind");
    let mut ev = post.evaluator();

    for q in points {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled logp for {model_name} at q={q:?}");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&model, &post, data_env, q) else {
            panic!("expected finite ref logp for {model_name} at q={q:?}");
        };
        assert!(
            (compiled_lp - ref_lp).abs() < val_tol,
            "{model_name} at {q:?}: compiled={compiled_lp:.12} ref={ref_lp:.12}"
        );
        let fd = fd_grad(&post, q, 1e-6);
        for (i, (&ga, &gf)) in grad.iter().zip(&fd).enumerate() {
            assert!(
                (ga - gf).abs() < grad_tol * (1.0 + gf.abs()),
                "{model_name} at {q:?} coord {i}: analytic={ga:.10}, fd={gf:.10}"
            );
        }
    }
}

#[test]
fn canonical_density_kernel_registry_roundtrips() {
    let mut seen = std::collections::BTreeSet::new();
    for &k in DensityKernel::ALL {
        assert!(seen.insert(k.as_str()), "duplicate kernel {}", k.as_str());
        assert_eq!(DensityKernel::from_name(k.as_str()), Some(k));
        assert!(k.arity() >= 3);
        assert_ne!(k.signature(), "");
    }
    assert_eq!(DensityKernel::from_name("bogus_lpdf"), None);
    assert_eq!(DensityKernel::from_name("nonexistent_fn"), None);
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_builtin_lpdf_kernels_parity_and_fd() {
    // 1. Scalar & vectorized `normal_lpdf(x, mu, sigma)`
    let normal_src = r"
model normal_lpdf_test[D](y: real[D]) {
    mu: real[D] ~ flat()
    sigma: positive ~ half_normal(2.0)
    potential(mu, sigma) += normal_lpdf(y, mu, sigma) + normal_lpdf(mu, 0, 3.0)
}
";
    let bound = BoundData::new()
        .with_dim("D", 3)
        .with_reals("y", vec![-0.4, 0.7, 1.8]);
    let data = DataEnv::new()
        .with_dim("D", 3)
        .with_reals("y", vec![-0.4, 0.7, 1.8]);
    assert_parity_and_fd(
        normal_src,
        "normal_lpdf_test",
        &bound,
        &data,
        &[vec![0.1, -0.3, 0.9, -0.2], vec![-0.5, 0.4, 1.1, 0.5]],
        1e-10,
        1e-6,
    );

    // 2. `mv_normal_lpdf(x, mu, Sigma)` (both data covariance and dynamic parameter covariance)
    let mv_normal_src = r"
model mv_normal_lpdf_test[D](mu: real[D], Sigma: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_lpdf(x, mu, Sigma)
}
";
    let sigma_2d = vec![1.5, 0.4, 0.4, 0.9];
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.3, -0.7])
        .with_reals("Sigma", sigma_2d.clone());
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.3, -0.7])
        .with_reals("Sigma", sigma_2d.clone());
    assert_parity_and_fd(
        mv_normal_src,
        "mv_normal_lpdf_test",
        &bound,
        &data,
        &[vec![0.0, 0.0], vec![1.2, -0.8]],
        1e-10,
        1e-6,
    );

    // 3. `mv_normal_chol_lpdf(x, mu, L)` (exact `ill_cond_gaussian_100d` pattern)
    let mv_chol_src = r"
model ill_cond_gaussian[D](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    mu: real[D],
    L: real[D, D]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    potential(z) += mv_normal_chol_lpdf(u, mu, L) + log_abs_det_A
}
";
    let a_mat = vec![1.2, 0.1, 0.0, 0.8];
    let l_mat = vec![1.1, 0.0, 0.35, 0.75];
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("mu", vec![-0.1, 0.4])
        .with_reals("L", l_mat.clone());
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("mu", vec![-0.1, 0.4])
        .with_reals("L", l_mat);
    assert_parity_and_fd(
        mv_chol_src,
        "ill_cond_gaussian",
        &bound,
        &data,
        &[vec![0.4, -0.9], vec![-1.3, 0.6]],
        1e-10,
        1e-6,
    );

    // 4. `mv_student_t_lpdf(x, nu, mu, Sigma)` (exact `exact_student_t_4d` pattern)
    let mv_t_src = r"
model exact_student_t[D](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    nu: positive,
    mu: real[D],
    Sigma: real[D, D]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    potential(z) += mv_student_t_lpdf(u, nu, mu, Sigma) + log_abs_det_A
}
";
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("nu", vec![4.5])
        .with_reals("mu", vec![0.3, -0.7])
        .with_reals("Sigma", sigma_2d.clone());
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("nu", vec![4.5])
        .with_reals("mu", vec![0.3, -0.7])
        .with_reals("Sigma", sigma_2d.clone());
    assert_parity_and_fd(
        mv_t_src,
        "exact_student_t",
        &bound,
        &data,
        &[vec![0.2, 0.5], vec![-1.4, 1.1]],
        1e-10,
        1e-6,
    );

    // 5. `mv_normal_mix_lpdf(x, log_w, mu, Sigma)` (exact `exact_bimodal_2d` / `exact_multimodal_4d` pattern)
    let mv_mix_src = r"
model exact_bimodal[D, K](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    mu: real[K, D],
    log_w: real[K],
    Sigma: real[D, D]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    potential(z) += mv_normal_mix_lpdf(u, log_w, mu, Sigma) + log_abs_det_A
}
";
    let mix_mu = vec![-1.5, 0.5, 1.8, -0.6, 0.2, 1.4];
    let log_w = vec![0.3_f64.ln(), 0.5_f64.ln(), 0.2_f64.ln()];
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("mu", mix_mu.clone())
        .with_reals("log_w", log_w.clone())
        .with_reals("Sigma", sigma_2d.clone());
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("mu", mix_mu.clone())
        .with_reals("log_w", log_w.clone())
        .with_reals("Sigma", sigma_2d.clone());
    assert_parity_and_fd(
        mv_mix_src,
        "exact_bimodal",
        &bound,
        &data,
        &[vec![-0.8, 0.3], vec![1.1, -0.4], vec![0.1, 0.9]],
        1e-10,
        1e-6,
    );

    // 6. `mv_student_t_mix_lpdf(x, log_w, nu, mu, Sigma)` (exact `student_t_mix_10d` reproducer)
    let mv_t_mix_src = r"
model student_t_mix[D, K](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    nu: positive,
    mu: real[K, D],
    log_w: real[K],
    Sigma: real[D, D]
) {
    z: real[D] ~ flat()
    u = A @ z + b
    potential(z) += mv_student_t_mix_lpdf(u, log_w, nu, mu, Sigma) + log_abs_det_A
}
";
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("A", a_mat.clone())
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("nu", vec![5.0])
        .with_reals("mu", mix_mu.clone())
        .with_reals("log_w", log_w.clone())
        .with_reals("Sigma", sigma_2d.clone());
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 3)
        .with_reals("A", a_mat)
        .with_reals("b", vec![0.2, -0.5])
        .with_reals("log_abs_det_A", vec![(1.2_f64 * 0.8).ln()])
        .with_reals("nu", vec![5.0])
        .with_reals("mu", mix_mu)
        .with_reals("log_w", log_w)
        .with_reals("Sigma", sigma_2d);
    assert_parity_and_fd(
        mv_t_mix_src,
        "student_t_mix",
        &bound,
        &data,
        &[vec![-0.8, 0.3], vec![1.1, -0.4], vec![0.1, 0.9]],
        1e-10,
        1e-6,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn apin_reproducer_models_arma_funnel_mix_lotka_volterra_parity_and_fd() {
    // `arma11.num`
    let arma11 = r"
model arma11[seq T](y: real[T]) {
    mu ~ normal(0, 10)
    phi ~ normal(0, 2)
    theta ~ normal(0, 2)
    sigma: positive ~ half_cauchy(2.5)
    err0 = y[0] - (mu + phi * mu)
    err = scan_all t in T init err0 with |prev_err| {
        select(
            t == 0,
            err0,
            y[t] - (mu + phi * y[t - 1] + theta * prev_err)
        )
    }
    plate t in T {
        potential(mu, phi, theta, sigma) += normal_lpdf(err[t], 0, sigma)
    }
}
";
    let bound = BoundData::new()
        .with_dim("T", 5)
        .with_reals("y", vec![0.5, 0.8, 0.3, -0.2, 0.6]);
    let data = DataEnv::new()
        .with_dim("T", 5)
        .with_reals("y", vec![0.5, 0.8, 0.3, -0.2, 0.6]);
    assert_parity_and_fd(
        arma11,
        "arma11",
        &bound,
        &data,
        &[vec![0.2, 0.4, -0.3, -0.1], vec![-0.5, -0.2, 0.5, 0.3]],
        1e-10,
        1e-6,
    );

    // `low_dim_gauss_mix.num` (`log_mix` + `normal_lpdf`)
    let gauss_mix = r"
model low_dim_gauss_mix[N, seq K = 2](y: real[N]) {
    mu: ordered[K] ~ normal(0, 2)
    sigma: positive[K] ~ half_normal(2)
    theta: unit ~ beta(5, 5)
    plate n in N {
        potential(theta, mu, sigma) += log_mix(
            theta,
            normal_lpdf(y[n], mu[0], sigma[0]),
            normal_lpdf(y[n], mu[1], sigma[1])
        )
    }
}
";
    let bound = BoundData::new()
        .with_dim("N", 4)
        .with_reals("y", vec![-1.2, -0.8, 1.5, 2.1]);
    let data = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("y", vec![-1.2, -0.8, 1.5, 2.1]);
    assert_parity_and_fd(
        gauss_mix,
        "low_dim_gauss_mix",
        &bound,
        &data,
        &[
            vec![-0.8, 0.7, -0.2, 0.1, 0.3],
            vec![-0.2, 0.4, 0.1, -0.3, -0.5],
        ],
        1e-10,
        1e-6,
    );

    // `exact_funnel_10d.num` (tested at D=4 for fast FD verification)
    let funnel = r"
model exact_funnel[seq D](
    A: real[D, D],
    b: real[D],
    log_abs_det_A: real,
    v_sd: positive
) {
    z: real[D] ~ flat()
    u = A @ z + b
    potential(z) += normal_lpdf(u[0], 0, v_sd) + log_abs_det_A
    plate i in D {
        potential(z) += select(i == 0, 0.0, normal_lpdf(u[i], 0, exp(0.5 * u[0])))
    }
}
";
    let a4 = vec![
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    let bound = BoundData::new()
        .with_dim("D", 4)
        .with_reals("A", a4.clone())
        .with_reals("b", vec![0.1, -0.2, 0.3, -0.1])
        .with_reals("log_abs_det_A", vec![0.0])
        .with_reals("v_sd", vec![3.0]);
    let data = DataEnv::new()
        .with_dim("D", 4)
        .with_reals("A", a4)
        .with_reals("b", vec![0.1, -0.2, 0.3, -0.1])
        .with_reals("log_abs_det_A", vec![0.0])
        .with_reals("v_sd", vec![3.0]);
    assert_parity_and_fd(
        funnel,
        "exact_funnel",
        &bound,
        &data,
        &[vec![0.4, -0.5, 0.8, -0.3], vec![-1.2, 0.2, -0.4, 0.1]],
        1e-10,
        1e-6,
    );

    // `lotka_volterra.num` (`normal_lpdf` + `ode_rk45_lotka_volterra`)
    let lotka = r"
model lotka_volterra[N, seq S = 2, seq P = 4](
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
    let bound = BoundData::new()
        .with_dim("N", 2)
        .with_reals("ts", vec![1.0, 2.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8]);
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("ts", vec![1.0, 2.0])
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", vec![47.2, 6.1, 70.2, 9.8]);
    // 8 unconstrained coords: theta[4], z_init[2], sigma[2]
    assert_parity_and_fd(
        lotka,
        "lotka_volterra",
        &bound,
        &data,
        &[vec![-0.5, -3.5, -0.2, -3.6, 3.4, 1.4, -1.2, -1.1]],
        1e-5,
        1e-4,
    );
}

#[test]
fn compile_all_apin_num_models_if_present() {
    // Workspace layout has `../apin/models/num/*.num` next to the `numenomics` repo.
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let Some(apin_dir) = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(|p| p.join("apin/models/num"))
    else {
        return;
    };
    if !apin_dir.is_dir() {
        return;
    }
    let reg = ModuleRegistry::new();
    let mut compiled = 0usize;
    let mut entries: Vec<_> = std::fs::read_dir(&apin_dir)
        .expect("read apin/models/num")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("num"))
        .collect();
    entries.sort();
    for path in entries {
        let src = std::fs::read_to_string(&path).expect("read .num");
        let model = compile_source(&src, &reg, None)
            .unwrap_or_else(|e| panic!("failed to compile {}: {e}", path.display()));
        compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("failed to plan {}: {e}", path.display()));
        compiled += 1;
    }
    assert!(
        compiled >= 14,
        "expected >= 14 apin models, compiled {compiled}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn unknown_lpdf_and_arity_or_dim_mismatches_rejected() {
    let reg = ModuleRegistry::new();

    // Unknown functions including bogus `*_lpdf`/`*_lpmf`/`*_lcdf`/`*_lccdf` MUST fail compile time.
    for bad_call in [
        "nonexistent_fn(x)",
        "bogus_lpdf(x, 0, 1)",
        "bogus_lpmf(x, 1)",
        "bogus_lcdf(x, 0, 1)",
        "bogus_lccdf(x, 0, 1)",
    ] {
        let src =
            format!("model bad_fn() {{\n    x ~ flat()\n    potential(x) += {bad_call}\n}}\n");
        let err = compile_source(&src, &reg, Some("bad_fn"))
            .expect_err(&format!("expected unknown function error for `{bad_call}`"));
        assert!(
            err.to_string().contains("unknown function"),
            "expected `unknown function` for `{bad_call}`, got: {err}"
        );
    }

    // Wrong arity for every registered DensityKernel MUST fail compile time.
    for bad_arity in [
        "normal_lpdf(x, 0)",
        "normal_lpdf(x, 0, 1, 2)",
        "mv_normal_lpdf(v, mu)",
        "mv_normal_chol_lpdf(v, mu, S, S)",
        "mv_student_t_lpdf(v, nu, mu)",
        "mv_normal_mix_lpdf(v, lw, m)",
        "mv_student_t_mix_lpdf(v, lw, nu, m)",
    ] {
        let src = format!(
            "model bad_arity[D, K](mu: real[D], S: real[D, D], lw: real[K], m: real[K, D], nu: positive) {{\n\
             x ~ flat()\n\
             v: real[D] ~ flat()\n\
             potential(x, v) += {bad_arity}\n\
             }}\n"
        );
        let err = compile_source(&src, &reg, Some("bad_arity"))
            .expect_err(&format!("expected arity error for `{bad_arity}`"));
        assert!(
            err.to_string().contains("expects"),
            "expected arity diagnostic for `{bad_arity}`, got: {err}"
        );
    }

    // Dimension mismatches MUST fail Pass 0 with `DimMismatch`.
    let bad_dims_src = r"
model bad_dims[D, E](mu: real[E], S: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_lpdf(x, mu, S)
}
";
    let err = compile_source(bad_dims_src, &reg, Some("bad_dims"))
        .expect_err("expected DimMismatch for mv_normal_lpdf with distinct dims");
    assert!(
        err.to_string().contains("DimMismatch"),
        "expected DimMismatch, got: {err}"
    );

    // Direct-IR Pass 0 rejection of bogus `*_lpdf` and wrong arity on valid `normal_lpdf`.
    for (kernel_name, arity, expected_kind) in [
        ("bogus_lpdf", 3, CheckErrorKind::UnknownRef),
        ("nonexistent_fn", 1, CheckErrorKind::UnknownRef),
        ("normal_lpdf", 2, CheckErrorKind::InvalidDist),
        ("mv_student_t_mix_lpdf", 4, CheckErrorKind::InvalidDist),
    ] {
        let mut model = Model::new("direct_ir_check", None, SourceSpan::SYNTHETIC);
        let x = model.add_var(
            "x",
            VarKind::Param,
            Ty::scalar_real(Stage::Param),
            None,
            SourceSpan::SYNTHETIC,
        );
        let x_ref = model.exprs.push(
            ExprKind::Atom {
                atom: Atom::Ref(x),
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
        let mut call_args = vec![x_ref];
        for _ in 1..arity {
            call_args.push(one);
        }
        let call = model.exprs.push(
            ExprKind::Call {
                kernel: KernelId::new(kernel_name),
                args: call_args,
            },
            SourceSpan::SYNTHETIC,
        );
        model.add_factor(
            Vec::new(),
            FactorKind::Dist {
                family: DistFamily::Normal,
                value: x_ref,
                args: vec![call, one],
                role: FactorRole::Latent,
            },
            SourceSpan::SYNTHETIC,
        );
        let errs = check_model(&model).expect_err(&format!(
            "Pass 0 must reject `{kernel_name}` with {arity} args"
        ));
        assert!(
            errs.iter().any(|e| e.kind == expected_kind),
            "expected {expected_kind:?} for `{kernel_name}` ({arity} args), got: {errs:?}"
        );
    }

    // Direct-IR Pass 0 DimMismatch on `normal_lpdf` with two distinct 1D dims.
    let mut model = Model::new(
        "direct_normal_lpdf_dim_mismatch",
        None,
        SourceSpan::SYNTHETIC,
    );
    let a_dim = model.add_dim("A", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC);
    let b_dim = model.add_dim("B", Size::Static(2), DimKind::Set, SourceSpan::SYNTHETIC);
    let xa = model.add_var(
        "xa",
        VarKind::Param,
        Ty {
            dtype: numenomics_model::Dtype::Real,
            dims: vec![a_dim],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let xb = model.add_var(
        "xb",
        VarKind::Data,
        Ty {
            dtype: numenomics_model::Dtype::Real,
            dims: vec![b_dim],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let ea = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(xa),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let eb = model.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(xb),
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
    let call = model.exprs.push(
        ExprKind::Call {
            kernel: KernelId::new(DensityKernel::NormalLpdf.as_str()),
            args: vec![ea, eb, one],
        },
        SourceSpan::SYNTHETIC,
    );
    model.add_factor(
        Vec::new(),
        FactorKind::Potential {
            expr: call,
            scope: vec![xa],
            role: numenomics_model::PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );
    let errs = check_model(&model).expect_err("Pass 0 must reject mismatched dims in normal_lpdf");
    assert!(
        errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch),
        "expected DimMismatch, got: {errs:?}"
    );
}

#[test]
fn normal_lpdf_rejects_transposed_dim_order_and_accepts_matching_order() {
    let reg = ModuleRegistry::new();

    // P1-1 reproducer: `x[A, B]` vs `mu[B, A]` MUST fail Pass 0 with `DimMismatch`.
    let transposed_src = r"
model normal_transposed[A, B](x: real[A, B], mu: real[B, A]) {
    sigma: positive ~ half_normal(2.0)
    potential(sigma) += normal_lpdf(x, mu, sigma)
}
";
    let err = compile_source(transposed_src, &reg, Some("normal_transposed"))
        .expect_err("Pass 0 must reject transposed dims [A, B] vs [B, A] in normal_lpdf");
    assert!(
        err.to_string().contains("DimMismatch"),
        "expected DimMismatch for transposed dims, got: {err}"
    );

    // Matching ordered dims `[A, B]` and `[A, B]` MUST compile and achieve exact parity + FD.
    let ordered_src = r"
model normal_ordered[A, B](x: real[A, B], mu: real[A, B]) {
    sigma: positive ~ half_normal(2.0)
    potential(sigma) += normal_lpdf(x, mu, sigma)
}
";
    let bound = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .with_reals("mu", vec![0.5, 2.5, 2.0, 4.5, 4.0, 5.5]);
    let data = DataEnv::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("x", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .with_reals("mu", vec![0.5, 2.5, 2.0, 4.5, 4.0, 5.5]);
    assert_parity_and_fd(
        ordered_src,
        "normal_ordered",
        &bound,
        &data,
        &[vec![0.0], vec![0.4]],
        1e-10,
        1e-6,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn asymmetric_and_nan_upper_triangle_rejected_in_both_evaluators() {
    let reg = ModuleRegistry::new();
    let asym = vec![1.0, 100.0, 0.0, 1.0];
    let nan_upper = vec![1.0, f64::NAN, 0.0, 1.0];
    let log_w = vec![0.5_f64.ln(), 0.5_f64.ln()];
    let mix_mu = vec![0.0, 0.0, 1.0, -1.0];

    // 1. Constant/data matrices for all 5 matrix kernels:
    //    `[[1, 100], [0, 1]]` -> `OutsideSupport` in BOTH `RefInterpreter` and `CompiledDensity`;
    //    `[[1, NaN], [0, 1]]` -> rejected (never `Outcome::Finite`) in BOTH.
    let cases: [(&str, &str); 5] = [
        (
            "mv_norm_const",
            r"
model mv_norm_const[D](mu: real[D], M: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_lpdf(x, mu, M)
}
",
        ),
        (
            "mv_chol_const",
            r"
model mv_chol_const[D](mu: real[D], M: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_chol_lpdf(x, mu, M)
}
",
        ),
        (
            "mv_t_const",
            r"
model mv_t_const[D](nu: positive, mu: real[D], M: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_student_t_lpdf(x, nu, mu, M)
}
",
        ),
        (
            "mv_mix_const",
            r"
model mv_mix_const[D, K](log_w: real[K], mu: real[K, D], M: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_mix_lpdf(x, log_w, mu, M)
}
",
        ),
        (
            "mv_t_mix_const",
            r"
model mv_t_mix_const[D, K](log_w: real[K], nu: positive, mu: real[K, D], M: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_student_t_mix_lpdf(x, log_w, nu, mu, M)
}
",
        ),
    ];

    for (name, src) in cases {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

        let mut bound_asym = BoundData::new()
            .with_dim("D", 2)
            .with_reals("M", asym.clone());
        let mut data_asym = DataEnv::new()
            .with_dim("D", 2)
            .with_reals("M", asym.clone());
        let mut bound_nan = BoundData::new()
            .with_dim("D", 2)
            .with_reals("M", nan_upper.clone());
        let mut data_nan = DataEnv::new()
            .with_dim("D", 2)
            .with_reals("M", nan_upper.clone());

        if name.contains("mix") {
            bound_asym = bound_asym
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
            data_asym = data_asym
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
            bound_nan = bound_nan
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
            data_nan = data_nan
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
        } else {
            bound_asym = bound_asym.with_reals("mu", vec![0.0, 0.0]);
            data_asym = data_asym.with_reals("mu", vec![0.0, 0.0]);
            bound_nan = bound_nan.with_reals("mu", vec![0.0, 0.0]);
            data_nan = data_nan.with_reals("mu", vec![0.0, 0.0]);
        }
        if name.contains("_t_") {
            bound_asym = bound_asym.with_reals("nu", vec![4.0]);
            data_asym = data_asym.with_reals("nu", vec![4.0]);
            bound_nan = bound_nan.with_reals("nu", vec![4.0]);
            data_nan = data_nan.with_reals("nu", vec![4.0]);
        }

        // Asymmetric `[[1, 100], [0, 1]]`: MUST be `OutsideSupport` in BOTH evaluators.
        let post = ReducedPosterior::bind(plan.clone(), &bound_asym).expect("bind asym");
        let mut ev = post.evaluator();
        let q = [0.0, 0.0];
        let mut g = [0.0, 0.0];
        let compiled_out = ev.value_grad(&q, &mut g);
        assert!(
            matches!(compiled_out, Outcome::OutsideSupport),
            "{name} compiled asym must be OutsideSupport, got {compiled_out:?}"
        );
        let ref_out = ref_unconstrained_lp(&model, &post, &data_asym, &q);
        assert!(
            matches!(ref_out, Outcome::OutsideSupport),
            "{name} ref asym must be OutsideSupport, got {ref_out:?}"
        );

        // `[[1, NaN], [0, 1]]`: `RefInterpreter` faults with `NaN`; `CompiledDensity` rejects at bind.
        let params = ParamEnv::new().with_reals("x", vec![0.0, 0.0]);
        let ref_nan = RefInterpreter::new(&model).eval_log_density(&data_nan, &params);
        assert!(
            !matches!(ref_nan, Outcome::Finite(_)),
            "{name} ref NaN upper triangle must not be finite, got {ref_nan:?}"
        );
        assert!(
            ReducedPosterior::bind(plan, &bound_nan).is_err(),
            "{name} compiled bind must reject NaN data matrix"
        );
    }

    // 2. Dynamic parameter matrices for all 5 kernels:
    //    tests both runtime asymmetric `[[1, 100], [0, 1]]` AND runtime upper-triangle `NaN`
    //    via `M = I + E_01 * upper_expr` (`upper_expr = log(a)` at `a = -1.0` -> `NaN`!).
    let dyn_cases: [(&str, &str); 5] = [
        (
            "dyn_mv_norm",
            r"
model dyn_mv_norm[D](mu: real[D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    a ~ flat()
    M = base + log(a) * e01
    potential(x, a) += mv_normal_lpdf(x, mu, M)
}
",
        ),
        (
            "dyn_mv_chol",
            r"
model dyn_mv_chol[D](mu: real[D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    a ~ flat()
    M = base + log(a) * e01
    potential(x, a) += mv_normal_chol_lpdf(x, mu, M)
}
",
        ),
        (
            "dyn_mv_t",
            r"
model dyn_mv_t[D](nu: positive, mu: real[D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    a ~ flat()
    M = base + log(a) * e01
    potential(x, a) += mv_student_t_lpdf(x, nu, mu, M)
}
",
        ),
        (
            "dyn_mv_mix",
            r"
model dyn_mv_mix[D, K](log_w: real[K], mu: real[K, D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    a ~ flat()
    M = base + log(a) * e01
    potential(x, a) += mv_normal_mix_lpdf(x, log_w, mu, M)
}
",
        ),
        (
            "dyn_mv_t_mix",
            r"
model dyn_mv_t_mix[D, K](log_w: real[K], nu: positive, mu: real[K, D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    a ~ flat()
    M = base + log(a) * e01
    potential(x, a) += mv_student_t_mix_lpdf(x, log_w, nu, mu, M)
}
",
        ),
    ];

    let eye = vec![1.0, 0.0, 0.0, 1.0];
    let e01 = vec![0.0, 1.0, 0.0, 0.0];
    for (name, src) in dyn_cases {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let mut bound = BoundData::new()
            .with_dim("D", 2)
            .with_reals("base", eye.clone())
            .with_reals("e01", e01.clone());
        let mut data = DataEnv::new()
            .with_dim("D", 2)
            .with_reals("base", eye.clone())
            .with_reals("e01", e01.clone());
        if name.contains("mix") {
            bound = bound
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
            data = data
                .with_dim("K", 2)
                .with_reals("log_w", log_w.clone())
                .with_reals("mu", mix_mu.clone());
        } else {
            bound = bound.with_reals("mu", vec![0.0, 0.0]);
            data = data.with_reals("mu", vec![0.0, 0.0]);
        }
        if name.contains("_t") {
            bound = bound.with_reals("nu", vec![4.0]);
            data = data.with_reals("nu", vec![4.0]);
        }

        let post = ReducedPosterior::bind(plan, &bound).expect("bind dyn");
        let mut ev = post.evaluator();
        let mut g = [0.0; 3];

        // Valid point: `a = 1.0` -> `log(1.0) = 0.0` -> `M = I` -> exact finite parity!
        let q_valid = [0.2, -0.3, 1.0];
        let Outcome::Finite(c_lp) = ev.value_grad(&q_valid, &mut g) else {
            panic!("{name}: expected finite compiled logp at valid M=I");
        };
        let Outcome::Finite(r_lp) = ref_unconstrained_lp(&model, &post, &data, &q_valid) else {
            panic!("{name}: expected finite ref logp at valid M=I");
        };
        assert!(
            (c_lp - r_lp).abs() < 1e-10,
            "{name} valid parity mismatch: compiled={c_lp} ref={r_lp}"
        );

        // Runtime asymmetric: `a = exp(100.0)`? Use `a = 10.0` -> `log(10.0) = 2.302585` in upper triangle!
        let q_asym = [0.0, 0.0, 10.0];
        let c_asym = ev.value_grad(&q_asym, &mut g);
        let r_asym = ref_unconstrained_lp(&model, &post, &data, &q_asym);
        assert!(
            matches!(c_asym, Outcome::OutsideSupport),
            "{name} dynamic asym compiled must be OutsideSupport, got {c_asym:?}"
        );
        assert!(
            matches!(r_asym, Outcome::OutsideSupport),
            "{name} dynamic asym ref must be OutsideSupport, got {r_asym:?}"
        );

        // Runtime NaN in upper triangle: `a = -1.0` -> `log(-1.0) = NaN`!
        let q_nan = [0.0, 0.0, -1.0];
        let c_nan = ev.value_grad(&q_nan, &mut g);
        let r_nan = ref_unconstrained_lp(&model, &post, &data, &q_nan);
        assert!(
            !matches!(c_nan, Outcome::Finite(_)),
            "{name} dynamic NaN upper triangle compiled must not be finite, got {c_nan:?}"
        );
        assert!(
            !matches!(r_nan, Outcome::Finite(_)),
            "{name} dynamic NaN upper triangle ref must not be finite, got {r_nan:?}"
        );
    }

    // 3. Extreme finite dynamic upper-triangle (`[[1.0, 1e308], [0.0, 1.0]]`) MUST NOT overflow
    //    the tolerance to `+inf` in either `guard_symmetric_covariance` or `guard_lower_triangular_chol`.
    for (name, src) in [
        (
            "dyn_overflow_mv_norm",
            r"
model dyn_overflow_mv_norm[D](mu: real[D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    u ~ flat()
    M = base + u * e01
    potential(x, u) += mv_normal_lpdf(x, mu, M)
}
",
        ),
        (
            "dyn_overflow_mv_chol",
            r"
model dyn_overflow_mv_chol[D](mu: real[D], base: real[D, D], e01: real[D, D]) {
    x: real[D] ~ flat()
    u ~ flat()
    M = base + u * e01
    potential(x, u) += mv_normal_chol_lpdf(x, mu, M)
}
",
        ),
    ] {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        let bound = BoundData::new()
            .with_dim("D", 2)
            .with_reals("mu", vec![0.0, 0.0])
            .with_reals("base", eye.clone())
            .with_reals("e01", e01.clone());
        let data = DataEnv::new()
            .with_dim("D", 2)
            .with_reals("mu", vec![0.0, 0.0])
            .with_reals("base", eye.clone())
            .with_reals("e01", e01.clone());
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let mut ev = post.evaluator();
        let q_huge = [0.0, 0.0, 1e308];
        let mut g = [0.0; 3];
        let compiled_out = ev.value_grad(&q_huge, &mut g);
        let ref_out = ref_unconstrained_lp(&model, &post, &data, &q_huge);
        assert!(
            matches!(compiled_out, Outcome::OutsideSupport),
            "{name} compiled 1e308 upper triangle must be OutsideSupport, got {compiled_out:?}"
        );
        assert!(
            matches!(ref_out, Outcome::OutsideSupport),
            "{name} ref 1e308 upper triangle must be OutsideSupport, got {ref_out:?}"
        );
    }

    // 4. Valid dynamic symmetric covariance preserves exact analytic gradients against FD.
    let dyn_sym_src = r"
model dyn_sym_cov[D](mu: real[D], base: real[D, D], offdiag: real[D, D]) {
    x: real[D] ~ flat()
    rho: interval(-0.8, 0.8) ~ normal(0.0, 1.0)
    Sigma = base + rho * offdiag
    potential(x, rho) += mv_normal_lpdf(x, mu, Sigma)
}
";
    let bound = BoundData::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.1, -0.2])
        .with_reals("base", vec![1.2, 0.0, 0.0, 0.9])
        .with_reals("offdiag", vec![0.0, 1.0, 1.0, 0.0]);
    let data = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.1, -0.2])
        .with_reals("base", vec![1.2, 0.0, 0.0, 0.9])
        .with_reals("offdiag", vec![0.0, 1.0, 1.0, 0.0]);
    assert_parity_and_fd(
        dyn_sym_src,
        "dyn_sym_cov",
        &bound,
        &data,
        &[vec![0.4, -0.5, 0.3], vec![-0.2, 0.7, -0.5]],
        1e-10,
        1e-6,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn nonpositive_sigma_nu_diag_and_empty_dims_rejected_consistently() {
    let reg = ModuleRegistry::new();

    // 1. `normal_lpdf` with `sigma <= 0` -> `OutsideSupport` in BOTH evaluators.
    let bad_sd_src = r"
model bad_sd() {
    x ~ flat()
    sd ~ flat()
    potential(x, sd) += normal_lpdf(x, 0.0, sd)
}
";
    let model = compile_source(bad_sd_src, &reg, Some("bad_sd")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind");
    let mut ev = post.evaluator();
    for bad_sd in [0.0, -1.5] {
        let q = [0.2, bad_sd];
        let mut g = [0.0, 0.0];
        assert!(matches!(ev.value_grad(&q, &mut g), Outcome::OutsideSupport));
        assert!(matches!(
            ref_unconstrained_lp(&model, &post, &DataEnv::new(), &q),
            Outcome::OutsideSupport
        ));
    }

    // 2. `mv_student_t_lpdf` and `mv_student_t_mix_lpdf` with `nu <= 0` -> `OutsideSupport` in BOTH.
    let bad_nu_t_src = r"
model bad_nu_t[D](mu: real[D], Sigma: real[D, D]) {
    x: real[D] ~ flat()
    nu ~ flat()
    potential(x, nu) += mv_student_t_lpdf(x, nu, mu, Sigma)
}
";
    let eye = vec![1.0, 0.0, 0.0, 1.0];
    let bound_t = BoundData::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.0, 0.0])
        .with_reals("Sigma", eye.clone());
    let data_t = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.0, 0.0])
        .with_reals("Sigma", eye.clone());
    let model_t = compile_source(bad_nu_t_src, &reg, Some("bad_nu_t")).expect("compile");
    let post_t = ReducedPosterior::bind(
        compile_plan(&model_t, CompileOptions::default()).expect("plan"),
        &bound_t,
    )
    .expect("bind");
    let mut ev_t = post_t.evaluator();
    for bad_nu in [0.0, -3.0] {
        let q = [0.1, -0.2, bad_nu];
        let mut g = [0.0; 3];
        assert!(matches!(
            ev_t.value_grad(&q, &mut g),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ref_unconstrained_lp(&model_t, &post_t, &data_t, &q),
            Outcome::OutsideSupport
        ));
    }

    let bad_nu_mix_src = r"
model bad_nu_mix[D, K](log_w: real[K], mu: real[K, D], Sigma: real[D, D]) {
    x: real[D] ~ flat()
    nu ~ flat()
    potential(x, nu) += mv_student_t_mix_lpdf(x, log_w, nu, mu, Sigma)
}
";
    let bound_m = BoundData::new()
        .with_dim("D", 2)
        .with_dim("K", 2)
        .with_reals("log_w", vec![0.5_f64.ln(), 0.5_f64.ln()])
        .with_reals("mu", vec![0.0, 0.0, 1.0, -1.0])
        .with_reals("Sigma", eye.clone());
    let data_m = DataEnv::new()
        .with_dim("D", 2)
        .with_dim("K", 2)
        .with_reals("log_w", vec![0.5_f64.ln(), 0.5_f64.ln()])
        .with_reals("mu", vec![0.0, 0.0, 1.0, -1.0])
        .with_reals("Sigma", eye);
    let model_m = compile_source(bad_nu_mix_src, &reg, Some("bad_nu_mix")).expect("compile");
    let post_m = ReducedPosterior::bind(
        compile_plan(&model_m, CompileOptions::default()).expect("plan"),
        &bound_m,
    )
    .expect("bind");
    let mut ev_m = post_m.evaluator();
    for bad_nu in [0.0, -2.5] {
        let q = [0.1, -0.2, bad_nu];
        let mut g = [0.0; 3];
        assert!(matches!(
            ev_m.value_grad(&q, &mut g),
            Outcome::OutsideSupport
        ));
        assert!(matches!(
            ref_unconstrained_lp(&model_m, &post_m, &data_m, &q),
            Outcome::OutsideSupport
        ));
    }

    // 3. `mv_normal_chol_lpdf` with non-positive diagonal -> `OutsideSupport` in BOTH.
    let bad_diag_src = r"
model bad_chol_diag[D](mu: real[D], L: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_chol_lpdf(x, mu, L)
}
";
    let model_c = compile_source(bad_diag_src, &reg, Some("bad_chol_diag")).expect("compile");
    let bound_c = BoundData::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.0, 0.0])
        .with_reals("L", vec![-1.0, 0.0, 0.0, 1.0]);
    let data_c = DataEnv::new()
        .with_dim("D", 2)
        .with_reals("mu", vec![0.0, 0.0])
        .with_reals("L", vec![-1.0, 0.0, 0.0, 1.0]);
    let post_c = ReducedPosterior::bind(
        compile_plan(&model_c, CompileOptions::default()).expect("plan"),
        &bound_c,
    )
    .expect("bind");
    let mut ev_c = post_c.evaluator();
    let mut g = [0.0, 0.0];
    assert!(matches!(
        ev_c.value_grad(&[0.0, 0.0], &mut g),
        Outcome::OutsideSupport
    ));
    assert!(matches!(
        ref_unconstrained_lp(&model_c, &post_c, &data_c, &[0.0, 0.0]),
        Outcome::OutsideSupport
    ));

    // 4. Empty dims (`D == 0` / `K == 0`) rejected in BOTH `RefInterpreter` and `CompiledDensity`.
    {
        let empty_norm_src = r"
model empty_norm[D](y: real[D]) {
    s: positive ~ half_normal(1.0)
    potential(s) += normal_lpdf(y, 0.0, s)
}
";
        let empty_model =
            compile_source(empty_norm_src, &reg, Some("empty_norm")).expect("compile");
        let empty_plan = compile_plan(&empty_model, CompileOptions::default()).expect("plan");
        let empty_bound = BoundData::new().with_dim("D", 0).with_reals("y", vec![]);
        let empty_data = DataEnv::new().with_dim("D", 0).with_reals("y", vec![]);
        assert!(ReducedPosterior::bind(empty_plan, &empty_bound).is_err());
        assert!(matches!(
            RefInterpreter::new(&empty_model)
                .eval_log_density(&empty_data, &ParamEnv::new().with_reals("s", vec![1.0])),
            Outcome::Fault {
                kind: numenomics_model::FaultKind::DimensionMismatch,
                ..
            }
        ));
    }

    {
        let empty_mv_src = r"
model empty_mv[D](mu: real[D], Sigma: real[D, D]) {
    x: real[D] ~ flat()
    s: positive ~ half_normal(1.0)
    potential(x, s) += mv_normal_lpdf(x, mu, Sigma)
}
";
        let empty_model = compile_source(empty_mv_src, &reg, Some("empty_mv")).expect("compile");
        let empty_plan = compile_plan(&empty_model, CompileOptions::default()).expect("plan");
        let empty_bound = BoundData::new()
            .with_dim("D", 0)
            .with_reals("mu", vec![])
            .with_reals("Sigma", vec![]);
        let empty_data = DataEnv::new()
            .with_dim("D", 0)
            .with_reals("mu", vec![])
            .with_reals("Sigma", vec![]);
        assert!(ReducedPosterior::bind(empty_plan, &empty_bound).is_err());
        assert!(matches!(
            RefInterpreter::new(&empty_model).eval_log_density(
                &empty_data,
                &ParamEnv::new()
                    .with_reals("x", vec![])
                    .with_reals("s", vec![1.0])
            ),
            Outcome::Fault {
                kind: numenomics_model::FaultKind::DimensionMismatch,
                ..
            }
        ));
    }

    {
        let empty_mix_k_src = r"
model empty_mix_k[D, K](log_w: real[K], mu: real[K, D], Sigma: real[D, D]) {
    x: real[D] ~ flat()
    potential(x) += mv_normal_mix_lpdf(x, log_w, mu, Sigma)
}
";
        let empty_model =
            compile_source(empty_mix_k_src, &reg, Some("empty_mix_k")).expect("compile");
        let empty_plan = compile_plan(&empty_model, CompileOptions::default()).expect("plan");
        let empty_bound = BoundData::new()
            .with_dim("D", 2)
            .with_dim("K", 0)
            .with_reals("log_w", vec![])
            .with_reals("mu", vec![])
            .with_reals("Sigma", vec![1.0, 0.0, 0.0, 1.0]);
        let empty_data = DataEnv::new()
            .with_dim("D", 2)
            .with_dim("K", 0)
            .with_reals("log_w", vec![])
            .with_reals("mu", vec![])
            .with_reals("Sigma", vec![1.0, 0.0, 0.0, 1.0]);
        assert!(ReducedPosterior::bind(empty_plan, &empty_bound).is_err());
        assert!(matches!(
            RefInterpreter::new(&empty_model).eval_log_density(
                &empty_data,
                &ParamEnv::new().with_reals("x", vec![0.0, 0.0])
            ),
            Outcome::Fault {
                kind: numenomics_model::FaultKind::DimensionMismatch,
                ..
            }
        ));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn log_add_exp_parity_gradients_edge_cases_and_hmm_fusion() {
    // 1. Scalar/vector broadcasting + extreme values (1000.0, -1000.0) value & AD grad parity
    let src = r"
model lae_parity[N](c: real[N]) {
    x ~ normal(0, 1)
    y: real[N] ~ normal(0, 1)
    s = log_add_exp(x + 1000.0, 1000.0 - x)
    t = log_add_exp(x - 1000.0, -1000.0 - x)
    v = log_add_exp(y, c)
    w = log_add_exp(x, y)
    potential(x, y) += s + t + sum(v) + sum(w)
}
";
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("c", vec![-1000.0, 0.5, 1000.0]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("c", vec![-1000.0, 0.5, 1000.0]);
    assert_parity_and_fd(
        src,
        "lae_parity",
        &bound,
        &data,
        &[vec![0.0, 0.3, -0.7, 1.2], vec![-0.8, 2.5, -1.5, 0.1]],
        1e-12,
        1e-6,
    );
    // Extreme-value exact AD gradient parity at (1000, 1000) and (-1000, -1000)
    let extreme_src = r"
model lae_extreme {
    a ~ flat()
    b ~ flat()
    c ~ flat()
    d ~ flat()
    potential(a, b, c, d) += log_add_exp(a, b) + log_add_exp(c, d)
}
";
    assert_parity_and_fd(
        extreme_src,
        "lae_extreme",
        &BoundData::new(),
        &DataEnv::new(),
        &[
            vec![1000.0, 1000.0, -1000.0, -1000.0],
            vec![1000.0, 999.0, -1000.0, -1001.0],
        ],
        1e-12,
        1e-6,
    );

    // 2. Runtime edge cases in CompiledDensity (`BinOp::LogAddExp`):
    //    (-inf, x) -> finite x with exact gradient (1);
    //    (-inf, -inf), (+inf, +inf), (+inf, x), (NaN, x) -> cleanly rejected as non-finite.
    let reg = ModuleRegistry::new();
    let finite_big_u = BoundData::new().with_reals("u", vec![1000.0]);
    {
        let neg_inf_src = r"
model lae_neg_inf(u: real) {
    x ~ normal(0, 1)
    potential(x) += log_add_exp(-exp(u), x)
}
";
        let m = compile_source(neg_inf_src, &reg, Some("lae_neg_inf")).expect("compile");
        let post = ReducedPosterior::bind(
            compile_plan(&m, CompileOptions::default()).expect("plan"),
            &finite_big_u,
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [0.0];
        // u = 1000.0 => -exp(u) = -inf; log_add_exp(-inf, 1.25) = 1.25, grad_x = -x + 1.
        let Outcome::Finite(lp) = ev.value_grad(&[1.25], &mut g) else {
            panic!("expected finite lp for log_add_exp(-inf, 1.25)");
        };
        let expected_lp = -0.5 * 1.25_f64.powi(2) - 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.25;
        assert!(
            (lp - expected_lp).abs() < 1e-12,
            "lp={lp} exp={expected_lp}"
        );
        assert!(
            (g[0] - (-1.25 + 1.0)).abs() < 1e-12,
            "expected grad_x {}, got {}",
            -1.25 + 1.0,
            g[0]
        );
    }
    for (name, body) in [
        ("lae_both_neg_inf", "log_add_exp(-exp(u), -exp(u))"),
        ("lae_both_pos_inf", "log_add_exp(exp(u), exp(u))"),
        ("lae_pos_inf_x", "log_add_exp(exp(u), x)"),
        ("lae_nan_x", "log_add_exp(sqrt(-u), x)"),
    ] {
        let edge_src = format!(
            r"
model {name} {{
    x ~ normal(0, 1)
    u ~ flat()
    potential(x, u) += {body}
}}
"
        );
        let m = compile_source(&edge_src, &reg, Some(name)).expect("compile");
        let post = ReducedPosterior::bind(
            compile_plan(&m, CompileOptions::default()).expect("plan"),
            &BoundData::new(),
        )
        .expect("bind");
        let mut ev = post.evaluator();
        let mut g = [0.0, 0.0];
        let out = ev.value_grad(&[0.5, 1000.0], &mut g);
        assert!(
            !matches!(out, Outcome::Finite(_)),
            "expected non-finite rejection for {name}, got {out:?}"
        );
    }

    // 3. `.num` HMM using `log_add_exp` triggers `ProgramBuilder::fuse_hmm_pass` AND matches RefInterpreter
    let hmm_src = r"
fn lse3(a: real, b: real, c: real) -> real {
    log_add_exp(log_add_exp(a, b), c)
}

model hmm_lae[seq T = 8, seq K = 3](y: real[T]) {
    mu0 ~ normal(-1.0, 1.0)
    mu1 ~ normal(0.0, 1.0)
    mu2 ~ normal(1.0, 1.0)
    tr0 ~ normal(0.0, 1.0)
    tr1 ~ normal(0.0, 1.0)
    tr2 ~ normal(0.0, 1.0)
    tr3 ~ normal(0.0, 1.0)
    tr4 ~ normal(0.0, 1.0)
    tr5 ~ normal(0.0, 1.0)

    lse0 = lse3(0.0, tr0, tr1)
    la00 = 0.0 - lse0
    la01 = tr0 - lse0
    la02 = tr1 - lse0

    lse1 = lse3(tr2, 0.0, tr3)
    la10 = tr2 - lse1
    la11 = 0.0 - lse1
    la12 = tr3 - lse1

    lse2 = lse3(tr4, tr5, 0.0)
    la20 = tr4 - lse2
    la21 = tr5 - lse2
    la22 = 0.0 - lse2

    init_alpha = scan_all k in K init 0.0 with |_| {
        select(
            k == 0,
            normal_lpdf(y[0], mu0, 1.0),
            select(
                k == 1,
                normal_lpdf(y[0], mu1, 1.0),
                normal_lpdf(y[0], mu2, 1.0)
            )
        )
    }

    final_alpha = scan t in T init init_alpha with |prev| {
        select(
            t == 0,
            prev,
            scan_all j in K init 0.0 with |_| {
                select(
                    j == 0,
                    normal_lpdf(y[t], mu0, 1.0)
                        + lse3(prev[0] + la00, prev[1] + la10, prev[2] + la20),
                    select(
                        j == 1,
                        normal_lpdf(y[t], mu1, 1.0)
                            + lse3(prev[0] + la01, prev[1] + la11, prev[2] + la21),
                        normal_lpdf(y[t], mu2, 1.0)
                            + lse3(prev[0] + la02, prev[1] + la12, prev[2] + la22)
                    )
                )
            }
        )
    }
    potential(mu0, mu1, mu2, tr0, tr1, tr2, tr3, tr4, tr5) += log_sum_exp(final_alpha)
}
";
    let y_hmm = vec![-1.2, -0.8, 0.1, 0.4, 1.3, 0.9, -0.5, 0.2];
    let hmm_bound = BoundData::new().with_reals("y", y_hmm.clone());
    let hmm_data = DataEnv::new().with_reals("y", y_hmm);
    let hmm_model = compile_source(hmm_src, &reg, Some("hmm_lae")).expect("compile hmm");
    let hmm_plan = compile_plan(&hmm_model, CompileOptions::default()).expect("plan hmm");
    let hmm_post = ReducedPosterior::bind(hmm_plan, &hmm_bound).expect("bind hmm");
    assert!(
        format!("{hmm_post:?}").contains("Hmm("),
        "expected ProgramBuilder::fuse_hmm_pass to fuse log_add_exp HMM into ArrayMap::Hmm"
    );
    assert_parity_and_fd(
        hmm_src,
        "hmm_lae",
        &hmm_bound,
        &hmm_data,
        &[
            vec![-0.9, 0.1, 1.1, 0.2, -0.3, 0.4, -0.1, -0.2, 0.5],
            vec![-1.3, -0.2, 0.8, -0.5, 0.6, -0.2, 0.3, 0.7, -0.4],
        ],
        1e-12,
        1e-6,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn ode_rk45_lotka_volterra_optional_tolerances_parity_and_validation() {
    let reg = ModuleRegistry::new();
    let lv_body = |call: &str| {
        format!(
            r"
model lv_tol[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {{
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    potential(theta) += normal_lpdf(theta[0], 1, 0.5)
        + normal_lpdf(theta[2], 1, 0.5)
        + normal_lpdf(theta[1], 0.05, 0.05)
        + normal_lpdf(theta[3], 0.05, 0.05)
    z = {call}
    plate k in S {{
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {{
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }}
    }}
}}
"
        )
    };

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
    let q = vec![-0.5, -3.5, -0.2, -3.6, 3.4, 1.4, -1.2, -1.1];

    // 1. 4-arg and 7-arg tight-tolerance forms match RefInterpreter to < 1e-12 in value,
    //    match each other's analytic gradients to < 1e-12, and match central FD gradients!
    let src4 = lv_body("ode_rk45_lotka_volterra(z_init, 0.0, ts, theta)");
    let src7_tight =
        lv_body("ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-12, 1e-13, 200000)");
    let src7_stan = lv_body("ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3, 500)");

    let m4 = compile_source(&src4, &reg, Some("lv_tol")).expect("compile 4-arg");
    let p4 = ReducedPosterior::bind(
        compile_plan(&m4, CompileOptions::default()).expect("plan 4"),
        &bound,
    )
    .expect("bind 4");

    let m7t = compile_source(&src7_tight, &reg, Some("lv_tol")).expect("compile 7-arg tight");
    let p7t = ReducedPosterior::bind(
        compile_plan(&m7t, CompileOptions::default()).expect("plan 7t"),
        &bound,
    )
    .expect("bind 7t");

    let mut g4 = vec![0.0; q.len()];
    let mut grad_tight = vec![0.0; q.len()];
    let Outcome::Finite(lp4) = p4.evaluator().value_grad(&q, &mut g4) else {
        panic!("4-arg finite");
    };
    let Outcome::Finite(lp_tight) = p7t.evaluator().value_grad(&q, &mut grad_tight) else {
        panic!("7-arg tight finite");
    };
    let Outcome::Finite(ref4) = ref_unconstrained_lp(&m4, &p4, &data, &q) else {
        panic!("4-arg ref finite");
    };
    let Outcome::Finite(ref_tight) = ref_unconstrained_lp(&m7t, &p7t, &data, &q) else {
        panic!("7-arg tight ref finite");
    };
    // Compare against RefInterpreter: value parity < 1e-12 at tight tolerances (1e-12 / 1e-13)
    // and 4-arg vs RefInterpreter value parity < 1e-9 (default 1e-10 / 1e-12).
    assert!(
        (lp_tight - ref_tight).abs() < 1e-12,
        "7-arg tight lp={lp_tight:.15} ref={ref_tight:.15}"
    );
    assert!(
        (lp4 - ref4).abs() < 1e-9,
        "4-arg lp={lp4:.15} ref={ref4:.15}"
    );
    // Exact gradient parity: 4-arg vs 7-arg with identical (1e-10, 1e-12, 100000) match bit-for-bit!
    let src7_default =
        lv_body("ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-10, 1e-12, 100000)");
    let m7d = compile_source(&src7_default, &reg, Some("lv_tol")).expect("compile 7-arg def");
    let p7d = ReducedPosterior::bind(
        compile_plan(&m7d, CompileOptions::default()).expect("plan 7d"),
        &bound,
    )
    .expect("bind 7d");
    let mut grad_default = vec![0.0; q.len()];
    let Outcome::Finite(lp_default) = p7d.evaluator().value_grad(&q, &mut grad_default) else {
        panic!("7-arg def finite");
    };
    assert_eq!(lp4, lp_default);
    assert_eq!(g4, grad_default);

    // Independent RefInterpreter finite-difference gradient check against 7-arg tight analytic grad
    let h = 1e-6;
    let mut qp = q.clone();
    for i in 0..q.len() {
        qp[i] = q[i] + h;
        let Outcome::Finite(plus) = ref_unconstrained_lp(&m7t, &p7t, &data, &qp) else {
            panic!("ref plus");
        };
        qp[i] = q[i] - h;
        let Outcome::Finite(minus) = ref_unconstrained_lp(&m7t, &p7t, &data, &qp) else {
            panic!("ref minus");
        };
        qp[i] = q[i];
        let fd = (plus - minus) / (2.0 * h);
        assert!(
            (grad_tight[i] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
            "coord {i}: analytic={:.12} ref_fd={fd:.12}",
            grad_tight[i]
        );
    }

    // 2. 7-arg Stan tolerances (1e-5, 1e-3, 500) compile and pass internal FD gradient parity
    let m7s = compile_source(&src7_stan, &reg, Some("lv_tol")).expect("compile 7-arg stan");
    let p7s = ReducedPosterior::bind(
        compile_plan(&m7s, CompileOptions::default()).expect("plan 7s"),
        &bound,
    )
    .expect("bind 7s");
    let mut grad_stan = vec![0.0; q.len()];
    let Outcome::Finite(lp_stan) = p7s.evaluator().value_grad(&q, &mut grad_stan) else {
        panic!("7-arg stan finite");
    };
    let fd_stan = fd_grad(&p7s, &q, 1e-6);
    for (i, (&ga, &gf)) in grad_stan.iter().zip(&fd_stan).enumerate() {
        assert!(
            (ga - gf).abs() < 1e-4 * (1.0 + gf.abs()),
            "stan tol coord {i}: analytic={ga:.10} fd={gf:.10}"
        );
    }
    assert!(
        (lp_stan - lp4).abs() < 1e-2,
        "stan tol vs tight: {lp_stan} vs {lp4}"
    );

    // 3. Invalid tolerances cleanly rejected at compile time (Pass 0 / syntax)
    for bad_call in [
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 0.0, 1e-3, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, -1e-5, 1e-3, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 0.0, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, -1e-3, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3, 0)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3, -5)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3, 1.5)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, theta[0], 1e-3, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, theta[1], 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3, theta[0])",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, ts, 1e-3, 500)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5)",
        "ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, 1e-5, 1e-3)",
    ] {
        let bad_src = lv_body(bad_call);
        assert!(
            compile_source(&bad_src, &reg, Some("lv_tol")).is_err(),
            "expected compile_source rejection for `{bad_call}`"
        );
    }

    // 4. Data-staged tolerances pass Pass 0, work when valid, and fail cleanly when invalid
    let data_tol_src = r"
model lv_data_tol[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S],
    rtol: real,
    atol: real,
    max_steps: int
) {
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    z = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta, rtol, atol, max_steps)
    plate k in S {
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }
    }
}
";
    let m_dt = compile_source(data_tol_src, &reg, Some("lv_data_tol")).expect("compile data tol");
    let plan_dt = compile_plan(&m_dt, CompileOptions::default()).expect("plan data tol");
    let bad_bound = bound
        .clone()
        .with_reals("rtol", vec![-1e-5])
        .with_reals("atol", vec![1e-3])
        .with_ints("max_steps", vec![500]);
    assert!(
        ReducedPosterior::bind(plan_dt.clone(), &bad_bound).is_err(),
        "expected bind error for negative data rtol"
    );
    let good_bound = bound
        .with_reals("rtol", vec![1e-5])
        .with_reals("atol", vec![1e-3])
        .with_ints("max_steps", vec![500]);
    let p_dt = ReducedPosterior::bind(plan_dt, &good_bound).expect("bind valid data tol");
    let mut g_dt = vec![0.0; q.len()];
    assert!(matches!(
        p_dt.evaluator().value_grad(&q, &mut g_dt),
        Outcome::Finite(_)
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn ode_rk45_lotka_volterra_n20_lynx_hare_exact_ref_compiled_parity_and_step_budget() {
    let reg = ModuleRegistry::new();
    let lv_n20 = |tol_args: &str| {
        format!(
            r"
model lotka_volterra[N, seq S = 2, seq P = 4](
    ts: real[N],
    y_init: positive[S],
    y: positive[N, S]
) {{
    theta: positive[P] ~ flat()
    z_init: positive[S] ~ log_normal(log(10), 1)
    sigma: positive[S] ~ log_normal(-1, 1)
    potential(theta) += normal_lpdf(theta[0], 1, 0.5)
        + normal_lpdf(theta[2], 1, 0.5)
        + normal_lpdf(theta[1], 0.05, 0.05)
        + normal_lpdf(theta[3], 0.05, 0.05)
    z = ode_rk45_lotka_volterra(z_init, 0.0, ts, theta{tol_args})
    plate k in S {{
        observe y_init[k] ~ log_normal(log(z_init[k]), sigma[k])
        plate n in N {{
            observe y[n, k] ~ log_normal(log(z[n, k]), sigma[k])
        }}
    }}
}}
"
        )
    };

    // Exact N = 20 Hudson's Bay lynx/hare dataset
    let ts: Vec<f64> = (1..=20).map(f64::from).collect();
    let y_init = vec![30.0, 4.0];
    let y = vec![
        47.2, 6.1, 70.2, 9.8, 77.4, 35.2, 36.3, 59.4, 20.6, 41.7, 18.1, 19.0, 21.4, 13.0, 22.0,
        8.3, 25.4, 9.1, 27.1, 7.4, 40.3, 8.0, 57.0, 12.3, 76.6, 19.5, 52.3, 45.7, 19.5, 51.1, 11.2,
        29.7, 7.6, 15.8, 14.6, 9.7, 16.2, 10.1, 24.7, 8.6,
    ];
    let bound = BoundData::new()
        .with_dim("N", 20)
        .with_reals("ts", ts.clone())
        .with_reals("y_init", y_init.clone())
        .with_reals("y", y.clone());
    let data = DataEnv::new()
        .with_dim("N", 20)
        .with_reals("ts", ts)
        .with_reals("y_init", y_init)
        .with_reals("y", y);

    // 1. Real N = 20 lynx/hare RefInterpreter vs CompiledDensity parity at (1e-5, 1e-3, 500)
    //    must agree to < 1e-12 across diverse draws!
    let src_stan = lv_n20(", 1e-5, 1e-3, 500");
    let m_stan = compile_source(&src_stan, &reg, Some("lotka_volterra")).expect("compile n20");
    let p_stan = ReducedPosterior::bind(
        compile_plan(&m_stan, CompileOptions::default()).expect("plan n20"),
        &bound,
    )
    .expect("bind n20");

    let draws = [
        vec![-0.60, -3.60, -0.20, -3.65, 3.50, 1.75, -1.40, -1.40],
        vec![-0.45, -3.35, -0.35, -3.85, 3.65, 1.80, -1.20, -1.25],
        vec![-0.75, -3.85, -0.05, -3.50, 3.40, 1.60, -1.55, -1.35],
        vec![-0.50, -3.50, -0.25, -3.70, 3.45, 1.70, -1.30, -1.50],
        vec![-0.20, -3.10, -0.50, -4.00, 3.70, 1.90, -1.10, -1.10],
        vec![-0.90, -4.00, 0.10, -3.30, 3.20, 1.50, -1.60, -1.60],
    ];
    let mut ev = p_stan.evaluator();
    let mut max_abs_diff = 0.0_f64;
    for q in &draws {
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(compiled_lp) = ev.value_grad(q, &mut grad) else {
            panic!("expected finite compiled_lp at q={q:?}");
        };
        let Outcome::Finite(ref_lp) = ref_unconstrained_lp(&m_stan, &p_stan, &data, q) else {
            panic!("expected finite ref_lp at q={q:?}");
        };
        let diff = (compiled_lp - ref_lp).abs();
        max_abs_diff = max_abs_diff.max(diff);
        assert!(
            diff < 1e-12,
            "N=20 LV (1e-5,1e-3,500) parity mismatch at q={q:?}: compiled={compiled_lp:.15}, ref={ref_lp:.15}, diff={diff:.3e}"
        );
    }
    assert!(max_abs_diff < 1e-12, "max_abs_diff={max_abs_diff:.3e}");

    // 2. Small max_steps (50 and 20): RefInterpreter and CompiledDensity agree on BOTH
    //    finite acceptance (with < 1e-12 log-density parity) AND BudgetExceeded rejection.
    let probe_draws = [
        // Smooth posterior-like draws (succeed even at max_steps = 50 and 20)
        vec![-0.60, -3.60, -0.20, -3.65, 3.50, 1.75, -1.40, -1.40],
        vec![-0.75, -3.85, -0.05, -3.50, 3.40, 1.60, -1.55, -1.35],
        vec![-0.50, -3.50, -0.25, -3.70, 3.45, 1.70, -1.30, -1.50],
        // High-rate oscillatory draws (hit per-interval max_steps budget in both solvers)
        vec![2.20, -2.00, 2.20, -2.00, 3.80, 2.50, -1.20, -1.20],
        vec![3.50, -1.00, 3.50, -1.00, 3.50, 2.00, -1.20, -1.20],
        vec![4.00, -0.50, 4.00, -0.50, 3.50, 2.00, -1.20, -1.20],
    ];

    for max_steps in [50_usize, 20_usize] {
        let src = lv_n20(&format!(", 1e-5, 1e-3, {max_steps}"));
        let model = compile_source(&src, &reg, Some("lotka_volterra")).expect("compile small ms");
        let post = ReducedPosterior::bind(
            compile_plan(&model, CompileOptions::default()).expect("plan small ms"),
            &bound,
        )
        .expect("bind small ms");
        let mut ev_ms = post.evaluator();
        let mut accepted = 0usize;
        let mut rejected = 0usize;
        for q in &probe_draws {
            let mut grad = vec![0.0; q.len()];
            let c_out = ev_ms.value_grad(q, &mut grad);
            let r_out = ref_unconstrained_lp(&model, &post, &data, q);
            match (c_out, r_out) {
                (Outcome::Finite(clp), Outcome::Finite(rlp)) => {
                    accepted += 1;
                    assert!(
                        (clp - rlp).abs() < 1e-12,
                        "max_steps={max_steps} q={q:?}: compiled={clp:.15} ref={rlp:.15}"
                    );
                }
                (
                    Outcome::OutsideSupport | Outcome::Fault { .. },
                    Outcome::Fault {
                        kind: numenomics_model::FaultKind::BudgetExceeded,
                        ..
                    },
                ) => {
                    rejected += 1;
                }
                (other_c, other_r) => {
                    panic!(
                        "max_steps={max_steps} q={q:?}: lockstep mismatch compiled={other_c:?} vs ref={other_r:?}"
                    );
                }
            }
        }
        assert!(
            accepted >= 1 && rejected >= 1,
            "max_steps={max_steps}: expected both accepted ({accepted}) and BudgetExceeded rejected ({rejected}) draws"
        );
    }

    // 3. Repeated output times `ts = [1.0, 2.0, 2.0]` must succeed with exact ref-vs-compiled
    //    agreement, while `ts[0] <= t0` must be rejected by BOTH compiled lowering and RefInterpreter.
    let src_rep = lv_n20(", 1e-5, 1e-3, 500");
    let m_rep = compile_source(&src_rep, &reg, Some("lotka_volterra")).expect("compile rep");
    let ts_rep = vec![1.0, 2.0, 2.0];
    let y_rep = vec![47.2, 6.1, 70.2, 9.8, 71.0, 10.1];
    let bound_rep = BoundData::new()
        .with_dim("N", 3)
        .with_reals("ts", ts_rep.clone())
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", y_rep.clone());
    let data_rep = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("ts", ts_rep)
        .with_reals("y_init", vec![30.0, 4.0])
        .with_reals("y", y_rep.clone());
    let p_rep = ReducedPosterior::bind(
        compile_plan(&m_rep, CompileOptions::default()).expect("plan rep"),
        &bound_rep,
    )
    .expect("bind rep");
    let mut ev_rep = p_rep.evaluator();
    let q_rep = vec![-0.60, -3.60, -0.20, -3.65, 3.50, 1.75, -1.40, -1.40];
    let mut grad_rep = vec![0.0; q_rep.len()];
    let Outcome::Finite(c_rep) = ev_rep.value_grad(&q_rep, &mut grad_rep) else {
        panic!("expected finite compiled lp for ts=[1.0, 2.0, 2.0]");
    };
    let Outcome::Finite(r_rep) = ref_unconstrained_lp(&m_rep, &p_rep, &data_rep, &q_rep) else {
        panic!("expected finite ref lp for ts=[1.0, 2.0, 2.0]");
    };
    assert!(
        (c_rep - r_rep).abs() < 1e-12,
        "ts=[1.0, 2.0, 2.0] ref-vs-compiled mismatch: compiled={c_rep:.15}, ref={r_rep:.15}"
    );

    for bad_ts in [vec![0.0, 1.0, 2.0], vec![-0.5, 1.0, 2.0]] {
        let bound_bad = BoundData::new()
            .with_dim("N", 3)
            .with_reals("ts", bad_ts.clone())
            .with_reals("y_init", vec![30.0, 4.0])
            .with_reals("y", y_rep.clone());
        assert!(
            ReducedPosterior::bind(
                compile_plan(&m_rep, CompileOptions::default()).expect("plan bad"),
                &bound_bad,
            )
            .is_err(),
            "compiled lowering must reject ts={bad_ts:?} with t0=0.0"
        );
        let data_bad = DataEnv::new()
            .with_dim("N", 3)
            .with_reals("ts", bad_ts.clone())
            .with_reals("y_init", vec![30.0, 4.0])
            .with_reals("y", y_rep.clone());
        assert!(
            matches!(
                ref_unconstrained_lp(&m_rep, &p_rep, &data_bad, &q_rep),
                Outcome::Fault {
                    kind: numenomics_model::FaultKind::DomainError,
                    ..
                }
            ),
            "RefInterpreter must reject ts={bad_ts:?} with t0=0.0 as DomainError"
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass0_rejects_transposed_dims_and_bool_numeric_mapops_and_preserves_subseq_parity() {
    let reg = ModuleRegistry::new();

    // P1-1 counterexample 1: `normal_lpdf(log_add_exp(u + x, v), v, 1)` with u[A,B] and v[B,A].
    let transpose_lae_src = r"
model transpose_lae[A, B](u: real[A, B], v: real[B, A]) {
    x ~ normal(0, 1)
    potential(x) += normal_lpdf(log_add_exp(u + x, v), v, 1)
}
";
    let err = compile_source(transpose_lae_src, &reg, Some("transpose_lae"))
        .expect_err("transposed log_add_exp(u + x, v) must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("DimMismatch") && err.contains("transposed"),
        "expected DimMismatch/transposed diagnostic, got: {err}"
    );

    // P1-1 counterexample 2: `u + v` with u[A,B] and v[B,A].
    let transpose_add_src = r"
model transpose_add[A, B](u: real[A, B], v: real[B, A]) {
    x ~ normal(0, 1)
    potential(x) += sum(u + v) + x
}
";
    let err = compile_source(transpose_add_src, &reg, Some("transpose_add"))
        .expect_err("transposed u + v must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("DimMismatch") && err.contains("transposed"),
        "expected DimMismatch/transposed diagnostic, got: {err}"
    );

    // P1-1 counterexample 3: out-of-order subset [B, A] vs [A, B, C].
    let transpose_sub_src = r"
model transpose_sub[A, B, C](u: real[B, A], w: real[A, B, C]) {
    x ~ normal(0, 1)
    potential(x) += sum(u + w) + x
}
";
    let err = compile_source(transpose_sub_src, &reg, Some("transpose_sub"))
        .expect_err("out-of-order subset [B, A] + [A, B, C] must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("DimMismatch") && err.contains("transposed"),
        "expected DimMismatch/transposed diagnostic, got: {err}"
    );

    // P1-1 positive parity: order-preserving subset broadcasts (including shorter-operand-first
    // `[B]` + `[A, B]` passed into `normal_lpdf(..., b, 1.0)`) must match RefInterpreter & FD!
    let subseq_src = r"
model subseq_broadcast[A, B](a: real[A], b: real[B], m: real[A, B]) {
    x ~ normal(0, 1)
    p: unit ~ beta(2, 2)
    z1 = log_add_exp(b + x, m)
    z2 = log_add_exp(m + x, a)
    z3 = log_mix(p, b, m + x)
    potential(x, p) += normal_lpdf(z1, m, 1.0) + normal_lpdf(z2, m, 1.0) + sum(z3)
}
";
    let a_vals = vec![0.3, -0.4];
    let b_vals = vec![0.2, 1.1, -0.7];
    let m_vals = vec![0.5, -0.2, 0.9, -1.1, 0.4, 0.6];
    let bound = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("a", a_vals.clone())
        .with_reals("b", b_vals.clone())
        .with_reals("m", m_vals.clone());
    let data = DataEnv::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("a", a_vals)
        .with_reals("b", b_vals)
        .with_reals("m", m_vals);
    assert_parity_and_fd(
        subseq_src,
        "subseq_broadcast",
        &bound,
        &data,
        &[vec![0.25, 0.1], vec![-0.8, -0.6]],
        1e-12,
        1e-6,
    );

    // P1-2 counterexample: `log_add_exp(1 < 2, x)` and `(1 < 2) + x` rejected cleanly by Pass 0.
    for (name, expr) in [
        ("bool_lae", "log_add_exp(1 < 2, x)"),
        ("bool_add", "(1 < 2) + x"),
        ("bool_exp", "exp(1 < 2) + x"),
    ] {
        let src = format!(
            r"
model {name} {{
    x ~ normal(0, 1)
    potential(x) += {expr}
}}
"
        );
        let err = compile_source(&src, &reg, Some(name))
            .expect_err("Bool operand in numeric MapOp must be rejected by Pass 0")
            .to_string();
        assert!(
            err.contains("TypeMismatch"),
            "{name}: expected TypeMismatch diagnostic, got: {err}"
        );
    }

    // P1-2 positive: `select(1 < 2, 1.0, 0.0)` and logical ops (`&&`, `||`, `!`) continue to work
    // and match RefInterpreter.
    let valid_bool_src = r"
model valid_bool_bridge {
    x ~ normal(0, 1)
    s = select((1 < 2) && !(3 < 2), 1.0, 0.0)
    t = select((1 < 2) || (3 < 2), x, -x)
    potential(x) += log_add_exp(s, t)
}
";
    assert_parity_and_fd(
        valid_bool_src,
        "valid_bool_bridge",
        &BoundData::new(),
        &DataEnv::new(),
        &[vec![0.35], vec![-1.2]],
        1e-12,
        1e-6,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_283_p1_select_broadcast_det_annotations_and_repeated_axis_log_mix() {
    let reg = ModuleRegistry::new();

    // P1-1a: `select(cond[B], u[A,B], v[A])` with A=2, B=3, cond=[true, false, false]
    // broadcasts all 3 operands to [A, B] without panicking in RefInterpreter or failing in lowering.
    let select_3way_src = r"
model select_3way[A, B](cond: bool[B], u: real[A, B], v: real[A]) {
    x ~ normal(0, 1)
    s = select(cond, u + x, v - x)
    potential(x) += normal_lpdf(s, u, 1.0)
}
";
    let u_vals = vec![0.2, -0.4, 0.7, 1.1, -0.3, 0.5];
    let v_vals = vec![0.6, -0.8];
    let bound_3way = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_ints("cond", vec![1, 0, 0])
        .with_reals("u", u_vals.clone())
        .with_reals("v", v_vals.clone());
    let data_3way = DataEnv::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_bools("cond", &[true, false, false])
        .with_reals("u", u_vals.clone())
        .with_reals("v", v_vals);
    assert_parity_and_fd(
        select_3way_src,
        "select_3way",
        &bound_3way,
        &data_3way,
        &[vec![0.25], vec![-0.75]],
        1e-12,
        1e-6,
    );

    // P1-1b: scalar condition `select(2 < 1, u[A,B], x)` must broadcast selected scalar `x`
    // to `[A, B]` (A=2, B=3 => 6 elements, so normal_lpdf(..., 0, 1) + prior at x=0.25 has grad -1.75).
    let scalar_cond_bcast_src = r"
model scalar_cond_bcast[A, B](u: real[A, B]) {
    x ~ normal(0, 1)
    potential(x) += normal_lpdf(select(2 < 1, u, x), 0, 1)
}
";
    let bound_sc = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("u", u_vals.clone());
    let data_sc = DataEnv::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("u", u_vals.clone());
    assert_parity_and_fd(
        scalar_cond_bcast_src,
        "scalar_cond_bcast",
        &bound_sc,
        &data_sc,
        &[vec![0.25], vec![-0.5]],
        1e-12,
        1e-6,
    );
    let sc_model =
        compile_source(scalar_cond_bcast_src, &reg, Some("scalar_cond_bcast")).expect("compile");
    let sc_post = ReducedPosterior::bind(
        compile_plan(&sc_model, CompileOptions::default()).expect("plan"),
        &bound_sc,
    )
    .expect("bind");
    let mut sc_ev = sc_post.evaluator();
    let mut sc_grad = [0.0];
    let Outcome::Finite(_) = sc_ev.value_grad(&[0.25], &mut sc_grad) else {
        panic!("expected finite lp for scalar_cond_bcast");
    };
    assert!(
        (sc_grad[0] - (-1.75)).abs() < 1e-12,
        "expected grad -1.75 (6 broadcast copies + prior), got {}",
        sc_grad[0]
    );

    // Dynamic scalar condition broadcasting scalar branch to [A, B]:
    let dyn_scalar_cond_src = r"
model dyn_scalar_cond[A, B](u: real[A, B]) {
    x ~ normal(0, 1)
    potential(x) += normal_lpdf(select(x > 0, u, x), 0, 1)
}
";
    assert_parity_and_fd(
        dyn_scalar_cond_src,
        "dyn_scalar_cond",
        &bound_sc,
        &data_sc,
        &[vec![-0.25], vec![0.4]],
        1e-12,
        1e-6,
    );

    // P1-2a: Explicit deterministic dtype annotation `z: real = 1 < 2` must be rejected by Pass 0.
    let det_bool_to_real_src = r"
model det_bool_to_real {
    x ~ normal(0, 1)
    z: real = 1 < 2
    potential(x) += log_add_exp(z, x)
}
";
    let err = compile_source(det_bool_to_real_src, &reg, Some("det_bool_to_real"))
        .expect_err("z: real = 1 < 2 must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("TypeMismatch"),
        "expected TypeMismatch for z: real = 1 < 2, got: {err}"
    );

    let det_real_to_bool_src = r"
model det_real_to_bool {
    x ~ normal(0, 1)
    b: bool = x
    potential(x) += select(b, x, -x)
}
";
    let err = compile_source(det_real_to_bool_src, &reg, Some("det_real_to_bool"))
        .expect_err("b: bool = x must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("TypeMismatch"),
        "expected TypeMismatch for b: bool = x, got: {err}"
    );

    // P1-2b: Explicit deterministic transposed annotation `z: real[B, A] = u` (u: real[A, B])
    // must be rejected by Pass 0.
    let det_transpose_src = r"
model det_transpose[A, B](u: real[A, B]) {
    x ~ normal(0, 1)
    z: real[B, A] = u
    potential(x) += sum(z) + x
}
";
    let err = compile_source(det_transpose_src, &reg, Some("det_transpose"))
        .expect_err("z: real[B, A] = u must be rejected by Pass 0")
        .to_string();
    assert!(
        err.contains("DimMismatch") && err.contains("transposed"),
        "expected DimMismatch/transposed for z: real[B, A] = u, got: {err}"
    );

    // P1-3: Repeated-axis `log_mix` with `m[A, A] = [0, 2, 3, 1]` at x=0.25 must match exactly
    // between RefInterpreter and CompiledDensity (never aliasing both A axes to axis 0).
    let repeated_log_mix_src = r"
model repeated_log_mix[A](m: real[A, A]) {
    x ~ normal(0, 1)
    potential(x) += sum(log_mix(0.5, m + x, 0.0))
}
";
    let m_vals = vec![0.0, 2.0, 3.0, 1.0];
    let bound_m = BoundData::new()
        .with_dim("A", 2)
        .with_reals("m", m_vals.clone());
    let data_m = DataEnv::new().with_dim("A", 2).with_reals("m", m_vals);
    assert_parity_and_fd(
        repeated_log_mix_src,
        "repeated_log_mix",
        &bound_m,
        &data_m,
        &[vec![0.25], vec![-0.6]],
        1e-12,
        1e-6,
    );

    // P1-4 (Astra follow-up): Dynamic scalar `select` with non-scalar output MUST short-circuit
    // the untaken branch so intermediate ops (`log(-x * u)` or `u / (x - 0.25)`) never execute
    // unconditionally in the parent program.
    let u_seq = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let bound_u = BoundData::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("u", u_seq.clone());
    let data_u = DataEnv::new()
        .with_dim("A", 2)
        .with_dim("B", 3)
        .with_reals("u", u_seq);

    let short_circuit_log_src = r"
model short_circuit_log[A, B](u: real[A, B]) {
    x ~ normal(0, 1)
    potential(x) += normal_lpdf(
        select(x > 0, x, log_add_exp(log(-x * u), 0.0)), 0, 1)
}
";
    assert_parity_and_fd(
        short_circuit_log_src,
        "short_circuit_log",
        &bound_u,
        &data_u,
        &[vec![0.25], vec![-0.25]],
        1e-12,
        1e-6,
    );
    let log_model =
        compile_source(short_circuit_log_src, &reg, Some("short_circuit_log")).expect("compile");
    let log_post = ReducedPosterior::bind(
        compile_plan(&log_model, CompileOptions::default()).expect("plan"),
        &bound_u,
    )
    .expect("bind");
    let mut log_ev = log_post.evaluator();
    let mut log_grad = [0.0];
    let Outcome::Finite(log_lp) = log_ev.value_grad(&[0.25], &mut log_grad) else {
        panic!("expected finite lp at x=0.25 when untaken branch has log(-x * u)");
    };
    let expected_lp = 7.0 * (-0.5 * 0.25_f64.powi(2) - 0.5 * (2.0 * std::f64::consts::PI).ln());
    assert!(
        (log_lp - expected_lp).abs() < 1e-12,
        "log_lp={log_lp} expected={expected_lp}"
    );
    assert!(
        (log_grad[0] - (-1.75)).abs() < 1e-12,
        "expected grad -1.75, got {}",
        log_grad[0]
    );

    let short_circuit_div_src = r"
model short_circuit_div[A, B](u: real[A, B]) {
    x ~ normal(0, 1)
    potential(x) += normal_lpdf(
        select(x > 0, x, u / (x - 0.25)), 0, 1)
}
";
    assert_parity_and_fd(
        short_circuit_div_src,
        "short_circuit_div",
        &bound_u,
        &data_u,
        &[vec![0.25], vec![-0.5]],
        1e-12,
        1e-6,
    );
    let div_model =
        compile_source(short_circuit_div_src, &reg, Some("short_circuit_div")).expect("compile");
    let div_post = ReducedPosterior::bind(
        compile_plan(&div_model, CompileOptions::default()).expect("plan"),
        &bound_u,
    )
    .expect("bind");
    let mut div_ev = div_post.evaluator();
    let mut div_grad = [0.0];
    let Outcome::Finite(div_lp) = div_ev.value_grad(&[0.25], &mut div_grad) else {
        panic!("expected finite lp at x=0.25 when untaken branch has u / (x - 0.25)");
    };
    assert!(
        (div_lp - expected_lp).abs() < 1e-12,
        "div_lp={div_lp} expected={expected_lp}"
    );
    assert!(
        (div_grad[0] - (-1.75)).abs() < 1e-12,
        "expected grad -1.75, got {}",
        div_grad[0]
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_283_select_capture_avoids_exponential_dag_and_quadratic_plate_blowup() {
    use std::fmt::Write as _;
    use std::time::Instant;

    let reg = ModuleRegistry::new();

    // 1. 30-step shared deterministic DAG (`d_i = log_add_exp(d_{i-1}, d_{i-1})`) feeding a
    //    dynamic `select`: must bind cleanly in O(depth) time (not 2^30 exponential!).
    let mut dag_src = String::from("model dag_select_30 {\n    x ~ normal(0, 1)\n    d0 = x\n");
    for i in 1..=30 {
        let prev = i - 1;
        let _ = writeln!(dag_src, "    d{i} = log_add_exp(d{prev}, d{prev})");
    }
    dag_src.push_str("    potential(x) += select(x > 0, d30, -d30)\n}\n");

    let t0 = Instant::now();
    let dag_model = compile_source(&dag_src, &reg, Some("dag_select_30")).expect("compile dag");
    let dag_plan = compile_plan(&dag_model, CompileOptions::default()).expect("plan dag");
    let dag_post = ReducedPosterior::bind(dag_plan, &BoundData::new()).expect("bind dag");
    let bind_elapsed = t0.elapsed();
    assert!(
        bind_elapsed.as_millis() < 2_000,
        "30-step shared deterministic DAG select took too long to bind: {bind_elapsed:?}"
    );
    // d30 = x + 30 * ln(2); potential = x + 30*ln(2) for x > 0 and -(x + 30*ln(2)) for x <= 0.
    let mut dag_ev = dag_post.evaluator();
    for x in [0.5_f64, -0.5_f64] {
        let mut g = [0.0];
        let Outcome::Finite(lp) = dag_ev.value_grad(&[x], &mut g) else {
            panic!("expected finite lp for dag_select_30 at x={x}");
        };
        let d30 = x + 30.0 * std::f64::consts::LN_2;
        let prior = -0.5 * x * x - 0.5 * (2.0 * std::f64::consts::PI).ln();
        let want_lp = prior + if x > 0.0 { d30 } else { -d30 };
        let want_g = -x + if x > 0.0 { 1.0 } else { -1.0 };
        assert!(
            (lp - want_lp).abs() < 1e-11,
            "x={x}: lp={lp} want={want_lp}"
        );
        assert!(
            (g[0] - want_g).abs() < 1e-11,
            "x={x}: g={} want={want_g}",
            g[0]
        );
    }

    // 2. 1,024-element plate `select(x[i] > 0, x[i], -x[i])`: each `CondBranch` must capture
    //    only O(1) slot (`n_captured: 1`), fusing cleanly into `CondBranchBatch` with sub-ms grad!
    let plate_src = r"
model plate_select_1024[N]() {
    x: real[N] ~ normal(0, 1)
    plate i in N {
        potential(x) += select(x[i] > 0, x[i], -x[i])
    }
}
";
    let n = 1024usize;
    let bound_plate = BoundData::new().with_dim("N", n);
    let t_plate = Instant::now();
    let plate_model =
        compile_source(plate_src, &reg, Some("plate_select_1024")).expect("compile plate");
    let plate_plan = compile_plan(&plate_model, CompileOptions::default()).expect("plan plate");
    let plate_post = ReducedPosterior::bind(plate_plan, &bound_plate).expect("bind plate");
    let plate_bind_elapsed = t_plate.elapsed();
    assert!(
        plate_bind_elapsed.as_millis() < 2_000,
        "1024-element plate select bind was quadratic: {plate_bind_elapsed:?}"
    );
    let cd = plate_post
        .direct_compiled_density()
        .expect("expected direct CompiledDensity for plate_select_1024");
    let summary = cd.cond_branch_summary();
    assert_eq!(
        summary.scalar_count, 0,
        "plate_select_1024 must emit 0 scalar CondBranches, got {summary:?}"
    );
    assert_eq!(
        summary.batch_count, 0,
        "plate_select_1024 should lower to ranged SelectBatch with 0 CondBranchBatches, got {summary:?}"
    );
    assert!(
        summary.select_batch_count >= 1 && summary.max_select_lanes >= n,
        "plate_select_1024 should fuse all {n} lanes into SelectBatch, got {summary:?}"
    );
    let dbg_str = format!("{plate_post:?}");
    assert!(
        !dbg_str.contains("n_captured: 1024"),
        "CondBranch must NOT capture all 1024 elements of `x`"
    );

    let mut plate_ev = plate_post.evaluator();
    let q: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 0.35 } else { -0.45 })
        .collect();
    let mut grad = vec![0.0; n];
    let Outcome::Finite(lp) = plate_ev.value_grad(&q, &mut grad) else {
        panic!("expected finite lp for plate_select_1024");
    };
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let want_lp: f64 = q
        .iter()
        .map(|&xi| -0.5 * xi * xi - half_ln_2pi + xi.abs())
        .sum();
    assert!((lp - want_lp).abs() < 1e-10, "lp={lp} want={want_lp}");
    for (i, (&xi, &gi)) in q.iter().zip(&grad).enumerate() {
        let want_g = -xi + if xi > 0.0 { 1.0 } else { -1.0 };
        assert!(
            (gi - want_g).abs() < 1e-12,
            "coord {i}: grad={gi} want={want_g}"
        );
    }

    // Warm up and verify 1,024-element gradient evaluation stays fast (sub-ms per eval, not 3.5 ms!).
    for _ in 0..5 {
        let _ = plate_ev.value_grad(&q, &mut grad);
    }
    let iters = 50u32;
    let t_eval = Instant::now();
    for _ in 0..iters {
        let _ = plate_ev.value_grad(&q, &mut grad);
    }
    let avg_us = t_eval.elapsed().as_micros() / u128::from(iters);
    assert!(
        avg_us < 500,
        "1024-element plate select value_grad too slow ({avg_us} us/eval; expected << 500 us)"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn astra_283_shared_gather_in_same_dim_scan_and_untaken_oob_gather_select() {
    use numenomics_model::{Dtype, MapOp, PotentialRole, ScanOutput};

    // 1. Direct `Model`-API DAG sharing the exact same `ExprId` for `x[i]` across an outer plate
    //    (dim `D`) and an inner `Scan` that rebinds the same `seq_dim = D` inside a dynamic `select`.
    //    Outer gather overrides must NEVER leak into the scan body.
    let mut m = Model::new("shared_gather_scan", None, SourceSpan::SYNTHETIC);
    let dim_d = m.add_dim("D", Size::Static(3), DimKind::Seq, SourceSpan::SYNTHETIC);
    let x_var = m.add_var(
        "x",
        VarKind::Param,
        Ty {
            dtype: Dtype::Real,
            dims: vec![dim_d],
            support: Support::Real,
            stage: Stage::Param,
        },
        None,
        SourceSpan::SYNTHETIC,
    );
    let prev_var = m.add_var(
        "prev",
        VarKind::Local,
        Ty::scalar_real(Stage::Param),
        None,
        SourceSpan::SYNTHETIC,
    );
    let x_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(x_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let d_idx = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::PlateIndex(dim_d),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    // Single shared `ExprId` for `x[i]` used both outside and inside the same-dim `Scan`!
    let x_i = m.exprs.push(
        ExprKind::Gather {
            source: x_ref,
            dim: dim_d,
            axis: 0,
            index: d_idx,
        },
        SourceSpan::SYNTHETIC,
    );
    let zero = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(0.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let one = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Const(Literal::Real(1.0)),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    // Standard normal prior on x[i] under plate D.
    m.add_factor(
        vec![dim_d],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: x_i,
            args: vec![zero, one],
            role: FactorRole::Latent,
        },
        SourceSpan::SYNTHETIC,
    );
    let prev_ref = m.exprs.push(
        ExprKind::Atom {
            atom: Atom::Ref(prev_var),
            dims: Vec::new(),
        },
        SourceSpan::SYNTHETIC,
    );
    let scan_body = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![prev_ref, x_i],
        },
        SourceSpan::SYNTHETIC,
    );
    let scan_sum = m.exprs.push(
        ExprKind::Scan {
            seq_dim: dim_d,
            init: zero,
            carry_var: prev_var,
            body: scan_body,
            output: ScanOutput::Final,
        },
        SourceSpan::SYNTHETIC,
    );
    // Uses `x_i` both outside `scan_sum` (entering `expr_overrides`) AND inside `scan_sum`!
    let then_expr = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Add,
            args: vec![x_i, scan_sum],
        },
        SourceSpan::SYNTHETIC,
    );
    let else_expr = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Neg,
            args: vec![x_i],
        },
        SourceSpan::SYNTHETIC,
    );
    let cond = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Gt,
            args: vec![x_i, zero],
        },
        SourceSpan::SYNTHETIC,
    );
    let sel = m.exprs.push(
        ExprKind::Map {
            op: MapOp::Select,
            args: vec![cond, then_expr, else_expr],
        },
        SourceSpan::SYNTHETIC,
    );
    m.add_factor(
        vec![dim_d],
        FactorKind::Potential {
            expr: sel,
            scope: vec![x_var],
            role: PotentialRole::Raw,
        },
        SourceSpan::SYNTHETIC,
    );
    check_model(&m).expect("shared gather + same-dim scan model must pass Pass 0");

    let plan = compile_plan(&m, CompileOptions::default()).expect("plan shared gather scan");
    let post = ReducedPosterior::bind(plan, &BoundData::new()).expect("bind shared gather scan");
    let mut ev = post.evaluator();
    let q = [0.5_f64, -0.3, 0.8];
    let mut g = [0.0; 3];
    let Outcome::Finite(lp_c) = ev.value_grad(&q, &mut g) else {
        panic!("expected finite compiled lp for shared_gather_scan");
    };
    let ref_params = ParamEnv::new().with_reals("x", q.to_vec());
    let Outcome::Finite(lp_r) =
        RefInterpreter::new(&m).eval_log_density(&DataEnv::new(), &ref_params)
    else {
        panic!("expected finite ref lp for shared_gather_scan");
    };
    assert!(
        (lp_c - lp_r).abs() < 1e-12,
        "shared_gather_scan lp mismatch: compiled={lp_c} ref={lp_r}"
    );
    let fd = fd_grad(&post, &q, 1e-6);
    for i in 0..3 {
        assert!(
            (g[i] - fd[i]).abs() < 1e-6,
            "shared_gather_scan grad[{i}] mismatch: ad={} fd={}",
            g[i],
            fd[i]
        );
    }

    // 2. Untaken out-of-bounds gather inside dynamic `select`: `select(x[0] > 0, x[0], x[3])`
    //    with `N = 3`:
    //    - at `x[0] = 0.5 > 0`: finite, exact parity with RefInterpreter & FD!
    //    - at `x[0] = -0.5 <= 0`: `OutsideSupport` in CompiledDensity and Fault in RefInterpreter!
    let reg = ModuleRegistry::new();
    let oob_src = r"
model oob_dynamic_select[seq N]() {
    x: real[N] ~ normal(0, 1)
    potential(x) += select(x[0] > 0, x[0], x[3])
}
";
    let oob_model = compile_source(oob_src, &reg, Some("oob_dynamic_select")).expect("compile oob");
    let oob_plan = compile_plan(&oob_model, CompileOptions::default()).expect("plan oob");
    let oob_bound = BoundData::new().with_dim("N", 3);
    let oob_data = DataEnv::new().with_dim("N", 3);
    let oob_post = ReducedPosterior::bind(oob_plan, &oob_bound)
        .expect("untaken OOB gather inside dynamic select must not fail bind");
    let mut oob_ev = oob_post.evaluator();

    // Case A: x[0] = 0.5 > 0 (OOB branch NOT taken) -> finite with exact RefInterpreter & FD parity.
    let q_pos = [0.5_f64, 0.1, -0.2];
    let mut g_pos = [0.0; 3];
    let Outcome::Finite(lp_pos_c) = oob_ev.value_grad(&q_pos, &mut g_pos) else {
        panic!("expected finite lp when OOB branch is untaken (x[0] = 0.5)");
    };
    let Outcome::Finite(lp_pos_r) = RefInterpreter::new(&oob_model)
        .eval_log_density(&oob_data, &ParamEnv::new().with_reals("x", q_pos.to_vec()))
    else {
        panic!("expected finite ref lp when OOB branch is untaken");
    };
    assert!(
        (lp_pos_c - lp_pos_r).abs() < 1e-12,
        "oob_select x[0]=0.5 mismatch: compiled={lp_pos_c} ref={lp_pos_r}"
    );
    let fd_pos = fd_grad(&oob_post, &q_pos, 1e-6);
    for i in 0..3 {
        assert!(
            (g_pos[i] - fd_pos[i]).abs() < 1e-6,
            "oob_select grad[{i}] mismatch: ad={} fd={}",
            g_pos[i],
            fd_pos[i]
        );
    }

    // Case B: x[0] = -0.5 <= 0 (OOB branch IS taken) -> OutsideSupport / non-finite in both!
    let q_neg = [-0.5_f64, 0.1, -0.2];
    let mut g_neg = [0.0; 3];
    let out_neg_c = oob_ev.value_grad(&q_neg, &mut g_neg);
    let out_neg_r = RefInterpreter::new(&oob_model)
        .eval_log_density(&oob_data, &ParamEnv::new().with_reals("x", q_neg.to_vec()));
    assert!(
        matches!(out_neg_c, Outcome::OutsideSupport),
        "expected OutsideSupport when OOB branch is taken, got {out_neg_c:?}"
    );
    assert!(
        matches!(
            out_neg_r,
            Outcome::Fault {
                kind: numenomics_model::FaultKind::IndexOutOfBounds,
                ..
            }
        ),
        "expected RefInterpreter IndexOutOfBounds when OOB branch is taken, got {out_neg_r:?}"
    );
}
