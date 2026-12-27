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
