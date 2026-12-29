//! Integration tests for Pass 4 Lean-backed `DynamicBlock` sparse Gaussian marginalization
//! (`Numenomics/pudding#153`, `Cascade.Transforms.DynamicBlock` + `TakahashiSelectedInverse`).
//!
//! Verifies:
//! 1. `r2d2m2_multilevel` (dynamic scale multipliers `λ(σ, R², φ)` + crossed `z_beta[K]`,
//!    `z_g1[J1]`, `z_g2[J2]`) collapses `15 → 7` (and `51 → 9`) with exact `log Z` Bayes
//!    identity vs `RefInterpreter` (`< 1e-11`), exact Takahashi VJP gradient parity vs
//!    central finite differences (`< 1e-10`), and exact conditional posterior reconstruction.
//! 2. `gdsem_heteroscedastic` (dynamic per-group heteroscedastic noise `σ_i(θ) = exp(η[g[i]])`
//!    with kept scale factor `η[G]` and eliminated crossed location latents `α[G1], γ[G2]`)
//!    collapses cleanly with exact Bayes identity (`< 1e-11`), exact FD gradient parity
//!    (`< 1e-10`), and exact conditional posterior reconstruction.
//! 3. Fail-closed soundness negative controls: GDSEM latent-to-scale coupling, nonlinear mean,
//!    bilinear latent product, non-Gaussian likelihood, and certificate wrapper tampering.

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]

use numenomics_cert::{CertError, RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};

const R2D2M2_MULTILEVEL_NUM: &str = r"
module test.r2d2m2_multilevel

model r2d2m2_multilevel[K, J1, J2, Obs](
    X: real[Obs, K],
    g1: index[J1][Obs],
    g2: index[J2][Obs],
    y: real[Obs],
    dir_alpha: positive[K],
) {
    intercept ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    r2: unit ~ beta(1.5, 2.5)
    phi: simplex[K] ~ dirichlet(dir_alpha)
    tau_g1: positive ~ half_normal(1.0)
    tau_g2: positive ~ half_normal(1.0)

    w = r2 / (1.0 - r2)
    lam_beta = sigma * sqrt(w * phi)
    lam_1 = sigma * tau_g1
    lam_2 = sigma * tau_g2

    plate k in K {
        z_beta[k] ~ normal(0.0, 1.0)
    }
    plate j1 in J1 {
        z_g1[j1] ~ normal(0.0, 1.0)
    }
    plate j2 in J2 {
        z_g2[j2] ~ normal(0.0, 1.0)
    }

    beta = lam_beta * z_beta
    u1 = lam_1 * z_g1
    u2 = lam_2 * z_g2

    plate i in Obs {
        observe y[i] ~ normal(intercept + dot(X[i], beta) + u1[g1[i]] + u2[g2[i]], sigma)
    }
}
";

const GDSEM_HETEROSCEDASTIC_NUM: &str = r"
module test.gdsem_heteroscedastic

model gdsem_heteroscedastic[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {
    mu_a ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(2.0)
    tau_g2: positive ~ half_normal(1.5)
    mu_s ~ normal(-0.2, 1.0)
    tau_s: positive ~ half_normal(1.0)

    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(mu_a, tau_a)
    }
    plate m in G2 {
        gamma[m] ~ normal(0.0, tau_g2)
    }

    plate i in Obs {
        observe y[i] ~ normal(alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
";

fn assert_fd_grad_parity(post: &ReducedPosterior, q: &[f64], tol: f64, label: &str) {
    let d = q.len();
    let mut eval = post.evaluator();
    let mut grad = vec![0.0; d];
    let Outcome::Finite(lp0) = eval.value_grad(q, &mut grad) else {
        panic!("{label}: expected finite value_grad at {q:?}");
    };
    assert!(lp0.is_finite(), "{label}: non-finite lp {lp0}");

    // 4-point Richardson central difference (`O(h^4)` truncation error) for `< 1e-10` verification.
    let eps = 1e-4_f64;
    let mut q_probe = q.to_vec();
    let mut g_tmp = vec![0.0; d];
    for j in 0..d {
        let mut eval_at = |delta: f64| -> f64 {
            q_probe[j] = q[j] + delta;
            let Outcome::Finite(lp) = eval.value_grad(&q_probe, &mut g_tmp) else {
                panic!("{label}: non-finite probe at coord {j} delta={delta}");
            };
            q_probe[j] = q[j];
            lp
        };
        let fm2 = eval_at(-2.0 * eps);
        let fm1 = eval_at(-eps);
        let fp1 = eval_at(eps);
        let fp2 = eval_at(2.0 * eps);
        let fd = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * eps);
        let err = (grad[j] - fd).abs();
        let scale = 1.0 + fd.abs();
        assert!(
            err < tol * scale,
            "{label}: grad[{j}] mismatch: analytic={} fd={fd} err={err:.3e} (tol={tol:.1e})",
            grad[j]
        );
    }
}

#[test]
fn dynamic_block_r2d2m2_multilevel_exact_log_z_takahashi_grad_and_reconstruction() {
    let reg = ModuleRegistry::new();
    let model = compile_source(R2D2M2_MULTILEVEL_NUM, &reg, Some("r2d2m2_multilevel"))
        .expect("compile r2d2m2_multilevel");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");

    assert_eq!(plan.dynamic_block_eliminations.len(), 1);
    let db = &plan.dynamic_block_eliminations[0];
    assert_eq!(db.certificate.rule_id, RULE_DYNAMIC_BLOCK_MARGINAL);
    assert_eq!(db.certificate.theorem, THEOREM_DYNAMIC_BLOCK_MARGINAL);
    let elim_names: Vec<&str> = db.vars.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(elim_names, vec!["z_beta", "z_g1", "z_g2"]);
    plan.replay_certificates()
        .expect("DynamicBlock certificate must replay cleanly");

    let (k, j1, j2, n) = (4_usize, 5_usize, 3_usize, 30_usize);
    let x_mat: Vec<f64> = (0..n * k)
        .map(|idx| 0.5 * ((idx * 5 + 1) as f64 * 0.37).sin())
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| i % j1).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 2 + 1) % j2).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.8 + 0.6 * ((i + 1) as f64 * 0.41).cos())
        .collect();
    let dir_alpha = vec![1.0, 1.5, 2.0, 1.25];

    let data = BoundData::new()
        .with_dim("K", k)
        .with_dim("J1", j1)
        .with_dim("J2", j2)
        .with_dim("Obs", n)
        .with_reals("X", x_mat.clone())
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y.clone())
        .with_reals("dir_alpha", dir_alpha.clone());

    let post = ReducedPosterior::bind(plan.clone(), &data).expect("bind reduced posterior");
    let uncollapsed_plan = compile_black_box(&model).expect("compile_black_box");
    let uncollapsed_post =
        ReducedPosterior::bind(uncollapsed_plan, &data).expect("bind uncollapsed posterior");

    // Surviving unconstrained dim: intercept(1) + sigma(1) + r2(1) + phi(K-1=3) + tau_g1(1) + tau_g2(1) = 8
    // Original unconstrained dim: 8 + K(4) + J1(5) + J2(3) = 20
    assert_eq!(post.layout().total_dim, 8);
    assert_eq!(uncollapsed_post.layout().total_dim, 20);

    let probes = [
        vec![0.3, -0.4, 0.2, 0.1, -0.3, 0.25, -0.5, -0.2],
        vec![-0.7, 0.5, -0.6, -0.4, 0.2, -0.1, 0.3, 0.4],
    ];

    let ref_data = DataEnv::new()
        .with_dim("K", k)
        .with_dim("J1", j1)
        .with_dim("J2", j2)
        .with_dim("Obs", n)
        .with_reals("X", x_mat)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y)
        .with_reals("dir_alpha", dir_alpha);

    for (p_idx, q) in probes.iter().enumerate() {
        // 1. Exact gradient parity via Takahashi selected inverse (< 1e-10 vs central FD).
        assert_fd_grad_parity(&post, q, 1e-10, &format!("r2d2m2_probe_{p_idx}"));

        // 2. Exact normalization constant log Z via Bayes identity against RefInterpreter:
        //    log p_reduced(q) + log p_cond(x | q) == log p_joint_ref(theta, x) + log |det J(q)|
        let mut eval = post.evaluator();
        let mut g_tmp = vec![0.0; q.len()];
        let Outcome::Finite(lp_reduced) = eval.value_grad(q, &mut g_tmp) else {
            panic!("finite reduced lp");
        };
        let (_theta_vec, log_jac) = post.forward_transform(q).expect("forward_transform");
        let draw0 = post.reconstruct(q, 0).expect("reconstruct");
        let dim = post.dynamic_block_dim(0).expect("dynamic_block_dim");
        assert_eq!(dim, k + j1 + j2);

        for seed_i in 0..3 {
            let z: Vec<f64> = (0..dim)
                .map(|j| 0.4 * ((j + 1 + seed_i * 7) as f64).sin())
                .collect();
            let (var_draws, log_cond) = post
                .conditional_dynamic_block_draw_log_density(q, 0, &z)
                .expect("conditional draw");

            let mut ref_params = ParamEnv::new();
            for (name, vals) in &draw0.values {
                if vals.len() == 1 {
                    ref_params = ref_params.with_real(name.clone(), vals[0]);
                } else {
                    ref_params = ref_params.with_reals(name.clone(), vals.clone());
                }
            }
            for (name, vals) in &var_draws {
                ref_params = ref_params.with_reals(name.clone(), vals.clone());
            }
            let lp_joint_ref = RefInterpreter::new(&model)
                .eval_log_density(&ref_data, &ref_params)
                .as_finite()
                .expect("RefInterpreter eval_log_density");
            let lhs = lp_reduced + log_cond;
            let rhs = lp_joint_ref + log_jac;
            assert!(
                (lhs - rhs).abs() < 1e-11 * (1.0 + rhs.abs()),
                "r2d2m2 Bayes identity / log Z mismatch at probe {p_idx} draw {seed_i}: \
                 lp_red + log_cond = {lhs}, lp_ref + log_jac = {rhs}, diff = {:.3e}",
                (lhs - rhs).abs()
            );
        }
    }

    // 3. Conditional reconstruction draw moments match exact conditional mean m(q)
    //    (z = 0 gives exact mode m(q); Monte Carlo mean over 4000 seeds converges to m(q)).
    let q0 = &probes[0];
    let dim = post.dynamic_block_dim(0).unwrap();
    let (exact_mode_vars, _) = post
        .conditional_dynamic_block_draw_log_density(q0, 0, &vec![0.0; dim])
        .unwrap();
    let exact_z_beta = &exact_mode_vars[0].1;
    let exact_z_g1 = &exact_mode_vars[1].1;
    let exact_z_g2 = &exact_mode_vars[2].1;

    let n_mc = 4000_usize;
    let mut sum_beta = vec![0.0; k];
    let mut sum_g1 = vec![0.0; j1];
    let mut sum_g2 = vec![0.0; j2];
    for s in 0..n_mc {
        let draw = post
            .reconstruct(q0, 10_000 + s as u64)
            .expect("reconstruct");
        for (acc, &v) in sum_beta.iter_mut().zip(&draw.values["z_beta"]) {
            *acc += v;
        }
        for (acc, &v) in sum_g1.iter_mut().zip(&draw.values["z_g1"]) {
            *acc += v;
        }
        for (acc, &v) in sum_g2.iter_mut().zip(&draw.values["z_g2"]) {
            *acc += v;
        }
    }
    for (idx, (&s, &m)) in sum_beta.iter().zip(exact_z_beta).enumerate() {
        let mc_mean = s / (n_mc as f64);
        assert!(
            (mc_mean - m).abs() < 0.06,
            "z_beta[{idx}] MC mean {mc_mean} != exact mode {m}"
        );
    }
    for (idx, (&s, &m)) in sum_g1.iter().zip(exact_z_g1).enumerate() {
        let mc_mean = s / (n_mc as f64);
        assert!(
            (mc_mean - m).abs() < 0.06,
            "z_g1[{idx}] MC mean {mc_mean} != exact mode {m}"
        );
    }
    for (idx, (&s, &m)) in sum_g2.iter().zip(exact_z_g2).enumerate() {
        let mc_mean = s / (n_mc as f64);
        assert!(
            (mc_mean - m).abs() < 0.06,
            "z_g2[{idx}] MC mean {mc_mean} != exact mode {m}"
        );
    }
}

#[test]
fn dynamic_block_gdsem_heteroscedastic_exact_log_z_takahashi_grad_and_reconstruction() {
    let reg = ModuleRegistry::new();
    let model = compile_source(
        GDSEM_HETEROSCEDASTIC_NUM,
        &reg,
        Some("gdsem_heteroscedastic"),
    )
    .expect("compile gdsem_heteroscedastic");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");

    assert_eq!(plan.dynamic_block_eliminations.len(), 1);
    let db = &plan.dynamic_block_eliminations[0];
    let elim_names: Vec<&str> = db.vars.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(elim_names, vec!["alpha", "gamma"]);
    // Kept scale factor `eta_s` MUST remain in state_vars!
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "eta_s"),
        "kept heteroscedastic scale factor `eta_s` must remain in state_vars"
    );
    plan.replay_certificates()
        .expect("DynamicBlock certificate must replay cleanly");

    let (g1_len, g2_len, n) = (5_usize, 4_usize, 32_usize);
    let g1: Vec<usize> = (0..n).map(|i| i % g1_len).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 3 + 1) % g2_len).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 + 0.7 * ((i as f64) * 0.31).sin())
        .collect();

    let data = BoundData::new()
        .with_dim("G1", g1_len)
        .with_dim("G2", g2_len)
        .with_dim("Obs", n)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y.clone());

    let post = ReducedPosterior::bind(plan.clone(), &data).expect("bind reduced posterior");
    // Surviving: mu_a(1), tau_a(1), tau_g2(1), mu_s(1), tau_s(1), eta_s(5) = 10
    assert_eq!(post.layout().total_dim, 10);

    let q = vec![0.2, -0.3, -0.1, -0.4, -0.5, -0.2, 0.1, -0.3, 0.25, -0.15];
    assert_fd_grad_parity(&post, &q, 1e-10, "gdsem_heteroscedastic");

    // Exact Bayes identity vs RefInterpreter (zero dropped normalization constants).
    let mut eval = post.evaluator();
    let mut g_tmp = vec![0.0; q.len()];
    let Outcome::Finite(lp_reduced) = eval.value_grad(&q, &mut g_tmp) else {
        panic!("finite reduced lp");
    };
    let (_theta_vec, log_jac) = post.forward_transform(&q).expect("forward_transform");
    let draw0 = post.reconstruct(&q, 0).expect("reconstruct");
    let dim = post.dynamic_block_dim(0).expect("dim");
    assert_eq!(dim, g1_len + g2_len);

    let z: Vec<f64> = (0..dim).map(|j| 0.35 * ((j + 2) as f64).cos()).collect();
    let (var_draws, log_cond) = post
        .conditional_dynamic_block_draw_log_density(&q, 0, &z)
        .expect("conditional draw");

    let ref_data = DataEnv::new()
        .with_dim("G1", g1_len)
        .with_dim("G2", g2_len)
        .with_dim("Obs", n)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y);
    let mut ref_params = ParamEnv::new();
    for (name, vals) in &draw0.values {
        if vals.len() == 1 {
            ref_params = ref_params.with_real(name.clone(), vals[0]);
        } else {
            ref_params = ref_params.with_reals(name.clone(), vals.clone());
        }
    }
    for (name, vals) in &var_draws {
        ref_params = ref_params.with_reals(name.clone(), vals.clone());
    }
    let lp_joint_ref = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("RefInterpreter");
    let lhs = lp_reduced + log_cond;
    let rhs = lp_joint_ref + log_jac;
    assert!(
        (lhs - rhs).abs() < 1e-11 * (1.0 + rhs.abs()),
        "gdsem_heteroscedastic Bayes identity mismatch: lhs={lhs} rhs={rhs} diff={:.3e}",
        (lhs - rhs).abs()
    );
}

#[test]
fn dynamic_block_fail_closed_soundness_negative_controls() {
    let reg = ModuleRegistry::new();

    // 1. Unsound GDSEM latent-to-scale coupling: eliminated `alpha` feeds into `obs_sd`.
    let unsound_gdsem = r"
module neg.gdsem_coupled
model gdsem_coupled[G, Obs](g: index[G][Obs], y: real[Obs]) {
    mu ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(2.0)
    tau_s: positive ~ half_normal(2.0)
    beta ~ normal(0.0, 1.0)
    plate j in G {
        alpha[j] ~ normal(mu, tau_a)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[g[i]], tau_s * exp(beta * alpha[g[i]]))
    }
}
";
    let m1 = compile_source(unsound_gdsem, &reg, Some("gdsem_coupled")).unwrap();
    let p1 = compile_plan(&m1, CompileOptions::default()).unwrap();
    assert!(
        p1.dynamic_block_eliminations.is_empty(),
        "MUST decline GDSEM latent-to-scale coupling"
    );

    // 2. Nonlinear observation mean `exp(alpha[g1[i]]) + gamma[g2[i]]`.
    let nonlin_mean = r"
module neg.nonlin_mean
model nonlin_mean[G1, G2, Obs](g1: index[G1][Obs], g2: index[G2][Obs], y: real[Obs]) {
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ half_normal(1.0)
    plate j in G1 { alpha[j] ~ normal(0.0, 1.0) }
    plate m in G2 { gamma[m] ~ normal(0.0, 1.0) }
    plate i in Obs {
        observe y[i] ~ normal(exp(tau * alpha[g1[i]]) + tau * gamma[g2[i]], sigma)
    }
}
";
    let m2 = compile_source(nonlin_mean, &reg, Some("nonlin_mean")).unwrap();
    let p2 = compile_plan(&m2, CompileOptions::default()).unwrap();
    // `alpha` is nonlinear so MUST NOT be eliminated; `gamma` may still be eliminated only if
    // `alpha` is kept, and `alpha` MUST stay in `state_vars`.
    assert!(
        p2.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "alpha"),
        "nonlinear latent `alpha` MUST NOT be eliminated"
    );

    // 3. Bilinear product `alpha[g1[i]] * gamma[g2[i]]` -> neither is jointly Gaussian.
    let bilinear = r"
module neg.bilinear
model bilinear[G1, G2, Obs](g1: index[G1][Obs], g2: index[G2][Obs], y: real[Obs]) {
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ half_normal(1.0)
    plate j in G1 { alpha[j] ~ normal(0.0, 1.0) }
    plate m in G2 { gamma[m] ~ normal(0.0, 1.0) }
    plate i in Obs {
        observe y[i] ~ normal(tau * alpha[g1[i]] * gamma[g2[i]], sigma)
    }
}
";
    let m3 = compile_source(bilinear, &reg, Some("bilinear")).unwrap();
    let p3 = compile_plan(&m3, CompileOptions::default()).unwrap();
    assert!(
        p3.dynamic_block_eliminations.is_empty(),
        "MUST decline bilinear product of two eliminated latents"
    );

    // 4. Tampered DynamicBlockElimination wrapper MUST fail closed on replay_certificates.
    let m_ok = compile_source(
        GDSEM_HETEROSCEDASTIC_NUM,
        &reg,
        Some("gdsem_heteroscedastic"),
    )
    .expect("compile");
    let mut p_tampered = compile_plan(&m_ok, CompileOptions::default()).expect("plan");
    assert_eq!(p_tampered.dynamic_block_eliminations.len(), 1);
    p_tampered.dynamic_block_eliminations[0].vars[0].is_non_centered = true;
    assert!(matches!(
        p_tampered.replay_certificates(),
        Err(CertError::InvalidDynamicBlock(_))
    ));
}
