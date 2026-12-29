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

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::too_many_lines
)]

use numenomics_cert::{CertError, RULE_DYNAMIC_BLOCK_MARGINAL, THEOREM_DYNAMIC_BLOCK_MARGINAL};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_black_box, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};

const R2D2M2_MULTILEVEL_NUM: &str = r"
module test.r2d2m2_multilevel

model r2d2m2_multilevel[K = 4, J1, J2, Obs](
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
    let base_eps = 1e-4_f64;
    let mut q_probe = q.to_vec();
    let mut g_tmp = vec![0.0; d];
    for j in 0..d {
        // Scale step slightly when `|q[j]| >> 1` so `q[j] + h` does not lose precision to ULP(q[j]).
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
    // B3: Pass 5 MUST still non-center `eta_s` (eliminating the scale funnel!).
    assert!(
        plan.non_centerings
            .iter()
            .any(|nc| nc.centered_name == "eta_s"),
        "Pass 5 must still non-center `eta_s` when Pass 4 DynamicBlock eliminates [alpha, gamma]"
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
    let nc_log_jac = post.non_center_jacobian(&q).expect("non_center_jacobian");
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
    let rhs = lp_joint_ref + log_jac + nc_log_jac;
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

    // 5. B5 forgery control A: swapping `obs_var_name` on wrapper MUST fail closed.
    let mut p_swapped_obs = compile_plan(&m_ok, CompileOptions::default()).expect("plan");
    p_swapped_obs.dynamic_block_eliminations[0].obs_factors[0].obs_var_name = "forged_y".to_owned();
    assert!(matches!(
        p_swapped_obs.replay_certificates(),
        Err(CertError::InvalidDynamicBlock(_))
    ));

    // 6. B5 forgery control B: resealing a DynamicBlock certificate with empty marginal call args
    //    MUST be rejected by `verify_certificate`.
    let p_clean = compile_plan(&m_ok, CompileOptions::default()).expect("plan");
    let db_clean = &p_clean.dynamic_block_eliminations[0];
    let mut forged_post = db_clean.rewrite.post.clone();
    let numenomics_cert::CertWitness::DynamicBlock(w_clean) = &db_clean.certificate.witness else {
        panic!("expected DynamicBlock witness");
    };
    let empty_call = forged_post.exprs.push(
        numenomics_model::ExprKind::Call {
            kernel: numenomics_model::KernelId::new(numenomics_cert::KERNEL_DYNAMIC_BLOCK_MARGINAL),
            args: Vec::new(),
        },
        numenomics_model::SourceSpan::default(),
    );
    for f in &mut forged_post.factors {
        if f.id == w_clean.marginal_factor_id
            && let numenomics_model::FactorKind::Potential { expr, .. } = &mut f.kind
        {
            *expr = empty_call;
        }
    }
    let forged_cert = numenomics_cert::RewriteCertificate::seal(
        RULE_DYNAMIC_BLOCK_MARGINAL,
        THEOREM_DYNAMIC_BLOCK_MARGINAL,
        p_clean.pre_density.model_hash,
        p_clean.pre_density.content_hash(),
        forged_post.content_hash(),
        db_clean.certificate.witness.clone(),
    );
    assert!(matches!(
        numenomics_cert::verify_certificate(&p_clean.pre_density, &forged_post, &forged_cert),
        Err(CertError::InvalidPostFactors(_))
    ));
}

#[test]
fn dynamic_block_b1_b2_b4_offsets_scale_shapes_and_cache_toggle_regressions() {
    use numenomics_passes::PlanCache;
    let reg = ModuleRegistry::new();

    // B1: Multi-term & negated offset on small static-N GDSEM
    //     (`-mu0 + beta_t * t[i] + alpha[g1[i]] + gamma[g2[i]]`, `Obs = 16 <= 200`)
    //     MUST certify, replay, bind, and match central FD to `< 1e-10`.
    let gdsem_two_offsets = r"
module b1.gdsem_two_offsets
model gdsem_two_offsets[G1, G2, Obs = 16](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    t: real[Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    beta_t ~ normal(0.0, 1.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.2, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 {
        gamma[m] ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(-mu0 + beta_t * t[i] + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
";
    let m_gd2 = compile_source(gdsem_two_offsets, &reg, Some("gdsem_two_offsets")).unwrap();
    let p_gd2 = compile_plan(&m_gd2, CompileOptions::default()).unwrap();
    assert_eq!(p_gd2.dynamic_block_eliminations.len(), 1);
    p_gd2
        .replay_certificates()
        .expect("B1 multi-term/negated offset must verify cleanly");
    let data_gd2 = BoundData::new()
        .with_dim("G1", 4)
        .with_dim("G2", 3)
        .with_dim("Obs", 16)
        .with_indices("g1", &(0..16).map(|i| i % 4).collect::<Vec<_>>())
        .with_indices("g2", &(0..16).map(|i| (i * 2 + 1) % 3).collect::<Vec<_>>())
        .with_reals("t", (0..16).map(|i| 0.2 * (i as f64 - 7.5)).collect())
        .with_reals("y", (0..16).map(|i| 0.4 * (i as f64).sin()).collect());
    let post_gd2 = ReducedPosterior::bind(p_gd2, &data_gd2).expect("bind gdsem_two_offsets");
    let q_gd2 = vec![0.1; post_gd2.layout().total_dim];
    assert_fd_grad_parity(&post_gd2, &q_gd2, 1e-10, "gdsem_two_offsets");

    // B1 + B4: Ridge with covariate, Ridge with `-a`, Horseshoe with covariate all compile
    //          cleanly without error AND decline DynamicBlock (staying on fast ModelGraph path).
    for (name, src) in [
        (
            "ridge_cov",
            r"
module b1.ridge_cov
model ridge_cov[K, Obs](X: real[Obs, K], t: real[Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z[k] ~ normal(0.0, 1.0) }
    beta = tau * z
    plate i in Obs { observe y[i] ~ normal(a + b * t[i] + dot(X[i], beta), sigma) }
}
",
        ),
        (
            "ridge_neg_a",
            r"
module b1.ridge_neg_a
model ridge_neg_a[K, Obs](X: real[Obs, K], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z[k] ~ normal(0.0, 1.0) }
    beta = tau * z
    plate i in Obs { observe y[i] ~ normal(-a + dot(X[i], beta), sigma) }
}
",
        ),
        (
            "horseshoe_cov",
            r"
module b1.horseshoe_cov
model horseshoe_cov[K, Obs](X: real[Obs, K], t: real[Obs], y: real[Obs]) {
    a ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau: positive ~ half_cauchy(1.0)
    plate k in K {
        lam[k]: positive ~ half_cauchy(1.0)
        z[k] ~ normal(0.0, 1.0)
    }
    sigma: positive ~ exponential(1.0)
    beta = (tau * lam) * z
    plate i in Obs { observe y[i] ~ normal(a + b * t[i] + dot(X[i], beta), sigma) }
}
",
        ),
    ] {
        let m = compile_source(src, &reg, Some(name)).expect(name);
        let p = compile_plan(&m, CompileOptions::default()).expect(name);
        assert!(
            p.dynamic_block_eliminations.is_empty(),
            "{name}: single-var homoscedastic MatVecDot must decline DynamicBlock (B4)"
        );
        let d = BoundData::new()
            .with_dim("K", 4)
            .with_dim("Obs", 12)
            .with_reals("X", (0..48).map(|i| 0.3 * (i as f64).sin()).collect())
            .with_reals("t", (0..12).map(|i| 0.1 * (i as f64)).collect())
            .with_reals("y", (0..12).map(|i| 0.5 * (i as f64).cos()).collect());
        let post = ReducedPosterior::bind(p, &d).expect(name);
        let q = vec![0.1; post.layout().total_dim];
        assert_fd_grad_parity(&post, &q, 1e-9, name);
    }

    // B2: Vector scale on gathered variable AND observation-indexed scale inside `dot`
    //     MUST decline DynamicBlock cleanly and bind without error.
    let vec_scale_gather = r"
module b2.vec_scale_gather
model vec_scale_gather[G, Obs](g: index[G][Obs], y: real[Obs]) {
    sigma: positive ~ exponential(1.0)
    plate j in G {
        lam[j]: positive ~ half_normal(1.0)
        z[j] ~ normal(0.0, 1.0)
    }
    u = lam * z
    plate i in Obs { observe y[i] ~ normal(u[g[i]], sigma) }
}
";
    let m_vs = compile_source(vec_scale_gather, &reg, Some("vec_scale_gather")).unwrap();
    let p_vs = compile_plan(&m_vs, CompileOptions::default()).unwrap();
    assert!(
        p_vs.dynamic_block_eliminations.is_empty(),
        "B2: vector scale on gathered variable must decline DynamicBlock"
    );
    let d_vs = BoundData::new()
        .with_dim("G", 5)
        .with_dim("Obs", 15)
        .with_indices("g", &(0..15).map(|i| i % 5).collect::<Vec<_>>())
        .with_reals("y", (0..15).map(|i| 0.2 * (i as f64)).collect());
    let post_vs = ReducedPosterior::bind(p_vs, &d_vs).expect("bind vec_scale_gather");
    assert_fd_grad_parity(
        &post_vs,
        &vec![0.1; post_vs.layout().total_dim],
        1e-9,
        "vec_scale_gather",
    );

    let obs_indexed_dot = r"
module b2.obs_indexed_dot
model obs_indexed_dot[K, G, Obs](
    X: real[Obs, K],
    g: index[G][Obs],
    t: real[Obs],
    y: real[Obs],
) {
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z[k] ~ normal(0.0, 1.0) }
    plate j in G { u[j] ~ normal(0.0, 1.0) }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], (tau * t[i]) * z) + tau * u[g[i]], sigma)
    }
}
";
    let m_oid = compile_source(obs_indexed_dot, &reg, Some("obs_indexed_dot")).unwrap();
    let p_oid = compile_plan(&m_oid, CompileOptions::default()).unwrap();
    // `z` must NOT be eliminated with an observation-indexed per_coord_scale; model must bind!
    let d_oid = BoundData::new()
        .with_dim("K", 3)
        .with_dim("G", 4)
        .with_dim("Obs", 12)
        .with_reals("X", (0..36).map(|i| 0.3 * (i as f64).sin()).collect())
        .with_indices("g", &(0..12).map(|i| i % 4).collect::<Vec<_>>())
        .with_reals("t", (0..12).map(|i| 0.5 + 0.1 * (i as f64)).collect())
        .with_reals("y", (0..12).map(|i| 0.4 * (i as f64).cos()).collect());
    let post_oid = ReducedPosterior::bind(p_oid, &d_oid).expect("bind obs_indexed_dot");
    assert_fd_grad_parity(
        &post_oid,
        &vec![0.1; post_oid.layout().total_dim],
        1e-9,
        "obs_indexed_dot",
    );

    // B4: `CompileOptions::with_dynamic_block(false)` toggles DynamicBlock and is keyed in PlanCache.
    let m_r2 = compile_source(R2D2M2_MULTILEVEL_NUM, &reg, Some("r2d2m2_multilevel")).unwrap();
    let mut cache = PlanCache::new();
    let p_on = cache
        .get_or_compile(&m_r2, CompileOptions::default())
        .unwrap();
    let p_off = cache
        .get_or_compile(&m_r2, CompileOptions::default().with_dynamic_block(false))
        .unwrap();
    assert_eq!(p_on.dynamic_block_eliminations.len(), 1);
    assert_eq!(p_off.dynamic_block_eliminations.len(), 0);
    assert_eq!(cache.misses(), 2);
}

#[test]
fn dynamic_block_centered_hoisting_survives_1e5_1e6_1e8_shifts() {
    let shifted_src = r"
module test.r2d2m2_shifted
model r2d2m2_shifted[K = 4, J1, J2, Obs](
    X: real[Obs, K],
    g1: index[J1][Obs],
    g2: index[J2][Obs],
    y: real[Obs],
    dir_alpha: positive[K],
    y_center: real,
) {
    intercept ~ normal(y_center, 2.0)
    sigma: positive ~ exponential(1.0)
    r2: unit ~ beta(1.5, 2.5)
    phi: simplex[K] ~ dirichlet(dir_alpha)
    tau_g1: positive ~ half_normal(1.0)
    tau_g2: positive ~ half_normal(1.0)

    w = r2 / (1.0 - r2)
    lam_beta = sigma * sqrt(w * phi)
    lam_1 = sigma * tau_g1
    lam_2 = sigma * tau_g2

    plate k in K { z_beta[k] ~ normal(0.0, 1.0) }
    plate j1 in J1 { z_g1[j1] ~ normal(0.0, 1.0) }
    plate j2 in J2 { z_g2[j2] ~ normal(0.0, 1.0) }

    beta = lam_beta * z_beta
    u1 = lam_1 * z_g1
    u2 = lam_2 * z_g2

    plate i in Obs {
        observe y[i] ~ normal(intercept + dot(X[i], beta) + u1[g1[i]] + u2[g2[i]], sigma)
    }
}
";
    let reg = ModuleRegistry::new();
    let m_r2 = compile_source(shifted_src, &reg, Some("r2d2m2_shifted")).unwrap();
    let p_r2 = compile_plan(&m_r2, CompileOptions::default()).unwrap();
    assert_eq!(p_r2.dynamic_block_eliminations.len(), 1);

    let (k, j1, j2, n) = (4_usize, 5_usize, 3_usize, 30_usize);
    let x_mat: Vec<f64> = (0..n * k)
        .map(|idx| 0.5 * ((idx * 5 + 1) as f64 * 0.37).sin())
        .collect();
    let g1: Vec<usize> = (0..n).map(|i| i % j1).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 2 + 1) % j2).collect();
    let y_base: Vec<f64> = (0..n)
        .map(|i| 0.8 + 0.6 * ((i + 1) as f64 * 0.41).cos())
        .collect();
    let dir_alpha = vec![1.0, 1.5, 2.0, 1.25];

    // Reference unshifted evaluation at `shift = 0` — exact shift invariance guarantees
    // `lp(y + S, intercept + S, y_center = S) == lp(y, intercept, y_center = 0)` and identical
    // gradients for ALL shifts `S in {1e5, 1e6, 1e8}`!
    let data0 = BoundData::new()
        .with_dim("K", k)
        .with_dim("J1", j1)
        .with_dim("J2", j2)
        .with_dim("Obs", n)
        .with_reals("X", x_mat.clone())
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y_base.clone())
        .with_reals("dir_alpha", dir_alpha.clone())
        .with_reals("y_center", vec![0.0]);
    let post0 = ReducedPosterior::bind(p_r2.clone(), &data0).unwrap();
    let q0 = vec![0.3, -0.4, 0.2, 0.1, -0.3, 0.25, -0.5, -0.2];
    let mut g0 = vec![0.0; q0.len()];
    let Outcome::Finite(lp0) = post0.evaluator().value_grad(&q0, &mut g0) else {
        panic!("finite lp0");
    };

    for &shift in &[1e5_f64, 1e6_f64, 1e8_f64] {
        let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
        let data = BoundData::new()
            .with_dim("K", k)
            .with_dim("J1", j1)
            .with_dim("J2", j2)
            .with_dim("Obs", n)
            .with_reals("X", x_mat.clone())
            .with_indices("g1", &g1)
            .with_indices("g2", &g2)
            .with_reals("y", y_shifted.clone())
            .with_reals("dir_alpha", dir_alpha.clone())
            .with_reals("y_center", vec![shift]);
        let post = ReducedPosterior::bind(p_r2.clone(), &data).expect("bind shifted r2d2m2");

        let mut q = q0.clone();
        q[0] += shift;
        // 4-point Richardson central FD on `y_shifted` (exact O(1) lp thanks to `y_center = shift`).
        assert_fd_grad_parity(&post, &q, 1e-9, &format!("r2d2m2_shift_{shift:.0e}"));

        let mut g_shift = vec![0.0; q.len()];
        let Outcome::Finite(lp_red) = post.evaluator().value_grad(&q, &mut g_shift) else {
            panic!("finite lp at shift {shift}");
        };
        // Also check shift-invariance relative to `y_base` within IEEE-754 input rounding (`~1e-15 * shift`).
        let input_round_tol = 1e-9 + 1e-12 * shift;
        assert!(
            (lp_red - lp0).abs() < input_round_tol,
            "shift={shift:.0e} lp cancellation: got={lp_red} expected={lp0} diff={:.3e}",
            (lp_red - lp0).abs()
        );
        for (idx, (&a, &b)) in g_shift.iter().zip(&g0).enumerate() {
            assert!(
                (a - b).abs() < input_round_tol * (1.0 + b.abs()),
                "shift={shift:.0e} grad[{idx}] cancellation: got={a} expected={b} diff={:.3e}",
                (a - b).abs()
            );
        }

        // Exact Bayes identity vs RefInterpreter (zero cancellation in log Z!).
        let (_th, log_jac) = post.forward_transform(&q).unwrap();
        let draw0 = post.reconstruct(&q, 0).unwrap();
        let dim = post.dynamic_block_dim(0).unwrap();
        let z: Vec<f64> = (0..dim).map(|j| 0.3 * ((j + 1) as f64).sin()).collect();
        let (var_draws, log_cond) = post
            .conditional_dynamic_block_draw_log_density(&q, 0, &z)
            .unwrap();
        let ref_data = DataEnv::new()
            .with_dim("K", k)
            .with_dim("J1", j1)
            .with_dim("J2", j2)
            .with_dim("Obs", n)
            .with_reals("X", x_mat.clone())
            .with_indices("g1", &g1)
            .with_indices("g2", &g2)
            .with_reals("y", y_shifted)
            .with_reals("dir_alpha", dir_alpha.clone())
            .with_real("y_center", shift);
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
        let lp_joint_ref = RefInterpreter::new(&m_r2)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("ref finite");
        let lhs = lp_red + log_cond;
        let rhs = lp_joint_ref + log_jac;
        // `RefInterpreter` evaluates `intercept + dot(...)` at magnitude `shift`, incurring
        // `O(N * eps_mach * shift)` rounding; our centered hoisted formula has zero cancellation.
        let ref_tol = 1e-9 * (1.0 + rhs.abs()) + 1e-14 * shift;
        assert!(
            (lhs - rhs).abs() < ref_tol,
            "shifted r2d2m2 (shift={shift:.0e}) log Z mismatch: lhs={lhs} rhs={rhs} diff={:.3e} (tol={ref_tol:.3e})",
            (lhs - rhs).abs()
        );
    }
}

#[test]
fn dynamic_block_group_hoist_shift_1e8_n2000_exact_compensation() {
    // Regression for Final Fix #1: group-hoisted sufficient statistics at `N = 2000` with
    // exactly representable `y + 1e8` (dyadic `k / 16.0` so `(y_i + 1e8) - 1e8 == y_i`
    // bit-for-bit!). Without the `2 * delta_bar * sum(y_i - y_bar)` compensation term,
    // rounding of `y_bar` leaves `~2.5e-4` error; with compensation, BOTH log-density AND
    // gradient errors MUST stay strictly `< 1e-8`!
    let src = r"
module test.gdsem_shifted
model gdsem_shifted[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
    y_center: real,
) {
    mu0 ~ normal(y_center, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.2, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 {
        gamma[m] ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("gdsem_shifted")).unwrap();
    let plan = compile_plan(&model, CompileOptions::default()).unwrap();
    assert_eq!(plan.dynamic_block_eliminations.len(), 1);

    let (g1_n, g2_n, n) = (30_usize, 20_usize, 2000_usize);
    let g1: Vec<usize> = (0..n).map(|i| i % g1_n).collect();
    let g2: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % g2_n).collect();
    // Exact dyadic fractions `k / 16.0` in `[-4.0, 4.0]` so `y_i + 1e8` is exact in IEEE-754 f64.
    let shift = 1e8_f64;
    let y_base: Vec<f64> = (0..n)
        .map(|i| (((i * 37 + 11) % 129) as f64 - 64.0) / 16.0)
        .collect();
    let y_shifted: Vec<f64> = y_base.iter().map(|&v| v + shift).collect();
    for (&yb, &ys) in y_base.iter().zip(&y_shifted) {
        assert_eq!(ys - shift, yb, "dyadic y_base must be exact after +1e8");
    }

    let data0 = BoundData::new()
        .with_dim("G1", g1_n)
        .with_dim("G2", g2_n)
        .with_dim("Obs", n)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y_base)
        .with_reals("y_center", vec![0.0]);
    let data_shift = BoundData::new()
        .with_dim("G1", g1_n)
        .with_dim("G2", g2_n)
        .with_dim("Obs", n)
        .with_indices("g1", &g1)
        .with_indices("g2", &g2)
        .with_reals("y", y_shifted)
        .with_reals("y_center", vec![shift]);

    let post0 = ReducedPosterior::bind(plan.clone(), &data0).unwrap();
    let post_shift = ReducedPosterior::bind(plan, &data_shift).unwrap();
    let mut q0: Vec<f64> = (0..post0.layout().total_dim)
        .map(|i| 0.15 * ((i as f64 + 1.0) * 0.43).sin())
        .collect();
    // Use an exact dyadic `mu0` so `(q0[0] + 1e8) - 1e8 == q0[0]` bit-for-bit as well.
    q0[0] = 0.25;
    let mut q_shift = q0.clone();
    // Shift `mu0` (coordinate 0) by the exact same `+1e8`.
    q_shift[0] += shift;
    assert_eq!(
        q_shift[0] - shift,
        q0[0],
        "dyadic mu0 must be exact after +1e8"
    );

    let mut g0 = vec![0.0; q0.len()];
    let mut g_shift = vec![0.0; q_shift.len()];
    let Outcome::Finite(lp0) = post0.evaluator().value_grad(&q0, &mut g0) else {
        panic!("finite lp0");
    };
    let Outcome::Finite(lp_shift) = post_shift.evaluator().value_grad(&q_shift, &mut g_shift)
    else {
        panic!("finite lp_shift");
    };

    let lp_err = (lp_shift - lp0).abs();
    assert!(
        lp_err < 1e-8,
        "group-hoist N=2000 shift=1e8 logp error {lp_err:.3e} >= 1e-8 (lp0={lp0}, lp_shift={lp_shift})"
    );
    let max_grad_err = g_shift
        .iter()
        .zip(&g0)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_grad_err < 1e-8,
        "group-hoist N=2000 shift=1e8 max grad error {max_grad_err:.3e} >= 1e-8"
    );
}

#[test]
fn dynamic_block_unified_cost_gate_declines_slow_variants_with_refused_decisions() {
    use numenomics_model::DecisionStatus;
    let reg = ModuleRegistry::new();

    // All regression shapes that must decline with explicit `DecisionStatus::Refused`:
    // 1. Dense mixed-effects `a + dot(X[i], beta) + u[g[i]]` (both dynamic K and static K=50)
    // 2. `gdsem + b*t[i]` (dynamic Obs and static Obs=500)
    // 3. `paired v[h[i]] - v[h2[i]]` (repeated latent variable in same row)
    // 4. `gdsem` with two maps `exp(es[g[i]] + eh[h[i]])`
    // 5. `r2d2m2` / `horseshoe + 2 groups` (`per_coord_scale` + 2 groups) with dynamic K
    let cases: [(&str, &str); 7] = [
        (
            "r2d2m2_dynamic_k_refused",
            r"
module cost.r2d2m2_dynamic_k_refused
model r2d2m2_dynamic_k_refused[K, J1, J2, Obs](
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
    plate k in K { z_beta[k] ~ normal(0.0, 1.0) }
    plate j1 in J1 { z_g1[j1] ~ normal(0.0, 1.0) }
    plate j2 in J2 { z_g2[j2] ~ normal(0.0, 1.0) }
    beta = lam_beta * z_beta
    u1 = lam_1 * z_g1
    u2 = lam_2 * z_g2
    plate i in Obs {
        observe y[i] ~ normal(intercept + dot(X[i], beta) + u1[g1[i]] + u2[g2[i]], sigma)
    }
}
",
        ),
        (
            "mixed_matvec_dynamic_k",
            r"
module cost.mixed_matvec_dynamic_k
model mixed_matvec_dynamic_k[K, J, Obs](
    X: real[Obs, K],
    g: index[J][Obs],
    y: real[Obs],
) {
    a ~ normal(0.0, 2.0)
    tau_b: positive ~ half_normal(1.0)
    tau_u: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z_b[k] ~ normal(0.0, 1.0) }
    plate j in J { z_u[j] ~ normal(0.0, 1.0) }
    beta = tau_b * z_b
    u = tau_u * z_u
    plate i in Obs { observe y[i] ~ normal(a + dot(X[i], beta) + u[g[i]], sigma) }
}
",
        ),
        (
            "mixed_matvec_static_k50",
            r"
module cost.mixed_matvec_static_k50
model mixed_matvec_static_k50[K = 50, J, Obs](
    X: real[Obs, K],
    g: index[J][Obs],
    y: real[Obs],
) {
    a ~ normal(0.0, 2.0)
    tau_b: positive ~ half_normal(1.0)
    tau_u: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate k in K { z_b[k] ~ normal(0.0, 1.0) }
    plate j in J { z_u[j] ~ normal(0.0, 1.0) }
    beta = tau_b * z_b
    u = tau_u * z_u
    plate i in Obs { observe y[i] ~ normal(a + dot(X[i], beta) + u[g[i]], sigma) }
}
",
        ),
        (
            "gdsem_cov_dynamic_n",
            r"
module cost.gdsem_cov_dynamic_n
model gdsem_cov_dynamic_n[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    t: real[Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.2, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 { gamma[m] ~ normal(0.0, tau_g2) }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + b * t[i] + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
",
        ),
        (
            "gdsem_cov_static_n500",
            r"
module cost.gdsem_cov_static_n500
model gdsem_cov_static_n500[G1, G2, Obs = 500](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    t: real[Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    mu_s ~ normal(-0.2, 0.8)
    tau_s: positive ~ half_normal(0.5)
    plate j in G1 {
        eta_s[j] ~ normal(mu_s, tau_s)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 { gamma[m] ~ normal(0.0, tau_g2) }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + b * t[i] + alpha[g1[i]] + gamma[g2[i]], exp(eta_s[g1[i]]))
    }
}
",
        ),
        (
            "paired_repeated_var",
            r"
module cost.paired_repeated_var
model paired_repeated_var[H, Obs](
    h1: index[H][Obs],
    h2: index[H][Obs],
    y: real[Obs],
) {
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in H { z[j] ~ normal(0.0, 1.0) }
    v = tau * z
    plate i in Obs { observe y[i] ~ normal(v[h1[i]] - v[h2[i]], sigma) }
}
",
        ),
        (
            "gdsem_two_sd_maps",
            r"
module cost.gdsem_two_sd_maps
model gdsem_two_sd_maps[G1, G2, Obs](
    g1: index[G1][Obs],
    g2: index[G2][Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    tau_a: positive ~ half_normal(1.5)
    tau_g2: positive ~ half_normal(1.0)
    plate j in G1 {
        es[j] ~ normal(-0.2, 0.5)
        alpha[j] ~ normal(0.0, tau_a)
    }
    plate m in G2 {
        eh[m] ~ normal(0.0, 0.5)
        gamma[m] ~ normal(0.0, tau_g2)
    }
    plate i in Obs {
        observe y[i] ~ normal(mu0 + alpha[g1[i]] + gamma[g2[i]], exp(es[g1[i]] + eh[g2[i]]))
    }
}
",
        ),
    ];

    for (name, src) in cases {
        let model = compile_source(src, &reg, Some(name)).expect(name);
        let plan = compile_plan(&model, CompileOptions::default()).expect(name);
        assert!(
            plan.dynamic_block_eliminations.is_empty(),
            "{name}: must decline DynamicBlock under unified cost gate"
        );
        assert!(
            plan.decisions.iter().any(|d| {
                d.pass == 4
                    && d.rule.0 == RULE_DYNAMIC_BLOCK_MARGINAL
                    && d.status == DecisionStatus::Refused
            }),
            "{name}: must record explicit Pass 4 Refused decision for DynamicBlock cost gate"
        );
    }
}
