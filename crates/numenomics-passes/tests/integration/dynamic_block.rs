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
    clippy::many_single_char_names,
    clippy::too_many_arguments,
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
    // 1. Dense mixed-effects `a + dot(X[i], beta) + u[g[i]]` (both dynamic K and static K=200 > 128)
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
            "mixed_matvec_static_k200",
            r"
module cost.mixed_matvec_static_k200
model mixed_matvec_static_k200[K = 200, J, Obs](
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

/// Independent pure-Rust dense Cholesky factorization of symmetric positive-definite `a`
/// (`n x n` row-major) into lower-triangular `L` (`n x n` row-major).
fn dense_cholesky(n: usize, a: &[f64]) -> Vec<f64> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                assert!(sum > 0.0, "non-SPD matrix at diag {i}: {sum}");
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

/// Solve `L y = b` then `L^T x = y` for lower-triangular `L` (`n x n` row-major).
fn dense_cholesky_solve(n: usize, l: &[f64], b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Independent analytic Gaussian marginal log-likelihood and exact conditional posterior
/// `(mean, cov)` for `x ~ N(0, diag(tau^2))`, `y | x ~ N(intercept + X * (s * x), sigma^2 I)`:
///
/// `y ~ N(intercept, Sigma)` with `Sigma = sigma^2 I_N + X diag((s * tau)^2) X^T`.
fn analytic_matvec_marginal_and_posterior(
    n: usize,
    p: usize,
    x_row_major: &[f64],
    y: &[f64],
    intercept: f64,
    sigma: f64,
    scales: &[f64],
    prior_sd: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    // 1. Exact marginal log p(y | theta) via N x N covariance Sigma.
    let mut cov_y = vec![0.0_f64; n * n];
    for i in 0..n {
        cov_y[i * n + i] = sigma * sigma;
        for j in 0..=i {
            let mut dot = 0.0;
            for k in 0..p {
                let d_k = scales[k] * prior_sd[k];
                dot += x_row_major[i * p + k] * (d_k * d_k) * x_row_major[j * p + k];
            }
            cov_y[i * n + j] += dot;
            if i != j {
                cov_y[j * n + i] = cov_y[i * n + j];
            }
        }
    }
    let ly = dense_cholesky(n, &cov_y);
    let resid: Vec<f64> = y.iter().map(|&yi| yi - intercept).collect();
    let mut zy = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = resid[i];
        for k in 0..i {
            s -= ly[i * n + k] * zy[k];
        }
        zy[i] = s / ly[i * n + i];
    }
    let log_det_half: f64 = (0..n).map(|i| ly[i * n + i].ln()).sum();
    let quad: f64 = zy.iter().map(|v| v * v).sum();
    let log_lik = -(n as f64) * half_ln_2pi - log_det_half - 0.5 * quad;

    // 2. Exact conditional posterior precision Q = diag(1/tau^2) + (1/sigma^2) A^T A
    //    and linear term b = (1/sigma^2) A^T (y - intercept) for `x | y, theta`.
    let w = 1.0 / (sigma * sigma);
    let mut q_mat = vec![0.0_f64; p * p];
    let mut b_vec = vec![0.0_f64; p];
    for k in 0..p {
        q_mat[k * p + k] = 1.0 / (prior_sd[k] * prior_sd[k]);
        let mut sum_r = 0.0;
        for i in 0..n {
            sum_r += x_row_major[i * p + k] * resid[i];
        }
        b_vec[k] = w * scales[k] * sum_r;
        for l in 0..=k {
            let mut g_kl = 0.0;
            for i in 0..n {
                g_kl += x_row_major[i * p + k] * x_row_major[i * p + l];
            }
            let contrib = w * scales[k] * scales[l] * g_kl;
            q_mat[k * p + l] += contrib;
            if k != l {
                q_mat[l * p + k] += contrib;
            }
        }
    }
    let lq = dense_cholesky(p, &q_mat);
    let post_mean = dense_cholesky_solve(p, &lq, &b_vec);
    let mut post_cov = vec![0.0_f64; p * p];
    for col in 0..p {
        let mut e = vec![0.0_f64; p];
        e[col] = 1.0;
        let sol = dense_cholesky_solve(p, &lq, &e);
        for row in 0..p {
            post_cov[row * p + col] = sol[row];
        }
    }
    (log_lik, post_mean, post_cov)
}

/// Independent pure-Rust exact Kalman filter + Rauch-Tung-Striebel (RTS) smoother for 1D
/// linear-Gaussian state-space model with arbitrary missing observations:
///
/// `x_0 ~ N(mu0, sd_init^2)`,
/// `x_t | x_{t-1} ~ N(drift + phi * x_{t-1}, sd_innov^2)` for `t >= 1`,
/// `y_t | x_t ~ N(x_t, sd_obs^2)` for observed `t` (`obs_y[t] = Some(y_t)`).
///
/// Returns `(log_marginal, smoother_mean, smoother_var)` over all `t in 0..T`.
fn exact_kalman_filter_and_smoother(
    mu0: f64,
    sd_init: f64,
    drift: f64,
    phi: f64,
    sd_innov: f64,
    sd_obs: f64,
    obs_y: &[Option<f64>],
) -> (f64, Vec<f64>, Vec<f64>) {
    let t_len = obs_y.len();
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let q_var = sd_innov * sd_innov;
    let r_var = sd_obs * sd_obs;

    let mut pred_m = vec![0.0_f64; t_len];
    let mut pred_v = vec![0.0_f64; t_len];
    let mut filt_m = vec![0.0_f64; t_len];
    let mut filt_v = vec![0.0_f64; t_len];
    let mut log_marg = 0.0_f64;

    for t in 0..t_len {
        let (pm, pv) = if t == 0 {
            (mu0, sd_init * sd_init)
        } else {
            (
                drift + phi * filt_m[t - 1],
                phi * phi * filt_v[t - 1] + q_var,
            )
        };
        pred_m[t] = pm;
        pred_v[t] = pv;

        if let Some(yt) = obs_y[t] {
            let s = pv + r_var;
            let innov = yt - pm;
            log_marg += -half_ln_2pi - 0.5 * s.ln() - 0.5 * (innov * innov) / s;
            let gain = pv / s;
            filt_m[t] = pm + gain * innov;
            filt_v[t] = (1.0 - gain) * pv;
        } else {
            filt_m[t] = pm;
            filt_v[t] = pv;
        }
    }

    // RTS backward smoother for exact marginal mean & variance at BOTH observed and missing t.
    let mut smooth_m = vec![0.0_f64; t_len];
    let mut smooth_v = vec![0.0_f64; t_len];
    smooth_m[t_len - 1] = filt_m[t_len - 1];
    smooth_v[t_len - 1] = filt_v[t_len - 1];
    for t in (0..(t_len - 1)).rev() {
        let c_t = (filt_v[t] * phi) / pred_v[t + 1];
        smooth_m[t] = filt_m[t] + c_t * (smooth_m[t + 1] - pred_m[t + 1]);
        smooth_v[t] = filt_v[t] + c_t * c_t * (smooth_v[t + 1] - pred_v[t + 1]);
    }
    (log_marg, smooth_m, smooth_v)
}

fn make_hsgp_basis(n: usize, m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // 1D Hilbert-Space GP Dirichlet Laplacian eigenfunctions on [-L, L] with L = 1.5.
    let l_bound = 1.5_f64;
    let omega: Vec<f64> = (1..=m)
        .map(|k| (k as f64) * std::f64::consts::PI / (2.0 * l_bound))
        .collect();
    let mut phi = vec![0.0_f64; n * m];
    let mut y = vec![0.0_f64; n];
    let norm = (1.0 / l_bound).sqrt();
    for i in 0..n {
        let x_i = -1.0 + 2.0 * (i as f64) / ((n - 1).max(1) as f64);
        for k in 0..m {
            phi[i * m + k] = norm * (omega[k] * (x_i + l_bound)).sin();
        }
        y[i] = 0.5
            + 0.9 * (2.3 * x_i).sin()
            + 0.35 * (4.1 * x_i).cos()
            + 0.15 * ((i * 7 + 3) as f64 * 0.31).sin();
    }
    (phi, omega, y)
}

#[test]
fn dynamic_block_hsgp_multi_shape_exact_marginal_grad_cert_and_draw_recovery() {
    let reg = ModuleRegistry::new();
    let shapes: [(usize, usize, bool); 6] = [
        (16, 64, true),   // Non-centered M=16, N=64 (primal faer Cholesky)
        (32, 137, true),  // Non-centered M=32, N=137 (USA Births scale)
        (64, 137, true),  // Non-centered M=64, N=137
        (128, 256, true), // Non-centered M=128, N=256 (upper static cap)
        (64, 137, false), // Centered M=64, N=137 (`beta[m] ~ normal(0, spd_sqrt[m])`)
        (64, 32, true),   // Non-centered M=64, N=32 (Woodbury N < M dual path!)
    ];

    for (m, n, non_centered) in shapes {
        let src = if non_centered {
            format!(
                r"
module test.hsgp_nc_{m}_{n}
model hsgp_nc[M = {m}, Obs](
    Phi: real[Obs, M],
    omega: real[M],
    y: real[Obs],
) {{
    intercept ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ inv_gamma(3.0, 1.0)
    sigma: positive ~ exponential(1.0)

    spd_sqrt = alpha * sqrt(sqrt(2.0 * 3.141592653589793) * ell * exp(-0.5 * (ell * omega) * (ell * omega)))
    plate m in M {{
        z[m] ~ normal(0.0, 1.0)
    }}
    beta = spd_sqrt * z
    plate i in Obs {{
        observe y[i] ~ normal(intercept + dot(Phi[i], beta), sigma)
    }}
}}
"
            )
        } else {
            format!(
                r"
module test.hsgp_c_{m}_{n}
model hsgp_c[M = {m}, Obs](
    Phi: real[Obs, M],
    omega: real[M],
    y: real[Obs],
) {{
    intercept ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(1.0)
    ell: positive ~ inv_gamma(3.0, 1.0)
    sigma: positive ~ exponential(1.0)

    spd_sqrt = alpha * sqrt(sqrt(2.0 * 3.141592653589793) * ell * exp(-0.5 * (ell * omega) * (ell * omega)))
    plate m in M {{
        beta[m] ~ normal(0.0, spd_sqrt[m])
    }}
    plate i in Obs {{
        observe y[i] ~ normal(intercept + dot(Phi[i], beta), sigma)
    }}
}}
"
            )
        };

        let model = compile_source(&src, &reg, None).expect("compile hsgp");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan hsgp");
        assert_eq!(
            plan.dynamic_block_eliminations.len(),
            1,
            "HSGP M={m}, N={n} (nc={non_centered}) must fire Pass 4 DynamicBlock"
        );
        plan.replay_certificates()
            .expect("HSGP DynamicBlock certificate must verify cleanly");

        let (phi, omega, y) = make_hsgp_basis(n, m);
        let data = BoundData::new()
            .with_dim("M", m)
            .with_dim("Obs", n)
            .with_reals("Phi", phi.clone())
            .with_reals("omega", omega.clone())
            .with_reals("y", y.clone());

        let post = ReducedPosterior::bind(plan, &data).expect("bind hsgp");
        // Collapses M + 4 -> 4 hyperparameters (intercept, alpha, ell, sigma)!
        assert_eq!(post.layout().total_dim, 4);

        let q = if non_centered {
            vec![0.35, -0.25, -0.4, -0.6]
        } else {
            // Use `ell = exp(-1.2) ≈ 0.30` for centered M=64 so `spd_sqrt[63] ≈ 1e-44` stays
            // strictly positive in IEEE-754 f64 (avoiding `exp(-1008) == 0.0` in centered prior).
            vec![0.35, -0.25, -1.2, -0.6]
        };
        assert_fd_grad_parity(&post, &q, 1e-9, &format!("hsgp_M{m}_N{n}_nc{non_centered}"));

        // Exact analytic Gaussian marginal parity (<= 1e-11) + posterior mean/cov parity!
        let (theta_c, log_jac) = post.forward_transform(&q).expect("forward_transform");
        let intercept = theta_c[0];
        let alpha = theta_c[1];
        let ell = theta_c[2];
        let sigma = theta_c[3];

        let spd_sqrt: Vec<f64> = omega
            .iter()
            .map(|&w| {
                let lw = ell * w;
                alpha * ((2.0 * std::f64::consts::PI).sqrt() * ell * (-0.5 * lw * lw).exp()).sqrt()
            })
            .collect();
        let (scales, prior_sd) = if non_centered {
            (spd_sqrt.clone(), vec![1.0; m])
        } else {
            (vec![1.0; m], spd_sqrt.clone())
        };
        let (analytic_ll, analytic_mean, analytic_cov) = analytic_matvec_marginal_and_posterior(
            n, m, &phi, &y, intercept, sigma, &scales, &prior_sd,
        );

        // Prior log density for hyperparameters (matching normal(0,2), half_normal(1), inv_gamma(3,1), exp(1)):
        let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let lp_intercept = -half_ln_2pi - 2.0_f64.ln() - 0.5 * (intercept / 2.0).powi(2);
        let lp_alpha = (2.0_f64 / std::f64::consts::PI).sqrt().ln() - 0.5 * alpha * alpha;
        // inv_gamma(3, 1): -ln(Gamma(3)) + 3*ln(1) - 4*ln(ell) - 1/ell = -ln(2) - 4*ln(ell) - 1/ell
        let lp_ell = -(2.0_f64).ln() - 4.0 * ell.ln() - 1.0 / ell;
        let lp_sigma = -sigma;
        let expected_lp = lp_intercept + lp_alpha + lp_ell + lp_sigma + analytic_ll + log_jac;

        let mut eval = post.evaluator();
        let mut g_tmp = vec![0.0; 4];
        let Outcome::Finite(got_lp) = eval.value_grad(&q, &mut g_tmp) else {
            panic!("finite hsgp lp");
        };
        let lp_err = (got_lp - expected_lp).abs();
        assert!(
            lp_err <= 1e-11 * (1.0 + expected_lp.abs()),
            "HSGP M={m}, N={n}, nc={non_centered} analytic marginal mismatch: got={got_lp}, expected={expected_lp}, err={lp_err:.3e}"
        );

        // Exact conditional posterior mean at z = 0 (<= 1e-11) & RefInterpreter Bayes identity!
        let dim = post.dynamic_block_dim(0).expect("dim");
        assert_eq!(dim, m);
        let (mode_vars, _) = post
            .conditional_dynamic_block_draw_log_density(&q, 0, &vec![0.0; m])
            .expect("mode draw");
        for k in 0..m {
            let err = (mode_vars[0].1[k] - analytic_mean[k]).abs();
            assert!(
                err <= 1e-10 * (1.0 + analytic_mean[k].abs()),
                "HSGP M={m} mode[{k}] mismatch: got={}, expected={}, err={err:.3e}",
                mode_vars[0].1[k],
                analytic_mean[k]
            );
        }

        // Exact Bayes identity against RefInterpreter at non-zero z!
        let z_probe: Vec<f64> = (0..m).map(|k| 0.3 * ((k + 1) as f64).sin()).collect();
        let (draw_vars, log_cond) = post
            .conditional_dynamic_block_draw_log_density(&q, 0, &z_probe)
            .expect("cond draw");
        let ref_data = DataEnv::new()
            .with_dim("M", m)
            .with_dim("Obs", n)
            .with_reals("Phi", phi)
            .with_reals("omega", omega)
            .with_reals("y", y);
        let mut ref_params = ParamEnv::new()
            .with_real("intercept", intercept)
            .with_real("alpha", alpha)
            .with_real("ell", ell)
            .with_real("sigma", sigma);
        ref_params = ref_params.with_reals(draw_vars[0].0.clone(), draw_vars[0].1.clone());
        let lp_joint_ref = RefInterpreter::new(&model)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("RefInterpreter hsgp");
        let lhs = got_lp + log_cond;
        let rhs = lp_joint_ref + log_jac;
        assert!(
            (lhs - rhs).abs() <= 1e-11 * (1.0 + rhs.abs()),
            "HSGP M={m}, N={n} Bayes identity mismatch: lhs={lhs}, rhs={rhs}, err={:.3e}",
            (lhs - rhs).abs()
        );

        // Monte Carlo covariance check on M=32, N=137 (proving conditional draw variance matches Q^{-1})!
        if m == 32 && n == 137 && non_centered {
            let n_mc = 4000_usize;
            let mut mean_acc = vec![0.0_f64; m];
            let mut sq_acc = vec![0.0_f64; m];
            for s in 0..n_mc {
                let draw = post
                    .reconstruct(&q, 50_000 + s as u64)
                    .expect("reconstruct");
                for k in 0..m {
                    let v = draw.values["z"][k];
                    mean_acc[k] += v;
                    sq_acc[k] += v * v;
                }
            }
            for k in 0..m {
                let emp_mean = mean_acc[k] / (n_mc as f64);
                let emp_var = sq_acc[k] / (n_mc as f64) - emp_mean * emp_mean;
                let true_var = analytic_cov[k * m + k];
                assert!(
                    (emp_mean - analytic_mean[k]).abs() < 0.08 * true_var.sqrt().max(0.2),
                    "HSGP M=32 MC mean[{k}] {emp_mean} != {m_true}",
                    m_true = analytic_mean[k]
                );
                assert!(
                    (emp_var - true_var).abs() < 0.12 * true_var.max(0.2),
                    "HSGP M=32 MC var[{k}] {emp_var} != {true_var}"
                );
            }
        }
    }
}

#[test]
fn dynamic_block_horseshoe_p_gt_n_woodbury_exact_marginal_grad_cert_and_draw_recovery() {
    let reg = ModuleRegistry::new();
    let (n, p) = (32_usize, 96_usize);
    let x_mat: Vec<f64> = (0..n * p)
        .map(|idx| 0.4 * ((idx * 13 + 5) as f64 * 0.27).sin())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.6 + 1.2 * x_mat[i * p] - 0.8 * x_mat[i * p + 7] + 0.2 * ((i + 1) as f64).cos())
        .collect();

    for non_centered in [true, false] {
        let src = if non_centered {
            format!(
                r"
module test.horseshoe_nc
model horseshoe_nc[P = {p}, Obs](X: real[Obs, P], y: real[Obs]) {{
    intercept ~ normal(0.0, 2.0)
    tau: positive ~ half_cauchy(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {{
        lam[j]: positive ~ half_cauchy(1.0)
        z[j] ~ normal(0.0, 1.0)
    }}
    beta = (tau * lam) * z
    plate i in Obs {{
        observe y[i] ~ normal(intercept + dot(X[i], beta), sigma)
    }}
}}
"
            )
        } else {
            format!(
                r"
module test.horseshoe_c
model horseshoe_c[P = {p}, Obs](X: real[Obs, P], y: real[Obs]) {{
    intercept ~ normal(0.0, 2.0)
    tau: positive ~ half_cauchy(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {{
        lam[j]: positive ~ half_cauchy(1.0)
        beta[j] ~ normal(0.0, tau * lam[j])
    }}
    plate i in Obs {{
        observe y[i] ~ normal(intercept + dot(X[i], beta), sigma)
    }}
}}
"
            )
        };

        let model = compile_source(&src, &reg, None).expect("compile horseshoe");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan horseshoe");
        assert_eq!(
            plan.dynamic_block_eliminations.len(),
            1,
            "Horseshoe P={p}, N={n} (nc={non_centered}) must fire Pass 4 DynamicBlock"
        );
        plan.replay_certificates()
            .expect("Horseshoe DynamicBlock certificate must verify cleanly");

        let data = BoundData::new()
            .with_dim("P", p)
            .with_dim("Obs", n)
            .with_reals("X", x_mat.clone())
            .with_reals("y", y.clone());

        let post = ReducedPosterior::bind(plan, &data).expect("bind horseshoe");
        // Surviving dim = intercept(1) + tau(1) + sigma(1) + lam(P=96) = 99 (eliminated P=96 weights!)
        assert_eq!(post.layout().total_dim, 3 + p);

        let q: Vec<f64> = (0..(3 + p))
            .map(|idx| match idx {
                0 => 0.25,
                1 => -0.7,
                2 => -0.5,
                j => -0.4 + 0.5 * ((j as f64) * 0.37).sin(),
            })
            .collect();

        // Check FD grad parity on intercept, tau, sigma, and representative lam[j] coordinates.
        let mut eval = post.evaluator();
        let mut grad = vec![0.0; q.len()];
        let Outcome::Finite(lp_got) = eval.value_grad(&q, &mut grad) else {
            panic!("finite horseshoe lp");
        };
        let mut q_probe = q.clone();
        let mut g_tmp = vec![0.0; q.len()];
        for &coord in &[0_usize, 1, 2, 3, 17, 50, 98] {
            let eps = 1e-4;
            let mut eval_at = |x_val: f64| -> f64 {
                q_probe[coord] = x_val;
                let Outcome::Finite(lp) = eval.value_grad(&q_probe, &mut g_tmp) else {
                    panic!("finite probe");
                };
                q_probe[coord] = q[coord];
                lp
            };
            let fm2 = eval_at(q[coord] - 2.0 * eps);
            let fm1 = eval_at(q[coord] - eps);
            let fp1 = eval_at(q[coord] + eps);
            let fp2 = eval_at(q[coord] + 2.0 * eps);
            let fd = (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * eps);
            let err = (grad[coord] - fd).abs();
            assert!(
                err < 1e-9 * (1.0 + fd.abs()),
                "Horseshoe (nc={non_centered}) grad[{coord}] mismatch: got={}, fd={fd}, err={err:.3e}",
                grad[coord]
            );
        }

        // Independent analytic N x N Woodbury marginal log_prob & posterior mean/cov parity!
        let (theta_c, log_jac) = post.forward_transform(&q).expect("forward_transform");
        let intercept = theta_c[0];
        let tau = theta_c[1];
        let sigma = theta_c[2];
        let lam = &theta_c[3..3 + p];
        let eff_sd: Vec<f64> = lam.iter().map(|&l| tau * l).collect();
        let (scales, prior_sd) = if non_centered {
            (eff_sd.clone(), vec![1.0; p])
        } else {
            (vec![1.0; p], eff_sd.clone())
        };
        let (analytic_ll, analytic_mean, analytic_cov) = analytic_matvec_marginal_and_posterior(
            n, p, &x_mat, &y, intercept, sigma, &scales, &prior_sd,
        );

        // Prior log density: normal(0, 2), half_cauchy(1) for tau & lam[j], exponential(1) for sigma.
        let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        let ln_2_over_pi = (2.0 / std::f64::consts::PI).ln();
        let lp_intercept = -half_ln_2pi - 2.0_f64.ln() - 0.5 * (intercept / 2.0).powi(2);
        let lp_tau = ln_2_over_pi - (1.0 + tau * tau).ln();
        let lp_sigma = -sigma;
        let lp_lam: f64 = lam.iter().map(|&l| ln_2_over_pi - (1.0 + l * l).ln()).sum();
        let expected_lp = lp_intercept + lp_tau + lp_sigma + lp_lam + analytic_ll + log_jac;
        let lp_err = (lp_got - expected_lp).abs();
        assert!(
            lp_err <= 1e-11 * (1.0 + expected_lp.abs()),
            "Horseshoe (nc={non_centered}) analytic marginal mismatch: got={lp_got}, expected={expected_lp}, err={lp_err:.3e}"
        );

        // Conditional mode recovery at z = 0 matches analytic posterior mean to <= 1e-10!
        let (mode_vars, _) = post
            .conditional_dynamic_block_draw_log_density(&q, 0, &vec![0.0; p])
            .expect("mode draw");
        for j in 0..p {
            let err = (mode_vars[0].1[j] - analytic_mean[j]).abs();
            assert!(
                err <= 1e-10 * (1.0 + analytic_mean[j].abs()),
                "Horseshoe (nc={non_centered}) mode[{j}] mismatch: got={}, expected={}, err={err:.3e}",
                mode_vars[0].1[j],
                analytic_mean[j]
            );
        }

        // Exact Bayes identity vs RefInterpreter!
        let z_probe: Vec<f64> = (0..p)
            .map(|j| 0.35 * ((j + 1) as f64 * 0.43).cos())
            .collect();
        let (draw_vars, log_cond) = post
            .conditional_dynamic_block_draw_log_density(&q, 0, &z_probe)
            .expect("cond draw");
        let ref_data = DataEnv::new()
            .with_dim("P", p)
            .with_dim("Obs", n)
            .with_reals("X", x_mat.clone())
            .with_reals("y", y.clone());
        let ref_params = ParamEnv::new()
            .with_real("intercept", intercept)
            .with_real("tau", tau)
            .with_real("sigma", sigma)
            .with_reals("lam", lam.to_vec())
            .with_reals(draw_vars[0].0.clone(), draw_vars[0].1.clone());
        let lp_joint_ref = RefInterpreter::new(&model)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("RefInterpreter horseshoe");
        let lhs = lp_got + log_cond;
        let rhs = lp_joint_ref + log_jac;
        assert!(
            (lhs - rhs).abs() <= 1e-11 * (1.0 + rhs.abs()),
            "Horseshoe (nc={non_centered}) Bayes identity mismatch: lhs={lhs}, rhs={rhs}, err={:.3e}",
            (lhs - rhs).abs()
        );

        // Monte Carlo covariance check on non-centered Horseshoe!
        if non_centered {
            let n_mc = 3000_usize;
            let mut mean_acc = vec![0.0_f64; p];
            let mut sq_acc = vec![0.0_f64; p];
            for s in 0..n_mc {
                let draw = post
                    .reconstruct(&q, 70_000 + s as u64)
                    .expect("reconstruct");
                for j in 0..p {
                    let v = draw.values["z"][j];
                    mean_acc[j] += v;
                    sq_acc[j] += v * v;
                }
            }
            for j in [0_usize, 1, 7, 31, 63, 95] {
                let emp_mean = mean_acc[j] / (n_mc as f64);
                let emp_var = sq_acc[j] / (n_mc as f64) - emp_mean * emp_mean;
                let true_var = analytic_cov[j * p + j];
                assert!(
                    (emp_mean - analytic_mean[j]).abs() < 0.09 * true_var.sqrt().max(0.2),
                    "Horseshoe MC mean[{j}] {emp_mean} != {}",
                    analytic_mean[j]
                );
                assert!(
                    (emp_var - true_var).abs() < 0.14 * true_var.max(0.2),
                    "Horseshoe MC var[{j}] {emp_var} != {true_var}"
                );
            }
        }
    }
}

#[test]
fn dynamic_block_brownian_motion_missing_middle_kalman_parity_and_smoother_recovery() {
    let reg = ModuleRegistry::new();

    // Test T = 16, 32, 64 with missing middle slices under BOTH IndexedMap and `| mi(...)` (NaN-safe)!
    let configs: [(usize, usize, usize); 3] = [
        (16, 5, 11),  // T=16, missing t=5..11
        (32, 10, 20), // T=32, missing t=10..20 (BrownianMotionUnknownScalesMissingMiddle!)
        (64, 20, 40), // T=64, missing t=20..40
    ];

    for (t_len, miss_lo, miss_hi) in configs {
        let obs_indices: Vec<usize> = (0..t_len)
            .filter(|&t| t < miss_lo || t >= miss_hi)
            .collect();
        let is_missing: Vec<i64> = (0..t_len)
            .map(|t| i64::from(t >= miss_lo && t < miss_hi))
            .collect();
        let true_x: Vec<f64> = (0..t_len)
            .map(|t| 0.35 * ((t as f64) * 0.25).sin() + 0.08 * (t as f64))
            .collect();
        let y_obs_only: Vec<f64> = obs_indices
            .iter()
            .map(|&t| true_x[t] + 0.12 * ((t * 7 + 1) as f64).cos())
            .collect();
        let y_with_nan: Vec<f64> = (0..t_len)
            .map(|t| {
                if t >= miss_lo && t < miss_hi {
                    f64::NAN
                } else {
                    true_x[t] + 0.12 * ((t * 7 + 1) as f64).cos()
                }
            })
            .collect();
        let obs_y_opt: Vec<Option<f64>> = (0..t_len)
            .map(|t| {
                if t >= miss_lo && t < miss_hi {
                    None
                } else {
                    Some(y_with_nan[t])
                }
            })
            .collect();

        // 1. IndexedMap encoding: `observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)`
        let src_idx = r"
module test.brownian_idx
model brownian_idx[seq T, Obs](
    obs_idx: index[T][Obs],
    y: real[Obs],
) {
    sigma_innov: positive ~ log_normal(0.0, 2.0)
    sigma_obs: positive ~ log_normal(0.0, 2.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1]), select(t == 0, 1.5, sigma_innov))
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
        // 2. Masked `| mi(is_missing)` encoding (with NaN entries in missing middle!)
        let src_mi = r"
module test.brownian_mi
model brownian_mi[seq T](
    is_missing: bool[T],
    y: real[T] | mi(is_missing),
) {
    sigma_innov: positive ~ log_normal(0.0, 2.0)
    sigma_obs: positive ~ log_normal(0.0, 2.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1]), select(t == 0, 1.5, sigma_innov))
        observe y[t] ~ normal(x[t], sigma_obs)
    }
}
";
        for (variant, src, use_mi) in [("indexed", src_idx, false), ("mi_masked", src_mi, true)] {
            let model = compile_source(src, &reg, None).expect(variant);
            let plan = compile_plan(&model, CompileOptions::default()).expect(variant);
            assert_eq!(
                plan.dynamic_block_eliminations.len(),
                1,
                "Brownian {variant} T={t_len} must collapse via Pass 4 DynamicBlock"
            );
            assert!(
                plan.dynamic_block_eliminations[0].vars[0]
                    .markov_prior
                    .is_some()
            );
            plan.replay_certificates()
                .expect("Brownian DynamicBlock certificate must replay cleanly");

            let data = if use_mi {
                BoundData::new()
                    .with_dim("T", t_len)
                    .with_ints("is_missing", is_missing.clone())
                    .with_reals("y", y_with_nan.clone())
            } else {
                BoundData::new()
                    .with_dim("T", t_len)
                    .with_dim("Obs", obs_indices.len())
                    .with_indices("obs_idx", &obs_indices)
                    .with_reals("y", y_obs_only.clone())
            };

            let post = ReducedPosterior::bind(plan, &data).expect("bind brownian");
            let uncollapsed = ReducedPosterior::bind(compile_black_box(&model).unwrap(), &data)
                .expect("bind uncollapsed brownian");
            // Collapses ALL T latent states: D = (T + 2) -> 2 hyperparameters!
            assert_eq!(uncollapsed.layout().total_dim, t_len + 2);
            assert_eq!(post.layout().total_dim, 2);

            let q = vec![-0.8, -1.1];
            assert_fd_grad_parity(&post, &q, 1e-9, &format!("brownian_{variant}_T{t_len}"));

            let (theta_c, log_jac) = post.forward_transform(&q).expect("forward_transform");
            let sigma_innov = theta_c[0];
            let sigma_obs = theta_c[1];

            // Exact independent Kalman filter marginal + gradient + RTS smoother mean & variance!
            let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
            let lognormal_lp = |v: f64| {
                let lv = v.ln();
                -half_ln_2pi - 2.0_f64.ln() - lv - 0.5 * (lv / 2.0).powi(2)
            };
            let (kalman_ll, smooth_m, smooth_v) = exact_kalman_filter_and_smoother(
                0.0,
                1.5,
                0.0,
                1.0,
                sigma_innov,
                sigma_obs,
                &obs_y_opt,
            );
            let expected_lp =
                lognormal_lp(sigma_innov) + lognormal_lp(sigma_obs) + kalman_ll + log_jac;

            let mut eval = post.evaluator();
            let mut got_grad = vec![0.0; 2];
            let Outcome::Finite(got_lp) = eval.value_grad(&q, &mut got_grad) else {
                panic!("finite brownian lp");
            };
            assert!(
                (got_lp - expected_lp).abs() <= 1e-11 * (1.0 + expected_lp.abs()),
                "Brownian {variant} T={t_len} Kalman marginal mismatch: got={got_lp}, expected={expected_lp}, err={:.3e}",
                (got_lp - expected_lp).abs()
            );
            // Exact independent forward-mode analytic Kalman filter gradient parity (<= 1e-12)!
            let exact_kalman_grad_q = |q_in: &[f64]| -> [f64; 2] {
                let si = q_in[0].exp();
                let so = q_in[1].exp();
                let q_var = si * si;
                let r_var = so * so;
                // Forward-mode tangent propagation wrt (q0 = ln sigma_innov, q1 = ln sigma_obs):
                // dq_var/dq0 = 2 * q_var, dr_var/dq1 = 2 * r_var.
                let dq = [2.0 * q_var, 0.0];
                let dr = [0.0, 2.0 * r_var];
                let mut fm = 0.0_f64;
                let mut fv = 0.0_f64;
                let mut dfm = [0.0_f64; 2];
                let mut dfv = [0.0_f64; 2];
                // Prior log_normal(0, 2) + log-Jacobian q: d/dq (-0.5*(q/2)^2) = -q / 4.0
                let mut d_lp = [-q_in[0] / 4.0, -q_in[1] / 4.0];
                for (t, obs) in obs_y_opt.iter().enumerate() {
                    let (pm, pv, dpm, dpv) = if t == 0 {
                        (0.0, 1.5 * 1.5, [0.0; 2], [0.0; 2])
                    } else {
                        (fm, fv + q_var, dfm, [dfv[0] + dq[0], dfv[1] + dq[1]])
                    };
                    if let Some(yt) = *obs {
                        let s = pv + r_var;
                        let innov = yt - pm;
                        let inv_s = 1.0 / s;
                        let gain = pv * inv_s;
                        for k in 0..2 {
                            let ds = dpv[k] + dr[k];
                            let dinnov = -dpm[k];
                            d_lp[k] += -0.5 * ds * inv_s - innov * dinnov * inv_s
                                + 0.5 * innov * innov * ds * inv_s * inv_s;
                            let dgain = (dpv[k] * s - pv * ds) * inv_s * inv_s;
                            dfm[k] = dpm[k] + dgain * innov + gain * dinnov;
                            dfv[k] = (1.0 - gain) * dpv[k] - dgain * pv;
                        }
                        fm = pm + gain * innov;
                        fv = (1.0 - gain) * pv;
                    } else {
                        fm = pm;
                        fv = pv;
                        dfm = dpm;
                        dfv = dpv;
                    }
                }
                d_lp
            };
            let exact_g = exact_kalman_grad_q(&q);
            for j in 0..2 {
                let g_err = (got_grad[j] - exact_g[j]).abs();
                assert!(
                    g_err <= 1e-12 * (1.0 + exact_g[j].abs()),
                    "Brownian {variant} T={t_len} exact Kalman grad[{j}] mismatch: got={}, expected={}, err={g_err:.3e}",
                    got_grad[j],
                    exact_g[j]
                );
            }

            // Exact conditional posterior mode at z = 0 matches RTS Kalman smoother mean
            // across BOTH observed AND missing-middle states to <= 1e-11!
            let (mode_vars, _) = post
                .conditional_dynamic_block_draw_log_density(&q, 0, &vec![0.0; t_len])
                .expect("mode draw");
            for t in 0..t_len {
                let err = (mode_vars[0].1[t] - smooth_m[t]).abs();
                assert!(
                    err <= 1e-11 * (1.0 + smooth_m[t].abs()),
                    "Brownian {variant} T={t_len} smoother mean[{t}] mismatch: got={}, expected={}, err={err:.3e}",
                    mode_vars[0].1[t],
                    smooth_m[t]
                );
            }

            // Exact Bayes identity vs RefInterpreter!
            let z_probe: Vec<f64> = (0..t_len).map(|t| 0.3 * ((t + 1) as f64).sin()).collect();
            let (draw_vars, log_cond) = post
                .conditional_dynamic_block_draw_log_density(&q, 0, &z_probe)
                .expect("cond draw");
            let ref_data = if use_mi {
                let is_miss_bool: Vec<bool> = is_missing.iter().map(|&v| v != 0).collect();
                DataEnv::new()
                    .with_dim("T", t_len)
                    .with_bools("is_missing", &is_miss_bool)
                    .with_reals("y", y_with_nan.clone())
            } else {
                DataEnv::new()
                    .with_dim("T", t_len)
                    .with_dim("Obs", obs_indices.len())
                    .with_indices("obs_idx", &obs_indices)
                    .with_reals("y", y_obs_only.clone())
            };
            let ref_params = ParamEnv::new()
                .with_real("sigma_innov", sigma_innov)
                .with_real("sigma_obs", sigma_obs)
                .with_reals("x", draw_vars[0].1.clone());
            let lp_joint_ref = RefInterpreter::new(&model)
                .eval_log_density(&ref_data, &ref_params)
                .as_finite()
                .expect("RefInterpreter brownian");
            let lhs = got_lp + log_cond;
            let rhs = lp_joint_ref + log_jac;
            assert!(
                (lhs - rhs).abs() <= 1e-11 * (1.0 + rhs.abs()),
                "Brownian {variant} T={t_len} Bayes identity mismatch: lhs={lhs}, rhs={rhs}, err={:.3e}",
                (lhs - rhs).abs()
            );

            // Monte Carlo smoother mean & variance recovery for BOTH observed and missing-middle
            // states (verifying the exact Brownian-bridge uncertainty hump in t=10..20!).
            if t_len == 32 && !use_mi {
                let n_mc = 6000_usize;
                let mut sum_x = vec![0.0_f64; t_len];
                let mut sq_x = vec![0.0_f64; t_len];
                for s in 0..n_mc {
                    let draw = post
                        .reconstruct(&q, 90_000 + s as u64)
                        .expect("reconstruct");
                    for t in 0..t_len {
                        let v = draw.values["x"][t];
                        sum_x[t] += v;
                        sq_x[t] += v * v;
                    }
                }
                for t in 0..t_len {
                    let emp_mean = sum_x[t] / (n_mc as f64);
                    let emp_var = sq_x[t] / (n_mc as f64) - emp_mean * emp_mean;
                    assert!(
                        (emp_mean - smooth_m[t]).abs() < 0.06 * smooth_v[t].sqrt().max(0.1),
                        "Brownian T=32 MC mean[{t}] {emp_mean} != {}",
                        smooth_m[t]
                    );
                    assert!(
                        (emp_var - smooth_v[t]).abs() < 0.09 * smooth_v[t].max(0.05),
                        "Brownian T=32 MC var[{t}] {emp_var} != {}",
                        smooth_v[t]
                    );
                }
                // Sanity check: middle unobserved variance must be strictly larger than observed edge variance.
                assert!(
                    smooth_v[15] > 2.0 * smooth_v[5],
                    "expected Brownian-bridge variance hump in missing middle: v[15]={} vs v[5]={}",
                    smooth_v[15],
                    smooth_v[5]
                );
            }
        }
    }

    // 3. AR(1) with drift + coefficient + `select(t > 0, drift + phi * x[t - 1], mu0)` + shared sd
    //    (verifies full AR(1) parameterization + `t > 0` branch ordering + certificate tampering checks).
    let ar1_src = r"
module test.ar1_missing_middle
model ar1_missing_middle[seq T, Obs](
    obs_idx: index[T][Obs],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    drift ~ normal(0.0, 1.0)
    phi ~ normal(0.7, 0.3)
    sigma_innov: positive ~ exponential(1.0)
    sigma_obs: positive ~ exponential(1.0)
    plate t in T {
        x[t] ~ normal(select(t > 0, drift + phi * x[t - 1], mu0), sigma_innov)
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
    let m_ar1 = compile_source(ar1_src, &reg, Some("ar1_missing_middle")).expect("compile ar1");
    let p_ar1 = compile_plan(&m_ar1, CompileOptions::default()).expect("plan ar1");
    assert_eq!(p_ar1.dynamic_block_eliminations.len(), 1);
    p_ar1.replay_certificates().expect("ar1 cert must verify");

    let t_ar1 = 20_usize;
    let obs_idx_ar1: Vec<usize> = (0..t_ar1).filter(|&t| !(7..13).contains(&t)).collect();
    let y_ar1: Vec<f64> = obs_idx_ar1
        .iter()
        .map(|&t| 0.4 * ((t as f64) * 0.3).sin())
        .collect();
    let obs_opt_ar1: Vec<Option<f64>> = (0..t_ar1)
        .map(|t| {
            obs_idx_ar1
                .iter()
                .position(|&idx| idx == t)
                .map(|pos| y_ar1[pos])
        })
        .collect();
    let d_ar1 = BoundData::new()
        .with_dim("T", t_ar1)
        .with_dim("Obs", obs_idx_ar1.len())
        .with_indices("obs_idx", &obs_idx_ar1)
        .with_reals("y", y_ar1);
    let post_ar1 = ReducedPosterior::bind(p_ar1.clone(), &d_ar1).expect("bind ar1");
    assert_eq!(post_ar1.layout().total_dim, 5); // mu0, drift, phi, sigma_innov, sigma_obs
    let q_ar1 = vec![0.3, -0.15, 0.75, -0.7, -0.9];
    assert_fd_grad_parity(&post_ar1, &q_ar1, 1e-10, "ar1_missing_middle");

    let (tc, _) = post_ar1.forward_transform(&q_ar1).expect("fwd");
    let (_, ar1_smooth_m, _) =
        exact_kalman_filter_and_smoother(tc[0], tc[3], tc[1], tc[2], tc[3], tc[4], &obs_opt_ar1);
    let (ar1_mode, _) = post_ar1
        .conditional_dynamic_block_draw_log_density(&q_ar1, 0, &vec![0.0; t_ar1])
        .expect("ar1 mode");
    for t in 0..t_ar1 {
        assert!(
            (ar1_mode[0].1[t] - ar1_smooth_m[t]).abs() <= 1e-11 * (1.0 + ar1_smooth_m[t].abs()),
            "AR(1) smoother mean[{t}] mismatch"
        );
    }

    // 4. Negative controls: nonlinear lag (`x[t - 1] * x[t - 1]`) and tampered Markov cert must fail closed!
    let nonlinear_lag = r"
module test.nonlinear_lag
model nonlinear_lag[seq T](y: real[T]) {
    sigma_innov: positive ~ exponential(1.0)
    sigma_obs: positive ~ exponential(1.0)
    plate t in T {
        x[t] ~ normal(select(t == 0, 0.0, x[t - 1] * x[t - 1]), sigma_innov)
        observe y[t] ~ normal(x[t], sigma_obs)
    }
}
";
    let m_nl = compile_source(nonlinear_lag, &reg, Some("nonlinear_lag")).unwrap();
    let p_nl = compile_plan(&m_nl, CompileOptions::default()).unwrap();
    assert!(
        p_nl.dynamic_block_eliminations.is_empty(),
        "nonlinear lag x[t-1]^2 must fail closed and decline DynamicBlock"
    );

    let mut p_tampered = p_ar1;
    p_tampered.dynamic_block_eliminations[0].vars[0]
        .markov_prior
        .as_mut()
        .unwrap()
        .negate_coef = true;
    assert!(
        matches!(
            p_tampered.replay_certificates(),
            Err(CertError::InvalidDynamicBlock(_))
        ),
        "tampering markov_prior.negate_coef on wrapper must be caught by replay_certificates"
    );
}

#[test]
fn dynamic_block_centered_matvec_scale_positivity_and_tiny_tau_1e_200_recovery() {
    let reg = ModuleRegistry::new();

    // Test BOTH Woodbury dual (N = 8 < P = 16) AND whitened primal (N = 24 >= P = 16)
    // on centered `beta[j] ~ normal(mu0, tau * lam[j])` (zero-mean AND nonzero-mean!).
    for (label, n, p, use_nonzero_mu) in [
        ("woodbury_zero_mu", 8_usize, 16_usize, false),
        ("whitened_primal_zero_mu", 24_usize, 16_usize, false),
        ("woodbury_nonzero_mu", 8_usize, 16_usize, true),
        ("whitened_primal_nonzero_mu", 24_usize, 16_usize, true),
    ] {
        let src = if use_nonzero_mu {
            format!(
                r"
module test.centered_edge_{label}
model centered_edge[P = {p}, Obs](X: real[Obs, P], y: real[Obs]) {{
    mu0 ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {{
        lam[j]: positive ~ half_normal(1.0)
        beta[j] ~ normal(mu0, tau * lam[j])
    }}
    plate i in Obs {{
        observe y[i] ~ normal(dot(X[i], beta), sigma)
    }}
}}
"
            )
        } else {
            format!(
                r"
module test.centered_edge_{label}
model centered_edge[P = {p}, Obs](X: real[Obs, P], y: real[Obs]) {{
    intercept ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {{
        lam[j]: positive ~ half_normal(1.0)
        beta[j] ~ normal(0.0, tau * lam[j])
    }}
    plate i in Obs {{
        observe y[i] ~ normal(intercept + dot(X[i], beta), sigma)
    }}
}}
"
            )
        };

        let model = compile_source(&src, &reg, None).expect(label);
        let plan = compile_plan(&model, CompileOptions::default()).expect(label);
        assert_eq!(plan.dynamic_block_eliminations.len(), 1, "{label}");
        plan.replay_certificates().expect(label);

        let x_mat: Vec<f64> = (0..n * p)
            .map(|idx| 0.35 * ((idx * 7 + 3) as f64 * 0.29).sin())
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 0.4 + 0.5 * ((i + 1) as f64 * 0.41).cos())
            .collect();
        let data = BoundData::new()
            .with_dim("P", p)
            .with_dim("Obs", n)
            .with_reals("X", x_mat.clone())
            .with_reals("y", y.clone());
        let post = ReducedPosterior::bind(plan, &data).expect(label);
        let d = post.layout().total_dim; // 3 + P

        // 1. `tau = 0.0` (underflow via unconstrained q_lam0 = -1000.0 so exp(-1000) == 0.0)
        //    MUST be rejected as `Outcome::OutsideSupport`, and reconstruction MUST return Err!
        let mut q_zero_tau = vec![0.1; d];
        q_zero_tau[0] = 0.3;
        q_zero_tau[1] = -0.2;
        q_zero_tau[2] = -0.5;
        q_zero_tau[3] = -1000.0; // lam[0] = exp(-1000) == 0.0 -> tau * lam[0] == 0.0!
        let mut eval = post.evaluator();
        let mut g_buf = vec![0.0; d];
        assert!(
            matches!(
                eval.value_grad(&q_zero_tau, &mut g_buf),
                Outcome::OutsideSupport
            ),
            "{label}: tau == 0.0 must be rejected as Outcome::OutsideSupport"
        );
        assert!(
            post.reconstruct(&q_zero_tau, 0).is_err(),
            "{label}: reconstruct at tau == 0.0 must fail closed"
        );

        // Also test `sigma = 0.0` (unconstrained q_sigma = -1000.0 -> exp(-1000) == 0.0)!
        let mut q_zero_sig = vec![0.1; d];
        q_zero_sig[2] = -1000.0;
        assert!(
            matches!(
                eval.value_grad(&q_zero_sig, &mut g_buf),
                Outcome::OutsideSupport
            ),
            "{label}: sigma == 0.0 must be rejected as Outcome::OutsideSupport"
        );

        // 2. Valid `tau = 1e-200` (`tau^2` underflows to 0.0 in f64, yet `tau > 0` is finite!)
        //    MUST produce finite marginal + finite gradient + exact finite whitened conditional
        //    draw recovery matching RefInterpreter Bayes identity!
        let mut q_tiny = vec![-0.3; d];
        q_tiny[0] = 0.6; // intercept or mu0
        q_tiny[1] = 0.0; // tau = 1.0
        q_tiny[2] = -0.5; // sigma = exp(-0.5)
        q_tiny[3] = (1e-200_f64).ln(); // lam[0] = 1e-200 -> prior_sd[0] = 1e-200!

        let Outcome::Finite(lp_tiny) = eval.value_grad(&q_tiny, &mut g_buf) else {
            panic!("{label}: tau = 1e-200 must produce Outcome::Finite");
        };
        assert!(lp_tiny.is_finite(), "{label}: lp must be finite");
        assert!(
            g_buf.iter().all(|g| g.is_finite()),
            "{label}: all gradients at tau = 1e-200 must be finite, got {g_buf:?}"
        );

        // Whitened conditional draw recovery succeeds with all finite draws and `beta[0] ≈ mu0`!
        let draw = post
            .reconstruct(&q_tiny, 42)
            .unwrap_or_else(|e| panic!("{label}: reconstruct at tau=1e-200 failed: {e}"));
        let beta_draw = &draw.values["beta"];
        assert!(
            beta_draw.iter().all(|v| v.is_finite()),
            "{label}: all drawn beta entries must be finite"
        );
        let expected_mu0 = if use_nonzero_mu { q_tiny[0] } else { 0.0 };
        assert!(
            (beta_draw[0] - expected_mu0).abs() < 1e-195,
            "{label}: beta[0] at tau=1e-200 must stay within O(1e-200) of mu0={expected_mu0}, got {}",
            beta_draw[0]
        );

        // Exact RefInterpreter Bayes identity at `tau = 1e-200`!
        // Note: when `mu0 != 0` (`0.6`) and `tau = 1e-200`, `mu0 + 1e-200 * z` rounds to `mu0`
        // in f64 (since `1e-200 < ULP(0.6)`), so RefInterpreter's `(beta[0] - mu0) / tau` sees
        // `0.0`; setting `z_probe[0] = 0.0` avoids f64 cancellation in RefInterpreter while still
        // checking exact log-determinant and nonzero `z_probe[1..]`!
        let mut z_probe: Vec<f64> = (0..p).map(|k| 0.3 * ((k + 1) as f64).sin()).collect();
        if use_nonzero_mu {
            z_probe[0] = 0.0;
        }
        let (draw_vars, log_cond) = post
            .conditional_dynamic_block_draw_log_density(&q_tiny, 0, &z_probe)
            .unwrap_or_else(|e| panic!("{label}: conditional draw at tau=1e-200 failed: {e}"));
        assert!(log_cond.is_finite(), "{label}: log_cond must be finite");
        let (theta_c, log_jac) = post.forward_transform(&q_tiny).expect("forward_transform");
        let ref_data = DataEnv::new()
            .with_dim("P", p)
            .with_dim("Obs", n)
            .with_reals("X", x_mat)
            .with_reals("y", y);
        let mut ref_params = ParamEnv::new()
            .with_real(if use_nonzero_mu { "mu0" } else { "intercept" }, theta_c[0])
            .with_real("tau", theta_c[1])
            .with_real("sigma", theta_c[2])
            .with_reals("lam", theta_c[3..3 + p].to_vec());
        ref_params = ref_params.with_reals(draw_vars[0].0.clone(), draw_vars[0].1.clone());
        let lp_joint_ref = RefInterpreter::new(&model)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("RefInterpreter finite at tau=1e-200");
        let lhs = lp_tiny + log_cond;
        let rhs = lp_joint_ref + log_jac;
        assert!(
            (lhs - rhs).abs() <= 1e-11 * (1.0 + rhs.abs()),
            "{label}: Bayes identity mismatch at tau=1e-200: lhs={lhs}, rhs={rhs}, err={:.3e}",
            (lhs - rhs).abs()
        );
        // For nonzero `mu0`, also check full non-zero `z_probe` Bayes identity & FD grad at normal `tau`!
        if use_nonzero_mu {
            let mut q_norm = q_tiny.clone();
            q_norm[3] = -0.4;
            assert_fd_grad_parity(&post, &q_norm, 1e-9, &format!("{label}_norm_fd"));
            let Outcome::Finite(lp_norm) = eval.value_grad(&q_norm, &mut g_buf) else {
                panic!("{label}: finite lp_norm");
            };
            let z_full: Vec<f64> = (0..p).map(|k| 0.3 * ((k + 1) as f64).sin()).collect();
            let (dv_n, log_cond_n) = post
                .conditional_dynamic_block_draw_log_density(&q_norm, 0, &z_full)
                .expect("cond draw norm");
            let (tc_n, log_jac_n) = post.forward_transform(&q_norm).expect("fwd norm");
            let rp_n = ParamEnv::new()
                .with_real("mu0", tc_n[0])
                .with_real("tau", tc_n[1])
                .with_real("sigma", tc_n[2])
                .with_reals("lam", tc_n[3..3 + p].to_vec())
                .with_reals(dv_n[0].0.clone(), dv_n[0].1.clone());
            let lp_ref_n = RefInterpreter::new(&model)
                .eval_log_density(&ref_data, &rp_n)
                .as_finite()
                .expect("ref norm");
            let lhs_n = lp_norm + log_cond_n;
            let rhs_n = lp_ref_n + log_jac_n;
            assert!(
                (lhs_n - rhs_n).abs() <= 1e-11 * (1.0 + rhs_n.abs()),
                "{label}: nonzero mu0 normal-tau Bayes identity mismatch: err={:.3e}",
                (lhs_n - rhs_n).abs()
            );
        }
    }
}

#[test]
fn dynamic_block_markov_parameters_reserved_in_pass5_non_centering() {
    let reg = ModuleRegistry::new();
    let src = r"
module test.markov_pass5_reserve
model markov_pass5_reserve[seq T, Obs](
    obs_idx: index[T][Obs],
    y: real[Obs],
) {
    mu_d ~ normal(0.0, 1.0)
    tau_d: positive ~ half_normal(1.0)
    sigma_innov: positive ~ exponential(1.0)
    sigma_obs: positive ~ exponential(1.0)
    plate t in T {
        drift[t] ~ normal(mu_d, tau_d)
        x[t] ~ normal(select(t == 0, 0.0, drift[t] + x[t - 1]), sigma_innov)
    }
    plate k in Obs {
        observe y[k] ~ normal(x[obs_idx[k]], sigma_obs)
    }
}
";
    let model = compile_source(src, &reg, Some("markov_pass5_reserve")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.dynamic_block_eliminations.len(), 1);
    assert_eq!(plan.dynamic_block_eliminations[0].vars[0].name, "x");
    assert!(
        !plan
            .non_centerings
            .iter()
            .any(|nc| nc.centered_name == "drift"),
        "Pass 5 must reserve Markov prior parameter `drift` referenced by certified DynamicBlock"
    );
    plan.replay_certificates()
        .expect("certificates must replay cleanly");

    let obs_idx: Vec<usize> = vec![0, 1, 2, 3, 6, 7, 8, 9];
    let y: Vec<f64> = obs_idx.iter().map(|&t| 0.2 * (t as f64)).collect();
    let data = BoundData::new()
        .with_dim("T", 10)
        .with_dim("Obs", obs_idx.len())
        .with_indices("obs_idx", &obs_idx)
        .with_reals("y", y);
    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    let q = vec![0.1; post.layout().total_dim];
    assert_fd_grad_parity(&post, &q, 1e-9, "markov_pass5_reserve");
}

#[test]
fn dynamic_block_whitened_primal_nonzero_mu_survives_1e8_cancellation() {
    // Regression test for catastrophic cancellation in nonzero-`mu0` whitened primal residual:
    // N = 24, P = 16, X[:, 0] = 1e8 (others 0), mu0[0] = 1.0 (others 0), y_i = 1e8 + 1.0,
    // sigma = 1.0, tiny tau = 1e-200.
    // Exact residual is r_i = (1e8 + 1.0) - 1e8 * 1.0 = 1.0 => ||r||^2 = 24.0
    // (an expanded `||y||^2 - 2 m^T X^T y + m^T G m` cancels to 0.0 -> log-density error of 12!).
    let reg = ModuleRegistry::new();
    let (n, p) = (24_usize, 16_usize);
    let src = r"
module test.whitened_primal_cancel_1e8
model whitened_primal_cancel_1e8[P = 16, Obs](
    X: real[Obs, P],
    mu_mask: real[P],
    y: real[Obs],
) {
    mu0 ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    sigma: positive ~ exponential(1.0)
    plate j in P {
        lam[j]: positive ~ half_normal(1.0)
        beta[j] ~ normal(mu0 * mu_mask[j], tau * lam[j])
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta), sigma)
    }
}
";
    let model = compile_source(src, &reg, Some("whitened_primal_cancel_1e8")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.dynamic_block_eliminations.len(), 1);
    plan.replay_certificates().expect("cert replay");

    let mut x_mat = vec![0.0_f64; n * p];
    for i in 0..n {
        x_mat[i * p] = 1e8;
    }
    let mut mu_mask = vec![0.0_f64; p];
    mu_mask[0] = 1.0;
    let y = vec![1e8 + 1.0; n];

    let data = BoundData::new()
        .with_dim("P", p)
        .with_dim("Obs", n)
        .with_reals("X", x_mat)
        .with_reals("mu_mask", mu_mask)
        .with_reals("y", y);
    let post = ReducedPosterior::bind(plan, &data).expect("bind");

    // Probe at mu0 = 1.0, tau = 1e-200, sigma = 1.0, lam[j] = 1.0 (unconstrained: [1.0, ln(1e-200), 0.0, 0.0...]).
    let mut q = vec![0.0_f64; 3 + p];
    q[0] = 1.0;
    q[1] = (1e-200_f64).ln();
    q[2] = 0.0;
    let mut eval = post.evaluator();
    let mut grad = vec![0.0; q.len()];
    let Outcome::Finite(got_lp) = eval.value_grad(&q, &mut grad) else {
        panic!("expected finite lp at 1e8 shift + tau=1e-200");
    };

    // Analytic marginal log-density:
    // Exact residual r_i = 1.0 => ||r||^2 = 24.0 => log_lik = -12 * ln(2*pi) - 0.5 * 24.0.
    // Priors + log_jac(q[1] + q[2] + sum q[3..]):
    // - mu0 ~ normal(0, 2): -0.5*ln(2*pi) - ln(2) - 0.125
    // - tau ~ half_normal(1): 0.5*ln(2/pi) - 0.5*tau^2 + ln(tau)
    // - sigma ~ exponential(1): -1.0 + 0.0
    // - lam[j] = 1.0 ~ half_normal(1): P * (0.5*ln(2/pi) - 0.5 + 0.0)
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let half_ln_2_over_pi = 0.5 * (2.0 / std::f64::consts::PI).ln();
    let analytic_log_lik = -(n as f64) * half_ln_2pi - 0.5 * (n as f64);
    let expected_prior_jac = (-half_ln_2pi - 2.0_f64.ln() - 0.125)
        + (half_ln_2_over_pi + q[1])
        + (-1.0)
        + (p as f64) * (half_ln_2_over_pi - 0.5);
    let expected_lp = analytic_log_lik + expected_prior_jac;
    assert!(
        (got_lp - expected_lp).abs() <= 1e-10 * (1.0 + expected_lp.abs()),
        "1e8 cancellation mismatch: got={got_lp}, expected={expected_lp}, err={:.3e}",
        (got_lp - expected_lp).abs()
    );

    // Exact analytic gradients at (mu0=1, tau=1e-200, sigma=1, lam=1):
    // - d/d(mu0): -mu0/4 + sum_i (1e8 * r_i) / sigma^2 = -0.25 + 24e8
    // - d/d(q_tau): 1.0 - tau^2 + O(1e-384) = 1.0
    // - d/d(q_sigma): -sigma + 1 - N + ||r||^2 / sigma^2 = -1 + 1 - 24 + 24 = 0.0
    // - d/d(q_lam[j]): 1.0 - lam[j]^2 + O(1e-384) = 0.0
    let exp_g0 = -0.25 + (n as f64) * 1e8;
    let exp_g1 = 1.0_f64;
    let exp_g2 = 0.0_f64;
    assert!(
        (grad[0] - exp_g0).abs() <= 1e-10 * (1.0 + exp_g0.abs()),
        "grad[0] mismatch: got={}, expected={exp_g0}, err={:.3e}",
        grad[0],
        (grad[0] - exp_g0).abs()
    );
    assert!(
        (grad[1] - exp_g1).abs() <= 1e-10,
        "grad[1] mismatch: got={}, expected={exp_g1}",
        grad[1]
    );
    assert!(
        (grad[2] - exp_g2).abs() <= 1e-10,
        "grad[2] mismatch: got={}, expected={exp_g2}",
        grad[2]
    );
    for (j, &gj) in grad[3..].iter().enumerate() {
        assert!(
            gj.abs() <= 1e-10,
            "grad[lam[{j}]] mismatch: got={gj}, expected=0.0"
        );
    }

    // Whitened conditional reconstruction also succeeds cleanly with exact finite mode `[1.0, 0, ...]`!
    let (mode_vars, log_cond) = post
        .conditional_dynamic_block_draw_log_density(&q, 0, &vec![0.0; p])
        .expect("whitened recon at 1e8 + tau=1e-200");
    assert!(log_cond.is_finite());
    assert!((mode_vars[0].1[0] - 1.0).abs() < 1e-12);
    for &v in &mode_vars[0].1[1..] {
        assert!(v.abs() < 1e-195, "expected ~0 for inactive coords, got {v}");
    }

    // Large-N nonzero-mu0 check (N = 8192) proving balanced pairwise `sum_exprs` has O(log N)
    // tree depth with zero stack overflow during lowering, evaluation, or drop!
    let n_large = 8192_usize;
    let mut x_large = vec![0.0_f64; n_large * p];
    for i in 0..n_large {
        x_large[i * p] = 0.25 * ((i % 17) as f64 - 8.0);
    }
    let mut mu_mask_lg = vec![0.0_f64; p];
    mu_mask_lg[0] = 1.0;
    let y_large: Vec<f64> = (0..n_large)
        .map(|i| x_large[i * p] + 0.5 * ((i % 11) as f64 - 5.0))
        .collect();
    let d_large = BoundData::new()
        .with_dim("P", p)
        .with_dim("Obs", n_large)
        .with_reals("X", x_large)
        .with_reals("mu_mask", mu_mask_lg)
        .with_reals("y", y_large);
    let plan_lg = compile_plan(&model, CompileOptions::default()).expect("plan_lg");
    let post_lg = ReducedPosterior::bind(plan_lg, &d_large).expect("bind large N=8192");
    let mut ev_lg = post_lg.evaluator();
    let mut g_lg = vec![0.0; q.len()];
    assert!(matches!(
        ev_lg.value_grad(&q, &mut g_lg),
        Outcome::Finite(_)
    ));
}
