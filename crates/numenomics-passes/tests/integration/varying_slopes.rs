//! Certified Pass 4 Multivariate `BlockDiag(k)` Conformance Suite:
//! Varying-Slopes Elimination (`(1 + x | group)` / `radon` / Statistical Rethinking ch. 14).

use numenomics_cert::{
    CertError, CertWitness, RULE_LOGQUAD_BLOCK_DIAG_MV, RewriteCertificate,
    THEOREM_LOGQUAD_BLOCK_DIAG_MV, verify_certificate,
};
use numenomics_model::{FactorKind, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

/// Canonical `radon`-style `(1 + x | group)` correlated varying-slopes `.num` model.
const RADON_VARYING_SLOPES_NUM: &str = r"
module canonical.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

/// Unscaled variant: `beta[g] ~ mv_normal_chol(mu, l_omega)` (no `tau` scale vector).
const UNSCALED_VARYING_SLOPES_NUM: &str = r"
module demo.unscaled_mv

model unscaled_mv[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_omega)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

use super::common::{assert_close, conditional_mv_logp};

fn check_central_fd_gradients(posterior: &ReducedPosterior, q: &[f64], eps: f64, tol: f64) {
    super::common::check_central_fd_gradients(posterior, q, eps, tol, true);
}

/// Deterministic pseudo-random generator for reproducible synthetic `radon` datasets.
struct Lcg(u64);

impl Lcg {
    fn next_uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let u = ((self.0 >> 11) as f64) / ((1u64 << 53) as f64);
        u
    }

    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_uniform() - 1.0
    }
}

fn synthetic_radon_data(groups: usize, obs_per_group: usize) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
    let mut rng = Lcg(0xdead_beef_cafe_babe);
    let total = groups * obs_per_group;
    let mut x_flat = Vec::with_capacity(total * 2);
    let mut group_map = Vec::with_capacity(total);
    let mut y = Vec::with_capacity(total);
    for grp in 0..groups {
        #[allow(clippy::cast_precision_loss)]
        let true_int = 1.5 + 0.3 * ((grp % 5) as f64 - 2.0);
        #[allow(clippy::cast_precision_loss)]
        let true_slope = -0.8 + 0.25 * ((grp % 5) as f64 - 2.0);
        for _ in 0..obs_per_group {
            let x_val = 2.0 * rng.next_signed();
            let noise = 0.2 * rng.next_signed();
            x_flat.push(1.0);
            x_flat.push(x_val);
            group_map.push(grp);
            y.push(true_int + true_slope * x_val + noise);
        }
    }
    (x_flat, group_map, y)
}

#[test]
#[allow(clippy::too_many_lines)]
fn gate8_radon_varying_slopes_cert_parity_grad_and_reconstruct() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VARYING_SLOPES_NUM, &reg, Some("varying_slopes"))
        .expect("compile varying_slopes");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.mv_eliminations.len(), 1, "Pass 4 must eliminate beta");
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .all(|v| v.name != "beta"),
        "beta must be removed from post.state_vars"
    );
    assert!(
        plan.post_constrained
            .factors
            .iter()
            .any(|f| matches!(f.kind, FactorKind::Potential { .. })),
        "post.factors must contain marginalized Potential factor"
    );

    let mv_elim = &plan.mv_eliminations[0];
    assert_eq!(mv_elim.certificate.rule_id, RULE_LOGQUAD_BLOCK_DIAG_MV);
    assert_eq!(mv_elim.certificate.theorem, THEOREM_LOGQUAD_BLOCK_DIAG_MV);
    verify_certificate(
        &plan.pre_density,
        &plan.post_constrained,
        &mv_elim.certificate,
    )
    .expect("valid mv BlockDiag cert must pass");

    // Reject tampered digest
    let mut bad_digest = mv_elim.certificate.clone();
    bad_digest.digest.0[0] ^= 0xff;
    assert_eq!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_digest),
        Err(CertError::DigestMismatch)
    );

    // Reject tampered theorem name re-sealed
    let bad_thm = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG_MV,
        "NumenomicsPPL.fake_mv_theorem",
        mv_elim.certificate.model_hash,
        mv_elim.certificate.pre_density_hash,
        mv_elim.certificate.post_density_hash,
        mv_elim.certificate.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_thm),
        Err(CertError::UnknownTheorem { .. })
    ));

    // Reject tampered witness (cleared both tau and chol_corr)
    let mut bad_witness = mv_elim.certificate.witness.clone();
    if let CertWitness::LogQuadBlockDiagMv(ref mut w) = bad_witness {
        w.prior_tau_var = None;
        w.prior_chol_corr_var = None;
    }
    let bad_witness_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG_MV,
        THEOREM_LOGQUAD_BLOCK_DIAG_MV,
        mv_elim.certificate.model_hash,
        mv_elim.certificate.pre_density_hash,
        mv_elim.certificate.post_density_hash,
        bad_witness,
    );
    assert!(matches!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_witness_cert),
        Err(CertError::InvalidBlockDiagMv(_))
    ));

    // Reject tampered witness (swapped prior_mu_var and obs_sigma_var)
    let mut swapped_witness = mv_elim.certificate.witness.clone();
    if let CertWitness::LogQuadBlockDiagMv(ref mut w) = swapped_witness {
        std::mem::swap(&mut w.prior_mu_var, &mut w.obs_sigma_var);
    }
    let swapped_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG_MV,
        THEOREM_LOGQUAD_BLOCK_DIAG_MV,
        mv_elim.certificate.model_hash,
        mv_elim.certificate.pre_density_hash,
        mv_elim.certificate.post_density_hash,
        swapped_witness,
    );
    assert!(matches!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &swapped_cert),
        Err(CertError::InvalidBlockDiagMv(_))
    ));

    let groups = 8usize;
    let features = 2usize;
    let obs_per_group = 5usize;
    let obs = groups * obs_per_group;
    let (x_flat, group_map, y) = synthetic_radon_data(groups, obs_per_group);

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("Group".to_owned(), groups);
    dim_sizes.insert("K".to_owned(), features);
    dim_sizes.insert("Obs".to_owned(), obs);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("25 → 9 sampling dimensions"),
        "unexpected dim collapse:\n{explanation}"
    );
    assert!(
        explanation.contains("[pass 4] logquad.block_diag_mv_eliminate"),
        "missing Pass 4 rule:\n{explanation}"
    );
    assert!(
        explanation.contains("k×k BlockDiag Cholesky"),
        "missing BlockDiag Cholesky note:\n{explanation}"
    );

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind radon posterior");

    // Unconstrained dim: mu (2) + tau (2) + l_omega (1) + sigma (1) = 6
    assert_eq!(posterior.layout().total_dim, 6);
    assert!(posterior.layout().unconstrained);

    let mu = vec![1.2, -0.7];
    let tau = vec![0.8, 0.5];
    let rho = -0.45_f64;
    let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];
    let sigma = 0.6_f64;

    let mut theta = Vec::new();
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&tau);
    theta.extend_from_slice(&l_omega);
    theta.push(sigma);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    // Differential Bayes-factorization parity against numenomics-ref to < 1e-11:
    //   log p_joint(theta, beta) == log p_marg(theta) + log p_cond(beta | theta)
    let beta: Vec<f64> = (0..(groups * features))
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let val = 0.35 * ((i as f64) * 0.7).sin() + if i % 2 == 0 { 1.1 } else { -0.6 };
            val
        })
        .collect();
    let moments = posterior
        .conditional_mv_moments(&q, 0)
        .expect("conditional mv moments");
    let cond_lp = conditional_mv_logp(features, &beta, &moments);

    let ref_data = DataEnv::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y);
    let ref_params = ParamEnv::new()
        .with_reals("mu", mu)
        .with_reals("tau", tau)
        .with_reals("l_omega", l_omega)
        .with_real("sigma", sigma)
        .with_reals("beta", beta);
    let ref_interp = RefInterpreter::new(&model);
    let ref_joint_lp = ref_interp
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac) + cond_lp,
        ref_joint_lp,
        1e-11,
        "Bayes factorization parity: marg + cond vs numenomics-ref joint",
    );

    // Exact analytic reverse-mode gradient across ALL 6 unconstrained coords vs central FD!
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    // Deterministic conditional reconstruction K(q, seed)
    let draw_a = posterior.reconstruct(&q, 2026).expect("reconstruct a");
    let draw_b = posterior.reconstruct(&q, 2026).expect("reconstruct b");
    assert_eq!(draw_a.values["beta"], draw_b.values["beta"]);
    assert_eq!(draw_a.values["beta"].len(), groups * features);

    // Monte Carlo check: average reconstructed beta matches exact posterior mean m_g
    let n_draws = 400usize;
    let mut avg_beta = vec![0.0_f64; groups * features];
    for seed in 0..n_draws {
        let d = posterior
            .reconstruct(&q, 10_000 + seed as u64)
            .expect("recon draw");
        for (acc, &val) in avg_beta.iter_mut().zip(&d.values["beta"]) {
            *acc += val;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let inv_n = 1.0 / (n_draws as f64);
    for grp in 0..groups {
        for col in 0..features {
            assert_close(
                avg_beta[grp * features + col] * inv_n,
                moments[grp].0[col],
                0.08,
                &format!("reconstructed beta mean[{grp}, {col}]"),
            );
        }
    }
}

#[test]
fn gate8_radon_k3_correlated_varying_slopes_grad_and_parity() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VARYING_SLOPES_NUM, &reg, Some("varying_slopes"))
        .expect("compile varying_slopes");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    let groups = 5usize;
    let features = 3usize;
    let obs_per_group = 6usize;
    let obs = groups * obs_per_group;

    let mut rng = Lcg(0x1234_5678_9abc_def0);
    let mut x_flat = Vec::with_capacity(obs * features);
    let mut group_map = Vec::with_capacity(obs);
    let mut y = Vec::with_capacity(obs);
    for grp in 0..groups {
        for _ in 0..obs_per_group {
            let x1 = rng.next_signed();
            let x2 = rng.next_signed();
            x_flat.extend_from_slice(&[1.0, x1, x2]);
            group_map.push(grp);
            y.push(0.5 + 1.2 * x1 - 0.8 * x2 + 0.3 * rng.next_signed());
        }
    }

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind K=3 posterior");
    // mu (3) + tau (3) + l_omega (3*2/2 = 3) + sigma (1) = 10
    assert_eq!(posterior.layout().total_dim, 10);

    let mu = vec![0.4, 1.1, -0.6];
    let tau = vec![0.7, 0.9, 0.4];
    let l_omega = vec![
        1.0,
        0.0,
        0.0, //
        0.5,
        0.75_f64.sqrt(),
        0.0, //
        -0.3,
        0.2,
        (1.0_f64 - 0.09 - 0.04).sqrt(),
    ];
    let sigma = 0.55_f64;

    let mut theta = Vec::new();
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&tau);
    theta.extend_from_slice(&l_omega);
    theta.push(sigma);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let beta: Vec<f64> = (0..(groups * features))
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let val = 0.5 * ((i as f64) * 1.3).cos();
            val
        })
        .collect();
    let moments = posterior.conditional_mv_moments(&q, 0).expect("moments");
    let cond_lp = conditional_mv_logp(features, &beta, &moments);

    let ref_data = DataEnv::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y);
    let ref_params = ParamEnv::new()
        .with_reals("mu", mu)
        .with_reals("tau", tau)
        .with_reals("l_omega", l_omega)
        .with_real("sigma", sigma)
        .with_reals("beta", beta);
    let ref_joint = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac) + cond_lp,
        ref_joint,
        1e-11,
        "K=3 Bayes factorization parity",
    );

    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);
}

#[test]
fn gate8_large_scale_1000_groups_2000_coords_collapsed() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VARYING_SLOPES_NUM, &reg, Some("varying_slopes"))
        .expect("compile varying_slopes");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    let groups = 1000usize;
    let features = 2usize;
    let obs_per_group = 4usize;
    let obs = groups * obs_per_group;
    let (x_flat, group_map, y) = synthetic_radon_data(groups, obs_per_group);

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("Group".to_owned(), groups);
    dim_sizes.insert("K".to_owned(), features);
    dim_sizes.insert("Obs".to_owned(), obs);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("2009 → 9 sampling dimensions"),
        "expected 2009 -> 9 collapse:\n{explanation}"
    );

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y);
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind 1000-group posterior");
    assert_eq!(posterior.layout().total_dim, 6);

    let theta = vec![
        1.3,
        -0.75,
        0.7,
        0.45,
        1.0,
        0.0,
        -0.35,
        (1.0_f64 - 0.1225).sqrt(),
        0.25,
    ];
    let q = posterior.inverse_transform(&theta).expect("inverse");
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    let draw = posterior
        .reconstruct(&q, 7)
        .expect("reconstruct 2000 betas");
    assert_eq!(draw.values["beta"].len(), groups * features);
    assert!(draw.values["beta"].iter().all(|v| v.is_finite()));
}

#[test]
fn gate8_unscaled_chol_corr_variant() {
    let reg = ModuleRegistry::new();
    let model = compile_source(UNSCALED_VARYING_SLOPES_NUM, &reg, Some("unscaled_mv"))
        .expect("compile unscaled_mv");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.mv_eliminations.len(), 1);
    assert!(plan.mv_eliminations[0].prior_tau_var.is_none());
    assert!(plan.mv_eliminations[0].prior_chol_corr_var.is_some());

    let groups = 6usize;
    let features = 2usize;
    let obs_per_group = 4usize;
    let obs = groups * obs_per_group;
    let (x_flat, group_map, y) = synthetic_radon_data(groups, obs_per_group);

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind unscaled");
    // mu (2) + l_omega (1) + sigma (1) = 4
    assert_eq!(posterior.layout().total_dim, 4);

    let mu = vec![1.0, -0.5];
    let rho = 0.55_f64;
    let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];
    let sigma = 0.4_f64;

    let mut theta = Vec::new();
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&l_omega);
    theta.push(sigma);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let beta: Vec<f64> = (0..(groups * features))
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let val = 0.25 * (i as f64) - 0.8;
            val
        })
        .collect();
    let moments = posterior.conditional_mv_moments(&q, 0).expect("moments");
    let cond_lp = conditional_mv_logp(features, &beta, &moments);

    let ref_data = DataEnv::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y);
    let ref_params = ParamEnv::new()
        .with_reals("mu", mu)
        .with_reals("l_omega", l_omega)
        .with_real("sigma", sigma)
        .with_reals("beta", beta);
    let ref_joint = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac) + cond_lp,
        ref_joint,
        1e-11,
        "unscaled Bayes factorization parity",
    );

    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);
}

#[test]
fn gate8_skipped_when_optimize_below_4() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VARYING_SLOPES_NUM, &reg, Some("varying_slopes"))
        .expect("compile varying_slopes");
    let opts = CompileOptions {
        optimize: 3,
        certified: true,
        ..CompileOptions::default()
    };
    let plan = compile_plan(&model, opts).expect("compile plan opt=3");
    assert!(plan.mv_eliminations.is_empty());
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "beta")
    );
}
