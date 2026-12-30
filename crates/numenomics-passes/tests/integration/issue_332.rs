//! Regression tests for Numenomics/numenomics#332:
//! 1. Pass 5 `NonCenter` must not non-center variables bound by state offset in certified
//!    Pass 3 HMM or Pass 4 multivariate `BlockDiag(k)` blocks (`nc_done` reservation).
//! 2. Pass 4 MV `bind_mv_block` must resolve `prior_mu_var`, `prior_tau_var`,
//!    `prior_chol_corr_var`, and `obs_sigma_var` from either `state_vars` or `data_vars`
//!    (skipping gradient writes for `Data` bindings), matching discovery & `numenomics-cert`.

use numenomics_model::{DecisionStatus, Posterior};
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

fn check_central_fd_gradients(posterior: &ReducedPosterior, q: &[f64], eps: f64, tol: f64) {
    let dim = q.len();
    let mut grad_analytic = vec![0.0_f64; dim];
    let mut eval = posterior.evaluator();
    let _val = eval
        .value_grad(q, &mut grad_analytic)
        .as_finite()
        .expect("finite logp");

    let mut dummy_grad = vec![0.0_f64; dim];
    for coord in 0..dim {
        let mut q_plus = q.to_vec();
        let mut q_minus = q.to_vec();
        q_plus[coord] += eps;
        q_minus[coord] -= eps;
        let lp_plus = eval
            .value_grad(&q_plus, &mut dummy_grad)
            .as_finite()
            .expect("finite lp+");
        let lp_minus = eval
            .value_grad(&q_minus, &mut dummy_grad)
            .as_finite()
            .expect("finite lp-");
        let grad_fd = (lp_plus - lp_minus) / (2.0 * eps);
        let scale = 1.0 + grad_fd.abs();
        assert_close(
            grad_analytic[coord],
            grad_fd,
            tol * scale,
            &format!("analytic vs central FD grad[{coord}]"),
        );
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

fn conditional_mv_logp(dim: usize, beta_flat: &[f64], moments: &[(Vec<f64>, Vec<f64>)]) -> f64 {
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

fn synthetic_mv_data(groups: usize, obs_per_group: usize) -> (Vec<f64>, Vec<usize>, Vec<f64>) {
    let total = groups * obs_per_group;
    let mut x_flat = Vec::with_capacity(total * 2);
    let mut group_map = Vec::with_capacity(total);
    let mut y = Vec::with_capacity(total);
    let mut state = 0x51a7_3320_cafe_1234_u64;
    let mut next_signed = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    };
    for grp in 0..groups {
        #[allow(clippy::cast_precision_loss)]
        let true_int = 1.2 + 0.35 * ((grp % 4) as f64 - 1.5);
        #[allow(clippy::cast_precision_loss)]
        let true_slope = -0.6 + 0.2 * ((grp % 4) as f64 - 1.5);
        for _ in 0..obs_per_group {
            let xv = 1.8 * next_signed();
            let eps = 0.25 * next_signed();
            x_flat.push(1.0);
            x_flat.push(xv);
            group_map.push(grp);
            y.push(true_int + true_slope * xv + eps);
        }
    }
    (x_flat, group_map, y)
}

/// Varying-slopes MV model where `mu[k] ~ normal(mu_0, sigma_mu)` has funnel geometry
/// (latent `sigma_mu`). Pass 4 eliminates `beta`; Pass 5 must keep `mu` in `state_vars`.
const MV_HIERARCHICAL_MU_NUM: &str = r"
module issue332.mv_hier_mu

model mv_hier_mu[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu_0 ~ normal(0, 2)
    sigma_mu: positive ~ half_normal(1)
    plate k in K {
        mu[k] ~ normal(mu_0, sigma_mu)
    }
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

/// Varying-slopes MV model with hierarchical `mu[k] ~ normal(mu_0, sigma_mu)` PLUS an
/// unrelated non-conjugate hierarchical variable `alpha[m] ~ normal(0, tau_a)` that Pass 5
/// SHOULD still non-center while leaving `mu` in `state_vars`.
const MV_HIERARCHICAL_MU_PLUS_UNRELATED_NC_NUM: &str = r"
module issue332.mv_plus_nc

model mv_plus_nc[Group, K, Obs, M](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs],
    b: int[M]
) {
    mu_0 ~ normal(0, 2)
    sigma_mu: positive ~ half_normal(1)
    plate k in K {
        mu[k] ~ normal(mu_0, sigma_mu)
    }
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
    tau_a: positive ~ half_normal(1)
    plate m in M {
        alpha[m] ~ normal(0, tau_a)
        observe b[m] ~ bernoulli_logit(alpha[m])
    }
}
";

/// HMM model where `mu[s] ~ normal(mu_0, sigma_mu)` has funnel geometry (latent `sigma_mu`).
/// Pass 3 eliminates `z`; Pass 5 must keep `mu` in `state_vars`.
const HMM_HIERARCHICAL_MU_NUM: &str = r"
module issue332.hmm_hier_mu

model hmm_hier_mu[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    mu_0 ~ normal(0, 2)
    sigma_mu: positive ~ half_normal(1)
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(mu_0, sigma_mu)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";

/// Varying-slopes MV model passing `mu` and `sigma` as `data_vars`.
const MV_DATA_MU_SIGMA_NUM: &str = r"
module issue332.mv_data_mu_sigma

model mv_data_mu_sigma[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs],
    mu: real[K],
    sigma: positive
) {
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

/// Varying-slopes MV model passing `tau` and `l_omega` as `data_vars`.
const MV_DATA_TAU_CHOL_NUM: &str = r"
module issue332.mv_data_tau_chol

model mv_data_tau_chol[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs],
    tau: positive[K],
    l_omega: chol_corr[K]
) {
    mu: real[K] ~ normal(0, 5)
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

/// Direct unscaled MV model (zero deterministic vars -> exercises `bind_specialized`)
/// with `mu`, `l_omega`, and `sigma` partially supplied as `data_vars`.
const MV_SPECIALIZED_DATA_HYPER_NUM: &str = r"
module issue332.mv_spec_data

model mv_spec_data[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs],
    mu: real[K],
    sigma: positive
) {
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_omega)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

#[test]
#[allow(clippy::too_many_lines)]
fn issue332_pass4_mv_with_hierarchical_mu_skips_pass5_noncenter() {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(MV_HIERARCHICAL_MU_NUM, &reg, Some("mv_hier_mu")).expect("compile model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    assert_eq!(plan.mv_eliminations.len(), 1, "Pass 4 must eliminate beta");
    assert!(
        plan.non_centerings.is_empty(),
        "Pass 5 must not non-center `mu` bound by Pass 4 MV block"
    );
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "mu"),
        "`mu` must remain in post_constrained.state_vars"
    );
    assert!(
        plan.decisions.iter().any(|d| d.pass == 5
            && d.status == DecisionStatus::Skipped
            && d.reason.contains("mu referenced by Pass 4 MV block `beta`")),
        "expected Pass 5 Skipped decision explaining why `mu` stayed in state_vars"
    );
    plan.replay_certificates()
        .expect("certificate replay must succeed");

    let groups = 6usize;
    let features = 2usize;
    let obs_per_group = 4usize;
    let obs = groups * obs_per_group;
    let (x_flat, group_map, y) = synthetic_mv_data(groups, obs_per_group);

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind MV + hierarchical mu");

    // Surviving state vars: mu_0 (1) + sigma_mu (1) + mu (2) + tau (2) + l_omega (1 unc) + sigma (1) = 8
    assert_eq!(posterior.layout().total_dim, 8);

    let mu_0 = 0.4_f64;
    let sigma_mu = 1.3_f64;
    let mu = vec![1.1, -0.5];
    let tau = vec![0.7, 0.45];
    let rho = -0.35_f64;
    let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];
    let sigma = 0.55_f64;

    let mut theta = vec![mu_0, sigma_mu];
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
            let v = 0.4 * ((i as f64) * 0.6).cos() + if i % 2 == 0 { 1.0 } else { -0.5 };
            v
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
        .with_real("mu_0", mu_0)
        .with_real("sigma_mu", sigma_mu)
        .with_reals("mu", mu)
        .with_reals("tau", tau)
        .with_reals("l_omega", l_omega)
        .with_real("sigma", sigma)
        .with_reals("beta", beta);
    let ref_joint_lp = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac) + cond_lp,
        ref_joint_lp,
        1e-11,
        "MV + hierarchical mu Bayes parity vs numenomics-ref",
    );
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    let draw = posterior.reconstruct(&q, 332).expect("reconstruct beta");
    assert_eq!(draw.values["beta"].len(), groups * features);
    assert!(draw.values["beta"].iter().all(|v| v.is_finite()));
}

#[test]
#[allow(clippy::too_many_lines)]
fn issue332_pass4_mv_and_unrelated_pass5_noncenter_coexist() {
    let reg = ModuleRegistry::new();
    let model = compile_source(
        MV_HIERARCHICAL_MU_PLUS_UNRELATED_NC_NUM,
        &reg,
        Some("mv_plus_nc"),
    )
    .expect("compile model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    assert_eq!(plan.mv_eliminations.len(), 1);
    assert_eq!(plan.non_centerings.len(), 1);
    assert_eq!(plan.non_centerings[0].centered_name, "alpha");
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "mu"),
        "`mu` must remain in state_vars while `alpha` is non-centered"
    );
    plan.replay_certificates()
        .expect("certificate replay must succeed");

    let groups = 5usize;
    let features = 2usize;
    let obs_per_group = 4usize;
    let obs = groups * obs_per_group;
    let m_len = 3usize;
    let (x_flat, group_map, y) = synthetic_mv_data(groups, obs_per_group);
    let b_data = vec![1_i64, 0, 1];

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_dim("M", m_len)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone())
        .with_ints("b", b_data.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind MV + unrelated Pass 5 NC");

    let mu_0 = 0.2_f64;
    let sigma_mu = 1.1_f64;
    let mu = vec![0.9, -0.4];
    let tau = vec![0.6, 0.5];
    let rho = 0.25_f64;
    let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];
    let sigma = 0.5_f64;
    let tau_a = 0.8_f64;
    let alpha_z = vec![0.3, -0.7, 1.1];
    let alpha: Vec<f64> = alpha_z.iter().map(|&z| tau_a * z).collect();

    let mut theta = vec![mu_0, sigma_mu];
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&tau);
    theta.extend_from_slice(&l_omega);
    theta.push(sigma);
    theta.push(tau_a);
    theta.extend_from_slice(&alpha_z);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let beta = vec![0.5; groups * features];
    let moments = posterior
        .conditional_mv_moments(&q, 0)
        .expect("conditional mv moments");
    let cond_lp = conditional_mv_logp(features, &beta, &moments);

    // Account for the Pass 5 pushforward Jacobian `alpha[m] = tau_a * alpha_z[m]` (`d(alpha)/d(alpha_z) = tau_a^M`).
    #[allow(clippy::cast_precision_loss)]
    let nc_log_jac = (m_len as f64) * tau_a.ln();

    let ref_data = DataEnv::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_dim("M", m_len)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y)
        .with_ints("b", b_data);
    let ref_params = ParamEnv::new()
        .with_real("mu_0", mu_0)
        .with_real("sigma_mu", sigma_mu)
        .with_reals("mu", mu)
        .with_reals("tau", tau)
        .with_reals("l_omega", l_omega)
        .with_real("sigma", sigma)
        .with_reals("beta", beta)
        .with_real("tau_a", tau_a)
        .with_reals("alpha", alpha);
    let ref_joint_lp = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac - nc_log_jac) + cond_lp,
        ref_joint_lp,
        1e-11,
        "MV + unrelated Pass 5 non-center parity vs numenomics-ref",
    );
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);
}

#[test]
#[allow(clippy::too_many_lines)]
fn issue332_pass3_hmm_with_hierarchical_mu_skips_pass5_noncenter() {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(HMM_HIERARCHICAL_MU_NUM, &reg, Some("hmm_hier_mu")).expect("compile hmm");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    assert_eq!(plan.hmm_marginals.len(), 1, "Pass 3 must eliminate z");
    assert!(
        plan.non_centerings.is_empty(),
        "Pass 5 must not non-center `mu` bound by Pass 3 HMM block"
    );
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "mu"),
        "`mu` must remain in post_constrained.state_vars"
    );
    assert!(
        plan.decisions.iter().any(|d| d.pass == 5
            && d.status == DecisionStatus::Skipped
            && d.reason.contains("mu referenced by Pass 3 HMM `z`")),
        "expected Pass 5 Skipped decision explaining why `mu` stayed in state_vars"
    );
    plan.replay_certificates()
        .expect("certificate replay must succeed");

    let y = vec![-1.6, -2.0, 1.8, 2.2, 1.5, -1.9];
    let t_len = y.len();
    let k = 2usize;

    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind HMM + hierarchical mu");

    // pi (1) + mu_0 (1) + sigma_mu (1) + trans (2) + mu (2) + sigma (2) = 9
    assert_eq!(posterior.layout().total_dim, 9);

    let pi = vec![0.55, 0.45];
    let mu_0 = 0.15_f64;
    let sigma_mu = 1.4_f64;
    let trans = vec![0.82, 0.18, 0.25, 0.75];
    let mu = vec![-1.8, 1.9];
    let sigma = vec![0.65, 0.85];

    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.push(mu_0);
    theta.push(sigma_mu);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&sigma);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y);
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi)
        .with_real("mu_0", mu_0)
        .with_real("sigma_mu", sigma_mu)
        .with_reals("trans", trans)
        .with_reals("mu", mu)
        .with_reals("sigma", sigma);
    let ref_logp = RefInterpreter::new(&model)
        .eval_marginal_log_density(&ref_data, &ref_params, 1024)
        .as_finite()
        .expect("finite ref marginal");

    assert_close(
        opt_logp - log_jac,
        ref_logp,
        1e-12,
        "HMM + hierarchical mu marginal parity vs numenomics-ref",
    );
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    let z_path = posterior
        .reconstruct_discrete(&q, 332)
        .expect("ffbs reconstruct");
    assert_eq!(z_path["z"].len(), t_len);
    assert!(z_path["z"].iter().all(|&s| s < k));
}

#[test]
#[allow(clippy::too_many_lines)]
fn issue332_pass4_mv_with_data_mu_and_sigma_parity_and_fd() {
    let reg = ModuleRegistry::new();
    let model = compile_source(MV_DATA_MU_SIGMA_NUM, &reg, Some("mv_data_mu_sigma"))
        .expect("compile model");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");

    assert_eq!(plan.mv_eliminations.len(), 1, "Pass 4 must eliminate beta");
    plan.replay_certificates()
        .expect("certificate replay must succeed");

    let groups = 7usize;
    let features = 2usize;
    let obs_per_group = 5usize;
    let obs = groups * obs_per_group;
    let (x_flat, group_map, y) = synthetic_mv_data(groups, obs_per_group);
    let mu_data = vec![1.05, -0.55];
    let sigma_data = 0.6_f64;

    let bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone())
        .with_reals("mu", mu_data.clone())
        .with_reals("sigma", vec![sigma_data]);
    let posterior =
        ReducedPosterior::bind(plan.clone(), &bound).expect("bind MV with data mu/sigma");

    // Surviving state vars: tau (2) + l_omega (1 unconstrained) = 3
    assert_eq!(posterior.layout().total_dim, 3);

    let tau = vec![0.85, 0.45];
    let rho = -0.4_f64;
    let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];

    let mut theta = Vec::new();
    theta.extend_from_slice(&tau);
    theta.extend_from_slice(&l_omega);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let beta: Vec<f64> = (0..(groups * features))
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            let v = 0.3 * ((i as f64) * 0.8).sin() + if i % 2 == 0 { 1.2 } else { -0.5 };
            v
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
        .with_reals("X", x_flat.clone())
        .with_indices("group", &group_map)
        .with_reals("y", y.clone())
        .with_reals("mu", mu_data.clone())
        .with_real("sigma", sigma_data);
    let ref_params = ParamEnv::new()
        .with_reals("tau", tau)
        .with_reals("l_omega", l_omega)
        .with_reals("beta", beta);
    let ref_joint_lp = RefInterpreter::new(&model)
        .eval_log_density(&ref_data, &ref_params)
        .as_finite()
        .expect("finite ref joint");

    assert_close(
        (opt_logp - log_jac) + cond_lp,
        ref_joint_lp,
        1e-11,
        "MV data mu+sigma Bayes parity vs numenomics-ref",
    );
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    let draw = posterior.reconstruct(&q, 99).expect("reconstruct beta");
    assert_eq!(draw.values["beta"].len(), groups * features);
    assert!(draw.values["beta"].iter().all(|v| v.is_finite()));

    // Non-positive data `sigma` must be rejected at bind time.
    let bad_sigma_bound = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map)
        .with_reals("y", y)
        .with_reals("mu", mu_data)
        .with_reals("sigma", vec![-0.5]);
    let err = ReducedPosterior::bind(plan, &bad_sigma_bound)
        .expect_err("negative data sigma must fail bind");
    assert!(
        err.contains("strictly positive"),
        "unexpected error for negative data sigma: {err}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn issue332_pass4_mv_with_data_tau_and_chol_corr_and_specialized_bind() {
    let reg = ModuleRegistry::new();

    // Case A: `tau` and `l_omega` passed as `data_vars` (general path via `l_cov` det var).
    {
        let model = compile_source(MV_DATA_TAU_CHOL_NUM, &reg, Some("mv_data_tau_chol"))
            .expect("compile model");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
        assert_eq!(plan.mv_eliminations.len(), 1);
        plan.replay_certificates()
            .expect("certificate replay must succeed");

        let groups = 6usize;
        let features = 2usize;
        let obs_per_group = 4usize;
        let obs = groups * obs_per_group;
        let (x_flat, group_map, y) = synthetic_mv_data(groups, obs_per_group);
        let tau_data = vec![0.75, 0.5];
        let rho = 0.3_f64;
        let l_omega_data = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];

        let bound = BoundData::new()
            .with_dim("Group", groups)
            .with_dim("K", features)
            .with_dim("Obs", obs)
            .with_reals("X", x_flat.clone())
            .with_indices("group", &group_map)
            .with_reals("y", y.clone())
            .with_reals("tau", tau_data.clone())
            .with_reals("l_omega", l_omega_data.clone());
        let posterior =
            ReducedPosterior::bind(plan.clone(), &bound).expect("bind MV with data tau/l_omega");

        // Surviving state vars: mu (2) + sigma (1) = 3
        assert_eq!(posterior.layout().total_dim, 3);

        let mu = vec![1.15, -0.65];
        let sigma = 0.5_f64;
        let mut theta = mu.clone();
        theta.push(sigma);

        let q = posterior.inverse_transform(&theta).expect("inverse");
        let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

        let mut eval = posterior.evaluator();
        let mut grad = vec![0.0_f64; q.len()];
        let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

        let beta = vec![0.25; groups * features];
        let moments = posterior
            .conditional_mv_moments(&q, 0)
            .expect("conditional mv moments");
        let cond_lp = conditional_mv_logp(features, &beta, &moments);

        let ref_data = DataEnv::new()
            .with_dim("Group", groups)
            .with_dim("K", features)
            .with_dim("Obs", obs)
            .with_reals("X", x_flat.clone())
            .with_indices("group", &group_map)
            .with_reals("y", y.clone())
            .with_reals("tau", tau_data.clone())
            .with_reals("l_omega", l_omega_data);
        let ref_params = ParamEnv::new()
            .with_reals("mu", mu)
            .with_real("sigma", sigma)
            .with_reals("beta", beta);
        let ref_joint_lp = RefInterpreter::new(&model)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("finite ref joint");

        assert_close(
            (opt_logp - log_jac) + cond_lp,
            ref_joint_lp,
            1e-11,
            "MV data tau+l_omega Bayes parity vs numenomics-ref",
        );
        check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

        // Non-positive diagonal in `l_omega` data must fail bind.
        let bad_chol_bound = BoundData::new()
            .with_dim("Group", groups)
            .with_dim("K", features)
            .with_dim("Obs", obs)
            .with_reals("X", x_flat)
            .with_indices("group", &group_map)
            .with_reals("y", y)
            .with_reals("tau", tau_data)
            .with_reals("l_omega", vec![1.0, 0.0, 0.3, 0.0]);
        let err = ReducedPosterior::bind(plan, &bad_chol_bound)
            .expect_err("zero diagonal in data l_omega must fail bind");
        assert!(
            err.contains("strictly positive"),
            "unexpected error for bad data l_omega: {err}"
        );
    }

    // Case B: direct unscaled MV with zero deterministic vars -> exercises `bind_specialized`.
    {
        let model = compile_source(MV_SPECIALIZED_DATA_HYPER_NUM, &reg, Some("mv_spec_data"))
            .expect("compile model");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
        assert_eq!(plan.mv_eliminations.len(), 1);
        assert!(
            plan.post_constrained.deterministic_vars.is_empty(),
            "expected no deterministic vars for direct unscaled MV"
        );
        plan.replay_certificates()
            .expect("certificate replay must succeed");

        let groups = 5usize;
        let features = 2usize;
        let obs_per_group = 4usize;
        let obs = groups * obs_per_group;
        let (x_flat, group_map, y) = synthetic_mv_data(groups, obs_per_group);
        let mu_data = vec![0.9, -0.4];
        let sigma_data = 0.65_f64;

        let bound = BoundData::new()
            .with_dim("Group", groups)
            .with_dim("K", features)
            .with_dim("Obs", obs)
            .with_reals("X", x_flat.clone())
            .with_indices("group", &group_map)
            .with_reals("y", y.clone())
            .with_reals("mu", mu_data.clone())
            .with_reals("sigma", vec![sigma_data]);
        let posterior =
            ReducedPosterior::bind(plan, &bound).expect("bind specialized MV with data mu/sigma");

        // Surviving state var: l_omega (1 unconstrained coord)
        assert_eq!(posterior.layout().total_dim, 1);

        let rho = -0.3_f64;
        let l_omega = vec![1.0, 0.0, rho, (1.0 - rho * rho).sqrt()];
        let q = posterior.inverse_transform(&l_omega).expect("inverse");
        let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

        let mut eval = posterior.evaluator();
        let mut grad = vec![0.0_f64; q.len()];
        let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

        let beta = vec![0.1; groups * features];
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
            .with_reals("y", y)
            .with_reals("mu", mu_data)
            .with_real("sigma", sigma_data);
        let ref_params = ParamEnv::new()
            .with_reals("l_omega", l_omega)
            .with_reals("beta", beta);
        let ref_joint_lp = RefInterpreter::new(&model)
            .eval_log_density(&ref_data, &ref_params)
            .as_finite()
            .expect("finite ref joint");

        assert_close(
            (opt_logp - log_jac) + cond_lp,
            ref_joint_lp,
            1e-11,
            "specialized MV data mu+sigma parity vs numenomics-ref",
        );
        check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);
    }
}
