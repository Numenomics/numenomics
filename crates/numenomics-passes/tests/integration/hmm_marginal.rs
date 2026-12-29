//! Certified Pass 3 Exact HMM Discrete Marginalization Conformance Suite
//! (Forward Algorithm + Reverse-Mode Analytic Gradient + FFBS Reconstruction + Cert Replay).

use numenomics_cert::{
    CertError, CertWitness, RULE_HMM_MARGINAL, RewriteCertificate, THEOREM_HMM_MARGINAL,
    verify_certificate,
};
use numenomics_model::{FactorKind, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_plan, hmm_pointwise_deletion_log_lik,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

/// Canonical HMM `.num` model with per-state emission scale `sigma[s]`.
const HMM_PER_STATE_SIGMA_NUM: &str = r"
module canonical.hmm

model hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s] ~ normal(0, 5)
        sigma[s]: positive ~ half_normal(2)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma[z[t]])
    }
}
";

/// Canonical HMM `.num` model with shared scalar emission scale `sigma` and `select(t > 0, ...)`.
const HMM_SHARED_SIGMA_NUM: &str = r"
module demo.hmm_shared

model hmm_shared[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: real[State] ~ normal(0, 5)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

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
        assert_close(
            grad_analytic[coord],
            grad_fd,
            tol,
            &format!("analytic vs central FD grad[{coord}]"),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn gate7_pass3_hmm_per_state_sigma_cert_parity_grad_and_ffbs() {
    let reg = ModuleRegistry::new();
    let model = compile_source(HMM_PER_STATE_SIGMA_NUM, &reg, Some("hmm")).expect("compile hmm");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(plan.hmm_marginals.len(), 1, "Pass 3 must eliminate z");
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .all(|v| v.name != "z"),
        "z must be removed from post.state_vars"
    );
    assert!(
        plan.post_constrained
            .factors
            .iter()
            .any(|f| matches!(f.kind, FactorKind::Potential { .. })),
        "post.factors must contain marginalized Potential factor"
    );

    let hmm_elim = &plan.hmm_marginals[0];
    assert_eq!(hmm_elim.certificate.rule_id, RULE_HMM_MARGINAL);
    assert_eq!(hmm_elim.certificate.theorem, THEOREM_HMM_MARGINAL);
    verify_certificate(
        &plan.pre_density,
        &plan.post_constrained,
        &hmm_elim.certificate,
    )
    .expect("valid HMM cert must pass");

    // Reject tampered digest
    let mut bad_digest = hmm_elim.certificate.clone();
    bad_digest.digest.0[0] ^= 0xff;
    assert_eq!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_digest),
        Err(CertError::DigestMismatch)
    );

    // Reject tampered witness (wrong theorem name re-sealed)
    let bad_thm = RewriteCertificate::seal(
        RULE_HMM_MARGINAL,
        "NumenomicsPPL.fake_theorem",
        hmm_elim.certificate.model_hash,
        hmm_elim.certificate.pre_density_hash,
        hmm_elim.certificate.post_density_hash,
        hmm_elim.certificate.witness.clone(),
    );
    assert!(matches!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_thm),
        Err(CertError::UnknownTheorem { .. })
    ));

    // Reject tampered witness (swapped init_probs_var and emission_mu_var)
    let mut tampered_witness = hmm_elim.certificate.witness.clone();
    if let CertWitness::HmmMarginal(ref mut w) = tampered_witness {
        std::mem::swap(&mut w.init_probs_var, &mut w.emission_mu_var);
    }
    let bad_witness_cert = RewriteCertificate::seal(
        RULE_HMM_MARGINAL,
        THEOREM_HMM_MARGINAL,
        hmm_elim.certificate.model_hash,
        hmm_elim.certificate.pre_density_hash,
        hmm_elim.certificate.post_density_hash,
        tampered_witness,
    );
    assert!(matches!(
        verify_certificate(&plan.pre_density, &plan.post_constrained, &bad_witness_cert),
        Err(CertError::InvalidHmmMarginal(_))
    ));

    let y = vec![-1.8, -2.1, 1.7, 2.3, 1.9];
    let t_len = y.len();
    let k = 2usize;

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("Time".to_owned(), t_len);
    dim_sizes.insert("State".to_owned(), k);
    let explanation = plan.explain(&dim_sizes);
    assert!(
        explanation.contains("[pass 3] hmm.forward_marginal"),
        "unexpected explain output:\n{explanation}"
    );
    assert!(
        explanation.contains("exact forward algorithm") && explanation.contains("FFBS"),
        "explain must mention forward algorithm and FFBS:\n{explanation}"
    );

    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind HMM posterior");

    // Unconstrained dim: pi (K-1=1) + trans (K*(K-1)=2) + mu (K=2) + sigma (K=2) = 7
    assert_eq!(posterior.layout().total_dim, 7);
    assert!(posterior.layout().unconstrained);

    let pi = vec![0.6, 0.4];
    let trans = vec![0.8, 0.2, 0.3, 0.7];
    let mu = vec![-2.0, 2.0];
    let sigma = vec![0.7, 0.9];

    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&mu);
    theta.extend_from_slice(&sigma);

    let q = posterior
        .inverse_transform(&theta)
        .expect("inverse transform");
    let (theta_rt, log_jac) = posterior.forward_transform(&q).expect("forward transform");
    for (i, (&a, &b)) in theta.iter().zip(&theta_rt).enumerate() {
        assert_close(a, b, 1e-12, &format!("bijector roundtrip theta[{i}]"));
    }

    // Differential log-density parity vs numenomics-ref exact marginalized HMM!
    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi)
        .with_reals("trans", trans)
        .with_reals("mu", mu)
        .with_reals("sigma", sigma);
    let ref_interp = RefInterpreter::new(&model);
    let ref_logp = ref_interp
        .eval_marginal_log_density(&ref_data, &ref_params, 1024)
        .as_finite()
        .expect("finite ref marginal");

    assert_close(
        opt_logp - log_jac,
        ref_logp,
        1e-12,
        "Pass 3 HMM marginal (minus Pass 6 Jacobian) vs numenomics-ref",
    );

    // Exact analytic reverse-mode gradient across ALL unconstrained coordinates vs central FD!
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    // Deterministic FFBS replay check
    let z_a = posterior.reconstruct_discrete(&q, 42).expect("ffbs a");
    let z_b = posterior.reconstruct_discrete(&q, 42).expect("ffbs b");
    assert_eq!(z_a["z"], z_b["z"], "FFBS must be deterministic given seed");
    assert_eq!(z_a["z"].len(), t_len);
    assert!(z_a["z"].iter().all(|&s| s < k));
}

#[test]
fn gate7_pass3_hmm_shared_sigma_select_gt_zero_and_ffbs_exact_recovery() {
    let reg = ModuleRegistry::new();
    let model = compile_source(HMM_SHARED_SIGMA_NUM, &reg, Some("hmm_shared"))
        .expect("compile shared-sigma hmm");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(
        plan.hmm_marginals.len(),
        1,
        "Pass 3 must fire on t > 0 form"
    );
    assert!(!plan.hmm_marginals[0].emission_sigma_per_state);

    // Test with K = 3 states to verify multi-row Simplex matrix bijector (`3 * (3 - 1) = 6` coords)
    let k = 3usize;
    let y = vec![-10.1, -9.8, 10.2, 9.9, 0.1, -0.2, 10.0, -10.3];
    let t_len = y.len();

    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind 3-state HMM");
    // pi (2) + trans (3*2=6) + mu (3) + sigma (1) = 12
    assert_eq!(posterior.layout().total_dim, 12);

    let pi = vec![0.3, 0.4, 0.3];
    let trans = vec![
        0.7, 0.2, 0.1, //
        0.1, 0.8, 0.1, //
        0.2, 0.2, 0.6,
    ];
    let mu = vec![-10.0, 0.0, 10.0];
    let sigma = 0.5_f64;

    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&mu);
    theta.push(sigma);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    // Verify exact differential parity vs numenomics-ref
    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("mu", mu.clone())
        .with_real("sigma", sigma);
    let ref_interp = RefInterpreter::new(&model);
    let ref_logp = ref_interp
        .eval_marginal_log_density(&ref_data, &ref_params, 100_000)
        .as_finite()
        .expect("finite ref marginal");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");
    assert_close(
        opt_logp - log_jac,
        ref_logp,
        1e-12,
        "3-state shared-sigma HMM marginal vs numenomics-ref",
    );

    // Analytic gradient vs central finite differences across all 12 unconstrained coords!
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    // Also verify a 2-state strongly separated sequence recovers true hidden states with 100% accuracy!
    let y2 = vec![-10.2, -9.7, -10.1, 9.8, 10.3, 10.0, -9.9, 10.1];
    let true_z = vec![0usize, 0, 0, 1, 1, 1, 0, 1];
    let plan2 = compile_plan(&model, CompileOptions::default()).expect("compile plan2");
    let bound2 = BoundData::new()
        .with_dim("Time", y2.len())
        .with_dim("State", 2)
        .with_reals("y", y2);
    let post2 = ReducedPosterior::bind(plan2, &bound2).expect("bind 2-state HMM");
    let theta2 = vec![0.5, 0.5, 0.7, 0.3, 0.3, 0.7, -10.0, 10.0, 0.5];
    let q2 = post2.inverse_transform(&theta2).expect("inverse 2-state");

    let recon = post2.reconstruct_discrete(&q2, 12345).expect("ffbs");
    assert_eq!(
        recon["z"], true_z,
        "strongly separated HMM must recover true states with 100% accuracy"
    );

    let draw = post2.reconstruct(&q2, 12345).expect("full reconstruct");
    #[allow(clippy::cast_precision_loss)]
    let expected_f64: Vec<f64> = true_z.iter().map(|&s| s as f64).collect();
    assert_eq!(draw.discrete["z"], true_z);
    assert_eq!(draw.values["z"], expected_f64);
}

#[test]
fn hmm_pointwise_deletion_log_lik_matches_exact_bruteforce_enumeration() {
    use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};

    let brute_force_deletion =
        |pi: &[f64], trans: &[f64], mu: &[f64], sigma: &[f64], per_state: bool, y: &[f64]| {
            let s = pi.len();
            let t_len = y.len();
            let n_paths = s.pow(u32::try_from(t_len).expect("small T"));
            let mut full_lps = Vec::with_capacity(n_paths);
            let mut del_lps = vec![Vec::with_capacity(n_paths); t_len];

            for mut code in 0..n_paths {
                let mut z = vec![0usize; t_len];
                for zt in &mut z {
                    *zt = code % s;
                    code /= s;
                }
                let mut lp_prior = pi[z[0]].ln();
                for t in 1..t_len {
                    lp_prior += trans[z[t - 1] * s + z[t]].ln();
                }
                let emit: Vec<f64> = (0..t_len)
                    .map(|t| {
                        let st = z[t];
                        let sd = if per_state { sigma[st] } else { sigma[0] };
                        let r = (y[t] - mu[st]) / sd;
                        -HALF_LN_2PI - sd.ln() - 0.5 * r * r
                    })
                    .collect();
                let sum_emit: f64 = emit.iter().sum();
                full_lps.push(lp_prior + sum_emit);
                for t in 0..t_len {
                    del_lps[t].push(lp_prior + sum_emit - emit[t]);
                }
            }

            let log_z = log_sum_exp(&full_lps);
            (0..t_len)
                .map(|t| log_z - log_sum_exp(&del_lps[t]))
                .collect::<Vec<f64>>()
        };

    // Case 1: 3-state shared-sigma HMM (3^5 = 243 paths)
    let pi3 = [0.25, 0.55, 0.20];
    let trans3 = [
        0.60, 0.25, 0.15, //
        0.10, 0.70, 0.20, //
        0.30, 0.20, 0.50,
    ];
    let mu3 = [-2.5, 0.4, 3.1];
    let sigma3 = [0.85];
    let y3 = [-1.9, 0.2, 2.8, 1.1, -2.2];
    let got3 = hmm_pointwise_deletion_log_lik(&pi3, &trans3, &mu3, &sigma3, false, &y3)
        .expect("3-state deletion LOO");
    let exp3 = brute_force_deletion(&pi3, &trans3, &mu3, &sigma3, false, &y3);
    for (t, (&g, &e)) in got3.iter().zip(&exp3).enumerate() {
        assert_close(g, e, 1e-12, &format!("3-state shared-sigma deletion t={t}"));
    }

    // Case 2: 2-state per-state-sigma HMM (2^6 = 64 paths)
    let pi2 = [0.35, 0.65];
    let trans2 = [0.82, 0.18, 0.27, 0.73];
    let mu2 = [-1.2, 1.8];
    let sigma2 = [0.6, 1.4];
    let y2 = [-0.9, -1.4, 1.5, 2.3, 0.2, -1.1];
    let got2 = hmm_pointwise_deletion_log_lik(&pi2, &trans2, &mu2, &sigma2, true, &y2)
        .expect("2-state deletion LOO");
    let exp2 = brute_force_deletion(&pi2, &trans2, &mu2, &sigma2, true, &y2);
    for (t, (&g, &e)) in got2.iter().zip(&exp2).enumerate() {
        assert_close(g, e, 1e-12, &format!("2-state per-state deletion t={t}"));
    }

    // Case 3: Single time step T = 1 (reduces to mixture log p(y_0 | theta))
    let y1 = [0.4];
    let got1 = hmm_pointwise_deletion_log_lik(&pi2, &trans2, &mu2, &sigma2, true, &y1)
        .expect("T=1 deletion LOO");
    let exp1 = brute_force_deletion(&pi2, &trans2, &mu2, &sigma2, true, &y1);
    assert_close(got1[0], exp1[0], 1e-12, "T=1 deletion LOO");
}

#[test]
fn gate7_pass3_skipped_when_optimize_below_3() {
    let reg = ModuleRegistry::new();
    let model = compile_source(HMM_PER_STATE_SIGMA_NUM, &reg, Some("hmm")).expect("compile hmm");
    let opts = CompileOptions {
        optimize: 2,
        certified: true,
        ..CompileOptions::default()
    };
    let plan = compile_plan(&model, opts).expect("compile plan opt=2");
    assert!(plan.hmm_marginals.is_empty());
    assert!(
        plan.post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "z")
    );
}
