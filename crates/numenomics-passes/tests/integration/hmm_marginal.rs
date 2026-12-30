//! Certified Pass 3 Exact HMM Discrete Marginalization Conformance Suite
//! (Forward Algorithm + Reverse-Mode Analytic Gradient + FFBS Reconstruction + Cert Replay).

use numenomics_cert::{
    CertError, CertWitness, HmmEmissionArg, RULE_HMM_MARGINAL, RewriteCertificate,
    THEOREM_HMM_MARGINAL, verify_certificate,
};
use numenomics_model::{FactorKind, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, HmmEmissionArgSpec, ReducedPosterior, compile_plan,
    hmm_pointwise_deletion_log_lik,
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

    // Reject tampered witness (swapped init_probs_var and first emission arg var)
    let mut tampered_witness = hmm_elim.certificate.witness.clone();
    if let CertWitness::HmmMarginal(ref mut w) = tampered_witness
        && let HmmEmissionArg::PerState { ref mut var } = w.emission_args[0]
    {
        std::mem::swap(&mut w.init_probs_var, var);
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
    assert!(matches!(
        plan.hmm_marginals[0].emission_args[1],
        HmmEmissionArgSpec::Scalar { .. }
    ));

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

/// Computes exact forward-backward posterior state marginals `P(z_t = s | y, theta)`
/// directly from `pi`, `trans`, and `log_emit[t * states + s]`.
fn exact_fb_state_marginals(
    pi: &[f64],
    trans: &[f64],
    log_emit: &[f64],
    time_len: usize,
) -> Vec<Vec<f64>> {
    use numenomics_core::special::log_sum_exp;

    let states = pi.len();
    let log_pi: Vec<f64> = pi.iter().map(|&p| p.ln()).collect();
    let log_trans: Vec<f64> = trans.iter().map(|&p| p.ln()).collect();

    let mut alpha = vec![vec![f64::NEG_INFINITY; states]; time_len];
    for s in 0..states {
        alpha[0][s] = log_pi[s] + log_emit[s];
    }
    let mut buf = vec![0.0_f64; states];
    for t in 1..time_len {
        for next in 0..states {
            for prev in 0..states {
                buf[prev] = alpha[t - 1][prev] + log_trans[prev * states + next];
            }
            alpha[t][next] = log_sum_exp(&buf) + log_emit[t * states + next];
        }
    }
    let log_z = log_sum_exp(&alpha[time_len - 1]);

    let mut beta = vec![vec![0.0_f64; states]; time_len];
    for t in (0..time_len.saturating_sub(1)).rev() {
        for prev in 0..states {
            for next in 0..states {
                buf[next] = log_trans[prev * states + next]
                    + log_emit[(t + 1) * states + next]
                    + beta[t + 1][next];
            }
            beta[t][prev] = log_sum_exp(&buf);
        }
    }

    (0..time_len)
        .map(|t| {
            (0..states)
                .map(|s| (alpha[t][s] + beta[t][s] - log_z).exp())
                .collect()
        })
        .collect()
}

/// Checks empirical FFBS state marginals over `n_draws` independent seeds against exact
/// forward-backward posterior marginals `exact_gamma[t][s]`.
#[allow(clippy::cast_precision_loss)]
fn assert_ffbs_marginals_match_exact(
    posterior: &ReducedPosterior,
    q: &[f64],
    exact_gamma: &[Vec<f64>],
    n_draws: usize,
    tol: f64,
    label: &str,
) {
    let t_len = exact_gamma.len();
    let states = exact_gamma[0].len();
    let mut counts = vec![vec![0usize; states]; t_len];
    for seed in 0..n_draws {
        let z = posterior
            .reconstruct_discrete(q, 10_000 + seed as u64)
            .expect("ffbs sample");
        let path = &z["z"];
        assert_eq!(path.len(), t_len);
        for (t, &s) in path.iter().enumerate() {
            counts[t][s] += 1;
        }
    }
    for t in 0..t_len {
        for s in 0..states {
            let emp = (counts[t][s] as f64) / (n_draws as f64);
            let exp = exact_gamma[t][s];
            assert!(
                (emp - exp).abs() <= tol,
                "{label}: FFBS marginal mismatch at t={t}, s={s}: emp={emp:.4}, exact={exp:.4}, diff={:.4} > tol={tol:.4}",
                (emp - exp).abs()
            );
        }
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_poisson_hmm_coal_mining_with_two_missing_nan_years_parity_grad_ffbs_and_loo() {
    use numenomics_core::special::lgamma;
    use numenomics_model::{DistFamily, Outcome};
    use numenomics_passes::hmm_pointwise_deletion_log_lik_for_elimination;

    // Coal Mining Disasters switchpoint HMM with 2 missing years (`f64::NAN`) guarded by `| mi(...)`.
    const COAL_POISSON_HMM_NUM: &str = r"
module test.coal_mining_hmm

model coal_hmm[seq Time, State](y: real[Time], is_missing: bool[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]]) | mi(is_missing[t])
    }
}
";

    let reg = ModuleRegistry::new();
    let model = compile_source(COAL_POISSON_HMM_NUM, &reg, Some("coal_hmm")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(
        plan.hmm_marginals.len(),
        1,
        "Pass 3 must fire on Poisson HMM"
    );
    assert_eq!(plan.hmm_marginals[0].emission_family, DistFamily::Poisson);
    assert!(plan.hmm_marginals[0].missing_mask.is_some());
    plan.replay_certificates().expect("cert replay");

    // 10-year Coal Mining slice with 2 missing years (indices 3 and 7 hold `f64::NAN`!).
    let y = vec![4.0, 5.0, 4.0, f64::NAN, 1.0, 4.0, 1.0, f64::NAN, 0.0, 1.0];
    let is_missing_i64 = vec![0_i64, 0, 0, 1, 0, 0, 0, 1, 0, 0];
    let is_missing_bool: Vec<bool> = is_missing_i64.iter().map(|&v| v != 0).collect();
    let t_len = y.len();
    let states = 2_usize;

    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_reals("y", y.clone())
        .with_ints("is_missing", is_missing_i64.clone());
    let posterior = ReducedPosterior::bind(plan.clone(), &bound).expect("bind Poisson HMM");
    // Unconstrained dim: pi (1) + trans (2) + rate (2) = 5
    assert_eq!(posterior.layout().total_dim, 5);

    let pi = vec![0.85, 0.15];
    let trans = vec![0.92, 0.08, 0.05, 0.95];
    let rate = vec![3.2, 0.9];
    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&rate);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");
    assert!(
        grad.iter().all(|g| g.is_finite()),
        "no NaN poisoning in grad"
    );

    // Exact parity vs RefInterpreter::eval_marginal_log_density (2^10 = 1024 exact paths)!
    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_reals("y", y.clone())
        .with_ints("is_missing", is_missing_i64);
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("rate", rate.clone());
    let ref_logp = RefInterpreter::new(&model)
        .eval_marginal_log_density(&ref_data, &ref_params, 2048)
        .as_finite()
        .expect("finite ref marginal");
    assert_close(
        opt_logp - log_jac,
        ref_logp,
        1e-12,
        "Coal Mining masked Poisson HMM marginal vs numenomics-ref",
    );

    // Exact central FD gradient parity across all 5 unconstrained coordinates.
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    // Exact FFBS state marginals match exact forward-backward posterior (including missing years!).
    let mut log_emit = vec![0.0_f64; t_len * states];
    for t in 0..t_len {
        if is_missing_bool[t] {
            continue;
        }
        for s in 0..states {
            log_emit[t * states + s] = y[t] * rate[s].ln() - rate[s] - lgamma(y[t] + 1.0);
        }
    }
    let exact_gamma = exact_fb_state_marginals(&pi, &trans, &log_emit, t_len);
    assert_ffbs_marginals_match_exact(&posterior, &q, &exact_gamma, 4000, 0.03, "coal_poisson_hmm");

    // Generalized deletion LOO matches exact brute-force enumeration (8 unmasked observations).
    let mut param_map = BTreeMap::new();
    param_map.insert("pi".to_owned(), pi.clone());
    param_map.insert("trans".to_owned(), trans.clone());
    param_map.insert("rate".to_owned(), rate.clone());
    let del_ll = hmm_pointwise_deletion_log_lik_for_elimination(
        &plan,
        &plan.hmm_marginals[0],
        &bound,
        &param_map,
    )
    .expect("masked Poisson deletion LOO");
    assert_eq!(
        del_ll.len(),
        t_len - 2,
        "2 missing years omitted from deletion LOO"
    );
    // Brute-force check against deleting each unmasked observation in turn.
    let mut out_idx = 0;
    for t in 0..t_len {
        if is_missing_bool[t] {
            continue;
        }
        let mut alt_miss = vec![0_i64; t_len];
        for (k, &m) in is_missing_bool.iter().enumerate() {
            alt_miss[k] = i64::from(m || k == t);
        }
        let alt_data = DataEnv::new()
            .with_dim("Time", t_len)
            .with_dim("State", states)
            .with_reals("y", y.clone())
            .with_ints("is_missing", alt_miss);
        let lp_minus_t = RefInterpreter::new(&model)
            .eval_marginal_log_density(&alt_data, &ref_params, 2048)
            .as_finite()
            .expect("finite minus-t");
        assert_close(
            del_ll[out_idx],
            ref_logp - lp_minus_t,
            1e-12,
            &format!("masked Poisson deletion LOO at t={t}"),
        );
        out_idx += 1;
    }

    // OutsideSupport guard: negative unmasked Poisson count returns OutsideSupport.
    let bad_bound = BoundData::new()
        .with_dim("Time", 2)
        .with_dim("State", 2)
        .with_reals("y", vec![2.0, -1.0])
        .with_ints("is_missing", vec![0, 0]);
    let bad_post = ReducedPosterior::bind(plan, &bad_bound).expect("bind bad count");
    let mut bad_eval = bad_post.evaluator();
    let mut bad_g = vec![0.0_f64; q.len()];
    assert_eq!(
        bad_eval.value_grad(&q, &mut bad_g),
        Outcome::OutsideSupport,
        "negative unmasked Poisson count must return OutsideSupport"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_categorical_and_categorical_logit_semi_supervised_hmm_parity_grad_and_ffbs() {
    use numenomics_core::special::log_sum_exp;
    use numenomics_model::DistFamily;

    // 1. Unsupervised Categorical HMM (`K = 3, V = 10`, matching NumPyro `semi_supervised_hmm`).
    const CAT_HMM_NUM: &str = r"
module test.cat_hmm

model cat_hmm[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        emit_p[s]: simplex[Vocab] ~ dirichlet(ones(Vocab))
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical(emit_p[z[t]])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(CAT_HMM_NUM, &reg, Some("cat_hmm")).expect("compile cat_hmm");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan cat_hmm");
    assert_eq!(plan.hmm_marginals.len(), 1);
    assert_eq!(
        plan.hmm_marginals[0].emission_family,
        DistFamily::Categorical
    );
    plan.replay_certificates().expect("cert replay");

    let states = 3_usize;
    let vocab = 10_usize;
    let y_cat: Vec<i64> = vec![0, 1, 2, 7, 8, 9, 4, 5];
    let t_len = y_cat.len();

    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_dim("Vocab", vocab)
        .with_ints("y", y_cat.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind cat_hmm");
    // Unconstrained dim: pi (2) + trans (3*2=6) + emit (3*9=27) = 35
    assert_eq!(posterior.layout().total_dim, 35);

    let pi = vec![0.4, 0.35, 0.25];
    let trans = vec![
        0.70, 0.20, 0.10, //
        0.15, 0.65, 0.20, //
        0.10, 0.25, 0.65,
    ];
    let emit = vec![
        0.28, 0.24, 0.18, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, // state 0 favors 0..2
        0.04, 0.04, 0.05, 0.18, 0.24, 0.22, 0.11, 0.04, 0.04, 0.04, // state 1 favors 3..6
        0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.08, 0.22, 0.24, 0.22, // state 2 favors 7..9
    ];
    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&emit);

    let q = posterior.inverse_transform(&theta).expect("inverse");
    let (_, log_jac) = posterior.forward_transform(&q).expect("forward");

    let mut eval = posterior.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_logp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_dim("Vocab", vocab)
        .with_ints("y", y_cat.clone());
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("emit_p", emit.clone());
    let ref_logp = RefInterpreter::new(&model)
        .eval_marginal_log_density(&ref_data, &ref_params, 20_000)
        .as_finite()
        .expect("finite ref marginal");
    assert_close(
        opt_logp - log_jac,
        ref_logp,
        1e-12,
        "Categorical HMM (K=3, V=10) marginal vs numenomics-ref",
    );
    check_central_fd_gradients(&posterior, &q, 1e-6, 1e-6);

    // FFBS exact state marginal parity.
    let mut log_emit = vec![0.0_f64; t_len * states];
    for (t, &k) in y_cat.iter().enumerate() {
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let kv = k as usize;
        for s in 0..states {
            log_emit[t * states + s] = emit[s * vocab + kv].ln();
        }
    }
    let exact_gamma = exact_fb_state_marginals(&pi, &trans, &log_emit, t_len);
    assert_ffbs_marginals_match_exact(&posterior, &q, &exact_gamma, 4000, 0.03, "cat_hmm_k3_v10");

    // 2. Hybrid Semi-Supervised Categorical HMM (unsupervised HMM + supervised observations -> bind_general).
    let semi_sup_hmm_num = r"
module test.semi_supervised_hmm

model semi_sup_hmm[seq Time, Sup, State, Vocab](
    y_unsup: int[Time],
    y_sup: int[Sup],
    z_sup: index[State][Sup],
) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        emit_p[s]: simplex[Vocab] ~ dirichlet(ones(Vocab))
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y_unsup[t] ~ categorical(emit_p[z[t]])
    }
    plate i in Sup {
        observe y_sup[i] ~ categorical(emit_p[z_sup[i]])
    }
}
";
    let ss_model =
        compile_source(semi_sup_hmm_num, &reg, Some("semi_sup_hmm")).expect("compile semi_sup");
    let ss_plan = compile_plan(&ss_model, CompileOptions::default()).expect("plan semi_sup");
    assert_eq!(ss_plan.hmm_marginals.len(), 1);
    ss_plan.replay_certificates().expect("semi_sup cert replay");

    let y_sup: Vec<i64> = vec![0, 4, 9, 1];
    let z_sup: Vec<i64> = vec![0, 1, 2, 0];
    let ss_bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("Sup", y_sup.len())
        .with_dim("State", states)
        .with_dim("Vocab", vocab)
        .with_ints("y_unsup", y_cat.clone())
        .with_ints("y_sup", y_sup.clone())
        .with_ints("z_sup", z_sup.clone());
    let ss_post = ReducedPosterior::bind(ss_plan, &ss_bound).expect("bind semi_sup_hmm");
    let ss_q = ss_post.inverse_transform(&theta).expect("ss inverse");
    let (_, ss_log_jac) = ss_post.forward_transform(&ss_q).expect("ss forward");
    let mut ss_eval = ss_post.evaluator();
    let mut ss_grad = vec![0.0_f64; ss_q.len()];
    let ss_opt_logp = ss_eval
        .value_grad(&ss_q, &mut ss_grad)
        .as_finite()
        .expect("finite semi_sup");
    let ss_ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("Sup", y_sup.len())
        .with_dim("State", states)
        .with_dim("Vocab", vocab)
        .with_ints("y_unsup", y_cat)
        .with_ints("y_sup", y_sup)
        .with_ints("z_sup", z_sup);
    let ss_ref_lp = RefInterpreter::new(&ss_model)
        .eval_marginal_log_density(&ss_ref_data, &ref_params, 20_000)
        .as_finite()
        .expect("finite semi_sup ref");
    assert_close(
        ss_opt_logp - ss_log_jac,
        ss_ref_lp,
        1e-12,
        "Semi-supervised Categorical HMM marginal vs numenomics-ref",
    );
    check_central_fd_gradients(&ss_post, &ss_q, 1e-6, 1e-6);

    // 3. CategoricalLogit HMM (`K = 3, V = 4`).
    let cat_logit_hmm_num = r"
module test.cat_logit_hmm

model cat_logit_hmm[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        plate v in Vocab {
            logits[s, v]: real ~ normal(0.0, 2.0)
        }
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical_logit(logits[z[t]])
    }
}
";
    let cl_model =
        compile_source(cat_logit_hmm_num, &reg, Some("cat_logit_hmm")).expect("compile cat_logit");
    let cl_plan = compile_plan(&cl_model, CompileOptions::default()).expect("plan cat_logit");
    assert_eq!(cl_plan.hmm_marginals.len(), 1);
    assert_eq!(
        cl_plan.hmm_marginals[0].emission_family,
        DistFamily::CategoricalLogit
    );
    cl_plan
        .replay_certificates()
        .expect("cat_logit cert replay");

    let y_cl: Vec<i64> = vec![0, 1, 3, 2, 0, 3];
    let cl_bound = BoundData::new()
        .with_dim("Time", y_cl.len())
        .with_dim("State", states)
        .with_dim("Vocab", 4)
        .with_ints("y", y_cl.clone());
    let cl_post = ReducedPosterior::bind(cl_plan, &cl_bound).expect("bind cat_logit");
    let logits = vec![
        1.5, 0.2, -0.8, -1.1, //
        -0.5, 1.3, 0.9, -0.4, //
        -1.2, -0.3, 0.4, 1.6,
    ];
    let mut cl_theta = Vec::new();
    cl_theta.extend_from_slice(&pi);
    cl_theta.extend_from_slice(&trans);
    cl_theta.extend_from_slice(&logits);
    let cl_q = cl_post.inverse_transform(&cl_theta).expect("cl inverse");
    let (_, cl_log_jac) = cl_post.forward_transform(&cl_q).expect("cl forward");
    let mut cl_eval = cl_post.evaluator();
    let mut cl_grad = vec![0.0_f64; cl_q.len()];
    let cl_opt_logp = cl_eval
        .value_grad(&cl_q, &mut cl_grad)
        .as_finite()
        .expect("finite cl");
    let cl_ref_data = DataEnv::new()
        .with_dim("Time", y_cl.len())
        .with_dim("State", states)
        .with_dim("Vocab", 4)
        .with_ints("y", y_cl.clone());
    let cl_ref_params = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("logits", logits.clone());
    let cl_ref_lp = RefInterpreter::new(&cl_model)
        .eval_marginal_log_density(&cl_ref_data, &cl_ref_params, 20_000)
        .as_finite()
        .expect("finite cl ref");
    assert_close(
        cl_opt_logp - cl_log_jac,
        cl_ref_lp,
        1e-12,
        "CategoricalLogit HMM marginal vs numenomics-ref",
    );
    check_central_fd_gradients(&cl_post, &cl_q, 1e-6, 1e-6);

    let mut cl_log_emit = vec![0.0_f64; y_cl.len() * states];
    for (t, &k) in y_cl.iter().enumerate() {
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let kv = k as usize;
        for s in 0..states {
            let row = &logits[s * 4..(s + 1) * 4];
            cl_log_emit[t * states + s] = row[kv] - log_sum_exp(row);
        }
    }
    let cl_gamma = exact_fb_state_marginals(&pi, &trans, &cl_log_emit, y_cl.len());
    assert_ffbs_marginals_match_exact(&cl_post, &cl_q, &cl_gamma, 4000, 0.03, "cat_logit_hmm");
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_bernoulli_and_bernoulli_logit_hmm_parity_grad_ffbs_and_pass5_reserve() {
    use numenomics_model::DistFamily;

    // 1. Bernoulli HMM with `unit_interval` detection probs (Capture-Recapture style).
    const BERN_HMM_NUM: &str = r"
module test.bern_hmm

model bern_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        p[s]: unit ~ beta(2.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ bernoulli(p[z[t]])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(BERN_HMM_NUM, &reg, Some("bern_hmm")).expect("compile bern");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan bern");
    assert_eq!(plan.hmm_marginals.len(), 1);
    assert_eq!(plan.hmm_marginals[0].emission_family, DistFamily::Bernoulli);
    plan.replay_certificates().expect("bern cert replay");

    let y_bin: Vec<i64> = vec![1, 1, 0, 1, 0, 0, 0, 1];
    let t_len = y_bin.len();
    let states = 2_usize;
    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_ints("y", y_bin.clone());
    let post = ReducedPosterior::bind(plan, &bound).expect("bind bern_hmm");

    let pi = vec![0.7, 0.3];
    let trans = vec![0.85, 0.15, 0.25, 0.75];
    let p = vec![0.82, 0.18];
    let mut theta = Vec::new();
    theta.extend_from_slice(&pi);
    theta.extend_from_slice(&trans);
    theta.extend_from_slice(&p);

    let q = post.inverse_transform(&theta).expect("inverse");
    let (_, lj) = post.forward_transform(&q).expect("forward");
    let mut eval = post.evaluator();
    let mut grad = vec![0.0_f64; q.len()];
    let opt_lp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");

    let ref_data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_ints("y", y_bin.clone());
    let ref_params = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("p", p.clone());
    let ref_lp = RefInterpreter::new(&model)
        .eval_marginal_log_density(&ref_data, &ref_params, 2048)
        .as_finite()
        .expect("finite bern ref");
    assert_close(
        opt_lp - lj,
        ref_lp,
        1e-12,
        "Bernoulli HMM vs numenomics-ref",
    );
    check_central_fd_gradients(&post, &q, 1e-6, 1e-6);

    let mut log_emit = vec![0.0_f64; t_len * states];
    for (t, &yt) in y_bin.iter().enumerate() {
        for s in 0..states {
            log_emit[t * states + s] = if yt == 1 {
                p[s].ln()
            } else {
                (1.0 - p[s]).ln()
            };
        }
    }
    let exact_gamma = exact_fb_state_marginals(&pi, &trans, &log_emit, t_len);
    assert_ffbs_marginals_match_exact(&post, &q, &exact_gamma, 4000, 0.03, "bernoulli_hmm");

    // 2. Hierarchical BernoulliLogit HMM: verifies Pass 5 `reserve_nc_vars` keeps `eta` in state_vars!
    let bern_logit_hier_num = r"
module test.bern_logit_hier_hmm

model bern_logit_hier[seq Time, State](y: int[Time]) {
    mu_eta: real ~ normal(0.0, 2.0)
    tau_eta: positive ~ exponential(1.0)
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(mu_eta, tau_eta)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ bernoulli_logit(eta[z[t]])
    }
}
";
    let bl_model = compile_source(bern_logit_hier_num, &reg, Some("bern_logit_hier"))
        .expect("compile bern_logit_hier");
    let bl_plan = compile_plan(&bl_model, CompileOptions::default()).expect("plan bern_logit_hier");
    assert_eq!(bl_plan.hmm_marginals.len(), 1);
    assert_eq!(
        bl_plan.hmm_marginals[0].emission_family,
        DistFamily::BernoulliLogit
    );
    assert!(
        bl_plan.non_centerings.is_empty(),
        "Pass 5 must reserve Pass 3 HMM emission param `eta` and NOT non-center it"
    );
    assert!(
        bl_plan
            .post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "eta"),
        "`eta` must remain in post_constrained.state_vars"
    );
    bl_plan.replay_certificates().expect("bl cert replay");

    let bl_post = ReducedPosterior::bind(bl_plan, &bound).expect("bind bern_logit_hier");
    let eta = vec![1.4, -1.2];
    let mut bl_theta = vec![0.1, 1.3];
    bl_theta.extend_from_slice(&pi);
    bl_theta.extend_from_slice(&trans);
    bl_theta.extend_from_slice(&eta);
    let bl_q = bl_post.inverse_transform(&bl_theta).expect("bl inverse");
    let (_, bl_log_jac) = bl_post.forward_transform(&bl_q).expect("bl forward");
    let mut bl_eval = bl_post.evaluator();
    let mut bl_grad = vec![0.0_f64; bl_q.len()];
    let bl_opt_logp = bl_eval
        .value_grad(&bl_q, &mut bl_grad)
        .as_finite()
        .expect("finite bl");
    let bl_ref_params = ParamEnv::new()
        .with_real("mu_eta", 0.1)
        .with_real("tau_eta", 1.3)
        .with_reals("pi", pi)
        .with_reals("trans", trans)
        .with_reals("eta", eta);
    let bl_ref_lp = RefInterpreter::new(&bl_model)
        .eval_marginal_log_density(&ref_data, &bl_ref_params, 2048)
        .as_finite()
        .expect("finite bl ref");
    assert_close(
        bl_opt_logp - bl_log_jac,
        bl_ref_lp,
        1e-12,
        "Hierarchical BernoulliLogit HMM marginal vs numenomics-ref",
    );
    check_central_fd_gradients(&bl_post, &bl_q, 1e-6, 1e-6);
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_extended_emission_families_parity_and_gradients() {
    use numenomics_model::DistFamily;

    let reg = ModuleRegistry::new();
    let pi = vec![0.6, 0.4];
    let trans = vec![0.8, 0.2, 0.3, 0.7];

    // Helper: compile, assert Pass 3 fires with expected family, verify cert, check exact
    // log_prob parity vs RefInterpreter (<= 1e-12), central FD grads, and FFBS determinism.
    let verify_case = |label: &str,
                       src: &str,
                       entry: &str,
                       expected_family: DistFamily,
                       bound: BoundData,
                       ref_data: DataEnv,
                       theta: Vec<f64>,
                       ref_params: ParamEnv| {
        let model = compile_source(src, &reg, Some(entry))
            .unwrap_or_else(|e| panic!("[{label}] compile failed: {e:?}"));
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("[{label}] plan failed: {e:?}"));
        assert_eq!(
            plan.hmm_marginals.len(),
            1,
            "[{label}] Pass 3 must eliminate z"
        );
        assert_eq!(
            plan.hmm_marginals[0].emission_family, expected_family,
            "[{label}] emission family mismatch"
        );
        plan.replay_certificates()
            .unwrap_or_else(|e| panic!("[{label}] cert replay failed: {e:?}"));

        let post = ReducedPosterior::bind(plan, &bound)
            .unwrap_or_else(|e| panic!("[{label}] bind failed: {e}"));
        let q = post.inverse_transform(&theta).expect("inverse");
        let (_, lj) = post.forward_transform(&q).expect("forward");
        let mut eval = post.evaluator();
        let mut grad = vec![0.0_f64; q.len()];
        let opt_lp = eval.value_grad(&q, &mut grad).as_finite().expect("finite");
        let ref_lp = RefInterpreter::new(&model)
            .eval_marginal_log_density(&ref_data, &ref_params, 2048)
            .as_finite()
            .expect("finite ref");
        assert_close(opt_lp - lj, ref_lp, 1e-12, label);
        check_central_fd_gradients(&post, &q, 1e-6, 1e-6);

        let z1 = post.reconstruct_discrete(&q, 77).expect("ffbs 1");
        let z2 = post.reconstruct_discrete(&q, 77).expect("ffbs 2");
        assert_eq!(z1["z"], z2["z"], "[{label}] FFBS must be deterministic");
    };

    // 1. PoissonLog
    {
        let y_int = vec![0_i64, 3, 5, 1, 0, 4];
        let eta = vec![1.2, -0.4];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&eta);
        verify_case(
            "poisson_log_hmm",
            r"
model poisson_log_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson_log(eta[z[t]])
    }
}
",
            "poisson_log_hmm",
            DistFamily::PoissonLog,
            BoundData::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone()),
            DataEnv::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("eta", eta),
        );
    }

    // 2. Binomial with per-time trial counts `n[t]`
    {
        let n_trials = vec![10_i64, 8, 12, 5, 9, 7];
        let y_int = vec![8_i64, 6, 3, 1, 7, 2];
        let p = vec![0.75, 0.25];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&p);
        verify_case(
            "binomial_hmm",
            r"
model binomial_hmm[seq Time, State](y: int[Time], n: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        p[s]: unit ~ beta(2.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ binomial(n[t], p[z[t]])
    }
}
",
            "binomial_hmm",
            DistFamily::Binomial,
            BoundData::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone())
                .with_ints("n", n_trials.clone()),
            DataEnv::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int)
                .with_ints("n", n_trials),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("p", p),
        );
    }

    // 3. BinomialLogit with constant trial count `10`
    {
        let y_int = vec![9_i64, 7, 2, 1, 8, 3];
        let eta = vec![1.1, -0.9];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&eta);
        verify_case(
            "binomial_logit_hmm",
            r"
model binomial_logit_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ binomial_logit(10, eta[z[t]])
    }
}
",
            "binomial_logit_hmm",
            DistFamily::BinomialLogit,
            BoundData::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone()),
            DataEnv::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("eta", eta),
        );
    }

    // 4. Exponential
    {
        let y_pos = vec![0.4, 0.7, 2.5, 3.1, 0.5, 1.9];
        let rate = vec![2.2, 0.45];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&rate);
        verify_case(
            "exponential_hmm",
            r"
model exponential_hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ exponential(rate[z[t]])
    }
}
",
            "exponential_hmm",
            DistFamily::Exponential,
            BoundData::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos.clone()),
            DataEnv::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("rate", rate),
        );
    }

    // 5. Gamma (per-state alpha & beta)
    {
        let y_pos = vec![0.6, 0.9, 3.2, 4.1, 0.8, 2.7];
        let alpha = vec![2.5, 5.0];
        let beta = vec![3.0, 1.4];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&alpha);
        theta.extend_from_slice(&beta);
        verify_case(
            "gamma_hmm",
            r"
model gamma_hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        alpha[s]: positive ~ exponential(1.0)
        beta[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ gamma(alpha[z[t]], beta[z[t]])
    }
}
",
            "gamma_hmm",
            DistFamily::Gamma,
            BoundData::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos.clone()),
            DataEnv::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("alpha", alpha)
                .with_reals("beta", beta),
        );
    }

    // 6. LogNormal
    {
        let y_pos = vec![0.5, 0.8, 4.2, 5.5, 0.6, 3.9];
        let mu = vec![-0.4, 1.5];
        let sigma = vec![0.5, 0.7];
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&mu);
        theta.extend_from_slice(&sigma);
        verify_case(
            "log_normal_hmm",
            r"
model log_normal_hmm[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: real ~ normal(0.0, 3.0)
        sigma[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ log_normal(mu[z[t]], sigma[z[t]])
    }
}
",
            "log_normal_hmm",
            DistFamily::LogNormal,
            BoundData::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos.clone()),
            DataEnv::new()
                .with_dim("Time", y_pos.len())
                .with_dim("State", 2)
                .with_reals("y", y_pos),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("mu", mu)
                .with_reals("sigma", sigma),
        );
    }

    // 7. StudentT (shared latent `nu`, per-state `mu`, shared `sigma`)
    {
        let y_real = vec![-2.1, -1.7, 2.5, 3.8, -1.9, 1.6];
        let nu = 4.5_f64;
        let mu = vec![-2.0, 2.2];
        let sigma = 0.8_f64;
        let mut theta = vec![nu];
        theta.extend_from_slice(&pi);
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&mu);
        theta.push(sigma);
        verify_case(
            "student_t_hmm",
            r"
model student_t_hmm[seq Time, State](y: real[Time]) {
    nu: positive ~ gamma(2.0, 0.2)
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: real ~ normal(0.0, 4.0)
    }
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ student_t(nu, mu[z[t]], sigma)
    }
}
",
            "student_t_hmm",
            DistFamily::StudentT,
            BoundData::new()
                .with_dim("Time", y_real.len())
                .with_dim("State", 2)
                .with_reals("y", y_real.clone()),
            DataEnv::new()
                .with_dim("Time", y_real.len())
                .with_dim("State", 2)
                .with_reals("y", y_real),
            theta,
            ParamEnv::new()
                .with_real("nu", nu)
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("mu", mu)
                .with_real("sigma", sigma),
        );
    }

    // 8. NegBinomial2 & NegBinomial2Log
    {
        let y_int = vec![0_i64, 1, 6, 9, 2, 7];
        let mu = vec![1.4, 7.5];
        let phi = 3.2_f64;
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&mu);
        theta.push(phi);
        verify_case(
            "neg_binomial_2_hmm",
            r"
model nb2_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: positive ~ exponential(0.5)
    }
    phi: positive ~ exponential(0.5)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ neg_binomial_2(mu[z[t]], phi)
    }
}
",
            "nb2_hmm",
            DistFamily::NegBinomial2,
            BoundData::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone()),
            DataEnv::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone()),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("mu", mu)
                .with_real("phi", phi),
        );

        let eta = vec![0.3, 2.0];
        let mut theta_log = pi.clone();
        theta_log.extend_from_slice(&trans);
        theta_log.extend_from_slice(&eta);
        theta_log.push(phi);
        verify_case(
            "neg_binomial_2_log_hmm",
            r"
model nb2_log_hmm[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    phi: positive ~ exponential(0.5)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ neg_binomial_2_log(eta[z[t]], phi)
    }
}
",
            "nb2_log_hmm",
            DistFamily::NegBinomial2Log,
            BoundData::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int.clone()),
            DataEnv::new()
                .with_dim("Time", y_int.len())
                .with_dim("State", 2)
                .with_ints("y", y_int),
            theta_log,
            ParamEnv::new()
                .with_reals("pi", pi.clone())
                .with_reals("trans", trans.clone())
                .with_reals("eta", eta)
                .with_real("phi", phi),
        );
    }

    // 9. Masked Normal HMM (`| mi(is_missing[t])` with `f64::NAN` entries)
    {
        let y_masked = vec![-2.1, f64::NAN, -1.8, 2.4, f64::NAN, 1.9];
        let miss = vec![0_i64, 1, 0, 0, 1, 0];
        let mu = vec![-2.0, 2.1];
        let sigma = 0.7_f64;
        let mut theta = pi.clone();
        theta.extend_from_slice(&trans);
        theta.extend_from_slice(&mu);
        theta.push(sigma);
        verify_case(
            "masked_normal_hmm",
            r"
model masked_norm_hmm[seq Time, State](y: real[Time], is_missing: bool[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: real ~ normal(0.0, 4.0)
    }
    sigma: positive ~ exponential(1.0)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ normal(mu[z[t]], sigma) | mi(is_missing[t])
    }
}
",
            "masked_norm_hmm",
            DistFamily::Normal,
            BoundData::new()
                .with_dim("Time", y_masked.len())
                .with_dim("State", 2)
                .with_reals("y", y_masked.clone())
                .with_ints("is_missing", miss.clone()),
            DataEnv::new()
                .with_dim("Time", y_masked.len())
                .with_dim("State", 2)
                .with_reals("y", y_masked)
                .with_ints("is_missing", miss),
            theta,
            ParamEnv::new()
                .with_reals("pi", pi)
                .with_reals("trans", trans)
                .with_reals("mu", mu)
                .with_real("sigma", sigma),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_neg_binomial_2_large_phi_1e16_matches_poisson_limit_and_fd_grads() {
    use numenomics_core::special::lgamma;

    let reg = ModuleRegistry::new();
    let y_int = vec![0_i64, 1, 4, 7, 2, 5];
    let t_len = y_int.len();
    let states = 2_usize;
    let bound = BoundData::new()
        .with_dim("Time", t_len)
        .with_dim("State", states)
        .with_ints("y", y_int.clone());

    let pi = vec![0.6, 0.4];
    let trans = vec![0.8, 0.2, 0.3, 0.7];
    let mu: Vec<f64> = vec![1.5, 6.0];
    let eta: Vec<f64> = mu.iter().map(|&m| m.ln()).collect();

    // Exact Poisson & PoissonLog baselines (flat/matching priors on pi, trans, mu/eta).
    let pois_src = r"
model pois_lim[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: positive ~ exponential(0.5)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(mu[z[t]])
    }
}
";
    let nb2_src = r"
model nb2_lim[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        mu[s]: positive ~ exponential(0.5)
    }
    phi: positive ~ half_normal(1e20)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ neg_binomial_2(mu[z[t]], phi)
    }
}
";
    let pois_log_src = r"
model pois_log_lim[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson_log(eta[z[t]])
    }
}
";
    let nb2_log_src = r"
model nb2_log_lim[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    phi: positive ~ half_normal(1e20)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ neg_binomial_2_log(eta[z[t]], phi)
    }
}
";

    let build_post = |src: &str, name: &str| {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert_eq!(plan.hmm_marginals.len(), 1);
        ReducedPosterior::bind(plan, &bound).expect("bind")
    };

    let pois_post = build_post(pois_src, "pois_lim");
    let nb2_post = build_post(nb2_src, "nb2_lim");
    let pois_log_post = build_post(pois_log_src, "pois_log_lim");
    let nb2_log_post = build_post(nb2_log_src, "nb2_log_lim");

    // 1. Central FD check on `NegBinomial2` and `NegBinomial2Log` across the asymptotic boundary
    //    (`phi = 2.5` direct, `phi = 1e7` and `phi = 1e8` asymptotic rising-factorial branch).
    for &phi in &[2.5_f64, 1e7, 1e8] {
        let mut th_nb2 = pi.clone();
        th_nb2.extend_from_slice(&trans);
        th_nb2.extend_from_slice(&mu);
        th_nb2.push(phi);
        let q_nb2 = nb2_post.inverse_transform(&th_nb2).expect("inv nb2");
        check_central_fd_gradients(&nb2_post, &q_nb2, 1e-6, 1e-5);

        let mut th_log = pi.clone();
        th_log.extend_from_slice(&trans);
        th_log.extend_from_slice(&eta);
        th_log.push(phi);
        let q_log = nb2_log_post
            .inverse_transform(&th_log)
            .expect("inv nb2_log");
        check_central_fd_gradients(&nb2_log_post, &q_log, 1e-6, 1e-5);
    }

    // 2. Extreme Poisson limit `phi = 1e16`: zero cancellation in log_prob, d_mu, d_eta, AND d_phi!
    let phi = 1e16_f64;
    let half_norm_prior_phi = |p: f64| {
        let s = 1e20_f64;
        let z = p / s;
        std::f64::consts::LN_2 - 0.5 * (2.0 * std::f64::consts::PI).ln() - s.ln() - 0.5 * z * z
    };
    let half_norm_d_logphi = |p: f64| {
        let s = 1e20_f64;
        let z = p / s;
        // d/d(log phi) [prior(phi) + log_jac(log phi)] = -z^2 + 1.0
        1.0 - z * z
    };

    // Exact Poisson forward-backward posterior marginals for analytical first-order d_phi check.
    let mut pois_emit = vec![0.0_f64; t_len * states];
    for (t, &yi) in y_int.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let yt = yi as f64;
        for s in 0..states {
            pois_emit[t * states + s] = yt * mu[s].ln() - mu[s] - lgamma(yt + 1.0);
        }
    }
    let gamma_pois = exact_fb_state_marginals(&pi, &trans, &pois_emit, t_len);
    let mut expected_lik_d_logphi = 0.0_f64;
    for (t, &yi) in y_int.iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let yt = yi as f64;
        for s in 0..states {
            // phi * d/d(phi) log p_NB2(y | mu, phi) = (y - (y - mu)^2) / (2 * phi) + O(phi^-2)
            expected_lik_d_logphi += gamma_pois[t][s] * (yt - (yt - mu[s]).powi(2)) / (2.0 * phi);
        }
    }

    // 2a. NegBinomial2 vs Poisson at phi = 1e16
    {
        let mut th_p = pi.clone();
        th_p.extend_from_slice(&trans);
        th_p.extend_from_slice(&mu);
        let q_p = pois_post.inverse_transform(&th_p).expect("inv pois");
        let mut eval_p = pois_post.evaluator();
        let mut g_p = vec![0.0_f64; q_p.len()];
        let lp_p = eval_p.value_grad(&q_p, &mut g_p).as_finite().expect("pois");

        let mut th_nb = th_p;
        th_nb.push(phi);
        let q_nb = nb2_post.inverse_transform(&th_nb).expect("inv nb2");
        let mut eval_nb = nb2_post.evaluator();
        let mut g_nb = vec![0.0_f64; q_nb.len()];
        let lp_nb = eval_nb
            .value_grad(&q_nb, &mut g_nb)
            .as_finite()
            .expect("nb2 1e16");

        // Subtract phi prior + LowerExp Jacobian (`ln(phi)`) to isolate marginal log-lik.
        let nb_minus_phi_prior = lp_nb - half_norm_prior_phi(phi) - phi.ln();
        assert_close(
            nb_minus_phi_prior,
            lp_p,
            1e-11,
            "NegBinomial2(phi=1e16) marginal log_prob vs Poisson limit",
        );
        for coord in 0..q_p.len() {
            assert_close(
                g_nb[coord],
                g_p[coord],
                1e-11,
                &format!("NegBinomial2(phi=1e16) grad[{coord}] vs Poisson limit"),
            );
        }
        // At `phi = 1e16`, `lik_d_logphi ~ -7e-17` is below `f64::EPSILON` relative to the `+1.0`
        // `LowerExp` log-Jacobian, so verify `g_nb[phi]` matches `half_norm_d_logphi(phi)` to
        // machine precision (zero cancellation blow-up) and check `lik_d_logphi` directly at
        // `phi = 1e10` (deep inside the asymptotic branch `phi > 1e6 * (y + 1)`).
        assert_close(
            g_nb[q_p.len()],
            half_norm_d_logphi(phi) + expected_lik_d_logphi,
            1e-15,
            "NegBinomial2(phi=1e16) d_logphi finite and exact",
        );
        let phi_10 = 1e10_f64;
        let mut th_10 = pi.clone();
        th_10.extend_from_slice(&trans);
        th_10.extend_from_slice(&mu);
        th_10.push(phi_10);
        let q_10 = nb2_post.inverse_transform(&th_10).expect("inv nb2 1e10");
        let mut g_10 = vec![0.0_f64; q_10.len()];
        let _ = eval_nb
            .value_grad(&q_10, &mut g_10)
            .as_finite()
            .expect("nb2 1e10");
        let lik_d_logphi_10 = g_10[q_p.len()] - half_norm_d_logphi(phi_10);
        let exp_d_logphi_10 = expected_lik_d_logphi * (phi / phi_10);
        assert!(
            (lik_d_logphi_10 - exp_d_logphi_10).abs() <= 1e-4 * exp_d_logphi_10.abs(),
            "NegBinomial2(phi=1e10) lik d_logphi={lik_d_logphi_10:.6e} vs expected={exp_d_logphi_10:.6e}"
        );
        // FFBS must succeed cleanly at phi = 1e16!
        let z_nb = nb2_post.reconstruct_discrete(&q_nb, 99).expect("nb2 ffbs");
        assert_eq!(z_nb["z"].len(), t_len);
    }

    // 2b. NegBinomial2Log vs PoissonLog at phi = 1e16
    {
        let mut th_p = pi.clone();
        th_p.extend_from_slice(&trans);
        th_p.extend_from_slice(&eta);
        let q_p = pois_log_post
            .inverse_transform(&th_p)
            .expect("inv pois_log");
        let mut eval_p = pois_log_post.evaluator();
        let mut g_p = vec![0.0_f64; q_p.len()];
        let lp_p = eval_p
            .value_grad(&q_p, &mut g_p)
            .as_finite()
            .expect("pois_log");

        let mut th_nb = th_p;
        th_nb.push(phi);
        let q_nb = nb2_log_post.inverse_transform(&th_nb).expect("inv nb2_log");
        let mut eval_nb = nb2_log_post.evaluator();
        let mut g_nb = vec![0.0_f64; q_nb.len()];
        let lp_nb = eval_nb
            .value_grad(&q_nb, &mut g_nb)
            .as_finite()
            .expect("nb2_log 1e16");

        let nb_minus_phi_prior = lp_nb - half_norm_prior_phi(phi) - phi.ln();
        assert_close(
            nb_minus_phi_prior,
            lp_p,
            1e-11,
            "NegBinomial2Log(phi=1e16) marginal log_prob vs PoissonLog limit",
        );
        for coord in 0..q_p.len() {
            assert_close(
                g_nb[coord],
                g_p[coord],
                1e-11,
                &format!("NegBinomial2Log(phi=1e16) grad[{coord}] vs PoissonLog limit"),
            );
        }
        assert_close(
            g_nb[q_p.len()],
            half_norm_d_logphi(phi) + expected_lik_d_logphi,
            1e-15,
            "NegBinomial2Log(phi=1e16) d_logphi finite and exact",
        );
        let phi_10 = 1e10_f64;
        let mut th_10 = pi;
        th_10.extend_from_slice(&trans);
        th_10.extend_from_slice(&eta);
        th_10.push(phi_10);
        let q_10 = nb2_log_post
            .inverse_transform(&th_10)
            .expect("inv nb2_log 1e10");
        let mut g_10 = vec![0.0_f64; q_10.len()];
        let _ = eval_nb
            .value_grad(&q_10, &mut g_10)
            .as_finite()
            .expect("nb2_log 1e10");
        let lik_d_logphi_10 = g_10[q_p.len()] - half_norm_d_logphi(phi_10);
        let exp_d_logphi_10 = expected_lik_d_logphi * (phi / phi_10);
        assert!(
            (lik_d_logphi_10 - exp_d_logphi_10).abs() <= 1e-4 * exp_d_logphi_10.abs(),
            "NegBinomial2Log(phi=1e10) lik d_logphi={lik_d_logphi_10:.6e} vs expected={exp_d_logphi_10:.6e}"
        );
        let z_nb = nb2_log_post
            .reconstruct_discrete(&q_nb, 99)
            .expect("nb2_log ffbs");
        assert_eq!(z_nb["z"].len(), t_len);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn pass3_hmm_rejects_non_integer_out_of_range_and_nonfinite_mask() {
    use numenomics_model::Outcome;

    let reg = ModuleRegistry::new();
    let assert_outside_support = |src: &str, name: &str, bound: BoundData| {
        let model = compile_source(src, &reg, Some(name)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert_eq!(plan.hmm_marginals.len(), 1, "[{name}] Pass 3 must fire");
        let post = ReducedPosterior::bind(plan, &bound).expect("bind");
        let dim = post.layout().total_dim;
        let q = vec![0.0_f64; dim];
        let mut grad = vec![0.0_f64; dim];
        let mut eval = post.evaluator();
        assert_eq!(
            eval.value_grad(&q, &mut grad),
            Outcome::OutsideSupport,
            "[{name}] invalid observation must return OutsideSupport"
        );
        assert!(grad.iter().all(|g| g.is_finite()));
    };

    // 1. Non-integer `y` on Poisson and PoissonLog -> OutsideSupport.
    assert_outside_support(
        r"
model pois_frac[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]])
    }
}
",
        "pois_frac",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![2.5, 1.0]),
    );
    assert_outside_support(
        r"
model pois_log_frac[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson_log(eta[z[t]])
    }
}
",
        "pois_log_frac",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![1.0, 3.25]),
    );

    // 2. Non-integer `y`, non-integer `n`, and `y > n` on Binomial / BinomialLogit -> OutsideSupport.
    let binom_src = r"
model binom_bad[seq Time, State](y: real[Time], n: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ binomial_logit(n[t], eta[z[t]])
    }
}
";
    assert_outside_support(
        binom_src,
        "binom_bad",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![2.5, 1.0])
            .with_reals("n", vec![5.0, 5.0]),
    );
    assert_outside_support(
        binom_src,
        "binom_bad",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![2.0, 1.0])
            .with_reals("n", vec![5.5, 5.0]),
    );
    assert_outside_support(
        binom_src,
        "binom_bad",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![6.0, 1.0])
            .with_reals("n", vec![5.0, 5.0]),
    );

    // 3. Out-of-range `y = 2` on BernoulliLogit and `y = -1` / `y = V` on Categorical -> OutsideSupport.
    assert_outside_support(
        r"
model bern_bad[seq Time, State](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        eta[s]: real ~ normal(0.0, 2.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ bernoulli_logit(eta[z[t]])
    }
}
",
        "bern_bad",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_ints("y", vec![2, 0]),
    );
    assert_outside_support(
        r"
model cat_bad[seq Time, State, Vocab](y: int[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        emit_p[s]: simplex[Vocab] ~ dirichlet(ones(Vocab))
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ categorical(emit_p[z[t]])
    }
}
",
        "cat_bad",
        BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_dim("Vocab", 3)
            .with_ints("y", vec![-1, 0]),
    );

    // 4. Non-finite `| mi(mask)` expression (`0.0 / 0.0`) must fail closed at bind time!
    {
        let bad_mask_src = r"
model hmm_nan_mask[seq Time, State](y: real[Time], a: real[Time], b: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
        rate[s]: positive ~ exponential(1.0)
    }
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t == 0, pi, trans[z[t - 1]]))
        observe y[t] ~ poisson(rate[z[t]]) | mi((a[t] / b[t]) > 0.0)
    }
}
";
        let model = compile_source(bad_mask_src, &reg, Some("hmm_nan_mask")).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert_eq!(plan.hmm_marginals.len(), 1);
        let bound = BoundData::new()
            .with_dim("Time", 2)
            .with_dim("State", 2)
            .with_reals("y", vec![1.0, 2.0])
            .with_reals("a", vec![0.0, 1.0])
            .with_reals("b", vec![0.0, 1.0]);
        assert!(
            ReducedPosterior::bind(plan, &bound).is_err(),
            "non-finite `| mi(0/0 > 0)` mask must fail closed at bind time"
        );
    }
}
