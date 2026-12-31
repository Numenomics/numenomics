//! Conformance suite: six canonical `.num` models (eight schools, horseshoe,
//! GLMM, HMM, GP, BNN) + formatter round-trip hash parity + Day-1 trap rejections.

use numenomics_model::{CheckErrorKind, Evaluator, FaultKind, Outcome};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{CompileError, ModuleRegistry, compile_source, format_source};
use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual:.12}, expected={expected:.12}, diff={:.3e} > tol={tol:.1e}",
        (actual - expected).abs()
    );
}

fn check_roundtrip_and_compile(src: &str, entry: &str) -> numenomics_model::Model {
    let reg = ModuleRegistry::new();
    let m1 = compile_source(src, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e}"));
    let fmt1 = format_source(src).unwrap_or_else(|e| panic!("failed to format `{entry}`: {e}"));
    let fmt2 = format_source(&fmt1).unwrap_or_else(|e| panic!("failed to reformat `{entry}`: {e}"));
    assert_eq!(fmt1, fmt2, "formatter not idempotent on `{entry}`");

    let m2 = compile_source(&fmt1, &reg, Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile formatted `{entry}`: {e}"));
    assert_eq!(
        m1.content_hash(),
        m2.content_hash(),
        "formatted round-trip changed canonical Model IR hash on `{entry}`"
    );
    m1
}

fn normal_logpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn half_normal_logpdf(x: f64, sigma: f64) -> f64 {
    let z = x / sigma;
    LN_2 - 0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn half_cauchy_logpdf(x: f64, scale: f64) -> f64 {
    let z = x / scale;
    LN_2 - PI.ln() - scale.ln() - (z * z).ln_1p()
}

fn exp_logpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

// ============================================================================
// 1. EIGHT SCHOOLS (with hygienic submodel reuse + emit)
// ============================================================================

const EIGHT_SCHOOLS_NUM: &str = r"
module canonical.eight_schools

model varying_intercept[Group](mu: real) {
    tau: positive ~ half_cauchy(5)
    plate g in Group {
        theta[g] ~ normal(mu, tau)
    }
    return theta
}

model eight_schools[School](
    y: real[School],
    se: positive[School]
) {
    mu ~ normal(0, 5)
    theta = varying_intercept[School](mu)
    plate s in School {
        observe y[s] ~ normal(theta[s], se[s])
    }
    emit school_effect = theta
}
";

#[test]
fn gate1_model1_eight_schools() {
    let model = check_roundtrip_and_compile(EIGHT_SCHOOLS_NUM, "eight_schools");

    let y = vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let se = vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let mu = 4.2;
    let tau = 3.1;
    let theta = vec![6.0, 5.1, 2.3, 4.9, 3.0, 3.8, 7.4, 5.5];

    let data = DataEnv::new()
        .with_dim("School", 8)
        .with_reals("y", y.clone())
        .with_reals("se", se.clone());
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("theta.tau", tau)
        .with_reals("theta.theta", theta.clone());

    let interp = RefInterpreter::new(&model);
    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite logp");

    // Independent closed-form analytic log-density
    let mut expected = normal_logpdf(mu, 0.0, 5.0) + half_cauchy_logpdf(tau, 5.0);
    for i in 0..8 {
        expected += normal_logpdf(theta[i], mu, tau) + normal_logpdf(y[i], theta[i], se[i]);
    }
    assert_close(actual, expected, 1e-12, "eight_schools logp");

    // Independent analytic gradients vs FD oracle
    let (val, grads) = interp.eval_grad_fd(&data, &params, 1e-6).expect("grad");
    assert_close(val, expected, 1e-12, "eight_schools val");

    let d_mu = -mu / 25.0 + theta.iter().map(|&t| (t - mu) / (tau * tau)).sum::<f64>();
    let d_tau = -(2.0 * tau) / (25.0 + tau * tau) - 8.0 / tau
        + theta
            .iter()
            .map(|&t| (t - mu).powi(2) / tau.powi(3))
            .sum::<f64>();
    assert_close(grads["mu"][0], d_mu, 1e-6, "eight_schools d/dmu");
    assert_close(grads["theta.tau"][0], d_tau, 1e-6, "eight_schools d/dtau");
    for i in 0..8 {
        let d_ti = -(theta[i] - mu) / (tau * tau) + (y[i] - theta[i]) / (se[i] * se[i]);
        assert_close(
            grads["theta.theta"][i],
            d_ti,
            1e-6,
            &format!("eight_schools d/dtheta[{i}]"),
        );
    }

    // Emitted generated quantity check
    let emits = interp.eval_emits(&data, &params).expect("emits");
    assert_eq!(emits["school_effect"], theta);

    // Pure Evaluator trait seam check
    let mut evaluator = interp
        .bind_evaluator(data, BTreeMap::new(), 1e-6)
        .expect("bind evaluator");
    assert_eq!(evaluator.dim(), 10);
    let mut q = vec![mu, tau];
    q.extend_from_slice(&theta);
    let mut g = vec![0.0; 10];
    let out = evaluator.value_grad(&q, &mut g);
    assert_close(
        out.as_finite().expect("finite"),
        expected,
        1e-12,
        "evaluator seam",
    );
    assert_close(g[0], d_mu, 1e-6, "evaluator g[0]");
    assert_close(g[1], d_tau, 1e-6, "evaluator g[1]");
}

// ============================================================================
// 2. HORSESHOE REGRESSION
// ============================================================================

const HORSESHOE_NUM: &str = r"
module canonical.horseshoe

model horseshoe[Obs, P](
    x: real[Obs, P],
    y: real[Obs]
) {
    tau: positive ~ half_cauchy(1)
    sigma: positive ~ half_normal(2)
    plate p in P {
        lambda[p]: positive ~ half_cauchy(1)
        beta[p] ~ normal(0, tau * lambda[p])
    }
    mu = x @ beta
    plate i in Obs {
        observe y[i] ~ normal(mu[i], sigma)
    }
}
";

#[test]
fn gate1_model2_horseshoe() {
    let model = check_roundtrip_and_compile(HORSESHOE_NUM, "horseshoe");

    let n = 4;
    let p = 3;
    let x = vec![
        1.0, 0.5, -0.2, //
        -0.3, 1.2, 0.7, //
        0.8, -0.4, 1.1, //
        -0.5, 0.2, -0.9,
    ];
    let y = vec![0.9, -0.4, 1.3, -0.8];
    let tau = 0.6;
    let sigma = 0.8;
    let lambda = vec![0.4, 1.5, 0.9];
    let beta = vec![0.3, -0.7, 0.5];

    let data = DataEnv::new()
        .with_dim("Obs", n)
        .with_dim("P", p)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let params = ParamEnv::new()
        .with_real("tau", tau)
        .with_real("sigma", sigma)
        .with_reals("lambda", lambda.clone())
        .with_reals("beta", beta.clone());

    let interp = RefInterpreter::new(&model);
    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite");

    let mut expected = half_cauchy_logpdf(tau, 1.0) + half_normal_logpdf(sigma, 2.0);
    for j in 0..p {
        expected +=
            half_cauchy_logpdf(lambda[j], 1.0) + normal_logpdf(beta[j], 0.0, tau * lambda[j]);
    }
    let mut mu = vec![0.0; n];
    for i in 0..n {
        for j in 0..p {
            mu[i] += x[i * p + j] * beta[j];
        }
        expected += normal_logpdf(y[i], mu[i], sigma);
    }
    assert_close(actual, expected, 1e-12, "horseshoe logp");

    let (_, grads) = interp.eval_grad_fd(&data, &params, 1e-6).expect("grad");
    for j in 0..p {
        let s_j = tau * lambda[j];
        let mut d_bj = -beta[j] / (s_j * s_j);
        for i in 0..n {
            d_bj += (y[i] - mu[i]) * x[i * p + j] / (sigma * sigma);
        }
        assert_close(
            grads["beta"][j],
            d_bj,
            1e-6,
            &format!("horseshoe d/dbeta[{j}]"),
        );
    }
}

// ============================================================================
// 3. GLMM (Hierarchical Logistic Mixed Model with Nested IndexMap)
// ============================================================================

const GLMM_NUM: &str = r"
module canonical.glmm

model glmm[Group, Obs: nested(Group, group), P](
    group: index[Group][Obs],
    x: real[Obs, P],
    y: int[Obs]
) {
    alpha ~ normal(0, 2)
    sigma_u: positive ~ exponential(1)
    plate p in P {
        beta[p] ~ normal(0, 1)
    }
    plate g in Group {
        u[g] ~ normal(0, sigma_u)
    }
    lin = x @ beta
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha + lin[i] + u[group[i]])
    }
}
";

#[test]
fn gate1_model3_glmm() {
    let model = check_roundtrip_and_compile(GLMM_NUM, "glmm");

    let groups: Vec<usize> = vec![0, 0, 1, 1, 2, 2];
    let n_obs = 6;
    let g_n = 3;
    let n_feat = 2;
    let x_mat = vec![
        0.5, -0.2, //
        -0.4, 0.9, //
        1.1, 0.3, //
        -0.7, -0.5, //
        0.2, 0.8, //
        0.9, -1.0,
    ];
    let y_obs: Vec<i64> = vec![1, 0, 1, 0, 1, 1];
    let alpha = 0.25;
    let sigma_u = 0.9;
    let beta = vec![0.7, -0.35];
    let u_eff = vec![0.4, -0.6, 0.2];

    let data = DataEnv::new()
        .with_dim("Group", g_n)
        .with_dim("Obs", n_obs)
        .with_dim("P", n_feat)
        .with_indices("group", &groups)
        .with_reals("x", x_mat.clone())
        .with_ints("y", y_obs.clone());
    let params = ParamEnv::new()
        .with_real("alpha", alpha)
        .with_real("sigma_u", sigma_u)
        .with_reals("beta", beta.clone())
        .with_reals("u", u_eff.clone());

    let interp = RefInterpreter::new(&model);
    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite");

    let mut expected = normal_logpdf(alpha, 0.0, 2.0) + exp_logpdf(sigma_u, 1.0);
    for &b in &beta {
        expected += normal_logpdf(b, 0.0, 1.0);
    }
    for &ug in &u_eff {
        expected += normal_logpdf(ug, 0.0, sigma_u);
    }
    let mut etas = vec![0.0; n_obs];
    for i in 0..n_obs {
        let eta = alpha
            + x_mat[i * n_feat] * beta[0]
            + x_mat[i * n_feat + 1] * beta[1]
            + u_eff[groups[i]];
        etas[i] = eta;
        expected += if y_obs[i] == 1 {
            -softplus(-eta)
        } else {
            -softplus(eta)
        };
    }
    assert_close(actual, expected, 1e-12, "glmm logp");

    let (_, grads) = interp.eval_grad_fd(&data, &params, 1e-6).expect("grad");
    #[allow(clippy::cast_precision_loss)]
    let d_alpha: f64 = -alpha / 4.0
        + (0..n_obs)
            .map(|i| (y_obs[i] as f64) - sigmoid(etas[i]))
            .sum::<f64>();
    assert_close(grads["alpha"][0], d_alpha, 1e-6, "glmm d/dalpha");
}

// ============================================================================
// 4. HMM (First-class Finite(State) discrete latent + Seq Time + guarded select)
// ============================================================================

const HMM_NUM: &str = r"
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

#[test]
fn gate1_model4_hmm_joint_and_exact_forward_marginal() {
    let model = check_roundtrip_and_compile(HMM_NUM, "hmm");

    let y = vec![-1.8, -2.1, 1.7, 2.3, 1.9];
    let t_len = y.len();
    let k = 2usize;

    let pi = vec![0.6, 0.4];
    let trans = vec![0.8, 0.2, 0.3, 0.7]; // 2x2 row-major
    let mu = vec![-2.0, 2.0];
    let sigma = vec![0.7, 0.9];
    let z_path = vec![0usize, 0, 1, 1, 1];

    let data = DataEnv::new()
        .with_dim("Time", t_len)
        .with_dim("State", k)
        .with_reals("y", y.clone());

    let params_joint = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("mu", mu.clone())
        .with_reals("sigma", sigma.clone())
        .with_discrete("z", z_path.clone());

    let interp = RefInterpreter::new(&model);
    let joint_actual = interp
        .eval_log_density(&data, &params_joint)
        .as_finite()
        .expect("finite joint HMM");

    // Dirichlet(1, 1) has log-density log(Gamma(2) / (Gamma(1)*Gamma(1))) = 0
    let mut prior_logp = 0.0;
    for s in 0..k {
        prior_logp += normal_logpdf(mu[s], 0.0, 5.0) + half_normal_logpdf(sigma[s], 2.0);
    }
    let mut path_logp = pi[z_path[0]].ln() + normal_logpdf(y[0], mu[z_path[0]], sigma[z_path[0]]);
    for t in 1..t_len {
        path_logp += trans[z_path[t - 1] * k + z_path[t]].ln()
            + normal_logpdf(y[t], mu[z_path[t]], sigma[z_path[t]]);
    }
    assert_close(
        joint_actual,
        prior_logp + path_logp,
        1e-12,
        "hmm joint logp",
    );

    // Now test exact discrete marginalization (unbound `z`) vs independent forward algorithm!
    let params_marg = ParamEnv::new()
        .with_reals("pi", pi.clone())
        .with_reals("trans", trans.clone())
        .with_reals("mu", mu.clone())
        .with_reals("sigma", sigma.clone());

    let marg_actual = interp
        .eval_marginal_log_density(&data, &params_marg, 1024)
        .as_finite()
        .expect("finite marginal HMM");

    // Independent textbook forward algorithm
    let mut alpha: Vec<f64> = (0..k)
        .map(|s| pi[s].ln() + normal_logpdf(y[0], mu[s], sigma[s]))
        .collect();
    for &yt in y.iter().skip(1) {
        let mut next = vec![f64::NEG_INFINITY; k];
        for s_next in 0..k {
            let terms: Vec<f64> = (0..k)
                .map(|s_prev| alpha[s_prev] + trans[s_prev * k + s_next].ln())
                .collect();
            let m = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + terms.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
            next[s_next] = lse + normal_logpdf(yt, mu[s_next], sigma[s_next]);
        }
        alpha = next;
    }
    let m = alpha.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let forward_ll = m + alpha.iter().map(|&v| (v - m).exp()).sum::<f64>().ln();
    assert_close(
        marg_actual,
        prior_logp + forward_ll,
        1e-12,
        "hmm exact marginal vs forward algorithm",
    );

    // Budget enforcement check (RFC §8 Rule 3): K^T = 32 > 16 must return FaultKind::BudgetExceeded
    let budget_err = interp.eval_marginal_log_density(&data, &params_marg, 16);
    assert!(matches!(
        budget_err,
        Outcome::Fault {
            kind: FaultKind::BudgetExceeded,
            ..
        }
    ));
}

// ============================================================================
// 5. GAUSSIAN PROCESS (Structured LinOp::Kernel(Rbf) + LinOp::Diag)
// ============================================================================

const GP_NUM: &str = r"
module canonical.gp

model gp[N](
    x: real[N],
    y: real[N]
) {
    alpha: positive ~ half_normal(2)
    ell: positive ~ half_normal(2)
    sigma: positive ~ exponential(1)
    cov = rbf(x, alpha, ell) + diag(sigma ^ 2 + 1e-6, N)
    observe y ~ mv_normal(zeros(N), cov)
}
";

#[test]
fn gate1_model5_gp() {
    let model = check_roundtrip_and_compile(GP_NUM, "gp");

    let x = vec![0.0, 0.5, 1.3, 2.1, 3.0];
    let y = vec![0.4, 0.9, -0.2, -0.7, 0.1];
    let n = x.len();
    let alpha = 1.2;
    let ell = 0.85;
    let sigma = 0.3;

    let data = DataEnv::new()
        .with_dim("N", n)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let params = ParamEnv::new()
        .with_real("alpha", alpha)
        .with_real("ell", ell)
        .with_real("sigma", sigma);

    let interp = RefInterpreter::new(&model);
    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite GP logp");

    // Independent GP marginal likelihood calculation
    let mut k_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let d = x[i] - x[j];
            k_mat[i * n + j] = (alpha * alpha) * (-0.5 * d * d / (ell * ell)).exp();
            if i == j {
                k_mat[i * n + j] += sigma * sigma + 1e-6;
            }
        }
    }
    let l = numenomics_ref::math::cholesky_lower(n, &k_mat).expect("PD");
    let sol = numenomics_ref::math::solve_lower(n, &l, &y).expect("solve");
    let quad: f64 = sol.iter().map(|v| v * v).sum();
    let log_det_half: f64 = (0..n).map(|i| l[i * n + i].ln()).sum();
    #[allow(clippy::cast_precision_loss)]
    let expected =
        half_normal_logpdf(alpha, 2.0) + half_normal_logpdf(ell, 2.0) + exp_logpdf(sigma, 1.0)
            - 0.5 * (n as f64) * (2.0 * PI).ln()
            - log_det_half
            - 0.5 * quad;

    assert_close(actual, expected, 1e-12, "gp logp");

    // Verify finite-difference gradients are finite and nonzero
    let (_, grads) = interp.eval_grad_fd(&data, &params, 1e-6).expect("gp grad");
    assert!(grads["alpha"][0].is_finite() && grads["alpha"][0].abs() > 1e-6);
    assert!(grads["ell"][0].is_finite() && grads["ell"][0].abs() > 1e-6);
    assert!(grads["sigma"][0].is_finite() && grads["sigma"][0].abs() > 1e-6);
}

// ============================================================================
// 6. BAYESIAN NEURAL NETWORK (2-Layer MLP via Contract + Map(Tanh) + DimId broadcast)
// ============================================================================

const BNN_NUM: &str = r"
module canonical.bnn

model bnn[Obs, In, Hidden, Out](
    x: real[Obs, In],
    y: real[Obs, Out]
) {
    w1: real[In, Hidden] ~ normal(0, 1)
    b1: real[Hidden] ~ normal(0, 1)
    w2: real[Hidden, Out] ~ normal(0, 1)
    b2: real[Out] ~ normal(0, 1)
    sigma: positive ~ half_normal(1)

    h = tanh(x @ w1 + b1)
    pred = h @ w2 + b2

    plate i in Obs {
        plate o in Out {
            observe y[i, o] ~ normal(pred[i, o], sigma)
        }
    }
}
";

#[test]
fn gate1_model6_bnn() {
    let model = check_roundtrip_and_compile(BNN_NUM, "bnn");

    let (n, d_in, d_h, d_out) = (3, 2, 4, 1);
    let x = vec![0.5, -0.3, -1.1, 0.8, 0.2, 1.4];
    let y = vec![0.7, -0.5, 1.2];
    let w1 = vec![0.2, -0.4, 0.6, -0.1, -0.5, 0.3, -0.2, 0.7];
    let b1 = vec![0.1, -0.2, 0.05, 0.3];
    let w2 = vec![0.4, -0.6, 0.5, 0.2];
    let b2 = vec![-0.15];
    let sigma = 0.5;

    let data = DataEnv::new()
        .with_dim("Obs", n)
        .with_dim("In", d_in)
        .with_dim("Hidden", d_h)
        .with_dim("Out", d_out)
        .with_reals("x", x.clone())
        .with_reals("y", y.clone());
    let params = ParamEnv::new()
        .with_reals("w1", w1.clone())
        .with_reals("b1", b1.clone())
        .with_reals("w2", w2.clone())
        .with_reals("b2", b2.clone())
        .with_real("sigma", sigma);

    let interp = RefInterpreter::new(&model);
    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite BNN logp");

    // Independent manual forward pass + Gaussian priors/likelihood
    let mut expected = half_normal_logpdf(sigma, 1.0);
    for &v in w1.iter().chain(&b1).chain(&w2).chain(&b2) {
        expected += normal_logpdf(v, 0.0, 1.0);
    }
    let mut preds = vec![0.0; n * d_out];
    for i in 0..n {
        let mut h = vec![0.0; d_h];
        for j in 0..d_h {
            let mut acc = b1[j];
            for k in 0..d_in {
                acc += x[i * d_in + k] * w1[k * d_h + j];
            }
            h[j] = acc.tanh();
        }
        for o in 0..d_out {
            let mut acc = b2[o];
            for j in 0..d_h {
                acc += h[j] * w2[j * d_out + o];
            }
            preds[i * d_out + o] = acc;
            expected += normal_logpdf(y[i * d_out + o], acc, sigma);
        }
    }
    assert_close(actual, expected, 1e-12, "bnn logp");

    // Check analytic gradient wrt b2[0] against FD oracle
    let (_, grads) = interp.eval_grad_fd(&data, &params, 1e-6).expect("bnn grad");
    let d_b2 = -b2[0]
        + (0..n)
            .map(|i| (y[i] - preds[i]) / (sigma * sigma))
            .sum::<f64>();
    assert_close(grads["b2"][0], d_b2, 1e-6, "bnn d/db2[0]");
}

// ============================================================================
// DAY-1 NEGATIVE CONFORMANCE & EXPLICIT FAULT TESTS
// ============================================================================

#[test]
fn rejects_equal_size_positional_broadcast_in_num() {
    let bad = r"
model bad_broadcast[A = 8, B = 8](xa: real[A], xb: real[B]) {
    z = xa + xb
    emit out = z
}
";
    let reg = ModuleRegistry::new();
    let err = compile_source(bad, &reg, Some("bad_broadcast")).expect_err("must reject [A]+[B]");
    match err {
        CompileError::Check(errs) => {
            assert!(errs.iter().any(|e| e.kind == CheckErrorKind::DimMismatch));
        }
        other => panic!("expected Check(DimMismatch), got {other:?}"),
    }
}

#[test]
fn rejects_reading_set_plate_index_and_scan_on_set() {
    let bad_set_index = r"
model bad_set[G](y: real[G]) {
    plate g in G {
        potential() += g + 1
    }
}
";
    let reg = ModuleRegistry::new();
    let err = compile_source(bad_set_index, &reg, Some("bad_set")).expect_err("must reject");
    match err {
        CompileError::Check(errs) => {
            assert!(errs.iter().any(|e| e.kind == CheckErrorKind::SetIndexRead));
        }
        other => panic!("expected SetIndexRead, got {other:?}"),
    }

    let bad_scan = r"
model bad_scan[G](x: real[G]) {
    s = scan g in G init 0.0 with |acc| { acc + x[g] }
    emit total = s
}
";
    let scan_err =
        compile_source(bad_scan, &reg, Some("bad_scan")).expect_err("must reject scan on Set");
    match scan_err {
        CompileError::Check(diags) => {
            assert!(
                diags
                    .iter()
                    .any(|e| e.kind == CheckErrorKind::ExpectedSeqDim)
            );
        }
        other => panic!("expected ExpectedSeqDim, got {other:?}"),
    }
}

#[test]
fn rejects_unconsumed_observe_plate() {
    let bad = r"
model bad_obs[N, M](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        plate j in M {
            observe y[i] ~ normal(mu, 1)
        }
    }
}
";
    let reg = ModuleRegistry::new();
    let err =
        compile_source(bad, &reg, Some("bad_obs")).expect_err("must reject unconsumed plate M");
    match err {
        CompileError::Check(errs) => {
            assert!(errs.iter().any(|e| e.kind == CheckErrorKind::PlateMismatch));
        }
        other => panic!("expected PlateMismatch, got {other:?}"),
    }
}

#[test]
fn distinguishes_outside_support_from_explicit_faults() {
    let src = r"
model fault_test(y: real) {
    sigma: positive ~ exponential(1)
    mu ~ normal(0, 1)
    observe y ~ normal(mu, sigma)
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("fault_test")).expect("compile");
    let interp = RefInterpreter::new(&model);
    let data = DataEnv::new().with_real("y", 1.0);

    // OutsideSupport: sigma <= 0
    let out_sup = interp.eval_log_density(
        &data,
        &ParamEnv::new()
            .with_real("sigma", -0.5)
            .with_real("mu", 0.0),
    );
    assert!(out_sup.is_outside_support());

    // Explicit Fault: NaN never disguised as -inf / OutsideSupport
    let out_nan = interp.eval_log_density(
        &data,
        &ParamEnv::new()
            .with_real("sigma", 1.0)
            .with_real("mu", f64::NAN),
    );
    assert!(matches!(
        out_nan,
        Outcome::Fault {
            kind: FaultKind::NaN,
            ..
        }
    ));

    // Explicit Fault: division by zero in Potential
    let div0_src = r"
model div0() {
    x ~ normal(0, 1)
    potential(x) += 1.0 / x
}
";
    let div0_model = compile_source(div0_src, &reg, Some("div0")).expect("compile");
    let div0_out = RefInterpreter::new(&div0_model)
        .eval_log_density(&DataEnv::new(), &ParamEnv::new().with_real("x", 0.0));
    assert!(matches!(
        div0_out,
        Outcome::Fault {
            kind: FaultKind::DivisionByZero,
            ..
        }
    ));
}

#[test]
fn scan_over_seq_dim_evaluates_exact_recurrence() {
    let src = r"
model ar_sum[seq Time](x: real[Time]) {
    rho: unit ~ uniform(0, 1)
    final_val = scan t in Time init 0.0 with |acc| { rho * acc + x[t] }
    emit out = final_val
}
";
    let model = check_roundtrip_and_compile(src, "ar_sum");
    let x = vec![1.0, 2.0, 3.0, 4.0];
    let rho = 0.5;
    let data = DataEnv::new()
        .with_dim("Time", 4)
        .with_reals("x", x.clone());
    let params = ParamEnv::new().with_real("rho", rho);
    let emits = RefInterpreter::new(&model)
        .eval_emits(&data, &params)
        .expect("scan emit");

    let mut expected = 0.0;
    for v in x {
        expected = rho * expected + v;
    }
    assert_close(emits["out"][0], expected, 1e-12, "scan final value");
}

// ============================================================================
// APPLIED-STATS MODIFIERS (| trunc, | cens, | mi) + CDF/CCDF ACCURACY
// ============================================================================

#[test]
fn gate4_special_functions_accuracy_and_tail_stability() {
    use numenomics_ref::math::{
        exponential_lccdf, exponential_lcdf, log_diff_exp, normal_lccdf, normal_lcdf,
    };

    // Standard normal CDF at textbook points (< 1e-12 error)
    assert_close(normal_lcdf(0.0, 0.0, 1.0).exp(), 0.5, 1e-14, "Phi(0)");
    assert_close(
        normal_lcdf(1.0, 0.0, 1.0).exp(),
        0.841_344_746_068_542_9,
        1e-13,
        "Phi(1)",
    );
    assert_close(
        normal_lcdf(-1.0, 0.0, 1.0).exp(),
        0.158_655_253_931_457_07,
        1e-13,
        "Phi(-1)",
    );
    assert_close(
        normal_lcdf(1.959_963_984_540_054, 0.0, 1.0).exp(),
        0.975,
        1e-12,
        "Phi(1.96)",
    );
    assert_close(
        normal_lccdf(1.0, 0.0, 1.0),
        normal_lcdf(-1.0, 0.0, 1.0),
        1e-15,
        "normal lccdf symmetry",
    );

    // Far left tail must remain finite and match asymptotic Mills ratio ln(phi(z) / |z|)
    let z = -20.0;
    let lcdf_far = normal_lcdf(z, 0.0, 1.0);
    assert!(lcdf_far.is_finite());
    let mills = normal_logpdf(z, 0.0, 1.0) - z.abs().ln();
    assert_close(lcdf_far, mills, 5e-3, "far tail Mills ratio bound");
    assert_close(
        normal_lcdf(20.0, 0.0, 1.0),
        0.0,
        1e-15,
        "far right tail lcdf -> 0",
    );

    // Exponential CDF/CCDF
    assert_close(
        exponential_lcdf(2.0, 0.5),
        (1.0 - (-1.0_f64).exp()).ln(),
        1e-14,
        "exp lcdf",
    );
    assert_close(exponential_lccdf(2.0, 0.5), -1.0, 1e-15, "exp lccdf");

    // log_diff_exp stability near equal arguments
    assert_close(
        log_diff_exp(5.0_f64.ln(), 2.0_f64.ln()),
        3.0_f64.ln(),
        1e-14,
        "log_diff_exp(ln5, ln2)",
    );
    assert_close(
        log_diff_exp(0.0, -1e-10),
        (-1e-10_f64).abs().ln(),
        1e-8,
        "log_diff_exp close args",
    );
}

#[test]
fn gate4_truncation_modifiers_analytic_and_outside_support() {
    use numenomics_ref::math::{exponential_lcdf, normal_lccdf, normal_lcdf};

    let src = r"
model trunc_demo[Obs](y: real[Obs], w: real[Obs]) {
    mu ~ normal(0, 5)
    sigma: positive ~ half_normal(2)
    rate: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(mu, sigma) | trunc(0.0, 10.0)
        observe w[i] ~ exponential(rate) | trunc(_, 5.0)
    }
}
";
    let model = check_roundtrip_and_compile(src, "trunc_demo");
    let interp = RefInterpreter::new(&model);

    let y = vec![0.5, 2.0, 7.5];
    let w = vec![0.4, 1.5, 4.9];
    let mu = 1.0;
    let sigma = 2.0;
    let rate = 0.8;
    let data = DataEnv::new()
        .with_dim("Obs", 3)
        .with_reals("y", y.clone())
        .with_reals("w", w.clone());
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("sigma", sigma)
        .with_real("rate", rate);

    let actual = interp
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite truncated logp");

    let norm_y = (normal_lcdf(10.0, mu, sigma).exp() - normal_lcdf(0.0, mu, sigma).exp()).ln();
    let norm_w = exponential_lcdf(5.0, rate);
    let mut expected =
        normal_logpdf(mu, 0.0, 5.0) + half_normal_logpdf(sigma, 2.0) + exp_logpdf(rate, 1.0);
    for i in 0..3 {
        expected += normal_logpdf(y[i], mu, sigma) - norm_y;
        expected += exp_logpdf(w[i], rate) - norm_w;
    }
    assert_close(actual, expected, 1e-12, "truncated normal+exp logp");

    // Lower-only truncation on normal: | trunc(0, _)
    let src_lo = r"
model trunc_lo(y: real) {
    mu ~ normal(0, 2)
    observe y ~ normal(mu, 1.5) | trunc(0.0, _)
}
";
    let m_lo = check_roundtrip_and_compile(src_lo, "trunc_lo");
    let actual_lo = RefInterpreter::new(&m_lo)
        .eval_log_density(
            &DataEnv::new().with_real("y", 1.2),
            &ParamEnv::new().with_real("mu", 0.5),
        )
        .as_finite()
        .expect("finite lower-trunc");
    let expected_lo =
        normal_logpdf(0.5, 0.0, 2.0) + normal_logpdf(1.2, 0.5, 1.5) - normal_lccdf(0.0, 0.5, 1.5);
    assert_close(actual_lo, expected_lo, 1e-12, "lower-only trunc normal");

    // Outside truncation bounds must return Outcome::OutsideSupport
    let oob = interp.eval_log_density(
        &DataEnv::new()
            .with_dim("Obs", 3)
            .with_reals("y", vec![-0.1, 2.0, 7.5])
            .with_reals("w", w),
        &params,
    );
    assert!(oob.is_outside_support());
}

#[test]
fn gate4_censoring_left_right_interval() {
    use numenomics_ref::math::{exponential_lccdf, log_diff_exp, normal_lcdf};

    let src = r"
model cens_demo(y_r: real, y_l: real, y_iv: real) {
    mu ~ normal(0, 5)
    rate: positive ~ exponential(1)
    observe y_r ~ exponential(rate) | cens(3.0, _)
    observe y_l ~ normal(mu, 2.0) | cens(_, -1.0)
    observe y_iv ~ normal(mu, 2.0) | cens(0.0, 2.5)
}
";
    let model = check_roundtrip_and_compile(src, "cens_demo");
    let mu = 0.7;
    let rate = 0.4;
    let data = DataEnv::new()
        .with_real("y_r", f64::NAN)
        .with_real("y_l", f64::NAN)
        .with_real("y_iv", f64::NAN);
    let params = ParamEnv::new().with_real("mu", mu).with_real("rate", rate);

    let actual = RefInterpreter::new(&model)
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("finite censored logp");

    let expected = normal_logpdf(mu, 0.0, 5.0)
        + exp_logpdf(rate, 1.0)
        + exponential_lccdf(3.0, rate)
        + normal_lcdf(-1.0, mu, 2.0)
        + log_diff_exp(normal_lcdf(2.5, mu, 2.0), normal_lcdf(0.0, mu, 2.0));
    assert_close(actual, expected, 1e-12, "censored left+right+interval logp");
}

#[test]
fn gate4_missing_data_mi_modifier_and_param_decl() {
    // 1. Statement-level `| mi(miss[i])` with NaN in missing observations
    let src_stmt = r"
model mi_stmt[Obs](y: real[Obs], miss: bool[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.5) | mi(miss[i])
    }
}
";
    let m_stmt = check_roundtrip_and_compile(src_stmt, "mi_stmt");

    // 2. Parameter-level `y: real[Obs] | mi(miss)` automatically synthesizes the guard
    let src_param = r"
model mi_param[Obs](y: real[Obs] | mi(miss), miss: bool[Obs]) {
    mu ~ normal(0, 5)
    plate i in Obs {
        observe y[i] ~ normal(mu, 1.5)
    }
}
";
    let m_param = check_roundtrip_and_compile(src_param, "mi_param");

    let y = vec![1.0, f64::NAN, 2.5, f64::NAN];
    let miss = vec![false, true, false, true];
    let mu = 0.8;
    let data = DataEnv::new()
        .with_dim("Obs", 4)
        .with_reals("y", y)
        .with_bools("miss", &miss);
    let params = ParamEnv::new().with_real("mu", mu);

    let expected =
        normal_logpdf(mu, 0.0, 5.0) + normal_logpdf(1.0, mu, 1.5) + normal_logpdf(2.5, mu, 1.5);

    let actual_stmt = RefInterpreter::new(&m_stmt)
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("mi stmt logp");
    let actual_param = RefInterpreter::new(&m_param)
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("mi param logp");

    assert_close(actual_stmt, expected, 1e-12, "mi stmt logp");
    assert_close(actual_param, expected, 1e-12, "mi param logp");
}

#[test]
fn rejects_nested_same_dim_plates_in_syntax_pass0_and_ref_interpreter() {
    use numenomics_model::{
        Atom, DimKind, DistFamily, Dtype, ExprKind, FactorKind, FactorRole, Literal, Model, Size,
        SourceSpan, Stage, Support, Ty, VarKind, check_model,
    };

    // 1. Exact `.num` reproducer from issue #209 must fail loudly at compile time.
    let bad_src = r"
model same_dim_repro[K](y: real[K, K]) {
    plate i in K {
        plate j in K {
            observe y[i, j] ~ normal(0, 1)
        }
    }
}
";
    let reg = ModuleRegistry::new();
    let err = compile_source(bad_src, &reg, Some("same_dim_repro"))
        .expect_err("must reject nested plates over the same DimId");
    assert!(
        matches!(err, CompileError::Lower(ref le) if le.message.contains("already-active dimension `K`")),
        "expected actionable LowerError for nested same-dim plate, got {err:?}"
    );

    // 2. Programmatically built Model IR bypassing syntax must fail Pass 0 AND fault in RefInterpreter.
    let s = SourceSpan::SYNTHETIC;
    let mut bad_ir = Model::new("programmatic_same_dim", None, s);
    let k = bad_ir.add_dim("K", Size::Static(2), DimKind::Set, s);
    let y_var = bad_ir.add_var(
        "y",
        VarKind::Data,
        Ty {
            dtype: Dtype::Real,
            dims: vec![k, k],
            support: Support::Real,
            stage: Stage::Data,
        },
        None,
        s,
    );
    let mut push_atom = |atom: Atom| {
        bad_ir.exprs.push(
            ExprKind::Atom {
                atom,
                dims: Vec::new(),
            },
            s,
        )
    };
    let y_ref = push_atom(Atom::Ref(y_var));
    let k_idx = push_atom(Atom::PlateIndex(k));
    let zero = push_atom(Atom::Const(Literal::Real(0.0)));
    let one = push_atom(Atom::Const(Literal::Real(1.0)));
    let y_row = bad_ir.exprs.push(
        ExprKind::Gather {
            source: y_ref,
            dim: k,
            axis: 0,
            index: k_idx,
        },
        s,
    );
    let y_kk = bad_ir.exprs.push(
        ExprKind::Gather {
            source: y_row,
            dim: k,
            axis: 0,
            index: k_idx,
        },
        s,
    );
    bad_ir.add_factor(
        vec![k, k],
        FactorKind::Dist {
            family: DistFamily::Normal,
            value: y_kk,
            args: vec![zero, one],
            role: FactorRole::Observed,
        },
        s,
    );

    let pass0_errs =
        check_model(&bad_ir).expect_err("Pass 0 must reject duplicate DimId in factor.plates");
    assert!(
        pass0_errs
            .iter()
            .any(|e| e.kind == CheckErrorKind::PlateMismatch),
        "expected PlateMismatch in Pass 0, got {pass0_errs:?}"
    );

    let ref_outcome = RefInterpreter::new(&bad_ir).eval_log_density(
        &DataEnv::new()
            .with_dim("K", 2)
            .with_reals("y", vec![0.1, 0.2, 0.3, 0.4]),
        &ParamEnv::new(),
    );
    assert!(
        matches!(
            ref_outcome,
            Outcome::Fault {
                kind: FaultKind::DimensionMismatch,
                ..
            }
        ),
        "RefInterpreter must return Outcome::Fault for duplicate factor.plates, got {ref_outcome:?}"
    );
}

#[test]
fn distinct_nested_plates_preserve_off_diagonal_density() {
    let good_src = r"
model distinct_nested[J, K](y: real[J, K]) {
    plate i in J {
        plate j in K {
            observe y[i, j] ~ normal(0, 1)
        }
    }
}
";
    let good_model = check_roundtrip_and_compile(good_src, "distinct_nested");
    let interp = RefInterpreter::new(&good_model);

    let y_small = vec![0.1, 0.2, 0.3, 0.4];
    let y_large_offdiag = vec![0.1, 9.0, 9.0, 0.4];

    let lp_small = interp
        .eval_log_density(
            &DataEnv::new()
                .with_dim("J", 2)
                .with_dim("K", 2)
                .with_reals("y", y_small.clone()),
            &ParamEnv::new(),
        )
        .as_finite()
        .expect("finite logp for y_small");
    let lp_large = interp
        .eval_log_density(
            &DataEnv::new()
                .with_dim("J", 2)
                .with_dim("K", 2)
                .with_reals("y", y_large_offdiag.clone()),
            &ParamEnv::new(),
        )
        .as_finite()
        .expect("finite logp for y_large_offdiag");

    let expected_small: f64 = y_small.iter().map(|&v| normal_logpdf(v, 0.0, 1.0)).sum();
    let expected_large: f64 = y_large_offdiag
        .iter()
        .map(|&v| normal_logpdf(v, 0.0, 1.0))
        .sum();
    assert_close(lp_small, expected_small, 1e-12, "distinct nested small y");
    assert_close(
        lp_large,
        expected_large,
        1e-12,
        "distinct nested large off-diagonal y",
    );
    assert!(
        (lp_small - lp_large).abs() > 80.0,
        "off-diagonal entries must materially affect log-density"
    );
}

const HYGIENE_ISSUE_212_CASES: [(&str, &str); 8] = [
    (
        "submodel param k",
        r"
model at[S](x: real[S], k: index[S]) {
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(b + v, 1)
    }
}
",
    ),
    (
        "submodel param q",
        r"
model at[S](x: real[S], q: index[S]) {
    return x[q]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        v = at[K](x, g[k])
        observe y[k] ~ normal(b + v, 1)
    }
}
",
    ),
    (
        "fn param k",
        r"
fn at(x, k) {
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ normal(b + at(x, g[k]), 1)
    }
}
",
    ),
    (
        "fn param q",
        r"
fn at(x, q) {
    return x[q]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ normal(b + at(x, g[k]), 1)
    }
}
",
    ),
    (
        "fn local bind k",
        r"
fn at(x, idx) {
    k = idx
    return x[k]
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ normal(b + at(x, g[k]), 1)
    }
}
",
    ),
    (
        "dist param k",
        r"
dist norm_at(b, x, k) |y| {
    mu = b + x[k]
    return -0.5 * (y - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_at(b, x, g[k])
    }
}
",
    ),
    (
        "dist param q",
        r"
dist norm_at(b, x, q) |y| {
    mu = b + x[q]
    return -0.5 * (y - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_at(b, x, g[k])
    }
}
",
    ),
    (
        "dist value var k",
        r"
dist norm_val(mu) |k| {
    return -0.5 * (k - mu) ^ 2 - 0.5 * log(2.0 * 3.141592653589793)
}
model caller[K](x: real[K], g: index[K][K], y: real[K]) {
    b ~ normal(0, 1)
    plate k in K {
        observe y[k] ~ norm_val(b + x[g[k]])
    }
}
",
    ),
];

#[test]
fn hygiene_issue_212_submodel_fn_dist_exact_log_density_parity() {
    let data = DataEnv::new()
        .with_dim("K", 2)
        .with_reals("x", vec![10.0, 0.0])
        .with_ints("g", vec![0, 0])
        .with_reals("y", vec![0.0, 0.0]);
    let params = ParamEnv::new().with_real("b", 0.0);

    // Exact log-density with x[g[k]] = [10.0, 10.0] and b = 0:
    // normal(0 | 0, 1) + 2 * normal(0 | 10, 1) = -102.75681559961402 (~ -102.757).
    // If caller plate var `k` wrongly captures callee param `k`, x[k] = [10.0, 0.0]
    // would silently shift log-density to -52.75681559961402 (~ -52.757).
    let expected = normal_logpdf(0.0, 0.0, 1.0)
        + normal_logpdf(0.0, 10.0, 1.0)
        + normal_logpdf(0.0, 10.0, 1.0);
    assert_close(
        expected,
        -102.756_815_599_614_02,
        1e-12,
        "expected -102.757",
    );

    for (label, src) in HYGIENE_ISSUE_212_CASES {
        let model = check_roundtrip_and_compile(src, "caller");
        let lp = RefInterpreter::new(&model)
            .eval_log_density(&data, &params)
            .as_finite()
            .unwrap_or_else(|| panic!("{label}: expected finite log density"));
        assert_close(lp, expected, 1e-12, label);
    }
}

#[test]
fn rejects_potential_with_leftover_axis_and_accepts_scalar_controls_issue_213() {
    let reg = ModuleRegistry::new();

    // 1. Exact issue #213 reproducer: `a: real[K, K]` indexed once leaves `[K]`.
    let bad_2d = r"
model bad_pot_2d[K](a: real[K, K]) {
    b ~ normal(0, 1)
    plate i in K {
        potential(b) += a[i] * b
    }
}
";
    let err = compile_source(bad_2d, &reg, Some("bad_pot_2d"))
        .expect_err("Pass 0 must reject Potential with leftover unplated axis [K]");
    assert!(
        matches!(
            err,
            CompileError::Check(ref errs)
                if errs.iter().any(|e| e.kind == CheckErrorKind::PlateMismatch)
        ),
        "expected Check(PlateMismatch) for leftover Potential axis, got: {err:?}"
    );

    // 2. Unindexed vector inside same-dim plate: `a: real[K]`, `potential(b) += a * b`.
    let bad_1d = r"
model bad_pot_1d[K](a: real[K]) {
    b ~ normal(0, 1)
    plate i in K {
        potential(b) += a * b
    }
}
";
    let err = compile_source(bad_1d, &reg, Some("bad_pot_1d"))
        .expect_err("Pass 0 must reject unindexed vector Potential inside plate");
    assert!(
        matches!(
            err,
            CompileError::Check(ref errs)
                if errs.iter().any(|e| e.kind == CheckErrorKind::PlateMismatch)
        ),
        "expected Check(PlateMismatch) for unindexed vector Potential, got: {err:?}"
    );

    // 3. Custom `dist` returning a vector inside a plate also lowers to Potential and must fail Pass 0.
    let bad_dist = r"
dist vec_pot(a) |y| {
    return a * y
}
model bad_dist_pot[K](a: real[K, K], y: real[K]) {
    plate i in K {
        observe y[i] ~ vec_pot(a[i])
    }
}
";
    let err = compile_source(bad_dist, &reg, Some("bad_dist_pot"))
        .expect_err("Pass 0 must reject custom dist returning vector inside plate");
    assert!(
        matches!(
            err,
            CompileError::Check(ref errs)
                if errs.iter().any(|e| e.kind == CheckErrorKind::PlateMismatch)
        ),
        "expected Check(PlateMismatch) for vector custom dist, got: {err:?}"
    );

    // 4. Positive control A: explicit `sum(a[i] * b)` reduces leftover `[K]` to scalar.
    let good_sum = r"
model good_pot_sum[K](a: real[K, K]) {
    b ~ normal(0, 1)
    plate i in K {
        potential(b) += sum(a[i] * b)
    }
}
";
    let m_sum = check_roundtrip_and_compile(good_sum, "good_pot_sum");
    let lp_sum = RefInterpreter::new(&m_sum)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("K", 2)
                .with_reals("a", vec![1.0, 2.0, 3.0, 4.0]),
            &ParamEnv::new().with_real("b", 0.5),
        )
        .as_finite()
        .expect("finite good_pot_sum");
    let expected = normal_logpdf(0.5, 0.0, 1.0) + (1.0 + 2.0 + 3.0 + 4.0) * 0.5;
    assert_close(lp_sum, expected, 1e-12, "good_pot_sum");

    // 5. Positive control B: distinct nested plates `[J, K]` fully index `a[i, j] * b`.
    let good_nested = r"
model good_pot_nested[J, K](a: real[J, K]) {
    b ~ normal(0, 1)
    plate i in J {
        plate j in K {
            potential(b) += a[i, j] * b
        }
    }
}
";
    let m_nested = check_roundtrip_and_compile(good_nested, "good_pot_nested");
    let lp_nested = RefInterpreter::new(&m_nested)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("J", 2)
                .with_dim("K", 2)
                .with_reals("a", vec![1.0, 2.0, 3.0, 4.0]),
            &ParamEnv::new().with_real("b", 0.5),
        )
        .as_finite()
        .expect("finite good_pot_nested");
    assert_close(lp_nested, expected, 1e-12, "good_pot_nested");
}

#[test]
#[allow(clippy::too_many_lines)]
fn submodel_mi_nan_safe_eval_and_non_aliasing_issue_224() {
    // 1. Caller `| mi(q_c)` + submodel `| mi(q_s)` + deterministic alias `w = v` outside plate:
    // Both masks combine via Or, so NaN entries masked by either `q_c` or `q_s` are skipped.
    let combined_src = r"
model obs_sub[S](q_s: bool[S], v: real[S] | mi(q_s)) {
    w = v
    mu ~ normal(0, 5)
    plate j in S {
        observe w[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q_c: bool[K], q_s: bool[K], x: real[K] | mi(q_c)) {
    m = obs_sub[K](q_s, x)
    emit mu_out = m
}
";
    let m_comb = check_roundtrip_and_compile(combined_src, "caller");
    let lp_comb = RefInterpreter::new(&m_comb)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("K", 3)
                .with_ints("q_c", vec![1, 0, 0])
                .with_ints("q_s", vec![0, 1, 0])
                .with_reals("x", vec![f64::NAN, f64::NAN, 1.5]),
            &ParamEnv::new().with_real("m.mu", 0.5),
        )
        .as_finite()
        .expect("combined caller+submodel mi mask must skip both NaN positions");
    let expected = normal_logpdf(0.5, 0.0, 5.0) + normal_logpdf(1.5, 0.5, 1.0);
    assert_close(lp_comb, expected, 1e-12, "combined caller+submodel mi");

    // 2. Shared ExprId non-clobbering: `sub(q1, v, q2, v)` gives `a` mask `q1` and `b` mask `q2`.
    let distinct_src = r"
model sub_two[S](q1: bool[S], a: real[S] | mi(q1), q2: bool[S], b: real[S] | mi(q2)) {
    mu ~ normal(0, 5)
    plate j in S {
        observe a[j] ~ normal(mu, 1)
        observe b[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q1: bool[K], q2: bool[K], x: real[K]) {
    v = x
    m = sub_two[K](q1, v, q2, v)
    emit mu_out = m
}
";
    let m_two = check_roundtrip_and_compile(distinct_src, "caller");
    // Entry 0 is finite (1.0), entry 1 is finite (2.0); q1 masks index 0, q2 masks index 1.
    // So `a` scores ONLY index 1 (2.0) and `b` scores ONLY index 0 (1.0).
    let lp_two = RefInterpreter::new(&m_two)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("K", 2)
                .with_ints("q1", vec![1, 0])
                .with_ints("q2", vec![0, 1])
                .with_reals("x", vec![1.0, 2.0]),
            &ParamEnv::new().with_real("m.mu", 0.5),
        )
        .as_finite()
        .expect("distinct masks on shared ExprId must both evaluate cleanly");
    let expected_two =
        normal_logpdf(0.5, 0.0, 5.0) + normal_logpdf(2.0, 0.5, 1.0) + normal_logpdf(1.0, 0.5, 1.0);
    assert_close(
        lp_two,
        expected_two,
        1e-12,
        "distinct masks q1/q2 on shared ExprId",
    );

    // 3. Shared ExprId non-aliasing: `sub(q, v, v)` with unannotated `b` must NOT mask `b`.
    let unmasked_b_src = r"
model sub_pair[S](q: bool[S], a: real[S] | mi(q), b: real[S]) {
    mu ~ normal(0, 5)
    plate j in S {
        observe a[j] ~ normal(mu, 1)
        observe b[j] ~ normal(mu, 1)
    }
    return mu
}
model caller[K](q: bool[K], x: real[K]) {
    v = x
    m = sub_pair[K](q, v, v)
    emit mu_out = m
}
";
    let m_pair = check_roundtrip_and_compile(unmasked_b_src, "caller");
    let lp_pair = RefInterpreter::new(&m_pair)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("K", 2)
                .with_ints("q", vec![1, 0])
                .with_reals("x", vec![1.0, 2.0]),
            &ParamEnv::new().with_real("m.mu", 0.5),
        )
        .as_finite()
        .expect("finite pair eval");
    // `a` skips index 0 (scores 2.0); `b` is unmasked (scores BOTH 1.0 and 2.0).
    let expected_pair = normal_logpdf(0.5, 0.0, 5.0)
        + normal_logpdf(2.0, 0.5, 1.0)
        + normal_logpdf(1.0, 0.5, 1.0)
        + normal_logpdf(2.0, 0.5, 1.0);
    assert_close(
        lp_pair,
        expected_pair,
        1e-12,
        "unannotated sibling b must not inherit a's mi mask",
    );

    // 4. Out-of-order 2D `| mi` indexing: `x[k, j]` on `x: real[J, K] | mi(q)` (both directly
    // and through a submodel) must gather both `K` and `J` on `q` and skip the NaN cell.
    let ooo_2d_src = r"
model obs_2d[A, B](v: real[A, B]) {
    mu ~ normal(0, 5)
    plate a in A {
        plate b in B {
            observe v[b, a] ~ normal(mu, 1)
        }
    }
    return mu
}
model caller[J, K](q: bool[J, K], x: real[J, K] | mi(q)) {
    m = obs_2d[J, K](x)
    emit mu_out = m
}
";
    let m_ooo = check_roundtrip_and_compile(ooo_2d_src, "caller");
    // Shape [J=2, K=2], row-major: (0,0)=1.0, (0,1)=NaN (masked), (1,0)=2.0, (1,1)=3.0.
    let lp_ooo = RefInterpreter::new(&m_ooo)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("J", 2)
                .with_dim("K", 2)
                .with_ints("q", vec![0, 1, 0, 0])
                .with_reals("x", vec![1.0, f64::NAN, 2.0, 3.0]),
            &ParamEnv::new().with_real("m.mu", 0.5),
        )
        .as_finite()
        .expect("out-of-order 2D `v[b, a]` must mask (0, 1) NaN cell");
    let expected_ooo = normal_logpdf(0.5, 0.0, 5.0)
        + normal_logpdf(1.0, 0.5, 1.0)
        + normal_logpdf(2.0, 0.5, 1.0)
        + normal_logpdf(3.0, 0.5, 1.0);
    assert_close(
        lp_ooo,
        expected_ooo,
        1e-12,
        "out-of-order 2D mi indexing in submodel",
    );
}

#[test]
fn check_supports_enforces_spd_symmetry_and_chol_corr_structure() {
    let reg = ModuleRegistry::new();

    // 1. `Support::Spd` must reject asymmetric matrix `S = [[1.0, 99.0], [0.0, 1.0]]`
    //    even though its lower triangle alone has a valid Cholesky factor.
    let spd_src = r"
model spd_check[K]() {
    S: spd[K] ~ flat()
    potential(S) += -0.1 * sum(S * S)
}
";
    let m_spd = compile_source(spd_src, &reg, Some("spd_check")).expect("compile spd_check");
    let data = DataEnv::new().with_dim("K", 2);
    let asym_spd = RefInterpreter::new(&m_spd).eval_log_density(
        &data,
        &ParamEnv::new().with_reals("S", vec![1.0, 99.0, 0.0, 1.0]),
    );
    assert_eq!(
        asym_spd,
        Outcome::OutsideSupport,
        "asymmetric Spd matrix must return OutsideSupport, got {asym_spd:?}"
    );
    let valid_spd = RefInterpreter::new(&m_spd).eval_log_density(
        &data,
        &ParamEnv::new().with_reals("S", vec![2.0, 0.5, 0.5, 1.5]),
    );
    assert!(
        valid_spd.as_finite().is_some(),
        "valid symmetric PD matrix must be accepted, got {valid_spd:?}"
    );

    // 2. `Support::CholCorr` must reject non-zero upper triangle `L = [[1.0, 5.0], [5.0, 1.0]]`
    //    AND lower-triangular matrices whose rows do not have unit L2 norm.
    let cc_src = r"
model cc_check[K]() {
    L: chol_corr[K] ~ lkj_corr_chol(2.0)
}
";
    let m_cc = compile_source(cc_src, &reg, Some("cc_check")).expect("compile cc_check");
    for (label, mat) in [
        ("nonzero_upper_and_norm", vec![1.0, 5.0, 5.0, 1.0]),
        ("nonzero_upper_unit_row0", vec![0.6, 0.8, 0.6, 0.8]),
        ("non_unit_row1", vec![1.0, 0.0, 0.5, 0.5]),
        ("non_unit_row0", vec![2.0, 0.0, 0.6, 0.8]),
    ] {
        let out = RefInterpreter::new(&m_cc)
            .eval_log_density(&data, &ParamEnv::new().with_reals("L", mat));
        assert_eq!(
            out,
            Outcome::OutsideSupport,
            "CholCorr {label} must return OutsideSupport, got {out:?}"
        );
    }
    let valid_cc = RefInterpreter::new(&m_cc).eval_log_density(
        &data,
        &ParamEnv::new().with_reals("L", vec![1.0, 0.0, 0.6, 0.8]),
    );
    assert!(
        valid_cc.as_finite().is_some(),
        "valid CholCorr must be accepted, got {valid_cc:?}"
    );
}
