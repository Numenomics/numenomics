//! Gate 1 Conformance Suite: six canonical `.num` models (eight schools, horseshoe,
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
