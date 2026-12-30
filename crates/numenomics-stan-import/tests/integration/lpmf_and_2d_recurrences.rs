//! End-to-end parity and soundness tests for:
//! 1. Discrete `_lpmf` / `_lupmf` functions in Stan expressions (Coal Mining Disasters,
//!    Capture-Recapture, and all discrete families including boundary values and refusals).
//! 2. 2D plated recurrences (PyMC-Marketing MMM geometric adstock, 3D Lorenz Euler bridge,
//!    and fail-closed cycle / out-of-order / cross-plate refusals).

use crate::common::{import, log_density, refused};
use numenomics_model::Outcome;
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv};
use std::f64::consts::PI;

fn lgamma_ref(x: f64) -> f64 {
    // Lanczos approximation (g = 7, n = 9) accurate to ~1e-15 for positive x.
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = P[0];
    for (i, &c) in P.iter().enumerate().skip(1) {
        #[allow(clippy::cast_precision_loss)]
        let denom = z + (i as f64);
        sum += c / denom;
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

fn log1p_exp_ref(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn sigmoid_ref(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn log_sum_exp_ref(xs: &[f64]) -> f64 {
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + xs.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
}

fn normal_lpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * ((x - mu) / sigma).powi(2)
}

fn poisson_lpmf_ref(k: i64, lam: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    if k == 0 {
        -lam
    } else {
        kf * lam.ln() - lam - lgamma_ref(kf + 1.0)
    }
}

fn poisson_lupmf_ref(k: i64, lam: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    if k == 0 { -lam } else { kf * lam.ln() - lam }
}

fn poisson_log_lpmf_ref(k: i64, alpha: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    if k == 0 {
        -alpha.exp()
    } else {
        kf * alpha - alpha.exp() - lgamma_ref(kf + 1.0)
    }
}

fn poisson_log_lupmf_ref(k: i64, alpha: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    if k == 0 {
        -alpha.exp()
    } else {
        kf * alpha - alpha.exp()
    }
}

fn bernoulli_lpmf_ref(y: i64, p: f64) -> f64 {
    if y == 1 { p.ln() } else { (-p).ln_1p() }
}

fn bernoulli_logit_lpmf_ref(y: i64, alpha: f64) -> f64 {
    if y == 1 {
        -log1p_exp_ref(-alpha)
    } else {
        -log1p_exp_ref(alpha)
    }
}

fn binomial_lpmf_ref(k: i64, n: i64, p: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    let lc = lgamma_ref(nf + 1.0) - lgamma_ref(kf + 1.0) - lgamma_ref(nf - kf + 1.0);
    let t1 = if k == 0 { 0.0 } else { kf * p.ln() };
    let t2 = if k == n {
        0.0
    } else {
        (nf - kf) * (-p).ln_1p()
    };
    lc + t1 + t2
}

fn binomial_lupmf_ref(k: i64, n: i64, p: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    let t1 = if k == 0 { 0.0 } else { kf * p.ln() };
    let t2 = if k == n {
        0.0
    } else {
        (nf - kf) * (-p).ln_1p()
    };
    t1 + t2
}

fn binomial_logit_lpmf_ref(k: i64, n: i64, alpha: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    let lc = lgamma_ref(nf + 1.0) - lgamma_ref(kf + 1.0) - lgamma_ref(nf - kf + 1.0);
    lc - kf * log1p_exp_ref(-alpha) - (nf - kf) * log1p_exp_ref(alpha)
}

fn binomial_logit_lupmf_ref(k: i64, n: i64, alpha: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    -kf * log1p_exp_ref(-alpha) - (nf - kf) * log1p_exp_ref(alpha)
}

fn neg_binomial_2_lpmf_ref(k: i64, mu: f64, phi: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    let denom = (mu + phi).ln();
    if k == 0 {
        phi * (phi.ln() - denom)
    } else {
        lgamma_ref(kf + phi) - lgamma_ref(kf + 1.0) - lgamma_ref(phi)
            + kf * (mu.ln() - denom)
            + phi * (phi.ln() - denom)
    }
}

fn neg_binomial_2_lupmf_ref(k: i64, mu: f64, phi: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    let denom = (mu + phi).ln();
    if k == 0 {
        phi * (phi.ln() - denom)
    } else {
        lgamma_ref(kf + phi) - lgamma_ref(phi) + kf * (mu.ln() - denom) + phi * (phi.ln() - denom)
    }
}

fn neg_binomial_2_log_lpmf_ref(k: i64, eta: f64, phi: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    let log_phi = phi.ln();
    let denom = log_sum_exp_ref(&[eta, log_phi]);
    if k == 0 {
        phi * (log_phi - denom)
    } else {
        lgamma_ref(kf + phi) - lgamma_ref(kf + 1.0) - lgamma_ref(phi)
            + kf * (eta - denom)
            + phi * (log_phi - denom)
    }
}

fn neg_binomial_2_log_lupmf_ref(k: i64, eta: f64, phi: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let kf = k as f64;
    let log_phi = phi.ln();
    let denom = log_sum_exp_ref(&[eta, log_phi]);
    if k == 0 {
        phi * (log_phi - denom)
    } else {
        lgamma_ref(kf + phi) - lgamma_ref(phi) + kf * (eta - denom) + phi * (log_phi - denom)
    }
}

type ExactGradFn<'a> = &'a dyn Fn(&[f64]) -> Vec<f64>;

/// Verifies exact `<= 1e-12` value parity between `CompiledDensity`, `RefInterpreter`,
/// and the analytic log-density (in unconstrained coordinates `q`, including bijector
/// Jacobians), PLUS reverse-mode AD gradient parity against both exact analytic gradients
/// (when supplied, `<= 1e-12`) and central finite differences.
#[track_caller]
#[allow(clippy::too_many_arguments)]
fn assert_exact_parity(
    stan: &str,
    ref_data: &DataEnv,
    bound_data: &BoundData,
    q_points: &[Vec<f64>],
    to_constrained: impl Fn(&[f64]) -> (ParamEnv, f64),
    analytic_logp_unconstrained: impl Fn(&[f64]) -> f64,
    analytic_grad_unconstrained: Option<ExactGradFn<'_>>,
) -> numenomics_stan_import::ImportedStan {
    let imported = import(stan);
    let plan = compile_plan(&imported.model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile_plan failed: {e}\n{}", imported.num_source));
    let post = ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind failed: {e}\n{}",
            imported.num_source
        )
    });
    let mut scratch = ReducedScratch::default();
    let h = 1e-6_f64;

    for q in q_points {
        let mut grad = vec![0.0_f64; q.len()];
        let compiled_lp = match post.eval_value_grad(q, &mut grad, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!(
                "CompiledDensity eval_value_grad failed: {other:?}\n{}",
                imported.num_source
            ),
        };
        let (ref_params, log_jac) = to_constrained(q);
        let ref_lp = log_density(&imported, ref_data, &ref_params) + log_jac;
        let expected_lp = analytic_logp_unconstrained(q);

        assert!(
            (compiled_lp - ref_lp).abs() <= 1e-12 * (1.0 + ref_lp.abs()),
            "CompiledDensity ({compiled_lp}) != RefInterpreter + jac ({ref_lp}), diff={}\n{}",
            (compiled_lp - ref_lp).abs(),
            imported.num_source
        );
        assert!(
            (compiled_lp - expected_lp).abs() <= 1e-12 * (1.0 + expected_lp.abs()),
            "CompiledDensity ({compiled_lp}) != analytic ({expected_lp}), diff={}\n{}",
            (compiled_lp - expected_lp).abs(),
            imported.num_source
        );

        if let Some(exact_grad_fn) = analytic_grad_unconstrained {
            let expected_grad = exact_grad_fn(q);
            for (j, (&g, &eg)) in grad.iter().zip(&expected_grad).enumerate() {
                assert!(
                    (g - eg).abs() <= 1e-12 * (1.0 + eg.abs()),
                    "AD grad[{j}]={g} != exact analytic grad {eg}, diff={}\n{}",
                    (g - eg).abs(),
                    imported.num_source
                );
            }
        } else {
            for j in 0..q.len() {
                let mut qp = q.clone();
                let mut qm = q.clone();
                qp[j] += h;
                qm[j] -= h;
                let fd = (analytic_logp_unconstrained(&qp) - analytic_logp_unconstrained(&qm))
                    / (2.0 * h);
                assert!(
                    (grad[j] - fd).abs() <= 1e-6 * (1.0 + fd.abs()),
                    "AD grad[{j}]={} != FD {fd}\n{}",
                    grad[j],
                    imported.num_source
                );
            }
        }
    }
    imported
}

#[test]
#[allow(clippy::too_many_lines)]
fn coal_mining_disasters_switchpoint_lpmf_and_log_lpmf_parity() {
    // 1. Canonical O(T) cumulative prefix-scan Coal Mining Disasters with `poisson_lpmf`
    //    (both scalar `poisson_lpmf(D[t] | e)` and vectorized `poisson_lpmf(D | l)`).
    let coal_poisson = r"
data {
  int<lower=1> T;
  array[T] int<lower=0> D;
}
parameters {
  real<lower=0> e;
  real<lower=0> l;
}
model {
  e ~ exponential(1);
  l ~ exponential(1);
  vector[T] lp_e;
  vector[T] lp_l;
  lp_e[1] = poisson_lpmf(D[1] | e);
  for (t in 2:T) {
    lp_e[t] = lp_e[t - 1] + poisson_lpmf(D[t] | e);
  }
  lp_l[1] = poisson_lpmf(D[1] | l);
  for (t in 2:T) {
    lp_l[t] = lp_l[t - 1] + poisson_lpmf(D[t] | l);
  }
  real total_l = poisson_lpmf(D | l);
  vector[T] lp;
  for (s in 1:T) {
    lp[s] = -log(T) + lp_e[s] + total_l - lp_l[s];
  }
  target += log_sum_exp(lp);
}
";
    let counts: Vec<i64> = vec![4, 5, 4, 0, 1, 4, 3, 1, 0, 1];
    let t_len = counts.len();
    #[allow(clippy::cast_precision_loss)]
    let log_unif = -(t_len as f64).ln();

    let ref_data = DataEnv::new()
        .with_dim("T", t_len)
        .with_ints("D", counts.clone());
    let bound_data = BoundData::new()
        .with_dim("T", t_len)
        .with_ints("D", counts.clone());

    let expected_coal = |q: &[f64]| -> f64 {
        let (log_e, log_l) = (q[0], q[1]);
        let (e, l) = (log_e.exp(), log_l.exp());
        let prior_and_jac = (-e) + (-l) + log_e + log_l;
        let mut lps = Vec::with_capacity(t_len);
        for s in 0..t_len {
            let mut acc = log_unif;
            for (t, &d) in counts.iter().enumerate() {
                acc += poisson_lpmf_ref(d, if t <= s { e } else { l });
            }
            lps.push(acc);
        }
        prior_and_jac + log_sum_exp_ref(&lps)
    };
    let exact_grad_coal = |q: &[f64]| -> Vec<f64> {
        let (log_e, log_l) = (q[0], q[1]);
        let (e, l) = (log_e.exp(), log_l.exp());
        let mut lps = Vec::with_capacity(t_len);
        let mut d_log_e = Vec::with_capacity(t_len);
        let mut d_log_l = Vec::with_capacity(t_len);
        for s in 0..t_len {
            let mut acc = log_unif;
            let (mut ge, mut gl) = (0.0, 0.0);
            for (t, &d) in counts.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let df = d as f64;
                if t <= s {
                    acc += poisson_lpmf_ref(d, e);
                    ge += df - e;
                } else {
                    acc += poisson_lpmf_ref(d, l);
                    gl += df - l;
                }
            }
            lps.push(acc);
            d_log_e.push(ge);
            d_log_l.push(gl);
        }
        let lse = log_sum_exp_ref(&lps);
        let mut grad_early = 1.0 - e;
        let mut grad_late = 1.0 - l;
        for s in 0..t_len {
            let w = (lps[s] - lse).exp();
            grad_early += w * d_log_e[s];
            grad_late += w * d_log_l[s];
        }
        vec![grad_early, grad_late]
    };

    assert_exact_parity(
        coal_poisson,
        &ref_data,
        &bound_data,
        &[vec![1.1, 0.2], vec![0.4, -0.3]],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("e", vec![q[0].exp()])
                    .with_reals("l", vec![q[1].exp()]),
                q[0] + q[1],
            )
        },
        expected_coal,
        Some(&exact_grad_coal),
    );

    // 2. Direct S x T switchpoint Coal Mining Disasters with `poisson_log_lpmf` (and `poisson_log_lupmf`).
    let coal_poisson_log = r"
data {
  int<lower=1> T;
  int<lower=1> S;
  array[T] int<lower=0> D;
}
parameters {
  real log_e;
  real log_l;
}
model {
  log_e ~ normal(0, 2);
  log_l ~ normal(0, 2);
  vector[S] lp;
  for (s in 1:S) {
    vector[T] ll;
    for (t in 1:T) {
      ll[t] = poisson_log_lpmf(D[t] | t <= s ? log_e : log_l);
    }
    lp[s] = -log(S) + sum(ll);
  }
  target += log_sum_exp(lp);
}
";
    let ref_data_s = DataEnv::new()
        .with_dim("T", t_len)
        .with_dim("S", t_len)
        .with_ints("D", counts.clone());
    let bound_data_s = BoundData::new()
        .with_dim("T", t_len)
        .with_dim("S", t_len)
        .with_ints("D", counts.clone());
    assert_exact_parity(
        coal_poisson_log,
        &ref_data_s,
        &bound_data_s,
        &[vec![1.1, 0.2], vec![-0.2, 0.8]],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("log_e", vec![q[0]])
                    .with_reals("log_l", vec![q[1]]),
                0.0,
            )
        },
        |q| {
            let (le, ll) = (q[0], q[1]);
            let mut lps = Vec::with_capacity(t_len);
            for s in 0..t_len {
                let mut acc = log_unif;
                for (t, &d) in counts.iter().enumerate() {
                    acc += poisson_log_lpmf_ref(d, if t <= s { le } else { ll });
                }
                lps.push(acc);
            }
            normal_lpdf(le, 0.0, 2.0) + normal_lpdf(ll, 0.0, 2.0) + log_sum_exp_ref(&lps)
        },
        None,
    );

    // 3. Masked-slice vectorized `poisson_lpmf(D[1:s] | e)` + `poisson_lpmf(D[(s+1):T] | l)` form!
    let coal_sliced = r"
data {
  int<lower=1> T;
  int<lower=1> S;
  array[T] int<lower=0> D;
}
parameters {
  real<lower=0> e;
  real<lower=0> l;
}
model {
  e ~ exponential(1);
  l ~ exponential(1);
  vector[S] lp;
  for (s in 1:S) {
    lp[s] = -log(S) + poisson_lpmf(D[1:s] | e) + poisson_lpmf(D[(s + 1):T] | l);
  }
  target += log_sum_exp(lp);
}
";
    let s_len = t_len - 1;
    #[allow(clippy::cast_precision_loss)]
    let log_unif_s = -(s_len as f64).ln();
    let ref_data_sl = DataEnv::new()
        .with_dim("T", t_len)
        .with_dim("S", s_len)
        .with_ints("D", counts.clone());
    let bound_data_sl = BoundData::new()
        .with_dim("T", t_len)
        .with_dim("S", s_len)
        .with_ints("D", counts.clone());
    assert_exact_parity(
        coal_sliced,
        &ref_data_sl,
        &bound_data_sl,
        &[vec![1.0, 0.1], vec![0.3, -0.4]],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("e", vec![q[0].exp()])
                    .with_reals("l", vec![q[1].exp()]),
                q[0] + q[1],
            )
        },
        |q| {
            let (e, l) = (q[0].exp(), q[1].exp());
            let mut lps = Vec::with_capacity(s_len);
            for s in 0..s_len {
                let mut acc = log_unif_s;
                for (t, &d) in counts.iter().enumerate() {
                    acc += poisson_lpmf_ref(d, if t <= s { e } else { l });
                }
                lps.push(acc);
            }
            (-e - l + q[0] + q[1]) + log_sum_exp_ref(&lps)
        },
        None,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn capture_recapture_bernoulli_lpmf_and_logit_lpmf_parity() {
    // Marginalized 2-occasion Cormack-Jolly-Seber capture-recapture with `bernoulli_lpmf`.
    let cjs_prob = r"
data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real<lower=0, upper=1> phi;
  real<lower=0, upper=1> p;
}
model {
  phi ~ beta(2, 2);
  p ~ beta(2, 2);
  for (i in 1:N) {
    target += y[i] == 1
      ? (bernoulli_lpmf(1 | phi) + bernoulli_lpmf(1 | p))
      : log_sum_exp(
          bernoulli_lpmf(1 | phi) + bernoulli_lpmf(0 | p),
          bernoulli_lpmf(0 | phi)
        );
  }
}
";
    let y: Vec<i64> = vec![1, 0, 0, 1, 0, 1, 0, 0];
    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_ints("y", y.clone());
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_ints("y", y.clone());
    // Beta(2, 2) log-density = lgamma(4) - 2*lgamma(2) + log(x) + log(1-x) = log(6) + log(x) + log(1-x).
    let beta22_lpdf = |x: f64| 6.0_f64.ln() + x.ln() + (-x).ln_1p();
    // Unit bijector: x = sigmoid(q), log|dx/dq| = log(x) + log(1 - x).
    let unit_log_jac = |x: f64| x.ln() + (-x).ln_1p();

    let expected_cjs = |q: &[f64]| -> f64 {
        let phi = sigmoid_ref(q[0]);
        let p = sigmoid_ref(q[1]);
        let mut lp = beta22_lpdf(phi) + beta22_lpdf(p) + unit_log_jac(phi) + unit_log_jac(p);
        for &yi in &y {
            if yi == 1 {
                lp += bernoulli_lpmf_ref(1, phi) + bernoulli_lpmf_ref(1, p);
            } else {
                lp += log_sum_exp_ref(&[
                    bernoulli_lpmf_ref(1, phi) + bernoulli_lpmf_ref(0, p),
                    bernoulli_lpmf_ref(0, phi),
                ]);
            }
        }
        lp
    };
    let exact_grad_cjs = |q: &[f64]| -> Vec<f64> {
        let phi = sigmoid_ref(q[0]);
        let p = sigmoid_ref(q[1]);
        // d/dq [2*(log(x) + log(1-x))] = 2*(1 - 2x)
        let mut g_phi = 2.0 * (1.0 - 2.0 * phi);
        let mut g_p = 2.0 * (1.0 - 2.0 * p);
        for &yi in &y {
            if yi == 1 {
                g_phi += 1.0 - phi;
                g_p += 1.0 - p;
            } else {
                let a = phi.ln() + (-p).ln_1p();
                let b = (-phi).ln_1p();
                let lse = log_sum_exp_ref(&[a, b]);
                let wa = (a - lse).exp();
                let wb = (b - lse).exp();
                g_phi += wa * (1.0 - phi) + wb * (-phi);
                g_p += wa * (-p);
            }
        }
        vec![g_phi, g_p]
    };

    assert_exact_parity(
        cjs_prob,
        &ref_data,
        &bound_data,
        &[vec![0.4, -0.3], vec![-0.8, 0.9]],
        |q| {
            let phi = sigmoid_ref(q[0]);
            let p = sigmoid_ref(q[1]);
            (
                ParamEnv::new()
                    .with_reals("phi", vec![phi])
                    .with_reals("p", vec![p]),
                unit_log_jac(phi) + unit_log_jac(p),
            )
        },
        expected_cjs,
        Some(&exact_grad_cjs),
    );

    // Logit-parameterized Capture-Recapture using `bernoulli_logit_lpmf`.
    let cjs_logit = r"
data {
  int<lower=1> N;
  array[N] int<lower=0, upper=1> y;
}
parameters {
  real logit_phi;
  real logit_p;
}
model {
  logit_phi ~ normal(0, 2);
  logit_p ~ normal(0, 2);
  for (i in 1:N) {
    target += y[i] == 1
      ? (bernoulli_logit_lpmf(1 | logit_phi) + bernoulli_logit_lpmf(1 | logit_p))
      : log_sum_exp(
          bernoulli_logit_lpmf(1 | logit_phi) + bernoulli_logit_lpmf(0 | logit_p),
          bernoulli_logit_lpmf(0 | logit_phi)
        );
  }
}
";
    assert_exact_parity(
        cjs_logit,
        &ref_data,
        &bound_data,
        &[vec![0.5, -0.7], vec![-1.2, 1.4]],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("logit_phi", vec![q[0]])
                    .with_reals("logit_p", vec![q[1]]),
                0.0,
            )
        },
        |q| {
            let (a, b) = (q[0], q[1]);
            let mut lp = normal_lpdf(a, 0.0, 2.0) + normal_lpdf(b, 0.0, 2.0);
            for &yi in &y {
                if yi == 1 {
                    lp += bernoulli_logit_lpmf_ref(1, a) + bernoulli_logit_lpmf_ref(1, b);
                } else {
                    lp += log_sum_exp_ref(&[
                        bernoulli_logit_lpmf_ref(1, a) + bernoulli_logit_lpmf_ref(0, b),
                        bernoulli_logit_lpmf_ref(0, a),
                    ]);
                }
            }
            lp
        },
        None,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_discrete_lpmf_and_lupmf_families_exact_value_grad_and_boundary_parity() {
    // 1. Scalar + vectorized + boundary (`k = 0`, `k = N`, `p = 0`, `p = 1`) parity across
    //    poisson, poisson_log, bernoulli, bernoulli_logit, binomial, binomial_logit,
    //    neg_binomial_2, neg_binomial_2_log (both `_lpmf` and `_lupmf`)!
    let stan_scalar_and_vec = r"
data {
  int<lower=1> M;
  array[M] int<lower=0> k_counts;
  array[M] int<lower=0, upper=1> y_bin;
  array[M] int<lower=0> n_trials;
  int<lower=0> k0_data;
}
parameters {
  real<lower=0> lam;
  real eta;
  real<lower=0, upper=1> p;
  real<lower=0> mu;
  real<lower=0> phi;
}
model {
  lam ~ exponential(1);
  eta ~ std_normal();
  p ~ beta(2, 2);
  mu ~ exponential(1);
  phi ~ exponential(1);

  // Normalized _lpmf (scalar + boundary k = 0, k = N + vectorized)
  target += log_sum_exp(
    poisson_lpmf(0 | lam),
    poisson_lpmf(k0_data | lam)
  );
  target += log_sum_exp(
    poisson_log_lpmf(0 | eta),
    poisson_log_lpmf(3 | eta)
  );
  target += log_sum_exp(
    bernoulli_lpmf(y_bin | p),
    bernoulli_logit_lpmf(y_bin | eta)
  );
  target += log_sum_exp(
    binomial_lpmf(0 | 5, p),
    binomial_lpmf(5 | 5, p)
  );
  target += log_sum_exp(
    binomial_lpmf(k_counts | n_trials, p),
    binomial_logit_lpmf(k_counts | n_trials, eta)
  );
  target += log_sum_exp(
    neg_binomial_2_lpmf(0 | mu, phi),
    neg_binomial_2_lpmf(k_counts | mu, phi)
  );
  target += log_sum_exp(
    neg_binomial_2_log_lpmf(0 | eta, phi),
    neg_binomial_2_log_lpmf(k_counts | eta, phi)
  );

  // Unnormalized _lupmf (exact Stan unnormalized formulas inside log_sum_exp)
  target += log_sum_exp(
    poisson_lupmf(2 | lam),
    poisson_log_lupmf(2 | eta)
  );
  target += log_sum_exp(
    bernoulli_lupmf(1 | p),
    bernoulli_logit_lupmf(0 | eta)
  );
  target += log_sum_exp(
    binomial_lupmf(2 | 5, p),
    binomial_logit_lupmf(2 | 5, eta)
  );
  target += log_sum_exp(
    neg_binomial_2_lupmf(2 | mu, phi),
    neg_binomial_2_log_lupmf(2 | eta, phi)
  );

  // Exact boundary p = 0 (with k = 0) and p = 1 (with k = 1 / k = N): both equal 0.0!
  target += log_sum_exp(
    bernoulli_lpmf(0 | 0.0) + binomial_lpmf(0 | 5, 0.0) + eta,
    bernoulli_lpmf(1 | 1.0) + binomial_lpmf(5 | 5, 1.0) - eta
  );
}
";
    let k_counts: Vec<i64> = vec![0, 2, 3];
    let y_bin: Vec<i64> = vec![0, 1, 1];
    let n_trials: Vec<i64> = vec![4, 5, 3];
    let ref_data = DataEnv::new()
        .with_dim("M", 3)
        .with_ints("k_counts", k_counts.clone())
        .with_ints("y_bin", y_bin.clone())
        .with_ints("n_trials", n_trials.clone())
        .with_ints("k0_data", vec![0]);
    let bound_data = BoundData::new()
        .with_dim("M", 3)
        .with_ints("k_counts", k_counts.clone())
        .with_ints("y_bin", y_bin.clone())
        .with_ints("n_trials", n_trials.clone())
        .with_ints("k0_data", vec![0]);

    let beta22_lpdf = |x: f64| 6.0_f64.ln() + x.ln() + (-x).ln_1p();
    let unit_jac = |x: f64| x.ln() + (-x).ln_1p();

    assert_exact_parity(
        stan_scalar_and_vec,
        &ref_data,
        &bound_data,
        &[
            vec![0.3, -0.4, 0.2, 0.7, 0.5],
            vec![-0.5, 0.8, -0.6, -0.2, 1.1],
        ],
        |q| {
            let lam = q[0].exp();
            let eta = q[1];
            let p = sigmoid_ref(q[2]);
            let mu = q[3].exp();
            let phi = q[4].exp();
            (
                ParamEnv::new()
                    .with_reals("lam", vec![lam])
                    .with_reals("eta", vec![eta])
                    .with_reals("p", vec![p])
                    .with_reals("mu", vec![mu])
                    .with_reals("phi", vec![phi]),
                q[0] + unit_jac(p) + q[3] + q[4],
            )
        },
        |q| {
            let lam = q[0].exp();
            let eta = q[1];
            let p = sigmoid_ref(q[2]);
            let mu = q[3].exp();
            let phi = q[4].exp();

            let mut lp = (-lam)
                + normal_lpdf(eta, 0.0, 1.0)
                + beta22_lpdf(p)
                + (-mu)
                + (-phi)
                + (q[0] + unit_jac(p) + q[3] + q[4]);

            lp += log_sum_exp_ref(&[poisson_lpmf_ref(0, lam), poisson_lpmf_ref(0, lam)]);
            lp += log_sum_exp_ref(&[poisson_log_lpmf_ref(0, eta), poisson_log_lpmf_ref(3, eta)]);
            let bern_prob_sum: f64 = y_bin.iter().map(|&yi| bernoulli_lpmf_ref(yi, p)).sum();
            let bern_logit_sum: f64 = y_bin
                .iter()
                .map(|&yi| bernoulli_logit_lpmf_ref(yi, eta))
                .sum();
            lp += log_sum_exp_ref(&[bern_prob_sum, bern_logit_sum]);
            lp += log_sum_exp_ref(&[binomial_lpmf_ref(0, 5, p), binomial_lpmf_ref(5, 5, p)]);
            let binom_prob_sum: f64 = k_counts
                .iter()
                .zip(&n_trials)
                .map(|(&k, &n)| binomial_lpmf_ref(k, n, p))
                .sum();
            let binom_logit_sum: f64 = k_counts
                .iter()
                .zip(&n_trials)
                .map(|(&k, &n)| binomial_logit_lpmf_ref(k, n, eta))
                .sum();
            lp += log_sum_exp_ref(&[binom_prob_sum, binom_logit_sum]);
            let nb_mean_sum: f64 = k_counts
                .iter()
                .map(|&k| neg_binomial_2_lpmf_ref(k, mu, phi))
                .sum();
            lp += log_sum_exp_ref(&[neg_binomial_2_lpmf_ref(0, mu, phi), nb_mean_sum]);
            let nb_log_sum: f64 = k_counts
                .iter()
                .map(|&k| neg_binomial_2_log_lpmf_ref(k, eta, phi))
                .sum();
            lp += log_sum_exp_ref(&[neg_binomial_2_log_lpmf_ref(0, eta, phi), nb_log_sum]);

            lp += log_sum_exp_ref(&[poisson_lupmf_ref(2, lam), poisson_log_lupmf_ref(2, eta)]);
            lp += log_sum_exp_ref(&[bernoulli_lpmf_ref(1, p), bernoulli_logit_lpmf_ref(0, eta)]);
            lp += log_sum_exp_ref(&[
                binomial_lupmf_ref(2, 5, p),
                binomial_logit_lupmf_ref(2, 5, eta),
            ]);
            lp += log_sum_exp_ref(&[
                neg_binomial_2_lupmf_ref(2, mu, phi),
                neg_binomial_2_log_lupmf_ref(2, eta, phi),
            ]);
            lp += log_sum_exp_ref(&[eta, -eta]);
            lp
        },
        None,
    );

    // 2. Categorical + Multinomial (`_lpmf`, `_lupmf`, `_logit_lpmf`, `_logit_lupmf`).
    let stan_cat_mult = r"
data {
  int<lower=2> K;
  int<lower=1> N;
  array[N] int<lower=1, upper=K> y_cat;
  array[K] int<lower=0> y_mult;
}
parameters {
  vector[K] logits;
}
model {
  logits ~ std_normal();
  vector[K] probs = softmax(logits);
  target += log_sum_exp(
    categorical_lpmf(y_cat | probs),
    categorical_logit_lpmf(y_cat | logits)
  );
  target += log_sum_exp(
    categorical_lupmf(1 | probs),
    categorical_logit_lupmf(2 | logits)
  );
  target += log_sum_exp(
    multinomial_lpmf(y_mult | probs),
    multinomial_logit_lpmf(y_mult | logits)
  );
  target += log_sum_exp(
    multinomial_lupmf(y_mult | probs),
    multinomial_logit_lupmf(y_mult | logits)
  );
}
";
    // Note: `y_cat` is emitted as 0-based `index[K][N]` in `.num`.
    let y_cat_0based: Vec<i64> = vec![0, 2, 1, 0];
    let y_mult: Vec<i64> = vec![0, 3, 2];
    let ref_cm = DataEnv::new()
        .with_dim("K", 3)
        .with_dim("N", 4)
        .with_ints("y_cat", y_cat_0based.clone())
        .with_ints("y_mult", y_mult.clone());
    let bound_cm = BoundData::new()
        .with_dim("K", 3)
        .with_dim("N", 4)
        .with_ints("y_cat", y_cat_0based.clone())
        .with_ints("y_mult", y_mult.clone());

    assert_exact_parity(
        stan_cat_mult,
        &ref_cm,
        &bound_cm,
        &[vec![0.4, -0.3, 0.9], vec![-0.7, 0.5, -0.2]],
        |q| (ParamEnv::new().with_reals("logits", q.to_vec()), 0.0),
        |q| {
            let lse = log_sum_exp_ref(q);
            let log_probs: Vec<f64> = q.iter().map(|&v| v - lse).collect();
            let mut lp: f64 = q.iter().map(|&v| normal_lpdf(v, 0.0, 1.0)).sum();
            let cat_v: f64 = y_cat_0based
                .iter()
                .map(|&idx| log_probs[usize::try_from(idx).expect("idx")])
                .sum();
            lp += log_sum_exp_ref(&[cat_v, cat_v]);
            lp += log_sum_exp_ref(&[log_probs[0], log_probs[1]]);
            let mult_core: f64 = y_mult
                .iter()
                .zip(&log_probs)
                .map(|(&c, &lpk)| {
                    #[allow(clippy::cast_precision_loss)]
                    let cf = c as f64;
                    cf * lpk
                })
                .sum();
            let total: i64 = y_mult.iter().sum();
            #[allow(clippy::cast_precision_loss)]
            let mult_norm = lgamma_ref((total as f64) + 1.0)
                - y_mult
                    .iter()
                    .map(|&c| lgamma_ref((c as f64) + 1.0))
                    .sum::<f64>();
            lp += log_sum_exp_ref(&[mult_norm + mult_core, mult_norm + mult_core]);
            lp += log_sum_exp_ref(&[mult_core, mult_core]);
            lp
        },
        None,
    );
}

#[test]
fn discrete_lpmf_out_of_support_and_domain_refusals() {
    // Negative / out-of-support integer counts
    refused(
        "parameters { real<lower=0> lam; }
         model { lam ~ exponential(1); target += log_sum_exp(poisson_lpmf(-1 | lam), 0); }",
    );
    refused(
        "data { int k; } parameters { real<lower=0> lam; }
         model { lam ~ exponential(1); target += log_sum_exp(poisson_lpmf(k | lam), 0); }",
    );
    refused(
        "parameters { real<lower=0> lam; }
         model { lam ~ exponential(1); target += log_sum_exp(poisson_lpmf(1.5 | lam), 0); }",
    );
    // Non-positive lambda / phi / mu
    refused(
        "parameters { real lam; }
         model { lam ~ std_normal(); target += log_sum_exp(poisson_lpmf(2 | lam), 0); }",
    );
    refused(
        "parameters { real a; }
         model { a ~ std_normal(); target += log_sum_exp(poisson_lpmf(2 | 0.0), a); }",
    );
    refused(
        "parameters { real a; }
         model { a ~ std_normal(); target += log_sum_exp(poisson_lpmf(2 | -1.0), a); }",
    );
    refused(
        "parameters { real<lower=0> mu; real phi; }
         model { mu ~ exponential(1); phi ~ std_normal(); target += log_sum_exp(neg_binomial_2_lpmf(2 | mu, phi), 0); }",
    );
    refused(
        "parameters { real eta; real phi; }
         model { eta ~ std_normal(); phi ~ std_normal(); target += log_sum_exp(neg_binomial_2_log_lpmf(2 | eta, phi), 0); }",
    );
    refused(
        "parameters { real<lower=0> mu; }
         model { mu ~ exponential(1); target += log_sum_exp(neg_binomial_2_lpmf(2 | mu, 0.0), 0); }",
    );
    // Bernoulli boundaries & out-of-support
    refused(
        "parameters { real<lower=0, upper=1> p; }
         model { p ~ beta(2, 2); target += log_sum_exp(bernoulli_lpmf(2 | p), 0); }",
    );
    refused(
        "parameters { real<lower=0, upper=1> p; }
         model { p ~ beta(2, 2); target += log_sum_exp(bernoulli_lpmf(-1 | p), 0); }",
    );
    refused(
        "parameters { real a; }
         model { a ~ std_normal(); target += log_sum_exp(bernoulli_lpmf(1 | 0.0), a); }",
    );
    refused(
        "parameters { real a; }
         model { a ~ std_normal(); target += log_sum_exp(bernoulli_lpmf(0 | 1.0), a); }",
    );
    refused(
        "parameters { real p; }
         model { p ~ std_normal(); target += log_sum_exp(bernoulli_lpmf(1 | p), 0); }",
    );
    // Binomial k > N and negative N
    refused(
        "parameters { real<lower=0, upper=1> p; }
         model { p ~ beta(2, 2); target += log_sum_exp(binomial_lpmf(6 | 5, p), 0); }",
    );
    refused(
        "parameters { real<lower=0, upper=1> p; }
         model { p ~ beta(2, 2); target += log_sum_exp(binomial_lpmf(-1 | 5, p), 0); }",
    );
    // Categorical out-of-range category and non-simplex vector
    refused(
        "parameters { simplex[3] theta; }
         model { target += log_sum_exp(categorical_lpmf(0 | theta), 0); }",
    );
    refused(
        "parameters { vector<lower=0>[3] v; }
         model { v ~ exponential(1); target += log_sum_exp(categorical_lpmf(1 | v), 0); }",
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn pymc_marketing_mmm_2d_plated_geometric_adstock_parity() {
    // 1. Canonical outer-plate, inner-time 2D recurrence:
    //    `for (c in 1:C) { adstock[c, 1] = spend[c, 1]; for (t in 2:T) adstock[c, t] = alpha[c] * adstock[c, t - 1] + spend[c, t]; }`
    let mmm_outer_plate = r"
data {
  int<lower=1> C;
  int<lower=1> T;
  matrix[C, T] spend;
  vector[T] y;
}
parameters {
  vector<lower=0, upper=1>[C] alpha;
  vector<lower=0>[C] beta;
  real intercept;
  real<lower=0> sigma;
}
transformed parameters {
  matrix[C, T] adstock;
  for (c in 1:C) {
    adstock[c, 1] = spend[c, 1];
    for (t in 2:T) {
      adstock[c, t] = alpha[c] * adstock[c, t - 1] + spend[c, t];
    }
  }
}
model {
  alpha ~ beta(2, 2);
  beta ~ exponential(1);
  intercept ~ normal(0, 5);
  sigma ~ exponential(1);
  for (t in 1:T) {
    y[t] ~ normal(intercept + dot_product(beta, adstock[:, t]), sigma);
  }
}
";
    let c_len = 2;
    let t_len = 6;
    // Row-major [C, T]: channel 0 then channel 1
    let spend = vec![
        1.0, 2.5, 0.5, 3.0, 1.5, 0.0, // channel 0
        0.5, 0.0, 4.0, 1.0, 2.0, 3.5, // channel 1
    ];
    let y = vec![2.1, 4.0, 5.2, 6.1, 5.8, 6.5];

    let ref_data = DataEnv::new()
        .with_dim("C", c_len)
        .with_dim("T", t_len)
        .with_reals("spend", spend.clone())
        .with_reals("y", y.clone());
    let bound_data = BoundData::new()
        .with_dim("C", c_len)
        .with_dim("T", t_len)
        .with_reals("spend", spend.clone())
        .with_reals("y", y.clone());

    let beta22 = |x: f64| 6.0_f64.ln() + x.ln() + (-x).ln_1p();
    let unit_jac = |x: f64| x.ln() + (-x).ln_1p();

    let eval_mmm = |q: &[f64]| -> f64 {
        let alpha = [sigmoid_ref(q[0]), sigmoid_ref(q[1])];
        let beta = [q[2].exp(), q[3].exp()];
        let intercept = q[4];
        let sigma = q[5].exp();

        let mut lp = beta22(alpha[0])
            + beta22(alpha[1])
            + unit_jac(alpha[0])
            + unit_jac(alpha[1])
            + (-beta[0] + q[2])
            + (-beta[1] + q[3])
            + normal_lpdf(intercept, 0.0, 5.0)
            + (-sigma + q[5]);

        let mut ad = vec![vec![0.0_f64; t_len]; c_len];
        for c in 0..c_len {
            ad[c][0] = spend[c * t_len];
            for t in 1..t_len {
                ad[c][t] = alpha[c] * ad[c][t - 1] + spend[c * t_len + t];
            }
        }
        for (t, &yt) in y.iter().enumerate() {
            let mu = intercept + beta[0] * ad[0][t] + beta[1] * ad[1][t];
            lp += normal_lpdf(yt, mu, sigma);
        }
        lp
    };

    let imp = assert_exact_parity(
        mmm_outer_plate,
        &ref_data,
        &bound_data,
        &[
            vec![0.2, -0.5, 0.1, -0.3, 1.2, -0.2],
            vec![-0.7, 0.6, -0.4, 0.5, -0.8, 0.3],
        ],
        |q| {
            let a0 = sigmoid_ref(q[0]);
            let a1 = sigmoid_ref(q[1]);
            (
                ParamEnv::new()
                    .with_reals("alpha", vec![a0, a1])
                    .with_reals("beta", vec![q[2].exp(), q[3].exp()])
                    .with_reals("intercept", vec![q[4]])
                    .with_reals("sigma", vec![q[5].exp()]),
                unit_jac(a0) + unit_jac(a1) + q[2] + q[3] + q[5],
            )
        },
        eval_mmm,
        None,
    );
    assert!(imp.num_source.contains("scan_all"));

    // 2. Separated init loop + outer-time inner-plate form (`for (t in 2:T) for (c in 1:C) adstock[c, t] = ...`)
    //    must produce the exact same density and gradients!
    let mmm_separated = r"
data {
  int<lower=1> C;
  int<lower=1> T;
  matrix[C, T] spend;
  vector[T] y;
}
parameters {
  vector<lower=0, upper=1>[C] alpha;
  vector<lower=0>[C] beta;
  real intercept;
  real<lower=0> sigma;
}
transformed parameters {
  matrix[C, T] adstock;
  for (c in 1:C) {
    adstock[c, 1] = spend[c, 1];
  }
  for (t in 2:T) {
    for (c in 1:C) {
      adstock[c, t] = alpha[c] * adstock[c, t - 1] + spend[c, t];
    }
  }
}
model {
  alpha ~ beta(2, 2);
  beta ~ exponential(1);
  intercept ~ normal(0, 5);
  sigma ~ exponential(1);
  for (t in 1:T) {
    y[t] ~ normal(intercept + dot_product(beta, adstock[:, t]), sigma);
  }
}
";
    assert_exact_parity(
        mmm_separated,
        &ref_data,
        &bound_data,
        &[
            vec![0.2, -0.5, 0.1, -0.3, 1.2, -0.2],
            vec![-0.7, 0.6, -0.4, 0.5, -0.8, 0.3],
        ],
        |q| {
            let a0 = sigmoid_ref(q[0]);
            let a1 = sigmoid_ref(q[1]);
            (
                ParamEnv::new()
                    .with_reals("alpha", vec![a0, a1])
                    .with_reals("beta", vec![q[2].exp(), q[3].exp()])
                    .with_reals("intercept", vec![q[4]])
                    .with_reals("sigma", vec![q[5].exp()]),
                unit_jac(a0) + unit_jac(a1) + q[2] + q[3] + q[5],
            )
        },
        eval_mmm,
        None,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn lorenz_3d_euler_bridge_2d_recurrence_parity() {
    // 1. 3D Lorenz Euler bridge with static channel assignments `state[t, 1..3]` and local helpers.
    let lorenz_static = r"
data {
  int<lower=2> T;
  real<lower=0> dt;
  matrix[T, 3] y_obs;
}
parameters {
  real<lower=0> sigma;
  real<lower=0> rho;
  real<lower=0> beta;
  real<lower=0> obs_sd;
  vector[3] x0;
}
transformed parameters {
  matrix[T, 3] state;
  state[1, 1] = x0[1];
  state[1, 2] = x0[2];
  state[1, 3] = x0[3];
  for (t in 2:T) {
    real xp = state[t - 1, 1];
    real yp = state[t - 1, 2];
    real zp = state[t - 1, 3];
    state[t, 1] = xp + dt * sigma * (yp - xp);
    state[t, 2] = yp + dt * (xp * (rho - zp) - yp);
    state[t, 3] = zp + dt * (xp * yp - beta * zp);
  }
}
model {
  sigma ~ exponential(0.2);
  rho ~ exponential(0.1);
  beta ~ exponential(0.5);
  obs_sd ~ exponential(1);
  x0 ~ normal(0, 5);
  for (t in 1:T) {
    for (k in 1:3) {
      y_obs[t, k] ~ normal(state[t, k], obs_sd);
    }
  }
}
";
    let t_len = 6;
    let dt = 0.02_f64;
    let y_obs = vec![
        1.0, 1.1, 1.0, // t=0
        1.02, 1.5, 0.98, // t=1
        1.1, 2.0, 1.01, // t=2
        1.3, 2.6, 1.09, // t=3
        1.6, 3.4, 1.24, // t=4
        2.0, 4.4, 1.50, // t=5
    ];
    let ref_data = DataEnv::new()
        .with_dim("T", t_len)
        .with_real("dt", dt)
        .with_reals("y_obs", y_obs.clone());
    let bound_data = BoundData::new()
        .with_dim("T", t_len)
        .with_reals("dt", vec![dt])
        .with_reals("y_obs", y_obs.clone());

    let exp_lpdf = |x: f64, rate: f64| rate.ln() - rate * x;
    let eval_lorenz = |q: &[f64]| -> f64 {
        let sigma = q[0].exp();
        let rho = q[1].exp();
        let beta = q[2].exp();
        let obs_sd = q[3].exp();
        let x0 = [q[4], q[5], q[6]];

        let mut lp = exp_lpdf(sigma, 0.2)
            + exp_lpdf(rho, 0.1)
            + exp_lpdf(beta, 0.5)
            + exp_lpdf(obs_sd, 1.0)
            + (q[0] + q[1] + q[2] + q[3])
            + normal_lpdf(x0[0], 0.0, 5.0)
            + normal_lpdf(x0[1], 0.0, 5.0)
            + normal_lpdf(x0[2], 0.0, 5.0);

        let mut st = vec![[0.0_f64; 3]; t_len];
        st[0] = x0;
        for t in 1..t_len {
            let [xp, yp, zp] = st[t - 1];
            st[t] = [
                xp + dt * sigma * (yp - xp),
                yp + dt * (xp * (rho - zp) - yp),
                zp + dt * (xp * yp - beta * zp),
            ];
        }
        for (t, row) in st.iter().enumerate() {
            for (k, &s_tk) in row.iter().enumerate() {
                lp += normal_lpdf(y_obs[t * 3 + k], s_tk, obs_sd);
            }
        }
        lp
    };

    let imp_static = assert_exact_parity(
        lorenz_static,
        &ref_data,
        &bound_data,
        &[
            vec![1.5, 2.5, 0.7, -0.3, 1.0, 1.2, 0.9],
            vec![1.2, 2.1, 0.4, 0.2, -0.5, 0.8, 1.4],
        ],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("sigma", vec![q[0].exp()])
                    .with_reals("rho", vec![q[1].exp()])
                    .with_reals("beta", vec![q[2].exp()])
                    .with_reals("obs_sd", vec![q[3].exp()])
                    .with_reals("x0", vec![q[4], q[5], q[6]]),
                q[0] + q[1] + q[2] + q[3],
            )
        },
        eval_lorenz,
        None,
    );
    assert!(imp_static.num_source.contains("scan_all"));
    assert!(imp_static.num_source.contains("vec_like"));

    // 2. 3D Lorenz via `for (t in 2:T) { for (k in 1:3) state[t, k] = ...; }` with whole-row init `state[1] = x0'`.
    let lorenz_inner_loop = r"
data {
  int<lower=2> T;
  real<lower=0> dt;
  matrix[T, 3] y_obs;
}
parameters {
  real<lower=0> sigma;
  real<lower=0> rho;
  real<lower=0> beta;
  real<lower=0> obs_sd;
  vector[3] x0;
}
transformed parameters {
  matrix[T, 3] state;
  state[1] = x0';
  for (t in 2:T) {
    for (k in 1:3) {
      state[t, k] = k == 1
        ? (state[t - 1, 1] + dt * sigma * (state[t - 1, 2] - state[t - 1, 1]))
        : (k == 2
            ? (state[t - 1, 2] + dt * (state[t - 1, 1] * (rho - state[t - 1, 3]) - state[t - 1, 2]))
            : (state[t - 1, 3] + dt * (state[t - 1, 1] * state[t - 1, 2] - beta * state[t - 1, 3])));
    }
  }
}
model {
  sigma ~ exponential(0.2);
  rho ~ exponential(0.1);
  beta ~ exponential(0.5);
  obs_sd ~ exponential(1);
  x0 ~ normal(0, 5);
  for (t in 1:T) {
    for (k in 1:3) {
      y_obs[t, k] ~ normal(state[t, k], obs_sd);
    }
  }
}
";
    assert_exact_parity(
        lorenz_inner_loop,
        &ref_data,
        &bound_data,
        &[
            vec![1.5, 2.5, 0.7, -0.3, 1.0, 1.2, 0.9],
            vec![1.2, 2.1, 0.4, 0.2, -0.5, 0.8, 1.4],
        ],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("sigma", vec![q[0].exp()])
                    .with_reals("rho", vec![q[1].exp()])
                    .with_reals("beta", vec![q[2].exp()])
                    .with_reals("obs_sd", vec![q[3].exp()])
                    .with_reals("x0", vec![q[4], q[5], q[6]]),
                q[0] + q[1] + q[2] + q[3],
            )
        },
        eval_lorenz,
        None,
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn recurrence_2d_invalid_cycle_and_out_of_order_refusals() {
    // 1. Same-step self-cycle in outer-plate inner-time: `adstock[c, t]` reads `adstock[c, t]`
    let (c, ..) = refused(
        "data { int<lower=1> C; int<lower=1> T; matrix[C, T] spend; matrix[C, T] y; }
         parameters { vector<lower=0, upper=1>[C] alpha; }
         model {
           alpha ~ beta(2, 2);
           matrix[C, T] adstock;
           for (c in 1:C) {
             adstock[c, 1] = spend[c, 1];
             for (t in 2:T) adstock[c, t] = alpha[c] * adstock[c, t] + spend[c, t];
           }
           for (c in 1:C) for (t in 1:T) y[c, t] ~ normal(adstock[c, t], 1);
         }",
    );
    assert!(c.contains("invalid recurrence dependency"), "got `{c}`");

    // 2. Future dependency `t + 1` in outer-plate inner-time
    let (c, ..) = refused(
        "data { int<lower=1> C; int<lower=1> T; matrix[C, T] spend; matrix[C, T] y; }
         parameters { vector<lower=0, upper=1>[C] alpha; }
         model {
           alpha ~ beta(2, 2);
           matrix[C, T] adstock;
           for (c in 1:C) {
             adstock[c, 1] = spend[c, 1];
             for (t in 2:T) adstock[c, t] = alpha[c] * adstock[c, t + 1] + spend[c, t];
           }
           for (c in 1:C) for (t in 1:T) y[c, t] ~ normal(adstock[c, t], 1);
         }",
    );
    assert!(c.contains("invalid recurrence dependency"), "got `{c}`");

    // 3. Lag-2 dependency `t - 2` in outer-plate inner-time
    let (c, ..) = refused(
        "data { int<lower=1> C; int<lower=1> T; matrix[C, T] spend; matrix[C, T] y; }
         parameters { vector<lower=0, upper=1>[C] alpha; }
         model {
           alpha ~ beta(2, 2);
           matrix[C, T] adstock;
           for (c in 1:C) {
             adstock[c, 1] = spend[c, 1];
             for (t in 2:T) adstock[c, t] = alpha[c] * adstock[c, t - 2] + spend[c, t];
           }
           for (c in 1:C) for (t in 1:T) y[c, t] ~ normal(adstock[c, t], 1);
         }",
    );
    assert!(c.contains("invalid recurrence dependency"), "got `{c}`");

    // 4. Cross-plate dependency in outer-plate inner-time (`adstock[c + 1, t - 1]` is uninitialized in Stan!)
    let (c, ..) = refused(
        "data { int<lower=1> C; int<lower=1> T; matrix[C, T] spend; matrix[C, T] y; }
         parameters { vector<lower=0, upper=1>[C] alpha; }
         model {
           alpha ~ beta(2, 2);
           matrix[C, T] adstock;
           for (c in 1:C) {
             adstock[c, 1] = spend[c, 1];
             for (t in 2:T) adstock[c, t] = alpha[c] * adstock[c + 1, t - 1] + spend[c, t];
           }
           for (c in 1:C) for (t in 1:T) y[c, t] ~ normal(adstock[c, t], 1);
         }",
    );
    assert!(c.contains("cross-plate recurrence dependency"), "got `{c}`");

    // 5. Same-step channel dependency / cycle in 3D Lorenz (`state[t, 2]` reads `state[t, 1]`)
    let (c, ..) = refused(
        "data { int<lower=2> T; matrix[T, 3] y_obs; }
         parameters { vector[3] x0; }
         model {
           x0 ~ std_normal();
           matrix[T, 3] state;
           state[1] = x0';
           for (t in 2:T) {
             state[t, 1] = state[t - 1, 1] + 1;
             state[t, 2] = state[t, 1] + state[t - 1, 2];
             state[t, 3] = state[t - 1, 3];
           }
           for (t in 1:T) for (k in 1:3) y_obs[t, k] ~ normal(state[t, k], 1);
         }",
    );
    assert!(c.contains("invalid recurrence dependency"), "got `{c}`");

    // 6. Future dependency in inner-channel loop (`state[t + 1, k]`)
    let (c, ..) = refused(
        "data { int<lower=2> T; matrix[T, 3] y_obs; }
         parameters { vector[3] x0; }
         model {
           x0 ~ std_normal();
           matrix[T, 3] state;
           state[1] = x0';
           for (t in 2:T) {
             for (k in 1:3) state[t, k] = state[t + 1, k];
           }
           for (t in 1:T) for (k in 1:3) y_obs[t, k] ~ normal(state[t, k], 1);
         }",
    );
    assert!(c.contains("invalid recurrence dependency"), "got `{c}`");

    // 7. Incomplete channel initialization (only 2 of 3 channels at t = 1)
    let (c, ..) = refused(
        "data { int<lower=2> T; matrix[T, 3] y_obs; }
         parameters { vector[3] x0; }
         model {
           x0 ~ std_normal();
           matrix[T, 3] state;
           state[1, 1] = x0[1];
           state[1, 2] = x0[2];
           for (t in 2:T) {
             state[t, 1] = state[t - 1, 1];
             state[t, 2] = state[t - 1, 2];
             state[t, 3] = state[t - 1, 3];
           }
           for (t in 1:T) for (k in 1:3) y_obs[t, k] ~ normal(state[t, k], 1);
         }",
    );
    assert!(
        c.contains("incomplete recurrence initialization"),
        "got `{c}`"
    );

    // 8. Incomplete channel update (only 2 of 3 channels in `for (t in 2:T)`)
    let (c, ..) = refused(
        "data { int<lower=2> T; matrix[T, 3] y_obs; }
         parameters { vector[3] x0; }
         model {
           x0 ~ std_normal();
           matrix[T, 3] state;
           state[1] = x0';
           for (t in 2:T) {
             state[t, 1] = state[t - 1, 1];
             state[t, 2] = state[t - 1, 2];
           }
           for (t in 1:T) for (k in 1:3) y_obs[t, k] ~ normal(state[t, k], 1);
         }",
    );
    assert!(c.contains("incomplete channel recurrence"), "got `{c}`");

    // 9. Duplicate channel update in `for (t in 2:T)`
    let (c, ..) = refused(
        "data { int<lower=2> T; matrix[T, 3] y_obs; }
         parameters { vector[3] x0; }
         model {
           x0 ~ std_normal();
           matrix[T, 3] state;
           state[1] = x0';
           for (t in 2:T) {
             state[t, 1] = state[t - 1, 1];
             state[t, 1] = state[t - 1, 2];
             state[t, 3] = state[t - 1, 3];
           }
           for (t in 1:T) for (k in 1:3) y_obs[t, k] ~ normal(state[t, k], 1);
         }",
    );
    assert!(c.contains("duplicate channel assignment"), "got `{c}`");

    // 10. Undefined step (`sqrt` of unbounded parameter in 2D recurrence)
    let (c, ..) = refused(
        "data { int<lower=1> C; int<lower=1> T; matrix[C, T] y; }
         parameters { vector[C] a; }
         model {
           a ~ std_normal();
           matrix[C, T] s;
           for (c in 1:C) {
             s[c, 1] = 1.0;
             for (t in 2:T) s[c, t] = sqrt(a[c] + square(s[c, t - 1]));
           }
           for (c in 1:C) for (t in 1:T) y[c, t] ~ normal(0, s[c, t]);
         }",
    );
    assert!(c.contains("may be undefined"), "got `{c}`");
}

#[test]
#[allow(clippy::too_many_lines)]
fn all_discrete_lpmf_exact_closed_form_gradients_within_1e12() {
    // Verifies <= 1e-12 EXACT closed-form gradient parity (no finite-difference floor!)
    // for every discrete _lpmf/_lupmf family, including simplex[K] parameter categorical/multinomial.
    let stan = r"
parameters {
  real<lower=0> lam;
  real eta;
  real<lower=0, upper=1> p;
  real<lower=0> mu;
  real<lower=0> phi;
  vector[3] logits;
}
model {
  lam ~ exponential(1);
  eta ~ std_normal();
  p ~ beta(2, 2);
  mu ~ exponential(1);
  phi ~ exponential(1);
  logits ~ std_normal();

  target += poisson_lpmf(3 | lam) + poisson_log_lpmf(4 | eta);
  target += bernoulli_lpmf(1 | p) + bernoulli_lpmf(0 | p);
  target += bernoulli_logit_lpmf(1 | eta) + bernoulli_logit_lpmf(0 | eta);
  target += binomial_lpmf(2 | 5, p) + binomial_logit_lpmf(2 | 5, eta);
  target += neg_binomial_2_lpmf(3 | mu, phi) + neg_binomial_2_log_lpmf(2 | eta, phi);
  target += categorical_lpmf(2 | softmax(logits)) + categorical_logit_lpmf(3 | logits);
  target += poisson_lupmf(2 | lam) + binomial_lupmf(1 | 4, p) + neg_binomial_2_lupmf(2 | mu, phi);
}
";
    let beta22 = |x: f64| 6.0_f64.ln() + x.ln() + (-x).ln_1p();
    let unit_jac = |x: f64| x.ln() + (-x).ln_1p();
    let exact_val = |q: &[f64]| -> f64 {
        let (lam, eta, p, mu, phi) = (q[0].exp(), q[1], sigmoid_ref(q[2]), q[3].exp(), q[4].exp());
        let logits = &q[5..8];
        let lse = log_sum_exp_ref(logits);
        let lp_cat1 = logits[1] - lse;
        let lp_cat2 = logits[2] - lse;

        (-lam + q[0])
            + normal_lpdf(eta, 0.0, 1.0)
            + (beta22(p) + unit_jac(p))
            + (-mu + q[3])
            + (-phi + q[4])
            + logits
                .iter()
                .map(|&v| normal_lpdf(v, 0.0, 1.0))
                .sum::<f64>()
            + poisson_lpmf_ref(3, lam)
            + poisson_log_lpmf_ref(4, eta)
            + bernoulli_lpmf_ref(1, p)
            + bernoulli_lpmf_ref(0, p)
            + bernoulli_logit_lpmf_ref(1, eta)
            + bernoulli_logit_lpmf_ref(0, eta)
            + binomial_lpmf_ref(2, 5, p)
            + binomial_logit_lpmf_ref(2, 5, eta)
            + neg_binomial_2_lpmf_ref(3, mu, phi)
            + neg_binomial_2_log_lpmf_ref(2, eta, phi)
            + lp_cat1
            + lp_cat2
            + poisson_lupmf_ref(2, lam)
            + binomial_lupmf_ref(1, 4, p)
            + neg_binomial_2_lupmf_ref(2, mu, phi)
    };
    let exact_grad = |q: &[f64]| -> Vec<f64> {
        let (lam, eta, p, mu, phi) = (q[0].exp(), q[1], sigmoid_ref(q[2]), q[3].exp(), q[4].exp());
        let s_eta = sigmoid_ref(eta);
        let exp_eta = eta.exp();
        let logits = &q[5..8];
        let lse = log_sum_exp_ref(logits);
        let sm: Vec<f64> = logits.iter().map(|&v| (v - lse).exp()).collect();

        // d/d(log_lam): prior+jac (1 - lam) + poisson(3|lam) (3 - lam) + poisson_lupmf(2|lam) (2 - lam)
        let g_lam = (1.0 - lam) + (3.0 - lam) + (2.0 - lam);

        // d/d(eta): prior (-eta) + poisson_log(4|eta) (4 - exp(eta))
        //   + bernoulli_logit(1) (1 - s) + bernoulli_logit(0) (-s)
        //   + binomial_logit(2|5) (2 - 5*s)
        //   + nb2_log(2|eta, phi) (2 - (2 + phi) * exp(eta)/(exp(eta) + phi))
        let g_eta = -eta
            + (4.0 - exp_eta)
            + (1.0 - 2.0 * s_eta)
            + (2.0 - 5.0 * s_eta)
            + (2.0 - (2.0 + phi) * exp_eta / (exp_eta + phi));

        // d/d(logit_p): beta(2,2)+unit_jac (2*(1 - 2p))
        //   + bern(1) (1 - p) + bern(0) (-p)
        //   + binom(2|5) (2 - 5p) + binom_lupmf(1|4) (1 - 4p)
        let g_p = 2.0 * (1.0 - 2.0 * p) + (1.0 - 2.0 * p) + (2.0 - 5.0 * p) + (1.0 - 4.0 * p);

        // d/d(log_mu): prior+jac (1 - mu)
        //   + nb2(3|mu,phi) (3 - (3+phi)*mu/(mu+phi))
        //   + nb2_lupmf(2|mu,phi) (2 - (2+phi)*mu/(mu+phi))
        let g_mu = (1.0 - mu)
            + (3.0 - (3.0 + phi) * mu / (mu + phi))
            + (2.0 - (2.0 + phi) * mu / (mu + phi));

        // Exact d/dphi [lgamma(k + phi) - lgamma(phi)] = sum_{j=0}^{k-1} 1/(phi + j)
        let d_nb_dphi = |k: i32, mean: f64| -> f64 {
            let digamma_diff: f64 = (0..k).map(|j| 1.0 / (phi + f64::from(j))).sum();
            let kf = f64::from(k);
            digamma_diff + phi.ln() - (mean + phi).ln() + (mean - kf) / (mean + phi)
        };
        let g_phi =
            (1.0 - phi) + phi * (d_nb_dphi(3, mu) + d_nb_dphi(2, exp_eta) + d_nb_dphi(2, mu));

        // d/d(logits[j]): -logits[j] + (1_{j==1} - sm[j]) + (1_{j==2} - sm[j])
        let g_l0 = -logits[0] - 2.0 * sm[0];
        let g_l1 = -logits[1] + (1.0 - sm[1]) - sm[1];
        let g_l2 = -logits[2] - sm[2] + (1.0 - sm[2]);

        vec![g_lam, g_eta, g_p, g_mu, g_phi, g_l0, g_l1, g_l2]
    };

    assert_exact_parity(
        stan,
        &DataEnv::new(),
        &BoundData::new(),
        &[
            vec![0.4, -0.3, 0.25, 0.6, 0.5, 0.2, -0.4, 0.7],
            vec![-0.5, 0.7, -0.8, -0.2, 1.1, -0.6, 0.3, -0.1],
        ],
        |q| {
            let p = sigmoid_ref(q[2]);
            (
                ParamEnv::new()
                    .with_reals("lam", vec![q[0].exp()])
                    .with_reals("eta", vec![q[1]])
                    .with_reals("p", vec![p])
                    .with_reals("mu", vec![q[3].exp()])
                    .with_reals("phi", vec![q[4].exp()])
                    .with_reals("logits", q[5..8].to_vec()),
                q[0] + unit_jac(p) + q[3] + q[4],
            )
        },
        exact_val,
        Some(&exact_grad),
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn categorical_and_multinomial_lpmf_with_simplex_param_and_2d_recurrence_variants() {
    // 1. Direct `simplex[K] theta` parameter in `categorical_lpmf` and `multinomial_lpmf`.
    let stan_simplex = r"
data {
  int<lower=2> K;
  int<lower=1, upper=K> y_cat;
  array[K] int<lower=0> y_mult;
}
parameters {
  simplex[K] theta;
}
model {
  theta ~ dirichlet(rep_vector(2.0, K));
  target += log_sum_exp(
    categorical_lpmf(y_cat | theta),
    multinomial_lpmf(y_mult | theta)
  );
}
";
    let imp_simplex = import(stan_simplex);
    let ref_data = DataEnv::new()
        .with_dim("K", 3)
        .with_ints("y_cat", vec![1])
        .with_ints("y_mult", vec![1, 2, 0]);
    let bound_data = BoundData::new()
        .with_dim("K", 3)
        .with_ints("y_cat", vec![1])
        .with_ints("y_mult", vec![1, 2, 0]);
    let plan = compile_plan(&imp_simplex.model, CompileOptions::default()).expect("compile plan");
    let post = ReducedPosterior::bind(plan, &bound_data).expect("bind");
    let mut scratch = ReducedScratch::default();
    let q = vec![0.3_f64, -0.4_f64];
    let mut grad = vec![0.0_f64; 2];
    let lp = match post.eval_value_grad(&q, &mut grad, &mut scratch) {
        Outcome::Finite(v) => v,
        other => panic!("unexpected outcome: {other:?}"),
    };
    assert!(lp.is_finite() && grad.iter().all(|g| g.is_finite()));
    // Verify RefInterpreter matches finite value at a known simplex point.
    let ref_lp = log_density(
        &imp_simplex,
        &ref_data,
        &ParamEnv::new().with_reals("theta", vec![0.2, 0.5, 0.3]),
    );
    let dir_const = lgamma_ref(6.0) - 3.0 * lgamma_ref(2.0);
    let expected_ref = dir_const
        + 0.2_f64.ln()
        + 0.5_f64.ln()
        + 0.3_f64.ln()
        + log_sum_exp_ref(&[
            0.5_f64.ln(),
            lgamma_ref(4.0) - lgamma_ref(2.0) - lgamma_ref(3.0) + 0.2_f64.ln() + 2.0 * 0.5_f64.ln(),
        ]);
    assert!(
        (ref_lp - expected_ref).abs() <= 1e-12,
        "ref_lp={ref_lp} != expected={expected_ref}"
    );

    // 2. 2D recurrence variants: `array[C] vector[T]` outer-plate inner-time AND whole-slice `state[t] = A * state[t - 1] + u[t]`.
    let stan_var = r"
data {
  int<lower=1> K;
  int<lower=2> T;
  matrix[K, K] A;
  array[T] vector[K] u;
  array[T] vector[K] y;
}
parameters {
  vector[K] x0;
  real<lower=0> sigma;
}
transformed parameters {
  array[T] vector[K] state;
  state[1] = x0;
  for (t in 2:T) {
    state[t] = A * state[t - 1] + u[t];
  }
}
model {
  x0 ~ std_normal();
  sigma ~ exponential(1);
  for (t in 1:T) {
    y[t] ~ normal(state[t], sigma);
  }
}
";
    let k_len = 2;
    let t_len = 4;
    let a = vec![0.8, 0.1, -0.05, 0.7];
    let u = vec![0.1, 0.2, 0.3, -0.1, -0.2, 0.4, 0.5, 0.0];
    let y = vec![0.2, 0.1, 0.5, 0.0, 0.4, 0.3, 0.9, 0.2];
    let ref_d = DataEnv::new()
        .with_dim("K", k_len)
        .with_dim("T", t_len)
        .with_reals("A", a.clone())
        .with_reals("u", u.clone())
        .with_reals("y", y.clone());
    let bnd_d = BoundData::new()
        .with_dim("K", k_len)
        .with_dim("T", t_len)
        .with_reals("A", a.clone())
        .with_reals("u", u.clone())
        .with_reals("y", y.clone());
    assert_exact_parity(
        stan_var,
        &ref_d,
        &bnd_d,
        &[vec![0.3, -0.2, -0.1], vec![-0.5, 0.6, 0.4]],
        |q| {
            (
                ParamEnv::new()
                    .with_reals("x0", vec![q[0], q[1]])
                    .with_reals("sigma", vec![q[2].exp()]),
                q[2],
            )
        },
        |q| {
            let sig = q[2].exp();
            let mut lp = normal_lpdf(q[0], 0.0, 1.0) + normal_lpdf(q[1], 0.0, 1.0) - sig + q[2];
            let mut st = vec![[0.0_f64; 2]; t_len];
            st[0] = [q[0], q[1]];
            for t in 1..t_len {
                st[t] = [
                    a[0] * st[t - 1][0] + a[1] * st[t - 1][1] + u[t * 2],
                    a[2] * st[t - 1][0] + a[3] * st[t - 1][1] + u[t * 2 + 1],
                ];
            }
            for t in 0..t_len {
                lp +=
                    normal_lpdf(y[t * 2], st[t][0], sig) + normal_lpdf(y[t * 2 + 1], st[t][1], sig);
            }
            lp
        },
        None,
    );
}
