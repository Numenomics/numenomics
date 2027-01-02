//! Integration tests for GitHub Issue #423:
//! 1. General data-only index-partitioning loops (`brms` `cens()` survival models, e.g. `Ch11:b11.15` `AustinCats`).
//! 2. General lagged residual recurrences (`brms` `ar(p)`, `ma(q)`, `arma(p, q)`, e.g. `Ch16:b16.6` `Lynx_Hare`).

use crate::common::{import, log_density, refused};
use numenomics_core::special::lgamma;
use numenomics_model::{FaultKind, Outcome};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::ImportedStan;

fn assert_data_guard_rejects(
    imported: &ImportedStan,
    bad_ref: &DataEnv,
    bad_bound: &BoundData,
    params: &ParamEnv,
    q: &[f64],
) {
    let ref_out = RefInterpreter::new(&imported.model).eval_log_density(bad_ref, params);
    assert!(
        matches!(
            ref_out,
            Outcome::Fault {
                kind: FaultKind::DomainError,
                ..
            } | Outcome::OutsideSupport
        ),
        "expected DomainError or OutsideSupport in RefInterpreter, got {ref_out:?}\n{}",
        imported.num_source
    );
    let plan = compile_plan(&imported.model, CompileOptions::default()).expect("compile_plan");
    if let Ok(post) = ReducedPosterior::bind(plan, bad_bound) {
        let mut scratch = ReducedScratch::default();
        let comp_out = post.eval_value(q, &mut scratch);
        assert!(
            !matches!(comp_out, Outcome::Finite(_)),
            "expected non-finite rejection in CompiledDensity, got {comp_out:?}\n{}",
            imported.num_source
        );
    }
}

fn normal_lpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y - mu) / sigma;
    -0.5 * (2.0 * std::f64::consts::PI).ln() - sigma.ln() - 0.5 * z * z
}

fn exponential_lpdf(y: f64, rate: f64) -> f64 {
    rate.ln() - rate * y
}

fn exponential_lccdf(y: f64, rate: f64) -> f64 {
    -rate * y
}

fn exponential_lcdf(y: f64, rate: f64) -> f64 {
    (-(-rate * y).exp()).ln_1p()
}

fn lognormal_lpdf(y: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y.ln() - mu) / sigma;
    -y.ln() - sigma.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * z * z
}

fn lognormal_lccdf(y: f64, mu: f64, sigma: f64) -> f64 {
    numenomics_core::special::normal_lccdf((y.ln() - mu) / sigma)
}

fn lognormal_lcdf(y: f64, mu: f64, sigma: f64) -> f64 {
    numenomics_core::special::normal_lcdf((y.ln() - mu) / sigma)
}

fn student_t_lpdf(y: f64, nu: f64, mu: f64, sigma: f64) -> f64 {
    let z = (y - mu) / sigma;
    lgamma(f64::midpoint(nu, 1.0))
        - lgamma(0.5 * nu)
        - 0.5 * (nu * std::f64::consts::PI).ln()
        - sigma.ln()
        - f64::midpoint(nu, 1.0) * (z * z / nu).ln_1p()
}

/// Checks exact log-density parity (`<= 1e-12`) between `RefInterpreter`, `CompiledDensity`,
/// and an analytical Stan log-density (including Jacobian for unconstrained coordinates), plus
/// exact reverse-mode AD vs central finite differences on every unconstrained coordinate.
#[track_caller]
fn assert_exact_stan_and_grad_parity(
    imported: &ImportedStan,
    ref_data: &DataEnv,
    bound_data: &BoundData,
    points: &[(Vec<f64>, ParamEnv, f64, f64)],
) {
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

    for (q, ref_params, expected_constrained_lp, log_jac) in points {
        let ref_lp = log_density(imported, ref_data, ref_params);
        let scale_ref = 1.0 + expected_constrained_lp.abs();
        assert!(
            (ref_lp - expected_constrained_lp).abs() <= 1e-12 * scale_ref,
            "RefInterpreter ({ref_lp}) != Stan ({expected_constrained_lp}), diff={}\n{}",
            (ref_lp - expected_constrained_lp).abs(),
            imported.num_source
        );

        let mut grad = vec![0.0_f64; q.len()];
        let compiled_lp = match post.eval_value_grad(q, &mut grad, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!(
                "CompiledDensity eval_value_grad failed: {other:?}\n{}",
                imported.num_source
            ),
        };
        let expected_unconstrained_lp = expected_constrained_lp + log_jac;
        let scale_comp = 1.0 + expected_unconstrained_lp.abs();
        assert!(
            (compiled_lp - expected_unconstrained_lp).abs() <= 1e-12 * scale_comp,
            "CompiledDensity ({compiled_lp}) != Stan+jac ({expected_unconstrained_lp}), diff={}\n{}",
            (compiled_lp - expected_unconstrained_lp).abs(),
            imported.num_source
        );

        for j in 0..q.len() {
            let mut qp = q.clone();
            let mut qm = q.clone();
            qp[j] += h;
            qm[j] -= h;
            let lp_p = match post.eval_value(&qp, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("CompiledDensity +h eval failed: {other:?}"),
            };
            let lp_m = match post.eval_value(&qm, &mut scratch) {
                Outcome::Finite(v) => v,
                other => panic!("CompiledDensity -h eval failed: {other:?}"),
            };
            let fd = (lp_p - lp_m) / (2.0 * h);
            let scale = 1.0 + fd.abs();
            assert!(
                (grad[j] - fd).abs() < 1e-5 * scale,
                "AD grad[{j}]={} != FD {}\n{}",
                grad[j],
                fd,
                imported.num_source
            );
        }
    }
}

// ============================================================================
// Part 1: `brms` `cens()` Data-Only Index-Partitioning Loops
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn brms_ch11_b11_15_austincats_cens_exponential_exact_parity() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int<lower=-1,upper=2> cens;
  int<lower=1> K;
  matrix[N, K] X;
  int prior_only;
}
transformed data {
  int Nevent = 0;
  int Nrcens = 0;
  int Nlcens = 0;
  array[N] int Jevent;
  array[N] int Jrcens;
  array[N] int Jlcens;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    } else if (cens[n] == 1) {
      Nrcens += 1;
      Jrcens[Nrcens] = n;
    } else if (cens[n] == -1) {
      Nlcens += 1;
      Jlcens[Nlcens] = n;
    }
  }
}
parameters {
  vector[K] b;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(b | 0, 1.5);
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += X * b;
    mu = exp(mu);
    target += exponential_lpdf(Y[Jevent[1:Nevent]] | inv(mu[Jevent[1:Nevent]]));
    target += exponential_lccdf(Y[Jrcens[1:Nrcens]] | inv(mu[Jrcens[1:Nrcens]]));
    target += exponential_lcdf(Y[Jlcens[1:Nlcens]] | inv(mu[Jlcens[1:Nlcens]]));
  }
  target += lprior;
}
";
    let imported = import(stan);
    assert!(
        imported.num_source.contains("| mi(") && imported.num_source.contains("| cens("),
        "expected mi() + cens() modifiers in emitted .num:\n{}",
        imported.num_source
    );

    let y = vec![1.2, 3.5, 0.7, 2.1, 4.0, 0.4];
    let x_mat = vec![
        1.0, 0.0, // row 0
        1.0, 1.0, // row 1
        1.0, 0.0, // row 2
        1.0, 1.0, // row 3
        1.0, 0.0, // row 4
        1.0, 1.0, // row 5
    ];
    let k = 2usize;

    let stan_eval = |b: &[f64], y_vals: &[f64], cens: &[i64], prior_only: i64| -> f64 {
        let mut lp = normal_lpdf(b[0], 0.0, 1.5) + normal_lpdf(b[1], 0.0, 1.5);
        if prior_only == 0 {
            for i in 0..y_vals.len() {
                let mu = (x_mat[i * k] * b[0] + x_mat[i * k + 1] * b[1]).exp();
                let rate = 1.0 / mu;
                match cens[i] {
                    0 => lp += exponential_lpdf(y_vals[i], rate),
                    1 => lp += exponential_lccdf(y_vals[i], rate),
                    -1 => lp += exponential_lcdf(y_vals[i], rate),
                    _ => {}
                }
            }
        }
        lp
    };

    // Case A: mixed uncensored (0), right-censored (1), and left-censored (-1).
    let cens_mixed = vec![0_i64, 1, -1, 0, 1, -1];
    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens_mixed.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens_mixed.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let pts: Vec<_> = [vec![0.3, -0.4], vec![-0.7, 0.9], vec![1.1, 0.2]]
        .into_iter()
        .map(|b| {
            let expected = stan_eval(&b, &y, &cens_mixed, 0);
            let params = ParamEnv::new().with_reals("b", b.clone());
            (b, params, expected, 0.0)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data, &bound_data, &pts);

    // Case B: empty left-censored slice (`Nlcens == 0`, only `cens in {0, 1}`).
    let cens_no_left = vec![0_i64, 1, 0, 1, 0, 1];
    let ref_no_left = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens_no_left.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let bound_no_left = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens_no_left.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let pts_no_left: Vec<_> = [vec![0.2, 0.5], vec![-0.4, -0.3]]
        .into_iter()
        .map(|b| {
            let expected = stan_eval(&b, &y, &cens_no_left, 0);
            let params = ParamEnv::new().with_reals("b", b.clone());
            (b, params, expected, 0.0)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_no_left, &bound_no_left, &pts_no_left);

    // Case C: masked-off row has out-of-support `Y[i] = -5.0` (e.g. `cens[i] == 2` skipped by all 3 branches);
    // `| mi(...)` must skip evaluating `Y[i]` completely with zero `NaN` or `OutsideSupport`.
    let mut y_masked_oob = y.clone();
    y_masked_oob[2] = -5.0;
    let cens_skip = vec![0_i64, 1, 2, 0, 1, -1];
    let ref_skip = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y_masked_oob.clone())
        .with_ints("cens", cens_skip.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let bound_skip = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y_masked_oob.clone())
        .with_ints("cens", cens_skip.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![0]);
    let pts_skip: Vec<_> = [vec![0.1, -0.2], vec![-0.6, 0.4]]
        .into_iter()
        .map(|b| {
            let expected = stan_eval(&b, &y_masked_oob, &cens_skip, 0);
            let params = ParamEnv::new().with_reals("b", b.clone());
            (b, params, expected, 0.0)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_skip, &bound_skip, &pts_skip);

    // Case D: `prior_only == 1` skips all three observation factors cleanly.
    let ref_prior = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens_mixed.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![1]);
    let bound_prior = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y)
        .with_ints("cens", cens_mixed.clone())
        .with_reals("X", x_mat.clone())
        .with_ints("prior_only", vec![1]);
    let pts_prior: Vec<_> = [vec![0.5, -0.8], vec![-1.2, 0.3]]
        .into_iter()
        .map(|b| {
            let expected = stan_eval(&b, &[], &cens_mixed, 1);
            let params = ParamEnv::new().with_reals("b", b.clone());
            (b, params, expected, 0.0)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_prior, &bound_prior, &pts_prior);
}

#[test]
fn general_data_partition_arbitrary_names_lognormal_and_else_branch_parity() {
    // Uses completely custom variable names (no `Jevent`/`Nevent`/`cens`), `lognormal` with
    // broadcast scalar `sigma`, `n_evt = n_evt + 1` increment syntax, and a trailing `else` branch.
    let stan = r"
data {
  int<lower=1> M;
  vector[M] dur;
  vector[M] z;
  array[M] int status;
}
transformed data {
  int n_obs = 0;
  int n_hi = 0;
  int n_lo = 0;
  array[M] int idx_obs;
  array[M] int idx_hi;
  array[M] int idx_lo;
  for (r in 1:M) {
    if (status[r] == 10) {
      n_obs = n_obs + 1;
      idx_obs[n_obs] = r;
    } else if (status[r] > 10) {
      n_hi += 1;
      idx_hi[n_hi] = r;
    } else {
      n_lo += 1;
      idx_lo[n_lo] = r;
    }
  }
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  vector[M] eta = alpha + beta * z;
  target += normal_lpdf(alpha | 0, 2);
  target += normal_lpdf(beta | 0, 1);
  target += exponential_lpdf(sigma | 1);
  target += lognormal_lpdf(dur[idx_obs[1:n_obs]] | eta[idx_obs[1:n_obs]], sigma);
  target += lognormal_lccdf(dur[idx_hi[1:n_hi]] | eta[idx_hi[1:n_hi]], sigma);
  target += lognormal_lcdf(dur[idx_lo[1:n_lo]] | eta[idx_lo[1:n_lo]], sigma);
}
";
    let imported = import(stan);
    let dur = vec![1.5, 2.8, 0.6, 3.2, 0.9];
    let z = vec![-1.0, 0.5, 0.0, 1.2, -0.4];
    let status = vec![10_i64, 20, 3, 10, 15];

    let ref_data = DataEnv::new()
        .with_dim("M", dur.len())
        .with_reals("dur", dur.clone())
        .with_reals("z", z.clone())
        .with_ints("status", status.clone());
    let bound_data = BoundData::new()
        .with_dim("M", dur.len())
        .with_reals("dur", dur.clone())
        .with_reals("z", z.clone())
        .with_ints("status", status.clone());

    let points: Vec<_> = [(0.2_f64, -0.3_f64, -0.2_f64), (-0.5, 0.6, 0.3)]
        .into_iter()
        .map(|(alpha, beta, log_sigma)| {
            let sigma = log_sigma.exp();
            let mut lp = normal_lpdf(alpha, 0.0, 2.0)
                + normal_lpdf(beta, 0.0, 1.0)
                + exponential_lpdf(sigma, 1.0);
            for i in 0..dur.len() {
                let eta = alpha + beta * z[i];
                match status[i].cmp(&10) {
                    std::cmp::Ordering::Equal => lp += lognormal_lpdf(dur[i], eta, sigma),
                    std::cmp::Ordering::Greater => lp += lognormal_lccdf(dur[i], eta, sigma),
                    std::cmp::Ordering::Less => lp += lognormal_lcdf(dur[i], eta, sigma),
                }
            }
            let params = ParamEnv::new()
                .with_real("alpha", alpha)
                .with_real("beta", beta)
                .with_real("sigma", sigma);
            // Positive bijector Jacobian for `sigma = exp(log_sigma)` is `+log_sigma`.
            (vec![alpha, beta, log_sigma], params, lp, log_sigma)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data, &bound_data, &points);
}

#[test]
#[allow(clippy::too_many_lines)]
fn brms_cens_fail_closed_negative_controls() {
    // 1. Unsupported `cens == 2` interval-censoring via `for (n in 1:Nicens) target += log_diff_exp(...)`.
    let interval_cens_loop = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector[N] Y2;
  array[N] int<lower=-1,upper=2> cens;
}
transformed data {
  int Nevent = 0;
  int Nicens = 0;
  array[N] int Jevent;
  array[N] int Jicens;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    } else if (cens[n] == 2) {
      Nicens += 1;
      Jicens[Nicens] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nevent]] | inv(mu[Jevent[1:Nevent]]));
  for (n in 1:Nicens) {
    target += log_diff_exp(
      exponential_lcdf(Y2[Jicens[n]] | inv(mu[Jicens[n]])),
      exponential_lcdf(Y[Jicens[n]] | inv(mu[Jicens[n]]))
    );
  }
}
";
    refused(interval_cens_loop);

    // 2. Unsupported `cens == 2` interval-censoring via vectorized `log_diff_exp(lcdf(Y2[Jicens[1:Nicens]]), ...)`.
    let interval_cens_vec = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector[N] Y2;
  array[N] int<lower=-1,upper=2> cens;
}
transformed data {
  int Nicens = 0;
  array[N] int Jicens;
  for (n in 1:N) {
    if (cens[n] == 2) {
      Nicens += 1;
      Jicens[Nicens] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += log_diff_exp(
    exponential_lcdf(Y2[Jicens[1:Nicens]] | inv(mu[Jicens[1:Nicens]])),
    exponential_lcdf(Y[Jicens[1:Nicens]] | inv(mu[Jicens[1:Nicens]]))
  );
}
";
    refused(interval_cens_vec);

    // 3. Mismatched slice indexing `Y[Jevent[1:Nevent]] | inv(mu[Jrcens[1:Nrcens]])`.
    let mismatched_slices = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  int Nrcens = 0;
  array[N] int Jevent;
  array[N] int Jrcens;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    } else if (cens[n] == 1) {
      Nrcens += 1;
      Jrcens[Nrcens] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nevent]] | inv(mu[Jrcens[1:Nrcens]]));
}
";
    let (construct, _, _) = refused(mismatched_slices);
    assert!(
        construct.contains("partition"),
        "expected partition mismatch refusal, got: {construct}"
    );

    // 4. Unpartitioned vector argument paired with partitioned outcome `Y[Jevent[1:Nevent]] | inv(mu)`.
    let unpartitioned_arg = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  array[N] int Jevent;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nevent]] | inv(mu));
}
";
    refused(unpartitioned_arg);

    // 5. Parameter-dependent partition predicate inside `model {}`.
    let param_predicate = r"
data {
  int<lower=1> N;
  vector[N] Y;
}
parameters { real thresh; }
model {
  int Nevent = 0;
  array[N] int Jevent;
  for (n in 1:N) {
    if (Y[n] > thresh) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
  }
  thresh ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nevent]] | 1.0);
}
";
    refused(param_predicate);

    // 6. Partition counter used as a parameter dimension (`vector[Nevent] theta;`).
    let counter_as_dim = r"
data {
  int<lower=1> N;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  array[N] int Jevent;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
  }
}
parameters { vector[Nevent] theta; }
model { theta ~ normal(0, 1); }
";
    refused(counter_as_dim);

    // 7. Mismatched array & counter `Jevent[1:Nrcens]`.
    let mismatched_counter = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  int Nrcens = 0;
  array[N] int Jevent;
  array[N] int Jrcens;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    } else if (cens[n] == 1) {
      Nrcens += 1;
      Jrcens[Nrcens] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nrcens]] | inv(mu[Jevent[1:Nrcens]]));
}
";
    refused(mismatched_counter);

    // 8. Partition slice on a parameter prior (`b[Jevent[1:Nevent]] ~ normal(0, 1)`) must fail closed.
    let param_partition_prior = r"
data {
  int<lower=1> N;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  array[N] int Jevent;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
  }
}
parameters { vector[N] b; }
model {
  b[Jevent[1:Nevent]] ~ normal(0, 1);
}
";
    refused(param_partition_prior);

    // 9. Duplicate `(counter, array)` across two separate top-level `if` statements (which could
    //    both fire for the same `n` and duplicate indices in Stan) must fail closed.
    let duplicate_separate_ifs = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int cens;
}
transformed data {
  int Nevent = 0;
  array[N] int Jevent;
  for (n in 1:N) {
    if (cens[n] >= 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
    if (cens[n] <= 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    }
  }
}
parameters { real a; }
model {
  vector[N] mu = exp(rep_vector(a, N));
  a ~ normal(0, 1);
  target += exponential_lpdf(Y[Jevent[1:Nevent]] | inv(mu[Jevent[1:Nevent]]));
}
";
    refused(duplicate_separate_ifs);
}

#[test]
fn data_partition_row_matrix_mul_and_weibull_cens_exact_parity() {
    // Verifies `X[Jevent[1:Nevent], ] * b` matrix-row partitioning and `weibull` family (`_lpdf`/`_lccdf`/`_lcdf`).
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  array[N] int cens;
  int<lower=1> K;
  matrix[N, K] X;
}
transformed data {
  int Nevent = 0;
  int Nrcens = 0;
  int Nlcens = 0;
  array[N] int Jevent;
  array[N] int Jrcens;
  array[N] int Jlcens;
  for (n in 1:N) {
    if (cens[n] == 0) {
      Nevent += 1;
      Jevent[Nevent] = n;
    } else if (cens[n] == 1) {
      Nrcens += 1;
      Jrcens[Nrcens] = n;
    } else if (cens[n] == -1) {
      Nlcens += 1;
      Jlcens[Nlcens] = n;
    }
  }
}
parameters {
  vector[K] b;
  real<lower=0> shape;
}
model {
  b ~ normal(0, 1.5);
  shape ~ exponential(1);
  target += weibull_lpdf(Y[Jevent[1:Nevent]] | shape, exp(X[Jevent[1:Nevent], ] * b));
  target += weibull_lccdf(Y[Jrcens[1:Nrcens]] | shape, exp(X[Jrcens[1:Nrcens], ] * b));
  target += weibull_lcdf(Y[Jlcens[1:Nlcens]] | shape, exp(X[Jlcens[1:Nlcens], ] * b));
}
";
    let imported = import(stan);
    let y = vec![1.1, 2.4, 0.6, 1.9, 3.0];
    let cens = vec![0_i64, 1, -1, 0, 1];
    let x = vec![1.0, -0.5, 1.0, 0.3, 1.0, 0.8, 1.0, -0.2, 1.0, 0.5];
    let k = 2usize;

    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens.clone())
        .with_reals("X", x.clone());
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("K", k)
        .with_reals("Y", y.clone())
        .with_ints("cens", cens.clone())
        .with_reals("X", x.clone());

    let points: Vec<_> = [(vec![0.2, -0.3], 0.4_f64), (vec![-0.4, 0.5], -0.2_f64)]
        .into_iter()
        .map(|(b, log_shape)| {
            let shape = log_shape.exp();
            let mut lp = normal_lpdf(b[0], 0.0, 1.5)
                + normal_lpdf(b[1], 0.0, 1.5)
                + exponential_lpdf(shape, 1.0);
            for i in 0..y.len() {
                let scale = (x[i * k] * b[0] + x[i * k + 1] * b[1]).exp();
                let ratio = y[i] / scale;
                let r_pow = ratio.powf(shape);
                match cens[i] {
                    0 => lp += shape.ln() - shape * scale.ln() + (shape - 1.0) * y[i].ln() - r_pow,
                    1 => lp += -r_pow,
                    -1 => lp += (-(-r_pow).exp()).ln_1p(),
                    _ => {}
                }
            }
            let params = ParamEnv::new()
                .with_reals("b", b.clone())
                .with_real("shape", shape);
            (vec![b[0], b[1], log_shape], params, lp, log_shape)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data, &bound_data, &points);
}

// ============================================================================
// Part 2: `brms` `ar(p)` / `ma(q)` / `arma(p, q)` Lagged Residual Recurrences
// ============================================================================

/// Exact direct Stan execution of the canonical `brms` AR / MA / ARMA loop.
fn eval_stan_brms_arma_loop(
    y: &[f64],
    mu_base: &[f64],
    j_lag: &[i64],
    ar: &[f64],
    ma: &[f64],
    sigma: f64,
) -> f64 {
    let n = y.len();
    let max_lag = ar.len().max(ma.len());
    let mut err_mat = vec![vec![0.0_f64; max_lag]; n];
    let mut err = vec![0.0_f64; n];
    let mut mu = mu_base.to_vec();
    for t in 0..n {
        if !ma.is_empty() {
            let mut s = 0.0;
            for j in 0..ma.len() {
                s += err_mat[t][j] * ma[j];
            }
            mu[t] += s;
        }
        err[t] = y[t] - mu[t];
        let jl = usize::try_from(j_lag[t]).expect("j_lag >= 0");
        for i in 1..=jl {
            err_mat[t + 1][i - 1] = err[t + 1 - i];
        }
        if !ar.is_empty() {
            let mut s = 0.0;
            for j in 0..ar.len() {
                s += err_mat[t][j] * ar[j];
            }
            mu[t] += s;
        }
    }
    let mut lp = 0.0;
    for t in 0..n {
        lp += normal_lpdf(y[t], mu[t], sigma);
    }
    lp
}

#[test]
#[allow(clippy::too_many_lines)]
fn brms_ch16_b16_6_lynx_hare_ar1_exact_parity() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=0> Kar;
  int<lower=0> Kma;
  array[N] int<lower=0> J_lag;
  int prior_only;
}
transformed data {
  int max_lag = max(Kar, Kma);
}
parameters {
  real Intercept;
  vector[Kar] ar;
  real<lower=0> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += normal_lpdf(ar | 0, 1);
  lprior += exponential_lpdf(sigma | 1);
}
model {
  if (!prior_only) {
    matrix[N, max_lag] Err = rep_matrix(0, N, max_lag);
    vector[N] err;
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept;
    for (n in 1:N) {
      err[n] = Y[n] - mu[n];
      for (i in 1:J_lag[n]) {
        Err[n + 1, i] = err[n + 1 - i];
      }
      mu[n] += Err[n, 1:Kar] * ar;
    }
    target += normal_lpdf(Y | mu, sigma);
  }
  target += lprior;
}
";
    let imported = import(stan);
    // Pure `ar(p)` elides `max_lag` from the `.num` header cleanly so callers only bind `N`, `Kar`, `Kma`.
    assert!(
        !imported.num_source.contains("max_lag"),
        "expected pure ar(p) to avoid synthetic max_lag dim:\n{}",
        imported.num_source
    );

    let y = vec![1.2, 1.8, 0.9, -0.4, 0.3, 1.1, 0.5];
    let j_lag = vec![1_i64, 1, 1, 1, 1, 1, 0];
    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("Kar", 1)
        .with_reals("Y", y.clone())
        .with_ints("Kma", vec![0])
        .with_ints("J_lag", j_lag.clone())
        .with_ints("prior_only", vec![0]);
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("Kar", 1)
        .with_reals("Y", y.clone())
        .with_ints("Kma", vec![0])
        .with_ints("J_lag", j_lag.clone())
        .with_ints("prior_only", vec![0]);

    let points: Vec<_> = [(0.4_f64, 0.65_f64, -0.3_f64), (-0.2, -0.4, 0.2)]
        .into_iter()
        .map(|(intercept, ar0, log_sigma)| {
            let sigma = log_sigma.exp();
            let mu_base = vec![intercept; y.len()];
            let lp = student_t_lpdf(intercept, 3.0, 0.0, 2.5)
                + normal_lpdf(ar0, 0.0, 1.0)
                + exponential_lpdf(sigma, 1.0)
                + eval_stan_brms_arma_loop(&y, &mu_base, &j_lag, &[ar0], &[], sigma);
            let params = ParamEnv::new()
                .with_real("Intercept", intercept)
                .with_reals("ar", vec![ar0])
                .with_real("sigma", sigma);
            (vec![intercept, ar0, log_sigma], params, lp, log_sigma)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data, &bound_data, &points);

    // Runtime `J_lag` bounds / Markov guards must reject invalid `J_lag` as `Outcome::OutsideSupport`.
    let bad_j_lags = [
        vec![1_i64, 1, 1, 1, 1, 1, 1], // J_lag[N] != 0 -> Stan writes Err[N+1, 1] OOB
        vec![2_i64, 1, 1, 1, 1, 1, 0], // J_lag[1] > 1 -> Stan reads err[0] OOB
        vec![1_i64, 2, 1, 1, 1, 1, 0], // J_lag[2] > max_lag (1) -> Stan writes Err[3, 2] OOB
    ];
    let params = ParamEnv::new()
        .with_real("Intercept", 0.4)
        .with_reals("ar", vec![0.5])
        .with_real("sigma", 0.8);
    for bad in bad_j_lags {
        let bad_ref = DataEnv::new()
            .with_dim("N", y.len())
            .with_dim("Kar", 1)
            .with_reals("Y", y.clone())
            .with_ints("Kma", vec![0])
            .with_ints("J_lag", bad.clone())
            .with_ints("prior_only", vec![0]);
        let bad_bound = BoundData::new()
            .with_dim("N", y.len())
            .with_dim("Kar", 1)
            .with_reals("Y", y.clone())
            .with_ints("Kma", vec![0])
            .with_ints("J_lag", bad)
            .with_ints("prior_only", vec![0]);
        assert_data_guard_rejects(
            &imported,
            &bad_ref,
            &bad_bound,
            &params,
            &[0.4, 0.5, 0.8_f64.ln()],
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn brms_ar2_panel_group_resets_and_arbitrary_names_exact_parity() {
    // Tests `ar(2)` with panel/group resets (`J_lag` resets to `0` at group boundaries),
    // covariates `Xc * b`, and custom variable names (no hardcoded `Err`/`err`/`mu`/`ar`/`J_lag`).
    let stan = r"
data {
  int<lower=1> T_obs;
  vector[T_obs] y_obs;
  int<lower=1> P;
  matrix[T_obs, P] X_cov;
  int<lower=0> p_ar;
  int<lower=0> q_ma;
  array[T_obs] int<lower=0> lag_cnt;
}
transformed data {
  int L_max = max(p_ar, q_ma);
}
parameters {
  real b0;
  vector[P] b_cov;
  vector[p_ar] phi;
  real<lower=0> sd_y;
}
model {
  matrix[T_obs, L_max] lag_buf = rep_matrix(0.0, T_obs, L_max);
  vector[T_obs] resid;
  vector[T_obs] eta = rep_vector(0.0, T_obs);
  eta += b0 + X_cov * b_cov;
  for (t in 1:T_obs) {
    resid[t] = y_obs[t] - eta[t];
    for (j in 1:lag_cnt[t]) {
      lag_buf[t + 1, j] = resid[t + 1 - j];
    }
    eta[t] += lag_buf[t, 1:p_ar] * phi;
  }
  b0 ~ normal(0, 2);
  b_cov ~ normal(0, 1);
  phi ~ normal(0, 0.5);
  sd_y ~ exponential(1);
  target += normal_lpdf(y_obs | eta, sd_y);
}
";
    let imported = import(stan);
    // Two panels: group 1 has length 4, group 2 has length 3 (`lag_cnt` resets to 0 at index 3 and 6).
    let y = vec![0.5, 1.3, -0.2, 0.8, -1.1, 0.4, 1.6];
    let x_cov = vec![-1.0, -0.5, 0.0, 0.5, 1.0, -0.2, 0.7];
    let lag_cnt = vec![1_i64, 2, 2, 0, 1, 2, 0];

    let ref_data = DataEnv::new()
        .with_dim("T_obs", y.len())
        .with_dim("P", 1)
        .with_dim("p_ar", 2)
        .with_reals("y_obs", y.clone())
        .with_reals("X_cov", x_cov.clone())
        .with_ints("q_ma", vec![0])
        .with_ints("lag_cnt", lag_cnt.clone());
    let bound_data = BoundData::new()
        .with_dim("T_obs", y.len())
        .with_dim("P", 1)
        .with_dim("p_ar", 2)
        .with_reals("y_obs", y.clone())
        .with_reals("X_cov", x_cov.clone())
        .with_ints("q_ma", vec![0])
        .with_ints("lag_cnt", lag_cnt.clone());

    let points: Vec<_> = [
        (0.2_f64, 0.6_f64, [0.5_f64, -0.25_f64], -0.15_f64),
        (-0.4, -0.3, [-0.2, 0.35], 0.25),
    ]
    .into_iter()
    .map(|(b0, b1, phi, log_sd)| {
        let sd_y = log_sd.exp();
        let mu_base: Vec<f64> = x_cov.iter().map(|&x| b0 + x * b1).collect();
        let lp = normal_lpdf(b0, 0.0, 2.0)
            + normal_lpdf(b1, 0.0, 1.0)
            + normal_lpdf(phi[0], 0.0, 0.5)
            + normal_lpdf(phi[1], 0.0, 0.5)
            + exponential_lpdf(sd_y, 1.0)
            + eval_stan_brms_arma_loop(&y, &mu_base, &lag_cnt, &phi, &[], sd_y);
        let params = ParamEnv::new()
            .with_real("b0", b0)
            .with_reals("b_cov", vec![b1])
            .with_reals("phi", phi.to_vec())
            .with_real("sd_y", sd_y);
        (vec![b0, b1, phi[0], phi[1], log_sd], params, lp, log_sd)
    })
    .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data, &bound_data, &points);

    // Non-Markov `lag_cnt` (`[0, 2, 0, ...]` where `lag_cnt[1] > lag_cnt[0] + 1`) must reject cleanly.
    let non_markov = vec![0_i64, 2, 0, 0, 1, 2, 0];
    let bad_ref = DataEnv::new()
        .with_dim("T_obs", y.len())
        .with_dim("P", 1)
        .with_dim("p_ar", 2)
        .with_reals("y_obs", y.clone())
        .with_reals("X_cov", x_cov.clone())
        .with_ints("q_ma", vec![0])
        .with_ints("lag_cnt", non_markov.clone());
    let bad_bound = BoundData::new()
        .with_dim("T_obs", y.len())
        .with_dim("P", 1)
        .with_dim("p_ar", 2)
        .with_reals("y_obs", y)
        .with_reals("X_cov", x_cov)
        .with_ints("q_ma", vec![0])
        .with_ints("lag_cnt", non_markov);
    let params = ParamEnv::new()
        .with_real("b0", 0.2)
        .with_reals("b_cov", vec![0.6])
        .with_reals("phi", vec![0.5, -0.25])
        .with_real("sd_y", 0.9);
    assert_data_guard_rejects(
        &imported,
        &bad_ref,
        &bad_bound,
        &params,
        &[0.2, 0.6, 0.5, -0.25, 0.9_f64.ln()],
    );
}

#[test]
fn brms_pure_ma1_and_innovation_arma11_exact_parity() {
    // 1. Pure `ma(1)` (`Kar = 0, Kma = 1`): `max_lag` is elided cleanly; recursive pre-residual update.
    let stan_ma1 = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=0> Kar;
  int<lower=0> Kma;
  array[N] int<lower=0> J_lag;
}
transformed data {
  int max_lag = max(Kar, Kma);
}
parameters {
  real Intercept;
  vector[Kma] ma;
  real<lower=0> sigma;
}
model {
  matrix[N, max_lag] Err = rep_matrix(0, N, max_lag);
  vector[N] err;
  vector[N] mu = rep_vector(0.0, N);
  mu += Intercept;
  for (n in 1:N) {
    mu[n] += Err[n, 1:Kma] * ma;
    err[n] = Y[n] - mu[n];
    for (i in 1:J_lag[n]) {
      Err[n + 1, i] = err[n + 1 - i];
    }
  }
  Intercept ~ normal(0, 2);
  ma ~ normal(0, 0.5);
  sigma ~ exponential(1);
  target += normal_lpdf(Y | mu, sigma);
}
";
    let imported_ma = import(stan_ma1);
    assert!(
        !imported_ma.num_source.contains("max_lag"),
        "expected pure ma(q) to avoid synthetic max_lag dim:\n{}",
        imported_ma.num_source
    );
    let y = vec![0.3, -0.8, 1.2, 0.1, -0.4];
    let j_lag = vec![1_i64, 1, 1, 1, 0];
    let ref_data = DataEnv::new()
        .with_dim("N", y.len())
        .with_dim("Kma", 1)
        .with_reals("Y", y.clone())
        .with_ints("Kar", vec![0])
        .with_ints("J_lag", j_lag.clone());
    let bound_data = BoundData::new()
        .with_dim("N", y.len())
        .with_dim("Kma", 1)
        .with_reals("Y", y.clone())
        .with_ints("Kar", vec![0])
        .with_ints("J_lag", j_lag.clone());
    let pts: Vec<_> = [(0.1_f64, 0.5_f64, -0.2_f64), (-0.3, -0.4, 0.3)]
        .into_iter()
        .map(|(intercept, ma0, log_sigma)| {
            let sigma = log_sigma.exp();
            let mu_base = vec![intercept; y.len()];
            let lp = normal_lpdf(intercept, 0.0, 2.0)
                + normal_lpdf(ma0, 0.0, 0.5)
                + exponential_lpdf(sigma, 1.0)
                + eval_stan_brms_arma_loop(&y, &mu_base, &j_lag, &[], &[ma0], sigma);
            let params = ParamEnv::new()
                .with_real("Intercept", intercept)
                .with_reals("ma", vec![ma0])
                .with_real("sigma", sigma);
            (vec![intercept, ma0, log_sigma], params, lp, log_sigma)
        })
        .collect();
    assert_exact_stan_and_grad_parity(&imported_ma, &ref_data, &bound_data, &pts);
}

#[test]
#[allow(clippy::too_many_lines)]
fn brms_arma11_and_asymmetric_arma21_recursive_exact_parity() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=0> Kar;
  int<lower=0> Kma;
  array[N] int<lower=0> J_lag;
  int prior_only;
}
transformed data {
  int max_lag = max(Kar, Kma);
}
parameters {
  real Intercept;
  vector[Kar] ar;
  vector[Kma] ma;
  real<lower=0> sigma;
}
model {
  if (!prior_only) {
    matrix[N, max_lag] Err = rep_matrix(0, N, max_lag);
    vector[N] err;
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept;
    for (n in 1:N) {
      mu[n] += Err[n, 1:Kma] * ma;
      err[n] = Y[n] - mu[n];
      for (i in 1:J_lag[n]) {
        Err[n + 1, i] = err[n + 1 - i];
      }
      mu[n] += Err[n, 1:Kar] * ar;
    }
    target += normal_lpdf(Y | mu, sigma);
  }
  target += normal_lpdf(Intercept | 0, 2);
  target += normal_lpdf(ar | 0, 0.5);
  target += normal_lpdf(ma | 0, 0.5);
  target += exponential_lpdf(sigma | 1);
}
";
    let imported = import(stan);

    // Case 1: `arma(1, 1)` (`Kar = 1, Kma = 1, max_lag = 1`) with a group reset mid-series.
    let y1 = vec![0.4, -0.7, 1.1, 0.2, -0.5, 0.9];
    let j_lag1 = vec![1_i64, 1, 0, 1, 1, 0];
    let ref_data1 = DataEnv::new()
        .with_dim("N", y1.len())
        .with_dim("Kar", 1)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 1)
        .with_reals("Y", y1.clone())
        .with_ints("J_lag", j_lag1.clone())
        .with_ints("prior_only", vec![0]);
    let bound_data1 = BoundData::new()
        .with_dim("N", y1.len())
        .with_dim("Kar", 1)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 1)
        .with_reals("Y", y1.clone())
        .with_ints("J_lag", j_lag1.clone())
        .with_ints("prior_only", vec![0]);
    let pts1: Vec<_> = [
        (0.15_f64, 0.55_f64, -0.35_f64, -0.25_f64),
        (-0.3, -0.2, 0.4, 0.15),
    ]
    .into_iter()
    .map(|(intercept, ar0, ma0, log_sigma)| {
        let sigma = log_sigma.exp();
        let mu_base = vec![intercept; y1.len()];
        let lp = normal_lpdf(intercept, 0.0, 2.0)
            + normal_lpdf(ar0, 0.0, 0.5)
            + normal_lpdf(ma0, 0.0, 0.5)
            + exponential_lpdf(sigma, 1.0)
            + eval_stan_brms_arma_loop(&y1, &mu_base, &j_lag1, &[ar0], &[ma0], sigma);
        let params = ParamEnv::new()
            .with_real("Intercept", intercept)
            .with_reals("ar", vec![ar0])
            .with_reals("ma", vec![ma0])
            .with_real("sigma", sigma);
        (vec![intercept, ar0, ma0, log_sigma], params, lp, log_sigma)
    })
    .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data1, &bound_data1, &pts1);

    // Case 2: asymmetric `arma(2, 1)` (`Kar = 2, Kma = 1, max_lag = 2`) with a group reset.
    let y2 = vec![0.6, -0.3, 1.4, -0.8, 0.2, 0.9, -0.1];
    let j_lag2 = vec![1_i64, 2, 2, 0, 1, 2, 0];
    let ref_data2 = DataEnv::new()
        .with_dim("N", y2.len())
        .with_dim("Kar", 2)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 2)
        .with_reals("Y", y2.clone())
        .with_ints("J_lag", j_lag2.clone())
        .with_ints("prior_only", vec![0]);
    let bound_data2 = BoundData::new()
        .with_dim("N", y2.len())
        .with_dim("Kar", 2)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 2)
        .with_reals("Y", y2.clone())
        .with_ints("J_lag", j_lag2.clone())
        .with_ints("prior_only", vec![0]);
    let pts2: Vec<_> = [
        (0.1_f64, [0.45_f64, -0.2_f64], 0.3_f64, -0.1_f64),
        (-0.25, [-0.15, 0.25], -0.4, 0.2),
    ]
    .into_iter()
    .map(|(intercept, ar, ma0, log_sigma)| {
        let sigma = log_sigma.exp();
        let mu_base = vec![intercept; y2.len()];
        let lp = normal_lpdf(intercept, 0.0, 2.0)
            + normal_lpdf(ar[0], 0.0, 0.5)
            + normal_lpdf(ar[1], 0.0, 0.5)
            + normal_lpdf(ma0, 0.0, 0.5)
            + exponential_lpdf(sigma, 1.0)
            + eval_stan_brms_arma_loop(&y2, &mu_base, &j_lag2, &ar, &[ma0], sigma);
        let params = ParamEnv::new()
            .with_real("Intercept", intercept)
            .with_reals("ar", ar.to_vec())
            .with_reals("ma", vec![ma0])
            .with_real("sigma", sigma);
        (
            vec![intercept, ar[0], ar[1], ma0, log_sigma],
            params,
            lp,
            log_sigma,
        )
    })
    .collect();
    assert_exact_stan_and_grad_parity(&imported, &ref_data2, &bound_data2, &pts2);

    // Mismatched `max_lag` (binding `max_lag = 3` when `max(2, 1) == 2`) must fail closed at runtime.
    let bad_max_lag_ref = DataEnv::new()
        .with_dim("N", y2.len())
        .with_dim("Kar", 2)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 3)
        .with_reals("Y", y2.clone())
        .with_ints("J_lag", j_lag2.clone())
        .with_ints("prior_only", vec![0]);
    let bad_max_lag_bound = BoundData::new()
        .with_dim("N", y2.len())
        .with_dim("Kar", 2)
        .with_dim("Kma", 1)
        .with_dim("max_lag", 3)
        .with_reals("Y", y2)
        .with_ints("J_lag", j_lag2)
        .with_ints("prior_only", vec![0]);
    let params = ParamEnv::new()
        .with_real("Intercept", 0.1)
        .with_reals("ar", vec![0.45, -0.2])
        .with_reals("ma", vec![0.3])
        .with_real("sigma", 0.9);
    assert_data_guard_rejects(
        &imported,
        &bad_max_lag_ref,
        &bad_max_lag_bound,
        &params,
        &[0.1, 0.45, -0.2, 0.3, 0.9_f64.ln()],
    );
}

#[test]
fn brms_lagged_residual_fail_closed_negative_controls() {
    // 1. Non-causal lookahead `Err[n + 1, i] = err[n + 1];`
    let lookahead = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=0> Kar;
  int<lower=0> Kma;
  array[N] int<lower=0> J_lag;
}
transformed data { int max_lag = max(Kar, Kma); }
parameters { real Intercept; vector[Kar] ar; real<lower=0> sigma; }
model {
  matrix[N, max_lag] Err = rep_matrix(0, N, max_lag);
  vector[N] err;
  vector[N] mu = rep_vector(0.0, N);
  mu += Intercept;
  for (n in 1:N) {
    err[n] = Y[n] - mu[n];
    for (i in 1:J_lag[n]) {
      Err[n + 1, i] = err[n + 1];
    }
    mu[n] += Err[n, 1:Kar] * ar;
  }
  Intercept ~ normal(0, 1);
  ar ~ normal(0, 1);
  sigma ~ exponential(1);
  target += normal_lpdf(Y | mu, sigma);
}
";
    let (construct, _, _) = refused(lookahead);
    assert!(
        construct.contains("non-causal") || construct.contains("lag"),
        "expected non-causal lag refusal, got: {construct}"
    );

    // 2. Non-causal forward index `Err[n + 1, i] = err[n + i];`
    let forward_idx = lookahead.replace("err[n + 1];", "err[n + i];");
    refused(&forward_idx);

    // 3. Reading `Err[n + 1, 1:Kar]` instead of `Err[n, 1:Kar]`
    let future_row_read = lookahead
        .replace("err[n + 1];", "err[n + 1 - i];")
        .replace("Err[n, 1:Kar]", "Err[n + 1, 1:Kar]");
    refused(&future_row_read);

    // 4. Non-zero initializer `rep_matrix(1.0, N, max_lag)`
    let nonzero_init = lookahead
        .replace("err[n + 1];", "err[n + 1 - i];")
        .replace("rep_matrix(0, N, max_lag)", "rep_matrix(1.0, N, max_lag)");
    refused(&nonzero_init);

    // 5. Wrong target row `Err[n, i] = err[n + 1 - i];`
    let wrong_target_row = lookahead
        .replace("err[n + 1];", "err[n + 1 - i];")
        .replace("Err[n + 1, i]", "Err[n, i]");
    refused(&wrong_target_row);
}
