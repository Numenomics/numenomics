//! End-to-end tests for GitHub Issue `#421`:
//! 1. General pure user-defined function & density inlining (`beta_binomial2_lpmf`,
//!    `custom_normal_lpdf`, expression calls, `~`, `target +=`, `_lupdf`, `generated quantities`,
//!    and fail-closed negative controls for recursion, side effects, arity/type mismatches, capture).
//! 2. Structurally-verified `brms` `zero_inflated_*` & `hurdle_*` `_lpmf` helpers (`Ch12:b12.3`
//!    and all 16 link/family combinations, plus fail-closed checks on mutated bodies / shadowing).
//! 3. `normal_fcor_hom_lpdf` & `normal_fcor_het_lpdf` (`Ch14:b14.10`) with exact MVN parity.
//! 4. Structurally-verified `gp_exp_quad` (`Ch14:b14.8`, isotropic 1D/2D, custom jitter `1e-9`,
//!    and multi-D ARD `iso = FALSE`) plus fail-closed checks.
//! 5. Structurally-verified `mo(vector scale, int i)` (`Ch12:b12.6`) across `i = 0..=D` plus
//!    fail-closed checks.
//! 6. General `ode_rk45(rhs_fn, ...)` lifting (`Ch16:b16.5a`, `b16.5b`), both direct and inside
//!    pure wrapper functions like `LV(...)` calling `ode_rk45(ode_LV, ...)`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use crate::common::{import, log_density, refused};
use numenomics_core::simd::cholesky_in_place;
use numenomics_core::special::lgamma;
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan_for_data,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::{StanImportError, import_stan};
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn normal_lpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn exponential_lpdf(x: f64, rate: f64) -> f64 {
    rate.ln() - rate * x
}

fn beta_lpdf(x: f64, a: f64, b: f64) -> f64 {
    lgamma(a + b) - lgamma(a) - lgamma(b) + (a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p()
}

fn poisson_lpmf(y: i64, lambda: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let yf = y as f64;
    if y == 0 {
        -lambda
    } else {
        yf * lambda.ln() - lambda - lgamma(yf + 1.0)
    }
}

fn nb2_lpmf(y: i64, mu: f64, phi: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let yf = y as f64;
    let binom = lgamma(yf + phi) - lgamma(phi) - lgamma(yf + 1.0);
    if y == 0 {
        -phi * (mu / phi).ln_1p()
    } else {
        binom - yf * (phi / mu).ln_1p() - phi * (mu / phi).ln_1p()
    }
}

fn beta_binomial_lpmf(k: i64, n: i64, alpha: f64, beta: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (kf, nf) = (k as f64, n as f64);
    let lchoose = lgamma(nf + 1.0) - lgamma(kf + 1.0) - lgamma(nf - kf + 1.0);
    lchoose + lgamma(kf + alpha) + lgamma(nf - kf + beta) - lgamma(nf + alpha + beta)
        + lgamma(alpha + beta)
        - lgamma(alpha)
        - lgamma(beta)
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn mv_normal_chol_lpdf(y: &[f64], mu: &[f64], l_row_major: &[f64]) -> f64 {
    let n = y.len();
    // Solve L * z = y - mu by forward substitution.
    let mut z = vec![0.0_f64; n];
    let mut log_det = 0.0_f64;
    for i in 0..n {
        let mut s = y[i] - mu[i];
        for j in 0..i {
            s -= l_row_major[i * n + j] * z[j];
        }
        let diag = l_row_major[i * n + i];
        z[i] = s / diag;
        log_det += diag.ln();
    }
    let quad: f64 = z.iter().map(|v| v * v).sum();
    #[allow(clippy::cast_precision_loss)]
    let nf = n as f64;
    -0.5 * nf * (2.0 * PI).ln() - log_det - 0.5 * quad
}

fn bind_for_data(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
) -> ReducedPosterior {
    let plan = compile_plan_for_data(&imported.model, CompileOptions::default(), Some(bound_data))
        .unwrap_or_else(|e| panic!("compile_plan_for_data failed: {e}\n{}", imported.num_source));
    ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind failed: {e}\n{}",
            imported.num_source
        )
    })
}

/// Compiles via `compile_plan_for_data`, binds `ReducedPosterior`, verifies exact
/// unconstrained log-density parity to `tol_lp`, AND checks reverse-mode AD gradients
/// against central finite differences on every unconstrained coordinate.
#[track_caller]
fn verify_compiled_for_data_exact_and_fd(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
    q: &[f64],
    expected_unconstrained_logp: impl Fn(&[f64]) -> f64,
    tol_lp: f64,
) {
    let post = bind_for_data(imported, bound_data);
    assert_eq!(
        post.layout().total_dim,
        q.len(),
        "unconstrained dim mismatch; layout={:?}\n{}",
        post.layout(),
        imported.num_source
    );
    let mut scratch = ReducedScratch::default();
    let mut grad = vec![0.0_f64; q.len()];
    let compiled_lp = match post.eval_value_grad(q, &mut grad, &mut scratch) {
        Outcome::Finite(v) => v,
        other => panic!(
            "CompiledDensity eval_value_grad failed: {other:?}\n{}",
            imported.num_source
        ),
    };
    let expected = expected_unconstrained_logp(q);
    assert!(
        (compiled_lp - expected).abs() <= tol_lp * (1.0 + expected.abs()),
        "CompiledDensity logp ({compiled_lp:.15}) != exact Stan ({expected:.15}), diff={:e}\n{}",
        (compiled_lp - expected).abs(),
        imported.num_source
    );

    let h = 1e-6_f64;
    for j in 0..q.len() {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += h;
        qm[j] -= h;
        let lp_p = match post.eval_value(&qp, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("+h eval failed: {other:?}"),
        };
        let lp_m = match post.eval_value(&qm, &mut scratch) {
            Outcome::Finite(v) => v,
            other => panic!("-h eval failed: {other:?}"),
        };
        let fd_compiled = (lp_p - lp_m) / (2.0 * h);
        let fd_exact =
            (expected_unconstrained_logp(&qp) - expected_unconstrained_logp(&qm)) / (2.0 * h);
        let scale = 1.0 + fd_exact.abs();
        assert!(
            (grad[j] - fd_compiled).abs() < 1e-5 * scale,
            "AD grad[{j}]={} != compiled FD {}\n{}",
            grad[j],
            fd_compiled,
            imported.num_source
        );
        assert!(
            (grad[j] - fd_exact).abs() < 1e-5 * scale,
            "AD grad[{j}]={} != exact Stan FD {}\n{}",
            grad[j],
            fd_exact,
            imported.num_source
        );
    }
}

fn layout_map(post: &ReducedPosterior) -> BTreeMap<String, (usize, usize)> {
    post.layout()
        .vars
        .iter()
        .map(|v| (v.name.clone(), (v.offset, v.len)))
        .collect()
}

// ============================================================================
// 1. General Pure User-Function & Density Inlining + Fail-Closed Controls
// ============================================================================

#[test]
fn pure_density_inlining_beta_binomial2_and_custom_normal_exact_parity() {
    // Ch12:b12.1 `beta_binomial2_lpmf` (both `target += ..._lpmf` and `~ beta_binomial2(...)`,
    // plus `generated quantities` `log_lik`).
    let bb2_stan = r"
functions {
  real beta_binomial2_lpmf(int y, real mu, real phi, int T) {
    return beta_binomial_lpmf(y | T, mu * phi, (1 - mu) * phi);
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0> Y;
  array[N] int<lower=0> trials;
  vector[N] x;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> phi;
}
model {
  alpha ~ normal(0, 1.5);
  beta ~ normal(0, 1.0);
  phi ~ exponential(0.5);
  for (n in 1:N) {
    real mu = inv_logit(alpha + beta * x[n]);
    target += beta_binomial2_lpmf(Y[n] | mu, phi, trials[n]);
  }
}
generated quantities {
  vector[N] log_lik;
  for (n in 1:N) {
    log_lik[n] = beta_binomial2_lpmf(Y[n] | inv_logit(alpha + beta * x[n]), phi, trials[n]);
  }
}
";
    let bb2_tilde_stan = bb2_stan.replace(
        "target += beta_binomial2_lpmf(Y[n] | mu, phi, trials[n]);",
        "Y[n] ~ beta_binomial2(mu, phi, trials[n]);",
    );

    let imp_target = import(bb2_stan);
    let imp_tilde = import(&bb2_tilde_stan);
    assert!(
        imp_target
            .num_source
            .contains("observe Y[n] ~ beta_binomial("),
        "expected declarative beta_binomial observe:\n{}",
        imp_target.num_source
    );
    assert!(
        imp_tilde
            .num_source
            .contains("observe Y[n] ~ beta_binomial("),
        "expected declarative beta_binomial observe from `~`:\n{}",
        imp_tilde.num_source
    );

    let y = vec![0_i64, 3, 7, 10];
    let trials = vec![10_i64, 10, 10, 10];
    let x = vec![-1.2, -0.3, 0.5, 1.4];

    let ref_data = DataEnv::new()
        .with_dim("N", 4)
        .with_ints("Y", y.clone())
        .with_ints("trials", trials.clone())
        .with_reals("x", x.clone());
    let bound_data = BoundData::new()
        .with_dim("N", 4)
        .with_ints("Y", y.clone())
        .with_ints("trials", trials.clone())
        .with_reals("x", x.clone());

    let exact_constrained = |a: f64, b: f64, phi: f64| -> f64 {
        let mut lp =
            normal_lpdf(a, 0.0, 1.5) + normal_lpdf(b, 0.0, 1.0) + exponential_lpdf(phi, 0.5);
        for n in 0..4 {
            let mu = sigmoid(a + b * x[n]);
            lp += beta_binomial_lpmf(y[n], trials[n], mu * phi, (1.0 - mu) * phi);
        }
        lp
    };

    for imp in [&imp_target, &imp_tilde] {
        let params = ParamEnv::new()
            .with_real("alpha", 0.35)
            .with_real("beta", 0.8)
            .with_real("phi", 4.2);
        let ref_lp = log_density(imp, &ref_data, &params);
        let exp_lp = exact_constrained(0.35, 0.8, 4.2);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "RefInterpreter ({ref_lp:.15}) != exact ({exp_lp:.15})"
        );

        let post = bind_for_data(imp, &bound_data);
        let idx = layout_map(&post);
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx["alpha"].0] = 0.35;
        q[idx["beta"].0] = 0.8;
        q[idx["phi"].0] = 4.2_f64.ln();

        verify_compiled_for_data_exact_and_fd(
            imp,
            &bound_data,
            &q,
            |qv| {
                let a = qv[idx["alpha"].0];
                let b = qv[idx["beta"].0];
                let lphi = qv[idx["phi"].0];
                exact_constrained(a, b, lphi.exp()) + lphi
            },
            1e-12,
        );
    }

    // Pure arithmetic custom `_lpdf` with local variable & caller shadowing (capture-free check!).
    let custom_normal_stan = r"
functions {
  real custom_normal_lpdf(real y, real mu, real sigma) {
    real z = (y - mu) / sigma;
    return -0.5 * log(2 * pi()) - log(sigma) - 0.5 * square(z);
  }
  real shift_scale(real x, real z) {
    real mu = x + 2.0 * z;
    return mu;
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
}
parameters {
  real x;
  real z;
  real<lower=0> sigma;
}
model {
  x ~ std_normal();
  z ~ std_normal();
  sigma ~ exponential(1.0);
  real mu = shift_scale(x, z);
  for (n in 1:N) {
    target += custom_normal_lpdf(Y[n] | mu, sigma);
  }
}
";
    let imp_cn = import(custom_normal_stan);
    let y_cn = vec![-0.8, 0.4, 1.7, 2.3];
    let bound_cn = BoundData::new()
        .with_dim("N", 4)
        .with_reals("Y", y_cn.clone());
    let post_cn = bind_for_data(&imp_cn, &bound_cn);
    let idx_cn = layout_map(&post_cn);
    let mut q_cn = vec![0.0; post_cn.layout().total_dim];
    q_cn[idx_cn["x"].0] = 0.25;
    q_cn[idx_cn["z"].0] = 0.6;
    q_cn[idx_cn["sigma"].0] = 1.3_f64.ln();
    verify_compiled_for_data_exact_and_fd(
        &imp_cn,
        &bound_cn,
        &q_cn,
        |qv| {
            let xv = qv[idx_cn["x"].0];
            let zv = qv[idx_cn["z"].0];
            let ls = qv[idx_cn["sigma"].0];
            let s = ls.exp();
            let mu = xv + 2.0 * zv;
            let mut lp = normal_lpdf(xv, 0.0, 1.0)
                + normal_lpdf(zv, 0.0, 1.0)
                + exponential_lpdf(s, 1.0)
                + ls;
            for &yi in &y_cn {
                lp += normal_lpdf(yi, mu, s);
            }
            lp
        },
        1e-12,
    );
}

#[test]
fn pure_function_inlining_fail_closed_negative_controls() {
    // 1. Direct recursion -> refused.
    let (c, ..) = refused(
        "functions { real rec(real x) { return rec(x - 1); } }
         parameters { real a; }
         model { a ~ std_normal(); target += rec(a); }",
    );
    assert!(c.contains("recursive"), "got `{c}`");

    // 2. Mutual recursion -> refused.
    let (c, ..) = refused(
        "functions {
           real f(real x) { return g(x); }
           real g(real x) { return f(x); }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += f(a); }",
    );
    assert!(c.contains("recursive"), "got `{c}`");

    // 3. Side-effecting `_lp` function -> refused.
    refused(
        "functions {
           void bump_lp(real x) { target += -0.5 * square(x); }
           real wrap(real x) { return bump_lp(x); }
         }
         parameters { real a; }
         model { a ~ std_normal(); target += wrap(a); }",
    );

    // 4. `_rng` call inside a pure function -> refused even in generated quantities / model.
    refused(
        "functions { real sneaky(real x) { return normal_rng(x, 1); } }
         parameters { real a; }
         model { a ~ std_normal(); target += sneaky(a); }",
    );

    // 5. Mismatched arity -> refused.
    refused(
        "functions {
           real bb2_lpmf(int y, real mu, real phi, int T) {
             return beta_binomial_lpmf(y | T, mu * phi, (1 - mu) * phi);
           }
         }
         data { int<lower=0> y; }
         parameters { real<lower=0, upper=1> mu; real<lower=0> phi; }
         model { mu ~ beta(1, 1); phi ~ exponential(1); target += bb2_lpmf(y | mu, phi); }",
    );

    // 6. Mismatched parameter type (`real` passed to `int`) -> refused.
    refused(
        "functions { real needs_int(int k) { return 1.0 * k; } }
         parameters { real a; }
         model { a ~ std_normal(); target += needs_int(a); }",
    );

    // 7. Capture-freedom: function body MUST NOT read caller's parameters/locals!
    let err = import_stan(
        "functions { real leak(real x) { return x + secret_param; } }
         parameters { real a; real secret_param; }
         model { a ~ std_normal(); secret_param ~ std_normal(); target += leak(a); }",
        "m",
        None,
    )
    .expect_err("function body must not capture caller scope");
    assert!(
        matches!(err, StanImportError::Parse { ref message, .. } if message.contains("secret_param")),
        "expected unknown identifier error for captured variable, got {err:?}"
    );

    // 8. Truncation `T[...]` on user-defined distribution -> refused.
    refused(
        "functions { real my_norm_lpdf(real y, real mu, real s) { return normal_lpdf(y | mu, s); } }
         parameters { real a; }
         model { a ~ my_norm(0, 1) T[0, ]; }",
    );

    // 9. Duplicate parameter names in function definition -> refused.
    refused(
        "functions { real dup(real x, real x) { return x; } }
         parameters { real a; }
         model { a ~ std_normal(); target += dup(a, a); }",
    );
}

// ============================================================================
// 2. Structurally-Verified `zero_inflated_*` and `hurdle_*` `_lpmf` Helpers
// ============================================================================

#[test]
fn brms_zero_inflated_and_hurdle_helpers_exact_parity_and_fail_closed() {
    // Ch12:b12.3 exact `brms` `zero_inflated_poisson_log_lpmf` (both `y == 0` and `y > 0`)
    // plus `generated quantities` `log_lik`.
    let zip_log_stan = r"
functions {
  real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
    if (y == 0) {
      return log_sum_exp(bernoulli_lpmf(1 | zi),
                         bernoulli_lpmf(0 | zi) +
                         poisson_log_lpmf(0 | eta));
    } else {
      return bernoulli_lpmf(0 | zi) +
             poisson_log_lpmf(y | eta);
    }
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0> Y;
  vector[N] x;
}
parameters {
  real Intercept;
  real b;
  real<lower=0, upper=1> zi;
}
model {
  Intercept ~ normal(0, 1.5);
  b ~ normal(0, 1.0);
  zi ~ beta(2, 3);
  for (n in 1:N) {
    target += zero_inflated_poisson_log_lpmf(Y[n] | Intercept + b * x[n], zi);
  }
}
generated quantities {
  vector[N] log_lik;
  for (n in 1:N) {
    log_lik[n] = zero_inflated_poisson_log_lpmf(Y[n] | Intercept + b * x[n], zi);
  }
}
";
    let imp_zip = import(zip_log_stan);
    assert!(
        imp_zip
            .num_source
            .contains("observe Y[n] ~ zero_inflated_poisson("),
        "expected native zero_inflated_poisson observe:\n{}",
        imp_zip.num_source
    );

    let y = vec![0_i64, 0, 1, 3, 5, 0];
    let x = vec![-1.0, 0.2, -0.4, 0.8, 1.5, -0.7];
    let bound = BoundData::new()
        .with_dim("N", 6)
        .with_ints("Y", y.clone())
        .with_reals("x", x.clone());
    let ref_data = DataEnv::new()
        .with_dim("N", 6)
        .with_ints("Y", y.clone())
        .with_reals("x", x.clone());

    let exact_zip_constrained = |a: f64, b: f64, zi: f64| -> f64 {
        let mut lp = normal_lpdf(a, 0.0, 1.5) + normal_lpdf(b, 0.0, 1.0) + beta_lpdf(zi, 2.0, 3.0);
        for n in 0..6 {
            let lam = (a + b * x[n]).exp();
            if y[n] == 0 {
                lp += log_add_exp(zi.ln(), (-zi).ln_1p() + poisson_lpmf(0, lam));
            } else {
                lp += (-zi).ln_1p() + poisson_lpmf(y[n], lam);
            }
        }
        lp
    };

    let ref_lp = log_density(
        &imp_zip,
        &ref_data,
        &ParamEnv::new()
            .with_real("Intercept", 0.4)
            .with_real("b", 0.75)
            .with_real("zi", 0.3),
    );
    let exp_lp = exact_zip_constrained(0.4, 0.75, 0.3);
    assert!(
        (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
        "ZIP RefInterpreter ({ref_lp:.15}) != exact ({exp_lp:.15})"
    );

    let post = bind_for_data(&imp_zip, &bound);
    let idx = layout_map(&post);
    let mut q = vec![0.0; post.layout().total_dim];
    let zi_u = (0.3_f64 / 0.7_f64).ln();
    q[idx["Intercept"].0] = 0.4;
    q[idx["b"].0] = 0.75;
    q[idx["zi"].0] = zi_u;

    verify_compiled_for_data_exact_and_fd(
        &imp_zip,
        &bound,
        &q,
        |qv| {
            let a = qv[idx["Intercept"].0];
            let bv = qv[idx["b"].0];
            let zu = qv[idx["zi"].0];
            let zi = sigmoid(zu);
            let jac = (zi * (1.0 - zi)).ln();
            exact_zip_constrained(a, bv, zi) + jac
        },
        1e-12,
    );

    // Also verify `zero_inflated_poisson_log_logit_lpmf`, `zero_inflated_neg_binomial_log_lpmf`,
    // `hurdle_poisson_log_lpmf`, and `hurdle_neg_binomial_log_logit_lpmf` (all with y == 0 and y > 0)!
    let multi_zi_hurdle_stan = r"
functions {
  real zero_inflated_poisson_log_logit_lpmf(int y, real eta, real zi) {
    if (y == 0) {
      return log_sum_exp(bernoulli_logit_lpmf(1 | zi),
                         bernoulli_logit_lpmf(0 | zi) +
                         poisson_log_lpmf(0 | eta));
    } else {
      return bernoulli_logit_lpmf(0 | zi) +
             poisson_log_lpmf(y | eta);
    }
  }
  real zero_inflated_neg_binomial_log_lpmf(int y, real eta, real phi, real zi) {
    if (y == 0) {
      return log_sum_exp(bernoulli_lpmf(1 | zi),
                         bernoulli_lpmf(0 | zi) +
                         neg_binomial_2_log_lpmf(0 | eta, phi));
    } else {
      return bernoulli_lpmf(0 | zi) +
             neg_binomial_2_log_lpmf(y | eta, phi);
    }
  }
  real hurdle_poisson_log_lpmf(int y, real eta, real hu) {
    if (y == 0) {
      return bernoulli_lpmf(1 | hu);
    } else {
      return bernoulli_lpmf(0 | hu) +
             poisson_log_lpmf(y | eta) -
             log1m_exp(-exp(eta));
    }
  }
  real hurdle_neg_binomial_log_logit_lpmf(int y, real eta, real phi, real hu) {
    if (y == 0) {
      return bernoulli_logit_lpmf(1 | hu);
    } else {
      return bernoulli_logit_lpmf(0 | hu) +
             neg_binomial_2_log_lpmf(y | eta, phi) -
             log1m((phi / (exp(eta) + phi))^phi);
    }
  }
}
data {
  int<lower=1> N;
  array[N] int<lower=0> Y1;
  array[N] int<lower=0> Y2;
  array[N] int<lower=0> Y3;
  array[N] int<lower=0> Y4;
}
parameters {
  real eta;
  real<lower=0> phi;
  real<lower=0, upper=1> zi;
  real zi_logit;
}
model {
  eta ~ normal(0, 1);
  phi ~ exponential(0.5);
  zi ~ beta(2, 2);
  zi_logit ~ normal(0, 1);
  for (n in 1:N) {
    target += zero_inflated_poisson_log_logit_lpmf(Y1[n] | eta, zi_logit);
    target += zero_inflated_neg_binomial_log_lpmf(Y2[n] | eta, phi, zi);
    target += hurdle_poisson_log_lpmf(Y3[n] | eta, zi);
    target += hurdle_neg_binomial_log_logit_lpmf(Y4[n] | eta, phi, zi_logit);
  }
}
";
    let imp_all = import(multi_zi_hurdle_stan);
    let ys = vec![0_i64, 2, 0, 4];
    let bound_all = BoundData::new()
        .with_dim("N", 4)
        .with_ints("Y1", ys.clone())
        .with_ints("Y2", ys.clone())
        .with_ints("Y3", ys.clone())
        .with_ints("Y4", ys.clone());
    let post_all = bind_for_data(&imp_all, &bound_all);
    let idx_a = layout_map(&post_all);
    let mut q_a = vec![0.0; post_all.layout().total_dim];
    q_a[idx_a["eta"].0] = 0.6;
    q_a[idx_a["phi"].0] = 2.5_f64.ln();
    q_a[idx_a["zi"].0] = (0.25_f64 / 0.75_f64).ln();
    q_a[idx_a["zi_logit"].0] = -0.7;

    verify_compiled_for_data_exact_and_fd(
        &imp_all,
        &bound_all,
        &q_a,
        |qv| {
            let eta = qv[idx_a["eta"].0];
            let lphi = qv[idx_a["phi"].0];
            let phi = lphi.exp();
            let zu = qv[idx_a["zi"].0];
            let zi = sigmoid(zu);
            let zl = qv[idx_a["zi_logit"].0];
            let p_l = sigmoid(zl);
            let mu = eta.exp();
            let mut lp = normal_lpdf(eta, 0.0, 1.0)
                + exponential_lpdf(phi, 0.5)
                + beta_lpdf(zi, 2.0, 2.0)
                + normal_lpdf(zl, 0.0, 1.0)
                + lphi
                + (zi * (1.0 - zi)).ln();
            for &yk in &ys {
                // Y1: ZIP(p_l, mu)
                lp += if yk == 0 {
                    log_add_exp(p_l.ln(), (-p_l).ln_1p() + poisson_lpmf(0, mu))
                } else {
                    (-p_l).ln_1p() + poisson_lpmf(yk, mu)
                };
                // Y2: ZINB(zi, mu, phi)
                lp += if yk == 0 {
                    log_add_exp(zi.ln(), (-zi).ln_1p() + nb2_lpmf(0, mu, phi))
                } else {
                    (-zi).ln_1p() + nb2_lpmf(yk, mu, phi)
                };
                // Y3: HurdlePoisson(zi, mu)
                lp += if yk == 0 {
                    zi.ln()
                } else {
                    (-zi).ln_1p() + poisson_lpmf(yk, mu) - (-(-mu).exp_m1()).ln()
                };
                // Y4: HurdleNB(p_l, mu, phi)
                lp += if yk == 0 {
                    p_l.ln()
                } else {
                    let log_p0 = nb2_lpmf(0, mu, phi);
                    (-p_l).ln_1p() + nb2_lpmf(yk, mu, phi) - (-log_p0.exp_m1()).ln()
                };
            }
            lp
        },
        1e-11,
    );

    // Fail-closed negative controls: colliding name with modified body MUST be refused!
    for bad_fn in [
        // Missing zero-inflation on `y == 0`
        "real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
           if (y == 0) { return poisson_log_lpmf(0 | eta); }
           else { return bernoulli_lpmf(0 | zi) + poisson_log_lpmf(y | eta); }
         }",
        // Swapped `bernoulli_lpmf(0 | zi)` and `bernoulli_lpmf(1 | zi)`
        "real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
           if (y == 0) {
             return log_sum_exp(bernoulli_lpmf(0 | zi), bernoulli_lpmf(1 | zi) + poisson_log_lpmf(0 | eta));
           } else {
             return bernoulli_lpmf(0 | zi) + poisson_log_lpmf(y | eta);
           }
         }",
        // Extra constant offset `+ 1.0`
        "real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
           if (y == 0) {
             return log_sum_exp(bernoulli_lpmf(1 | zi), bernoulli_lpmf(0 | zi) + poisson_log_lpmf(0 | eta));
           } else {
             return bernoulli_lpmf(0 | zi) + poisson_log_lpmf(y | eta) + 1.0;
           }
         }",
        // Wrong condition `y == 1`
        "real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
           if (y == 1) {
             return log_sum_exp(bernoulli_lpmf(1 | zi), bernoulli_lpmf(0 | zi) + poisson_log_lpmf(0 | eta));
           } else {
             return bernoulli_lpmf(0 | zi) + poisson_log_lpmf(y | eta);
           }
         }",
        // Shadowed built-in `poisson_log_lpmf`
        "real poisson_log_lpmf(int y, real eta) { return 0.0; }
         real zero_inflated_poisson_log_lpmf(int y, real eta, real zi) {
           if (y == 0) {
             return log_sum_exp(bernoulli_lpmf(1 | zi), bernoulli_lpmf(0 | zi) + poisson_log_lpmf(0 | eta));
           } else {
             return bernoulli_lpmf(0 | zi) + poisson_log_lpmf(y | eta);
           }
         }",
    ] {
        refused(&format!(
            "functions {{ {bad_fn} }}
             data {{ int<lower=0> y; }}
             parameters {{ real eta; real<lower=0, upper=1> zi; }}
             model {{ eta ~ std_normal(); zi ~ beta(1, 1); target += zero_inflated_poisson_log_lpmf(y | eta, zi); }}"
        ));
    }
}

// ============================================================================
// 3. `normal_fcor_hom_lpdf` and `normal_fcor_het_lpdf` (`Ch14:b14.10`)
// ============================================================================

#[test]
fn brms_normal_fcor_hom_and_het_exact_mvn_parity_and_fail_closed() {
    let fcor_hom_stan = r"
functions {
  real normal_fcor_hom_lpdf(vector y, vector mu, real sigma, data matrix chol_cor) {
    return multi_normal_cholesky_lpdf(y | mu, sigma * chol_cor);
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  vector[N] x;
  matrix[N, N] Mfcor;
}
transformed data {
  matrix[N, N] Lfcor = cholesky_decompose(Mfcor);
}
parameters {
  real Intercept;
  real b;
  real<lower=0> sigma;
}
model {
  Intercept ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  vector[N] mu = Intercept + b * x;
  target += normal_fcor_hom_lpdf(Y | mu, sigma, Lfcor);
}
";
    let fcor_het_stan = r"
functions {
  real normal_fcor_het_lpdf(vector y, vector mu, vector sigma, data matrix chol_cor) {
    return multi_normal_cholesky_lpdf(y | mu, diag_pre_multiply(sigma, chol_cor));
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  vector[N] x;
  matrix[N, N] Mfcor;
}
transformed data {
  matrix[N, N] Lfcor = cholesky_decompose(Mfcor);
}
parameters {
  real Intercept;
  real b;
  vector<lower=0>[N] sigma;
}
model {
  Intercept ~ normal(0, 1);
  b ~ normal(0, 1);
  sigma ~ exponential(1);
  vector[N] mu = Intercept + b * x;
  target += normal_fcor_het_lpdf(Y | mu, sigma, Lfcor);
}
";
    let imp_hom = import(fcor_hom_stan);
    let imp_het = import(fcor_het_stan);
    assert!(
        imp_hom.num_source.contains("mv_normal_chol("),
        "expected mv_normal_chol:\n{}",
        imp_hom.num_source
    );
    assert!(
        imp_het.num_source.contains("mv_normal_chol("),
        "expected mv_normal_chol:\n{}",
        imp_het.num_source
    );

    // 3x3 SPD phylogenetic correlation matrix.
    let mfcor = vec![
        1.0, 0.5, 0.25, //
        0.5, 1.0, 0.4, //
        0.25, 0.4, 1.0,
    ];
    let mut lfcor = mfcor.clone();
    cholesky_in_place(&mut lfcor, 3).expect("SPD");
    let y = vec![1.1, -0.3, 0.8];
    let x = vec![-0.5, 0.2, 1.1];

    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_reals("Y", y.clone())
        .with_reals("x", x.clone())
        .with_reals("Mfcor", mfcor);

    // Verify `normal_fcor_hom_lpdf`.
    let post_hom = bind_for_data(&imp_hom, &bound);
    let idx_h = layout_map(&post_hom);
    let mut q_h = vec![0.0; post_hom.layout().total_dim];
    q_h[idx_h["Intercept"].0] = 0.2;
    q_h[idx_h["b"].0] = 0.65;
    q_h[idx_h["sigma"].0] = 1.4_f64.ln();
    verify_compiled_for_data_exact_and_fd(
        &imp_hom,
        &bound,
        &q_h,
        |qv| {
            let a = qv[idx_h["Intercept"].0];
            let b = qv[idx_h["b"].0];
            let ls = qv[idx_h["sigma"].0];
            let s = ls.exp();
            let mu: Vec<f64> = x.iter().map(|&xi| a + b * xi).collect();
            let l_scaled: Vec<f64> = lfcor.iter().map(|&v| s * v).collect();
            normal_lpdf(a, 0.0, 1.0)
                + normal_lpdf(b, 0.0, 1.0)
                + exponential_lpdf(s, 1.0)
                + mv_normal_chol_lpdf(&y, &mu, &l_scaled)
                + ls
        },
        1e-12,
    );

    // Verify `normal_fcor_het_lpdf`.
    let post_het = bind_for_data(&imp_het, &bound);
    let idx_e = layout_map(&post_het);
    let mut q_e = vec![0.0; post_het.layout().total_dim];
    q_e[idx_e["Intercept"].0] = 0.2;
    q_e[idx_e["b"].0] = 0.65;
    let sigmas = [0.8_f64, 1.2, 1.6];
    for (i, s) in sigmas.iter().enumerate() {
        q_e[idx_e["sigma"].0 + i] = s.ln();
    }
    verify_compiled_for_data_exact_and_fd(
        &imp_het,
        &bound,
        &q_e,
        |qv| {
            let a = qv[idx_e["Intercept"].0];
            let b = qv[idx_e["b"].0];
            let ls = &qv[idx_e["sigma"].0..idx_e["sigma"].0 + 3];
            let s: Vec<f64> = ls.iter().map(|v| v.exp()).collect();
            let mu: Vec<f64> = x.iter().map(|&xi| a + b * xi).collect();
            let mut l_scaled = vec![0.0; 9];
            for r in 0..3 {
                for c in 0..3 {
                    l_scaled[r * 3 + c] = s[r] * lfcor[r * 3 + c];
                }
            }
            let mut lp = normal_lpdf(a, 0.0, 1.0) + normal_lpdf(b, 0.0, 1.0);
            for i in 0..3 {
                lp += exponential_lpdf(s[i], 1.0) + ls[i];
            }
            lp + mv_normal_chol_lpdf(&y, &mu, &l_scaled)
        },
        1e-12,
    );

    // Fail-closed: raw unverified `matrix[N, N] L_raw` passed directly to `normal_fcor_hom_lpdf`
    // MUST be refused (`factor of multi_normal_cholesky`)!
    let (c, ..) = refused(
        "functions {
           real normal_fcor_hom_lpdf(vector y, vector mu, real sigma, data matrix chol_cor) {
             return multi_normal_cholesky_lpdf(y | mu, sigma * chol_cor);
           }
         }
         data { int<lower=1> N; vector[N] Y; matrix[N, N] L_raw; }
         parameters { real mu; real<lower=0> sigma; }
         model { mu ~ std_normal(); sigma ~ exponential(1);
           target += normal_fcor_hom_lpdf(Y | rep_vector(mu, N), sigma, L_raw); }",
    );
    assert!(c.contains("factor of multi_normal_cholesky"), "got `{c}`");
}

// ============================================================================
// 4. Structurally-Verified `gp_exp_quad` (`Ch14:b14.8`, isotropic, custom jitter, ARD)
// ============================================================================

#[test]
fn brms_gp_exp_quad_isotropic_custom_jitter_ard_and_fail_closed() {
    // Canonical `brms` `Ch14:b14.8` 2D isotropic GP `(lat, lon)` with `1e-12` jitter.
    let gp_iso_stan = r"
functions {
  vector gp_exp_quad(data array[] vector x, real sdgp, vector lscale, vector zgp) {
    int Dls = rows(lscale);
    int N = size(x);
    matrix[N, N] cov;
    if (Dls == 1) {
      cov = gp_exp_quad_cov(x, sdgp, lscale[1]);
    } else {
      cov = gp_exp_quad_cov(x[, 1], sdgp, lscale[1]);
      for (d in 2:Dls) {
        cov = cov .* gp_exp_quad_cov(x[, d], 1, lscale[d]);
      }
    }
    for (n in 1:N) {
      cov[n, n] += 1e-12;
    }
    return cholesky_decompose(cov) * zgp;
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> Kgp_1;
  int<lower=1> Dgp_1;
  array[N] vector[Dgp_1] Xgp_1;
}
parameters {
  real Intercept;
  real<lower=0> sigma;
  vector<lower=0>[Kgp_1] sdgp_1;
  array[Kgp_1] vector<lower=0>[1] lscale_1;
  vector[N] zgp_1;
}
model {
  Intercept ~ normal(0, 1);
  sigma ~ exponential(1);
  sdgp_1 ~ exponential(1);
  for (k in 1:Kgp_1) {
    lscale_1[k] ~ inv_gamma(2, 2);
  }
  zgp_1 ~ std_normal();
  vector[N] gp_pred_1 = gp_exp_quad(Xgp_1, sdgp_1[1], lscale_1[1], zgp_1);
  vector[N] mu = Intercept + gp_pred_1;
  Y ~ normal(mu, sigma);
}
";
    let imp_iso = import(gp_iso_stan);
    let compact_iso: String = imp_iso
        .num_source
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    assert!(
        compact_iso.contains("cholesky(rbf(")
            && (compact_iso.contains("diag(1e-12,N)")
                || compact_iso.contains("diag(0.000000000001,N)")),
        "expected cholesky(rbf(...) + diag(1e-12, N)) in emitted .num:\n{}",
        imp_iso.num_source
    );

    let n = 4usize;
    let d_feat = 2usize;
    let x_gp = vec![
        0.0, 0.0, //
        1.0, 0.5, //
        0.3, 1.4, //
        1.7, 1.2,
    ];
    let y = vec![0.4, 1.2, -0.5, 0.9];
    let bound_iso = BoundData::new()
        .with_dim("N", n)
        .with_dim("Kgp_1", 1)
        .with_dim("Dgp_1", d_feat)
        .with_reals("Y", y.clone())
        .with_reals("Xgp_1", x_gp.clone());

    let post_iso = bind_for_data(&imp_iso, &bound_iso);
    let idx = layout_map(&post_iso);
    let mut q = vec![0.0; post_iso.layout().total_dim];
    q[idx["Intercept"].0] = 0.3;
    q[idx["sigma"].0] = 0.8_f64.ln();
    q[idx["sdgp_1"].0] = 1.2_f64.ln();
    q[idx["lscale_1"].0] = 0.9_f64.ln();
    let zgp_init = [0.25, -0.6, 0.8, -0.15];
    q[idx["zgp_1"].0..idx["zgp_1"].0 + n].copy_from_slice(&zgp_init);

    let eval_gp_iso = |qv: &[f64], jitter: f64| -> f64 {
        let a = qv[idx["Intercept"].0];
        let ls = qv[idx["sigma"].0];
        let s = ls.exp();
        let lsd = qv[idx["sdgp_1"].0];
        let sd = lsd.exp();
        let ll = qv[idx["lscale_1"].0];
        let ell = ll.exp();
        let z = &qv[idx["zgp_1"].0..idx["zgp_1"].0 + n];

        let mut cov = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let dx0 = x_gp[i * 2] - x_gp[j * 2];
                let dx1 = x_gp[i * 2 + 1] - x_gp[j * 2 + 1];
                let sq = dx0 * dx0 + dx1 * dx1;
                cov[i * n + j] = (sd * sd) * (-0.5 * sq / (ell * ell)).exp();
                if i == j {
                    cov[i * n + j] += jitter;
                }
            }
        }
        cholesky_in_place(&mut cov, n).expect("SPD");
        let mut f = vec![0.0; n];
        for i in 0..n {
            for j in 0..=i {
                f[i] += cov[i * n + j] * z[j];
            }
        }
        // inv_gamma(2, 2): 2*ln(2) - lgamma(2) - 3*ln(ell) - 2/ell
        let ig_lp = 2.0 * 2.0_f64.ln() - lgamma(2.0) - 3.0 * ell.ln() - 2.0 / ell;
        let mut lp = normal_lpdf(a, 0.0, 1.0)
            + exponential_lpdf(s, 1.0)
            + exponential_lpdf(sd, 1.0)
            + ig_lp
            + ls
            + lsd
            + ll;
        for i in 0..n {
            lp += normal_lpdf(z[i], 0.0, 1.0) + normal_lpdf(y[i], a + f[i], s);
        }
        lp
    };

    verify_compiled_for_data_exact_and_fd(
        &imp_iso,
        &bound_iso,
        &q,
        |qv| eval_gp_iso(qv, 1e-12),
        1e-11,
    );

    // Custom jitter `1e-9` in Stan body MUST be preserved verbatim (NOT hardcoded `1e-12`)!
    let gp_1e9 = gp_iso_stan.replace("1e-12", "1e-9");
    let imp_1e9 = import(&gp_1e9);
    assert!(
        imp_1e9.num_source.contains("diag(1e-9, N)")
            || imp_1e9.num_source.contains("diag(0.000000001, N)"),
        "expected custom jitter `diag(1e-9, N)`:\n{}",
        imp_1e9.num_source
    );
    verify_compiled_for_data_exact_and_fd(
        &imp_1e9,
        &bound_iso,
        &q,
        |qv| eval_gp_iso(qv, 1e-9),
        1e-11,
    );

    // Multi-D ARD GP (`iso = FALSE`, `vector<lower=0>[Dgp_1] lscale_1`).
    let gp_ard_stan = r"
functions {
  vector gp_exp_quad(data array[] vector x, real sdgp, vector lscale, vector zgp) {
    int Dls = rows(lscale);
    int N = size(x);
    matrix[N, N] cov;
    if (Dls == 1) {
      cov = gp_exp_quad_cov(x, sdgp, lscale[1]);
    } else {
      cov = gp_exp_quad_cov(x[, 1], sdgp, lscale[1]);
      for (d in 2:Dls) {
        cov = cov .* gp_exp_quad_cov(x[, d], 1, lscale[d]);
      }
    }
    for (n in 1:N) {
      cov[n, n] += 1e-12;
    }
    return cholesky_decompose(cov) * zgp;
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> Dgp_1;
  array[N] vector[Dgp_1] Xgp_1;
}
parameters {
  real<lower=0> sigma;
  real<lower=0> sdgp;
  vector<lower=0>[Dgp_1] lscale;
  vector[N] zgp;
}
model {
  sigma ~ exponential(1);
  sdgp ~ exponential(1);
  lscale ~ exponential(1);
  zgp ~ std_normal();
  vector[N] f = gp_exp_quad(Xgp_1, sdgp, lscale, zgp);
  Y ~ normal(f, sigma);
}
";
    let imp_ard = import(gp_ard_stan);
    let bound_ard = BoundData::new()
        .with_dim("N", n)
        .with_dim("Dgp_1", d_feat)
        .with_reals("Y", y.clone())
        .with_reals("Xgp_1", x_gp.clone());
    let post_ard = bind_for_data(&imp_ard, &bound_ard);
    let idx_ard = layout_map(&post_ard);
    let mut q_ard = vec![0.0; post_ard.layout().total_dim];
    q_ard[idx_ard["sigma"].0] = 0.7_f64.ln();
    q_ard[idx_ard["sdgp"].0] = 1.1_f64.ln();
    q_ard[idx_ard["lscale"].0] = 0.6_f64.ln();
    q_ard[idx_ard["lscale"].0 + 1] = 1.8_f64.ln();
    q_ard[idx_ard["zgp"].0..idx_ard["zgp"].0 + n].copy_from_slice(&zgp_init);
    verify_compiled_for_data_exact_and_fd(
        &imp_ard,
        &bound_ard,
        &q_ard,
        |qv| {
            let ls = qv[idx_ard["sigma"].0];
            let s = ls.exp();
            let lsd = qv[idx_ard["sdgp"].0];
            let sd = lsd.exp();
            let ll0 = qv[idx_ard["lscale"].0];
            let ll1 = qv[idx_ard["lscale"].0 + 1];
            let (e0, e1) = (ll0.exp(), ll1.exp());
            let z = &qv[idx_ard["zgp"].0..idx_ard["zgp"].0 + n];
            let mut cov = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let dx0 = (x_gp[i * 2] - x_gp[j * 2]) / e0;
                    let dx1 = (x_gp[i * 2 + 1] - x_gp[j * 2 + 1]) / e1;
                    cov[i * n + j] = (sd * sd) * (-0.5 * (dx0 * dx0 + dx1 * dx1)).exp();
                    if i == j {
                        cov[i * n + j] += 1e-12;
                    }
                }
            }
            cholesky_in_place(&mut cov, n).expect("SPD");
            let mut f = vec![0.0; n];
            for i in 0..n {
                for j in 0..=i {
                    f[i] += cov[i * n + j] * z[j];
                }
            }
            let mut lp = exponential_lpdf(s, 1.0)
                + exponential_lpdf(sd, 1.0)
                + exponential_lpdf(e0, 1.0)
                + exponential_lpdf(e1, 1.0)
                + ls
                + lsd
                + ll0
                + ll1;
            for i in 0..n {
                lp += normal_lpdf(z[i], 0.0, 1.0) + normal_lpdf(y[i], f[i], s);
            }
            lp
        },
        1e-11,
    );

    // Fail-closed negative controls for `gp_exp_quad` with mutated body!
    for bad_gp in [
        // Missing `cholesky_decompose` (returns `cov * zgp` instead!)
        gp_iso_stan.replace("return cholesky_decompose(cov) * zgp;", "return cov * zgp;"),
        // Extra factor `2 *` on return
        gp_iso_stan.replace(
            "return cholesky_decompose(cov) * zgp;",
            "return 2.0 * cholesky_decompose(cov) * zgp;",
        ),
        // Non-positive jitter `0.0`
        gp_iso_stan.replace("cov[n, n] += 1e-12;", "cov[n, n] += 0.0;"),
    ] {
        refused(&bad_gp);
    }
}

// ============================================================================
// 5. Structurally-Verified `mo(vector scale, int i)` (`Ch12:b12.6`)
// ============================================================================

#[test]
fn brms_monotonic_mo_helper_exact_parity_across_zero_to_d_and_fail_closed() {
    let mo_stan = r"
functions {
  real mo(vector scale, int i) {
    if (i == 0) {
      return 0;
    } else {
      return rows(scale) * sum(scale[1:i]);
    }
  }
}
data {
  int<lower=1> N;
  int<lower=1> D;
  vector[N] Y;
  array[N] int Xmo_1;
  vector[D] con_simo_1;
}
parameters {
  real Intercept;
  real bsp;
  simplex[D] simo_1;
  real<lower=0> sigma;
}
model {
  Intercept ~ normal(0, 1);
  bsp ~ normal(0, 1);
  simo_1 ~ dirichlet(con_simo_1);
  sigma ~ exponential(1);
  vector[N] mu = rep_vector(0.0, N);
  mu += Intercept;
  for (n in 1:N) {
    mu[n] += bsp * mo(simo_1, Xmo_1[n]);
  }
  Y ~ normal(mu, sigma);
}
";
    let imp_mo = import(mo_stan);
    assert!(
        imp_mo.num_source.contains("cumulative_sum(simo_1)"),
        "expected cumulative_sum lowering for mo():\n{}",
        imp_mo.num_source
    );

    // Cover EVERY index i = 0, 1, 2, 3, 4 for D = 4!
    let d = 4usize;
    let xmo = vec![0_i64, 1, 2, 3, 4, 0, 2];
    let y = vec![0.2, 0.7, 1.4, 2.3, 3.1, -0.1, 1.6];
    let con = vec![2.0; d];
    let n = xmo.len();

    let ref_data = DataEnv::new()
        .with_dim("N", n)
        .with_dim("D", d)
        .with_reals("Y", y.clone())
        .with_ints("Xmo_1", xmo.clone())
        .with_reals("con_simo_1", con.clone());
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("D", d)
        .with_reals("Y", y.clone())
        .with_ints("Xmo_1", xmo.clone())
        .with_reals("con_simo_1", con.clone());

    let exact_constrained = |a: f64, bsp: f64, simo: &[f64], sigma: f64| -> f64 {
        let dir_norm =
            lgamma(con.iter().sum::<f64>()) - con.iter().map(|&c| lgamma(c)).sum::<f64>();
        let dir_core: f64 = con
            .iter()
            .zip(simo)
            .map(|(&c, &p)| (c - 1.0) * p.ln())
            .sum();
        let mut lp = normal_lpdf(a, 0.0, 1.0)
            + normal_lpdf(bsp, 0.0, 1.0)
            + dir_norm
            + dir_core
            + exponential_lpdf(sigma, 1.0);
        #[allow(clippy::cast_precision_loss)]
        let df = d as f64;
        for row in 0..n {
            let idx_val = xmo[row];
            let mo_val = if idx_val == 0 {
                0.0
            } else {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let k = idx_val as usize;
                df * simo[..k].iter().sum::<f64>()
            };
            lp += normal_lpdf(y[row], a + bsp * mo_val, sigma);
        }
        lp
    };

    // 1. RefInterpreter exact parity
    let simo_test = [0.15, 0.35, 0.2, 0.3];
    let ref_lp = log_density(
        &imp_mo,
        &ref_data,
        &ParamEnv::new()
            .with_real("Intercept", 0.25)
            .with_real("bsp", 0.7)
            .with_reals("simo_1", simo_test.to_vec())
            .with_real("sigma", 0.9),
    );
    let exp_lp = exact_constrained(0.25, 0.7, &simo_test, 0.9);
    assert!(
        (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
        "mo() RefInterpreter ({ref_lp:.15}) != exact ({exp_lp:.15})"
    );

    // 2. CompiledDensity (`ReducedPosterior`) value + AD-vs-FD parity across all unconstrained coords
    let post = bind_for_data(&imp_mo, &bound);
    let idx = layout_map(&post);
    let mut q = vec![0.0; post.layout().total_dim];
    q[idx["Intercept"].0] = 0.25;
    q[idx["bsp"].0] = 0.7;
    q[idx["simo_1"].0] = -0.4;
    q[idx["simo_1"].0 + 1] = 0.3;
    q[idx["simo_1"].0 + 2] = -0.2;
    q[idx["sigma"].0] = 0.9_f64.ln();

    // Use `post.forward_transform` + `reconstruct` to match exact constrained + bijector Jacobian.
    verify_compiled_for_data_exact_and_fd(
        &imp_mo,
        &bound,
        &q,
        |qv| {
            let (_, jac) = post.forward_transform(qv).expect("forward_transform");
            let draw = post.reconstruct(qv, 0).expect("reconstruct");
            let a = draw.values["Intercept"][0];
            let bsp = draw.values["bsp"][0];
            let simo = &draw.values["simo_1"];
            let s = draw.values["sigma"][0];
            exact_constrained(a, bsp, simo, s) + jac
        },
        1e-12,
    );

    // Also test compile-time constant `mo(simo_1, 0)` and `mo(simo_1, 2)`!
    let const_mo_stan = r"
functions {
  real mo(vector scale, int i) {
    if (i == 0) { return 0; } else { return rows(scale) * sum(scale[1:i]); }
  }
}
data { int<lower=1> D; vector[D] con; real y0; real y2; }
parameters { simplex[D] s; }
model {
  s ~ dirichlet(con);
  y0 ~ normal(mo(s, 0), 1);
  y2 ~ normal(mo(s, 2), 1);
}
";
    let imp_const_mo = import(const_mo_stan);
    let ref_c = log_density(
        &imp_const_mo,
        &DataEnv::new()
            .with_dim("D", 3)
            .with_reals("con", vec![1.0, 1.0, 1.0])
            .with_real("y0", 0.5)
            .with_real("y2", 1.8),
        &ParamEnv::new().with_reals("s", vec![0.2, 0.3, 0.5]),
    );
    let exp_c = lgamma(3.0) + normal_lpdf(0.5, 0.0, 1.0) + normal_lpdf(1.8, 3.0 * (0.2 + 0.3), 1.0);
    assert!((ref_c - exp_c).abs() < 1e-12);

    // Fail-closed negative controls for mutated `mo` body!
    for bad_mo in [
        // Returns `1` instead of `0` when `i == 0`
        "real mo(vector scale, int i) { if (i == 0) { return 1; } else { return rows(scale) * sum(scale[1:i]); } }",
        // Omits `rows(scale) *`
        "real mo(vector scale, int i) { if (i == 0) { return 0; } else { return sum(scale[1:i]); } }",
        // Wrong slice `2:i`
        "real mo(vector scale, int i) { if (i == 0) { return 0; } else { return rows(scale) * sum(scale[2:i]); } }",
    ] {
        refused(&format!(
            "functions {{ {bad_mo} }}
             data {{ int<lower=1> D; int i; real y; }}
             parameters {{ simplex[D] s; }}
             model {{ s ~ dirichlet(rep_vector(1, D)); y ~ normal(mo(s, i), 1); }}"
        ));
    }
}

// ============================================================================
// 6. General `ode_rk45(rhs_fn, ...)` Lifting (`Ch16:b16.5a`, `b16.5b`)
// ============================================================================

#[test]
fn ode_rk45_direct_and_brms_lv_wrapper_lifting_exact_parity() {
    // 1. Direct modern `ode_rk45(ode_LV, y0, 0.0, ts, theta)`
    let direct_stan = r"
functions {
  vector ode_LV(real t, vector y, vector theta) {
    vector[2] dydt;
    dydt[1] = (theta[1] - theta[2] * y[2]) * y[1];
    dydt[2] = (theta[3] * y[1] - theta[4]) * y[2];
    return dydt;
  }
}
data {
  int<lower=1> N;
  array[N] real ts;
  vector<lower=0>[2] y0;
  array[N, 2] real<lower=0> y_obs;
}
parameters {
  vector<lower=0>[4] theta;
  real<lower=0> sigma;
}
transformed parameters {
  array[N] vector[2] sol = ode_rk45(ode_LV, y0, 0.0, ts, theta);
}
model {
  theta ~ lognormal(-1, 1);
  sigma ~ exponential(1);
  for (n in 1:N) {
    y_obs[n, 1] ~ lognormal(log(sol[n, 1]), sigma);
    y_obs[n, 2] ~ lognormal(log(sol[n, 2]), sigma);
  }
}
";
    let imp_direct = import(direct_stan);
    assert!(
        imp_direct.num_source.contains("ode_rk45(y0, 0, ts) with |"),
        "expected native ode_rk45 closure:\n{}",
        imp_direct.num_source
    );

    let ts = vec![0.5, 1.0, 1.5];
    let y0 = vec![30.0, 4.0];
    let y_obs = vec![38.0, 4.8, 46.0, 6.2, 54.0, 8.1];
    let bound_d = BoundData::new()
        .with_dim("N", 3)
        .with_reals("ts", ts.clone())
        .with_reals("y0", y0.clone())
        .with_reals("y_obs", y_obs.clone());
    let data_d = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("ts", ts.clone())
        .with_reals("y0", y0.clone())
        .with_reals("y_obs", y_obs);

    let post_d = bind_for_data(&imp_direct, &bound_d);
    let idx_d = layout_map(&post_d);
    let mut q_d = vec![0.0; post_d.layout().total_dim];
    let theta_v = [0.55_f64, 0.028, 0.026, 0.84];
    for (i, t) in theta_v.iter().enumerate() {
        q_d[idx_d["theta"].0 + i] = t.ln();
    }
    q_d[idx_d["sigma"].0] = 0.25_f64.ln();

    // Verify exact RefInterpreter vs CompiledDensity parity AND AD-vs-FD gradient parity!
    let mut scratch = ReducedScratch::default();
    let mut grad = vec![0.0; q_d.len()];
    let Outcome::Finite(clp) = post_d.eval_value_grad(&q_d, &mut grad, &mut scratch) else {
        panic!("expected finite compiled logp for direct ode_rk45");
    };
    let (_, jac) = post_d.forward_transform(&q_d).unwrap();
    let draw = post_d.reconstruct(&q_d, 0).unwrap();
    let Outcome::Finite(rlp) = RefInterpreter::new(&imp_direct.model).eval_log_density(
        &data_d,
        &ParamEnv {
            reals: draw.values,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite RefInterpreter logp for direct ode_rk45");
    };
    assert!(
        (clp - (rlp + jac)).abs() < 1e-8 * (1.0 + clp.abs()),
        "direct ode_rk45 Compiled ({clp}) != Ref+jac ({})",
        rlp + jac
    );
    let h = 1e-6_f64;
    for j in 0..q_d.len() {
        let mut qp = q_d.clone();
        let mut qm = q_d.clone();
        qp[j] += h;
        qm[j] -= h;
        let Outcome::Finite(lp_p) = post_d.eval_value(&qp, &mut scratch) else {
            panic!("+h failed");
        };
        let Outcome::Finite(lp_m) = post_d.eval_value(&qm, &mut scratch) else {
            panic!("-h failed");
        };
        let fd = (lp_p - lp_m) / (2.0 * h);
        assert!(
            (grad[j] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
            "direct ode_rk45 grad[{j}]={} != FD {fd}",
            grad[j]
        );
    }

    // 2. Ch16:b16.5 `brms` `stanvars` wrapper `LV(...)` calling `ode_rk45(ode_LV, ...)`!
    let lv_wrapper_stan = r"
functions {
  vector ode_LV(real t, vector y, vector theta) {
    vector[2] dydt;
    dydt[1] = (theta[1] - theta[2] * y[2]) * y[1];
    dydt[2] = (theta[3] * y[1] - theta[4]) * y[2];
    return dydt;
  }
  real LV(real t, real Hare0, real Lynx0, real brHare, real mrHare, real brLynx, real mrLynx, real delta) {
    vector[2] y0;
    vector[4] theta;
    array[1] vector[2] y;
    y0[1] = Hare0;
    y0[2] = Lynx0;
    theta[1] = brHare;
    theta[2] = mrHare;
    theta[3] = brLynx;
    theta[4] = mrLynx;
    y = ode_rk45(ode_LV, y0, 0, rep_array(t, 1), theta);
    return (y[1, 1] * (1 - delta) + y[1, 2] * delta);
  }
}
data {
  int<lower=1> N;
  vector<lower=0>[N] Y;
  vector<lower=0>[N] ts;
  vector[N] delta;
}
parameters {
  real<lower=0> Hare0;
  real<lower=0> Lynx0;
  real<lower=0> brHare;
  real<lower=0> mrHare;
  real<lower=0> brLynx;
  real<lower=0> mrLynx;
  real<lower=0> sigma;
}
model {
  Hare0 ~ lognormal(log(30), 0.5);
  Lynx0 ~ lognormal(log(4), 0.5);
  brHare ~ normal(0.5, 0.2);
  mrHare ~ normal(0.03, 0.02);
  brLynx ~ normal(0.03, 0.02);
  mrLynx ~ normal(0.8, 0.2);
  sigma ~ exponential(1);
  for (n in 1:N) {
    real pred = LV(ts[n], Hare0, Lynx0, brHare, mrHare, brLynx, mrLynx, delta[n]);
    Y[n] ~ lognormal(log(pred), sigma);
  }
}
";
    let imp_wrap = import(lv_wrapper_stan);
    assert!(
        imp_wrap.num_source.contains("ode_rk45(") && imp_wrap.num_source.contains("with |"),
        "expected lifted ode_rk45 closure inside LV wrapper:\n{}",
        imp_wrap.num_source
    );

    let ts_w = vec![0.5, 0.5, 1.0, 1.0];
    let delta_w = vec![0.0, 1.0, 0.0, 1.0];
    let y_w = vec![38.0, 4.8, 46.0, 6.2];
    let bound_w = BoundData::new()
        .with_dim("N", 4)
        .with_reals("Y", y_w.clone())
        .with_reals("ts", ts_w.clone())
        .with_reals("delta", delta_w.clone());
    let data_w = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("Y", y_w)
        .with_reals("ts", ts_w)
        .with_reals("delta", delta_w);

    let post_w = bind_for_data(&imp_wrap, &bound_w);
    let idx_w = layout_map(&post_w);
    let mut q_w = vec![0.0; post_w.layout().total_dim];
    q_w[idx_w["Hare0"].0] = 30.0_f64.ln();
    q_w[idx_w["Lynx0"].0] = 4.0_f64.ln();
    q_w[idx_w["brHare"].0] = 0.55_f64.ln();
    q_w[idx_w["mrHare"].0] = 0.028_f64.ln();
    q_w[idx_w["brLynx"].0] = 0.026_f64.ln();
    q_w[idx_w["mrLynx"].0] = 0.84_f64.ln();
    q_w[idx_w["sigma"].0] = 0.25_f64.ln();

    let mut grad_w = vec![0.0; q_w.len()];
    let Outcome::Finite(clp_w) = post_w.eval_value_grad(&q_w, &mut grad_w, &mut scratch) else {
        panic!("expected finite compiled logp for LV wrapper ode_rk45");
    };
    let (_, jac_w) = post_w.forward_transform(&q_w).unwrap();
    let draw_w = post_w.reconstruct(&q_w, 0).unwrap();
    let Outcome::Finite(rlp_w) = RefInterpreter::new(&imp_wrap.model).eval_log_density(
        &data_w,
        &ParamEnv {
            reals: draw_w.values,
            discrete: BTreeMap::new(),
        },
    ) else {
        panic!("expected finite RefInterpreter logp for LV wrapper ode_rk45");
    };
    assert!(
        (clp_w - (rlp_w + jac_w)).abs() < 1e-8 * (1.0 + clp_w.abs()),
        "LV wrapper ode_rk45 Compiled ({clp_w}) != Ref+jac ({})",
        rlp_w + jac_w
    );
    for j in 0..q_w.len() {
        let mut qp = q_w.clone();
        let mut qm = q_w.clone();
        qp[j] += h;
        qm[j] -= h;
        let Outcome::Finite(lp_p) = post_w.eval_value(&qp, &mut scratch) else {
            panic!("+h failed");
        };
        let Outcome::Finite(lp_m) = post_w.eval_value(&qm, &mut scratch) else {
            panic!("-h failed");
        };
        let fd = (lp_p - lp_m) / (2.0 * h);
        assert!(
            (grad_w[j] - fd).abs() < 1e-4 * (1.0 + fd.abs()),
            "LV wrapper ode_rk45 grad[{j}]={} != FD {fd}",
            grad_w[j]
        );
    }

    // Fail-closed: `ode_rk45` referencing a non-pure RHS (with `while` loop) -> refused!
    refused(
        "functions {
           vector bad_rhs(real t, vector y) {
             while (t < 0) {}
             return y;
           }
         }
         data { int<lower=1> N; array[N] real ts; vector[2] y0; }
         parameters { real sigma; }
         transformed parameters { array[N] vector[2] sol = ode_rk45(bad_rhs, y0, 0.0, ts); }
         model { sigma ~ std_normal(); }",
    );
}

// ============================================================================
// 7. R1 Review Regression & Coverage Tests
//    - P1: inner/outer `_lupdf`/`_lupmf` param-weight fail-closed guard
//    - P2: `~` lookup for `_lupdf`/`_lupmf`, alias consistency, expr refusal
//    - P2: `trunc_zero` never silently dropped on user-density paths
//    - P2: non-log-link ZI/hurdle, Matern 3/2 & 5/2 & Exp & Form-2 GP, `mo()` with `index[D]` & OOB
// ============================================================================

#[test]
fn user_density_lupdf_wrapper_weight_guard_tilde_and_expr_rules() {
    // P1 regression: normalized outer wrapper calling `normal_lupdf` with a parameter weight `w`
    // MUST fail closed (emitting normalized `w * normal(...)` would add `w * -0.5 * log(2*pi)`).
    let (c, ..) = refused(
        "functions {
           real my_norm_lpdf(real y, real mu, real sigma) {
             return normal_lupdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; real<lower=0> w; }
         model {
           mu ~ std_normal();
           sigma ~ exponential(1);
           w ~ exponential(1);
           target += w * my_norm_lpdf(y | mu, sigma);
         }",
    );
    assert!(c.contains("with a parameter as weight"), "got `{c}`");

    // P1 regression (nested chain): `outer_lpdf -> mid_lupdf -> normal_lpdf` with parameter weight.
    let (c, ..) = refused(
        "functions {
           real mid_lupdf(real y, real mu, real sigma) {
             return normal_lpdf(y | mu, sigma);
           }
           real outer_lpdf(real y, real mu, real sigma) {
             return mid_lupdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; real<lower=0> w; }
         model {
           mu ~ std_normal();
           sigma ~ exponential(1);
           w ~ exponential(1);
           target += w * outer_lpdf(y | mu, sigma);
         }",
    );
    assert!(c.contains("with a parameter as weight"), "got `{c}`");

    // P1/P2 regression: outer `_lupdf` alias when only `my_norm_lpdf` is defined, with param weight.
    let (c, ..) = refused(
        "functions {
           real my_norm_lpdf(real y, real mu, real sigma) {
             return normal_lpdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; real<lower=0> w; }
         model {
           mu ~ std_normal();
           sigma ~ exponential(1);
           w ~ exponential(1);
           target += w * my_norm_lupdf(y | mu, sigma);
         }",
    );
    assert!(c.contains("with a parameter as weight"), "got `{c}`");

    // P1/P2 regression: arithmetic body called via `_lupdf` alias with parameter weight.
    let (c, ..) = refused(
        "functions {
           real custom_lpdf(real y, real mu, real sigma) {
             return -log(sigma) - 0.5 * square((y - mu) / sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; real<lower=0> w; }
         model {
           mu ~ std_normal();
           sigma ~ exponential(1);
           w ~ exponential(1);
           target += w * custom_lupdf(y | mu, sigma);
         }",
    );
    assert!(c.contains("with a parameter as weight"), "got `{c}`");

    // P2 regression: unnormalized user `_lupdf`/`_lupmf` inside a model expression (`log_mix`)
    // MUST fail closed (both direct `_lupdf` definitions and aliases of `_lpdf`).
    for bad_expr in [
        "functions {
           real my_norm_lupdf(real y, real mu, real sigma) {
             return normal_lpdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; }
         model {
           mu ~ std_normal(); sigma ~ exponential(1);
           target += log_mix(0.5, my_norm_lupdf(y | mu, sigma), normal_lpdf(y | 0, 1));
         }",
        "functions {
           real my_norm_lpdf(real y, real mu, real sigma) {
             return normal_lpdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; }
         model {
           mu ~ std_normal(); sigma ~ exponential(1);
           target += log_mix(0.5, my_norm_lupdf(y | mu, sigma), normal_lpdf(y | 0, 1));
         }",
    ] {
        let (c, ..) = refused(bad_expr);
        assert!(c.contains("inside an expression"), "got `{c}`");
    }

    // And inside `generated quantities`, unnormalized `my_norm_lupdf` is rejected and omitted
    // (posterior unaffected, exact refusal reason reported in warnings).
    let gq_lupdf = import(
        "functions {
           real my_norm_lpdf(real y, real mu, real sigma) {
             return normal_lpdf(y | mu, sigma);
           }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; }
         model { mu ~ std_normal(); sigma ~ exponential(1); y ~ normal(mu, sigma); }
         generated quantities { real lp = my_norm_lupdf(y | mu, sigma); }",
    );
    assert!(
        gq_lupdf.model.emits.is_empty(),
        "expected unsupported GQ emit `lp` to be omitted"
    );
    assert!(
        gq_lupdf
            .warnings
            .iter()
            .any(|w| w.contains("my_norm_lupdf inside an expression")),
        "expected GQ refusal warning, got {:?}",
        gq_lupdf.warnings
    );

    // P2 regression: overloaded `foo_lpdf` + `foo_lupdf` MUST fail closed for both `~` and `target +=`.
    for bad_overload in [
        "functions {
           real foo_lpdf(real y, real mu, real sigma) { return normal_lpdf(y | mu, sigma); }
           real foo_lupdf(real y, real mu, real sigma) { return normal_lupdf(y | mu, sigma); }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; }
         model { mu ~ std_normal(); sigma ~ exponential(1); y ~ foo(mu, sigma); }",
        "functions {
           real foo_lpdf(real y, real mu, real sigma) { return normal_lpdf(y | mu, sigma); }
           real foo_lupdf(real y, real mu, real sigma) { return normal_lupdf(y | mu, sigma); }
         }
         data { real y; }
         parameters { real mu; real<lower=0> sigma; }
         model { mu ~ std_normal(); sigma ~ exponential(1); target += foo_lupdf(y | mu, sigma); }",
    ] {
        let (c, ..) = refused(bad_overload);
        assert!(c.contains("overloaded"), "got `{c}`");
    }

    // Positive P2: `real my_norm_lupdf(...)` works with BOTH `y ~ my_norm(mu, sigma)` AND
    // constant-weighted `target += 2.0 * my_norm_lupdf(y | mu, sigma)`, emitting warnings
    // and matching normalized logp + AD-vs-FD parity!
    let lupdf_tilde_stan = r"
functions {
  real my_norm_lupdf(real y, real mu, real sigma) {
    return normal_lupdf(y | mu, sigma);
  }
}
data { real y; }
parameters { real mu; real<lower=0> sigma; }
model {
  mu ~ std_normal();
  sigma ~ exponential(1);
  y ~ my_norm(mu, sigma);
}
";
    let imp_tilde = import(lupdf_tilde_stan);
    assert!(
        imp_tilde
            .warnings
            .iter()
            .any(|w| w.contains("drops normalizing constants")),
        "expected unnormalized warning, got {:?}",
        imp_tilde.warnings
    );
    let bound = BoundData::new().with_reals("y", vec![1.3]);
    let post_t = bind_for_data(&imp_tilde, &bound);
    let idx_t = layout_map(&post_t);
    let mut q_t = vec![0.0; post_t.layout().total_dim];
    q_t[idx_t["mu"].0] = 0.4;
    q_t[idx_t["sigma"].0] = 1.2_f64.ln();
    verify_compiled_for_data_exact_and_fd(
        &imp_tilde,
        &bound,
        &q_t,
        |qv| {
            let mu = qv[idx_t["mu"].0];
            let ls = qv[idx_t["sigma"].0];
            let s = ls.exp();
            normal_lpdf(mu, 0.0, 1.0) + exponential_lpdf(s, 1.0) + normal_lpdf(1.3, mu, s) + ls
        },
        1e-12,
    );

    // Positive P2: `real my_norm_lpdf(...)` called via constant-weighted `target += 1.5 * my_norm_lupdf(...)`.
    let lupdf_alias_stan = r"
functions {
  real my_norm_lpdf(real y, real mu, real sigma) {
    return normal_lpdf(y | mu, sigma);
  }
}
data { real y; }
parameters { real mu; real<lower=0> sigma; }
model {
  mu ~ std_normal();
  sigma ~ exponential(1);
  target += 1.5 * my_norm_lupdf(y | mu, sigma);
}
";
    let imp_alias = import(lupdf_alias_stan);
    assert!(
        imp_alias
            .warnings
            .iter()
            .any(|w| w.contains("drops normalizing constants")),
        "expected unnormalized warning, got {:?}",
        imp_alias.warnings
    );
    let post_a = bind_for_data(&imp_alias, &bound);
    let idx_a = layout_map(&post_a);
    let mut q_a = vec![0.0; post_a.layout().total_dim];
    q_a[idx_a["mu"].0] = 0.4;
    q_a[idx_a["sigma"].0] = 1.2_f64.ln();
    verify_compiled_for_data_exact_and_fd(
        &imp_alias,
        &bound,
        &q_a,
        |qv| {
            let mu = qv[idx_a["mu"].0];
            let ls = qv[idx_a["sigma"].0];
            let s = ls.exp();
            normal_lpdf(mu, 0.0, 1.0)
                + exponential_lpdf(s, 1.0)
                + 1.5 * normal_lpdf(1.3, mu, s)
                + ls
        },
        1e-12,
    );
}

#[test]
fn user_density_trunc_zero_never_silently_dropped() {
    // Shadowing `normal_lpdf` with a custom arithmetic body paired with `- 1 * normal_lccdf(0 | mu, 2.5)`
    // (parameter `mu`) MUST NOT fold `trunc_zero` or silently drop `- normal_lccdf(...)` — it fails closed!
    let (c, ..) = refused(
        "functions {
           real normal_lpdf(real y, real mu, real sigma) {
             return -log(sigma) - 0.5 * square((y - mu) / sigma);
           }
         }
         parameters {
           real mu;
           real<lower=0> sigma;
         }
         model {
           mu ~ std_normal();
           target += normal_lpdf(sigma | mu, 2.5) - 1 * normal_lccdf(0 | mu, 2.5);
         }",
    );
    assert!(c.contains("subtracted normal_lccdf"), "got `{c}`");

    // When `loc == 0`, shadowing `normal_lpdf` MUST NOT spuriously fold into `half_normal`
    // (which would add `+ln(2)`). The standalone `- 1 * normal_lccdf(0 | 0, 2.5)` is a pure constant
    // `-(-ln(2))` dropped with a warning, leaving exact custom `normal_lpdf(sigma | 0, 2.5)`.
    let shadow_zero_stan = r"
functions {
  real normal_lpdf(real y, real mu, real sigma) {
    return -log(sigma) - 0.5 * square((y - mu) / sigma);
  }
}
parameters {
  real<lower=0> sigma;
}
model {
  target += normal_lpdf(sigma | 0.0, 2.5) - 1 * normal_lccdf(0 | 0.0, 2.5);
}
";
    let imp = import(shadow_zero_stan);
    assert!(
        !imp.num_source.contains("half_normal"),
        "shadowed normal_lpdf must not fold to half_normal:\n{}",
        imp.num_source
    );
    let bound = BoundData::new();
    let post = bind_for_data(&imp, &bound);
    let idx = layout_map(&post);
    let mut q = vec![0.0; post.layout().total_dim];
    q[idx["sigma"].0] = 1.4_f64.ln();
    verify_compiled_for_data_exact_and_fd(
        &imp,
        &bound,
        &q,
        |qv| {
            let ls = qv[idx["sigma"].0];
            let s = ls.exp();
            -(2.5_f64.ln()) - 0.5 * (s / 2.5).powi(2) + ls
        },
        1e-12,
    );
}

#[test]
fn brms_zero_inflated_and_hurdle_identity_link_exact_parity() {
    let ys = vec![0_i64, 1, 0, 4, 2, 0];
    let n = ys.len();
    let bound = BoundData::new().with_dim("N", n).with_ints("Y", ys.clone());

    // 1. `zero_inflated_poisson_lpmf(y | lambda, zi)` (identity count + prob link)
    let zip_id = r"
functions {
  real zero_inflated_poisson_lpmf(int y, real lambda, real zi) {
    if (y == 0) {
      return log_sum_exp(bernoulli_lpmf(1 | zi), bernoulli_lpmf(0 | zi) + poisson_lpmf(0 | lambda));
    } else {
      return bernoulli_lpmf(0 | zi) + poisson_lpmf(y | lambda);
    }
  }
}
data { int<lower=1> N; array[N] int Y; }
parameters { real<lower=0> lambda; real<lower=0, upper=1> zi; }
model {
  lambda ~ exponential(1);
  zi ~ beta(2, 2);
  for (n in 1:N) target += zero_inflated_poisson_lpmf(Y[n] | lambda, zi);
}
";
    let imp_zip = import(zip_id);
    assert!(
        imp_zip.num_source.contains("zero_inflated_poisson("),
        "{}",
        imp_zip.num_source
    );
    let post_zip = bind_for_data(&imp_zip, &bound);
    let idx_zip = layout_map(&post_zip);
    let mut q_zip = vec![0.0; post_zip.layout().total_dim];
    q_zip[idx_zip["lambda"].0] = 2.1_f64.ln();
    q_zip[idx_zip["zi"].0] = -0.6;
    verify_compiled_for_data_exact_and_fd(
        &imp_zip,
        &bound,
        &q_zip,
        |qv| {
            let ll = qv[idx_zip["lambda"].0];
            let lam = ll.exp();
            let u = qv[idx_zip["zi"].0];
            let zi = sigmoid(u);
            let jac_zi = zi.ln() + (1.0 - zi).ln();
            let mut lp = exponential_lpdf(lam, 1.0) + beta_lpdf(zi, 2.0, 2.0) + ll + jac_zi;
            for &y in &ys {
                lp += if y == 0 {
                    log_add_exp(zi.ln(), (1.0 - zi).ln() + poisson_lpmf(0, lam))
                } else {
                    (1.0 - zi).ln() + poisson_lpmf(y, lam)
                };
            }
            lp
        },
        1e-12,
    );

    // 2. `zero_inflated_neg_binomial_lpmf(y | mu, phi, zi)` (identity count + prob link)
    let zinb_id = r"
functions {
  real zero_inflated_neg_binomial_lpmf(int y, real mu, real phi, real zi) {
    if (y == 0) {
      return log_sum_exp(bernoulli_lpmf(1 | zi), bernoulli_lpmf(0 | zi) + neg_binomial_2_lpmf(0 | mu, phi));
    } else {
      return bernoulli_lpmf(0 | zi) + neg_binomial_2_lpmf(y | mu, phi);
    }
  }
}
data { int<lower=1> N; array[N] int Y; }
parameters { real<lower=0> mu; real<lower=0> phi; real<lower=0, upper=1> zi; }
model {
  mu ~ exponential(1);
  phi ~ exponential(1);
  zi ~ beta(2, 2);
  for (n in 1:N) target += zero_inflated_neg_binomial_lpmf(Y[n] | mu, phi, zi);
}
";
    let imp_zinb = import(zinb_id);
    assert!(
        imp_zinb.num_source.contains("zero_inflated_neg_binomial("),
        "{}",
        imp_zinb.num_source
    );
    let post_zinb = bind_for_data(&imp_zinb, &bound);
    let idx_zinb = layout_map(&post_zinb);
    let mut q_zinb = vec![0.0; post_zinb.layout().total_dim];
    q_zinb[idx_zinb["mu"].0] = 2.4_f64.ln();
    q_zinb[idx_zinb["phi"].0] = 1.7_f64.ln();
    q_zinb[idx_zinb["zi"].0] = -0.5;
    verify_compiled_for_data_exact_and_fd(
        &imp_zinb,
        &bound,
        &q_zinb,
        |qv| {
            let lm = qv[idx_zinb["mu"].0];
            let mu = lm.exp();
            let lp_phi = qv[idx_zinb["phi"].0];
            let phi = lp_phi.exp();
            let u = qv[idx_zinb["zi"].0];
            let zi = sigmoid(u);
            let jac_zi = zi.ln() + (1.0 - zi).ln();
            let mut lp = exponential_lpdf(mu, 1.0)
                + exponential_lpdf(phi, 1.0)
                + beta_lpdf(zi, 2.0, 2.0)
                + lm
                + lp_phi
                + jac_zi;
            for &y in &ys {
                lp += if y == 0 {
                    log_add_exp(zi.ln(), (1.0 - zi).ln() + nb2_lpmf(0, mu, phi))
                } else {
                    (1.0 - zi).ln() + nb2_lpmf(y, mu, phi)
                };
            }
            lp
        },
        1e-12,
    );

    // 3. `hurdle_poisson_lpmf(y | lambda, hu)` (identity count + prob link)
    let hp_id = r"
functions {
  real hurdle_poisson_lpmf(int y, real lambda, real hu) {
    if (y == 0) {
      return bernoulli_lpmf(1 | hu);
    } else {
      return bernoulli_lpmf(0 | hu) + poisson_lpmf(y | lambda) - log1m_exp(-lambda);
    }
  }
}
data { int<lower=1> N; array[N] int Y; }
parameters { real<lower=0> lambda; real<lower=0, upper=1> hu; }
model {
  lambda ~ exponential(1);
  hu ~ beta(2, 2);
  for (n in 1:N) target += hurdle_poisson_lpmf(Y[n] | lambda, hu);
}
";
    let imp_hp = import(hp_id);
    assert!(
        imp_hp.num_source.contains("hurdle_poisson("),
        "{}",
        imp_hp.num_source
    );
    let post_hp = bind_for_data(&imp_hp, &bound);
    let idx_hp = layout_map(&post_hp);
    let mut q_hp = vec![0.0; post_hp.layout().total_dim];
    q_hp[idx_hp["lambda"].0] = 1.9_f64.ln();
    q_hp[idx_hp["hu"].0] = 0.25;
    verify_compiled_for_data_exact_and_fd(
        &imp_hp,
        &bound,
        &q_hp,
        |qv| {
            let ll = qv[idx_hp["lambda"].0];
            let lam = ll.exp();
            let u = qv[idx_hp["hu"].0];
            let hu = sigmoid(u);
            let jac_hu = hu.ln() + (1.0 - hu).ln();
            let mut lp = exponential_lpdf(lam, 1.0) + beta_lpdf(hu, 2.0, 2.0) + ll + jac_hu;
            let trunc = (-(-lam).exp_m1()).ln();
            for &y in &ys {
                lp += if y == 0 {
                    hu.ln()
                } else {
                    (1.0 - hu).ln() + poisson_lpmf(y, lam) - trunc
                };
            }
            lp
        },
        1e-12,
    );

    // 4. `hurdle_neg_binomial_lpmf(y | mu, phi, hu)` (identity count + prob link)
    let hnb_id = r"
functions {
  real hurdle_neg_binomial_lpmf(int y, real mu, real phi, real hu) {
    if (y == 0) {
      return bernoulli_lpmf(1 | hu);
    } else {
      return bernoulli_lpmf(0 | hu) + neg_binomial_2_lpmf(y | mu, phi) - log1m((phi / (mu + phi)) ^ phi);
    }
  }
}
data { int<lower=1> N; array[N] int Y; }
parameters { real<lower=0> mu; real<lower=0> phi; real<lower=0, upper=1> hu; }
model {
  mu ~ exponential(1);
  phi ~ exponential(1);
  hu ~ beta(2, 2);
  for (n in 1:N) target += hurdle_neg_binomial_lpmf(Y[n] | mu, phi, hu);
}
";
    let imp_hnb = import(hnb_id);
    assert!(
        imp_hnb.num_source.contains("hurdle_neg_binomial("),
        "{}",
        imp_hnb.num_source
    );
    let post_hnb = bind_for_data(&imp_hnb, &bound);
    let idx_hnb = layout_map(&post_hnb);
    let mut q_hnb = vec![0.0; post_hnb.layout().total_dim];
    q_hnb[idx_hnb["mu"].0] = 2.2_f64.ln();
    q_hnb[idx_hnb["phi"].0] = 1.6_f64.ln();
    q_hnb[idx_hnb["hu"].0] = -0.35;
    verify_compiled_for_data_exact_and_fd(
        &imp_hnb,
        &bound,
        &q_hnb,
        |qv| {
            let lm = qv[idx_hnb["mu"].0];
            let mu = lm.exp();
            let lp_phi = qv[idx_hnb["phi"].0];
            let phi = lp_phi.exp();
            let u = qv[idx_hnb["hu"].0];
            let hu = sigmoid(u);
            let jac_hu = hu.ln() + (1.0 - hu).ln();
            let mut lp = exponential_lpdf(mu, 1.0)
                + exponential_lpdf(phi, 1.0)
                + beta_lpdf(hu, 2.0, 2.0)
                + lm
                + lp_phi
                + jac_hu;
            let p0 = (phi / (mu + phi)).powf(phi);
            let trunc = (-p0).ln_1p();
            for &y in &ys {
                lp += if y == 0 {
                    hu.ln()
                } else {
                    (1.0 - hu).ln() + nb2_lpmf(y, mu, phi) - trunc
                };
            }
            lp
        },
        1e-12,
    );
}

#[test]
fn brms_gp_matern32_matern52_exponential_and_form2_exact_parity() {
    type KernelEvalFn = fn(f64, f64, f64) -> f64;
    let n = 4usize;
    let x_gp = vec![0.0, 0.7, 1.5, 2.4];
    let y = vec![0.5, 1.1, -0.3, 0.8];
    let zgp_init = [0.3, -0.5, 0.7, -0.2];
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("Y", y.clone())
        .with_reals("Xgp", x_gp.clone());

    let cases: [(&str, &str, &str, KernelEvalFn); 3] = [
        (
            "gp_matern32",
            "gp_matern32_cov",
            "matern32(",
            |r, sd, ell| {
                let s = 3.0_f64.sqrt() * r / ell;
                sd * sd * (1.0 + s) * (-s).exp()
            },
        ),
        (
            "gp_matern52",
            "gp_matern52_cov",
            "matern52(",
            |r, sd, ell| {
                let s = 5.0_f64.sqrt() * r / ell;
                sd * sd * (1.0 + s + s * s / 3.0) * (-s).exp()
            },
        ),
        (
            "gp_exponential",
            "gp_exponential_cov",
            "ou(",
            |r, sd, ell| sd * sd * (-r / ell).exp(),
        ),
    ];

    for (helper_name, cov_fn, expected_num_kernel, kernel_eval) in cases {
        let stan = format!(
            "functions {{
               vector {helper_name}(data array[] real x, real sdgp, vector lscale, vector zgp) {{
                 int Dls = rows(lscale);
                 int N = size(x);
                 matrix[N, N] cov;
                 if (Dls == 1) {{
                   cov = {cov_fn}(x, sdgp, lscale[1]);
                 }} else {{
                   cov = {cov_fn}(x[, 1], sdgp, lscale[1]);
                   for (d in 2:Dls) {{
                     cov = cov .* {cov_fn}(x[, d], 1, lscale[d]);
                   }}
                 }}
                 for (n in 1:N) {{
                   cov[n, n] += 1e-12;
                 }}
                 return cholesky_decompose(cov) * zgp;
               }}
             }}
             data {{ int<lower=1> N; vector[N] Y; array[N] real Xgp; }}
             parameters {{ real<lower=0> sigma; real<lower=0> sdgp; vector<lower=0>[1] lscale; vector[N] zgp; }}
             model {{
               sigma ~ exponential(1);
               sdgp ~ exponential(1);
               lscale ~ exponential(1);
               zgp ~ std_normal();
               vector[N] f = {helper_name}(Xgp, sdgp, lscale, zgp);
               Y ~ normal(f, sigma);
             }}"
        );
        let imp = import(&stan);
        assert!(
            imp.num_source.contains(expected_num_kernel),
            "expected `{expected_num_kernel}` for {helper_name}:\n{}",
            imp.num_source
        );
        let post = bind_for_data(&imp, &bound);
        let idx = layout_map(&post);
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx["sigma"].0] = 0.7_f64.ln();
        q[idx["sdgp"].0] = 1.1_f64.ln();
        q[idx["lscale"].0] = 1.3_f64.ln();
        q[idx["zgp"].0..idx["zgp"].0 + n].copy_from_slice(&zgp_init);

        verify_compiled_for_data_exact_and_fd(
            &imp,
            &bound,
            &q,
            |qv| {
                let ls = qv[idx["sigma"].0];
                let s = ls.exp();
                let lsd = qv[idx["sdgp"].0];
                let sd = lsd.exp();
                let ll = qv[idx["lscale"].0];
                let ell = ll.exp();
                let z = &qv[idx["zgp"].0..idx["zgp"].0 + n];
                let mut cov = vec![0.0; n * n];
                for i in 0..n {
                    for j in 0..n {
                        let r = (x_gp[i] - x_gp[j]).abs();
                        cov[i * n + j] = kernel_eval(r, sd, ell);
                        if i == j {
                            cov[i * n + j] += 1e-12;
                        }
                    }
                }
                cholesky_in_place(&mut cov, n).expect("SPD");
                let mut f = vec![0.0; n];
                for i in 0..n {
                    for j in 0..=i {
                        f[i] += cov[i * n + j] * z[j];
                    }
                }
                let mut lp = exponential_lpdf(s, 1.0)
                    + exponential_lpdf(sd, 1.0)
                    + exponential_lpdf(ell, 1.0)
                    + ls
                    + lsd
                    + ll;
                for i in 0..n {
                    lp += normal_lpdf(z[i], 0.0, 1.0) + normal_lpdf(y[i], f[i], s);
                }
                lp
            },
            1e-11,
        );
    }

    // Form-2 simplified isotropic GP helper (with `for (n in 1:N) cov[n, n] += 1e-10;` jitter loop,
    // which requires the Form-2 structural verifier because of the loop).
    let form2_stan = r"
functions {
  vector gp_simple(data array[] real x, real sdgp, vector lscale, vector zgp) {
    int N = size(x);
    matrix[N, N] cov = gp_exp_quad_cov(x, sdgp, lscale[1]);
    for (n in 1:N) {
      cov[n, n] += 1e-10;
    }
    return cholesky_decompose(cov) * zgp;
  }
}
data { int<lower=1> N; vector[N] Y; array[N] real Xgp; }
parameters { real<lower=0> sigma; real<lower=0> sdgp; vector<lower=0>[1] lscale; vector[N] zgp; }
model {
  sigma ~ exponential(1);
  sdgp ~ exponential(1);
  lscale ~ exponential(1);
  zgp ~ std_normal();
  vector[N] f = gp_simple(Xgp, sdgp, lscale, zgp);
  Y ~ normal(f, sigma);
}
";
    let imp_f2 = import(form2_stan);
    assert!(
        imp_f2.num_source.contains("cholesky(rbf("),
        "expected cholesky(rbf(...)):\n{}",
        imp_f2.num_source
    );
    // Also verify Form-2 with `cov = add_diag(cov, 1e-10);` (and confirm that replacing
    // `cholesky_decompose(cov) * zgp` with `cov * zgp` is NOT misclassified as a GP helper:
    // it pure-inlines faithfully without `cholesky`).
    let form2_add_diag = form2_stan.replace(
        "for (n in 1:N) {\n      cov[n, n] += 1e-10;\n    }",
        "cov = add_diag(cov, 1e-10);",
    );
    let imp_f2_ad = import(&form2_add_diag);
    assert!(
        imp_f2_ad.num_source.contains("cholesky(rbf("),
        "expected cholesky(rbf(...)) for add_diag Form-2:\n{}",
        imp_f2_ad.num_source
    );
    let imp_f2_no_chol_pure = import(
        &form2_add_diag.replace("return cholesky_decompose(cov) * zgp;", "return cov * zgp;"),
    );
    assert!(
        !imp_f2_no_chol_pure.num_source.contains("cholesky("),
        "mutated straight-line GP body must not be misclassified as cholesky GP helper:\n{}",
        imp_f2_no_chol_pure.num_source
    );
    let post_f2 = bind_for_data(&imp_f2, &bound);
    let idx_f2 = layout_map(&post_f2);
    let mut q_f2 = vec![0.0; post_f2.layout().total_dim];
    q_f2[idx_f2["sigma"].0] = 0.7_f64.ln();
    q_f2[idx_f2["sdgp"].0] = 1.1_f64.ln();
    q_f2[idx_f2["lscale"].0] = 1.3_f64.ln();
    q_f2[idx_f2["zgp"].0..idx_f2["zgp"].0 + n].copy_from_slice(&zgp_init);
    verify_compiled_for_data_exact_and_fd(
        &imp_f2,
        &bound,
        &q_f2,
        |qv| {
            let ls = qv[idx_f2["sigma"].0];
            let s = ls.exp();
            let lsd = qv[idx_f2["sdgp"].0];
            let sd = lsd.exp();
            let ll = qv[idx_f2["lscale"].0];
            let ell = ll.exp();
            let z = &qv[idx_f2["zgp"].0..idx_f2["zgp"].0 + n];
            let mut cov = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    let dx = x_gp[i] - x_gp[j];
                    cov[i * n + j] = sd * sd * (-0.5 * dx * dx / (ell * ell)).exp();
                    if i == j {
                        cov[i * n + j] += 1e-10;
                    }
                }
            }
            cholesky_in_place(&mut cov, n).expect("SPD");
            let mut f = vec![0.0; n];
            for i in 0..n {
                for j in 0..=i {
                    f[i] += cov[i * n + j] * z[j];
                }
            }
            let mut lp = exponential_lpdf(s, 1.0)
                + exponential_lpdf(sd, 1.0)
                + exponential_lpdf(ell, 1.0)
                + ls
                + lsd
                + ll;
            for i in 0..n {
                lp += normal_lpdf(z[i], 0.0, 1.0) + normal_lpdf(y[i], f[i], s);
            }
            lp
        },
        1e-11,
    );

    // Mutated Form-2 (with jitter loop) negative controls MUST fail closed!
    for bad_f2 in [
        // Missing `cholesky_decompose`
        form2_stan.replace("return cholesky_decompose(cov) * zgp;", "return cov * zgp;"),
        // Non-positive jitter `0.0`
        form2_stan.replace("cov[n, n] += 1e-10;", "cov[n, n] += 0.0;"),
        // Wrong length-scale index `lscale[2]`
        form2_stan.replace("lscale[1]", "lscale[2]"),
        // ARD `vector<lower=0>[2] lscale` passed to isotropic-only Form-2 helper
        form2_stan.replace("vector<lower=0>[1] lscale", "vector<lower=0>[2] lscale"),
    ] {
        refused(&bad_f2);
    }
}

#[test]
fn brms_mo_with_index_type_and_negative_oob_behavior() {
    // `Xmo` is used BOTH as a 1-based array index `alpha[Xmo[n]]` (so `.num` types it as
    // `index[D][N]`, storing 0-based `0..D-1`) AND inside `mo(simo, Xmo[n])`!
    let mo_index_stan = r"
functions {
  real mo(vector scale, int i) {
    if (i == 0) {
      return 0;
    } else {
      return rows(scale) * sum(scale[1:i]);
    }
  }
}
data {
  int<lower=1> N;
  int<lower=1> D;
  vector[N] Y;
  array[N] int<lower=1, upper=D> Xmo;
  vector[D] con;
}
parameters {
  vector[D] alpha;
  real bsp;
  simplex[D] simo;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 1);
  bsp ~ normal(0, 1);
  simo ~ dirichlet(con);
  sigma ~ exponential(1);
  for (n in 1:N) {
    Y[n] ~ normal(alpha[Xmo[n]] + bsp * mo(simo, Xmo[n]), sigma);
  }
}
";
    let imp = import(mo_index_stan);
    assert!(
        imp.num_source.contains("Xmo: index[D][N]"),
        "expected Xmo to be typed as `index[D][N]`:\n{}",
        imp.num_source
    );

    let d = 3usize;
    // In `.num`, `index[D]` is stored 0-based (representing Stan 1-based `1, 2, 3, 1, 3`).
    let xmo_0based = vec![0_i64, 1, 2, 0, 2];
    let y = vec![0.4, 1.3, 2.2, 0.2, 2.5];
    let con = vec![2.0; d];
    let n = xmo_0based.len();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("D", d)
        .with_reals("Y", y.clone())
        .with_ints("Xmo", xmo_0based.clone())
        .with_reals("con", con.clone());

    let post = bind_for_data(&imp, &bound);
    let idx = layout_map(&post);
    let mut q = vec![0.0; post.layout().total_dim];
    q[idx["alpha"].0] = 0.2;
    q[idx["alpha"].0 + 1] = -0.3;
    q[idx["alpha"].0 + 2] = 0.5;
    q[idx["bsp"].0] = 0.7;
    q[idx["simo"].0] = -0.3;
    q[idx["simo"].0 + 1] = 0.4;
    q[idx["sigma"].0] = 0.8_f64.ln();

    verify_compiled_for_data_exact_and_fd(
        &imp,
        &bound,
        &q,
        |qv| {
            let (_, jac) = post.forward_transform(qv).expect("forward_transform");
            let draw = post.reconstruct(qv, 0).expect("reconstruct");
            let alpha = &draw.values["alpha"];
            let bsp = draw.values["bsp"][0];
            let simo = &draw.values["simo"];
            let sigma = draw.values["sigma"][0];
            let dir_norm =
                lgamma(con.iter().sum::<f64>()) - con.iter().map(|&c| lgamma(c)).sum::<f64>();
            let dir_core: f64 = con
                .iter()
                .zip(simo)
                .map(|(&c, &p)| (c - 1.0) * p.ln())
                .sum();
            let mut lp = normal_lpdf(bsp, 0.0, 1.0)
                + dir_norm
                + dir_core
                + exponential_lpdf(sigma, 1.0)
                + jac;
            for &a in alpha {
                lp += normal_lpdf(a, 0.0, 1.0);
            }
            #[allow(clippy::cast_precision_loss)]
            let df = d as f64;
            for row in 0..n {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
                let idx0 = xmo_0based[row] as usize;
                // Stan 1-based index is `idx0 + 1`, so `sum(simo[1:(idx0 + 1)])`.
                let mo_val = df * simo[..=idx0].iter().sum::<f64>();
                lp += normal_lpdf(y[row], alpha[idx0] + bsp * mo_val, sigma);
            }
            lp
        },
        1e-12,
    );

    // Negative constant index `mo(s, -1)` MUST fail closed at import time!
    let (c, ..) = refused(
        "functions {
           real mo(vector scale, int i) {
             if (i == 0) { return 0; } else { return rows(scale) * sum(scale[1:i]); }
           }
         }
         data { int<lower=1> D; real y; }
         parameters { simplex[D] s; }
         model { s ~ dirichlet(rep_vector(1, D)); y ~ normal(mo(s, -1), 1); }",
    );
    assert!(c.contains("negative index -1 in mo"), "got `{c}`");

    // Runtime negative (`-1`) and out-of-bounds (`D + 1 = 4`) indices on integer-data `Xmo_1`
    // MUST NOT silently produce a bogus finite log-density!
    let mo_runtime_stan = r"
functions {
  real mo(vector scale, int i) {
    if (i == 0) { return 0; } else { return rows(scale) * sum(scale[1:i]); }
  }
}
data { int<lower=1> N; int<lower=1> D; vector[N] Y; array[N] int Xmo_1; }
parameters { simplex[D] s; }
model {
  s ~ dirichlet(rep_vector(1, D));
  for (n in 1:N) Y[n] ~ normal(mo(s, Xmo_1[n]), 1);
}
";
    let imp_rt = import(mo_runtime_stan);
    for bad_xmo in [vec![-1_i64], vec![4_i64]] {
        let data_bad = DataEnv::new()
            .with_dim("N", 1)
            .with_dim("D", 3)
            .with_reals("Y", vec![0.5])
            .with_ints("Xmo_1", bad_xmo.clone());
        let outcome = RefInterpreter::new(&imp_rt.model).eval_log_density(
            &data_bad,
            &ParamEnv::new().with_reals("s", vec![0.2, 0.3, 0.5]),
        );
        assert!(
            !matches!(outcome, Outcome::Finite(_)),
            "expected non-finite/error outcome for OOB Xmo_1={bad_xmo:?}, got {outcome:?}"
        );
    }
}
