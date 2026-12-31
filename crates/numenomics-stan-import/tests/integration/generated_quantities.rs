//! Comprehensive tests for lifting Stan `generated quantities` cleanly onto
//! declarative `.num` `emit` (derived summaries, pointwise `log_lik`, declarative
//! `*_rng`, block-scope collision avoidance, and explicit fail-closed boundaries).

#![allow(clippy::too_many_lines, clippy::cast_precision_loss)]

use crate::common::{assert_same_density, import, refused};
use numenomics_model::{DistFamily, Outcome, SourceSpan};
use numenomics_ref::math::{
    dirichlet_logp, dirichlet_multinomial_logp, multinomial_logp, scalar_dist_logp,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};

fn eval_emit_vec(
    imported: &numenomics_stan_import::ImportedStan,
    data: &DataEnv,
    params: &ParamEnv,
    name: &str,
) -> Vec<f64> {
    let mut emits = RefInterpreter::new(&imported.model)
        .eval_emits(data, params)
        .unwrap_or_else(|e| panic!("eval_emits failed: {e:?}\n{}", imported.num_source));
    emits
        .remove(name)
        .unwrap_or_else(|| panic!("missing emit `{name}` in\n{}", imported.num_source))
}

fn assert_close_slice(got: &[f64], want: &[f64], tol: f64, label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * (1.0 + w.abs()),
            "{label}[{i}]: got {g:.15}, want {w:.15}, diff = {:.3e}",
            (g - w).abs()
        );
    }
}

fn exact_scalar_logp(family: DistFamily, x: f64, args: &[f64]) -> f64 {
    match scalar_dist_logp(family, x, args, SourceSpan::SYNTHETIC) {
        Outcome::Finite(v) => v,
        other => panic!("unexpected outcome for {family:?}({x}, {args:?}): {other:?}"),
    }
}

#[test]
fn gq_derived_summaries_and_model_local_name_collision_keep_exact_parity() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
parameters {
  vector[K] beta;
  real<lower=0> sigma;
}
model {
  // Model-local `mu` shares its name with a `generated quantities` output (legal in Stan!).
  vector[N] mu = X * beta;
  beta ~ normal(0, 2);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
generated quantities {
  vector[N] mu = X * beta;
  real beta_diff = beta[1] - beta[2];
  vector[N] log_lik;
  for (n in 1:N) {
    log_lik[n] = normal_lpdf(y[n] | mu[n], sigma);
  }
  real total_log_lik = sum(log_lik);
}
";
    let imported = import(stan);
    assert!(
        imported.warnings.is_empty(),
        "unexpected warnings: {:?}\n{}",
        imported.warnings,
        imported.num_source
    );
    assert!(
        imported.num_source.contains("emit mu = X @ beta"),
        "expected `emit mu = X @ beta` in\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("emit beta_diff ="),
        "expected `emit beta_diff` in\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("emit log_lik ="),
        "expected `emit log_lik` in\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("emit total_log_lik ="),
        "expected `emit total_log_lik` in\n{}",
        imported.num_source
    );
    // Vectorized `log_lik` must NOT turn exchangeable `N` into `seq N`.
    assert!(
        !imported.num_source.contains("seq N"),
        "log_lik must not force `seq N`:\n{}",
        imported.num_source
    );

    let x = vec![1.0, -0.5, 1.0, 0.8, 1.0, 1.5, 1.0, -1.2];
    let y = vec![0.4, 1.9, 3.1, -0.7];
    let beta = vec![1.2, 0.75];
    let sigma = 0.85;
    let data = DataEnv::new()
        .with_dim("N", 4)
        .with_dim("K", 2)
        .with_reals("X", x.clone())
        .with_reals("y", y.clone());
    let params = ParamEnv::new()
        .with_reals("beta", beta.clone())
        .with_real("sigma", sigma);

    let expected_mu: Vec<f64> = (0..4)
        .map(|i| x[2 * i] * beta[0] + x[2 * i + 1] * beta[1])
        .collect();
    let expected_ll: Vec<f64> = (0..4)
        .map(|i| exact_scalar_logp(DistFamily::Normal, y[i], &[expected_mu[i], sigma]))
        .collect();
    let expected_total: f64 = expected_ll.iter().sum();

    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "mu"),
        &expected_mu,
        1e-12,
        "mu",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "beta_diff"),
        &[beta[0] - beta[1]],
        1e-12,
        "beta_diff",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "log_lik"),
        &expected_ll,
        1e-12,
        "log_lik",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "total_log_lik"),
        &[expected_total],
        1e-12,
        "total_log_lik",
    );
}

#[test]
fn gq_pointwise_log_lik_continuous_families_match_exact_lpdf() {
    let stan = r"
data {
  int<lower=1> N;
  // Deliberately omit `<lower=0>` on positive data `y` to verify GQ accepts data outcomes.
  vector[N] y;
  vector[N] u;
  int<lower=1> K;
  simplex[K] y_simp;
}
parameters {
  real mu;
  real<lower=0> sigma;
  real<lower=0> alpha;
  real<lower=0> beta_p;
  real<lower=0> nu;
  vector<lower=0>[K] dir_alpha;
}
model {
  mu ~ normal(0, 2);
  sigma ~ exponential(1);
  alpha ~ gamma(2, 1);
  beta_p ~ gamma(2, 1);
  nu ~ gamma(4, 1);
  dir_alpha ~ gamma(2, 1);
  y ~ lognormal(mu, sigma);
}
generated quantities {
  vector[N] ll_lognormal;
  vector[N] ll_weibull;
  vector[N] ll_frechet;
  vector[N] ll_pareto;
  vector[N] ll_scaled_inv_chi_sq;
  vector[N] ll_gamma;
  vector[N] ll_beta;
  vector[N] ll_student_t;
  vector[N] ll_uniform;
  for (n in 1:N) {
    ll_lognormal[n] = lognormal_lpdf(y[n] | mu, sigma);
    ll_weibull[n] = weibull_lpdf(y[n] | alpha, sigma);
    ll_frechet[n] = frechet_lpdf(y[n] | alpha, sigma);
    ll_pareto[n] = pareto_lpdf(y[n] | 0.5, alpha);
    ll_scaled_inv_chi_sq[n] = scaled_inv_chi_square_lpdf(y[n] | nu, sigma);
    ll_gamma[n] = gamma_lpdf(y[n] | alpha, beta_p);
    ll_beta[n] = beta_lpdf(u[n] | alpha, beta_p);
    ll_student_t[n] = student_t_lpdf(y[n] | nu, mu, sigma);
    ll_uniform[n] = uniform_lpdf(u[n] | 0.0, 1.0);
  }
  real ll_dirichlet = dirichlet_lpdf(y_simp | dir_alpha);
}
";
    let imported = import(stan);
    assert!(
        imported.warnings.is_empty(),
        "unexpected warnings: {:?}\n{}",
        imported.warnings,
        imported.num_source
    );

    let y = vec![0.8, 1.5, 2.7];
    let u = vec![0.15, 0.55, 0.85];
    let y_simp = vec![0.2, 0.3, 0.5];
    let (mu, sigma, alpha, beta_p, nu) = (0.3, 1.2, 2.4, 1.7, 5.5);
    let dir_alpha = vec![1.5, 2.5, 3.0];

    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("K", 3)
        .with_reals("y", y.clone())
        .with_reals("u", u.clone())
        .with_reals("y_simp", y_simp.clone());
    let params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("sigma", sigma)
        .with_real("alpha", alpha)
        .with_real("beta_p", beta_p)
        .with_real("nu", nu)
        .with_reals("dir_alpha", dir_alpha.clone());

    let check = |emit_name: &str, vals: &[f64], family: DistFamily, args: &[f64]| {
        let want: Vec<f64> = vals
            .iter()
            .map(|&v| exact_scalar_logp(family, v, args))
            .collect();
        assert_close_slice(
            &eval_emit_vec(&imported, &data, &params, emit_name),
            &want,
            1e-12,
            emit_name,
        );
    };

    check("ll_lognormal", &y, DistFamily::LogNormal, &[mu, sigma]);
    check("ll_weibull", &y, DistFamily::Weibull, &[alpha, sigma]);
    check("ll_frechet", &y, DistFamily::Frechet, &[alpha, sigma]);
    check("ll_pareto", &y, DistFamily::Pareto, &[0.5, alpha]);
    check(
        "ll_scaled_inv_chi_sq",
        &y,
        DistFamily::ScaledInvChiSquare,
        &[nu, sigma],
    );
    check("ll_gamma", &y, DistFamily::Gamma, &[alpha, beta_p]);
    check("ll_beta", &u, DistFamily::Beta, &[alpha, beta_p]);
    check("ll_student_t", &y, DistFamily::StudentT, &[nu, mu, sigma]);
    check("ll_uniform", &u, DistFamily::Uniform, &[0.0, 1.0]);

    let Outcome::Finite(want_dir) = dirichlet_logp(&y_simp, &dir_alpha, SourceSpan::SYNTHETIC)
    else {
        panic!("expected finite dirichlet_logp");
    };
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_dirichlet"),
        &[want_dir],
        1e-12,
        "ll_dirichlet",
    );
}

#[test]
fn gq_pointwise_log_lik_discrete_and_glm_families_match_exact_lpmf() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> K;
  array[N] int<lower=0> y_cnt;
  array[N] int<lower=0> trials;
  array[N] int<lower=0, upper=1> y_bin;
  array[K] int<lower=0> y_multi;
  matrix[N, 2] X;
}
parameters {
  vector[2] beta;
  real intercept;
  real<lower=0> phi;
  real<lower=0> a_bb;
  real<lower=0> b_bb;
  simplex[K] probs;
  vector<lower=0>[K] dm_alpha;
}
model {
  beta ~ normal(0, 1);
  intercept ~ normal(0, 1);
  phi ~ exponential(1);
  a_bb ~ gamma(2, 1);
  b_bb ~ gamma(2, 1);
  probs ~ dirichlet(rep_vector(1, K));
  dm_alpha ~ gamma(2, 1);
  y_cnt ~ poisson_log(intercept + X * beta);
}
generated quantities {
  vector[N] eta = intercept + X * beta;
  vector[N] ll_pois;
  vector[N] ll_nb2;
  vector[N] ll_bern;
  vector[N] ll_bb;
  for (n in 1:N) {
    ll_pois[n] = poisson_log_lpmf(y_cnt[n] | eta[n]);
    ll_nb2[n] = neg_binomial_2_log_lpmf(y_cnt[n] | eta[n], phi);
    ll_bern[n] = bernoulli_logit_lpmf(y_bin[n] | eta[n]);
    ll_bb[n] = beta_binomial_lpmf(y_cnt[n] | trials[n], a_bb, b_bb);
  }
  real ll_multi = multinomial_lpmf(y_multi | probs);
  real ll_dm = dirichlet_multinomial_lpmf(y_multi | dm_alpha);
  real ll_pois_glm = poisson_log_glm_lpmf(y_cnt | X, intercept, beta);
  real ll_bern_glm = bernoulli_logit_glm_lpmf(y_bin | X, intercept, beta);
  real ll_nb2_glm = neg_binomial_2_log_glm_lpmf(y_cnt | X, intercept, beta, phi);
}
";
    let imported = import(stan);
    assert!(
        imported.warnings.is_empty(),
        "unexpected warnings: {:?}\n{}",
        imported.warnings,
        imported.num_source
    );

    let y_cnt = vec![0_i64, 2, 5];
    let trials = vec![6_i64, 6, 8];
    let y_bin = vec![0_i64, 1, 1];
    let y_multi = vec![2_i64, 5, 3];
    let x = vec![0.4, -0.3, -0.8, 0.5, 1.1, 0.2];
    let beta = vec![0.6, -0.4];
    let intercept = 0.25;
    let phi = 2.3;
    let (a_bb, b_bb) = (1.8, 2.7);
    let probs = vec![0.25, 0.45, 0.30];
    let dm_alpha = vec![1.2, 2.4, 1.8];

    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("K", 3)
        .with_ints("y_cnt", y_cnt.clone())
        .with_ints("trials", trials.clone())
        .with_ints("y_bin", y_bin.clone())
        .with_ints("y_multi", y_multi.clone())
        .with_reals("X", x.clone());
    let params = ParamEnv::new()
        .with_reals("beta", beta.clone())
        .with_real("intercept", intercept)
        .with_real("phi", phi)
        .with_real("a_bb", a_bb)
        .with_real("b_bb", b_bb)
        .with_reals("probs", probs.clone())
        .with_reals("dm_alpha", dm_alpha.clone());

    let eta: Vec<f64> = (0..3)
        .map(|i| intercept + x[2 * i] * beta[0] + x[2 * i + 1] * beta[1])
        .collect();
    let want_pois: Vec<f64> = (0..3)
        .map(|i| exact_scalar_logp(DistFamily::PoissonLog, y_cnt[i] as f64, &[eta[i]]))
        .collect();
    let want_nb2: Vec<f64> = (0..3)
        .map(|i| exact_scalar_logp(DistFamily::NegBinomial2Log, y_cnt[i] as f64, &[eta[i], phi]))
        .collect();
    let want_bern: Vec<f64> = (0..3)
        .map(|i| exact_scalar_logp(DistFamily::BernoulliLogit, y_bin[i] as f64, &[eta[i]]))
        .collect();
    let want_bb: Vec<f64> = (0..3)
        .map(|i| {
            exact_scalar_logp(
                DistFamily::BetaBinomial,
                y_cnt[i] as f64,
                &[trials[i] as f64, a_bb, b_bb],
            )
        })
        .collect();
    let Outcome::Finite(want_multi) = multinomial_logp(&y_multi, &probs, SourceSpan::SYNTHETIC)
    else {
        panic!("expected finite multinomial_logp");
    };
    let Outcome::Finite(want_dm) =
        dirichlet_multinomial_logp(&y_multi, &dm_alpha, SourceSpan::SYNTHETIC)
    else {
        panic!("expected finite dirichlet_multinomial_logp");
    };

    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_pois"),
        &want_pois,
        1e-12,
        "ll_pois",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_nb2"),
        &want_nb2,
        1e-12,
        "ll_nb2",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_bern"),
        &want_bern,
        1e-12,
        "ll_bern",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_bb"),
        &want_bb,
        1e-12,
        "ll_bb",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_multi"),
        &[want_multi],
        1e-12,
        "ll_multi",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_dm"),
        &[want_dm],
        1e-12,
        "ll_dm",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_pois_glm"),
        &[want_pois.iter().sum()],
        1e-12,
        "ll_pois_glm",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_bern_glm"),
        &[want_bern.iter().sum()],
        1e-12,
        "ll_bern_glm",
    );
    assert_close_slice(
        &eval_emit_vec(&imported, &data, &params, "ll_nb2_glm"),
        &[want_nb2.iter().sum()],
        1e-12,
        "ll_nb2_glm",
    );
}

#[test]
fn gq_lifts_declarative_rng_and_joint_log_lik_and_y_rep_loops() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> K;
  vector[N] x;
  vector[N] y;
  cov_matrix[K] Sigma;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
  simplex[K] theta;
  ordered[K] cuts;
  vector[K] mv_mu;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 2);
  sigma ~ exponential(1);
  mv_mu ~ std_normal();
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  vector[N] log_lik;
  vector[N] y_rep;
  for (n in 1:N) {
    real mu_n = alpha + beta * x[n];
    log_lik[n] = normal_lpdf(y[n] | mu_n, sigma);
    y_rep[n] = normal_rng(mu_n, sigma);
  }
  vector[K] mv_rep = multi_normal_rng(mv_mu, Sigma);
  array[K] int multi_rep = multinomial_rng(theta, 20);
  matrix[K, K] L_rep = lkj_corr_cholesky_rng(K, 2.0);
  int cat_rep = categorical_rng(theta);
  int ord_rep = ordered_logistic_rng(alpha, cuts);
  real z_std = std_normal_rng();
  real exg_rep = exp_mod_normal_rng(alpha, sigma, 2.0);
}
";
    let imported = import(stan);
    let num = &imported.num_source;
    assert!(
        num.contains("emit log_lik ="),
        "expected emit log_lik in\n{num}"
    );
    assert!(
        num.contains("emit y_rep = normal_rng("),
        "expected vectorized emit y_rep = normal_rng(...) in\n{num}"
    );
    assert!(
        !num.contains("seq N"),
        "vectorized log_lik + y_rep must not force `seq N`:\n{num}"
    );
    assert!(
        num.contains("emit mv_rep = mv_normal_rng(mv_mu, Sigma)"),
        "expected mv_normal_rng in\n{num}"
    );
    assert!(
        num.contains("emit multi_rep = multinomial_rng(theta, 20)"),
        "expected multinomial_rng in\n{num}"
    );
    assert!(
        num.contains("emit L_rep = lkj_corr_chol_rng("),
        "expected lkj_corr_chol_rng in\n{num}"
    );
    assert!(
        num.contains("emit cat_rep = categorical_rng(theta) + 1"),
        "expected 1-based categorical_rng + 1 in\n{num}"
    );
    assert!(
        num.contains("emit ord_rep = ordered_logistic_rng(alpha, cuts) + 1"),
        "expected 1-based ordered_logistic_rng + 1 in\n{num}"
    );
    assert!(
        num.contains("emit z_std = normal_rng(0, 1)"),
        "expected std_normal_rng -> normal_rng(0, 1) in\n{num}"
    );
    assert!(
        num.contains("emit exg_rep = exgaussian_rng(alpha, sigma, inv(2))"),
        "expected exp_mod_normal_rng rate->scale inv(2) in\n{num}"
    );

    // Parameter-free loop RNG (`std_normal_rng()` inside `for (n in 1:N)`) MUST lower via
    // `scan_all` (independent per step), NEVER `expand(...)` (which would repeat one draw!).
    let indep_stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ std_normal();
  y ~ normal(mu, 1);
}
generated quantities {
  vector[N] z_indep;
  for (n in 1:N) {
    z_indep[n] = std_normal_rng();
  }
}
";
    let indep = import(indep_stan);
    assert!(
        indep.num_source.contains("scan_all"),
        "parameter-free RNG loop must use `scan_all`, not `expand`:\n{}",
        indep.num_source
    );
    assert!(
        !indep.num_source.contains("expand(normal_rng"),
        "parameter-free RNG loop must never broadcast one draw with `expand`:\n{}",
        indep.num_source
    );

    // `*_rng` MUST still be refused outside `generated quantities`.
    let bad_model_rng = r"
parameters { real mu; }
model {
  real z = normal_rng(0, 1);
  mu ~ normal(z, 1);
}
";
    let (construct, _line, hint) = refused(bad_model_rng);
    assert!(
        construct.contains("normal_rng") && hint.contains("generated quantities"),
        "expected refusal of normal_rng outside GQ, got construct={construct:?}, hint={hint:?}"
    );
}

#[test]
fn gq_fail_closed_boundaries_preserve_posterior_and_sibling_emits() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
  real<lower=0> sigma;
}
model {
  mu ~ normal(0, 5);
  sigma ~ exponential(1);
  y ~ normal(mu, sigma);
}
generated quantities {
  real good_summary = mu * 2.0;
  vector[N] y_rep;
  for (n in 1:N) {
    y_rep[n] = normal_rng(mu, sigma);
  }
  // Cross-emit reuse of a random GQ variable must fail closed (omitted with warning)
  // rather than silently drawing an independent uncoupled realization.
  real bad_coupled_mean = mean(y_rep);
  // Stateful `while` loop cannot be represented declaratively -> omitted with warning.
  real bad_stateful = 0;
  while (bad_stateful < 1) {
    bad_stateful = bad_stateful + 0.5;
  }
}
";
    let imported = import(stan);
    let num = &imported.num_source;
    assert!(
        num.contains("emit good_summary = mu * 2"),
        "sibling pure emit must survive:\n{num}"
    );
    assert!(
        num.contains("emit y_rep ="),
        "valid RNG emit must survive:\n{num}"
    );
    assert!(
        !num.contains("emit bad_coupled_mean"),
        "coupled RNG reuse must not be emitted:\n{num}"
    );
    assert!(
        !num.contains("emit bad_stateful"),
        "stateful while variable must not be emitted:\n{num}"
    );
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| w.contains("`bad_coupled_mean`")),
        "expected warning naming `bad_coupled_mean`, got {:?}",
        imported.warnings
    );
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| w.contains("`bad_stateful`")),
        "expected warning naming `bad_stateful`, got {:?}",
        imported.warnings
    );

    // Posterior log-density is 100% unaffected.
    let y = [1.0, -0.5, 2.2];
    let data = DataEnv::new().with_dim("N", 3).with_reals("y", y.to_vec());
    let point = |mu: f64, sigma: f64| {
        let lp = exact_scalar_logp(DistFamily::Normal, mu, &[0.0, 5.0])
            + exact_scalar_logp(DistFamily::Exponential, sigma, &[1.0])
            + y.iter()
                .map(|&yi| exact_scalar_logp(DistFamily::Normal, yi, &[mu, sigma]))
                .sum::<f64>();
        (
            ParamEnv::new()
                .with_real("mu", mu)
                .with_real("sigma", sigma),
            lp,
        )
    };
    assert_same_density(&imported, &data, &[point(0.5, 1.2), point(-1.3, 0.7)]);
}

/// Astra R1 P1 #1: loop-invariant `*_rng` inside a loop expression (`mu[n] + normal_rng(0, 1)`)
/// must lower via `scan_all` (independent per `n`), never broadcast a single scalar draw.
#[test]
fn astra_r1_p1_broadcast_rng_inside_gq_loop_forces_scan_all() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
}
parameters {
  real alpha;
  real beta;
  real<lower=0> sigma;
}
model {
  alpha ~ normal(0, 2);
  beta ~ normal(0, 2);
  sigma ~ exponential(1);
  y ~ normal(alpha + beta * x, sigma);
}
generated quantities {
  vector[N] mu = alpha + beta * x;
  vector[N] y_rep;
  for (n in 1:N) {
    y_rep[n] = mu[n] + normal_rng(0, 1);
  }
}
";
    let imported = import(stan);
    let num = &imported.num_source;
    assert!(
        num.contains("emit y_rep = scan_all"),
        "loop-invariant `normal_rng(0, 1)` inside `mu[n] + normal_rng(0, 1)` must force `scan_all`:\n{num}"
    );
    assert!(
        !num.contains("emit y_rep = mu + normal_rng"),
        "must NEVER broadcast one scalar `normal_rng(0, 1)` across `mu`:\n{num}"
    );
}

/// Astra R1/R2 P1 #2: GQ `lpdf` / `lpmf` support checks must NOT emit finite densities outside
/// support AND must cleanly evaluate to exact `f64::NEG_INFINITY` without aborting `eval_emits`
/// (preserving sibling emits and matching in-support densities to `<= 1e-12`), while NEVER
/// weakening density evaluation (`eval_log_density`) or masking `NaN` / unexpected `+inf`.
#[test]
fn astra_r1_p1_gq_lpdf_out_of_support_evaluates_to_neg_inf() {
    use numenomics_model::FaultKind;
    use numenomics_syntax::{ModuleRegistry, compile_source};

    for (label, gq_expr) in [
        ("uniform_oob", "uniform_lpdf(2.0 | 0.0, 1.0)"),
        ("pareto_oob", "pareto_lpdf(0.5 | 2.0, 3.0)"),
        ("exponential_oob", "exponential_lpdf(-1.0 | 1.0)"),
        ("beta_oob", "beta_lpdf(1.5 | 2.0, 2.0)"),
    ] {
        let stan = format!(
            r"
parameters {{
  real mu;
}}
model {{
  mu ~ std_normal();
}}
generated quantities {{
  real ll = {gq_expr};
  real sibling = mu + 3.0;
}}
"
        );
        let imported = import(&stan);
        let emits = RefInterpreter::new(&imported.model)
            .eval_emits(&DataEnv::new(), &ParamEnv::new().with_real("mu", 1.25))
            .unwrap_or_else(|err| {
                panic!(
                    "{label}: out-of-support `{gq_expr}` must evaluate to -inf without aborting emit, got {err:?}\n{}",
                    imported.num_source
                )
            });
        assert_eq!(
            emits["ll"],
            vec![f64::NEG_INFINITY],
            "{label}: expected exact -inf for `{gq_expr}`, got {:?}",
            emits["ll"]
        );
        assert_close_slice(&emits["sibling"], &[4.25], 1e-12, label);
    }

    // In-support and out-of-support runtime data values for `uniform_lpdf` and `pareto_lpdf`,
    // including mixed per-observation `log_lik` vectors.
    let stan_runtime = r"
data {
  real x_u;
  real x_p;
  int<lower=1> N;
  vector[N] y_u;
}
parameters {
  real mu;
}
model {
  mu ~ std_normal();
}
generated quantities {
  real ll_u = uniform_lpdf(x_u | 0.0, 1.0);
  real ll_p = pareto_lpdf(x_p | 2.0, 3.0);
  vector[N] log_lik;
  for (n in 1:N) {
    log_lik[n] = uniform_lpdf(y_u[n] | 0.0, 1.0);
  }
}
";
    let imp_rt = import(stan_runtime);
    let params = ParamEnv::new().with_real("mu", 0.0);

    let data_in = DataEnv::new()
        .with_real("x_u", 0.4)
        .with_real("x_p", 3.5)
        .with_dim("N", 3)
        .with_reals("y_u", vec![0.2, 2.0, 0.8]);
    let emits_in = RefInterpreter::new(&imp_rt.model)
        .eval_emits(&data_in, &params)
        .expect("mixed in/out-of-support GQ emits must succeed");
    assert_close_slice(&emits_in["ll_u"], &[0.0], 1e-12, "uniform_in");
    assert_close_slice(
        &emits_in["ll_p"],
        &[exact_scalar_logp(DistFamily::Pareto, 3.5, &[2.0, 3.0])],
        1e-12,
        "pareto_in",
    );
    assert_eq!(emits_in["log_lik"].len(), 3);
    assert!((emits_in["log_lik"][0] - 0.0).abs() <= 1e-12);
    assert_eq!(emits_in["log_lik"][1], f64::NEG_INFINITY);
    assert!((emits_in["log_lik"][2] - 0.0).abs() <= 1e-12);

    let data_oob = DataEnv::new()
        .with_real("x_u", 2.0)
        .with_real("x_p", 0.5)
        .with_dim("N", 3)
        .with_reals("y_u", vec![-0.1, 0.5, 1.5]);
    let emits_oob = RefInterpreter::new(&imp_rt.model)
        .eval_emits(&data_oob, &params)
        .expect("out-of-support runtime GQ emits must evaluate to -inf cleanly");
    assert_eq!(emits_oob["ll_u"], vec![f64::NEG_INFINITY]);
    assert_eq!(emits_oob["ll_p"], vec![f64::NEG_INFINITY]);
    assert_eq!(emits_oob["log_lik"][0], f64::NEG_INFINITY);
    assert!((emits_oob["log_lik"][1] - 0.0).abs() <= 1e-12);
    assert_eq!(emits_oob["log_lik"][2], f64::NEG_INFINITY);

    // Density evaluation MUST NOT allow `log_diff_exp(0.0, 0.0)` to slip through as finite,
    // and unexpected `+inf` / finite overflow inside `emit` MUST still fault.
    let density_model = compile_source(
        r"
model density_strict() {
    mu ~ normal(0, 1)
    potential(mu) += log_diff_exp(0.0, 0.0)
}
",
        &ModuleRegistry::new(),
        None,
    )
    .expect("compile density_strict");
    assert!(matches!(
        RefInterpreter::new(&density_model).eval_log_density(&DataEnv::new(), &params),
        Outcome::Fault {
            kind: FaultKind::Infinity,
            ..
        }
    ));

    let pos_inf_emit = compile_source(
        r"
model emit_overflow() {
    mu ~ normal(0, 1)
    emit bad = exp(1000.0 + 0.0 * mu)
}
",
        &ModuleRegistry::new(),
        None,
    )
    .expect("compile emit_overflow");
    assert!(matches!(
        RefInterpreter::new(&pos_inf_emit).eval_emits(&DataEnv::new(), &params),
        Err(Outcome::Fault {
            kind: FaultKind::Infinity,
            ..
        })
    ));
}

/// Astra R1 P1 #3: Variables mutated by a rejected `if` / control-flow statement in GQ must
/// be invalidated/tainted so their earlier initializer is NEVER silently emitted as a stale constant.
#[test]
fn astra_r1_p1_rejected_gq_if_invalidates_mutated_variables() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ std_normal();
  y ~ normal(mu, 1);
}
generated quantities {
  real x = 0;
  if (mu > 0) {
    x = 1;
  }
  real dep = x + 5;
  vector[N] loop_mut;
  for (n in 1:N) {
    loop_mut[n] = 0;
    if (mu > 0) {
      loop_mut[n] = 1;
    }
  }
  real good = mu * 2;
}
";
    let imported = import(stan);
    let num = &imported.num_source;
    assert!(
        !num.contains("emit x"),
        "mutated `x` must NOT be emitted as stale `0`:\n{num}"
    );
    assert!(
        !num.contains("emit dep"),
        "dependent `dep` reading tainted `x` must NOT be emitted:\n{num}"
    );
    assert!(
        !num.contains("emit loop_mut"),
        "`loop_mut` mutated by rejected loop `if` must NOT be emitted:\n{num}"
    );
    assert!(
        num.contains("emit good = mu * 2"),
        "unaffected sibling `good` must still be emitted:\n{num}"
    );
    for omitted in ["`x`", "`dep`", "`loop_mut`"] {
        assert!(
            imported.warnings.iter().any(|w| w.contains(omitted)),
            "expected warning naming {omitted}, got {:?}",
            imported.warnings
        );
    }
}

/// Astra R1 P1 #4: A loop-local RNG variable (`real z = normal_rng(0, 1);`) must NEVER be
/// substituted twice across statements (`a[n] = z; b[n] = z + 1;`) or within one expression
/// (`c[n] = w + w;`), which would draw independent uncoupled variates.
#[test]
fn astra_r1_p1_loop_local_rng_reuse_fails_closed() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real mu;
}
model {
  mu ~ std_normal();
  y ~ normal(mu, 1);
}
generated quantities {
  vector[N] a;
  vector[N] b;
  vector[N] c;
  for (n in 1:N) {
    real z = normal_rng(0, 1);
    a[n] = z;
    b[n] = z + 1;
    real w = normal_rng(0, 1);
    c[n] = w + w;
  }
}
";
    let imported = import(stan);
    let num = &imported.num_source;
    assert!(
        num.contains("emit a ="),
        "first single-use `a` should still be emitted:\n{num}"
    );
    assert!(
        !num.contains("emit b"),
        "second use `b` of loop-local RNG `z` must fail closed:\n{num}"
    );
    assert!(
        !num.contains("emit c"),
        "double use `c = w + w` of loop-local RNG `w` must fail closed:\n{num}"
    );
    assert!(
        imported.warnings.iter().any(|w| w.contains("`b`")),
        "expected warning naming `b`, got {:?}",
        imported.warnings
    );
    assert!(
        imported.warnings.iter().any(|w| w.contains("`c`")),
        "expected warning naming `c`, got {:?}",
        imported.warnings
    );
}
