//! Regression tests for the Stan models and constructs of issue #195.
//!
//! A successful import must have the Stan log density up to a constant. Each
//! fidelity test writes the Stan density by hand and compares it with the
//! reference interpreter at several parameter points.

use numenomics_model::Outcome;
use numenomics_passes::{CompileOptions, compile_plan};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_stan_import::{ImportedStan, StanImportError, import_stan};
use numenomics_syntax::{ModuleRegistry, compile_source, format_source};
use std::f64::consts::PI;

// ---- Harness ---------------------------------------------------------------

/// Imports `stan` and checks that the emitted text stands on its own: it is
/// canonical, parses, type-checks and compiles to a plan.
#[track_caller]
fn import(stan: &str) -> ImportedStan {
    let imported = import_stan(stan, "m", None).unwrap_or_else(|e| panic!("{e}\n{stan}"));
    let num = &imported.num_source;
    assert_eq!(&format_source(num).expect("emitted .num parses"), num);
    compile_source(num, &ModuleRegistry::new(), Some("m")).expect("emitted .num type-checks");
    compile_plan(&imported.model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{e}\n{num}"));
    imported
}

/// Imports a statement list over the given declarations.
#[track_caller]
fn import_model(data: &str, parameters: &str, model: &str) -> ImportedStan {
    import(&format!(
        "data {{ {data} }} parameters {{ {parameters} }} model {{ {model} }}"
    ))
}

#[track_caller]
fn refused(stan: &str) -> (String, usize, String) {
    match import_stan(stan, "m", None) {
        Err(StanImportError::Unsupported {
            construct,
            line,
            hint,
        }) => {
            assert!(line > 0 && !hint.is_empty(), "{construct}: {line}, {hint}");
            (construct, line, hint)
        }
        other => panic!("expected Unsupported, got {other:#?}\n{stan}"),
    }
}

#[track_caller]
fn log_density(imported: &ImportedStan, data: &DataEnv, params: &ParamEnv) -> f64 {
    match RefInterpreter::new(&imported.model).eval_log_density(data, params) {
        Outcome::Finite(v) => v,
        other => panic!("{other:?}\n{}", imported.num_source),
    }
}

/// Checks `imported - stan` is the same constant at every point.
#[track_caller]
fn assert_same_density(imported: &ImportedStan, data: &DataEnv, points: &[(ParamEnv, f64)]) {
    assert!(points.len() >= 2, "one point cannot show a difference");
    let offsets: Vec<f64> = points
        .iter()
        .map(|(params, stan)| log_density(imported, data, params) - stan)
        .collect();
    for offset in &offsets {
        assert!(
            (offset - offsets[0]).abs() < 1e-8,
            "offsets differ: {offsets:?}\n{}",
            imported.num_source
        );
    }
}

fn warns(imported: &ImportedStan, needle: &str) -> bool {
    imported.warnings.iter().any(|w| w.contains(needle))
}

// ---- Stan densities --------------------------------------------------------

fn normal(y: f64, mu: f64, sigma: f64) -> f64 {
    -0.5 * ((y - mu) / sigma).powi(2) - sigma.ln() - 0.5 * (2.0 * PI).ln()
}

fn cauchy(y: f64, scale: f64) -> f64 {
    -(PI * scale).ln() - (y / scale).powi(2).ln_1p()
}

fn exponential(y: f64, rate: f64) -> f64 {
    rate.ln() - rate * y
}

fn weibull(y: f64, alpha: f64, sigma: f64) -> f64 {
    (alpha / sigma).ln() + (alpha - 1.0) * (y / sigma).ln() - (y / sigma).powf(alpha)
}

fn binomial_kernel(k: i32, n: i32, p: f64) -> f64 {
    let (k, n) = (f64::from(k), f64::from(n));
    k * p.ln() + (n - k) * (-p).ln_1p()
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// `log N(y | 0, cov)` by Cholesky factorization.
fn zero_mean_mvn(y: &[f64], cov: &[Vec<f64>]) -> f64 {
    let size = y.len();
    let mut chol = vec![vec![0.0; size]; size];
    let mut white = vec![0.0; size];
    let mut out = 0.0;
    for i in 0..size {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|m| chol[i][m] * chol[j][m]).sum();
            chol[i][j] = if i == j {
                (cov[i][i] - dot).sqrt()
            } else {
                (cov[i][j] - dot) / chol[j][j]
            };
        }
        let dot: f64 = (0..i).map(|m| chol[i][m] * white[m]).sum();
        white[i] = (y[i] - dot) / chol[i][i];
        out += normal(white[i], 0.0, 1.0) - chol[i][i].ln();
    }
    out
}

// ---- Models of the issue ---------------------------------------------------

/// After `postsbc/schools_cp.stan` in `avehtari/casestudies`: the prior of
/// `mu` comes after its use.
const SCHOOLS_CP: &str = r"
data {
  int <lower=0> J;
  real y[J];
  real<lower=0> sigma[J];
}
parameters {
  real theta[J];
  real mu;
  real<lower=0> tau;
}
model {
  tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
  mu ~ normal(0, 5);
}
generated quantities {
  real yrep[J] = normal_rng(theta, sigma);
}
";

#[test]
fn schools_cp_orders_priors_by_dependency() {
    let imported = import(SCHOOLS_CP);
    let num = &imported.num_source;
    let at = |s: &str| num.find(s).unwrap_or_else(|| panic!("no `{s}` in\n{num}"));
    // Only `mu` moves; the rest keeps the source order.
    assert!(at("tau: positive ~") < at("mu ~"));
    assert!(at("mu ~") < at("theta[i] ~"));
    assert!(at("theta[i] ~") < at("observe y[i] ~"));
    assert!(warns(&imported, "`yrep` is omitted"));

    let (y, sigma) = ([28.0, 8.0, -3.0], [15.0, 10.0, 16.0]);
    let data = DataEnv::new()
        .with_dim("J", 3)
        .with_reals("y", y.to_vec())
        .with_reals("sigma", sigma.to_vec());
    let point = |theta: [f64; 3], mu: f64, tau: f64| {
        let mut stan = cauchy(tau, 5.0) + normal(mu, 0.0, 5.0);
        for j in 0..3 {
            stan += normal(theta[j], mu, tau) + normal(y[j], theta[j], sigma[j]);
        }
        let params = ParamEnv::new()
            .with_reals("theta", theta.to_vec())
            .with_real("mu", mu)
            .with_real("tau", tau);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([1.0, 2.0, -1.0], 0.5, 2.0),
            point([9.0, 4.0, 3.0], -2.0, 0.7),
            point([-1.0, 0.0, 6.0], 4.0, 8.0),
        ],
    );
}

/// After `Motorcycle/gpcovf.stan` in `avehtari/casestudies`: a `functions`
/// block that uses `'`, `rep_vector(0, N)` and a covariance built in `model`.
const GPCOVF: &str = r"
functions {
  vector scale_rng(matrix A, vector b, real s) {
    vector[cols(A)] m = (b' * A)';
    for (i in 1:cols(A)) { m[i] = normal_rng(m[i], s); }
    return m;
  }
}
data {
  int<lower=1> N;
  vector[N] x;
  vector[N] y;
}
transformed data {
  real xmean = mean(x);
  real ymean = mean(y);
  real xsd = sd(x);
  real ysd = sd(y);
  array[N] real xn = to_array_1d((x - xmean)/xsd);
  vector[N] yn = (y - ymean)/ysd;
  real sigma_intercept = 1;
  vector[N] zeros = rep_vector(0, N);
}
parameters {
  real<lower=0> lengthscale_f;
  real<lower=0> sigma_f;
  real<lower=0> sigman;
}
model {
  matrix[N, N] K_f = gp_exp_quad_cov(xn, sigma_f, lengthscale_f)+
                     sigma_intercept^2;
  matrix[N, N] L_f = cholesky_decompose(add_diag(K_f, sigman^2));
  lengthscale_f ~ normal(0, 1);
  sigma_f ~ normal(0, 1);
  sigman ~ normal(0, 1);
  yn ~ multi_normal_cholesky(zeros, L_f);
}
generated quantities {
  vector[N] f = scale_rng(gp_exp_quad_cov(xn, sigma_f, lengthscale_f), yn, sigman);
  real sigma = sigman*ysd;
}
";

#[test]
fn motorcycle_gpcovf_imports_its_gaussian_process() {
    let imported = import(GPCOVF);
    assert!(warns(&imported, "`f` is omitted"));
    assert!(imported.num_source.contains("emit sigma = sigman * ysd"));

    let (x, y) = ([2.0, 3.5, 5.0, 9.0], [0.1, -1.4, 2.0, 0.3]);
    let data = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("x", x.to_vec())
        .with_reals("y", y.to_vec());
    let standardized = |v: [f64; 4]| {
        let mean = v.iter().sum::<f64>() / 4.0;
        let sd = (v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / 3.0).sqrt();
        v.map(|a| (a - mean) / sd)
    };
    let (xn, yn) = (standardized(x), standardized(y));
    let point = |ell: f64, sf: f64, sn: f64| {
        let k: Vec<Vec<f64>> = (0..4)
            .map(|i| {
                (0..4)
                    .map(|j| {
                        let d = (xn[i] - xn[j]) / ell;
                        let noise = if i == j { sn * sn } else { 0.0 };
                        sf * sf * (-0.5 * d * d).exp() + 1.0 + noise
                    })
                    .collect()
            })
            .collect();
        let priors: f64 = [ell, sf, sn].iter().map(|&v| normal(v, 0.0, 1.0)).sum();
        let params = ParamEnv::new()
            .with_real("lengthscale_f", ell)
            .with_real("sigma_f", sf)
            .with_real("sigman", sn);
        (params, priors + zero_mean_mvn(&yn, &k))
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point(1.0, 1.0, 0.5),
            point(0.4, 2.0, 0.9),
            point(2.5, 0.3, 0.2),
        ],
    );
}

const VARYING_SLOPES: &str = r"
data {
  int<lower=1> N;
  int<lower=1> J;
  array[N] int<lower=1, upper=J> g;
  vector[N] x;
  vector[N] y;
}
parameters {
  vector[2] beta;
  vector<lower=0>[2] tau;
  cholesky_factor_corr[2] L_Omega;
  matrix[2, J] z_u;
  real<lower=0> sigma;
}
transformed parameters {
  matrix[J, 2] u = (diag_pre_multiply(tau, L_Omega) * z_u)';
}
model {
  vector[N] mu;
  to_vector(z_u) ~ std_normal();
  beta ~ normal(0, 5);
  tau ~ exponential(1);
  L_Omega ~ lkj_corr_cholesky(2);
  sigma ~ exponential(1);
  for (n in 1:N)
    mu[n] = beta[1] + u[g[n], 1] + (beta[2] + u[g[n], 2]) * x[n];
  y ~ normal(mu, sigma);
}
";

#[test]
fn varying_slopes_keep_their_correlation_and_transpose() {
    let imported = import(VARYING_SLOPES);
    assert!(imported.num_source.contains("Dim2 = 2"));
    assert!(imported.num_source.contains("lkj_corr_chol(2)"));

    let (x, y) = ([0.5, -1.0, 2.0, 0.1], [1.0, 0.0, 3.0, -2.0]);
    let g = [0_usize, 1, 2, 1];
    let data = DataEnv::new()
        .with_dim("N", 4)
        .with_dim("J", 3)
        .with_indices("g", &g)
        .with_reals("x", x.to_vec())
        .with_reals("y", y.to_vec());
    let point = |beta: [f64; 2], tau: [f64; 2], rho: f64, z: [[f64; 3]; 2], sigma: f64| {
        let l22 = (1.0 - rho * rho).sqrt();
        // lkj_corr_cholesky(eta) for K = 2: (K - 2 + 2 eta - 2) * log(L[2, 2])
        let mut stan = 2.0 * l22.ln() + exponential(sigma, 1.0);
        for k in 0..2 {
            stan += normal(beta[k], 0.0, 5.0) + exponential(tau[k], 1.0);
            stan += z[k].iter().map(|&v| normal(v, 0.0, 1.0)).sum::<f64>();
        }
        for n in 0..4 {
            let (z1, z2) = (z[0][g[n]], z[1][g[n]]);
            let u = [tau[0] * z1, tau[1] * (rho * z1 + l22 * z2)];
            let mu = beta[0] + u[0] + (beta[1] + u[1]) * x[n];
            stan += normal(y[n], mu, sigma);
        }
        let params = ParamEnv::new()
            .with_reals("beta", beta.to_vec())
            .with_reals("tau", tau.to_vec())
            .with_reals("L_Omega", vec![1.0, 0.0, rho, l22])
            .with_reals("z_u", z.concat())
            .with_real("sigma", sigma);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point(
                [0.0, 1.0],
                [1.0, 0.5],
                0.3,
                [[0.1, 0.2, -1.0], [0.4, 1.0, 0.0]],
                1.0,
            ),
            point(
                [2.0, -1.0],
                [0.2, 1.5],
                -0.6,
                [[1.1, -0.2, 0.7], [0.0, -1.0, 2.0]],
                0.6,
            ),
            point(
                [-1.0, 0.3],
                [2.0, 0.1],
                0.0,
                [[0.0, 0.0, 1.0], [-0.4, 0.6, 1.0]],
                3.0,
            ),
        ],
    );
}

#[test]
fn censored_survival_with_if_is_refused_not_dropped() {
    let (construct, line, hint) = refused(
        r"data { int N; vector[N] t; array[N] int event; vector[N] w; }
parameters { real<lower=0> alpha; real<lower=0> scale; }
model {
  alpha ~ gamma(2, 1);
  scale ~ exponential(1);
  for (n in 1:N) {
    if (event[n] == 1) target += w[n] * weibull_lpdf(t[n] | alpha, scale);
    else target += w[n] * weibull_lccdf(t[n] | alpha, scale);
  }
}",
    );
    assert_eq!((construct.as_str(), line), ("if", 7));
    assert!(hint.contains("lccdf"), "{hint}");
}

#[test]
fn censored_survival_split_by_case_keeps_both_terms() {
    let imported = import_model(
        "int<lower=0> N_obs; int<lower=0> N_cens; vector<lower=0>[N_obs] y_obs;
         vector<lower=0>[N_cens] y_cens; vector<lower=0>[N_obs] w;",
        "real<lower=0> alpha; real<lower=0> scale;",
        "alpha ~ exponential(1); scale ~ exponential(0.5);
         for (n in 1:N_obs) target += w[n] * weibull_lpdf(y_obs[n] | alpha, scale);
         target += weibull_lccdf(y_cens | alpha, scale);",
    );
    let (obs, cens, w) = ([1.2, 0.4, 3.0], [2.0, 5.0], [1.0, 0.5, 2.0]);
    let data = DataEnv::new()
        .with_dim("N_obs", 3)
        .with_dim("N_cens", 2)
        .with_reals("y_obs", obs.to_vec())
        .with_reals("y_cens", cens.to_vec())
        .with_reals("w", w.to_vec());
    let point = |alpha: f64, scale: f64| {
        let mut stan = exponential(alpha, 1.0) + exponential(scale, 0.5);
        for n in 0..3 {
            stan += w[n] * weibull(obs[n], alpha, scale);
        }
        stan -= cens.iter().map(|c| (c / scale).powf(alpha)).sum::<f64>();
        let params = ParamEnv::new()
            .with_real("alpha", alpha)
            .with_real("scale", scale);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[point(1.0, 1.0), point(1.7, 2.5), point(0.6, 4.0)],
    );
}

/// After `disc_putting/disc_putting_1.stan` in `avehtari/casestudies`.
fn disc_putting(parameters: &str, x: &str, target: &str) -> String {
    format!(
        r"
data {{
  int N_obs;
  int N_mis;
  vector[N_obs] x_obs;
  vector[N_mis] x_lower;
  vector[N_mis] x_upper;
  vector[N_obs + N_mis] x_all;
  array[N_obs + N_mis] int throws;
  array[N_obs + N_mis] int throwins;
  real R;
}}
transformed data {{
  int N = N_obs + N_mis;
}}
parameters {{
  real<lower=0> sigma_base;
  real<lower=0> sigma;
  {parameters}
}}
transformed parameters {{
  vector[N] x = {x};
  vector[N] p;
  for (n in 1:N) {{
    real p_base = Phi(1 ./ sigma_base);
    real threshold_angle = asin(R ./ x[n]);
    real p_angle = rayleigh_cdf(threshold_angle | sigma);
    real p_distance = normal_cdf(1.0 | 0.0, sigma * x[n]);
    p[n] = p_base * p_angle * p_distance;
  }}
}}
model {{
  sigma_base ~ normal(0, 1);
  sigma ~ normal(0, 1);
  {target}
  throwins ~ binomial(throws, p);
}}
"
    )
}

#[test]
fn disc_putting_1_names_the_construct_that_blocks_it() {
    let (construct, line, hint) = refused(&disc_putting(
        "vector<lower=x_lower,upper=x_upper>[N_mis] x_mis;",
        "append_row(x_obs, x_mis)",
        "target += 2*log(x_mis);",
    ));
    assert_eq!(construct, "element-wise bounds on x_mis");
    assert_eq!(line, 19);
    assert!(hint.contains("unit-interval"), "{hint}");

    // With scalar bounds, the concatenation is the next obstacle.
    let (construct, ..) = refused(&disc_putting(
        "vector<lower=1,upper=9>[N_mis] x_mis;",
        "append_row(x_obs, x_mis)",
        "target += 2*log(x_mis);",
    ));
    assert_eq!(construct, "function append_row");
}

#[test]
fn disc_putting_with_known_distances_imports_expression_dimensions() {
    let imported = import(&disc_putting(
        "",
        "x_all",
        "target += 2*log(sigma) - 0.5*sigma_base;",
    ));
    assert!(warns(&imported, "bind `N` to that value"));

    let phi = |z: f64| {
        // Simpson's rule on the normal density.
        let n = 2000;
        let h = z / f64::from(n);
        let f = |t: f64| (-0.5 * t * t).exp() / (2.0 * PI).sqrt();
        let inner: f64 = (1..n)
            .map(|i| f64::from(2 + 2 * (i % 2)) * f(h * f64::from(i)))
            .sum();
        0.5 + h / 3.0 * (f(0.0) + inner + f(z))
    };
    let (x, throws, hits) = ([4.0, 7.0, 12.0], [20, 25, 30], [18, 15, 6]);
    let r = 1.1_f64;
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("N_obs", 2)
        .with_dim("N_mis", 1)
        .with_reals("x_obs", vec![4.0, 7.0])
        .with_reals("x_lower", vec![10.0])
        .with_reals("x_upper", vec![14.0])
        .with_reals("x_all", x.to_vec())
        .with_ints("throws", throws.map(i64::from).to_vec())
        .with_ints("throwins", hits.map(i64::from).to_vec())
        .with_real("R", r);
    let point = |base: f64, sigma: f64| {
        let mut stan = normal(base, 0.0, 1.0) + normal(sigma, 0.0, 1.0);
        stan += 2.0 * sigma.ln() - 0.5 * base;
        for n in 0..3 {
            let angle = (r / x[n]).asin();
            let p_angle = 1.0 - (-0.5 * (angle / sigma).powi(2)).exp();
            let p = phi(1.0 / base) * p_angle * phi(1.0 / (sigma * x[n]));
            stan += binomial_kernel(hits[n], throws[n], p);
        }
        let params = ParamEnv::new()
            .with_real("sigma_base", base)
            .with_real("sigma", sigma);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[point(0.5, 0.05), point(0.9, 0.1), point(0.4, 0.2)],
    );
}

// ---- Statement order -------------------------------------------------------

#[test]
fn a_valid_order_is_kept_exactly() {
    let imported = import_model(
        "int N; vector[N] y;",
        "real c; real b; real a; real<lower=0> s;",
        "b ~ normal(0, 1); a ~ normal(0, 2); c ~ normal(0, 3); s ~ exponential(1);
         y ~ normal(a + b + c, s);",
    );
    let num = &imported.num_source;
    let position = |s: &str| num.find(s).expect(s);
    assert!(position("b ~") < position("a ~"));
    assert!(position("a ~") < position("c ~"));
    assert!(position("c ~") < position("s: positive ~"));
}

#[test]
fn ordering_crosses_transformed_parameters_and_loops() {
    // `eta` needs `z`, which needs `tau`; the loop holds unrelated statements.
    let imported = import(
        r"
data { int N; int J; vector[J] y; vector[N] w; }
parameters { vector[J] z; real<lower=0> tau; vector[N] a; real m; }
transformed parameters { vector[J] eta = m + tau * z; }
model {
  y ~ normal(eta, 1);
  for (n in 1:N) { w[n] ~ normal(a[n], tau); a[n] ~ normal(m, 1); }
  z ~ normal(0, tau);
  tau ~ exponential(1);
  m ~ normal(0, 1);
}",
    );
    let (y, w) = ([0.5, 1.5], [1.0, -1.0]);
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_dim("J", 2)
        .with_reals("y", y.to_vec())
        .with_reals("w", w.to_vec());
    let point = |z: [f64; 2], a: [f64; 2], tau: f64, m: f64| {
        let mut stan = exponential(tau, 1.0) + normal(m, 0.0, 1.0);
        for i in 0..2 {
            stan += normal(y[i], m + tau * z[i], 1.0) + normal(z[i], 0.0, tau);
            stan += normal(w[i], a[i], tau) + normal(a[i], m, 1.0);
        }
        let params = ParamEnv::new()
            .with_reals("z", z.to_vec())
            .with_reals("a", a.to_vec())
            .with_real("tau", tau)
            .with_real("m", m);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([0.1, 0.2], [1.0, 0.0], 1.0, 0.0),
            point([-1.0, 0.7], [0.3, 2.0], 0.4, 1.2),
        ],
    );
}

#[test]
fn a_prior_cycle_is_named() {
    let (construct, line, _) = refused(
        "parameters { real a; real b; real c; }
model { c ~ normal(a, 1); a ~ normal(b, 1);
  b ~ normal(a, 1); }",
    );
    assert_eq!(
        (construct.as_str(), line),
        ("cyclic dependency a -> b -> a", 2)
    );
}

#[test]
fn import_is_deterministic() {
    for stan in [SCHOOLS_CP, GPCOVF, VARYING_SLOPES] {
        let (a, b) = (import(stan), import(stan));
        assert_eq!(a.num_source, b.num_source);
        assert_eq!(a.warnings, b.warnings);
    }
}

// ---- Constructs ------------------------------------------------------------

#[test]
fn literal_dimensions_and_indices() {
    let imported = import_model(
        "int N; matrix[3, 3] P; matrix[N, 3] X; vector[N] y;",
        "vector[3] beta; array[2] real c;",
        "beta ~ normal(rep_vector(0.5, 3), 1); c ~ normal(0, 2);
         y ~ normal(X * (P * beta) + c[1] - 2 * c[2], 1);",
    );
    assert!(imported.num_source.contains("Dim3 = 3"));
    let p = [[1.0, 0.5, 0.0], [0.0, 2.0, 0.0], [0.3, 0.0, 1.0]];
    let x = [[1.0, 2.0, 3.0], [0.0, -1.0, 0.5]];
    let y = [1.0, 2.0];
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("P", p.concat())
        .with_reals("X", x.concat())
        .with_reals("y", y.to_vec());
    let point = |beta: [f64; 3], c: [f64; 2]| {
        let mut stan: f64 = beta.iter().map(|&b| normal(b, 0.5, 1.0)).sum();
        stan += c.iter().map(|&v| normal(v, 0.0, 2.0)).sum::<f64>();
        for n in 0..2 {
            let mut mu = c[0] - 2.0 * c[1];
            for i in 0..3 {
                for j in 0..3 {
                    mu += x[n][i] * p[i][j] * beta[j];
                }
            }
            stan += normal(y[n], mu, 1.0);
        }
        let params = ParamEnv::new()
            .with_reals("beta", beta.to_vec())
            .with_reals("c", c.to_vec());
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([0.0, 0.0, 0.0], [0.0, 0.0]),
            point([1.0, -0.5, 0.2], [0.7, -1.0]),
        ],
    );
}

#[test]
fn to_vector_priors_reach_every_element() {
    for (prior, mu, sigma) in [
        ("std_normal()", 0.0, 1.0),
        ("normal(0, 1)", 0.0, 1.0),
        ("normal(m, 2.5)", 0.7, 2.5),
    ] {
        let imported = import_model(
            "int K; int J; real m;",
            "matrix[K, J] z;",
            &format!("to_vector(z) ~ {prior};"),
        );
        let data = DataEnv::new()
            .with_dim("K", 2)
            .with_dim("J", 3)
            .with_real("m", 0.7);
        let point = |z: [f64; 6]| {
            let stan = z.iter().map(|&v| normal(v, mu, sigma)).sum();
            (ParamEnv::new().with_reals("z", z.to_vec()), stan)
        };
        assert_same_density(
            &imported,
            &data,
            &[
                point([0.0; 6]),
                point([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                point([-1.0, 0.0, 0.0, 0.0, 0.0, 9.0]),
            ],
        );
    }
}

#[test]
fn transposes_keep_the_product_they_describe() {
    // All three spell X * b, through data stored as K x N.
    for mean in ["Xt' * b", "(b' * Xt)'", "to_vector(b' * Xt)"] {
        let imported = import_model(
            "int N; int K; matrix[K, N] Xt; vector[N] y;",
            "vector[K] b;",
            &format!("b ~ std_normal(); y ~ normal({mean}, 1);"),
        );
        let xt = [[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]];
        let y = [0.0, 1.0, 2.0];
        let data = DataEnv::new()
            .with_dim("N", 3)
            .with_dim("K", 2)
            .with_reals("Xt", xt.concat())
            .with_reals("y", y.to_vec());
        let point = |b: [f64; 2]| {
            let mut stan = normal(b[0], 0.0, 1.0) + normal(b[1], 0.0, 1.0);
            for n in 0..3 {
                stan += normal(y[n], xt[0][n] * b[0] + xt[1][n] * b[1], 1.0);
            }
            (ParamEnv::new().with_reals("b", b.to_vec()), stan)
        };
        assert_same_density(
            &imported,
            &data,
            &[point([0.0, 0.0]), point([1.0, -0.5]), point([0.2, 2.0])],
        );
    }
}

#[test]
fn rep_functions_keep_value_and_size() {
    for (mean, value) in [
        ("rep_vector(0, N)", 0.0),
        ("rep_vector(1, N)", 1.0),
        ("rep_vector(a, N)", 0.3),
        ("rep_vector(2 * a + 1, N)", 1.6),
        ("rep_matrix(a, N, 2) * rep_vector(1, 2)", 0.6),
    ] {
        let imported = import_model(
            "int N; vector[N] y; real a;",
            "real<lower=0> s;",
            &format!("s ~ exponential(1); y ~ normal({mean}, s);"),
        );
        let y = [0.5, 1.5];
        let data = DataEnv::new()
            .with_dim("N", 2)
            .with_reals("y", y.to_vec())
            .with_real("a", 0.3);
        let point = |s: f64| {
            let lik: f64 = y.iter().map(|&v| normal(v, value, s)).sum();
            (ParamEnv::new().with_real("s", s), exponential(s, 1.0) + lik)
        };
        assert_same_density(&imported, &data, &[point(1.0), point(0.4), point(3.0)]);
    }
}

#[test]
fn equal_expression_dimensions_are_one_dimension() {
    let imported = import_model(
        "int A; int B; vector[A + B] y; vector[B + A] x;",
        "real b;",
        "b ~ normal(0, 1); y ~ normal(b * x, 1);",
    );
    assert!(imported.num_source.contains("A_plus_B"));
    assert!(warns(&imported, "bind `A_plus_B` to that value"));
    refused(
        "data { int A; vector[A %/% 2] y; } parameters { real b; } model { b ~ normal(0, 1); y ~ normal(b, 1); }",
    );
}

/// A Stan log density of `(m, s)`.
type Density<'a> = &'a dyn Fn(f64, f64) -> f64;

#[test]
fn target_increments_keep_every_term() {
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("y", vec![0.5, -1.0])
        .with_reals("w", vec![2.0, 0.5]);
    let prior = |m: f64, s: f64| normal(m, 0.0, 2.0) + normal(s, 0.0, 1.0);
    let lik = |m: f64, s: f64| normal(0.5, m, s) + normal(-1.0, m, s);
    let weighted = |m: f64, s: f64| 2.0 * normal(0.5, m, s) + 0.5 * normal(-1.0, m, s);
    let cases: [(&str, Density); 7] = [
        (
            "target += normal_lpdf(m | 0, 2) + normal_lpdf(s | 0, 1) - 1 * normal_lccdf(0 | 0, 1);
             target += normal_lpdf(y | m, s);",
            &|m, s| prior(m, s) + lik(m, s),
        ),
        (
            "real lprior = 0; lprior += normal_lpdf(m | 0, 2); lprior += normal_lpdf(s | 0, 1);
             target += normal_lupdf(y | m, s); target += lprior;",
            &|m, s| prior(m, s) + lik(m, s),
        ),
        (
            "m ~ normal(0, 2); s ~ normal(0, 1);
             for (n in 1:N) target += w[n] * normal_lpdf(y[n] | m, s);",
            &|m, s| prior(m, s) + weighted(m, s),
        ),
        (
            "m ~ normal(0, 2); s ~ normal(0, 1); target += -0.5 * square(m - 1) + 2 * log(s);",
            &|m, s| prior(m, s) - 0.5 * (m - 1.0).powi(2) + 2.0 * s.ln(),
        ),
        // A vector increment adds each element.
        (
            "m ~ normal(0, 2); s ~ normal(0, 1); target += -square(y - m) / s;",
            &|m, s| prior(m, s) - ((0.5 - m).powi(2) + (1.0 + m).powi(2)) / s,
        ),
        // Scalar plus vector: the scalar counts once per element.
        (
            "m ~ normal(0, 2); s ~ normal(0, 1); target += m + s * y;",
            &|m, s| prior(m, s) + 2.0 * m - 0.5 * s,
        ),
        // A scalar increment in a loop repeats.
        (
            "m ~ normal(0, 2); s ~ normal(0, 1); for (n in 1:N) target += y[n] * m;",
            &|m, s| prior(m, s) - 0.5 * m,
        ),
    ];
    for (model, stan) in cases {
        let imported = import_model(
            "int N; vector[N] y; vector[N] w;",
            "real m; real<lower=0> s;",
            model,
        );
        let points: Vec<(ParamEnv, f64)> = [(0.0, 1.0), (1.3, 0.5), (-0.7, 2.0)]
            .into_iter()
            .map(|(m, s)| {
                let params = ParamEnv::new().with_real("m", m).with_real("s", s);
                (params, stan(m, s))
            })
            .collect();
        assert_same_density(&imported, &data, &points);
    }
}

#[test]
fn parameter_bounds_are_kept() {
    let imported = import_model(
        "real k;",
        "real<lower=1> a; real<upper=k> b; real<lower=-2, upper=2> c; real<lower=0, upper=1> d;
         real<lower=0> e;",
        "a ~ normal(3, 1); b ~ normal(0, 1); c ~ normal(0, 1); e ~ normal(1, 1);",
    );
    let num = &imported.num_source;
    for text in [
        "a: lower(1)",
        "b: upper(k)",
        "c: interval(-2, 2)",
        "d: unit ~ uniform(0, 1)",
    ] {
        assert!(num.contains(text), "no `{text}` in\n{num}");
    }
    assert!(warns(&imported, "`d` has no prior statement"));
    // A positive parameter with a shifted normal prior is not a half-normal.
    assert!(num.contains("e: positive ~ normal(1, 1)"), "{num}");
    let data = DataEnv::new().with_real("k", 5.0);
    let point = |a: f64, b: f64, c: f64, d: f64, e: f64| {
        let stan = normal(a, 3.0, 1.0) + normal(b, 0.0, 1.0) + normal(c, 0.0, 1.0);
        let params = ParamEnv::new()
            .with_real("a", a)
            .with_real("b", b)
            .with_real("c", c)
            .with_real("d", d)
            .with_real("e", e);
        (params, stan + normal(e, 1.0, 1.0))
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point(1.5, 4.0, 1.0, 0.2, 0.1),
            point(4.0, -1.0, -1.0, 0.9, 3.0),
        ],
    );
}

#[test]
fn constraints_on_transformed_parameters_are_reported() {
    let imported = import(
        "parameters { real a; } transformed parameters { real<lower=0> b = a + 1; }
         model { a ~ normal(0, 1); target += log(b); }",
    );
    assert!(warns(&imported, "constraint on transformed parameter `b`"));
}

#[test]
fn an_unnormalized_prior_with_a_parameter_location_stays_unnormalized() {
    // Stan does not renormalize `s ~ normal(m, 1)` for `<lower=0>`.
    let imported = import_model(
        "",
        "real m; real<lower=0> s;",
        "s ~ normal(m, 1); m ~ normal(0, 1);",
    );
    let point = |m: f64, s: f64| {
        let params = ParamEnv::new().with_real("m", m).with_real("s", s);
        (params, normal(s, m, 1.0) + normal(m, 0.0, 1.0))
    };
    assert_same_density(
        &imported,
        &DataEnv::new(),
        &[point(0.0, 1.0), point(-2.0, 0.5), point(1.0, 3.0)],
    );
}

#[test]
fn integer_data_can_be_index_and_number() {
    let imported = import_model(
        "int N; int J; array[N] int<lower=1, upper=J> g; vector[N] y;",
        "vector[J] a; real b;",
        "a ~ normal(0, 1); b ~ normal(0, 1);
         for (n in 1:N) y[n] ~ normal(a[g[n]] + b * g[n] + b * n, 1);",
    );
    let y = [1.0, 2.0, 4.0];
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("J", 2)
        .with_indices("g", &[1, 0, 1])
        .with_reals("y", y.to_vec());
    let point = |a: [f64; 2], b: f64| {
        let mut stan = normal(a[0], 0.0, 1.0) + normal(a[1], 0.0, 1.0) + normal(b, 0.0, 1.0);
        for (n, (group, g)) in [(1, 2.0), (0, 1.0), (1, 2.0)].into_iter().enumerate() {
            let mu = a[group] + b * g + b * [1.0, 2.0, 3.0][n];
            stan += normal(y[n], mu, 1.0);
        }
        let params = ParamEnv::new()
            .with_reals("a", a.to_vec())
            .with_real("b", b);
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[point([0.0, 0.0], 0.0), point([1.0, -0.5], 0.7)],
    );
}

#[test]
fn reductions_and_size_values_see_the_whole_vector() {
    let imported = import_model(
        "int N; int M; vector[N] x; vector[N] y; vector[M] v;",
        "real b;",
        "b ~ normal(0, 1);
         y ~ normal(b * (x - mean(x)) / sd(x) + 1.0 / N + 1e-9 * M, 1);
         target += -b * M; target += -b * sum(rep_vector(0.5, M));",
    );
    let (x, y) = ([1.0, 2.0, 6.0], [0.0, 1.0, 1.0]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("M", 2)
        .with_reals("x", x.to_vec())
        .with_reals("v", vec![0.0, 0.0])
        .with_reals("y", y.to_vec());
    let sd = 7.0_f64.sqrt();
    let point = |b: f64| {
        let mut stan = normal(b, 0.0, 1.0) - 3.0 * b;
        for n in 0..3 {
            let mu = b * (x[n] - 3.0) / sd + 1.0 / 3.0 + 2e-9;
            stan += normal(y[n], mu, 1.0);
        }
        (ParamEnv::new().with_real("b", b), stan)
    };
    assert_same_density(&imported, &data, &[point(0.0), point(1.0), point(-2.0)]);
}

#[test]
fn matrix_slices_keep_their_axis() {
    let imported = import_model(
        "int N; int K; vector[N] y;",
        "matrix[N, K] z; vector<lower=0>[K] tau; vector[K] b;",
        "tau ~ exponential(1); b ~ normal(0, tau);
         for (k in 1:K) z[, k] ~ normal(k, tau[k]);
         for (n in 1:N) y[n] ~ normal(z[n] * b + z[n, 1], 1);",
    );
    let y = [1.0, -1.0, 0.5];
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("K", 2)
        .with_reals("y", y.to_vec());
    let point = |z: [[f64; 2]; 3], tau: [f64; 2], b: [f64; 2]| {
        let mut stan = 0.0;
        for k in 0..2 {
            stan += exponential(tau[k], 1.0) + normal(b[k], 0.0, tau[k]);
            for row in z {
                stan += normal(row[k], [1.0, 2.0][k], tau[k]);
            }
        }
        for n in 0..3 {
            let mu = z[n][0] * b[0] + z[n][1] * b[1] + z[n][0];
            stan += normal(y[n], mu, 1.0);
        }
        let params = ParamEnv::new()
            .with_reals("z", z.concat())
            .with_reals("tau", tau.to_vec())
            .with_reals("b", b.to_vec());
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([[0.0; 2]; 3], [1.0, 1.0], [0.0, 0.0]),
            point(
                [[1.0, 2.0], [0.5, -1.0], [0.0, 3.0]],
                [0.5, 2.0],
                [1.0, -0.3],
            ),
        ],
    );
}

#[test]
fn discrete_outcomes_use_the_right_category() {
    let imported = import_model(
        "int N; int K; array[N] int<lower=0, upper=1> b; array[N] int<lower=1, upper=K> c;
         array[N] int o; matrix[N, 2] X;",
        "vector[2] beta; real a; vector[K] eta; ordered[3] cut;",
        "beta ~ normal(0, 1); a ~ normal(0, 1); eta ~ normal(0, 1); cut ~ normal(0, 3);
         b ~ bernoulli_logit_glm(X, a, beta);
         c ~ categorical_logit(eta);
         for (n in 1:N) o[n] ~ ordered_logistic(X[n] * beta, cut);",
    );
    let x = [[1.0, 0.5], [-1.0, 2.0], [0.0, 1.0]];
    // `category` is bound 0-based, `level` as in Stan.
    let (coin, category, level) = ([1_i64, 0, 1], [2_usize, 0, 1], [1_i64, 4, 2]);
    let data = DataEnv::new()
        .with_dim("N", 3)
        .with_dim("K", 3)
        .with_ints("b", coin.to_vec())
        .with_indices("c", &category)
        .with_ints("o", level.to_vec())
        .with_reals("X", x.concat());
    let point = |beta: [f64; 2], a: f64, eta: [f64; 3], cut: [f64; 3]| {
        let std_normal = |v: &f64| normal(*v, 0.0, 1.0);
        let mut stan: f64 = beta.iter().chain(&[a]).chain(&eta).map(std_normal).sum();
        stan += cut.iter().map(|&v| normal(v, 0.0, 3.0)).sum::<f64>();
        let log_total = eta.iter().map(|e| e.exp()).sum::<f64>().ln();
        for n in 0..3 {
            let slope = x[n][0] * beta[0] + x[n][1] * beta[1];
            let p = sigmoid(a + slope);
            stan += if coin[n] == 1 { p.ln() } else { (-p).ln_1p() };
            stan += eta[category[n]] - log_total;
            // P(o = k) = logit^-1(eta - c[k - 1]) - logit^-1(eta - c[k])
            stan += match level[n] {
                1 => 1.0 - sigmoid(slope - cut[0]),
                4 => sigmoid(slope - cut[2]),
                k => {
                    let k = usize::try_from(k).expect("category");
                    sigmoid(slope - cut[k - 2]) - sigmoid(slope - cut[k - 1])
                }
            }
            .ln();
        }
        let params = ParamEnv::new()
            .with_reals("beta", beta.to_vec())
            .with_real("a", a)
            .with_reals("eta", eta.to_vec())
            .with_reals("cut", cut.to_vec());
        (params, stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[
            point([0.0, 0.0], 0.0, [0.0, 0.0, 0.0], [-1.0, 0.0, 1.0]),
            point([1.0, -0.5], 0.7, [1.0, -1.0, 0.3], [-2.0, 0.5, 0.8]),
        ],
    );
}

#[test]
fn truncation_and_conditionals_keep_their_terms() {
    let imported = import_model(
        "int N; vector[N] y; vector[N] x;",
        "real m; real<lower=0> r;",
        "m ~ normal(0, 1); r ~ exponential(1);
         for (n in 1:N) y[n] ~ exponential(x[n] > 0 ? r : 2 * r) T[1, ];
         target += exponential_lcdf(4 | r);",
    );
    let (y, x) = ([1.5, 2.0], [1.0, -1.0]);
    let data = DataEnv::new()
        .with_dim("N", 2)
        .with_reals("y", y.to_vec())
        .with_reals("x", x.to_vec());
    let point = |m: f64, r: f64| {
        let mut stan = normal(m, 0.0, 1.0) + exponential(r, 1.0);
        for n in 0..2 {
            let rate = if x[n] > 0.0 { r } else { 2.0 * r };
            stan += exponential(y[n], rate) + rate;
        }
        stan += (-(-4.0 * r).exp()).ln_1p();
        (ParamEnv::new().with_real("m", m).with_real("r", r), stan)
    };
    assert_same_density(
        &imported,
        &data,
        &[point(0.0, 1.0), point(1.0, 0.3), point(-1.0, 2.0)],
    );
}

#[test]
fn multivariate_outcomes_keep_covariance() {
    // `L * L'` and `multi_normal_cholesky` are the same density.
    let models = [
        "for (n in 1:N) y[n] ~ multi_normal_cholesky(rep_vector(0, 2), diag_pre_multiply(tau, L));",
        "y ~ multi_normal_cholesky(rep_vector(0, 2), diag_pre_multiply(tau, L));",
        "matrix[2, 2] C = diag_pre_multiply(tau, L); y ~ multi_normal(rep_vector(0, 2), C * C');",
    ];
    for model in models {
        let imported = import_model(
            "int N; array[N] vector[2] y;",
            "cholesky_factor_corr[2] L; vector<lower=0>[2] tau;",
            &format!("{model} L ~ lkj_corr_cholesky(1); tau ~ normal(0, 1);"),
        );
        let y = [[1.0, 0.5], [-0.3, 2.0]];
        let data = DataEnv::new().with_dim("N", 2).with_reals("y", y.concat());
        let point = |rho: f64, tau: [f64; 2]| {
            let l22 = (1.0 - rho * rho).sqrt();
            let cov = vec![
                vec![tau[0] * tau[0], rho * tau[0] * tau[1]],
                vec![rho * tau[0] * tau[1], tau[1] * tau[1]],
            ];
            let mut stan = normal(tau[0], 0.0, 1.0) + normal(tau[1], 0.0, 1.0);
            stan += y.iter().map(|row| zero_mean_mvn(row, &cov)).sum::<f64>();
            let params = ParamEnv::new()
                .with_reals("L", vec![1.0, 0.0, rho, l22])
                .with_reals("tau", tau.to_vec());
            (params, stan)
        };
        assert_same_density(
            &imported,
            &data,
            &[
                point(0.0, [1.0, 1.0]),
                point(0.5, [0.7, 2.0]),
                point(-0.8, [1.5, 0.4]),
            ],
        );
    }
}

// ---- Refusals --------------------------------------------------------------

/// Every construct without an exact form fails with a structured error.
#[test]
fn inexact_constructs_are_refused() {
    let declarations = "data { int N; int K; vector[N] y; matrix[N, K] X; vector[N] lo; real r0; }
parameters { real a; real<lower=0> s; vector[N] v; }";
    let priors = "a ~ normal(0, 1); s ~ exponential(1); v ~ normal(0, 1);";
    for (model, construct) in [
        ("while (1) { a ~ normal(0, 1); }", "while"),
        ("print(a);", "print"),
        ("target += foo(a);", "function foo"),
        ("a ~ normal(2, 1);", "second sampling statement for a"),
        ("exp(a) ~ normal(0, 1);", "transformed parameter"),
        (
            "for (n in 2:N) y[n] ~ normal(y[n - 1], s);",
            "starting != 1",
        ),
        ("for (k in 1:K) y ~ normal(a, s);", "likelihood repeated"),
        ("target += log(normal_lpdf(y | a, s));", ""),
        (
            "target += -normal_lpdf(y | a, s);",
            "subtracted or weighted",
        ),
        ("y ~ skew_double_exponential(a, s, 1, 0.5);", "distribution"),
        ("y[1:2] ~ normal(a, s);", ""),
        ("r0 ~ normal(a, s) T[lo, ];", "vector truncation bound"),
        ("target += foo(0 | a, 1);", ""),
        ("target += target();", "target()"),
        (
            "real r = 0; r = a; r = s; y ~ normal(r, 1);",
            "reassignment",
        ),
        ("y ~ normal(append_row(y, y), s);", "append_row"),
    ] {
        let (got, ..) = refused(&format!("{declarations} model {{ {priors} {model} }}"));
        assert!(got.contains(construct), "`{model}` gave `{got}`");
    }
    for (parameters, model) in [
        ("real a;", ""),
        ("real a; real<lower=a, upper=a + 1> b;", "a ~ normal(0, 1);"),
        ("positive_ordered[3] a;", "a ~ normal(0, 1);"),
        ("vector[2] a;", "a[1] ~ normal(0, 1); a[2] ~ normal(5, 1);"),
        ("vector[2] a;", "a[1] ~ normal(0, 1);"),
        ("matrix[2, 2] a;", "to_vector(a) ~ normal(0, 1);"),
        ("real plate;", "plate ~ normal(0, 1);"),
    ] {
        refused(&format!(
            "parameters {{ {parameters} }} model {{ {model} }}"
        ));
    }
    refused(
        "functions { real foo_lpdf(real y, real m) { return -y * m; } } parameters { real a; } model { a ~ foo(1); }",
    );
}

#[test]
fn a_size_mismatch_or_redeclaration_never_reaches_num() {
    let (construct, ..) = refused(
        "data { int N; int K; } parameters { simplex[K] p; } model { p ~ dirichlet(rep_vector(2, N)); }",
    );
    assert_eq!(construct, "size of argument 1 of dirichlet");
    for stan in [
        "data { real a; } parameters { real a; } model { a ~ normal(0, 1); }",
        "data { int N; } parameters { real a; } model { a ~ normal(0, 1); for (a in 1:N) { } }",
        "parameters { real a; } model { real a = 1; a ~ normal(0, 1); }",
    ] {
        let err = import_stan(stan, "m", None).expect_err("invalid Stan");
        assert!(
            matches!(&err, StanImportError::Parse { message, .. } if message.contains("already declared")),
            "{err}"
        );
    }
}
