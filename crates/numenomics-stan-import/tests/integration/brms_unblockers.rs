//! End-to-end `brms::make_stancode()` fixture parity and soundness tests for v0.10.0 Tier 1 T1.1:
//! 1. Data-constant `if (!prior_only)` / `if (flag)` / `if (flag == 0)` / `if ... else ...`
//! 2. `brms` truncated SD prior normalizers (`student_t`/`normal`/`cauchy` `lpdf - k * lccdf(0 | ...)`) & `lprior`
//! 3. `brms` `scale_r_cor` / `transpose(...)` / `A' * B` / `A * B'` + shifted `for (i in 2:K)` centering
//! 4. `brms` `Yl[Jmi] = Ymi` missing-outcome & missing-predictor declarative `scatter`
//! 5. `brms` `decomp = "QR"` (`qr_thin_Q`, `qr_thin_R`, `inverse` in `transformed data`)

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use crate::common::{import, log_density, refused};
use numenomics_core::dense::{matrix_inverse_row_major, qr_thin_row_major};
use numenomics_core::special::{lgamma, normal_lccdf, student_t_lccdf};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, ReducedScratch, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv};
use std::f64::consts::{LN_2, PI};

fn normal_lpdf(x: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * z * z
}

fn cauchy_lpdf(x: f64, loc: f64, scale: f64) -> f64 {
    let z = (x - loc) / scale;
    -PI.ln() - scale.ln() - (z * z).ln_1p()
}

fn student_t_lpdf(x: f64, nu: f64, mu: f64, sigma: f64) -> f64 {
    let z = (x - mu) / sigma;
    let half_nu_p1 = f64::midpoint(nu, 1.0);
    lgamma(half_nu_p1)
        - lgamma(0.5 * nu)
        - 0.5 * (nu * PI).ln()
        - sigma.ln()
        - half_nu_p1 * ((z * z) / nu).ln_1p()
}

/// Verifies `CompiledDensity` (`ReducedPosterior`) matches `expected_unconstrained_logp(q)`
/// to `<= 1e-11` (exact value, zero offset drift!) and its reverse-mode AD gradient matches
/// central finite differences on every unconstrained coordinate.
#[track_caller]
fn verify_compiled_exact_and_fd(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
    q: &[f64],
    expected_unconstrained_logp: impl Fn(&[f64]) -> f64,
    tol_lp: f64,
) {
    let plan = compile_plan(&imported.model, CompileOptions::default())
        .unwrap_or_else(|e| panic!("compile_plan failed: {e}\n{}", imported.num_source));
    let post = ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind failed: {e}\n{}",
            imported.num_source
        )
    });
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

/// Fixture 1: Realistic unmodified `brms::make_stancode(y ~ x1 + x2 + (1 + x1 | group))`
/// exercising `scale_r_cor` + `transpose`, `for (i in 2:K)` centering, `lprior` accumulator,
/// `student_t_lccdf(0 | 3, 0, 2.5)` normalizers, `lkj_corr_cholesky(1)`, `mu += ...`,
/// `for (n in 1:N) mu[n] += ...`, AND `if (!prior_only)` verified for BOTH `prior_only = 0` and `1`!
#[test]
fn brms_hierarchical_varying_intercept_slope_full_parity() {
    let stan = r"
functions {
  /* compute correlated group-level effects */
  matrix scale_r_cor(matrix z, vector SD, matrix L) {
    // r is returned as N_1 x M_1
    return transpose(diag_pre_multiply(SD, L) * z);
  }
}
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
  int<lower=1> N_1;
  int<lower=1> M_1;
  array[N] int<lower=1> J_1;
  vector[N] Z_1_1;
  vector[N] Z_1_2;
  int prior_only;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  vector[Kc] b;
  real Intercept;
  real<lower=0> sigma;
  vector<lower=0>[M_1] sd_1;
  matrix[M_1, N_1] z_1;
  cholesky_factor_corr[M_1] L_1;
}
transformed parameters {
  matrix[N_1, M_1] r_1;
  vector[N_1] r_1_1;
  vector[N_1] r_1_2;
  real lprior = 0;
  r_1 = scale_r_cor(z_1, sd_1, L_1);
  r_1_1 = r_1[, 1];
  r_1_2 = r_1[, 2];
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += student_t_lpdf(sd_1 | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += lkj_corr_cholesky_lpdf(L_1 | 1);
}
model {
  // likelihood including constants
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept + Xc * b;
    for (n in 1:N) {
      mu[n] += r_1_1[J_1[n]] * Z_1_1[n] + r_1_2[J_1[n]] * Z_1_2[n];
    }
    target += normal_lpdf(Y | mu, sigma);
  }
  // priors including constants
  target += lprior;
  target += std_normal_lpdf(to_vector(z_1));
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import(stan);

    // Exercise the same analytic reference with both brms centering
    // conventions and the threaded form of this correlated-slopes model.
    let threaded = threaded_varying_slopes(stan);
    let derived_width = import(&threaded);
    let supplied_width = import(
        &threaded
            .replace("int Kc = K - 1;", "")
            .replace("int grain;", "int grain; int<lower=1> Kc;"),
    );

    // Dataset: N=6, K=3 (intercept + 2 predictors -> Kc=2), N_1=3 groups, M_1=2.
    let y = vec![1.2, -0.4, 2.1, 0.7, -1.3, 1.8];
    let x = vec![
        1.0, 0.5, -1.2, //
        1.0, -0.8, 0.3, //
        1.0, 1.4, 0.9, //
        1.0, -0.2, -0.5, //
        1.0, 0.9, 1.1, //
        1.0, -1.1, 0.4,
    ];
    let j1_zero = vec![0usize, 1, 2, 0, 1, 2];
    let z11 = vec![1.0; 6];
    let z12 = vec![0.5, -0.8, 1.4, -0.2, 0.9, -1.1];

    // Precompute centered Xc (6 x 2) matching Stan `for (i in 2:K)`.
    let mean1 = (0..6).map(|n| x[n * 3 + 1]).sum::<f64>() / 6.0;
    let mean2 = (0..6).map(|n| x[n * 3 + 2]).sum::<f64>() / 6.0;
    let xc: Vec<[f64; 2]> = (0..6)
        .map(|n| [x[n * 3 + 1] - mean1, x[n * 3 + 2] - mean2])
        .collect();

    let exact_constrained_stan = |b: [f64; 2],
                                  intercept: f64,
                                  sigma: f64,
                                  sd_1: [f64; 2],
                                  z_1: [[f64; 3]; 2],
                                  rho: f64,
                                  prior_only: i64|
     -> f64 {
        let l22 = (1.0 - rho * rho).sqrt();
        // lprior:
        // student_t(Intercept | 3, 0, 2.5)
        // + student_t(sigma | 3, 0, 2.5) - 1 * (-ln(2))
        // + sum_m student_t(sd_1[m] | 3, 0, 2.5) - 1 * (-ln(2))
        // lkj_corr_cholesky(L_1 | 1) for M_1 = 2 is Uniform(-1, 1): exact log normalizing constant = -ln(2)
        let mut lp = student_t_lpdf(intercept, 3.0, 0.0, 2.5)
            + student_t_lpdf(sigma, 3.0, 0.0, 2.5)
            + LN_2
            + student_t_lpdf(sd_1[0], 3.0, 0.0, 2.5)
            + student_t_lpdf(sd_1[1], 3.0, 0.0, 2.5)
            + LN_2
            - LN_2;
        // std_normal_lpdf(to_vector(z_1))
        for row in &z_1 {
            for &val in row {
                lp += normal_lpdf(val, 0.0, 1.0);
            }
        }
        if prior_only == 0 {
            for n in 0..6 {
                let g = j1_zero[n];
                let r11 = sd_1[0] * z_1[0][g];
                let r12 = sd_1[1] * (rho * z_1[0][g] + l22 * z_1[1][g]);
                let mu =
                    intercept + xc[n][0] * b[0] + xc[n][1] * b[1] + r11 * z11[n] + r12 * z12[n];
                lp += normal_lpdf(y[n], mu, sigma);
            }
        }
        lp
    };

    for prior_only in [0_i64, 1_i64] {
        let ref_data = DataEnv::new()
            .with_dim("N", 6)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_dim("N_1", 3)
            .with_dim("M_1", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_indices("J_1", &j1_zero)
            .with_reals("Z_1_1", z11.clone())
            .with_reals("Z_1_2", z12.clone())
            .with_ints("prior_only", vec![prior_only]);

        let bound_data = BoundData::new()
            .with_dim("N", 6)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_dim("N_1", 3)
            .with_dim("M_1", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_indices("J_1", &j1_zero)
            .with_reals("Z_1_1", z11.clone())
            .with_reals("Z_1_2", z12.clone())
            .with_ints("prior_only", vec![prior_only]);

        // 1. Exact RefInterpreter density parity (<= 1e-12, zero offset!)
        let b = [0.7, -0.4];
        let intercept = 0.25;
        let sigma = 1.3;
        let sd_1 = [0.8, 0.55];
        let z_1 = [[0.2, -0.6, 0.9], [-0.3, 0.5, -0.1]];
        let rho = 0.35_f64;
        let l22 = (1.0 - rho * rho).sqrt();
        let params = ParamEnv::new()
            .with_reals("b", b.to_vec())
            .with_real("Intercept", intercept)
            .with_real("sigma", sigma)
            .with_reals("sd_1", sd_1.to_vec())
            .with_reals("z_1", z_1.concat())
            .with_reals("L_1", vec![1.0, 0.0, rho, l22]);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exact_lp = exact_constrained_stan(b, intercept, sigma, sd_1, z_1, rho, prior_only);
        assert!(
            (ref_lp - exact_lp).abs() < 1e-12 * (1.0 + exact_lp.abs()),
            "prior_only={prior_only}: RefInterpreter ({ref_lp:.15}) != exact Stan ({exact_lp:.15})\n{}",
            imported.num_source
        );

        // 2. CompiledDensity (`ReducedPosterior`) value + AD gradient parity against exact Stan + bijector Jacobians!
        let plan = compile_plan(&imported.model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile_plan failed: {e}\n{}", imported.num_source));
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap_or_else(|e| {
            panic!(
                "ReducedPosterior::bind failed: {e}\n{}",
                imported.num_source
            )
        });
        let layout = post.layout().clone();
        // Pack unconstrained vector according to layout offsets.
        let mut q = vec![0.0_f64; layout.total_dim];
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &layout.vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let set = |q: &mut [f64], name: &str, vals: &[f64]| {
            let (off, len) = idx_map[name];
            assert_eq!(len, vals.len(), "len mismatch for {name}");
            q[off..off + len].copy_from_slice(vals);
        };
        set(&mut q, "b", &b);
        set(&mut q, "Intercept", &[intercept]);
        set(&mut q, "sigma", &[sigma.ln()]);
        set(&mut q, "sd_1", &[sd_1[0].ln(), sd_1[1].ln()]);
        set(&mut q, "z_1", &z_1.concat());
        set(&mut q, "L_1", &[rho.atanh()]);

        let eval_exact_unconstrained = |q_vec: &[f64]| -> f64 {
            let get = |name: &str| {
                let (off, len) = idx_map[name];
                &q_vec[off..off + len]
            };
            let bv = get("b");
            let iv = get("Intercept")[0];
            let ls = get("sigma")[0];
            let lsd = get("sd_1");
            let zv = get("z_1");
            let y_rho = get("L_1")[0];
            let r = y_rho.tanh();
            // Positive bijector Jacobian: +log(sigma) + log(sd_1[0]) + log(sd_1[1]).
            // CholeskyCorr 2x2 CPC bijector Jacobian: d(tanh(y))/dy = sech^2(y) = 1 - r^2,
            // log|J| = log(1 - r^2) (see `BijectorKind::CholeskyCorr`).
            let jac = ls + lsd[0] + lsd[1] + (1.0 - r * r).ln();
            exact_constrained_stan(
                [bv[0], bv[1]],
                iv,
                ls.exp(),
                [lsd[0].exp(), lsd[1].exp()],
                [[zv[0], zv[1], zv[2]], [zv[3], zv[4], zv[5]]],
                r,
                prior_only,
            ) + jac
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact_unconstrained, 1e-12);
        let threaded_data = bound_data.with_ints("grain", vec![4]);
        for model in [&derived_width, &supplied_width] {
            verify_compiled_exact_and_fd(
                model,
                &threaded_data,
                &q,
                eval_exact_unconstrained,
                1e-12,
            );
        }
    }
}

fn threaded_varying_slopes(serial: &str) -> String {
    let (begin, likelihood) = serial
        .split_once("// likelihood including constants")
        .unwrap();
    let (_, end) = likelihood
        .split_once("// priors including constants")
        .unwrap();
    let helpers = r"
functions {
  array[] int sequence(int start, int end) {
    array[end-start+1] int seq;
    for (n in 1:num_elements(seq)) seq[n] = n+start-1;
    return seq;
  }
  real partial_log_lik_lpmf(array[] int seq, int start, int end, data vector Y,
          data matrix Xc, vector b, real alpha, real sigma, data array[] int J,
          data vector z1, data vector z2, vector r1, vector r2) {
    real ptarget = 0;
    int N = end-start+1;
    vector[N] mu = rep_vector(0.0,N);
    mu += alpha;
    for (n in 1:N) {
      int nn = n+start-1;
      mu[n] += r1[J[nn]] * z1[nn] + r2[J[nn]] * z2[nn];
    }
    ptarget += normal_id_glm_lpdf(Y[start:end] | Xc[start:end], mu, b, sigma);
    return ptarget;
  }
";
    let header = begin
        .replace("functions {", helpers)
        .replace("int prior_only;", "int prior_only; int grain;")
        .replace(
            "transformed data {",
            "transformed data { array[N] int seq = sequence(1,N);",
        );
    format!(
        "{header}
    if (!prior_only) {{
      target += reduce_sum(partial_log_lik_lpmf, seq, grain, Y, Xc, b, Intercept,
                           sigma, J_1, Z_1_1, Z_1_2, r_1_1, r_1_2);
    }}
    {end}"
    )
}

/// Fixture 2: Realistic `brms::make_stancode(y ~ x1 + x2, decomp = "QR")` with `qr_thin_Q`,
/// `qr_thin_R`, `inverse`, `for (i in 2:K)` centering, `if (!prior_only)`, and exact posterior
/// equivalence `XQ * bQ == Xc * beta` verified on BOTH `RefInterpreter` AND `CompiledDensity`!
#[test]
fn brms_qr_decomposed_glm_and_posterior_equivalence() {
    let qr_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
  int prior_only;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  matrix[N, Kc] XQ;
  matrix[Kc, Kc] XR;
  matrix[Kc, Kc] XR_inv;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
  XQ = qr_thin_Q(Xc) * sqrt(N - 1);
  XR = qr_thin_R(Xc) / sqrt(N - 1);
  XR_inv = inverse(XR);
}
parameters {
  vector[Kc] bQ;
  real Intercept;
  real<lower=0> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  if (!prior_only) {
    target += normal_id_glm_lpdf(Y | XQ, Intercept, bQ, sigma);
  }
  target += lprior;
}
generated quantities {
  vector[Kc] b = XR_inv * bQ;
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let plain_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
  int prior_only;
}
transformed data {
  int Kc = K - 1;
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  vector[Kc] b;
  real Intercept;
  real<lower=0> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  if (!prior_only) {
    target += normal_id_glm_lpdf(Y | Xc, Intercept, b, sigma);
  }
  target += lprior;
}
";
    let imp_qr = import(qr_stan);
    let imp_plain = import(plain_stan);
    assert!(imp_qr.num_source.contains("qr_thin_Q("));
    assert!(imp_qr.num_source.contains("qr_thin_R("));
    assert!(imp_qr.num_source.contains("inverse("));

    let n = 6usize;
    let y = vec![2.3, 0.4, -1.1, 3.5, 1.2, -0.7];
    let x = vec![
        1.0, 1.2, -0.5, //
        1.0, -0.4, 1.7, //
        1.0, 0.8, 0.2, //
        1.0, 2.1, -1.3, //
        1.0, -1.5, 0.6, //
        1.0, 0.3, -0.9,
    ];
    let mean1 = (0..n).map(|i| x[i * 3 + 1]).sum::<f64>() / 6.0;
    let mean2 = (0..n).map(|i| x[i * 3 + 2]).sum::<f64>() / 6.0;
    let mut xc_flat = Vec::with_capacity(n * 2);
    for i in 0..n {
        xc_flat.push(x[i * 3 + 1] - mean1);
        xc_flat.push(x[i * 3 + 2] - mean2);
    }
    let (q_mat, r_mat) = qr_thin_row_major(n, 2, &xc_flat).expect("qr_thin succeeds");
    let scale = 5.0_f64.sqrt();
    let xq: Vec<f64> = q_mat.iter().map(|v| v * scale).collect();
    let xr: Vec<f64> = r_mat.iter().map(|v| v / scale).collect();
    let xr_inv = matrix_inverse_row_major(2, &xr).expect("XR invertible");

    // Verify Q * R == Xc and XQ * XR == Xc and XR * XR_inv == I.
    for i in 0..n {
        for j in 0..2 {
            let recon = xq[i * 2] * xr[j] + xq[i * 2 + 1] * xr[2 + j];
            assert!((recon - xc_flat[i * 2 + j]).abs() < 1e-13);
        }
    }
    for i in 0..2 {
        for j in 0..2 {
            let id = xr[i * 2] * xr_inv[j] + xr[i * 2 + 1] * xr_inv[2 + j];
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((id - exp).abs() < 1e-13);
        }
    }

    // Choose beta and transform to bQ = XR * beta so XQ * bQ == Xc * beta!
    let beta = [1.4, -0.85];
    let bq = [
        xr[0] * beta[0] + xr[1] * beta[1],
        xr[2] * beta[0] + xr[3] * beta[1],
    ];
    let intercept = 0.6;
    let sigma = 0.9;

    for prior_only in [0_i64, 1_i64] {
        let ref_data = DataEnv::new()
            .with_dim("N", n)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);
        let bound_data = BoundData::new()
            .with_dim("N", n)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);

        let qr_params = ParamEnv::new()
            .with_reals("bQ", bq.to_vec())
            .with_real("Intercept", intercept)
            .with_real("sigma", sigma);
        let plain_params = ParamEnv::new()
            .with_reals("b", beta.to_vec())
            .with_real("Intercept", intercept)
            .with_real("sigma", sigma);

        let lp_qr = log_density(&imp_qr, &ref_data, &qr_params);
        let lp_plain = log_density(&imp_plain, &ref_data, &plain_params);
        assert!(
            (lp_qr - lp_plain).abs() < 1e-12 * (1.0 + lp_plain.abs()),
            "prior_only={prior_only}: QR logp ({lp_qr:.15}) != plain logp ({lp_plain:.15})"
        );

        let plan = compile_plan(&imp_qr.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let layout = post.layout().clone();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &layout.vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let mut q_vec = vec![0.0; layout.total_dim];
        q_vec[idx_map["bQ"].0..idx_map["bQ"].0 + 2].copy_from_slice(&bq);
        q_vec[idx_map["Intercept"].0] = intercept;
        q_vec[idx_map["sigma"].0] = sigma.ln();

        let exact_unconstrained = |qv: &[f64]| -> f64 {
            let bqv = &qv[idx_map["bQ"].0..idx_map["bQ"].0 + 2];
            let iv = qv[idx_map["Intercept"].0];
            let ls = qv[idx_map["sigma"].0];
            let s = ls.exp();
            let mut lp =
                student_t_lpdf(iv, 3.0, 0.0, 2.5) + student_t_lpdf(s, 3.0, 0.0, 2.5) + LN_2 + ls;
            if prior_only == 0 {
                for i in 0..n {
                    let mu = iv + xq[i * 2] * bqv[0] + xq[i * 2 + 1] * bqv[1];
                    lp += normal_lpdf(y[i], mu, s);
                }
            }
            lp
        };
        verify_compiled_exact_and_fd(&imp_qr, &bound_data, &q_vec, exact_unconstrained, 1e-12);
    }
}

/// Fixture 3: `brms::make_stancode(bf(y | mi() ~ x))` missing-outcome scatter AND
/// missing-predictor scatter (`Yl[Jmi] = Ymi` / `Xl[Jmi_x] = Xmi`), verifying exact
/// `log_density`, `O(N)` AD gradient w.r.t. `Ymi`/`Xmi`, zero sensitivity to dummy
/// observed slots at `Jmi`, and both `prior_only = 0` and `prior_only = 1`!
#[test]
fn brms_missing_outcome_and_missing_predictor_scatter_parity() {
    let missing_outcome_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> Nmi;
  array[Nmi] int<lower=1> Jmi;
  int<lower=1> Kc;
  matrix[N, Kc] Xc;
  int prior_only;
}
parameters {
  vector[Nmi] Ymi;
  vector[Kc] b;
  real Intercept;
  real<lower=0> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  if (!prior_only) {
    vector[N] Yl = Y;
    Yl[Jmi] = Ymi;
    target += normal_id_glm_lpdf(Yl | Xc, Intercept, b, sigma);
  }
  target += lprior;
}
";
    let imported = import(missing_outcome_stan);
    assert!(
        imported.num_source.contains("scatter("),
        "expected declarative `scatter(...)` in emitted .num:\n{}",
        imported.num_source
    );

    // N = 5, missing indices (0-based) = [1, 3]. Put wildly different dummy values at Jmi to
    // verify observed dummy slots are 100% overwritten and have zero gradient / value effect.
    let y_dummy_a = vec![1.0, -9999.0, 2.5, 12345.0, -0.5];
    let y_dummy_b = vec![1.0, 77777.0, 2.5, -4242.0, -0.5];
    let jmi = vec![1usize, 3];
    let xc = vec![0.4, -0.7, 1.1, -0.2, 0.9];

    for (y_vec, prior_only) in [
        (&y_dummy_a, 0_i64),
        (&y_dummy_b, 0_i64),
        (&y_dummy_a, 1_i64),
    ] {
        let ref_data = DataEnv::new()
            .with_dim("N", 5)
            .with_dim("Nmi", 2)
            .with_dim("Kc", 1)
            .with_reals("Y", y_vec.clone())
            .with_indices("Jmi", &jmi)
            .with_reals("Xc", xc.clone())
            .with_ints("prior_only", vec![prior_only]);
        let bound_data = BoundData::new()
            .with_dim("N", 5)
            .with_dim("Nmi", 2)
            .with_dim("Kc", 1)
            .with_reals("Y", y_vec.clone())
            .with_indices("Jmi", &jmi)
            .with_reals("Xc", xc.clone())
            .with_ints("prior_only", vec![prior_only]);

        let ymi = [0.35, -1.25];
        let b = [0.8];
        let intercept = 0.2;
        let sigma = 1.1;

        let exact_stan = |ymi_v: [f64; 2], b_v: f64, iv: f64, s: f64| -> f64 {
            let mut lp =
                student_t_lpdf(iv, 3.0, 0.0, 2.5) + student_t_lpdf(s, 3.0, 0.0, 2.5) + LN_2;
            if prior_only == 0 {
                let yl = [y_vec[0], ymi_v[0], y_vec[2], ymi_v[1], y_vec[4]];
                for i in 0..5 {
                    lp += normal_lpdf(yl[i], iv + xc[i] * b_v, s);
                }
            }
            lp
        };

        let params = ParamEnv::new()
            .with_reals("Ymi", ymi.to_vec())
            .with_reals("b", b.to_vec())
            .with_real("Intercept", intercept)
            .with_real("sigma", sigma);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_stan(ymi, b[0], intercept, sigma);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "RefInterpreter ({ref_lp:.15}) != exact ({exp_lp:.15})"
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let layout = post.layout().clone();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &layout.vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let mut q = vec![0.0; layout.total_dim];
        q[idx_map["Ymi"].0..idx_map["Ymi"].0 + 2].copy_from_slice(&ymi);
        q[idx_map["b"].0] = b[0];
        q[idx_map["Intercept"].0] = intercept;
        q[idx_map["sigma"].0] = sigma.ln();

        verify_compiled_exact_and_fd(
            &imported,
            &bound_data,
            &q,
            |qv| {
                let ymi_off = idx_map["Ymi"].0;
                let ls = qv[idx_map["sigma"].0];
                exact_stan(
                    [qv[ymi_off], qv[ymi_off + 1]],
                    qv[idx_map["b"].0],
                    qv[idx_map["Intercept"].0],
                    ls.exp(),
                ) + ls
            },
            1e-12,
        );

        // Also check exact closed-form gradient w.r.t. Ymi directly (`-(Ymi[k] - mu[Jmi[k]]) / sigma^2`).
        let mut scratch = ReducedScratch::default();
        let mut grad = vec![0.0; q.len()];
        let _ = post.eval_value_grad(&q, &mut grad, &mut scratch);
        let ymi_off = idx_map["Ymi"].0;
        for (k, &row) in jmi.iter().enumerate() {
            let expected_g = if prior_only == 0 {
                let mu = intercept + xc[row] * b[0];
                -(ymi[k] - mu) / (sigma * sigma)
            } else {
                0.0
            };
            assert!(
                (grad[ymi_off + k] - expected_g).abs() < 1e-12,
                "Ymi[{k}] grad {} != analytic {expected_g}",
                grad[ymi_off + k]
            );
        }
    }

    // Missing predictor model: `Xl = X_obs; Xl[Jmi_x] = Xmi;` used in both imputation prior and linear predictor!
    let missing_pred_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector[N] X_obs;
  int<lower=1> Nmi_x;
  array[Nmi_x] int<lower=1> Jmi_x;
  int prior_only;
}
parameters {
  vector[Nmi_x] Xmi;
  real b_x;
  real Intercept;
  real<lower=0> sigma;
  real mu_x;
  real<lower=0> sigma_x;
}
model {
  if (!prior_only) {
    vector[N] Xl = X_obs;
    Xl[Jmi_x] = Xmi;
    target += normal_lpdf(Xl | mu_x, sigma_x);
    target += normal_lpdf(Y | Intercept + b_x * Xl, sigma);
  }
  target += normal_lpdf(b_x | 0, 2);
  target += normal_lpdf(Intercept | 0, 2);
  target += normal_lpdf(mu_x | 0, 2);
  target += student_t_lpdf(sigma | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  target += student_t_lpdf(sigma_x | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
";
    let imp_pred = import(missing_pred_stan);
    let y_p = vec![1.5, -0.2, 2.4, 0.8];
    let x_obs = vec![0.3, -999.0, 1.2, 0.5];
    let jmi_x = vec![1usize];
    let bound_p = BoundData::new()
        .with_dim("N", 4)
        .with_dim("Nmi_x", 1)
        .with_reals("Y", y_p.clone())
        .with_reals("X_obs", x_obs.clone())
        .with_indices("Jmi_x", &jmi_x)
        .with_ints("prior_only", vec![0]);
    let plan_p = compile_plan(&imp_pred.model, CompileOptions::default()).unwrap();
    let post_p = ReducedPosterior::bind(plan_p, &bound_p).unwrap();
    let layout_p = post_p.layout().clone();
    let mut imap = std::collections::BTreeMap::new();
    for v in &layout_p.vars {
        imap.insert(v.name.as_str(), v.offset);
    }
    let mut qp = vec![0.0; layout_p.total_dim];
    qp[imap["Xmi"]] = -0.45;
    qp[imap["b_x"]] = 1.1;
    qp[imap["Intercept"]] = 0.3;
    qp[imap["sigma"]] = 0.8_f64.ln();
    qp[imap["mu_x"]] = 0.1;
    qp[imap["sigma_x"]] = 1.2_f64.ln();
    verify_compiled_exact_and_fd(
        &imp_pred,
        &bound_p,
        &qp,
        |qv| {
            let xmi = qv[imap["Xmi"]];
            let bx = qv[imap["b_x"]];
            let iv = qv[imap["Intercept"]];
            let ls = qv[imap["sigma"]];
            let s = ls.exp();
            let mux = qv[imap["mu_x"]];
            let lsx = qv[imap["sigma_x"]];
            let sx = lsx.exp();
            let xl = [x_obs[0], xmi, x_obs[2], x_obs[3]];
            let mut lp = normal_lpdf(bx, 0.0, 2.0)
                + normal_lpdf(iv, 0.0, 2.0)
                + normal_lpdf(mux, 0.0, 2.0)
                + student_t_lpdf(s, 3.0, 0.0, 2.5)
                + LN_2
                + student_t_lpdf(sx, 3.0, 0.0, 2.5)
                + LN_2
                + ls
                + lsx;
            for i in 0..4 {
                lp += normal_lpdf(xl[i], mux, sx) + normal_lpdf(y_p[i], iv + bx * xl[i], s);
            }
            lp
        },
        1e-12,
    );
}

/// Deliverable 2 exhaustive soundness check:
/// - `loc == 0` for `student_t`, `normal`, `cauchy` (both `k == M` and `k != M`, and parameter scale `tau`!)
/// - `loc != 0` for `student_t` (exact constant normalizer), `normal` (exact `| trunc(0, _)` even with param loc/scale!), `cauchy` (`| trunc(0, _)`).
/// - Cross-block `real lprior = 0;` in `transformed parameters` incremented in `model`.
#[test]
fn brms_truncated_sd_prior_normalizers_exact_log_density_and_grad() {
    let stan = r"
data {
  int<lower=1> M;
}
parameters {
  real<lower=0> tau;
  vector<lower=0>[M] sd_t_m;
  vector<lower=0>[M] sd_t_1;
  real<lower=0> sd_t_shift;
  real<lower=0> sd_norm_0;
  real<lower=0> sd_norm_shift;
  real<lower=0> sd_cauchy_0;
  real<lower=0> sd_cauchy_shift;
  real mu_p;
  real<lower=0> s_p;
  real<lower=0> sd_norm_dyn;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(tau | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  // Parameter-dependent scale with zero location: student_t_lccdf(0 | 3, 0, tau) == -ln(2)!
  lprior += student_t_lpdf(sd_t_m | 3, 0, tau) - M * student_t_lccdf(0 | 3, 0, tau);
  // Mismatch k=1 vs vector len M=3: exact (1 - M) * ln(2) offset preserves <= 1e-12 parity!
  lprior += student_t_lpdf(sd_t_1 | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  // Non-zero location Student-t: exact constant -student_t_lccdf(0 | 3, 1.2, 2.5)!
  lprior += student_t_lpdf(sd_t_shift | 3, 1.2, 2.5) - 1 * student_t_lccdf(0 | 3, 1.2, 2.5);
  lprior += normal_lpdf(sd_norm_0 | 0, 2.0) - 1 * normal_lccdf(0 | 0, 2.0);
  lprior += normal_lpdf(sd_norm_shift | 1.0, 2.0) - 1 * normal_lccdf(0 | 1.0, 2.0);
  lprior += cauchy_lpdf(sd_cauchy_0 | 0, 1.5) - 1 * cauchy_lccdf(0 | 0, 1.5);
  lprior += cauchy_lpdf(sd_cauchy_shift | -0.8, 1.5) - 1 * cauchy_lccdf(0 | -0.8, 1.5);
  lprior += normal_lpdf(mu_p | 0, 2.0);
  lprior += student_t_lpdf(s_p | 4, 0, 1.0) - 1 * student_t_lccdf(0 | 4, 0, 1.0);
  // Non-zero parameter location & scale for Normal -> exact `| trunc(0, _)` with exact AD grad!
  lprior += normal_lpdf(sd_norm_dyn | mu_p, s_p) - 1 * normal_lccdf(0 | mu_p, s_p);
}
model {
  target += lprior;
}
";
    let imported = import(stan);
    assert!(imported.num_source.contains("half_student_t(3, tau)"));
    assert!(imported.num_source.contains("half_normal(2)"));
    assert!(imported.num_source.contains("half_cauchy(1.5)"));
    assert!(imported.num_source.contains("| trunc(0, _)"));

    let bound_data = BoundData::new().with_dim("M", 3);
    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
    let layout = post.layout().clone();
    let mut imap = std::collections::BTreeMap::new();
    for v in &layout.vars {
        imap.insert(v.name.as_str(), (v.offset, v.len));
    }
    let mut q = vec![0.0; layout.total_dim];
    let set = |q: &mut [f64], name: &str, vals: &[f64]| {
        let (off, len) = imap[name];
        assert_eq!(len, vals.len());
        q[off..off + len].copy_from_slice(vals);
    };
    set(&mut q, "tau", &[1.4_f64.ln()]);
    set(
        &mut q,
        "sd_t_m",
        &[0.5_f64.ln(), 1.2_f64.ln(), 2.1_f64.ln()],
    );
    set(
        &mut q,
        "sd_t_1",
        &[0.7_f64.ln(), 0.9_f64.ln(), 1.6_f64.ln()],
    );
    set(&mut q, "sd_t_shift", &[1.8_f64.ln()]);
    set(&mut q, "sd_norm_0", &[0.9_f64.ln()]);
    set(&mut q, "sd_norm_shift", &[1.3_f64.ln()]);
    set(&mut q, "sd_cauchy_0", &[1.1_f64.ln()]);
    set(&mut q, "sd_cauchy_shift", &[0.6_f64.ln()]);
    set(&mut q, "mu_p", &[0.4]);
    set(&mut q, "s_p", &[1.3_f64.ln()]);
    set(&mut q, "sd_norm_dyn", &[1.5_f64.ln()]);

    verify_compiled_exact_and_fd(
        &imported,
        &bound_data,
        &q,
        |qv| {
            let get = |name: &str| {
                let (off, len) = imap[name];
                &qv[off..off + len]
            };
            let ltau = get("tau")[0];
            let tau = ltau.exp();
            let lsdtm = get("sd_t_m");
            let lsdt1 = get("sd_t_1");
            let lsdtsh = get("sd_t_shift")[0];
            let lsn0 = get("sd_norm_0")[0];
            let lsnsh = get("sd_norm_shift")[0];
            let lsc0 = get("sd_cauchy_0")[0];
            let lscsh = get("sd_cauchy_shift")[0];
            let mup = get("mu_p")[0];
            let lsp = get("s_p")[0];
            let sp = lsp.exp();
            let lsndyn = get("sd_norm_dyn")[0];

            let mut lp = student_t_lpdf(tau, 3.0, 0.0, 2.5) + LN_2 + ltau;
            for &lx in lsdtm {
                lp += student_t_lpdf(lx.exp(), 3.0, 0.0, tau) + LN_2 + lx;
            }
            for &lx in lsdt1 {
                lp += student_t_lpdf(lx.exp(), 3.0, 0.0, 2.5) + lx;
            }
            lp += LN_2; // - 1 * student_t_lccdf(0 | 3, 0, 2.5)
            lp += student_t_lpdf(lsdtsh.exp(), 3.0, 1.2, 2.5) - student_t_lccdf(0.0, 3.0, 1.2, 2.5)
                + lsdtsh;
            lp += normal_lpdf(lsn0.exp(), 0.0, 2.0) + LN_2 + lsn0;
            lp += normal_lpdf(lsnsh.exp(), 1.0, 2.0) - normal_lccdf(-1.0 / 2.0) + lsnsh;
            lp += cauchy_lpdf(lsc0.exp(), 0.0, 1.5) + LN_2 + lsc0;
            lp += cauchy_lpdf(lscsh.exp(), -0.8, 1.5) - (1.5_f64.atan2(0.8) / PI).ln() + lscsh;
            lp += normal_lpdf(mup, 0.0, 2.0);
            lp += student_t_lpdf(sp, 4.0, 0.0, 1.0) + LN_2 + lsp;
            lp += normal_lpdf(lsndyn.exp(), mup, sp) - normal_lccdf(-mup / sp) + lsndyn;
            lp
        },
        1e-12,
    );

    // Soundness negative control: parameter-dependent non-zero location in student_t_lccdf must be refused!
    refused(
        r"
parameters { real mu; real<lower=0> sd; }
model {
  mu ~ normal(0, 1);
  target += student_t_lpdf(sd | 3, mu, 2.5) - 1 * student_t_lccdf(0 | 3, mu, 2.5);
}
",
    );
}

/// Deliverables 1, 3, and 5 additional coverage:
/// - `if (flag == 0) { ... } else { ... }` conditional assignments & branches
/// - General `A' * B`, `A * B'`, `transpose(diag_pre_multiply(sd, L) * z) * W` matrix products
/// - Soundness refusals: parameter-dependent `if (b > 0)`, `qr_thin_Q(param_mat)`, `inverse(param_mat)`
#[test]
fn brms_conditionals_transpose_products_and_soundness_refusals() {
    // 1. `if (flag == 0) { ... } else { ... }` with conditional outer variable update & branch likelihoods
    let cond_stan = r"
data {
  int<lower=1> N;
  vector[N] y;
  vector[N] x;
  int flag;
}
parameters {
  real b;
  real<lower=0> sigma;
}
model {
  vector[N] eta = rep_vector(0.0, N);
  if (flag == 0) {
    eta = b * x;
    target += normal_lpdf(y | eta, sigma);
  } else {
    eta = -b * x;
    target += normal_lpdf(y | eta, 2.0 * sigma);
  }
  b ~ normal(0, 2);
  sigma ~ exponential(1);
}
";
    let imp_cond = import(cond_stan);
    let y = vec![0.5, -1.2, 1.8];
    let x = vec![1.0, -0.5, 2.0];
    for flag in [0_i64, 1_i64] {
        let bound = BoundData::new()
            .with_dim("N", 3)
            .with_reals("y", y.clone())
            .with_reals("x", x.clone())
            .with_ints("flag", vec![flag]);
        let plan = compile_plan(&imp_cond.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound).unwrap();
        let mut imap = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            imap.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; 2];
        q[imap["b"]] = 0.65;
        q[imap["sigma"]] = 1.2_f64.ln();
        verify_compiled_exact_and_fd(
            &imp_cond,
            &bound,
            &q,
            |qv| {
                let bv = qv[imap["b"]];
                let ls = qv[imap["sigma"]];
                let s = ls.exp();
                let mut lp = normal_lpdf(bv, 0.0, 2.0) - s + ls;
                for i in 0..3 {
                    if flag == 0 {
                        lp += normal_lpdf(y[i], bv * x[i], s);
                    } else {
                        lp += normal_lpdf(y[i], -bv * x[i], 2.0 * s);
                    }
                }
                lp
            },
            1e-12,
        );
    }

    // 2. General transpose matrix products `A' * B` and `(diag_pre_multiply(sd, L) * z)' * W`
    let mat_stan = r"
data {
  int<lower=1> K;
  int<lower=1> M;
  int<lower=1> N;
  matrix[K, M] A;
  matrix[K, N] B;
  matrix[M, N] Y;
}
parameters {
  real<lower=0> sigma;
  real scale;
}
transformed parameters {
  matrix[M, N] C = scale * (A' * B);
}
model {
  scale ~ normal(0, 2);
  sigma ~ exponential(1);
  to_vector(Y) ~ normal(to_vector(C), sigma);
}
";
    let imp_mat = import(mat_stan);
    assert!(imp_mat.num_source.contains("transpose(A) @ B"));
    let a = vec![1.0, -0.5, 0.2, 0.8, -1.1, 0.4]; // 3 x 2
    let b = vec![0.3, 0.7, -0.2, 1.2, -0.4, 0.6, 0.5, -0.9, 1.1]; // 3 x 3
    let y_m = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6]; // 2 x 3
    let bound_m = BoundData::new()
        .with_dim("K", 3)
        .with_dim("M", 2)
        .with_dim("N", 3)
        .with_reals("A", a.clone())
        .with_reals("B", b.clone())
        .with_reals("Y", y_m.clone());
    let plan_m = compile_plan(&imp_mat.model, CompileOptions::default()).unwrap();
    let post_m = ReducedPosterior::bind(plan_m, &bound_m).unwrap();
    let mut imap = std::collections::BTreeMap::new();
    for v in &post_m.layout().vars {
        imap.insert(v.name.as_str(), v.offset);
    }
    let mut qm = vec![0.0; 2];
    qm[imap["scale"]] = 0.75;
    qm[imap["sigma"]] = 0.9_f64.ln();
    verify_compiled_exact_and_fd(
        &imp_mat,
        &bound_m,
        &qm,
        |qv| {
            let sc = qv[imap["scale"]];
            let ls = qv[imap["sigma"]];
            let s = ls.exp();
            let mut lp = normal_lpdf(sc, 0.0, 2.0) - s + ls;
            for i in 0..2 {
                for j in 0..3 {
                    let dot = (0..3).map(|k| a[k * 2 + i] * b[k * 3 + j]).sum::<f64>();
                    lp += normal_lpdf(y_m[i * 3 + j], sc * dot, s);
                }
            }
            lp
        },
        1e-12,
    );

    // 3. Soundness negative controls
    let (c1, _, _) =
        refused("parameters { real b; } model { b ~ normal(0, 1); if (b > 0) target += -b; }");
    assert_eq!(c1, "if");
    refused(
        "data { int N; int K; } parameters { matrix[N, K] X; } transformed parameters { matrix[N, K] Q = qr_thin_Q(X); } model { to_vector(X) ~ std_normal(); target += sum(Q); }",
    );
    refused(
        "data { int K; } parameters { matrix[K, K] A; } transformed parameters { matrix[K, K] Ai = inverse(A); } model { to_vector(A) ~ std_normal(); target += sum(Ai); }",
    );
}

/// Astra R1 P1 #1: Consumption-site `if` guard MUST gate expanded `lprior` / accumulator terms
/// (both unconditional accumulation consumed inside `if (flag)` and nested accumulation+consumption guards).
#[test]
fn astra_r1_guarded_accumulator_consumption_gates_all_terms() {
    let stan = r"
data {
  int flag;
  int flag_obs;
  real y;
}
parameters {
  real b;
  real<lower=0> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(b | 0, 1);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  real llik = 0;
  if (flag_obs) {
    llik += normal_lpdf(y | b, sigma);
  }
  if (flag) {
    target += lprior;
    target += llik;
  }
}
";
    let imported = import(stan);
    let y_val = 1.3;
    let b_val = 0.7;
    let sigma_val = 1.4;

    for (flag, flag_obs) in [(0_i64, 0_i64), (0, 1), (1, 0), (1, 1)] {
        let ref_data = DataEnv::new()
            .with_ints("flag", vec![flag])
            .with_ints("flag_obs", vec![flag_obs])
            .with_real("y", y_val);
        let bound_data = BoundData::new()
            .with_ints("flag", vec![flag])
            .with_ints("flag_obs", vec![flag_obs])
            .with_reals("y", vec![y_val]);

        let exact_constrained = |bv: f64, sv: f64| -> f64 {
            let mut lp = 0.0;
            if flag != 0 {
                lp += normal_lpdf(bv, 0.0, 1.0) + student_t_lpdf(sv, 3.0, 0.0, 2.5) + LN_2;
                if flag_obs != 0 {
                    lp += normal_lpdf(y_val, bv, sv);
                }
            }
            lp
        };

        let params = ParamEnv::new()
            .with_real("b", b_val)
            .with_real("sigma", sigma_val);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(b_val, sigma_val);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "flag={flag} flag_obs={flag_obs}: Ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut imap = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            imap.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; 2];
        q[imap["b"]] = b_val;
        q[imap["sigma"]] = sigma_val.ln();
        verify_compiled_exact_and_fd(
            &imported,
            &bound_data,
            &q,
            |qv| {
                let bv = qv[imap["b"]];
                let ls = qv[imap["sigma"]];
                exact_constrained(bv, ls.exp()) + ls
            },
            1e-12,
        );
    }
}

/// Astra R1 P1 #2: Truncated normalizer rewrite must NOT fire on vectorized hyperparameters
/// (where `normal_lccdf(0 | mu_vec, 1)` already sums over `M`, so `- M * normal_lccdf(...)`
/// subtracts `M^2` terms rather than `M`).
#[test]
fn astra_r1_vectorized_hyperparam_normalizer_is_not_misrewritten() {
    // Parameter vectorized `mu_vec` must be refused cleanly rather than collapsed to single `| trunc(0, _)`.
    refused(
        r"
data { int<lower=1> M; }
parameters {
  vector[M] mu_vec;
  vector<lower=0>[M] x;
}
model {
  mu_vec ~ std_normal();
  target += normal_lpdf(x | mu_vec, 1) - M * normal_lccdf(0 | mu_vec, 1);
}
",
    );
    // Data vectorized `mu_vec` must NOT be rewritten to `| trunc(0, _)` (it is a data constant).
    let imported = import(
        r"
data { int<lower=1> M; vector[M] mu_vec; }
parameters { vector<lower=0>[M] x; }
model {
  target += normal_lpdf(x | mu_vec, 1) - M * normal_lccdf(0 | mu_vec, 1);
}
",
    );
    assert!(
        !imported.num_source.contains("| trunc("),
        "vectorized data `mu_vec` must not be mis-rewritten to `| trunc(0, _)`: \n{}",
        imported.num_source
    );
}

/// Astra R1 P1 #3: Shifted `for (i in start:end)` loop must verify destination dimension equals
/// `end - start + 1` (never invent an extra `K`-th assignment on `vector[K] v; for (i in 2:K)`).
#[test]
fn astra_r1_shifted_loop_rejects_mismatched_destination_dim() {
    // Mismatched `vector[K]` with `for (i in 2:K)` leaves `v[K]` unassigned in Stan -> must refuse!
    refused(
        r"
data { int<lower=2> K; }
transformed data {
  vector[K] v;
  for (i in 2:K) v[i - 1] = i;
}
parameters { real a; }
model { a ~ normal(sum(v), 1); }
",
    );
    // Unproven independent data dim `Kc` (not proven equal to `K - 1`) -> must refuse!
    refused(
        r"
data { int<lower=2> K; int<lower=1> Kc; }
transformed data {
  vector[Kc] v;
  for (i in 2:K) v[i - 1] = i;
}
parameters { real a; }
model { a ~ normal(sum(v), 1); }
",
    );
    // Proven `int Kc = K - 1;` matches `2:K` length -> accepted and exact!
    let ok = import(
        r"
data { int<lower=2> K; }
transformed data {
  int Kc = K - 1;
  vector[Kc] v;
  for (i in 2:K) v[i - 1] = i;
}
parameters { real a; }
model { a ~ normal(sum(v), 1); }
",
    );
    let data = DataEnv::new().with_dim("K", 4).with_dim("Kc", 3);
    // v = [2, 3, 4], sum(v) = 9
    let lp = log_density(&ok, &data, &ParamEnv::new().with_real("a", 9.0));
    let expected = normal_lpdf(9.0, 9.0, 1.0);
    assert!((lp - expected).abs() < 1e-12);
}

/// Astra R1 P1 #4: Tail-stable dynamic Cauchy `lcdf` & `lccdf` in `CompiledDensity` at
/// `z = ±1e20`, `±1.0`, and `0.0` (value AND AD gradient parity, zero `-inf` cancellation!).
#[test]
fn astra_r1_cauchy_dynamic_lcdf_and_lccdf_tail_stability_and_grad() {
    let lccdf_stan = r"
data { real x; }
parameters { real mu; }
model { target += cauchy_lccdf(x | mu, 1.0); }
";
    let lcdf_stan = r"
data { real x; }
parameters { real mu; }
model { target += cauchy_lcdf(x | mu, 1.0); }
";
    let imp_lccdf = import(lccdf_stan);
    let imp_lcdf = import(lcdf_stan);

    let plan_cc = compile_plan(&imp_lccdf.model, CompileOptions::default()).unwrap();
    let plan_c = compile_plan(&imp_lcdf.model, CompileOptions::default()).unwrap();
    let bound = BoundData::new().with_reals("x", vec![0.0]);
    let post_cc = ReducedPosterior::bind(plan_cc, &bound).unwrap();
    let post_c = ReducedPosterior::bind(plan_c, &bound).unwrap();
    let mut scratch = ReducedScratch::default();

    // With x = 0 and scale = 1, standardized z = (x - mu) / 1 = -mu.
    // So mu = -z gives standardized argument z for both lccdf(z) and lcdf(z).
    for z in [-1e20_f64, -1.0, 0.0, 1.0, 1e20] {
        let mu = -z;
        // Exact Cauchy tail values & exact derivatives w.r.t. mu = -z:
        // d/dmu log S(x | mu, 1) = d/dmu log F(mu - x) = f(z) / S(z) > 0
        // d/dmu log F(x | mu, 1) = d/dmu log F(x - mu) = -f(z) / F(z) < 0
        let (exp_lccdf, exp_grad_cc) = if z > 1.0 {
            let s = (1.0 / z).atan() / PI;
            let f_over_s = (1.0 / (PI * (1.0 + z * z))) / s;
            // At z = 1e20, 1 + z^2 = z^2, s = 1/(pi*z), so f / s = 1 / z = 1e-20.
            let grad = if z.abs() > 1e8 { 1.0 / z } else { f_over_s };
            (s.ln(), grad)
        } else if z < -1.0 {
            let tail = (-1.0 / z).atan() / PI;
            let lccdf = (-tail).ln_1p();
            let s = 1.0 - tail;
            let grad = if z.abs() > 1e8 {
                1.0 / (PI * z * z)
            } else {
                1.0 / (PI * (1.0 + z * z) * s)
            };
            (lccdf, grad)
        } else {
            let s = 0.5 - z.atan() / PI;
            let grad = 1.0 / (PI * (1.0 + z * z) * s);
            (s.ln(), grad)
        };

        let (exp_lcdf, exp_grad_c) = if z < -1.0 {
            let f_val = (-1.0 / z).atan() / PI;
            let grad = if z.abs() > 1e8 {
                1.0 / z // negative since z < 0
            } else {
                -1.0 / (PI * (1.0 + z * z) * f_val)
            };
            (f_val.ln(), grad)
        } else if z > 1.0 {
            let tail = (1.0 / z).atan() / PI;
            let lcdf = (-tail).ln_1p();
            let f_val = 1.0 - tail;
            let grad = if z.abs() > 1e8 {
                -1.0 / (PI * z * z)
            } else {
                -1.0 / (PI * (1.0 + z * z) * f_val)
            };
            (lcdf, grad)
        } else {
            let f_val = 0.5 + z.atan() / PI;
            let grad = -1.0 / (PI * (1.0 + z * z) * f_val);
            (f_val.ln(), grad)
        };

        let mut g_cc = [0.0];
        let Outcome::Finite(val_cc) = post_cc.eval_value_grad(&[mu], &mut g_cc, &mut scratch)
        else {
            panic!("cauchy_lccdf failed at z={z:e}");
        };
        assert!(
            (val_cc - exp_lccdf).abs() <= 1e-12 * (1.0 + exp_lccdf.abs()),
            "cauchy_lccdf at z={z:e}: got {val_cc:.15}, expected {exp_lccdf:.15}"
        );
        assert!(
            (g_cc[0] - exp_grad_cc).abs() <= 1e-11 * exp_grad_cc.abs(),
            "cauchy_lccdf AD grad at z={z:e}: got {:e}, expected {:e}",
            g_cc[0],
            exp_grad_cc
        );

        let mut g_c = [0.0];
        let Outcome::Finite(val_c) = post_c.eval_value_grad(&[mu], &mut g_c, &mut scratch) else {
            panic!("cauchy_lcdf failed at z={z:e}");
        };
        assert!(
            (val_c - exp_lcdf).abs() <= 1e-12 * (1.0 + exp_lcdf.abs()),
            "cauchy_lcdf at z={z:e}: got {val_c:.15}, expected {exp_lcdf:.15}"
        );
        assert!(
            (g_c[0] - exp_grad_c).abs() <= 1e-11 * exp_grad_c.abs(),
            "cauchy_lcdf AD grad at z={z:e}: got {:e}, expected {:e}",
            g_c[0],
            exp_grad_c
        );

        // Relative finite-difference check on all points including z = ±1e20!
        let h = 1e-6 * mu.abs().max(1.0);
        if let (Outcome::Finite(p), Outcome::Finite(m)) = (
            post_cc.eval_value(&[mu + h], &mut scratch),
            post_cc.eval_value(&[mu - h], &mut scratch),
        ) {
            let fd = (p - m) / (2.0 * h);
            assert!(
                (g_cc[0] - fd).abs() <= 1e-5 * fd.abs(),
                "cauchy_lccdf FD at z={z:e}: AD={:e}, FD={:e}",
                g_cc[0],
                fd
            );
        }
        if let (Outcome::Finite(p), Outcome::Finite(m)) = (
            post_c.eval_value(&[mu + h], &mut scratch),
            post_c.eval_value(&[mu - h], &mut scratch),
        ) {
            let fd = (p - m) / (2.0 * h);
            assert!(
                (g_c[0] - fd).abs() <= 1e-5 * fd.abs(),
                "cauchy_lcdf FD at z={z:e}: AD={:e}, FD={:e}",
                g_c[0],
                fd
            );
        }
    }
}

/// Astra R1 P2 #5: `dense.rs` (`qr_thin_row_major` / `CompiledDensity`) and `math.rs`
/// (`qr_thin_ref` / `RefInterpreter`) agree identically on rank-deficient matrices (`[[0, 0], [1, 0]]`).
#[test]
fn astra_r1_rank_deficient_qr_agrees_across_dense_ref_and_compiled() {
    let qr_stan = r"
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  vector[N] y;
}
transformed data {
  matrix[N, K] Q = qr_thin_Q(X);
  matrix[K, K] R = qr_thin_R(X);
}
parameters {
  vector[K] b;
}
model {
  b ~ std_normal();
  y ~ normal(Q * (R * b), 1.0);
}
";
    let imported = import(qr_stan);
    for rank_def in [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 2.0, 2.0, 4.0],
        [0.0, 0.0, 0.0, 0.0],
    ] {
        // 1. dense.rs rejects rank-deficient matrix
        assert!(qr_thin_row_major(2, 2, &rank_def).is_err());

        // 2. RefInterpreter (`math.rs`) rejects rank-deficient matrix with Fault
        let ref_data = DataEnv::new()
            .with_dim("N", 2)
            .with_dim("K", 2)
            .with_reals("X", rank_def.to_vec())
            .with_reals("y", vec![0.5, -0.5]);
        let params = ParamEnv::new().with_reals("b", vec![0.2, -0.3]);
        let ref_out = numenomics_ref::RefInterpreter::new(&imported.model)
            .eval_log_density(&ref_data, &params);
        assert!(
            matches!(ref_out, Outcome::Fault { .. }),
            "expected RefInterpreter Fault for rank-deficient QR {rank_def:?}, got {ref_out:?}"
        );

        // 3. CompiledDensity (`dense.rs`) rejects rank-deficient matrix at bind() time
        let bound = BoundData::new()
            .with_dim("N", 2)
            .with_dim("K", 2)
            .with_reals("X", rank_def.to_vec())
            .with_reals("y", vec![0.5, -0.5]);
        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        assert!(
            ReducedPosterior::bind(plan, &bound).is_err(),
            "expected CompiledDensity bind error for rank-deficient QR {rank_def:?}"
        );
    }

    // Astra R2 P2: column-relative rank criterion cleanly accepts full-rank differently-scaled
    // orthogonal columns `diag(1.0, 1e-14)` identically in `dense.rs` and `math.rs` (`Q == I`,
    // `R == diag(1.0, 1e-14)`).
    let diag_scaled = [1.0, 0.0, 0.0, 1e-14];
    let (q_dense, r_dense) =
        qr_thin_row_major(2, 2, &diag_scaled).expect("diag(1, 1e-14) is full rank in dense.rs");
    assert_eq!(q_dense, vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(r_dense, vec![1.0, 0.0, 0.0, 1e-14]);

    let ref_data = DataEnv::new()
        .with_dim("N", 2)
        .with_dim("K", 2)
        .with_reals("X", diag_scaled.to_vec())
        .with_reals("y", vec![0.5, -0.5]);
    let bound_scaled = BoundData::new()
        .with_dim("N", 2)
        .with_dim("K", 2)
        .with_reals("X", diag_scaled.to_vec())
        .with_reals("y", vec![0.5, -0.5]);
    let params = ParamEnv::new().with_reals("b", vec![0.2, -0.3]);
    let Outcome::Finite(ref_lp) =
        numenomics_ref::RefInterpreter::new(&imported.model).eval_log_density(&ref_data, &params)
    else {
        panic!("RefInterpreter should accept full-rank diag(1, 1e-14)");
    };
    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_scaled)
        .expect("CompiledDensity should accept full-rank diag(1, 1e-14)");
    let mut grad = [0.0; 2];
    let mut scratch = ReducedScratch::default();
    let Outcome::Finite(comp_lp) = post.eval_value_grad(&[0.2, -0.3], &mut grad, &mut scratch)
    else {
        panic!("CompiledDensity evaluation failed on diag(1, 1e-14)");
    };
    let expected_lp = normal_lpdf(0.2, 0.0, 1.0)
        + normal_lpdf(-0.3, 0.0, 1.0)
        + normal_lpdf(0.5, 0.2, 1.0)
        + normal_lpdf(-0.5, -0.3e-14, 1.0);
    assert!((ref_lp - expected_lp).abs() < 1e-12);
    assert!((comp_lp - ref_lp).abs() < 1e-12);
}

#[test]
fn brms_data_supplied_centered_width() {
    let imported = import(
        r"
data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> Kc;
  matrix[N,K] X;
  vector[N] Y;
}
transformed data {
  vector[Kc] means_X;
  matrix[N,Kc] Xc;
  for (i in 2:K) {
    means_X[i-1] = mean(X[,i]);
    Xc[,i-1] = X[,i] - means_X[i-1];
  }
}
parameters { vector[Kc] b; }
model { target += normal_id_glm_lpdf(Y | Xc, 0.5, b, 1.0); }
",
    );
    let data = |k| {
        BoundData::new()
            .with_dim("N", 4)
            .with_dim("K", 3)
            .with_dim("Kc", k)
            .with_reals("X", vec![1., 1., -2., 1., 2., 3., 1., -1., 4., 1., 2., 3.])
            .with_reals("Y", vec![1., 2., 3., 4.])
    };
    verify_compiled_exact_and_fd(
        &imported,
        &data(2),
        &[0.2, 0.3],
        |q| {
            [(0., -4.), (1., 1.), (-2., 2.), (1., 1.)]
                .into_iter()
                .zip([1., 2., 3., 4.])
                .map(|((x, z), y)| normal_lpdf(y, 0.5 + x * q[0] + z * q[1], 1.))
                .sum()
        },
        1e-11,
    );
    // Exceed the vector lowering threshold for both the column shift
    // and the row product, with non-square input and unequal column means.
    let rows: Vec<_> = (0..71).map(|i| (f64::from(i), f64::from(i % 5))).collect();
    let mean_z = rows.iter().map(|(_, z)| z).sum::<f64>() / 71.;
    let large = BoundData::new()
        .with_dim("N", rows.len())
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_reals("X", rows.iter().flat_map(|&(x, z)| [1., x, z]).collect())
        .with_reals("Y", vec![0.4; rows.len()]);
    verify_compiled_exact_and_fd(
        &imported,
        &large,
        &[0.2, -0.3],
        |q| {
            rows.iter()
                .map(|&(x, z)| normal_lpdf(0.4, 0.5 + (x - 35.) * q[0] + (z - mean_z) * q[1], 1.))
                .sum()
        },
        1e-11,
    );
    for width in [1, 3] {
        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        if let Ok(post) = ReducedPosterior::bind(plan, &data(width)) {
            assert!(
                !matches!(post.eval_value(&vec![0.;width],&mut ReducedScratch::default()), Outcome::Finite(v) if v.is_finite())
            );
        }
    }
}

// Different formal and actual names test binding by position. The local
// predictor must also be fresh with respect to the caller's brms_offset.
const THREADED_GLM: &str = r"
functions {
  array[] int indices(int lo, int hi) {
    array[hi - lo + 1] int ids;
    for (i in 1:num_elements(ids)) ids[i] = i + lo - 1;
    return ids;
  }
  real rows_lpmf(array[] int chunk, int lo, int hi, data vector y,
                 data matrix x, vector coef, real a, real s,
                 data array[] int group, data vector z, vector r) {
    real lp = 0;
    int count = hi - lo + 1;
    vector[count] eta = rep_vector(0.0, count);
    eta += a;
    for (j in 1:count) {
      int row = j + lo - 1;
      eta[j] += r[group[row]] * z[row];
    }
    lp += normal_id_glm_lpdf(y[lo:hi] | x[lo:hi], eta, coef, s);
    return lp;
  }
}
data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> G;
  int grain;
  int prior_only;
  array[N] int<lower=1,upper=G> J;
  matrix[N,K] X;
  vector[N] Y;
  vector[N] Z;
  vector[G] effects;
  real brms_offset;
  real<lower=0> sigma;
}
transformed data { array[N] int seq = indices(1,N); }
parameters { vector[K] b; }
model {
  b ~ normal(0,1);
  if (!prior_only) {
    target += reduce_sum(rows_lpmf, seq, grain, Y, X, b, brms_offset, sigma, J, Z, effects);
  }
}
";

#[test]
fn threaded_glm_reuses_row_likelihood_and_respects_prior_only() {
    let m = import(THREADED_GLM);
    let bind = |grain, prior| {
        BoundData::new()
            .with_dim("N", 3)
            .with_dim("K", 2)
            .with_dim("G", 2)
            .with_ints("grain", vec![grain])
            .with_ints("prior_only", vec![prior])
            .with_indices("J", &[1, 0, 1])
            .with_reals("X", vec![1., 0., 1., 2., 1., -1.])
            .with_reals("Y", vec![0.4, -1.2, 0.8])
            .with_reals("Z", vec![-1., 2., 0.5])
            .with_reals("effects", vec![0.2, -0.5])
            .with_reals("brms_offset", vec![0.7])
            .with_reals("sigma", vec![1.3])
    };
    let bounded = import(&THREADED_GLM.replace("int grain;", "int<lower=1, upper=N> grain;"));
    assert!(
        bounded.num_source.contains("grain: int"),
        "{}",
        bounded.num_source
    );
    for (model, grain, prior) in [
        (&bounded, 1, 0),
        (&m, 1, 0),
        (&m, 2, 0),
        (&m, 100, 0),
        (&m, 0, 1),
    ] {
        verify_compiled_exact_and_fd(
            model,
            &bind(grain, prior),
            &[0.2, -0.1],
            |q| {
                let lp = normal_lpdf(q[0], 0., 1.) + normal_lpdf(q[1], 0., 1.);
                if prior == 1 {
                    return lp;
                }
                lp + normal_lpdf(0.4, 0.7 + 0.5 + q[0], 1.3)
                    + normal_lpdf(-1.2, 0.7 + 0.4 + q[0] + 2. * q[1], 1.3)
                    + normal_lpdf(0.8, 0.7 - 0.25 + q[0] - q[1], 1.3)
            },
            1e-10,
        );
    }
    let plan = compile_plan(&m.model, CompileOptions::default()).unwrap();
    if let Ok(post) = ReducedPosterior::bind(plan, &bind(0, 0)) {
        assert!(
            !matches!(post.eval_value(&[0.,0.],&mut ReducedScratch::default()), Outcome::Finite(x) if x.is_finite())
        );
    }
}

#[test]
fn threaded_glm_rejects_nonlocal_or_effectful_callbacks() {
    for (from, to) in [
        ("j + lo - 1", "j + lo"),
        ("group[row]", "group[j]"),
        ("z[row]", "z[chunk[j]]"),
        ("y[lo:hi]", "y[1:hi]"),
        ("x[lo:hi]", "x[lo:count]"),
        ("real lp = 0", "real lp = 1"),
        ("return lp;", "lp += a; return lp;"),
        ("return lp;", "print(a); return lp;"),
        ("return ids;", "reject(lo); return ids;"),
        ("indices(1,N)", "indices(2,N)"),
        ("i + lo - 1", "i + lo"),
        ("coef, s);", "coef, hi);"),
        ("grain, Y", "grain, Y + Z"),
        (
            "if (!prior_only) {",
            "if (!prior_only) { array[K] int seq = indices(1,K);",
        ),
        ("data matrix x", "data row_vector x"),
        ("data vector y", "data matrix y"),
        ("vector coef", "row_vector coef"),
        (
            "return lp;\n  }",
            "return lp;\n  }\n  real rows_lpmf(int n, real p) { return p; }",
        ),
    ] {
        let changed = THREADED_GLM.replace(from, to);
        assert_ne!(changed, THREADED_GLM);
        let (construct, _, _) = refused(&changed);
        assert!(
            construct.contains("reduce_sum"),
            "{from} -> {to}: {construct}"
        );
    }
}
