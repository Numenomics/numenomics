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
    AblatablePass, BoundData, CompileOptions, ReducedPosterior, ReducedScratch, ThinQrConfig,
    ThinQrRewrite, compile_plan, compile_plan_for_data, eval_thin_qr_design_matrix,
    stan_scaled_thin_qr,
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
    verify_compiled_exact_and_fd_with_options(
        imported,
        bound_data,
        q,
        CompileOptions::default(),
        expected_unconstrained_logp,
        tol_lp,
    );
}

#[track_caller]
fn verify_compiled_exact_and_fd_with_options(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
    q: &[f64],
    opts: CompileOptions,
    expected_unconstrained_logp: impl Fn(&[f64]) -> f64,
    tol_lp: f64,
) {
    let plan = compile_plan(&imported.model, opts)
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

        // 2. Uncollapsed CompiledDensity (`AblatablePass::LogQuad`) value + AD gradient parity against exact Stan + bijector Jacobians!
        let uncollapsed_opts = CompileOptions::default().with_ablated_pass(AblatablePass::LogQuad);
        let plan = compile_plan(&imported.model, uncollapsed_opts)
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
        verify_compiled_exact_and_fd_with_options(
            &imported,
            &bound_data,
            &q,
            uncollapsed_opts,
            eval_exact_unconstrained,
            1e-12,
        );
        let threaded_data = bound_data.clone().with_ints("grain", vec![4]);
        for model in [&derived_width, &supplied_width] {
            verify_compiled_exact_and_fd_with_options(
                model,
                &threaded_data,
                &q,
                uncollapsed_opts,
                eval_exact_unconstrained,
                1e-12,
            );
        }

        // 3. Default Pass 4 collapse (`CompileOptions::default()`): eliminates `z_1` (13 -> 7)
        // with exact Bayes-identity marginal + central FD parity for both `prior_only = 0` and `1`!
        let collapsed_plan = compile_plan(&imported.model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("collapsed compile_plan failed: {e}"));
        assert_eq!(
            collapsed_plan.nc_2d_eliminations.len(),
            1,
            "expected Pass 4 2D non-centered Gaussian Schur collapse on brms varying slopes"
        );
        let collapsed_post = ReducedPosterior::bind(collapsed_plan, &bound_data)
            .unwrap_or_else(|e| panic!("collapsed bind failed: {e}"));
        assert_eq!(collapsed_post.layout().total_dim, 7);
        let mut q_red = vec![0.0_f64; 7];
        for v in &collapsed_post.layout().vars {
            let (off, len) = idx_map[v.name.as_str()];
            q_red[v.offset..v.offset + v.len].copy_from_slice(&q[off..off + len]);
        }
        let mut scratch = ReducedScratch::default();
        let mut grad = vec![0.0_f64; 7];
        let Outcome::Finite(marg_lp) =
            collapsed_post.eval_value_grad(&q_red, &mut grad, &mut scratch)
        else {
            panic!("collapsed eval_value_grad failed");
        };
        let (m, g_cnt, groups) = collapsed_post
            .conditional_nc_2d_factors(&q_red, 0)
            .expect("conditional_nc_2d_factors");
        assert_eq!((m, g_cnt), (2, 3));
        // Exact Bayes identity: log p_marg(theta) + log p_cond(z_1 | theta, y) == log p_joint(theta, z_1, y)
        let mut cond_lp = 0.0;
        for (g, (mean, chol)) in groups.iter().enumerate() {
            let diff = [z_1[0][g] - mean[0], z_1[1][g] - mean[1]];
            let mut quad = 0.0;
            let mut log_det_l = 0.0;
            for r in 0..m {
                log_det_l += chol[r * m + r].ln();
                let mut v = 0.0;
                for c in r..m {
                    v += chol[c * m + r] * diff[c];
                }
                quad += v * v;
            }
            #[allow(clippy::cast_precision_loss)]
            let m_f64 = m as f64;
            cond_lp += log_det_l - 0.5 * m_f64 * (2.0 * PI).ln() - 0.5 * quad;
        }
        let expected_joint = eval_exact_unconstrained(&q);
        assert!(
            ((marg_lp + cond_lp) - expected_joint).abs() < 1e-11 * (1.0 + expected_joint.abs()),
            "prior_only={prior_only}: Bayes identity mismatch: marg({marg_lp:.15}) + cond({cond_lp:.15}) != joint({expected_joint:.15})"
        );
        let h = 1e-6;
        for j in 0..7 {
            let mut qp = q_red.clone();
            let mut qm = q_red.clone();
            qp[j] += h;
            qm[j] -= h;
            let Outcome::Finite(lp_p) = collapsed_post.eval_value(&qp, &mut scratch) else {
                panic!("+h collapsed eval failed");
            };
            let Outcome::Finite(lp_m) = collapsed_post.eval_value(&qm, &mut scratch) else {
                panic!("-h collapsed eval failed");
            };
            let fd = (lp_p - lp_m) / (2.0 * h);
            assert!(
                (grad[j] - fd).abs() < 1e-6 * (1.0 + fd.abs()),
                "prior_only={prior_only}: collapsed grad[{j}]={} != fd={fd}",
                grad[j]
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

/// Astra R1 P1 #3 + Issue #418: Shifted `for (i in start:end)` loop must reject statically
/// impossible destination dimensions (e.g. `vector[K]` with `for (i in 2:K)`), reject
/// non-`transformed data` unproven data dims, and when `Kc` is a `data` integer dimension in
/// unconditional `transformed data`, emit an inferred-constraint warning + runtime data guard
/// that rejects inconsistent `(K, Kc)` bindings in both `RefInterpreter` and `ReducedPosterior`.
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
    // Non-`transformed data` unproven independent data dim `Kc` -> must still refuse!
    refused(
        r"
data { int<lower=2> K; int<lower=1> Kc; }
parameters { real a; }
transformed parameters {
  vector[Kc] v;
  for (i in 2:K) v[i - 1] = a + i;
}
model { a ~ normal(sum(v), 1); }
",
    );
    // Independent `data` integer dim `Kc` in `transformed data` -> infers `Kc == K - 1`,
    // emits warning + data-only runtime guard, exact when consistent, rejected when mismatched!
    let inferred = import(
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
    assert!(
        inferred
            .warnings
            .iter()
            .any(|w| w.contains("inferred data dimension constraint `Kc == K - 1`")),
        "expected inferred dim constraint warning, got: {:?}",
        inferred.warnings
    );
    let data_ok = DataEnv::new().with_dim("K", 4).with_dim("Kc", 3);
    let lp_ok = log_density(&inferred, &data_ok, &ParamEnv::new().with_real("a", 9.0));
    assert!((lp_ok - normal_lpdf(9.0, 9.0, 1.0)).abs() < 1e-12);
    for bad_kc in [2_usize, 4] {
        let bad_ref = DataEnv::new().with_dim("K", 4).with_dim("Kc", bad_kc);
        let out_ref = numenomics_ref::RefInterpreter::new(&inferred.model)
            .eval_log_density(&bad_ref, &ParamEnv::new().with_real("a", 9.0));
        assert!(
            !matches!(out_ref, Outcome::Finite(v) if v.is_finite()),
            "RefInterpreter must reject mismatched Kc={bad_kc} for K=4, got {out_ref:?}"
        );
        let bad_bound = BoundData::new().with_dim("K", 4).with_dim("Kc", bad_kc);
        let plan = compile_plan(&inferred.model, CompileOptions::default()).unwrap();
        if let Ok(post) = ReducedPosterior::bind(plan, &bad_bound) {
            let out = post.eval_value(&[9.0], &mut ReducedScratch::default());
            assert!(
                !matches!(out, Outcome::Finite(v) if v.is_finite()),
                "ReducedPosterior must reject mismatched Kc={bad_kc} for K=4, got {out:?}"
            );
        }
    }
    // Proven pre-2.19 `int Kc = K - 1;` matches `2:K` length -> accepted and exact!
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

fn inv_logit(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn ordered_logistic_lpmf_1based(y: usize, eta: f64, cuts: &[f64]) -> f64 {
    let k = y - 1;
    let m = cuts.len();
    if k == 0 {
        (1.0 - inv_logit(eta - cuts[0])).ln()
    } else if k == m {
        inv_logit(eta - cuts[m - 1]).ln()
    } else {
        (inv_logit(eta - cuts[k - 1]) - inv_logit(eta - cuts[k])).ln()
    }
}

/// Verifies `compile_plan_for_data` both with `thin_qr` disabled (in original `b` coordinates
/// against `expected_unconstrained_logp(q)` and exact central FD) and with `CompileOptions::default()`
/// (`thin_qr` enabled, mapping each rewritten `b -> theta = R_ast @ b` with Jacobian
/// `sum(log_abs_det_inv)` and verifying analytic AD gradients against central FD at `q_qr`).
#[track_caller]
fn verify_compiled_for_data_exact_and_fd(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
    q: &[f64],
    expected_unconstrained_logp: impl Fn(&[f64]) -> f64,
    tol_lp: f64,
) {
    // 1. Verify original coordinates (`thin_qr` disabled).
    let raw_plan = compile_plan_for_data(
        &imported.model,
        CompileOptions::default().with_thin_qr(false),
        Some(bound_data),
    )
    .unwrap_or_else(|e| {
        panic!(
            "compile_plan_for_data(thin_qr=false) failed: {e}\n{}",
            imported.num_source
        )
    });
    assert!(raw_plan.thin_qr_rewrites.is_empty());
    let raw_post = ReducedPosterior::bind(raw_plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind (for_data, thin_qr=false) failed: {e}\n{}",
            imported.num_source
        )
    });
    assert_eq!(raw_post.layout().total_dim, q.len());
    let mut scratch = ReducedScratch::default();
    let mut raw_grad = vec![0.0_f64; q.len()];
    let Outcome::Finite(raw_lp) = raw_post.eval_value_grad(q, &mut raw_grad, &mut scratch) else {
        panic!(
            "CompiledDensity (for_data, thin_qr=false) eval_value_grad failed\n{}",
            imported.num_source
        );
    };
    let expected = expected_unconstrained_logp(q);
    assert!(
        (raw_lp - expected).abs() <= tol_lp * (1.0 + expected.abs()),
        "compile_plan_for_data(thin_qr=false) logp ({raw_lp:.15}) != exact ({expected:.15}), diff={:e}\n{}",
        (raw_lp - expected).abs(),
        imported.num_source
    );
    let h = 1e-6_f64;
    for j in 0..q.len() {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += h;
        qm[j] -= h;
        let Outcome::Finite(lp_p) = raw_post.eval_value(&qp, &mut scratch) else {
            panic!("+h eval failed (for_data, thin_qr=false)");
        };
        let Outcome::Finite(lp_m) = raw_post.eval_value(&qm, &mut scratch) else {
            panic!("-h eval failed (for_data, thin_qr=false)");
        };
        let fd_compiled = (lp_p - lp_m) / (2.0 * h);
        let fd_exact =
            (expected_unconstrained_logp(&qp) - expected_unconstrained_logp(&qm)) / (2.0 * h);
        let scale = 1.0 + fd_exact.abs();
        assert!(
            (raw_grad[j] - fd_compiled).abs() < 1e-5 * scale,
            "for_data(thin_qr=false) AD grad[{j}]={} != compiled FD {}\n{}",
            raw_grad[j],
            fd_compiled,
            imported.num_source
        );
        assert!(
            (raw_grad[j] - fd_exact).abs() < 1e-5 * scale,
            "for_data(thin_qr=false) AD grad[{j}]={} != exact FD {}\n{}",
            raw_grad[j],
            fd_exact,
            imported.num_source
        );
    }

    // 2. Verify default `compile_plan_for_data` (`thin_qr` enabled).
    let plan = compile_plan_for_data(&imported.model, CompileOptions::default(), Some(bound_data))
        .unwrap_or_else(|e| panic!("compile_plan_for_data failed: {e}\n{}", imported.num_source));
    let thin_qr_rewrites: Vec<ThinQrRewrite> = plan.thin_qr_rewrites.clone();
    let pre_density = plan.pre_density.clone();
    let post = ReducedPosterior::bind(plan, bound_data).unwrap_or_else(|e| {
        panic!(
            "ReducedPosterior::bind (for_data) failed: {e}\n{}",
            imported.num_source
        )
    });
    assert_eq!(post.layout().total_dim, q.len());

    let (q_qr, total_log_abs_det_inv) = if thin_qr_rewrites.is_empty() {
        (q.to_vec(), 0.0)
    } else {
        let mut raw_slices = std::collections::BTreeMap::new();
        for v in &raw_post.layout().vars {
            raw_slices.insert(v.name.as_str(), &q[v.offset..v.offset + v.len]);
        }
        let mut qr_by_theta = std::collections::BTreeMap::new();
        for qr in &thin_qr_rewrites {
            qr_by_theta.insert(qr.theta_name.as_str(), qr);
        }
        let mut q_qr = vec![0.0_f64; q.len()];
        let mut log_det_sum = 0.0_f64;
        for v in &post.layout().vars {
            if let Some(qr) = qr_by_theta.get(v.name.as_str()) {
                let beta = raw_slices[qr.beta_name.as_str()];
                let p = v.len;
                assert_eq!(
                    beta.len(),
                    p,
                    "thin_qr beta/theta len mismatch for {}",
                    v.name
                );
                let x_eff = eval_thin_qr_design_matrix(
                    &pre_density,
                    qr.design_var,
                    qr.obs_dim,
                    qr.pred_dim,
                    qr.transposed,
                    bound_data,
                )
                .unwrap_or_else(|e| {
                    panic!(
                        "eval_thin_qr_design_matrix failed for {}: {e}",
                        qr.design_name
                    )
                });
                let n = x_eff.len() / p;
                let report = stan_scaled_thin_qr(&x_eff, n, p, ThinQrConfig::default())
                    .unwrap_or_else(|e| {
                        panic!("stan_scaled_thin_qr failed for {}: {e}", qr.design_name)
                    });
                for i in 0..p {
                    let mut acc = 0.0;
                    for col in i..p {
                        acc += report.r_ast[i * p + col] * beta[col];
                    }
                    q_qr[v.offset + i] = acc;
                }
                log_det_sum += report.log_abs_det_inv;
            } else {
                let slice = raw_slices[v.name.as_str()];
                assert_eq!(slice.len(), v.len);
                q_qr[v.offset..v.offset + v.len].copy_from_slice(slice);
            }
        }
        (q_qr, log_det_sum)
    };

    let mut grad = vec![0.0_f64; q_qr.len()];
    let Outcome::Finite(compiled_lp) = post.eval_value_grad(&q_qr, &mut grad, &mut scratch) else {
        panic!(
            "CompiledDensity (for_data) eval_value_grad failed\n{}",
            imported.num_source
        );
    };
    let expected_qr = expected + total_log_abs_det_inv;
    assert!(
        (compiled_lp - expected_qr).abs() <= tol_lp * (1.0 + expected_qr.abs()),
        "compile_plan_for_data logp ({compiled_lp:.15}) != Jacobian-adjusted exact ({expected_qr:.15}), diff={:e}\n{}",
        (compiled_lp - expected_qr).abs(),
        imported.num_source
    );
    for j in 0..q_qr.len() {
        let mut qp = q_qr.clone();
        let mut qm = q_qr.clone();
        qp[j] += h;
        qm[j] -= h;
        let Outcome::Finite(lp_p) = post.eval_value(&qp, &mut scratch) else {
            panic!("+h eval failed (for_data)");
        };
        let Outcome::Finite(lp_m) = post.eval_value(&qm, &mut scratch) else {
            panic!("-h eval failed (for_data)");
        };
        let fd_compiled = (lp_p - lp_m) / (2.0 * h);
        let scale = 1.0 + fd_compiled.abs();
        assert!(
            (grad[j] - fd_compiled).abs() < 1e-5 * scale,
            "for_data AD grad[{j}]={} != compiled FD {}\n{}",
            grad[j],
            fd_compiled,
            imported.num_source
        );
        if thin_qr_rewrites.is_empty() {
            let mut qep = q.to_vec();
            let mut qem = q.to_vec();
            qep[j] += h;
            qem[j] -= h;
            let fd_exact =
                (expected_unconstrained_logp(&qep) - expected_unconstrained_logp(&qem)) / (2.0 * h);
            assert!(
                (grad[j] - fd_exact).abs() < 1e-5 * (1.0 + fd_exact.abs()),
                "for_data AD grad[{j}]={} != exact FD {}\n{}",
                grad[j],
                fd_exact,
                imported.num_source
            );
        }
    }
}

/// Issue #418 Case 1: Verbatim `brms 2.24.1` (`Ch04:b4.3`: `height ~ 1 + weight`, `gaussian()`)
/// with `int<lower=1> Kc;` declared in `data {}` and shifted centering loop `for (i in 2:K)`.
#[test]
fn brms_418_case1_ch04_b4_3_shifted_data_kc() {
    let stan = r"
data {
  int<lower=1> N;  // total number of observations
  vector[N] Y;  // response variable
  int<lower=1> K;  // number of population-level effects
  matrix[N, K] X;  // population-level design matrix
  int<lower=1> Kc;  // number of population-level effects after centering
  int prior_only;  // should the likelihood be ignored?
}
transformed data {
  matrix[N, Kc] Xc;  // centered version of X without an intercept
  vector[Kc] means_X;  // column means of X before centering
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  vector[Kc] b;  // regression coefficients
  real Intercept;  // temporary intercept for centered predictors
  real<lower=0> sigma;  // dispersion parameter
}
transformed parameters {
  real lprior = 0;  // prior contributions to the log posterior
  lprior += student_t_lpdf(Intercept | 3, 154.6, 8.2);
  lprior += student_t_lpdf(sigma | 3, 0, 8.2)
    - 1 * student_t_lccdf(0 | 3, 0, 8.2);
}
model {
  // likelihood including constants
  if (!prior_only) {
    target += normal_id_glm_lpdf(Y | Xc, Intercept, b, sigma);
  }
  // priors including constants
  target += lprior;
}
generated quantities {
  // actual population-level intercept
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import(stan);
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| w.contains("inferred data dimension constraint `Kc == K - 1`")),
        "expected inferred constraint warning, got: {:?}",
        imported.warnings
    );
    // Both `K` and `Kc` remain declared dynamic dims in the compiled model header so
    // concrete Stan/brms JSON payloads containing both `K` and `Kc` bind seamlessly.
    let dim_names: Vec<&str> = imported
        .model
        .dims
        .iter()
        .map(|d| d.name.as_str())
        .collect();
    assert!(dim_names.contains(&"K"), "missing dim K in {dim_names:?}");
    assert!(dim_names.contains(&"Kc"), "missing dim Kc in {dim_names:?}");

    let y = vec![151.7, 139.7, 136.5, 156.8, 145.4, 163.8];
    let x = vec![
        1.0, 47.8, 0.2, //
        1.0, 36.5, -0.5, //
        1.0, 31.9, 0.8, //
        1.0, 53.0, -0.1, //
        1.0, 41.3, 0.4, //
        1.0, 62.9, -0.8,
    ];
    let mean1 = (0..6).map(|n| x[n * 3 + 1]).sum::<f64>() / 6.0;
    let mean2 = (0..6).map(|n| x[n * 3 + 2]).sum::<f64>() / 6.0;
    let xc: Vec<[f64; 2]> = (0..6)
        .map(|n| [x[n * 3 + 1] - mean1, x[n * 3 + 2] - mean2])
        .collect();

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", 6)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", 6)
            .with_dim("K", 3)
            .with_dim("Kc", 2)
            .with_reals("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);

        let exact_constrained = |b: [f64; 2], intercept: f64, sigma: f64| -> f64 {
            let mut lp = student_t_lpdf(intercept, 3.0, 154.6, 8.2)
                + student_t_lpdf(sigma, 3.0, 0.0, 8.2)
                + LN_2;
            if prior_only == 0 {
                for n in 0..6 {
                    lp += normal_lpdf(y[n], intercept + xc[n][0] * b[0] + xc[n][1] * b[1], sigma);
                }
            }
            lp
        };

        let b = [0.9, -1.2];
        let intercept = 152.0;
        let sigma = 5.4;
        let params = ParamEnv::new()
            .with_reals("b", b.to_vec())
            .with_real("Intercept", intercept)
            .with_real("sigma", sigma);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(b, intercept, sigma);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "Case 1 prior_only={prior_only}: ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let mut q = vec![0.0; post.layout().total_dim];
        let (bo, bl) = idx_map["b"];
        assert_eq!(bl, 2);
        q[bo..bo + bl].copy_from_slice(&b);
        q[idx_map["Intercept"].0] = intercept;
        q[idx_map["sigma"].0] = sigma.ln();

        let eval_exact = |qv: &[f64]| -> f64 {
            let bv = &qv[bo..bo + 2];
            let iv = qv[idx_map["Intercept"].0];
            let ls = qv[idx_map["sigma"].0];
            exact_constrained([bv[0], bv[1]], iv, ls.exp()) + ls
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

        // Inconsistent Kc (1 or 3 when K = 3) must reject even for prior_only = 1!
        for bad_kc in [1_usize, 3] {
            let bad_bound = BoundData::new()
                .with_dim("N", 6)
                .with_dim("K", 3)
                .with_dim("Kc", bad_kc)
                .with_reals("Y", y.clone())
                .with_reals("X", x.clone())
                .with_ints("prior_only", vec![prior_only]);
            let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
            if let Ok(bad_post) = ReducedPosterior::bind(plan, &bad_bound) {
                let out = bad_post.eval_value(
                    &vec![0.0; bad_post.layout().total_dim],
                    &mut ReducedScratch::default(),
                );
                assert!(
                    !matches!(out, Outcome::Finite(v) if v.is_finite()),
                    "Case 1 must reject inconsistent Kc={bad_kc} (prior_only={prior_only}), got {out:?}"
                );
            }
        }
    }
}

/// Issue #418 Case 2: Verbatim `brms 2.24.1` ordinal/cumulative regression (`Ch12:b12.5`:
/// `response ~ 1 + action + intention + contact`, `family = cumulative()`) with
/// `int<lower=1> Kc;` in `data {}` and unshifted centering loop `for (i in 1:K)`.
#[test]
fn brms_418_case2_ch12_b12_5_ordinal_unshifted_data_kc() {
    let stan = r"
data {
  int<lower=1> N;  // total number of observations
  array[N] int Y;  // response variable
  int<lower=2> nthres;  // number of thresholds
  int<lower=1> K;  // number of population-level effects
  matrix[N, K] X;  // population-level design matrix
  int<lower=1> Kc;  // number of population-level effects after centering
  int prior_only;  // should the likelihood be ignored?
}
transformed data {
  matrix[N, Kc] Xc;  // centered version of X
  vector[Kc] means_X;  // column means of X before centering
  for (i in 1:K) {
    means_X[i] = mean(X[, i]);
    Xc[, i] = X[, i] - means_X[i];
  }
}
parameters {
  vector[Kc] b;  // regression coefficients
  ordered[nthres] Intercept;  // temporary thresholds for centered predictors
}
transformed parameters {
  real disc = 1;  // discrimination parameters
  real lprior = 0;  // prior contributions to the log posterior
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += normal_lpdf(b | 0, 1);
}
model {
  // likelihood including constants
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Xc * b;
    for (n in 1:N) {
      target += ordered_logistic_lpmf(Y[n] | mu[n], Intercept);
    }
  }
  // priors including constants
  target += lprior;
}
generated quantities {
  // compute actual thresholds
  vector[nthres] b_Intercept = Intercept + dot_product(means_X, b);
}
";
    let imported = import(stan);
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| w.contains("inferred data dimension constraint `Kc == K`")),
        "expected inferred constraint warning, got: {:?}",
        imported.warnings
    );

    // N=6 observations, Y in 1..=4 (nthres=3), K=3 predictors (action, intention, contact), Kc=3.
    let y: Vec<i64> = vec![1, 2, 3, 4, 2, 3];
    let x = vec![
        0.0, 0.0, 0.0, //
        1.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        1.0, 1.0, 1.0, //
        0.0, 1.0, 1.0, //
        1.0, 0.0, 1.0,
    ];
    let means: [f64; 3] = std::array::from_fn(|j| (0..6).map(|n| x[n * 3 + j]).sum::<f64>() / 6.0);
    let xc: Vec<[f64; 3]> = (0..6)
        .map(|n| std::array::from_fn(|j| x[n * 3 + j] - means[j]))
        .collect();

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", 6)
            .with_dim("nthres", 3)
            .with_dim("K", 3)
            .with_dim("Kc", 3)
            .with_ints("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", 6)
            .with_dim("nthres", 3)
            .with_dim("K", 3)
            .with_dim("Kc", 3)
            .with_ints("Y", y.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);

        let exact_constrained = |b: [f64; 3], cuts: [f64; 3]| -> f64 {
            let mut lp = cuts
                .iter()
                .map(|&c| student_t_lpdf(c, 3.0, 0.0, 2.5))
                .sum::<f64>()
                + b.iter().map(|&bi| normal_lpdf(bi, 0.0, 1.0)).sum::<f64>();
            if prior_only == 0 {
                for n in 0..6 {
                    let eta = xc[n][0] * b[0] + xc[n][1] * b[1] + xc[n][2] * b[2];
                    lp += ordered_logistic_lpmf_1based(usize::try_from(y[n]).unwrap(), eta, &cuts);
                }
            }
            lp
        };

        let softplus = |x: f64| {
            if x > 0.0 {
                x + (-x).exp().ln_1p()
            } else {
                x.exp().ln_1p()
            }
        };
        let ordered_forward_3 = |u0: f64, u1: f64, u2: f64| -> ([f64; 3], f64) {
            let g1 = softplus(u1);
            let g2 = softplus(u2);
            let cum = [0.0, g1, g1 + g2];
            let shift = u0 - (cum[0] + cum[1] + cum[2]) / 3.0;
            let cuts = [cum[0] + shift, cum[1] + shift, cum[2] + shift];
            let log_jac = -softplus(-u1) - softplus(-u2);
            (cuts, log_jac)
        };
        let b = [-0.45, 0.7, -0.3];
        let u_cuts = [-0.1, -0.5, 0.4];
        let (cuts, _) = ordered_forward_3(u_cuts[0], u_cuts[1], u_cuts[2]);
        let params = ParamEnv::new()
            .with_reals("b", b.to_vec())
            .with_reals("Intercept", cuts.to_vec());
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(b, cuts);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "Case 2 prior_only={prior_only}: ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let mut q = vec![0.0; post.layout().total_dim];
        let (bo, bl) = idx_map["b"];
        let (io, il) = idx_map["Intercept"];
        assert_eq!((bl, il), (3, 3));
        q[bo..bo + 3].copy_from_slice(&b);
        q[io..io + 3].copy_from_slice(&u_cuts);

        let eval_exact = |qv: &[f64]| -> f64 {
            let bv = [qv[bo], qv[bo + 1], qv[bo + 2]];
            let (c, log_jac) = ordered_forward_3(qv[io], qv[io + 1], qv[io + 2]);
            exact_constrained(bv, c) + log_jac
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

        // Inconsistent Kc (2 or 4 when K = 3) must reject!
        for bad_kc in [2_usize, 4] {
            let bad_bound = BoundData::new()
                .with_dim("N", 6)
                .with_dim("nthres", 3)
                .with_dim("K", 3)
                .with_dim("Kc", bad_kc)
                .with_ints("Y", y.clone())
                .with_reals("X", x.clone())
                .with_ints("prior_only", vec![prior_only]);
            let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
            if let Ok(bad_post) = ReducedPosterior::bind(plan, &bad_bound) {
                let out = bad_post.eval_value(
                    &vec![0.0; bad_post.layout().total_dim],
                    &mut ReducedScratch::default(),
                );
                assert!(
                    !matches!(out, Outcome::Finite(v) if v.is_finite()),
                    "Case 2 must reject inconsistent Kc={bad_kc}, got {out:?}"
                );
            }
        }
    }

    // Also verify K = 1, Kc = 1 single-predictor ordinal regression works cleanly.
    let bound_k1 = BoundData::new()
        .with_dim("N", 4)
        .with_dim("nthres", 2)
        .with_dim("K", 1)
        .with_dim("Kc", 1)
        .with_ints("Y", vec![1, 2, 3, 2])
        .with_reals("X", vec![0.0, 1.0, 2.0, 1.0])
        .with_ints("prior_only", vec![0]);
    let plan_k1 =
        compile_plan_for_data(&imported.model, CompileOptions::default(), Some(&bound_k1)).unwrap();
    let post_k1 = ReducedPosterior::bind(plan_k1, &bound_k1).unwrap();
    let mut grad_k1 = vec![0.0; post_k1.layout().total_dim];
    let out_k1 = post_k1.eval_value_grad(
        &[0.3, -0.5, 0.2],
        &mut grad_k1,
        &mut ReducedScratch::default(),
    );
    assert!(
        matches!(out_k1, Outcome::Finite(v) if v.is_finite()),
        "K=1, Kc=1 ordinal model should evaluate finitely, got {out_k1:?}"
    );
}

/// Issue #418: Distributional / multi-formula `brms` model with independent `(K, Kc)`,
/// `(K_sigma, Kc_sigma)`, unshifted `(K_hu, Kc_hu)`, and general `start >= 3` `(K_s, Kc_s)`
/// loops in the same `transformed data {}` block (no hardcoded `"Kc"` identifier!).
#[test]
fn brms_418_distributional_multi_formula_pairs_and_general_start() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> K;
  matrix[N, K] X;
  int<lower=1> Kc;
  int<lower=1> K_sigma;
  matrix[N, K_sigma] X_sigma;
  int<lower=1> Kc_sigma;
  int<lower=1> K_hu;
  matrix[N, K_hu] X_hu;
  int<lower=1> Kc_hu;
  int<lower=3> K_s;
  int<lower=1> Kc_s;
  int prior_only;
}
transformed data {
  matrix[N, Kc] Xc;
  vector[Kc] means_X;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
  matrix[N, Kc_sigma] Xc_sigma;
  vector[Kc_sigma] means_X_sigma;
  for (i in 2:K_sigma) {
    means_X_sigma[i - 1] = mean(X_sigma[, i]);
    Xc_sigma[, i - 1] = X_sigma[, i] - means_X_sigma[i - 1];
  }
  matrix[N, Kc_hu] Xc_hu;
  vector[Kc_hu] means_X_hu;
  for (i in 1:K_hu) {
    means_X_hu[i] = mean(X_hu[, i]);
    Xc_hu[, i] = X_hu[, i] - means_X_hu[i];
  }
  vector[Kc_s] weights_s;
  for (i in 3:K_s) {
    weights_s[i - 2] = i;
  }
}
parameters {
  vector[Kc] b;
  real Intercept;
  vector[Kc_sigma] b_sigma;
  real Intercept_sigma;
  vector[Kc_hu] b_hu;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(b | 0, 2);
  lprior += normal_lpdf(Intercept | 0, 5);
  lprior += normal_lpdf(b_sigma | 0, 1);
  lprior += normal_lpdf(Intercept_sigma | 0, 1);
  lprior += normal_lpdf(b_hu | 0, 1);
}
model {
  if (!prior_only) {
    vector[N] mu = Intercept + Xc * b + Xc_hu * b_hu + 0.01 * sum(weights_s);
    vector[N] sigma = exp(Intercept_sigma + Xc_sigma * b_sigma);
    target += normal_lpdf(Y | mu, sigma);
  }
  target += lprior;
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
  real b_sigma_Intercept = Intercept_sigma - dot_product(means_X_sigma, b_sigma);
}
";
    let imported = import(stan);
    for expected_warn in [
        "inferred data dimension constraint `Kc == K - 1`",
        "inferred data dimension constraint `Kc_sigma == K_sigma - 1`",
        "inferred data dimension constraint `Kc_hu == K_hu`",
        "inferred data dimension constraint `Kc_s == K_s - 2`",
    ] {
        assert!(
            imported.warnings.iter().any(|w| w.contains(expected_warn)),
            "missing warning `{expected_warn}` in {:?}",
            imported.warnings
        );
    }

    let y = vec![1.1, -0.5, 2.3, 0.4];
    let x = vec![
        1.0, 0.5, -1.0, //
        1.0, -0.3, 0.4, //
        1.0, 1.2, 0.6, //
        1.0, -0.6, 0.0,
    ]; // 4 x 3 -> Kc = 2
    let x_sig = vec![
        1.0, -0.5, //
        1.0, 0.5, //
        1.0, 1.5, //
        1.0, -1.5,
    ]; // 4 x 2 -> Kc_sigma = 1
    let x_hu = vec![
        0.2, -0.4, //
        -0.6, 0.8, //
        0.4, 0.2, //
        0.0, -0.6,
    ]; // 4 x 2 -> Kc_hu = 2
    // K_s = 4 -> Kc_s = 2 -> weights_s = [3.0, 4.0], sum = 7.0.
    let bound_data = BoundData::new()
        .with_dim("N", 4)
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_dim("K_sigma", 2)
        .with_dim("Kc_sigma", 1)
        .with_dim("K_hu", 2)
        .with_dim("Kc_hu", 2)
        .with_dim("K_s", 4)
        .with_dim("Kc_s", 2)
        .with_reals("Y", y.clone())
        .with_reals("X", x.clone())
        .with_reals("X_sigma", x_sig.clone())
        .with_reals("X_hu", x_hu.clone())
        .with_ints("prior_only", vec![0]);

    let mean_x1 = (0..4).map(|n| x[n * 3 + 1]).sum::<f64>() / 4.0;
    let mean_x2 = (0..4).map(|n| x[n * 3 + 2]).sum::<f64>() / 4.0;
    let mean_xs = (0..4).map(|n| x_sig[n * 2 + 1]).sum::<f64>() / 4.0;
    let mean_hu0 = (0..4).map(|n| x_hu[n * 2]).sum::<f64>() / 4.0;
    let mean_hu1 = (0..4).map(|n| x_hu[n * 2 + 1]).sum::<f64>() / 4.0;

    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
    let mut idx_map = std::collections::BTreeMap::new();
    for v in &post.layout().vars {
        idx_map.insert(v.name.as_str(), (v.offset, v.len));
    }
    let mut q = vec![0.0; post.layout().total_dim];
    q[idx_map["b"].0..idx_map["b"].0 + 2].copy_from_slice(&[0.6, -0.4]);
    q[idx_map["Intercept"].0] = 0.5;
    q[idx_map["b_sigma"].0] = 0.25;
    q[idx_map["Intercept_sigma"].0] = -0.1;
    q[idx_map["b_hu"].0..idx_map["b_hu"].0 + 2].copy_from_slice(&[-0.3, 0.2]);

    let eval_exact = |qv: &[f64]| -> f64 {
        let bv = &qv[idx_map["b"].0..idx_map["b"].0 + 2];
        let iv = qv[idx_map["Intercept"].0];
        let bs = qv[idx_map["b_sigma"].0];
        let is = qv[idx_map["Intercept_sigma"].0];
        let bh = &qv[idx_map["b_hu"].0..idx_map["b_hu"].0 + 2];
        let mut lp = normal_lpdf(bv[0], 0.0, 2.0)
            + normal_lpdf(bv[1], 0.0, 2.0)
            + normal_lpdf(iv, 0.0, 5.0)
            + normal_lpdf(bs, 0.0, 1.0)
            + normal_lpdf(is, 0.0, 1.0)
            + normal_lpdf(bh[0], 0.0, 1.0)
            + normal_lpdf(bh[1], 0.0, 1.0);
        for n in 0..4 {
            let mu = iv
                + (x[n * 3 + 1] - mean_x1) * bv[0]
                + (x[n * 3 + 2] - mean_x2) * bv[1]
                + (x_hu[n * 2] - mean_hu0) * bh[0]
                + (x_hu[n * 2 + 1] - mean_hu1) * bh[1]
                + 0.01 * 7.0;
            let sig = (is + (x_sig[n * 2 + 1] - mean_xs) * bs).exp();
            lp += normal_lpdf(y[n], mu, sig);
        }
        lp
    };
    verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
    verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
}

/// Issue #418 negative controls: conflicting data dimension constraints MUST fail closed at
/// import time, while consistent repeated loops over the same `(K, Kc)` pair succeed cleanly.
#[test]
fn brms_418_conflicting_dim_constraints_fail_closed() {
    // 1. Direct conflict: `for (i in 2:K)` (Kc == K - 1) and `for (i in 1:K)` (Kc == K).
    let (c1, _, _) = refused(
        r"
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  int<lower=1> Kc;
}
transformed data {
  matrix[N, Kc] Xc1;
  vector[Kc] m1;
  for (i in 2:K) {
    m1[i - 1] = mean(X[, i]);
    Xc1[, i - 1] = X[, i] - m1[i - 1];
  }
  matrix[N, Kc] Xc2;
  vector[Kc] m2;
  for (i in 1:K) {
    m2[i] = mean(X[, i]);
    Xc2[, i] = X[, i] - m2[i];
  }
}
parameters { vector[Kc] b; }
model { b ~ std_normal(); }
",
    );
    assert!(
        c1.contains("conflicting data dimension constraint"),
        "expected conflict refusal, got: {c1}"
    );

    // 2. Reversed order: `for (i in 1:K)` then `for (i in 2:K)` on the same `Kc`.
    let (c2, _, _) = refused(
        r"
data {
  int<lower=1> K;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] a;
  vector[Kc] b;
  for (i in 1:K) a[i] = i;
  for (i in 2:K) b[i - 1] = i;
}
parameters { real theta; }
model { theta ~ normal(sum(a) + sum(b), 1); }
",
    );
    assert!(
        c2.contains("conflicting data dimension constraint"),
        "expected conflict refusal, got: {c2}"
    );

    // 3. Two distinct source dims for the same `Kc` (`Kc == K - 1` vs `Kc == M - 1`).
    let (c3, _, _) = refused(
        r"
data {
  int<lower=2> K;
  int<lower=2> M;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] a;
  vector[Kc] b;
  for (i in 2:K) a[i - 1] = i;
  for (i in 2:M) b[i - 1] = i;
}
parameters { real theta; }
model { theta ~ normal(sum(a) + sum(b), 1); }
",
    );
    assert!(
        c3.contains("conflicting data dimension constraint"),
        "expected conflict refusal, got: {c3}"
    );

    // 4. Cyclic contradiction: `Kc == K - 1` then `K == Kc`.
    let (c4, _, _) = refused(
        r"
data {
  int<lower=2> K;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] a;
  vector[K] b;
  for (i in 2:K) a[i - 1] = i;
  for (i in 1:Kc) b[i] = i;
}
parameters { real theta; }
model { theta ~ normal(sum(a) + sum(b), 1); }
",
    );
    assert!(
        c4.contains("conflicting data dimension constraint"),
        "expected conflict refusal, got: {c4}"
    );

    // 5. Static target dimension cannot be inferred equal to a dynamic data dim.
    refused(
        r"
data { int<lower=2> K; }
transformed data {
  vector[3] v;
  for (i in 2:K) v[i - 1] = i;
}
parameters { real theta; }
model { theta ~ normal(sum(v), 1); }
",
    );

    // 6. Conditional `if` guard in `transformed data` must not infer an unconditional dim equality.
    refused(
        r"
data { int<lower=2> K; int<lower=1> Kc; int flag; }
transformed data {
  vector[Kc] v;
  if (flag) {
    for (i in 2:K) v[i - 1] = i;
  }
}
parameters { real theta; }
model { theta ~ normal(sum(v), 1); }
",
    );

    // 7. Positive control: two separate loops inferring the SAME constraint `Kc == K - 1`
    //    succeed cleanly and emit only one inferred-constraint warning.
    let same = import(
        r"
data {
  int<lower=1> N;
  int<lower=1> K;
  matrix[N, K] X;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] means_X;
  matrix[N, Kc] Xc;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
  }
  for (i in 2:K) {
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters { vector[Kc] b; }
model { b ~ normal(means_X, 1); target += sum(Xc * b) * 0.0; }
",
    );
    let warn_count = same
        .warnings
        .iter()
        .filter(|w| w.contains("inferred data dimension constraint `Kc == K - 1`"))
        .count();
    assert_eq!(
        warn_count, 1,
        "expected deduplicated single warning, got: {:?}",
        same.warnings
    );
}

fn dirichlet_lpdf(x: &[f64], alpha: &[f64]) -> f64 {
    assert_eq!(x.len(), alpha.len());
    let sum_alpha: f64 = alpha.iter().sum();
    let mut lp = lgamma(sum_alpha);
    for (&xi, &ai) in x.iter().zip(alpha) {
        lp -= lgamma(ai);
        lp += (ai - 1.0) * xi.ln();
    }
    lp
}

#[allow(clippy::cast_precision_loss)]
fn stan_simplex_forward(u: &[f64]) -> (Vec<f64>, f64) {
    let k = u.len() + 1;
    let mut x = vec![0.0; k];
    let mut log_rem = 0.0;
    let mut log_jac = 0.0;
    for (idx, &ui) in u.iter().enumerate() {
        let shift = ((k - 1 - idx) as f64).ln();
        let z = ui - shift;
        let log_s = -(-z).exp().ln_1p();
        let log_1ms = -z.exp().ln_1p();
        x[idx] = (log_rem + log_s).exp();
        log_jac += log_rem + log_s + log_1ms;
        log_rem += log_1ms;
    }
    x[k - 1] = log_rem.exp();
    (x, log_jac)
}

/// Issue #422: Verbatim `brms::make_stancode(y ~ s(year))` (`Ch04:b4.10` / `b4.11`)
/// with `array[nb_1] int knots_1; matrix[N, knots_1[1]] Zs_1_1; vector[knots_1[1]] zs_1_1;`
/// and `Zs_1_1 * (sds_1[1] * zs_1_1)`.
///
/// Verifies:
/// 1. `knots_1[1]` unifies across `data`, `parameters`, and `transformed parameters` onto one
///    `.num` dimension `knots_1_1` with an import warning noting 0-based `knots_1[0]` and a
///    zero-parameter runtime equality guard.
/// 2. Exact `RefInterpreter`, `compile_plan`, and `compile_plan_for_data` log-density + central
///    FD gradient parity (`< 1e-5`) for both `prior_only = 0` and `prior_only = 1`.
/// 3. Runtime guard rejects mismatched `knots_1` vs `knots_1_1` on both `RefInterpreter` and
///    `ReducedPosterior`.
#[test]
fn brms_422_spline_s_year_verbatim_parity_and_guard() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int Ks;
  matrix[N, Ks] Xs;
  int nb_1;
  array[nb_1] int knots_1;
  matrix[N, knots_1[1]] Zs_1_1;
  int prior_only;
}
parameters {
  real Intercept;
  vector[Ks] bs;
  vector[knots_1[1]] zs_1_1;
  vector<lower=0>[nb_1] sds_1;
  real<lower=0> sigma;
}
transformed parameters {
  vector[knots_1[1]] s_1_1;
  real lprior = 0;
  s_1_1 = sds_1[1] * zs_1_1;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += student_t_lpdf(sds_1 | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5)
    - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept + Xs * bs + Zs_1_1 * s_1_1;
    target += normal_lpdf(Y | mu, sigma);
  }
  target += lprior;
  target += std_normal_lpdf(zs_1_1);
}
";
    let imported = import(stan);
    assert!(
        imported.warnings.iter().any(|w| w.contains("knots_1[1]")
            && w.contains("knots_1_1")
            && w.contains("knots_1[0]")),
        "expected warning describing knots_1[1] -> knots_1_1 / knots_1[0], got: {:?}",
        imported.warnings
    );
    assert!(
        imported.num_source.contains("Zs_1_1: real[N, knots_1_1]"),
        "expected unified knots_1_1 dim on Zs_1_1:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("plate i in knots_1_1 {")
            && imported.num_source.contains("zs_1_1[i]"),
        "expected unified knots_1_1 dim on zs_1_1:\n{}",
        imported.num_source
    );
    assert!(
        imported
            .num_source
            .contains("sum(ones(knots_1_1)) == knots_1[0]"),
        "expected runtime equality guard on knots_1_1:\n{}",
        imported.num_source
    );

    // N = 5, Ks = 1, nb_1 = 1, knots_1 = [4].
    let y = vec![1.4, -0.3, 2.2, 0.8, -1.1];
    let xs = vec![-1.0, -0.5, 0.0, 0.5, 1.0];
    let zs = vec![
        0.2, -0.4, 0.7, 0.1, //
        -0.3, 0.5, 0.2, -0.6, //
        0.8, 0.1, -0.2, 0.4, //
        -0.5, -0.1, 0.6, 0.3, //
        0.4, 0.7, -0.5, -0.2,
    ];

    let intercept = 0.35;
    let bs = [0.65];
    let zs_1_1 = [0.4, -0.7, 0.25, 0.9];
    let sds_1 = [0.8];
    let sigma = 1.15;

    for prior_only in [0_i64, 1_i64] {
        let ref_data = DataEnv::new()
            .with_dim("N", 5)
            .with_dim("Ks", 1)
            .with_dim("nb_1", 1)
            .with_dim("knots_1_1", 4)
            .with_reals("Y", y.clone())
            .with_reals("Xs", xs.clone())
            .with_ints("knots_1", vec![4])
            .with_reals("Zs_1_1", zs.clone())
            .with_ints("prior_only", vec![prior_only]);
        let bound_data = BoundData::new()
            .with_dim("N", 5)
            .with_dim("Ks", 1)
            .with_dim("nb_1", 1)
            .with_dim("knots_1_1", 4)
            .with_reals("Y", y.clone())
            .with_reals("Xs", xs.clone())
            .with_ints("knots_1", vec![4])
            .with_reals("Zs_1_1", zs.clone())
            .with_ints("prior_only", vec![prior_only]);

        let exact_constrained = |iv: f64, b0: f64, z: [f64; 4], sd0: f64, sig: f64| -> f64 {
            let mut lp = student_t_lpdf(iv, 3.0, 0.0, 2.5)
                + student_t_lpdf(sd0, 3.0, 0.0, 2.5)
                + LN_2
                + student_t_lpdf(sig, 3.0, 0.0, 2.5)
                + LN_2;
            for zk in z {
                lp += normal_lpdf(zk, 0.0, 1.0);
            }
            if prior_only == 0 {
                for n in 0..5 {
                    let mut spline = 0.0;
                    for k in 0..4 {
                        spline += zs[n * 4 + k] * (sd0 * z[k]);
                    }
                    let mu = iv + xs[n] * b0 + spline;
                    lp += normal_lpdf(y[n], mu, sig);
                }
            }
            lp
        };

        let params = ParamEnv::new()
            .with_real("Intercept", intercept)
            .with_reals("bs", bs.to_vec())
            .with_reals("zs_1_1", zs_1_1.to_vec())
            .with_reals("sds_1", sds_1.to_vec())
            .with_real("sigma", sigma);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(intercept, bs[0], zs_1_1, sds_1[0], sigma);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "prior_only={prior_only}: RefInterpreter ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), (v.offset, v.len));
        }
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx_map["Intercept"].0] = intercept;
        q[idx_map["bs"].0] = bs[0];
        q[idx_map["zs_1_1"].0..idx_map["zs_1_1"].0 + 4].copy_from_slice(&zs_1_1);
        q[idx_map["sds_1"].0] = sds_1[0].ln();
        q[idx_map["sigma"].0] = sigma.ln();

        let eval_exact = |qv: &[f64]| -> f64 {
            let iv = qv[idx_map["Intercept"].0];
            let b0 = qv[idx_map["bs"].0];
            let zo = idx_map["zs_1_1"].0;
            let z = [qv[zo], qv[zo + 1], qv[zo + 2], qv[zo + 3]];
            let lsd = qv[idx_map["sds_1"].0];
            let lsig = qv[idx_map["sigma"].0];
            exact_constrained(iv, b0, z, lsd.exp(), lsig.exp()) + lsd + lsig
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

        // Runtime equality guard MUST reject mismatched `knots_1` (3 or 5 vs width 4)!
        for bad_knots in [3_i64, 5] {
            let bad_ref = DataEnv::new()
                .with_dim("N", 5)
                .with_dim("Ks", 1)
                .with_dim("nb_1", 1)
                .with_dim("knots_1_1", 4)
                .with_reals("Y", y.clone())
                .with_reals("Xs", xs.clone())
                .with_ints("knots_1", vec![bad_knots])
                .with_reals("Zs_1_1", zs.clone())
                .with_ints("prior_only", vec![prior_only]);
            let ref_out = numenomics_ref::RefInterpreter::new(&imported.model)
                .eval_log_density(&bad_ref, &params);
            assert!(
                !matches!(ref_out, Outcome::Finite(v) if v.is_finite()),
                "RefInterpreter must reject mismatched knots_1=[{bad_knots}] vs knots_1_1=4, got {ref_out:?}"
            );

            let bad_bound = BoundData::new()
                .with_dim("N", 5)
                .with_dim("Ks", 1)
                .with_dim("nb_1", 1)
                .with_dim("knots_1_1", 4)
                .with_reals("Y", y.clone())
                .with_reals("Xs", xs.clone())
                .with_ints("knots_1", vec![bad_knots])
                .with_reals("Zs_1_1", zs.clone())
                .with_ints("prior_only", vec![prior_only]);
            let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
            if let Ok(bad_post) = ReducedPosterior::bind(plan, &bad_bound) {
                let out = bad_post.eval_value(&q, &mut ReducedScratch::default());
                assert!(
                    !matches!(out, Outcome::Finite(v) if v.is_finite()),
                    "ReducedPosterior must reject mismatched knots_1=[{bad_knots}] vs knots_1_1=4, got {out:?}"
                );
            }
        }
    }
}

/// Issue #422: Multi-basis spline (`knots_1[1]`, `knots_1[2]`, `knots_2[1]`), linear combination
/// (`knots_1[1] - 1`), `for (k in 1:knots_1[1])`, `rep_vector(0.0, knots_1[1])`, legacy array
/// syntax `int knots_2[nb_2]`, name-collision disambiguation, AND `Ch12:b12.6`-style monotonic
/// `simplex[Jmo[1]] simo_1` + `vector[Jmo[1]] con_simo_1`.
#[test]
fn brms_422_multi_basis_spline_and_monotonic_jmo_parity() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int<lower=1> nb_1;
  array[nb_1] int<lower=1> knots_1;
  matrix[N, knots_1[1]] Zs_1_1;
  matrix[N, knots_1[2]] Zs_1_2;
  int<lower=1> nb_2;
  int<lower=1> knots_2[nb_2];
  matrix[N, knots_2[1]] Zs_2_1;
  int<lower=1> Imo;
  array[Imo] int<lower=1> Jmo;
  array[N] int<lower=1> Xmo_1;
  vector[Jmo[1]] con_simo_1;
  int prior_only;
}
parameters {
  real Intercept;
  vector[knots_1[1]] zs_1_1;
  vector[knots_1[2]] zs_1_2;
  vector[knots_2[1]] zs_2_1;
  vector[knots_1[1] - 1] diff_pen;
  vector<lower=0>[nb_1] sds_1;
  vector<lower=0>[nb_2] sds_2;
  simplex[Jmo[1]] simo_1;
  real bsp_mo;
  real<lower=0> sigma;
}
transformed parameters {
  vector[knots_1[1]] s_1_1 = sds_1[1] * zs_1_1;
  vector[knots_1[2]] s_1_2 = sds_1[2] * zs_1_2;
  vector[knots_2[1]] s_2_1 = sds_2[1] * zs_2_1;
  vector[Jmo[1]] csum_mo = cumulative_sum(simo_1);
  real lprior = 0;
  lprior += student_t_lpdf(Intercept | 3, 0, 2.5);
  lprior += dirichlet_lpdf(simo_1 | con_simo_1);
  lprior += normal_lpdf(bsp_mo | 0, 2);
  lprior += student_t_lpdf(sds_1 | 3, 0, 2.5) - 2 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += student_t_lpdf(sds_2 | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  vector[knots_1[1]] z_zero = rep_vector(0.0, knots_1[1]);
  for (k in 1:knots_1[1]) {
    target += normal_lpdf(zs_1_1[k] | z_zero[k], 1);
  }
  target += std_normal_lpdf(zs_1_2);
  target += std_normal_lpdf(zs_2_1);
  target += std_normal_lpdf(diff_pen);
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept + Zs_1_1 * s_1_1 + Zs_1_2 * s_1_2 + Zs_2_1 * s_2_1 + 0.05 * sum(diff_pen);
    for (n in 1:N) {
      mu[n] += bsp_mo * csum_mo[Xmo_1[n]];
    }
    target += normal_lpdf(Y | mu, sigma);
  }
  target += lprior;
}
";
    let imported = import(stan);
    for expected in [
        "knots_1_1",
        "knots_1_2",
        "knots_2_1",
        "knots_1_1_minus_1",
        "Jmo_1",
    ] {
        assert!(
            imported.num_source.contains(expected),
            "expected dimension `{expected}` in emitted .num:\n{}",
            imported.num_source
        );
    }
    assert!(
        imported.num_source.contains("con_simo_1: real[Jmo_1]")
            && imported.num_source.contains("simo_1: simplex[Jmo_1]"),
        "expected unified Jmo_1 across data and parameters:\n{}",
        imported.num_source
    );
    assert!(
        imported
            .num_source
            .contains("sum(ones(knots_1_1_minus_1)) == knots_1[0] - 1"),
        "expected linear-combination runtime guard:\n{}",
        imported.num_source
    );
    assert!(
        imported.num_source.contains("sum(ones(Jmo_1)) == Jmo[0]"),
        "expected Jmo_1 runtime guard:\n{}",
        imported.num_source
    );

    // N = 4, nb_1 = 2 (knots_1 = [3, 2]), nb_2 = 1 (knots_2 = [2]), Imo = 1 (Jmo = [3]).
    let y = vec![0.9, -0.4, 1.8, 0.2];
    let zs11 = vec![
        0.2, -0.3, 0.5, //
        -0.1, 0.4, -0.2, //
        0.6, 0.1, 0.3, //
        -0.4, 0.2, -0.5,
    ];
    let zs12 = vec![0.3, -0.2, 0.5, 0.1, -0.4, 0.6, 0.2, -0.3];
    let zs21 = vec![-0.2, 0.4, 0.3, -0.5, 0.1, 0.2, -0.6, 0.3];
    let xmo_zero = vec![0usize, 1, 2, 1];
    let con_simo = vec![1.5, 2.0, 1.0];

    let bound_data = BoundData::new()
        .with_dim("N", 4)
        .with_dim("nb_1", 2)
        .with_dim("knots_1_1", 3)
        .with_dim("knots_1_2", 2)
        .with_dim("knots_1_1_minus_1", 2)
        .with_dim("nb_2", 1)
        .with_dim("knots_2_1", 2)
        .with_dim("Imo", 1)
        .with_dim("Jmo_1", 3)
        .with_reals("Y", y.clone())
        .with_ints("knots_1", vec![3, 2])
        .with_reals("Zs_1_1", zs11.clone())
        .with_reals("Zs_1_2", zs12.clone())
        .with_ints("knots_2", vec![2])
        .with_reals("Zs_2_1", zs21.clone())
        .with_ints("Jmo", vec![3])
        .with_indices("Xmo_1", &xmo_zero)
        .with_reals("con_simo_1", con_simo.clone())
        .with_ints("prior_only", vec![0]);

    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
    let mut idx_map = std::collections::BTreeMap::new();
    for v in &post.layout().vars {
        idx_map.insert(v.name.as_str(), (v.offset, v.len));
    }

    let intercept = 0.2;
    let z11 = [0.3, -0.5, 0.4];
    let z12 = [-0.2, 0.7];
    let z21 = [0.5, -0.3];
    let dpen = [0.25, -0.15];
    let sds1 = [0.6_f64, 0.9_f64];
    let sds2 = [0.7_f64];
    let u_simo = [0.3_f64, -0.4_f64];
    let bsp_mo = 0.85_f64;
    let sigma = 1.1_f64;

    let mut q = vec![0.0; post.layout().total_dim];
    q[idx_map["Intercept"].0] = intercept;
    q[idx_map["zs_1_1"].0..idx_map["zs_1_1"].0 + 3].copy_from_slice(&z11);
    q[idx_map["zs_1_2"].0..idx_map["zs_1_2"].0 + 2].copy_from_slice(&z12);
    q[idx_map["zs_2_1"].0..idx_map["zs_2_1"].0 + 2].copy_from_slice(&z21);
    q[idx_map["diff_pen"].0..idx_map["diff_pen"].0 + 2].copy_from_slice(&dpen);
    q[idx_map["sds_1"].0..idx_map["sds_1"].0 + 2].copy_from_slice(&[sds1[0].ln(), sds1[1].ln()]);
    q[idx_map["sds_2"].0] = sds2[0].ln();
    q[idx_map["simo_1"].0..idx_map["simo_1"].0 + 2].copy_from_slice(&u_simo);
    q[idx_map["bsp_mo"].0] = bsp_mo;
    q[idx_map["sigma"].0] = sigma.ln();

    let eval_exact = |qv: &[f64]| -> f64 {
        let iv = qv[idx_map["Intercept"].0];
        let z11v = &qv[idx_map["zs_1_1"].0..idx_map["zs_1_1"].0 + 3];
        let z12v = &qv[idx_map["zs_1_2"].0..idx_map["zs_1_2"].0 + 2];
        let z21v = &qv[idx_map["zs_2_1"].0..idx_map["zs_2_1"].0 + 2];
        let dpv = &qv[idx_map["diff_pen"].0..idx_map["diff_pen"].0 + 2];
        let lsd1 = &qv[idx_map["sds_1"].0..idx_map["sds_1"].0 + 2];
        let lsd2 = qv[idx_map["sds_2"].0];
        let us = &qv[idx_map["simo_1"].0..idx_map["simo_1"].0 + 2];
        let bm = qv[idx_map["bsp_mo"].0];
        let lsig = qv[idx_map["sigma"].0];

        let (simo, simo_jac) = stan_simplex_forward(us);
        let csum = [simo[0], simo[0] + simo[1], simo[0] + simo[1] + simo[2]];
        let sd1 = [lsd1[0].exp(), lsd1[1].exp()];
        let sd2 = lsd2.exp();
        let sig = lsig.exp();

        let mut lp = student_t_lpdf(iv, 3.0, 0.0, 2.5)
            + dirichlet_lpdf(&simo, &con_simo)
            + normal_lpdf(bm, 0.0, 2.0)
            + student_t_lpdf(sd1[0], 3.0, 0.0, 2.5)
            + student_t_lpdf(sd1[1], 3.0, 0.0, 2.5)
            + 2.0 * LN_2
            + student_t_lpdf(sd2, 3.0, 0.0, 2.5)
            + LN_2
            + student_t_lpdf(sig, 3.0, 0.0, 2.5)
            + LN_2
            + lsd1[0]
            + lsd1[1]
            + lsd2
            + lsig
            + simo_jac;
        for &v in z11v.iter().chain(z12v).chain(z21v).chain(dpv) {
            lp += normal_lpdf(v, 0.0, 1.0);
        }
        let dpen_sum: f64 = dpv.iter().sum();
        for n in 0..4 {
            let mut mu = iv + 0.05 * dpen_sum + bm * csum[xmo_zero[n]];
            for k in 0..3 {
                mu += zs11[n * 3 + k] * (sd1[0] * z11v[k]);
            }
            for k in 0..2 {
                mu += zs12[n * 2 + k] * (sd1[1] * z12v[k]);
                mu += zs21[n * 2 + k] * (sd2 * z21v[k]);
            }
            lp += normal_lpdf(y[n], mu, sig);
        }
        lp
    };

    verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
    verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

    // Collision-free disambiguation when a user already declared `knots_1_1`.
    let collision_stan = r"
data {
  int<lower=1> nb_1;
  array[nb_1] int<lower=1> knots_1;
  int<lower=1> knots_1_1;
}
parameters {
  vector[knots_1_1] a;
  vector[knots_1[1]] b;
}
model {
  a ~ std_normal();
  b ~ std_normal();
}
";
    let coll = import(collision_stan);
    assert!(
        coll.num_source.contains("knots_1_1_")
            && coll
                .num_source
                .contains("plate i in knots_1_1 {\n        a[i]")
            && coll
                .num_source
                .contains("plate i in knots_1_1_ {\n        b[i]"),
        "expected collision-free disambiguation `knots_1_1_`:\n{}",
        coll.num_source
    );
}

/// Issue #422 negative controls: invalid indexed array sizes MUST fail closed cleanly at import time.
#[test]
fn brms_422_indexed_int_array_sizes_fail_closed() {
    // 1. 0-based index `knots_1[0]`.
    let (c0, _, _) = refused(
        r"
data {
  int<lower=1> nb_1;
  array[nb_1] int knots_1;
}
parameters {
  vector[knots_1[0]] z;
}
model { z ~ std_normal(); }
",
    );
    assert!(
        c0.contains("non-positive") || c0.contains("knots_1[0]"),
        "unexpected refusal for knots_1[0]: {c0}"
    );

    // 2. Negative index `knots_1[-1]`.
    let (c_neg, _, _) = refused(
        r"
data {
  int<lower=1> nb_1;
  array[nb_1] int knots_1;
}
parameters {
  vector[knots_1[-1]] z;
}
model { z ~ std_normal(); }
",
    );
    assert!(
        c_neg.contains("non-positive") || c_neg.contains("knots_1[-1]"),
        "unexpected refusal for knots_1[-1]: {c_neg}"
    );

    // 3. Dynamic / non-literal index `knots_1[i]`.
    let (c_dyn, _, _) = refused(
        r"
data {
  int<lower=1> nb_1;
  array[nb_1] int knots_1;
  int<lower=1> i;
}
parameters {
  vector[knots_1[i]] z;
}
model { z ~ std_normal(); }
",
    );
    assert!(
        c_dyn.contains("dynamically indexed") || c_dyn.contains("knots_1"),
        "unexpected refusal for knots_1[i]: {c_dyn}"
    );

    // 4. Real data array used as size.
    refused(
        r"
data {
  int<lower=1> M;
  array[M] real x;
}
parameters {
  vector[x[1]] z;
}
model { z ~ std_normal(); }
",
    );

    // 5. 2D integer data array used as size.
    refused(
        r"
data {
  array[2, 2] int mat_k;
}
parameters {
  vector[mat_k[1, 1]] z;
}
model { z ~ std_normal(); }
",
    );

    // 6. Parameter vector/array used as size.
    refused(
        r"
data {
  int<lower=1> nb_1;
}
parameters {
  vector[nb_1] p;
  vector[p[1]] z;
}
model { p ~ std_normal(); z ~ std_normal(); }
",
    );

    // 7. Out-of-bounds against static array length `c > L`.
    let (c_oob, _, _) = refused(
        r"
data {
  array[2] int knots_1;
}
parameters {
  vector[knots_1[3]] z;
}
model { z ~ std_normal(); }
",
    );
    assert!(
        c_oob.contains("out-of-bounds") || c_oob.contains("knots_1[3]"),
        "unexpected refusal for static OOB knots_1[3]: {c_oob}"
    );

    // 8. Non-data (`transformed data`) integer array used as size.
    refused(
        r"
data {
  int<lower=1> nb_1;
}
transformed data {
  array[nb_1] int td_knots = rep_array(3, nb_1);
}
parameters {
  vector[td_knots[1]] z;
}
model { z ~ std_normal(); }
",
    );
}

fn categorical_logit_lpmf_0based(y: usize, logits: &[f64]) -> f64 {
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = max_l + logits.iter().map(|&l| (l - max_l).exp()).sum::<f64>().ln();
    logits[y] - lse
}

fn mv_normal_chol_2d_lpdf(y: [f64; 2], mu: [f64; 2], l11: f64, l21: f64, l22: f64) -> f64 {
    let d0 = y[0] - mu[0];
    let d1 = y[1] - mu[1];
    let z0 = d0 / l11;
    let z1 = (d1 - l21 * z0) / l22;
    -(2.0 * PI).ln() - l11.ln() - l22.ln() - f64::midpoint(z0 * z0, z1 * z1)
}

/// Issue #420 Case 1: `brms` `categorical` model (`Ch11:b11.13` shape) where `int<lower=2> ncat`
/// is assigned `transpose([mu1[n], mu2[n], 0])`.
#[test]
fn brms_420_categorical_ncat_static_specialization_parity() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=2> ncat;
  array[N] int Y;
  int prior_only;
}
parameters {
  real Intercept_mu1;
  real Intercept_mu2;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(Intercept_mu1 | 0, 1.5);
  lprior += normal_lpdf(Intercept_mu2 | 0, 1.5);
}
model {
  if (!prior_only) {
    vector[N] mu1 = rep_vector(0.0, N);
    vector[N] mu2 = rep_vector(0.0, N);
    array[N] vector[ncat] mu;
    mu1 += Intercept_mu1;
    mu2 += Intercept_mu2;
    for (n in 1:N) {
      mu[n] = transpose([mu1[n], mu2[n], 0]);
    }
    for (n in 1:N) {
      target += categorical_logit_lpmf(Y[n] | mu[n]);
    }
  }
  target += lprior;
}
";
    let imported = import(stan);
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| { w.contains("data dimension `ncat` is statically specialized to `3`") }),
        "expected static specialization warning for ncat=3, got: {:?}",
        imported.warnings
    );
    assert!(
        imported.num_source.contains("ncat = 3"),
        "expected `ncat = 3` in emitted .num header:\n{}",
        imported.num_source
    );

    let y_zero = vec![0usize, 1, 2, 1, 0, 2];
    let i1 = 0.45_f64;
    let i2 = -0.35_f64;

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", y_zero.len())
            .with_dim("ncat", 3)
            .with_indices("Y", &y_zero)
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", y_zero.len())
            .with_dim("ncat", 3)
            .with_indices("Y", &y_zero)
            .with_ints("prior_only", vec![prior_only]);

        let exact = |a1: f64, a2: f64| -> f64 {
            let mut lp = normal_lpdf(a1, 0.0, 1.5) + normal_lpdf(a2, 0.0, 1.5);
            if prior_only == 0 {
                for &cat in &y_zero {
                    lp += categorical_logit_lpmf_0based(cat, &[a1, a2, 0.0]);
                }
            }
            lp
        };

        let params = ParamEnv::new()
            .with_real("Intercept_mu1", i1)
            .with_real("Intercept_mu2", i2);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact(i1, i2);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "categorical prior_only={prior_only}: ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx_map["Intercept_mu1"]] = i1;
        q[idx_map["Intercept_mu2"]] = i2;

        let eval_exact =
            |qv: &[f64]| exact(qv[idx_map["Intercept_mu1"]], qv[idx_map["Intercept_mu2"]]);
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
    }

    // Binding with conflicting `ncat = 4` MUST fail at bind time.
    let bad_bound = BoundData::new()
        .with_dim("N", y_zero.len())
        .with_dim("ncat", 4)
        .with_indices("Y", &y_zero)
        .with_ints("prior_only", vec![0]);
    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let Err(bind_err) = ReducedPosterior::bind(plan, &bad_bound) else {
        panic!("conflicting ncat=4 must fail at bind time");
    };
    assert!(
        bind_err.contains("ncat") && bind_err.contains('3') && bind_err.contains('4'),
        "unexpected bind error: {bind_err}"
    );
}

/// Issue #420 Case 2: `brms` multivariate `set_rescor(TRUE)` model (`Ch14:b14.6` shape) with
/// `nresp == 2`, `N_e == N`, `N_w == N`, `diag_pre_multiply(sigma, Lrescor)`, and
/// `multi_normal_cholesky_lpdf(Y | Mu, LSigma)`.
#[test]
fn brms_420_multivariate_set_rescor_nresp_and_data_dims_parity() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> N_e;
  vector[N_e] Y_e;
  int<lower=1> N_w;
  vector[N_w] Y_w;
  int<lower=1> nresp;
  int nrescor;
  int prior_only;
}
transformed data {
  array[N] vector[nresp] Y;
  for (n in 1:N) {
    Y[n] = transpose([Y_e[n], Y_w[n]]);
  }
}
parameters {
  real Intercept_e;
  real Intercept_w;
  real<lower=0> sigma_e;
  real<lower=0> sigma_w;
  cholesky_factor_corr[nresp] Lrescor;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(Intercept_e | 0, 2);
  lprior += normal_lpdf(Intercept_w | 0, 2);
  lprior += student_t_lpdf(sigma_e | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += student_t_lpdf(sigma_w | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += lkj_corr_cholesky_lpdf(Lrescor | 1);
}
model {
  if (!prior_only) {
    vector[N_e] mu_e = rep_vector(0.0, N_e);
    vector[N_w] mu_w = rep_vector(0.0, N_w);
    array[N] vector[nresp] Mu;
    vector[nresp] sigma = transpose([sigma_e, sigma_w]);
    matrix[nresp, nresp] LSigma = diag_pre_multiply(sigma, Lrescor);
    mu_e += Intercept_e;
    mu_w += Intercept_w;
    for (n in 1:N) {
      Mu[n] = transpose([mu_e[n], mu_w[n]]);
    }
    target += multi_normal_cholesky_lpdf(Y | Mu, LSigma);
  }
  target += lprior;
}
";
    let imported = import(stan);
    for expected_warn in [
        "data dimension `nresp` is statically specialized to `2`",
        "inferred data dimension constraint `N_e == N`",
        "inferred data dimension constraint `N_w == N`",
    ] {
        assert!(
            imported.warnings.iter().any(|w| w.contains(expected_warn)),
            "missing expected warning `{expected_warn}` in {:?}",
            imported.warnings
        );
    }
    assert!(
        imported.num_source.contains("nresp = 2")
            && imported
                .num_source
                .contains("sum(ones(N_e)) == sum(ones(N))")
            && imported
                .num_source
                .contains("sum(ones(N_w)) == sum(ones(N))"),
        "expected nresp=2 and runtime dim guards in emitted .num:\n{}",
        imported.num_source
    );

    let y_e = vec![0.6, -0.4, 1.3, 0.2, -0.9];
    let y_w = vec![1.1, -0.2, 0.8, -0.5, -1.2];
    let ie = 0.25_f64;
    let iw = -0.15_f64;
    let se = 1.15_f64;
    let sw = 0.85_f64;
    let u_rho = 0.4_f64;
    let rho = u_rho.tanh();
    let l22 = (1.0 - rho * rho).sqrt();

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", 5)
            .with_dim("N_e", 5)
            .with_dim("N_w", 5)
            .with_dim("nresp", 2)
            .with_reals("Y_e", y_e.clone())
            .with_reals("Y_w", y_w.clone())
            .with_ints("nrescor", vec![1])
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", 5)
            .with_dim("N_e", 5)
            .with_dim("N_w", 5)
            .with_dim("nresp", 2)
            .with_reals("Y_e", y_e.clone())
            .with_reals("Y_w", y_w.clone())
            .with_ints("nrescor", vec![1])
            .with_ints("prior_only", vec![prior_only]);

        let exact_constrained = |a_e: f64, a_w: f64, s_e: f64, s_w: f64, r: f64| -> f64 {
            let mut lp = normal_lpdf(a_e, 0.0, 2.0)
                + normal_lpdf(a_w, 0.0, 2.0)
                + student_t_lpdf(s_e, 3.0, 0.0, 2.5)
                + LN_2
                + student_t_lpdf(s_w, 3.0, 0.0, 2.5)
                + LN_2
                - LN_2; // lkj_corr_cholesky(2x2 | 1) normalizing constant
            if prior_only == 0 {
                let c22 = (1.0 - r * r).sqrt();
                for n in 0..5 {
                    lp += mv_normal_chol_2d_lpdf(
                        [y_e[n], y_w[n]],
                        [a_e, a_w],
                        s_e,
                        s_w * r,
                        s_w * c22,
                    );
                }
            }
            lp
        };

        let params = ParamEnv::new()
            .with_real("Intercept_e", ie)
            .with_real("Intercept_w", iw)
            .with_real("sigma_e", se)
            .with_real("sigma_w", sw)
            .with_reals("Lrescor", vec![1.0, 0.0, rho, l22]);
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(ie, iw, se, sw, rho);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "set_rescor prior_only={prior_only}: ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx_map["Intercept_e"]] = ie;
        q[idx_map["Intercept_w"]] = iw;
        q[idx_map["sigma_e"]] = se.ln();
        q[idx_map["sigma_w"]] = sw.ln();
        q[idx_map["Lrescor"]] = u_rho;

        let eval_exact = |qv: &[f64]| -> f64 {
            let ae = qv[idx_map["Intercept_e"]];
            let aw = qv[idx_map["Intercept_w"]];
            let lse = qv[idx_map["sigma_e"]];
            let lsw = qv[idx_map["sigma_w"]];
            let ur = qv[idx_map["Lrescor"]];
            let r = ur.tanh();
            let jac_chol = (1.0 - r * r).ln();
            exact_constrained(ae, aw, lse.exp(), lsw.exp(), r) + lse + lsw + jac_chol
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

        // Runtime guard MUST reject mismatched `N_e != N`!
        let bad_ne = BoundData::new()
            .with_dim("N", 5)
            .with_dim("N_e", 6)
            .with_dim("N_w", 5)
            .with_dim("nresp", 2)
            .with_reals("Y_e", y_e.clone())
            .with_reals("Y_w", y_w.clone())
            .with_ints("nrescor", vec![1])
            .with_ints("prior_only", vec![prior_only]);
        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        if let Ok(bad_post) = ReducedPosterior::bind(plan, &bad_ne) {
            let out = bad_post.eval_value(&q, &mut ReducedScratch::default());
            assert!(
                !matches!(out, Outcome::Finite(v) if v.is_finite()),
                "must reject N_e=6 != N=5, got {out:?}"
            );
        }
    }
}

/// Issue #420 Case 3: `brms` multi-response `mi()` model (`Ch15:b15.5` shape) with
/// `N_k` vs `N_b`, `Yl_b[Jmi_b] = Ymi_b`, and `for (n in 1:N_k) mu_k[n] += (bsp_k[1]) * Yl_b[n]`.
#[test]
fn brms_420_multi_response_mi_data_dim_unification_parity() {
    let stan = r"
data {
  int<lower=1> N;
  int<lower=1> N_k;
  vector[N_k] Y_k;
  int<lower=1> N_b;
  vector[N_b] Y_b;
  int<lower=0> Nmi_b;
  array[Nmi_b] int<lower=1> Jmi_b;
  int prior_only;
}
parameters {
  real Intercept_k;
  vector[1] bsp_k;
  real<lower=0> sigma_k;
  real Intercept_b;
  real<lower=0> sigma_b;
  vector[Nmi_b] Ymi_b;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(Intercept_k | 0, 2);
  lprior += normal_lpdf(bsp_k | 0, 1);
  lprior += student_t_lpdf(sigma_k | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += normal_lpdf(Intercept_b | 0, 2);
  lprior += student_t_lpdf(sigma_b | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
}
model {
  if (!prior_only) {
    vector[N_b] Yl_b = Y_b;
    vector[N_k] mu_k = rep_vector(0.0, N_k);
    vector[N_b] mu_b = rep_vector(0.0, N_b);
    Yl_b[Jmi_b] = Ymi_b;
    mu_k += Intercept_k;
    mu_b += Intercept_b;
    for (n in 1:N_k) {
      mu_k[n] += (bsp_k[1]) * Yl_b[n];
    }
    target += normal_lpdf(Y_k | mu_k, sigma_k);
    target += normal_lpdf(Yl_b | mu_b, sigma_b);
  }
  target += lprior;
}
";
    let imported = import(stan);
    assert!(
        imported
            .warnings
            .iter()
            .any(|w| w.contains("inferred data dimension constraint `N_b == N_k`")),
        "expected N_b == N_k warning, got: {:?}",
        imported.warnings
    );
    assert!(
        imported
            .num_source
            .contains("sum(ones(N_b)) == sum(ones(N_k))"),
        "expected runtime equality guard for N_b == N_k:\n{}",
        imported.num_source
    );

    let y_k = vec![1.2, -0.5, 0.8, 2.1, -0.3];
    // Entries 1 and 3 are missing (overwritten by `Ymi_b`); put huge sentinel dummies to verify
    // zero sensitivity to overwritten dummy data!
    let y_b = vec![0.4, 9999.0, -0.6, -8888.0, 1.1];
    let jmi_zero = vec![1usize, 3];

    let ik = 0.3_f64;
    let bsp = 0.75_f64;
    let sk = 0.9_f64;
    let ib = -0.2_f64;
    let sb = 1.2_f64;
    let ymi = [0.55_f64, -0.45_f64];

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N_k", 5)
            .with_dim("N_b", 5)
            .with_dim("Nmi_b", 2)
            .with_ints("N", vec![5])
            .with_reals("Y_k", y_k.clone())
            .with_reals("Y_b", y_b.clone())
            .with_indices("Jmi_b", &jmi_zero)
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N_k", 5)
            .with_dim("N_b", 5)
            .with_dim("Nmi_b", 2)
            .with_ints("N", vec![5])
            .with_reals("Y_k", y_k.clone())
            .with_reals("Y_b", y_b.clone())
            .with_indices("Jmi_b", &jmi_zero)
            .with_ints("prior_only", vec![prior_only]);

        let exact_constrained =
            |ak: f64, bk: f64, sig_k: f64, ab: f64, sig_b: f64, ym: [f64; 2]| -> f64 {
                let mut lp = normal_lpdf(ak, 0.0, 2.0)
                    + normal_lpdf(bk, 0.0, 1.0)
                    + student_t_lpdf(sig_k, 3.0, 0.0, 2.5)
                    + LN_2
                    + normal_lpdf(ab, 0.0, 2.0)
                    + student_t_lpdf(sig_b, 3.0, 0.0, 2.5)
                    + LN_2;
                if prior_only == 0 {
                    let yl = [y_b[0], ym[0], y_b[2], ym[1], y_b[4]];
                    for n in 0..5 {
                        lp += normal_lpdf(y_k[n], ak + bk * yl[n], sig_k);
                        lp += normal_lpdf(yl[n], ab, sig_b);
                    }
                }
                lp
            };

        let params = ParamEnv::new()
            .with_real("Intercept_k", ik)
            .with_reals("bsp_k", vec![bsp])
            .with_real("sigma_k", sk)
            .with_real("Intercept_b", ib)
            .with_real("sigma_b", sb)
            .with_reals("Ymi_b", ymi.to_vec());
        let ref_lp = log_density(&imported, &ref_data, &params);
        let exp_lp = exact_constrained(ik, bsp, sk, ib, sb, ymi);
        assert!(
            (ref_lp - exp_lp).abs() < 1e-12 * (1.0 + exp_lp.abs()),
            "mi() prior_only={prior_only}: ref ({ref_lp:.15}) != exact ({exp_lp:.15})\n{}",
            imported.num_source
        );

        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound_data).unwrap();
        let mut idx_map = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            idx_map.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; post.layout().total_dim];
        q[idx_map["Intercept_k"]] = ik;
        q[idx_map["bsp_k"]] = bsp;
        q[idx_map["sigma_k"]] = sk.ln();
        q[idx_map["Intercept_b"]] = ib;
        q[idx_map["sigma_b"]] = sb.ln();
        let ym_off = idx_map["Ymi_b"];
        q[ym_off..ym_off + 2].copy_from_slice(&ymi);

        let eval_exact = |qv: &[f64]| -> f64 {
            let ak = qv[idx_map["Intercept_k"]];
            let bk = qv[idx_map["bsp_k"]];
            let lsk = qv[idx_map["sigma_k"]];
            let ab = qv[idx_map["Intercept_b"]];
            let lsb = qv[idx_map["sigma_b"]];
            let ym = [qv[ym_off], qv[ym_off + 1]];
            exact_constrained(ak, bk, lsk.exp(), ab, lsb.exp(), ym) + lsk + lsb
        };
        verify_compiled_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);
        verify_compiled_for_data_exact_and_fd(&imported, &bound_data, &q, eval_exact, 1e-11);

        // Runtime guard MUST reject mismatched `N_b != N_k`!
        let bad_nb = BoundData::new()
            .with_dim("N_k", 5)
            .with_dim("N_b", 7)
            .with_dim("Nmi_b", 2)
            .with_ints("N", vec![5])
            .with_reals("Y_k", y_k.clone())
            .with_reals("Y_b", y_b.clone())
            .with_indices("Jmi_b", &jmi_zero)
            .with_ints("prior_only", vec![prior_only]);
        let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
        if let Ok(bad_post) = ReducedPosterior::bind(plan, &bad_nb) {
            let out = bad_post.eval_value(&q, &mut ReducedScratch::default());
            assert!(
                !matches!(out, Outcome::Finite(v) if v.is_finite()),
                "must reject N_b=7 != N_k=5, got {out:?}"
            );
        }
    }
}

/// Issue #420: General non-brms `ulam`-style static-literal vs `data`-dimension unification
/// in both directions (`[G]` vs `[Dim4]`, `[Dim5]` vs `[M]`, `[S, S]` vs `[Dim3, Dim3]`)
/// with arbitrary identifier names (verifying zero hardcoded `brms` names).
#[test]
fn brms_420_general_ulam_static_literal_unification_parity() {
    let stan = r"
data {
  int<lower=1> G;
  vector[4] u_bar;
  int<lower=1> M;
  vector[5] y_obs;
  int<lower=1> S;
  matrix[3, 3] dmat;
}
parameters {
  vector[G] u;
  vector[M] x;
  real<lower=0> etasq;
  real<lower=0> rhosq;
  vector[S] k;
}
model {
  u ~ normal(u_bar, 1.0);
  y_obs ~ normal(x, 0.5);
  matrix[S, S] Kmat = add_diag(etasq * tcrossprod(dmat), 0.1 + rhosq);
  k ~ multi_normal(rep_vector(0.0, S), Kmat);
  etasq ~ exponential(1.0);
  rhosq ~ exponential(1.0);
}
";
    let imported = import(stan);
    for expected in [
        "data dimension `G` is statically specialized to `4`",
        "data dimension `M` is statically specialized to `5`",
        "data dimension `S` is statically specialized to `3`",
    ] {
        assert!(
            imported.warnings.iter().any(|w| w.contains(expected)),
            "missing warning `{expected}` in {:?}",
            imported.warnings
        );
    }
    assert!(
        imported.num_source.contains("G = 4")
            && imported.num_source.contains("M = 5")
            && imported.num_source.contains("S = 3"),
        "expected G=4, M=5, S=3 in emitted .num:\n{}",
        imported.num_source
    );

    let u_bar = vec![0.1, -0.2, 0.3, -0.4];
    let y_obs = vec![1.0, 0.5, -0.5, 0.2, -0.8];
    let dmat = vec![
        0.0, 1.0, 4.0, //
        1.0, 0.0, 1.0, //
        4.0, 1.0, 0.0,
    ];
    let bound_data = BoundData::new()
        .with_dim("G", 4)
        .with_dim("M", 5)
        .with_dim("S", 3)
        .with_reals("u_bar", u_bar)
        .with_reals("y_obs", y_obs)
        .with_reals("dmat", dmat);
    let plan = compile_plan_for_data(
        &imported.model,
        CompileOptions::default(),
        Some(&bound_data),
    )
    .expect("compile_plan_for_data");
    let post = ReducedPosterior::bind(plan, &bound_data).expect("bind");
    let q = vec![0.2_f64; post.layout().total_dim];
    let mut grad = vec![0.0; q.len()];
    let mut scratch = ReducedScratch::default();
    let Outcome::Finite(lp) = post.eval_value_grad(&q, &mut grad, &mut scratch) else {
        panic!("expected finite log-density");
    };
    assert!(lp.is_finite());
    let h = 1e-6;
    for j in 0..q.len() {
        let (mut qp, mut qm) = (q.clone(), q.clone());
        qp[j] += h;
        qm[j] -= h;
        let (Outcome::Finite(lp_p), Outcome::Finite(lp_m)) = (
            post.eval_value(&qp, &mut scratch),
            post.eval_value(&qm, &mut scratch),
        ) else {
            panic!("FD eval failed");
        };
        let fd = (lp_p - lp_m) / (2.0 * h);
        assert!(
            (grad[j] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
            "AD grad[{j}]={} != FD {fd}",
            grad[j]
        );
    }
}

/// Issue #420 negative controls: conflicting static specializations, declared bound violations,
/// conflicting bound intersections, and linear contradictions MUST fail closed at import time.
#[test]
fn brms_420_dim_unification_negative_controls_fail_closed() {
    // 1. Conflicting static specialization: `ncat` assigned both length 2 and length 3.
    let (c1, ..) = refused(
        r"
data { int<lower=1> ncat; }
parameters { real a; real b; real c; }
model {
  vector[ncat] v1 = transpose([a, b]);
  vector[ncat] v2 = transpose([a, b, c]);
  a ~ std_normal(); b ~ std_normal(); c ~ std_normal();
  target += sum(v1) + sum(v2);
}
",
    );
    assert!(
        c1.contains("conflicting static specialization"),
        "expected conflicting static specialization, got: {c1}"
    );

    // 2. Transitive conflicting static specialization (`D1 == D2`, `D1 == 2`, `D2 == 3`).
    let (c2, ..) = refused(
        r"
data { int<lower=1> D1; int<lower=1> D2; }
parameters { real a; real b; real c; }
model {
  vector[D1] v1 = transpose([a, b]);
  vector[D2] v2 = transpose([a, b, c]);
  vector[D1] v3 = v1 + v2;
  a ~ std_normal(); b ~ std_normal(); c ~ std_normal();
  target += sum(v3);
}
",
    );
    assert!(
        c2.contains("conflicting static specialization"),
        "expected transitive static conflict, got: {c2}"
    );

    // 3. Static specialization violating declared `<lower=4>` bound (`K == 3 < 4`).
    let (c3, ..) = refused(
        r"
data { int<lower=4> ncat; }
parameters { real a; real b; }
model {
  vector[ncat] v = transpose([a, b, 0]);
  a ~ std_normal(); b ~ std_normal();
  target += sum(v);
}
",
    );
    assert!(
        c3.contains("conflicting static specialization"),
        "expected lower-bound violation refusal, got: {c3}"
    );

    // 4. Static specialization violating declared `<upper=2>` bound (`K == 3 > 2`).
    let (c4, ..) = refused(
        r"
data { int<lower=1, upper=2> D; }
parameters { real a; real b; }
model {
  vector[D] v = transpose([a, b, 0]);
  a ~ std_normal(); b ~ std_normal();
  target += sum(v);
}
",
    );
    assert!(
        c4.contains("conflicting static specialization"),
        "expected upper-bound violation refusal, got: {c4}"
    );

    // 5. Data-dim unification with disjoint declared bounds (`<lower=5>` vs `<upper=3>`).
    let (c5, ..) = refused(
        r"
data {
  int<lower=5> A;
  int<lower=1, upper=3> B;
  vector[A] xa;
  vector[B] xb;
}
parameters { real theta; }
model {
  theta ~ normal(sum(xa + xb), 1);
}
",
    );
    assert!(
        c5.contains("conflicting data dimension constraint"),
        "expected disjoint bound refusal, got: {c5}"
    );

    // 6. Linear contradiction `N == N + 1`.
    let (c6, ..) = refused(
        r"
data {
  int<lower=1> N;
  vector[N] a;
  vector[N + 1] b;
}
parameters { real theta; }
model {
  vector[N] s = a + b;
  theta ~ normal(sum(s), 1);
}
",
    );
    assert!(
        c6.contains("conflicting dimension constraint"),
        "expected N == N + 1 contradiction refusal, got: {c6}"
    );

    // 7. Non-positive static specialization (`K <= 0`): `D + 1 == 1 => D == 0` and `D + 2 == 1 => D == -1`.
    let (c7a, ..) = refused(
        r"
data { int D; }
parameters { real a; }
model {
  vector[D + 1] v = transpose([a]);
  a ~ std_normal();
  target += sum(v);
}
",
    );
    assert!(
        c7a.contains("impossible static specialization"),
        "expected K == 0 static specialization refusal, got: {c7a}"
    );
    let (c7b, ..) = refused(
        r"
data { int D; }
parameters { real a; }
model {
  vector[D + 2] v = transpose([a]);
  a ~ std_normal();
  target += sum(v);
}
",
    );
    assert!(
        c7b.contains("impossible static specialization"),
        "expected K == -1 static specialization refusal, got: {c7b}"
    );

    // 8. Non-integer static specialization (`2 * D == 3`).
    let (c8, ..) = refused(
        r"
data { int<lower=1> D; }
parameters { real a; real b; real c; }
model {
  vector[2 * D] v = transpose([a, b, c]);
  a ~ std_normal(); b ~ std_normal(); c ~ std_normal();
  target += sum(v);
}
",
    );
    assert!(
        c8.contains("conflicting static specialization"),
        "expected non-integer static specialization refusal, got: {c8}"
    );
}

/// Issue #420 R1 review regressions:
/// 1. Shifted `transformed data` affine constraint (`Kc == K - 1`) combined with static
///    specialization (`Kc == 2`) propagates `K == 3`, verifies parity, and rejects conflicts.
/// 2. Partial-range indexing (`array[N + 1] real x; for (n in 1:N) x[n]`) and non-square
///    diagonal indexing (`matrix[N, M] A; for (n in 1:N) ... A[n, n]`) do NOT over-constrain.
/// 3. `generated quantities`-only dimension constraints and canonicalized `diagonal(M)`.
#[test]
fn brms_420_r1_review_regressions_shifted_static_partial_loop_and_gq() {
    // 1a. Consistent shifted affine + static specialization (`Kc == K - 1` + `Kc == 2` => `K == 3`).
    let shifted_static = import(
        r"
data {
  int<lower=1> N;
  int<lower=1> K;
  int<lower=1> Kc;
  matrix[N, K] X;
  vector[N] Y;
}
transformed data {
  vector[Kc] means_X;
  matrix[N, Kc] Xc;
  for (i in 2:K) {
    means_X[i - 1] = mean(X[, i]);
    Xc[, i - 1] = X[, i] - means_X[i - 1];
  }
}
parameters {
  vector[Kc] b;
}
model {
  vector[Kc] b0 = transpose([0.0, 0.0]);
  b ~ normal(b0, 1.0);
  Y ~ normal(Xc * b, 1.0);
}
",
    );
    assert!(
        shifted_static.num_source.contains("K = 3") && shifted_static.num_source.contains("Kc = 2"),
        "expected K = 3 and Kc = 2 in emitted .num:\n{}",
        shifted_static.num_source
    );
    let x_mat = vec![
        1.0, 0.0, 1.0, //
        1.0, 2.0, -1.0, //
        1.0, -2.0, 0.0,
    ];
    let y_vec = vec![0.5, -0.3, 0.8];
    let bound = BoundData::new()
        .with_dim("N", 3)
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_reals("X", x_mat.clone())
        .with_reals("Y", y_vec.clone());
    verify_compiled_for_data_exact_and_fd(
        &shifted_static,
        &bound,
        &[0.3, -0.4],
        |q| {
            let mut lp = normal_lpdf(q[0], 0.0, 1.0) + normal_lpdf(q[1], 0.0, 1.0);
            let xc = [[0.0, 1.0], [2.0, -1.0], [-2.0, 0.0]];
            for n in 0..3 {
                lp += normal_lpdf(y_vec[n], xc[n][0] * q[0] + xc[n][1] * q[1], 1.0);
            }
            lp
        },
        1e-11,
    );
    // Conflicting K = 4 MUST fail at bind time.
    let bad_k = BoundData::new()
        .with_dim("N", 3)
        .with_dim("K", 4)
        .with_dim("Kc", 2)
        .with_reals("X", x_mat)
        .with_reals("Y", y_vec);
    let plan = compile_plan(&shifted_static.model, CompileOptions::default()).unwrap();
    assert!(
        ReducedPosterior::bind(plan, &bad_k).is_err(),
        "K = 4 must fail at bind time when K = 3 is inferred from Kc = 2 and Kc == K - 1"
    );

    // 1b. Conflicting shifted affine + static specialization (`Kc == K - 1`, `Kc == 2`, `K == 4`).
    refused(
        r"
data {
  int<lower=1> K;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] a;
  for (i in 2:K) a[i - 1] = i;
}
parameters { real theta; }
model {
  vector[Kc] v1 = transpose([1.0, 2.0]);
  vector[K] v2 = transpose([1.0, 2.0, 3.0, 4.0]);
  theta ~ normal(sum(a) + sum(v1) + sum(v2), 1);
}
",
    );

    // 1c. Shifted affine + static specialization violating lower bound (`int<lower=4> K`, `Kc == 2` => `K == 3 < 4`).
    let (c_bound, ..) = refused(
        r"
data {
  int<lower=4> K;
  int<lower=1> Kc;
}
transformed data {
  vector[Kc] a;
  for (i in 2:K) a[i - 1] = i;
}
parameters { real theta; }
model {
  vector[Kc] v1 = transpose([1.0, 2.0]);
  theta ~ normal(sum(a) + sum(v1), 1);
}
",
    );
    assert!(
        c_bound.contains("conflicting static specialization"),
        "expected lower-bound refusal for inferred K=3 < 4, got: {c_bound}"
    );

    // 2a. Valid partial-range indexing (`array[N + 1] real x; for (n in 1:N) x[n] = ...`)
    //     in unused `transformed data` must NOT trigger a false `N == N + 1` unification error.
    let partial_td = import(
        r"
data {
  int<lower=1> N;
  vector[N] y;
}
transformed data {
  array[N + 1] real x;
  for (n in 1:N) {
    x[n] = n;
  }
  x[N + 1] = 0;
}
parameters { real mu; }
model {
  mu ~ std_normal();
  y ~ normal(mu, 1);
}
",
    );
    assert!(
        !partial_td.num_source.contains("N_plus_1"),
        "unused partial-range transformed data should omit cleanly:\n{}",
        partial_td.num_source
    );

    // 2b. Non-square `matrix[N, M] A;` with diagonal `A[n, n]` inside unused `transformed data`
    //     must NOT falsely unify `N == M`!
    let nonsquare = import(
        r"
data {
  int<lower=1> N;
  int<lower=1> M;
  matrix[N, M] A;
  vector[N] y;
}
transformed data {
  vector[N] d;
  for (n in 1:N) {
    d[n] = A[n, n];
  }
}
parameters { vector[M] beta; }
model {
  beta ~ std_normal();
  y ~ normal(A * beta, 1.0);
}
",
    );
    assert!(
        nonsquare
            .warnings
            .iter()
            .all(|w| !w.contains("M == N") && !w.contains("N == M")),
        "A[n, n] on non-square matrix[N, M] must NOT unify N and M; warnings: {:?}",
        nonsquare.warnings
    );
    // Must bind cleanly with distinct `N = 2, M = 4`!
    let ns_bound = BoundData::new()
        .with_dim("N", 2)
        .with_dim("M", 4)
        .with_reals("A", vec![1.0, 0.0, 0.5, -0.5, 0.0, 1.0, -0.2, 0.3])
        .with_reals("y", vec![0.4, -0.2]);
    let ns_plan =
        compile_plan_for_data(&nonsquare.model, CompileOptions::default(), Some(&ns_bound))
            .expect("non-square compile_plan_for_data");
    let ns_post = ReducedPosterior::bind(ns_plan, &ns_bound).expect("non-square bind N=2, M=4");
    assert_eq!(ns_post.layout().total_dim, 4);

    // 3a. GQ-only static specialization (`D == 2` only appears in `generated quantities`).
    let gq_only = import(
        r"
data {
  int<lower=1> D;
}
parameters {
  real a;
  real b;
}
model {
  a ~ std_normal();
  b ~ std_normal();
}
generated quantities {
  vector[D] pair_out = transpose([a, b]);
}
",
    );
    assert!(
        gq_only.num_source.contains("D = 2") && gq_only.num_source.contains("emit pair_out"),
        "expected GQ-only D = 2 specialization and emit:\n{}",
        gq_only.num_source
    );

    // 3b. Conflicting static specialization between `model` (`D == 3`) and `generated quantities` (`D == 2`).
    let (c_gq, ..) = refused(
        r"
data {
  int<lower=1> D;
}
parameters {
  real a;
  real b;
  real c;
}
model {
  vector[D] v = transpose([a, b, c]);
  a ~ std_normal(); b ~ std_normal(); c ~ std_normal();
  target += sum(v);
}
generated quantities {
  vector[D] bad = transpose([a, b]);
}
",
    );
    assert!(
        c_gq.contains("conflicting static specialization"),
        "expected GQ conflict refusal, got: {c_gq}"
    );

    // 3c. Canonicalized `diagonal(M)` on `matrix[N_a, N_b]` after `N_a == N_b` unification.
    let diag_unified = import(
        r"
data {
  int<lower=1> N_a;
  int<lower=1> N_b;
  vector[N_a] xa;
  vector[N_b] xb;
  matrix[N_a, N_b] M;
}
parameters {
  real alpha;
}
model {
  vector[N_a] s = xa + xb;
  vector[N_b] d = diagonal(M);
  alpha ~ normal(sum(s) + sum(d), 1.0);
}
",
    );
    assert!(
        diag_unified
            .warnings
            .iter()
            .any(|w| w.contains("inferred data dimension constraint `N_b == N_a`")),
        "expected N_b == N_a warning, got: {:?}",
        diag_unified.warnings
    );
}

// ---------------------------------------------------------------------------
// Issue #419: General constant bounded/truncated prior normalizers and
// per-element parameter vector / nested array priors.
// ---------------------------------------------------------------------------

/// Issue #419 Part 1a: Two-sided bounded priors (`Ch04:b4.1` `uniform` + `log_diff_exp`,
/// strict sub-interval `uniform`, two-sided `normal`, `student_t`, `beta`, `gamma`, `lognormal`,
/// `weibull`, `lccdf`-form `log_diff_exp`, and data-bound `uniform`) with exact logp & AD-vs-FD parity.
#[test]
fn brms_419_two_sided_and_general_bounded_prior_normalizers_exact_parity() {
    use numenomics_core::special::{
        log_diff_exp, log_gamma_q, log_inc_beta, normal_lcdf, student_t_lcdf,
    };

    // 1. Verbatim `Ch04:b4.1` Howell1 model with `uniform_lpdf(sigma | 0, 50) - 1 * log_diff_exp(...)`.
    let b4_1 = r"
data {
  int<lower=1> N;
  vector[N] Y;
  int prior_only;
}
parameters {
  real Intercept;
  real<lower=0,upper=50> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(Intercept | 178, 20);
  lprior += uniform_lpdf(sigma | 0, 50)
    - 1 * log_diff_exp(uniform_lcdf(50 | 0, 50), uniform_lcdf(0 | 0, 50));
}
model {
  if (!prior_only) {
    target += normal_lpdf(Y | Intercept, sigma);
  }
  target += lprior;
}
";
    let imp_b41 = import(b4_1);
    let y = vec![151.765, 139.7, 136.525, 156.845];
    for prior_only in [0_i64, 1_i64] {
        let bound = BoundData::new()
            .with_dim("N", y.len())
            .with_reals("Y", y.clone())
            .with_ints("prior_only", vec![prior_only]);
        let plan = compile_plan(&imp_b41.model, CompileOptions::default()).unwrap();
        let post = ReducedPosterior::bind(plan, &bound).unwrap();
        let mut imap = std::collections::BTreeMap::new();
        for v in &post.layout().vars {
            imap.insert(v.name.as_str(), v.offset);
        }
        let mut q = vec![0.0; 2];
        q[imap["Intercept"]] = 154.6;
        // interval(0, 50): sigma = 50 * sigmoid(u), log|J| = ln(50) + ln(s) + ln(1 - s)
        q[imap["sigma"]] = -1.2;
        verify_compiled_exact_and_fd(
            &imp_b41,
            &bound,
            &q,
            |qv| {
                let mu = qv[imap["Intercept"]];
                let u = qv[imap["sigma"]];
                let s = 1.0 / (1.0 + (-u).exp());
                let sigma = 50.0 * s;
                let log_jac = 50.0_f64.ln() + s.ln() + (1.0 - s).ln();
                let mut lp = normal_lpdf(mu, 178.0, 20.0) - 50.0_f64.ln() + log_jac;
                if prior_only == 0 {
                    for &yi in &y {
                        lp += normal_lpdf(yi, mu, sigma);
                    }
                }
                lp
            },
            1e-12,
        );
    }

    // 2. General constant normalizers across families (strict sub-interval uniform, Ch12:b12.1
    //    non-zero lower bound exponential, Ch16:b16.5a non-zero-mean truncated normal,
    //    two-sided normal, upper-only normal, student_t, gamma, beta, lognormal, weibull,
    //    and parameter-dependent two-sided normal -> `| trunc(0, 10)`).
    let general_stan = r"
parameters {
  real<lower=10, upper=40> u_sub;
  real<lower=2> phi_exp;
  real<lower=0> x_norm_nz;
  real<lower=0, upper=10> x_norm_2s;
  real<upper=0> x_norm_ub;
  real<lower=0, upper=5> x_t_2s;
  real<lower=1.5> x_gamma;
  real<lower=0.2, upper=0.8> x_beta;
  real<lower=0.5> x_lnorm;
  real<lower=0.5> x_weib;
  real mu_p;
  real<lower=0> s_p;
  real<lower=0, upper=10> x_norm_dyn;
}
transformed parameters {
  real lprior = 0;
  lprior += uniform_lpdf(u_sub | 0, 50)
    - 1 * log_diff_exp(uniform_lcdf(40 | 0, 50), uniform_lcdf(10 | 0, 50));
  lprior += exponential_lpdf(phi_exp | 1) - 1 * exponential_lccdf(2 | 1);
  lprior += normal_lpdf(x_norm_nz | 1, 0.5) - 1 * normal_lccdf(0 | 1, 0.5);
  lprior += normal_lpdf(x_norm_2s | 1, 0.5)
    - 1 * log_diff_exp(normal_lcdf(10 | 1, 0.5), normal_lcdf(0 | 1, 0.5));
  lprior += normal_lpdf(x_norm_ub | 1, 0.5) - 1 * normal_lcdf(0 | 1, 0.5);
  lprior += student_t_lpdf(x_t_2s | 3, 1, 2.5)
    - 1 * log_diff_exp(student_t_lcdf(5 | 3, 1, 2.5), student_t_lcdf(0 | 3, 1, 2.5));
  lprior += gamma_lpdf(x_gamma | 2, 1) - 1 * gamma_lccdf(1.5 | 2, 1);
  lprior += beta_lpdf(x_beta | 2, 3)
    - 1 * log_diff_exp(beta_lcdf(0.8 | 2, 3), beta_lcdf(0.2 | 2, 3));
  lprior += lognormal_lpdf(x_lnorm | 0, 1) - 1 * lognormal_lccdf(0.5 | 0, 1);
  lprior += weibull_lpdf(x_weib | 2, 1) - 1 * weibull_lccdf(0.5 | 2, 1);
  lprior += normal_lpdf(mu_p | 2, 1);
  lprior += exponential_lpdf(s_p | 1);
  lprior += normal_lpdf(x_norm_dyn | mu_p, s_p)
    - 1 * log_diff_exp(normal_lcdf(10 | mu_p, s_p), normal_lcdf(0 | mu_p, s_p));
}
model {
  target += lprior;
}
";
    let imp_gen = import(general_stan);
    assert!(
        imp_gen.num_source.contains("exponential(1) | trunc(2, _)"),
        "expected exponential trunc(2, _):\n{}",
        imp_gen.num_source
    );
    assert!(
        imp_gen.num_source.contains("normal(1, 0.5) | trunc(0, _)"),
        "expected normal trunc(0, _):\n{}",
        imp_gen.num_source
    );
    assert!(
        imp_gen.num_source.contains("normal(1, 0.5) | trunc(0, 10)"),
        "expected normal trunc(0, 10):\n{}",
        imp_gen.num_source
    );
    assert!(
        imp_gen.num_source.contains("normal(1, 0.5) | trunc(_, 0)"),
        "expected normal trunc(_, 0):\n{}",
        imp_gen.num_source
    );
    assert!(
        imp_gen
            .num_source
            .contains("normal(mu_p, s_p) | trunc(0, 10)"),
        "expected dynamic normal trunc(0, 10):\n{}",
        imp_gen.num_source
    );

    let bound_empty = BoundData::new();
    let plan = compile_plan(&imp_gen.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_empty).unwrap();
    let mut imap = std::collections::BTreeMap::new();
    for v in &post.layout().vars {
        imap.insert(v.name.as_str(), v.offset);
    }
    let mut q = vec![0.0; post.layout().total_dim];
    q[imap["u_sub"]] = 0.3;
    q[imap["phi_exp"]] = 0.4;
    q[imap["x_norm_nz"]] = 0.2;
    q[imap["x_norm_2s"]] = -0.5;
    q[imap["x_norm_ub"]] = -0.3;
    q[imap["x_t_2s"]] = 0.1;
    q[imap["x_gamma"]] = 0.6;
    q[imap["x_beta"]] = -0.2;
    q[imap["x_lnorm"]] = 0.3;
    q[imap["x_weib"]] = 0.2;
    q[imap["mu_p"]] = 2.5;
    q[imap["s_p"]] = 0.3;
    q[imap["x_norm_dyn"]] = -0.4;

    let sigmoid = |u: f64| 1.0 / (1.0 + (-u).exp());
    let interval = |u: f64, lo: f64, hi: f64| -> (f64, f64) {
        let s = sigmoid(u);
        let span = hi - lo;
        (lo + span * s, span.ln() + s.ln() + (1.0 - s).ln())
    };
    let lower = |u: f64, lo: f64| -> (f64, f64) { (lo + u.exp(), u) };
    let upper = |u: f64, hi: f64| -> (f64, f64) { (hi - u.exp(), u) };

    verify_compiled_exact_and_fd(
        &imp_gen,
        &bound_empty,
        &q,
        |qv| {
            let (_, j_usub) = interval(qv[imap["u_sub"]], 10.0, 40.0);
            let (phi, j_phi) = lower(qv[imap["phi_exp"]], 2.0);
            let (x_nz, j_xnz) = lower(qv[imap["x_norm_nz"]], 0.0);
            let (x_2s, j_x2s) = interval(qv[imap["x_norm_2s"]], 0.0, 10.0);
            let (x_ub, j_xub) = upper(qv[imap["x_norm_ub"]], 0.0);
            let (x_t, j_xt) = interval(qv[imap["x_t_2s"]], 0.0, 5.0);
            let (x_g, j_xg) = lower(qv[imap["x_gamma"]], 1.5);
            let (x_b, j_xb) = interval(qv[imap["x_beta"]], 0.2, 0.8);
            let (x_ln, j_xln) = lower(qv[imap["x_lnorm"]], 0.5);
            let (x_w, j_xw) = lower(qv[imap["x_weib"]], 0.5);
            let mu_p = qv[imap["mu_p"]];
            let (s_p, j_sp) = lower(qv[imap["s_p"]], 0.0);
            let (x_dyn, j_xdyn) = interval(qv[imap["x_norm_dyn"]], 0.0, 10.0);

            let mut lp = 0.0;
            // u_sub: uniform(0, 50) - log(30/50) = -ln(30)
            lp += -50.0_f64.ln() - (30.0_f64 / 50.0).ln() + j_usub;
            // phi_exp: exponential(1) - (-2) = -phi + 2
            lp += -phi + 2.0 + j_phi;
            // x_norm_nz
            lp += normal_lpdf(x_nz, 1.0, 0.5) - normal_lccdf((0.0 - 1.0) / 0.5) + j_xnz;
            // x_norm_2s
            let norm_2s = log_diff_exp(
                normal_lcdf((10.0 - 1.0) / 0.5),
                normal_lcdf((0.0 - 1.0) / 0.5),
            );
            lp += normal_lpdf(x_2s, 1.0, 0.5) - norm_2s + j_x2s;
            // x_norm_ub
            lp += normal_lpdf(x_ub, 1.0, 0.5) - normal_lcdf((0.0 - 1.0) / 0.5) + j_xub;
            // x_t_2s
            let t_2s = log_diff_exp(
                student_t_lcdf(5.0, 3.0, 1.0, 2.5),
                student_t_lcdf(0.0, 3.0, 1.0, 2.5),
            );
            lp += student_t_lpdf(x_t, 3.0, 1.0, 2.5) - t_2s + j_xt;
            // x_gamma: gamma(2, 1) -> ln(x) - x - log_gamma_q(2, 1.5)
            lp += x_g.ln() - x_g - log_gamma_q(2.0, 1.5) + j_xg;
            // x_beta: beta(2, 3) -> lgamma(5) - lgamma(2) - lgamma(3) + ln(x) + 2*ln(1-x)
            let beta_2s = log_diff_exp(log_inc_beta(2.0, 3.0, 0.8), log_inc_beta(2.0, 3.0, 0.2));
            lp += (lgamma(5.0) - lgamma(2.0) - lgamma(3.0) + x_b.ln() + 2.0 * (1.0 - x_b).ln())
                - beta_2s
                + j_xb;
            // x_lnorm: lognormal(0, 1) - normal_lccdf(ln(0.5))
            lp += (-0.5 * (2.0 * PI).ln() - x_ln.ln() - 0.5 * x_ln.ln().powi(2))
                - normal_lccdf(0.5_f64.ln())
                + j_xln;
            // x_weib: weibull(2, 1) -> ln(2) + ln(x) - x^2 - (-0.5^2)
            lp += 2.0_f64.ln() + x_w.ln() - x_w * x_w + 0.25 + j_xw;
            // mu_p, s_p
            lp += normal_lpdf(mu_p, 2.0, 1.0);
            lp += -s_p + j_sp;
            // x_norm_dyn: normal(mu_p, s_p) | trunc(0, 10)
            let dyn_norm = log_diff_exp(
                normal_lcdf((10.0 - mu_p) / s_p),
                normal_lcdf((0.0 - mu_p) / s_p),
            );
            lp += normal_lpdf(x_dyn, mu_p, s_p) - dyn_norm + j_xdyn;
            lp
        },
        1e-12,
    );

    // 3. Data-bound uniform normalizer (`ub` is data, strictly parameter-free).
    let data_bound_stan = r"
data {
  real<lower=0> ub;
}
parameters {
  real<lower=0, upper=ub> sigma;
}
transformed parameters {
  real lprior = 0;
  lprior += uniform_lpdf(sigma | 0, ub)
    - 1 * log_diff_exp(uniform_lcdf(ub | 0, ub), uniform_lcdf(0 | 0, ub));
}
model {
  target += lprior;
}
";
    let imp_db = import(data_bound_stan);
    let bound_db = BoundData::new().with_reals("ub", vec![25.0]);
    verify_compiled_exact_and_fd(
        &imp_db,
        &bound_db,
        &[0.4],
        |qv| {
            let (_, log_jac) = interval(qv[0], 0.0, 25.0);
            -25.0_f64.ln() + log_jac
        },
        1e-12,
    );
}

/// Issue #419 Part 1b (Soundness fail-closed negative tests):
/// Any normalizer term whose arguments depend on a parameter or transformed parameter MUST NEVER
/// be silently dropped; invalid constant domains MUST also fail closed.
#[test]
fn brms_419_parameter_dependent_and_invalid_normalizers_fail_closed() {
    // 1. Standalone parameter-dependent `normal_lccdf(0 | mu, sigma)` MUST be refused.
    refused(
        r"
parameters { real mu; real<lower=0> sigma; }
model {
  mu ~ normal(0, 1);
  sigma ~ exponential(1);
  target += - 1 * normal_lccdf(0 | mu, sigma);
}
",
    );

    // 2. Mismatched prior + parameter-dependent `normal_lccdf(0 | mu, sigma)` MUST be refused.
    refused(
        r"
parameters { real mu; real<lower=0> sigma; real<lower=0> x; }
model {
  mu ~ normal(0, 1);
  sigma ~ exponential(1);
  target += normal_lpdf(x | 0, 1) - 1 * normal_lccdf(0 | mu, sigma);
}
",
    );

    // 3. Parameter-dependent `log_diff_exp(normal_lcdf(...), normal_lcdf(...))` on unconstrained `x`
    //    cannot soundly lower to `| trunc(0, 10)` and MUST NOT be dropped.
    refused(
        r"
parameters { real mu; real<lower=0> sigma; real x; }
model {
  mu ~ normal(0, 1);
  sigma ~ exponential(1);
  target += normal_lpdf(x | mu, sigma)
    - 1 * log_diff_exp(normal_lcdf(10 | mu, sigma), normal_lcdf(0 | mu, sigma));
}
",
    );

    // 4. Parameter-dependent `uniform_lcdf` inside `log_diff_exp` MUST be refused.
    refused(
        r"
parameters { real<lower=1> ub; real<lower=0, upper=ub> sigma; }
model {
  ub ~ exponential(1);
  target += uniform_lpdf(sigma | 0, ub)
    - 1 * log_diff_exp(uniform_lcdf(ub | 0, ub), uniform_lcdf(0 | 0, ub));
}
",
    );

    // 5. Parameter-dependent non-zero location `student_t_lcdf` in `log_diff_exp` MUST be refused.
    refused(
        r"
parameters { real mu; real<lower=0, upper=5> x; }
model {
  mu ~ normal(0, 1);
  target += student_t_lpdf(x | 3, mu, 2.5)
    - 1 * log_diff_exp(student_t_lcdf(5 | 3, mu, 2.5), student_t_lcdf(0 | 3, mu, 2.5));
}
",
    );

    // 6. Transformed-parameter-dependent `normal_lccdf` MUST NOT be dropped.
    refused(
        r"
parameters { real a; }
transformed parameters { real mu = 2 * a; }
model {
  a ~ normal(0, 1);
  target += - 1 * normal_lccdf(0 | mu, 1);
}
",
    );

    // 7. Invalid constant normalizer domains MUST fail closed.
    refused(
        r"
parameters { real<lower=0, upper=50> sigma; }
model {
  target += uniform_lpdf(sigma | 0, 50)
    - 1 * log_diff_exp(uniform_lcdf(0 | 0, 50), uniform_lcdf(50 | 0, 50));
}
",
    );
    refused(
        r"
parameters { real<lower=0> phi; }
model {
  target += exponential_lpdf(phi | 1) - 1 * exponential_lccdf(-1 | 1);
}
",
    );
    refused(
        r"
parameters { real<lower=0> x; }
model {
  target += normal_lpdf(x | 0, 1) - 1 * normal_lccdf(0 | 1, -2);
}
",
    );
}

/// Issue #419 Part 2a: Per-element heterogeneous priors on parameter vectors (`Ch04:b4.5`
/// `lprior += lognormal_lpdf(b[1] | 0, 1); lprior += normal_lpdf(b[2] | 0, 1);`, partial
/// coverage, shared vector prior + element prior, `~` syntax) and nested parameter arrays
/// (`Ch14:b14.8` `lscale_a_1[1][1]`) with exact logp, out-of-support `-inf`, and AD-vs-FD parity.
#[test]
fn brms_419_per_element_vector_and_nested_array_priors_exact_parity() {
    // 1. Realistic `Ch04:b4.5` polynomial regression with `Xc` centering + heterogeneous
    //    `lognormal_lpdf(b[1] | 0, 1)` and `normal_lpdf(b[2] | 0, 1)` on unconstrained `vector[Kc] b`.
    let b4_5 = r"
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
  lprior += lognormal_lpdf(b[1] | 0, 1);
  lprior += normal_lpdf(b[2] | 0, 1);
  lprior += normal_lpdf(Intercept | 178, 20);
  lprior += exponential_lpdf(sigma | 1);
}
model {
  if (!prior_only) {
    target += normal_lpdf(Y | Intercept + Xc * b, sigma);
  }
  target += lprior;
}
";
    let imp_b45 = import(b4_5);
    let y = vec![151.0, 162.5, 145.0, 170.2];
    let x = vec![
        1.0, -0.5, 0.25, //
        1.0, 0.8, 0.64, //
        1.0, -1.1, 1.21, //
        1.0, 0.9, 0.81,
    ];
    let m1 = (0..4).map(|n| x[n * 3 + 1]).sum::<f64>() / 4.0;
    let m2 = (0..4).map(|n| x[n * 3 + 2]).sum::<f64>() / 4.0;
    let xc: Vec<[f64; 2]> = (0..4)
        .map(|n| [x[n * 3 + 1] - m1, x[n * 3 + 2] - m2])
        .collect();

    let bound_b45 = BoundData::new()
        .with_dim("N", 4)
        .with_dim("K", 3)
        .with_dim("Kc", 2)
        .with_reals("Y", y.clone())
        .with_reals("X", x)
        .with_ints("prior_only", vec![0]);
    let plan = compile_plan(&imp_b45.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound_b45).unwrap();
    let layout = post.layout().clone();
    let mut imap = std::collections::BTreeMap::new();
    for v in &layout.vars {
        imap.insert(v.name.as_str(), (v.offset, v.len));
    }
    let mut q = vec![0.0; layout.total_dim];
    q[imap["b"].0] = 1.35; // b[1] > 0 (in lognormal support)
    q[imap["b"].0 + 1] = -0.65; // b[2] < 0 (valid for normal)
    q[imap["Intercept"].0] = 156.0;
    q[imap["sigma"].0] = 2.1_f64.ln();

    verify_compiled_exact_and_fd(
        &imp_b45,
        &bound_b45,
        &q,
        |qv| {
            let b0 = qv[imap["b"].0];
            let b1 = qv[imap["b"].0 + 1];
            let intercept = qv[imap["Intercept"].0];
            let lsigma = qv[imap["sigma"].0];
            let sigma = lsigma.exp();
            let lognormal_b0 = -0.5 * (2.0 * PI).ln() - b0.ln() - 0.5 * b0.ln().powi(2);
            let mut lp =
                lognormal_b0 + normal_lpdf(b1, 0.0, 1.0) + normal_lpdf(intercept, 178.0, 20.0)
                    - sigma
                    + lsigma;
            for i in 0..4 {
                let mu = intercept + xc[i][0] * b0 + xc[i][1] * b1;
                lp += normal_lpdf(y[i], mu, sigma);
            }
            lp
        },
        1e-12,
    );

    // Exact Stan semantics when unconstrained `b[1] <= 0`: lognormal_lpdf returns `-inf` (`OutsideSupport`)!
    let mut scratch = ReducedScratch::default();
    for bad_b0 in [0.0_f64, -0.5_f64] {
        let mut q_bad = q.clone();
        q_bad[imap["b"].0] = bad_b0;
        let out = post.eval_value(&q_bad, &mut scratch);
        assert!(
            matches!(out, Outcome::OutsideSupport),
            "expected OutsideSupport for b[1]={bad_b0}, got {out:?}\n{}",
            imp_b45.num_source
        );
    }

    // 2. Nested array-of-vector priors (`lscale_a_1[1][1]`, `lscale_uncon[1][1]`), sampling `~`
    //    syntax, partial coverage (implicit flat on unmentioned elements), shared vector prior +
    //    per-element prior (zero double-counting), and truncated per-element prior.
    let nested_stan = r"
parameters {
  array[1] vector<lower=0>[1] lscale_a_1;
  array[2] vector[2] lscale_mix;
  vector[3] b_partial;
  vector[2] b_shared;
  vector<lower=0>[2] b_pos;
}
transformed parameters {
  real lprior = 0;
  lprior += inv_gamma_lpdf(lscale_a_1[1][1] | 1.494197, 0.056607);
  lprior += lognormal_lpdf(lscale_mix[1][1] | 0, 1);
  lprior += normal_lpdf(lscale_mix[2][2] | 0, 2);
  lprior += student_t_lpdf(b_pos[1] | 3, 0, 2.5) - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  lprior += exponential_lpdf(b_pos[2] | 1);
}
model {
  b_partial[1] ~ lognormal(0, 1);
  b_partial[2] ~ normal(0, 1);
  b_shared ~ normal(0, 5);
  b_shared[1] ~ normal(1, 0.5);
  target += lprior;
}
";
    let imp_nested = import(nested_stan);
    let bound_empty = BoundData::new();
    let plan_n = compile_plan(&imp_nested.model, CompileOptions::default()).unwrap();
    let post_n = ReducedPosterior::bind(plan_n, &bound_empty).unwrap();
    let layout_n = post_n.layout().clone();
    let mut nmap = std::collections::BTreeMap::new();
    for v in &layout_n.vars {
        nmap.insert(v.name.as_str(), (v.offset, v.len));
    }
    let mut qn = vec![0.0; layout_n.total_dim];
    qn[nmap["lscale_a_1"].0] = 0.8_f64.ln();
    qn[nmap["lscale_mix"].0] = 1.2; // [0, 0] > 0
    qn[nmap["lscale_mix"].0 + 1] = -0.3; // [0, 1] flat
    qn[nmap["lscale_mix"].0 + 2] = 0.4; // [1, 0] flat
    qn[nmap["lscale_mix"].0 + 3] = -0.7; // [1, 1] normal(0, 2)
    qn[nmap["b_partial"].0] = 0.9; // [0] > 0 lognormal
    qn[nmap["b_partial"].0 + 1] = -0.4; // [1] normal
    qn[nmap["b_partial"].0 + 2] = 3.2; // [2] flat
    qn[nmap["b_shared"].0] = 0.6;
    qn[nmap["b_shared"].0 + 1] = -1.1;
    qn[nmap["b_pos"].0] = 1.4_f64.ln();
    qn[nmap["b_pos"].0 + 1] = 0.7_f64.ln();

    verify_compiled_exact_and_fd(
        &imp_nested,
        &bound_empty,
        &qn,
        |qv| {
            let ls_a_u = qv[nmap["lscale_a_1"].0];
            let ls_a = ls_a_u.exp();
            let a = 1.494_197_f64;
            let b = 0.056_607_f64;
            let inv_gam = a * b.ln() - lgamma(a) - (a + 1.0) * ls_a.ln() - b / ls_a + ls_a_u;

            let m00 = qv[nmap["lscale_mix"].0];
            let m11 = qv[nmap["lscale_mix"].0 + 3];
            let mix_lp = (-0.5 * (2.0 * PI).ln() - m00.ln() - 0.5 * m00.ln().powi(2))
                + normal_lpdf(m11, 0.0, 2.0);

            let bp0 = qv[nmap["b_partial"].0];
            let bp1 = qv[nmap["b_partial"].0 + 1];
            let partial_lp = (-0.5 * (2.0 * PI).ln() - bp0.ln() - 0.5 * bp0.ln().powi(2))
                + normal_lpdf(bp1, 0.0, 1.0);

            let bs0 = qv[nmap["b_shared"].0];
            let bs1 = qv[nmap["b_shared"].0 + 1];
            let shared_lp = normal_lpdf(bs0, 0.0, 5.0)
                + normal_lpdf(bs1, 0.0, 5.0)
                + normal_lpdf(bs0, 1.0, 0.5);

            let bpos0_u = qv[nmap["b_pos"].0];
            let bpos1_u = qv[nmap["b_pos"].0 + 1];
            let bpos_lp = student_t_lpdf(bpos0_u.exp(), 3.0, 0.0, 2.5)
                + LN_2
                + bpos0_u
                + (-bpos1_u.exp() + bpos1_u);

            inv_gam + mix_lp + partial_lp + shared_lp + bpos_lp
        },
        1e-12,
    );
}

/// Issue #419 Part 2b (Soundness fail-closed negative tests):
/// Out-of-bounds static indices (`b[0]`, `b[3]` on `vector[2] b`, nested OOB on `array[1] vector[2]`)
/// and sampling on a genuine unconstrained `transformed parameter` MUST still fail cleanly.
#[test]
fn brms_419_per_element_oob_and_transformed_param_fail_closed() {
    // 1. Out-of-bounds static index `b[0]` on `vector[2] b`.
    let (c0, _, _) = refused(
        r"
parameters { vector[2] b; }
model {
  target += normal_lpdf(b[0] | 0, 1);
}
",
    );
    assert!(c0.contains("out-of-bounds"), "unexpected refusal: {c0}");

    // 2. Out-of-bounds static index `b[3]` on `vector[2] b`.
    let (c3, _, _) = refused(
        r"
parameters { vector[2] b; }
model {
  target += normal_lpdf(b[3] | 0, 1);
}
",
    );
    assert!(c3.contains("out-of-bounds"), "unexpected refusal: {c3}");

    // 3. Out-of-bounds nested static indices on `array[1] vector[2] lscale`.
    let (cn1, _, _) = refused(
        r"
parameters { array[1] vector<lower=0>[2] lscale; }
model {
  target += exponential_lpdf(lscale[2][1] | 1);
}
",
    );
    assert!(cn1.contains("out-of-bounds"), "unexpected refusal: {cn1}");
    let (cn2, _, _) = refused(
        r"
parameters { array[1] vector<lower=0>[2] lscale; }
model {
  target += exponential_lpdf(lscale[1][3] | 1);
}
",
    );
    assert!(cn2.contains("out-of-bounds"), "unexpected refusal: {cn2}");

    // 4. Genuine transformed parameter (not a parameter index) with restricted-support or
    //    truncated sampling statement MUST still fail cleanly.
    let (ctp1, _, _) = refused(
        r"
parameters { real a; }
transformed parameters { real tp = 2 * a; }
model {
  a ~ normal(0, 1);
  tp ~ lognormal(0, 1);
}
",
    );
    assert!(
        ctp1.contains("transformed parameter"),
        "unexpected refusal: {ctp1}"
    );
    let (ctp2, _, _) = refused(
        r"
parameters { real a; }
transformed parameters { real tp = 2 * a; }
model {
  a ~ normal(0, 1);
  tp ~ normal(0, 1) T[0, ];
}
",
    );
    assert!(
        ctp2.contains("transformed parameter"),
        "unexpected refusal: {ctp2}"
    );
}

/// Issue #419 R1 Finding 1 [P1]: Zero-symmetric `ln(2)` reconciliation with `fold_half` MUST
/// match exact Stan log-density (`<= 1e-12`, zero double-counting or dropped `ln(2)`) across:
/// (a) split statements (forward, reverse, and across `lprior` + `model`),
/// (b) weighted priors (same statement and split),
/// (c) mixed integer/real literals (`1.0` vs `1`),
/// (d) duplicate normalizers on the same prior.
#[test]
fn brms_419_r1_zero_sym_ln2_reconciliation_exact_parity() {
    let stan = r"
parameters {
  real<lower=0> s_split_fwd;
  real<lower=0> s_split_rev;
  real<lower=0> s_split_lprior;
  real<lower=0> s_weighted;
  real<lower=0> s_weighted_split;
  real<lower=0> s_mixed_lit;
  real<lower=0> s_dup;
}
transformed parameters {
  real lprior = 0;
  lprior += student_t_lpdf(s_split_lprior | 3, 0, 2.5);
}
model {
  // (a1) Split forward: prior then normalizer
  target += normal_lpdf(s_split_fwd | 0, 1);
  target += - 1 * normal_lccdf(0 | 0, 1);

  // (a2) Split reverse: normalizer then prior
  target += - 1 * cauchy_lccdf(0 | 0, 2);
  target += cauchy_lpdf(s_split_rev | 0, 2);

  // (a3) Split across lprior and model
  target += lprior;
  target += - 1 * student_t_lccdf(0 | 3, 0, 2.5);

  // (b1) Weighted prior in same statement
  target += 2.5 * normal_lpdf(s_weighted | 0, 1.5) - 1 * normal_lccdf(0 | 0, 1.5);

  // (b2) Weighted prior split across statements
  target += 2.5 * cauchy_lpdf(s_weighted_split | 0, 1.5);
  target += - 1 * cauchy_lccdf(0 | 0, 1.5);

  // (c) Mixed integer/real literal (`1.0` vs `1`)
  target += normal_lpdf(s_mixed_lit | 0, 1.0) - 1 * normal_lccdf(0 | 0, 1);

  // (d) Duplicate normalizers on the same prior (`+2 * ln(2)`)
  target += normal_lpdf(s_dup | 0, 3) - 1 * normal_lccdf(0 | 0, 3) - 1 * normal_lccdf(0 | 0, 3);
}
";
    let imported = import(stan);
    let bound = BoundData::new();
    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound).unwrap();
    let mut imap = std::collections::BTreeMap::new();
    for v in &post.layout().vars {
        imap.insert(v.name.as_str(), v.offset);
    }
    let mut q = vec![0.0; post.layout().total_dim];
    q[imap["s_split_fwd"]] = 0.7_f64.ln();
    q[imap["s_split_rev"]] = 1.3_f64.ln();
    q[imap["s_split_lprior"]] = 1.8_f64.ln();
    q[imap["s_weighted"]] = 0.9_f64.ln();
    q[imap["s_weighted_split"]] = 1.1_f64.ln();
    q[imap["s_mixed_lit"]] = 0.6_f64.ln();
    q[imap["s_dup"]] = 1.4_f64.ln();

    verify_compiled_exact_and_fd(
        &imported,
        &bound,
        &q,
        |qv| {
            let u_fwd = qv[imap["s_split_fwd"]];
            let u_rev = qv[imap["s_split_rev"]];
            let u_lp = qv[imap["s_split_lprior"]];
            let u_w = qv[imap["s_weighted"]];
            let u_ws = qv[imap["s_weighted_split"]];
            let u_ml = qv[imap["s_mixed_lit"]];
            let u_dup = qv[imap["s_dup"]];

            let mut lp = 0.0;
            lp += normal_lpdf(u_fwd.exp(), 0.0, 1.0) + LN_2 + u_fwd;
            lp += cauchy_lpdf(u_rev.exp(), 0.0, 2.0) + LN_2 + u_rev;
            lp += student_t_lpdf(u_lp.exp(), 3.0, 0.0, 2.5) + LN_2 + u_lp;
            lp += 2.5 * normal_lpdf(u_w.exp(), 0.0, 1.5) + LN_2 + u_w;
            lp += 2.5 * cauchy_lpdf(u_ws.exp(), 0.0, 1.5) + LN_2 + u_ws;
            lp += normal_lpdf(u_ml.exp(), 0.0, 1.0) + LN_2 + u_ml;
            lp += normal_lpdf(u_dup.exp(), 0.0, 3.0) + 2.0 * LN_2 + u_dup;
            lp
        },
        1e-12,
    );
}

/// Issue #419 R1 Findings 2, 3, 4 [P2]:
/// - Case A invalid constant hyperparameters (`scale <= 0`, `nu <= 0`) fail closed.
/// - Static OOB inside `Need::Always` parameter-dependent conditionals fails closed.
/// - Per-element `beta` / `beta_proportion` priors emit nested direct-comparison `select`s
///   (ModelGraph-compatible, no `&&` inside `select`) with exact logp, AD-vs-FD, and `-inf` OOS.
#[test]
fn brms_419_r1_p2_const_domain_oob_always_and_nested_beta_select() {
    // 1. Finding 2: Case A invalid constant hyperparameters MUST fail closed.
    for bad in [
        "parameters { real<lower=0> x; } model { target += normal_lpdf(x | 0, 1) - 1 * normal_lccdf(0 | 0, 0); }",
        "parameters { real<lower=0> x; } model { target += normal_lpdf(x | 0, 1) - 1 * normal_lccdf(0 | 0, -2); }",
        "parameters { real<lower=0> x; } model { target += cauchy_lpdf(x | 0, 1) - 1 * cauchy_lccdf(0 | 0, -1); }",
        "parameters { real<lower=0> x; } model { target += student_t_lpdf(x | 3, 0, 2) - 1 * student_t_lccdf(0 | -1, 0, 2); }",
        "parameters { real<lower=0> s; } model { s ~ exponential(1); target += - 1 * student_t_lccdf(0 | -1, 0, s); }",
    ] {
        refused(bad);
    }

    // 2. Finding 3: Static OOB inside `Need::Always` parameter-dependent ternary MUST fail closed.
    for bad_oob in [
        "parameters { real x; vector[2] b; } model { x ~ std_normal(); b ~ std_normal(); target += (x > 0 ? b[3] : 0); }",
        "parameters { real x; vector[2] b; } model { x ~ std_normal(); b ~ std_normal(); target += (x > 0 ? b[0] : 0); }",
    ] {
        let (c, _, _) = refused(bad_oob);
        assert!(c.contains("out-of-bounds"), "unexpected refusal: {c}");
    }

    // 3. Finding 4: Per-element `beta` and `beta_proportion` priors on unconstrained `vector[2] b`
    //    must emit nested direct-comparison `select`s (no `&&`) and achieve exact logp & AD-vs-FD.
    let beta_stan = r"
parameters {
  vector[2] b;
}
transformed parameters {
  real lprior = 0;
  lprior += beta_lpdf(b[1] | 2, 3);
  lprior += beta_proportion_lpdf(b[2] | 0.4, 5);
}
model {
  target += lprior;
}
";
    let imp_beta = import(beta_stan);
    assert!(
        !imp_beta.num_source.contains("&&"),
        "expected nested direct-comparison selects without `&&`:\n{}",
        imp_beta.num_source
    );
    let bound = BoundData::new();
    let plan = compile_plan(&imp_beta.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound).unwrap();
    let q = vec![0.35, 0.62];
    verify_compiled_exact_and_fd(
        &imp_beta,
        &bound,
        &q,
        |qv| {
            let x0 = qv[0];
            let x1 = qv[1];
            let lp_beta = lgamma(5.0) - lgamma(2.0) - lgamma(3.0) + x0.ln() + 2.0 * (1.0 - x0).ln();
            let a = 0.4 * 5.0; // 2.0
            let b = 0.6 * 5.0; // 3.0
            let lp_bp = lgamma(5.0) - lgamma(a) - lgamma(b)
                + (a - 1.0) * x1.ln()
                + (b - 1.0) * (1.0 - x1).ln();
            lp_beta + lp_bp
        },
        1e-12,
    );
    let mut scratch = ReducedScratch::default();
    for bad_q in [[-0.1, 0.5], [1.0, 0.5], [0.5, 0.0], [0.5, 1.2]] {
        let out = post.eval_value(&bad_q, &mut scratch);
        assert!(
            matches!(out, Outcome::OutsideSupport),
            "expected OutsideSupport for {bad_q:?}, got {out:?}\n{}",
            imp_beta.num_source
        );
    }
}

/// Issue #419 R2 [P1]: Reverse cross-`lprior`/`model` order and loop-split (forward, reverse,
/// mismatched `k`, and in-loop split) zero-symmetric `ln(2)` reconciliation MUST match exact
/// Stan log-density (`<= 1e-12`) and AD-vs-FD gradients without double-counting `ln(2)`.
#[test]
fn brms_419_r2_reverse_lprior_and_loop_split_ln2_exact_parity() {
    let stan = r"
data {
  int<lower=1> N;
}
parameters {
  real<lower=0> s_rev_lp;
  real<lower=0> s_rev_norm_in_lp;
  real<lower=0> s_rev_w_lp;
  vector<lower=0>[N] sig_loop_fwd;
  vector<lower=0>[N] sig_loop_rev;
  vector<lower=0>[N] sig_loop_k1;
  vector<lower=0>[N] sig_in_loop_fwd;
  vector<lower=0>[N] sig_in_loop_rev;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(s_rev_lp | 0, 1);
  lprior += - 1 * cauchy_lccdf(0 | 0, 2);
  lprior += 2.5 * student_t_lpdf(s_rev_w_lp | 3, 0, 2.5);
}
model {
  // (a1) Reverse cross-lprior/model: normalizer in model BEFORE `target += lprior`
  target += - 1 * normal_lccdf(0 | 0, 1);
  // (a2) Symmetric reverse: prior in model BEFORE `target += lprior` (norm in lprior)
  target += cauchy_lpdf(s_rev_norm_in_lp | 0, 2);
  // (a3) Weighted reverse cross-lprior/model
  target += - 1 * student_t_lccdf(0 | 3, 0, 2.5);
  target += lprior;

  // (b1) Loop-split forward: loop prior then outer `-N * lccdf`
  for (i in 1:N) {
    sig_loop_fwd[i] ~ normal(0, 1);
  }
  target += - N * normal_lccdf(0 | 0, 1);

  // (b2) Loop-split reverse: outer `-N * lccdf` then loop prior
  target += - N * cauchy_lccdf(0 | 0, 2);
  for (i in 1:N) {
    sig_loop_rev[i] ~ cauchy(0, 2);
  }

  // (b3) Loop-split forward with mismatched `k = 1` vs `N`
  for (i in 1:N) {
    sig_loop_k1[i] ~ normal(0, 1.5);
  }
  target += - 1 * normal_lccdf(0 | 0, 1.5);

  // (b4) In-loop split forward & reverse
  for (i in 1:N) {
    sig_in_loop_fwd[i] ~ normal(0, 2.5);
    target += - 1 * normal_lccdf(0 | 0, 2.5);
  }
  for (i in 1:N) {
    target += - 1 * normal_lccdf(0 | 0, 3.5);
    sig_in_loop_rev[i] ~ normal(0, 3.5);
  }
}
";
    let imported = import(stan);
    let n = 3usize;
    let bound = BoundData::new().with_dim("N", n);
    let plan = compile_plan(&imported.model, CompileOptions::default()).unwrap();
    let post = ReducedPosterior::bind(plan, &bound).unwrap();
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
    set(&mut q, "s_rev_lp", &[0.8_f64.ln()]);
    set(&mut q, "s_rev_norm_in_lp", &[1.2_f64.ln()]);
    set(&mut q, "s_rev_w_lp", &[1.5_f64.ln()]);
    set(
        &mut q,
        "sig_loop_fwd",
        &[0.5_f64.ln(), 0.9_f64.ln(), 1.4_f64.ln()],
    );
    set(
        &mut q,
        "sig_loop_rev",
        &[0.6_f64.ln(), 1.1_f64.ln(), 1.7_f64.ln()],
    );
    set(
        &mut q,
        "sig_loop_k1",
        &[0.4_f64.ln(), 1.0_f64.ln(), 1.8_f64.ln()],
    );
    set(
        &mut q,
        "sig_in_loop_fwd",
        &[0.7_f64.ln(), 1.3_f64.ln(), 2.0_f64.ln()],
    );
    set(
        &mut q,
        "sig_in_loop_rev",
        &[0.8_f64.ln(), 1.6_f64.ln(), 2.2_f64.ln()],
    );

    verify_compiled_exact_and_fd(
        &imported,
        &bound,
        &q,
        |qv| {
            let get = |name: &str| {
                let (off, len) = imap[name];
                &qv[off..off + len]
            };
            let u_rlp = get("s_rev_lp")[0];
            let u_rn = get("s_rev_norm_in_lp")[0];
            let u_rw = get("s_rev_w_lp")[0];
            let mut lp = 0.0;
            lp += normal_lpdf(u_rlp.exp(), 0.0, 1.0) + LN_2 + u_rlp;
            lp += cauchy_lpdf(u_rn.exp(), 0.0, 2.0) + LN_2 + u_rn;
            lp += 2.5 * student_t_lpdf(u_rw.exp(), 3.0, 0.0, 2.5) + LN_2 + u_rw;
            for &u in get("sig_loop_fwd") {
                lp += normal_lpdf(u.exp(), 0.0, 1.0) + LN_2 + u;
            }
            for &u in get("sig_loop_rev") {
                lp += cauchy_lpdf(u.exp(), 0.0, 2.0) + LN_2 + u;
            }
            for &u in get("sig_loop_k1") {
                lp += normal_lpdf(u.exp(), 0.0, 1.5) + u;
            }
            lp += LN_2; // -1 * normal_lccdf(0 | 0, 1.5)
            for &u in get("sig_in_loop_fwd") {
                lp += normal_lpdf(u.exp(), 0.0, 2.5) + LN_2 + u;
            }
            for &u in get("sig_in_loop_rev") {
                lp += normal_lpdf(u.exp(), 0.0, 3.5) + LN_2 + u;
            }
            lp
        },
        1e-12,
    );
}
