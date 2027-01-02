//! End-to-end Pass 4 Gaussian Schur collapse (`LogQuadNonCentered2dBlockDiag` &
//! `LogQuadMultiObsBlockDiag`) integration tests for the four flagship `brms 2.24.1` models
//! from GitHub Issue `#424` plus negative controls:
//!
//! 1. `Ch15:b15.10` (`estimate | se(std.error) ~ 1 + (1 | loc)`, 59 studies): `61 -> 2`
//! 2. `Ch15:b15.1` (`D_obs | mi(D_sd) ~ 1 + A`, 50 latent `Yl`): `53 -> 3` (all 50 `Yl` collapsed;
//!    plus 2-predictor `b15.2` `54 -> 4`)
//! 3. `Ch14:b14.1` (`wait ~ 1 + afternoon + (1 + afternoon | cafe)`, 20 cafes × 2): `49 -> 6`
//! 4. `Ch14:b14.12` (`NAstd ~ 1 + stress + (1 + stress | record_id)`, 193 subjects × 2): `395 -> 6`
//! 5. Negative controls: non-Gaussian `poisson_log`/`bernoulli_logit` and parameter-dependent
//!    `Z_1_1` cleanly decline Pass 4 Gaussian collapse.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use crate::common::{import, log_density, refused};
use numenomics_model::{Outcome, Posterior, Size};
use numenomics_passes::{
    AblatablePass, BoundData, CompileOptions, CompiledPlan, ReducedPosterior, ReducedScratch,
    compile_plan_for_data,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use std::collections::BTreeMap;
use std::f64::consts::PI;

fn count_constrained_dim(plan: &CompiledPlan, dims: &BTreeMap<String, usize>) -> usize {
    plan.pre_density
        .state_vars
        .iter()
        .map(|v| {
            v.ty.dims
                .iter()
                .map(|d| match plan.model.dims[d.0 as usize].size {
                    Size::Static(n) => n,
                    Size::Dynamic(_) => dims[&plan.model.dims[d.0 as usize].name],
                })
                .product::<usize>()
        })
        .sum()
}

fn eval_central_fd_grad(post: &ReducedPosterior, q: &[f64], h: f64) -> Vec<f64> {
    let mut scratch = ReducedScratch::default();
    let mut fd = vec![0.0_f64; q.len()];
    for j in 0..q.len() {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[j] += h;
        qm[j] -= h;
        let Outcome::Finite(lp_p) = post.eval_value(&qp, &mut scratch) else {
            panic!("+h eval_value failed on coord {j}");
        };
        let Outcome::Finite(lp_m) = post.eval_value(&qm, &mut scratch) else {
            panic!("-h eval_value failed on coord {j}");
        };
        fd[j] = (lp_p - lp_m) / (2.0 * h);
    }
    fd
}

/// Evaluates `log N(x; mean, (L L^T)^{-1})` where `L` is lower-triangular precision Cholesky
/// (`Q = L L^T`, stored row-major `m x m`).
fn log_mvnormal_prec_chol(x: &[f64], mean: &[f64], chol: &[f64], m: usize) -> f64 {
    let mut quad = 0.0;
    let mut log_det_l = 0.0;
    for r in 0..m {
        log_det_l += chol[r * m + r].ln();
        // L^T (x - mean):Wait: in `lower_nc_2d_moments`, `Q = L L^T` where `(x-mu)^T Q (x-mu) = ||L^T (x-mu)||^2`
        // Let's compute `v_r = sum_{c>=r} L[c, r] * (x[c] - mean[c])`!
        let mut v = 0.0;
        for c in r..m {
            v += chol[c * m + r] * (x[c] - mean[c]);
        }
        quad += v * v;
    }
    log_det_l - 0.5 * (m as f64) * (2.0 * PI).ln() - 0.5 * quad
}

/// Verifies exact Bayes identity for a collapsed `nc_2d` block against BOTH:
/// 1. `RefInterpreter` on the pre-pass model (plus bijector log-Jacobian), AND
/// 2. `ReducedPosterior` compiled with `AblatablePass::LogQuad` (Pass 4 disabled),
///
/// plus central finite-difference gradient parity (`< 1e-7`) and exact `Reconstructor` recovery.
#[track_caller]
fn verify_nc_2d_collapse_full_parity(
    imported: &numenomics_stan_import::ImportedStan,
    bound_data: &BoundData,
    ref_data: &DataEnv,
    q_red: &[f64],
    expected_orig_dim: usize,
    expected_reduced_dim: usize,
    expected_m: usize,
    expected_g: usize,
    label: &str,
) {
    let plan = compile_plan_for_data(&imported.model, CompileOptions::default(), Some(bound_data))
        .unwrap_or_else(|e| {
            panic!(
                "{label}: compile_plan_for_data failed: {e}\n{}",
                imported.num_source
            )
        });
    assert_eq!(
        plan.nc_2d_eliminations.len(),
        1,
        "{label}: expected 1 nc_2d elimination; explain:\n{}\nnum:\n{}",
        plan.explain(&bound_data.dim_sizes),
        imported.num_source
    );
    assert_eq!(
        count_constrained_dim(&plan, &bound_data.dim_sizes),
        expected_orig_dim,
        "{label}: orig_dim mismatch"
    );
    let post = ReducedPosterior::bind(plan, bound_data)
        .unwrap_or_else(|e| panic!("{label}: ReducedPosterior::bind failed: {e}"));
    assert_eq!(
        post.layout().total_dim,
        expected_reduced_dim,
        "{label}: reduced_dim mismatch; layout={:?}",
        post.layout()
    );

    // 1. Analytic gradient vs central FD (< 1e-7 relative).
    let mut scratch = ReducedScratch::default();
    let mut grad = vec![0.0_f64; q_red.len()];
    let Outcome::Finite(marg_lp) = post.eval_value_grad(q_red, &mut grad, &mut scratch) else {
        panic!("{label}: collapsed eval_value_grad failed");
    };
    let fd = eval_central_fd_grad(&post, q_red, 1e-6);
    for (j, (&ag, &fg)) in grad.iter().zip(fd.iter()).enumerate() {
        let scale = 1.0 + fg.abs();
        assert!(
            (ag - fg).abs() < 1e-7 * scale,
            "{label}: AD grad[{j}] ({ag:.12}) != FD ({fg:.12}), rel_err={:e}",
            (ag - fg).abs() / scale
        );
    }

    // 2. Reconstructor draws + exact Bayes identity vs `RefInterpreter` AND vs `AblatablePass::LogQuad`.
    let draw = post
        .reconstruct(q_red, 42)
        .unwrap_or_else(|e| panic!("{label}: reconstruct failed: {e}"));
    let z_vals = draw
        .values
        .get("z_1")
        .unwrap_or_else(|| panic!("{label}: reconstruct did not populate z_1"));
    assert_eq!(z_vals.len(), expected_m * expected_g);
    assert!(z_vals.iter().all(|v| v.is_finite()));

    let (m, g_cnt, groups) = post
        .conditional_nc_2d_factors(q_red, 0)
        .unwrap_or_else(|e| panic!("{label}: conditional_nc_2d_factors failed: {e}"));
    assert_eq!((m, g_cnt), (expected_m, expected_g));

    let mut cond_lp = 0.0;
    for (g, (mean, chol)) in groups.iter().enumerate() {
        let z_g: Vec<f64> = (0..m).map(|r| z_vals[r * g_cnt + g]).collect();
        cond_lp += log_mvnormal_prec_chol(&z_g, mean, chol, m);
    }

    // 2a. Pre-pass `RefInterpreter` joint density + bijector Jacobian.
    let (_theta, log_jac) = post
        .forward_transform(q_red)
        .unwrap_or_else(|e| panic!("{label}: forward_transform failed: {e}"));
    let ref_params = ParamEnv {
        reals: draw.values.clone(),
        discrete: BTreeMap::new(),
    };
    let Outcome::Finite(ref_joint_lp) =
        RefInterpreter::new(&imported.model).eval_log_density(ref_data, &ref_params)
    else {
        panic!("{label}: RefInterpreter eval_log_density failed");
    };
    let ref_joint_unconstrained = ref_joint_lp + log_jac;
    let bayes_diff_ref = ((marg_lp + cond_lp) - ref_joint_unconstrained).abs();
    assert!(
        bayes_diff_ref < 1e-9 * (1.0 + ref_joint_unconstrained.abs()),
        "{label}: Bayes identity vs RefInterpreter failed: marg({marg_lp:.12}) + cond({cond_lp:.12}) != ref({ref_joint_unconstrained:.12}), diff={bayes_diff_ref:e}"
    );

    // 2b. Uncollapsed `ReducedPosterior` (`AblatablePass::LogQuad` + `PartialCenter` disabled
    // so `z_1` stays in raw non-centered coordinates for direct point-by-point comparison).
    let uncollapsed_opts = CompileOptions::default()
        .with_ablated_pass(AblatablePass::LogQuad)
        .with_ablated_pass(AblatablePass::PartialCenter);
    let uncollapsed_plan =
        compile_plan_for_data(&imported.model, uncollapsed_opts, Some(bound_data))
            .unwrap_or_else(|e| panic!("{label}: uncollapsed compile_plan_for_data failed: {e}"));
    let uncollapsed_post = ReducedPosterior::bind(uncollapsed_plan, bound_data)
        .unwrap_or_else(|e| panic!("{label}: uncollapsed bind failed: {e}"));
    let mut q_full = vec![0.0_f64; uncollapsed_post.layout().total_dim];
    let red_map: BTreeMap<&str, (usize, usize)> = post
        .layout()
        .vars
        .iter()
        .map(|v| (v.name.as_str(), (v.offset, v.len)))
        .collect();
    for v in &uncollapsed_post.layout().vars {
        if v.name == "z_1" {
            q_full[v.offset..v.offset + v.len].copy_from_slice(z_vals);
        } else {
            let (off, len) = red_map[v.name.as_str()];
            assert_eq!(len, v.len);
            q_full[v.offset..v.offset + v.len].copy_from_slice(&q_red[off..off + len]);
        }
    }
    let Outcome::Finite(uncollapsed_lp) = uncollapsed_post.eval_value(&q_full, &mut scratch) else {
        panic!("{label}: uncollapsed eval_value failed");
    };
    let bayes_diff_uncollapsed = ((marg_lp + cond_lp) - uncollapsed_lp).abs();
    assert!(
        bayes_diff_uncollapsed < 1e-9 * (1.0 + uncollapsed_lp.abs()),
        "{label}: Bayes identity vs uncollapsed ReducedPosterior failed: marg({marg_lp:.12}) + cond({cond_lp:.12}) != uncollapsed({uncollapsed_lp:.12}), diff={bayes_diff_uncollapsed:e}"
    );
}

/// Flagship 1: `Ch15:b15.10` (`estimate | se(std.error) ~ 1 + (1 | loc)`, 59 studies):
/// `orig_dim = 61 -> reduced_dim = 2`.
#[test]
fn brms_ch15_b15_10_meta_analysis_collapses_61_to_2() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector<lower=0>[N] se;
  int<lower=1> N_1;
  int<lower=1> M_1;
  array[N] int<lower=1> J_1;
  vector[N] Z_1_1;
  int prior_only;
}
transformed data {
  vector<lower=0>[N] se2 = square(se);
}
parameters {
  real Intercept;
  vector<lower=0>[M_1] sd_1;
  array[M_1] vector[N_1] z_1;
}
transformed parameters {
  vector[N_1] r_1_1;
  real lprior = 0;
  r_1_1 = (sd_1[1] * (z_1[1]));
  lprior += normal_lpdf(Intercept | 0, 1.5);
  lprior += exponential_lpdf(sd_1 | 1);
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept;
    for (n in 1:N) {
      mu[n] += r_1_1[J_1[n]] * Z_1_1[n];
    }
    target += normal_lpdf(Y | mu, se);
  }
  target += lprior;
  target += std_normal_lupdf(z_1[1]);
}
generated quantities {
  real b_Intercept = Intercept;
}
";
    let imported = import(stan);
    let n = 59_usize;
    let y: Vec<f64> = (0..n)
        .map(|i| 0.35 + 0.4 * ((i as f64) * 0.37).sin())
        .collect();
    let se: Vec<f64> = (0..n)
        .map(|i| 0.12 + 0.08 * ((i as f64) * 0.23).cos().abs())
        .collect();
    let j1: Vec<usize> = (0..n).collect();
    let z11 = vec![1.0_f64; n];

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", n)
            .with_dim("N_1", n)
            .with_dim("M_1", 1)
            .with_reals("Y", y.clone())
            .with_reals("se", se.clone())
            .with_indices("J_1", &j1)
            .with_reals("Z_1_1", z11.clone())
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", n)
            .with_dim("N_1", n)
            .with_dim("M_1", 1)
            .with_reals("Y", y.clone())
            .with_reals("se", se.clone())
            .with_indices("J_1", &j1)
            .with_reals("Z_1_1", z11.clone())
            .with_ints("prior_only", vec![prior_only]);

        // Unconstrained q_red = [Intercept, log(sd_1[0])] (2 dims).
        let intercept = 0.22_f64;
        let sd_1 = 0.45_f64;
        let q_red = [intercept, sd_1.ln()];
        verify_nc_2d_collapse_full_parity(
            &imported,
            &bound_data,
            &ref_data,
            &q_red,
            61,
            2,
            1,
            n,
            &format!("Ch15:b15.10 (prior_only={prior_only})"),
        );

        // Direct closed-form check of conditional posterior `(mean_g, chol_g)` for `z_1[0, g]`:
        let plan = compile_plan_for_data(
            &imported.model,
            CompileOptions::default(),
            Some(&bound_data),
        )
        .expect("b15.10 compile for closed-form check");
        let post = ReducedPosterior::bind(plan, &bound_data).expect("b15.10 bind");
        let (m, g_cnt, groups) = post
            .conditional_nc_2d_factors(&q_red, 0)
            .expect("b15.10 conditional factors");
        assert_eq!((m, g_cnt), (1, n));
        for (g, (mean, chol)) in groups.iter().enumerate() {
            let (exp_prec, exp_mean) = if prior_only == 0 {
                let a = sd_1 * z11[g];
                let w = 1.0 / (se[g] * se[g]);
                let prec = 1.0 + a * a * w;
                let lin = a * (y[g] - intercept) * w;
                (prec, lin / prec)
            } else {
                (1.0, 0.0)
            };
            assert!(
                (mean[0] - exp_mean).abs() < 1e-12,
                "b15.10 group {g} mean mismatch: {} vs {exp_mean}",
                mean[0]
            );
            assert!(
                (chol[0] - exp_prec.sqrt()).abs() < 1e-12,
                "b15.10 group {g} chol mismatch: {} vs {}",
                chol[0],
                exp_prec.sqrt()
            );
        }
    }

    // Soundness guard: if runtime data supplies `M_1 = 2` for a single-slice `z_1[1]` model,
    // the emitted data-dimension guard `M_1 == 1` must fail closed (`OutsideSupport`).
    let bad_m1_data = BoundData::new()
        .with_dim("N", n)
        .with_dim("N_1", n)
        .with_dim("M_1", 2)
        .with_reals("Y", y)
        .with_reals("se", se)
        .with_indices("J_1", &j1)
        .with_reals("Z_1_1", z11)
        .with_ints("prior_only", vec![0]);
    let plan = compile_plan_for_data(
        &imported.model,
        CompileOptions::default(),
        Some(&bad_m1_data),
    )
    .expect("compile_plan_for_data with M_1=2");
    if let Ok(post) = ReducedPosterior::bind(plan, &bad_m1_data) {
        let mut scratch = ReducedScratch::default();
        let q_bad = vec![0.1_f64; post.layout().total_dim];
        let outcome = post.eval_value(&q_bad, &mut scratch);
        assert!(
            !matches!(outcome, Outcome::Finite(_)),
            "M_1=2 must fail closed via emitted data-dim guard, got {outcome:?}"
        );
    }
}

/// Flagship 2: `Ch15:b15.1` (`D_obs | mi(D_sd) ~ 1 + A`, 50 latent true states `Yl`):
/// collapses all 50 `Yl` latents (`53 -> 3` for `Kc = 1`; and `54 -> 4` for 2-predictor `b15.2`).
#[test]
fn brms_ch15_b15_1_measurement_error_collapses_all_50_yl_to_3() {
    let stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector<lower=0>[N] noise;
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
  vector[N] Yl;
}
transformed parameters {
  real lprior = 0;
  lprior += normal_lpdf(b | 0, 0.5);
  lprior += normal_lpdf(Intercept | 0, 0.2);
  lprior += exponential_lpdf(sigma | 1);
}
model {
  if (!prior_only) {
    target += normal_id_glm_lpdf(Yl | Xc, Intercept, b, sigma);
  }
  target += lprior;
  target += normal_lpdf(Y | Yl, noise);
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
";
    let imported = import(stan);
    let n = 50_usize;
    let k = 2_usize;
    let kc = 1_usize;
    let y: Vec<f64> = (0..n)
        .map(|i| -0.4 + 0.7 * ((i as f64) * 0.29).sin())
        .collect();
    let noise: Vec<f64> = (0..n)
        .map(|i| 0.15 + 0.05 * ((i as f64) * 0.41).cos().abs())
        .collect();
    let mut x = Vec::with_capacity(n * k);
    for i in 0..n {
        x.push(1.0);
        x.push(((i as f64) - 24.5) / 14.0);
    }

    for prior_only in [0_i64, 1_i64] {
        let bound_data = BoundData::new()
            .with_dim("N", n)
            .with_dim("K", k)
            .with_dim("Kc", kc)
            .with_reals("Y", y.clone())
            .with_reals("noise", noise.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);
        let ref_data = DataEnv::new()
            .with_dim("N", n)
            .with_dim("K", k)
            .with_dim("Kc", kc)
            .with_reals("Y", y.clone())
            .with_reals("noise", noise.clone())
            .with_reals("X", x.clone())
            .with_ints("prior_only", vec![prior_only]);

        let plan = compile_plan_for_data(
            &imported.model,
            CompileOptions::default(),
            Some(&bound_data),
        )
        .unwrap_or_else(|e| {
            panic!(
                "b15.1 compile_plan_for_data failed: {e}\n{}",
                imported.num_source
            )
        });
        assert_eq!(
            plan.multi_obs_eliminations.len(),
            1,
            "b15.1: expected 1 multi_obs elimination; explain:\n{}\nnum:\n{}",
            plan.explain(&bound_data.dim_sizes),
            imported.num_source
        );
        assert_eq!(count_constrained_dim(&plan, &bound_data.dim_sizes), 53);
        let post = ReducedPosterior::bind(plan, &bound_data).expect("b15.1 bind");
        assert_eq!(post.layout().total_dim, 3);

        // Pack reduced unconstrained state (b, Intercept, log(sigma)).
        let mut q_red = vec![0.0_f64; 3];
        for v in &post.layout().vars {
            match v.name.as_str() {
                "b" => q_red[v.offset] = -0.35,
                "Intercept" => q_red[v.offset] = 0.12,
                "sigma" => q_red[v.offset] = 0.65_f64.ln(),
                other => panic!("unexpected reduced var {other}"),
            }
        }

        // 1. Analytic gradient vs central FD (< 1e-7).
        let mut scratch = ReducedScratch::default();
        let mut grad = vec![0.0_f64; 3];
        let Outcome::Finite(marg_lp) = post.eval_value_grad(&q_red, &mut grad, &mut scratch) else {
            panic!("b15.1 eval_value_grad failed");
        };
        let fd = eval_central_fd_grad(&post, &q_red, 1e-6);
        for (j, (&ag, &fg)) in grad.iter().zip(fd.iter()).enumerate() {
            let scale = 1.0 + fg.abs();
            assert!(
                (ag - fg).abs() < 1e-7 * scale,
                "b15.1 (prior_only={prior_only}): AD grad[{j}] ({ag:.12}) != FD ({fg:.12})"
            );
        }

        // 2. Reconstructor + exact Bayes identity vs RefInterpreter & uncollapsed ReducedPosterior (< 1e-9).
        let draw = post.reconstruct(&q_red, 7).expect("b15.1 reconstruct");
        let yl_vals = draw.values.get("Yl").expect("Yl reconstructed");
        assert_eq!(yl_vals.len(), n);
        let moments = post
            .conditional_multi_obs_moments(&q_red, 0)
            .expect("conditional_multi_obs_moments");
        assert_eq!(moments.len(), n);
        if prior_only == 1 {
            // Under prior_only = 1, the latent prior on Yl is masked out, so Yl | Y ~ N(Y, noise).
            for (i, &(mean_i, sd_i)) in moments.iter().enumerate() {
                assert!((mean_i - y[i]).abs() < 1e-12);
                assert!((sd_i - noise[i]).abs() < 1e-12);
            }
        }
        let mut cond_lp = 0.0;
        for (i, &(mean_i, sd_i)) in moments.iter().enumerate() {
            let z = (yl_vals[i] - mean_i) / sd_i;
            cond_lp += -0.5 * (2.0 * PI).ln() - sd_i.ln() - 0.5 * z * z;
        }
        let (_theta, log_jac) = post.forward_transform(&q_red).expect("forward_transform");
        let ref_params = ParamEnv {
            reals: draw.values.clone(),
            discrete: BTreeMap::new(),
        };
        let Outcome::Finite(ref_lp) =
            RefInterpreter::new(&imported.model).eval_log_density(&ref_data, &ref_params)
        else {
            panic!("b15.1 RefInterpreter failed");
        };
        let ref_joint = ref_lp + log_jac;
        assert!(
            ((marg_lp + cond_lp) - ref_joint).abs() < 1e-9 * (1.0 + ref_joint.abs()),
            "b15.1 (prior_only={prior_only}): Bayes identity vs RefInterpreter mismatch: marg({marg_lp:.12}) + cond({cond_lp:.12}) != ref({ref_joint:.12})"
        );

        let uncollapsed_plan = compile_plan_for_data(
            &imported.model,
            CompileOptions::default().with_ablated_pass(AblatablePass::LogQuad),
            Some(&bound_data),
        )
        .expect("b15.1 uncollapsed compile");
        let uncollapsed_post =
            ReducedPosterior::bind(uncollapsed_plan, &bound_data).expect("b15.1 uncollapsed bind");
        assert_eq!(uncollapsed_post.layout().total_dim, 53);
        let mut q_full = vec![0.0_f64; 53];
        let red_map: BTreeMap<&str, (usize, usize)> = post
            .layout()
            .vars
            .iter()
            .map(|v| (v.name.as_str(), (v.offset, v.len)))
            .collect();
        for v in &uncollapsed_post.layout().vars {
            if v.name == "Yl" {
                q_full[v.offset..v.offset + v.len].copy_from_slice(yl_vals);
            } else {
                let (off, len) = red_map[v.name.as_str()];
                q_full[v.offset..v.offset + v.len].copy_from_slice(&q_red[off..off + len]);
            }
        }
        let Outcome::Finite(uncollapsed_lp) = uncollapsed_post.eval_value(&q_full, &mut scratch)
        else {
            panic!("b15.1 uncollapsed eval_value failed");
        };
        assert!(
            ((marg_lp + cond_lp) - uncollapsed_lp).abs() < 1e-9 * (1.0 + uncollapsed_lp.abs()),
            "b15.1 (prior_only={prior_only}): Bayes identity vs uncollapsed mismatch"
        );
    }
}

fn brms_varying_slopes_2d_stan() -> &'static str {
    r"
functions {
  matrix scale_r_cor(matrix z, vector SD, matrix L) {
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
  lprior += normal_lpdf(b | 0, 1);
  lprior += normal_lpdf(Intercept | 3, 2);
  lprior += exponential_lpdf(sigma | 1);
  lprior += exponential_lpdf(sd_1 | 1);
  lprior += lkj_corr_cholesky_lpdf(L_1 | 2);
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept + Xc * b;
    for (n in 1:N) {
      mu[n] += r_1_1[J_1[n]] * Z_1_1[n] + r_1_2[J_1[n]] * Z_1_2[n];
    }
    target += normal_lpdf(Y | mu, sigma);
  }
  target += lprior;
  target += std_normal_lupdf(to_vector(z_1));
}
generated quantities {
  real b_Intercept = Intercept - dot_product(means_X, b);
}
"
}

fn build_varying_slopes_data(
    n_groups: usize,
    obs_per_group: usize,
    prior_only: i64,
) -> (BoundData, DataEnv) {
    let n = n_groups * obs_per_group;
    let mut y = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n * 2);
    let mut j1 = Vec::with_capacity(n);
    let mut z11 = Vec::with_capacity(n);
    let mut z12 = Vec::with_capacity(n);
    for g in 0..n_groups {
        for r in 0..obs_per_group {
            let idx = g * obs_per_group + r;
            let cov = if obs_per_group == 2 {
                r as f64
            } else {
                ((r % 2) as f64) + 0.1 * ((idx as f64) * 0.19).sin()
            };
            let obs = 3.2 - 0.8 * cov
                + 0.6 * ((g as f64) * 0.43).sin()
                + 0.25 * ((idx as f64) * 0.71).cos();
            y.push(obs);
            x.push(1.0);
            x.push(cov);
            j1.push(g);
            z11.push(1.0);
            z12.push(cov);
        }
    }
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_dim("K", 2)
        .with_dim("Kc", 1)
        .with_dim("N_1", n_groups)
        .with_dim("M_1", 2)
        .with_reals("Y", y.clone())
        .with_reals("X", x.clone())
        .with_indices("J_1", &j1)
        .with_reals("Z_1_1", z11.clone())
        .with_reals("Z_1_2", z12.clone())
        .with_ints("prior_only", vec![prior_only]);
    let ref_env = DataEnv::new()
        .with_dim("N", n)
        .with_dim("K", 2)
        .with_dim("Kc", 1)
        .with_dim("N_1", n_groups)
        .with_dim("M_1", 2)
        .with_reals("Y", y)
        .with_reals("X", x)
        .with_indices("J_1", &j1)
        .with_reals("Z_1_1", z11)
        .with_reals("Z_1_2", z12)
        .with_ints("prior_only", vec![prior_only]);
    (bound, ref_env)
}

/// Flagship 3: `Ch14:b14.1` (`wait ~ 1 + afternoon + (1 + afternoon | cafe)`, 20 cafes × 2):
/// `orig_dim = 49 -> reduced_dim = 6`.
#[test]
fn brms_ch14_b14_1_varying_slopes_collapses_49_to_6() {
    let imported = import(brms_varying_slopes_2d_stan());
    for prior_only in [0_i64, 1_i64] {
        let (bound_data, ref_data) = build_varying_slopes_data(20, 10, prior_only);
        // Reduced layout (6 dims): b[1], Intercept, sigma, sd_1[2], L_1[1]
        let plan = compile_plan_for_data(
            &imported.model,
            CompileOptions::default(),
            Some(&bound_data),
        )
        .expect("b14.1 compile");
        let post = ReducedPosterior::bind(plan, &bound_data).expect("b14.1 bind");
        let mut q_red = vec![0.0_f64; post.layout().total_dim];
        for v in &post.layout().vars {
            match v.name.as_str() {
                "b" => q_red[v.offset] = -0.65,
                "Intercept" => q_red[v.offset] = 3.1,
                "sigma" => q_red[v.offset] = 0.55_f64.ln(),
                "sd_1" => {
                    q_red[v.offset] = 0.9_f64.ln();
                    q_red[v.offset + 1] = 0.4_f64.ln();
                }
                "L_1" => q_red[v.offset] = (-0.42_f64).atanh(),
                other => panic!("unexpected reduced var {other}"),
            }
        }
        verify_nc_2d_collapse_full_parity(
            &imported,
            &bound_data,
            &ref_data,
            &q_red,
            49,
            6,
            2,
            20,
            &format!("Ch14:b14.1 (prior_only={prior_only})"),
        );
    }
}

/// Flagship 4: `Ch14:b14.12` (`NAstd ~ 1 + stress + (1 + stress | record_id)`, 193 subjects × 2):
/// `orig_dim = 395 -> reduced_dim = 6`.
#[test]
fn brms_ch14_b14_12_large_varying_slopes_collapses_395_to_6() {
    let imported = import(brms_varying_slopes_2d_stan());
    let (bound_data, ref_data) = build_varying_slopes_data(193, 2, 0);
    let plan = compile_plan_for_data(
        &imported.model,
        CompileOptions::default(),
        Some(&bound_data),
    )
    .expect("b14.12 compile");
    let post = ReducedPosterior::bind(plan, &bound_data).expect("b14.12 bind");
    let mut q_red = vec![0.0_f64; post.layout().total_dim];
    for v in &post.layout().vars {
        match v.name.as_str() {
            "b" => q_red[v.offset] = 0.48,
            "Intercept" => q_red[v.offset] = -0.15,
            "sigma" => q_red[v.offset] = 0.72_f64.ln(),
            "sd_1" => {
                q_red[v.offset] = 0.63_f64.ln();
                q_red[v.offset + 1] = 0.31_f64.ln();
            }
            "L_1" => q_red[v.offset] = 0.28_f64.atanh(),
            other => panic!("unexpected reduced var {other}"),
        }
    }
    verify_nc_2d_collapse_full_parity(
        &imported,
        &bound_data,
        &ref_data,
        &q_red,
        395,
        6,
        2,
        193,
        "Ch14:b14.12",
    );
}

/// Negative controls:
/// 1. Non-Gaussian observations (`poisson_log` and `bernoulli_logit`) must NOT trigger Pass 4
///    Gaussian collapse.
/// 2. Parameter-dependent `Z_1_1` must cleanly decline Pass 4 Gaussian collapse.
#[test]
fn brms_pass4_negative_controls_decline_non_gaussian_and_param_covariate() {
    // 1a. Poisson-log GLMM with identical brms `z_1` structure.
    let poisson_stan = r"
data {
  int<lower=1> N;
  array[N] int Y;
  int<lower=1> N_1;
  int<lower=1> M_1;
  array[N] int<lower=1> J_1;
  vector[N] Z_1_1;
  int prior_only;
}
parameters {
  real Intercept;
  vector<lower=0>[M_1] sd_1;
  array[M_1] vector[N_1] z_1;
}
transformed parameters {
  vector[N_1] r_1_1 = (sd_1[1] * (z_1[1]));
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept;
    for (n in 1:N) {
      mu[n] += r_1_1[J_1[n]] * Z_1_1[n];
    }
    target += poisson_log_lpmf(Y | mu);
  }
  target += normal_lpdf(Intercept | 0, 1);
  target += exponential_lpdf(sd_1 | 1);
  target += std_normal_lupdf(z_1[1]);
}
";
    let imported_pois = import(poisson_stan);
    let data_pois = BoundData::new()
        .with_dim("N", 6)
        .with_dim("N_1", 3)
        .with_dim("M_1", 1)
        .with_ints("Y", vec![1, 2, 0, 3, 1, 2])
        .with_indices("J_1", &[0, 1, 2, 0, 1, 2])
        .with_reals("Z_1_1", vec![1.0; 6])
        .with_ints("prior_only", vec![0]);
    let plan_pois = compile_plan_for_data(
        &imported_pois.model,
        CompileOptions::default(),
        Some(&data_pois),
    )
    .expect("poisson compile");
    assert!(plan_pois.nc_2d_eliminations.is_empty());
    assert!(plan_pois.multi_obs_eliminations.is_empty());
    assert!(plan_pois.eliminations.is_empty());

    // 1b. Bernoulli-logit GLMM with identical brms `z_1` structure.
    let bern_stan = poisson_stan.replace("poisson_log_lpmf", "bernoulli_logit_lpmf");
    let imported_bern = import(&bern_stan);
    let data_bern = BoundData::new()
        .with_dim("N", 6)
        .with_dim("N_1", 3)
        .with_dim("M_1", 1)
        .with_ints("Y", vec![1, 0, 0, 1, 1, 0])
        .with_indices("J_1", &[0, 1, 2, 0, 1, 2])
        .with_reals("Z_1_1", vec![1.0; 6])
        .with_ints("prior_only", vec![0]);
    let plan_bern = compile_plan_for_data(
        &imported_bern.model,
        CompileOptions::default(),
        Some(&data_bern),
    )
    .expect("bernoulli compile");
    assert!(plan_bern.nc_2d_eliminations.is_empty());
    assert!(plan_bern.multi_obs_eliminations.is_empty());
    assert!(plan_bern.eliminations.is_empty());

    // 2. Parameter-dependent `Z_1_1` (declared in `parameters`, not `data`) must cleanly decline.
    let param_cov_stan = r"
data {
  int<lower=1> N;
  vector[N] Y;
  vector<lower=0>[N] se;
  int<lower=1> N_1;
  int<lower=1> M_1;
  array[N] int<lower=1> J_1;
  int prior_only;
}
parameters {
  real Intercept;
  vector<lower=0>[M_1] sd_1;
  array[M_1] vector[N_1] z_1;
  vector[N] Z_1_1;
}
transformed parameters {
  vector[N_1] r_1_1 = (sd_1[1] * (z_1[1]));
}
model {
  if (!prior_only) {
    vector[N] mu = rep_vector(0.0, N);
    mu += Intercept;
    for (n in 1:N) {
      mu[n] += r_1_1[J_1[n]] * Z_1_1[n];
    }
    target += normal_lpdf(Y | mu, se);
  }
  target += normal_lpdf(Intercept | 0, 1.5);
  target += exponential_lpdf(sd_1 | 1);
  target += normal_lpdf(Z_1_1 | 0, 1);
  target += std_normal_lupdf(z_1[1]);
}
";
    let imported_param_cov = import(param_cov_stan);
    let data_param_cov = BoundData::new()
        .with_dim("N", 6)
        .with_dim("N_1", 3)
        .with_dim("M_1", 1)
        .with_reals("Y", vec![0.2, -0.3, 0.5, 0.1, -0.4, 0.6])
        .with_reals("se", vec![0.2; 6])
        .with_indices("J_1", &[0, 1, 2, 0, 1, 2])
        .with_ints("prior_only", vec![0]);
    let plan_param_cov = compile_plan_for_data(
        &imported_param_cov.model,
        CompileOptions::default(),
        Some(&data_param_cov),
    )
    .expect("param-cov compile");
    assert!(
        plan_param_cov.nc_2d_eliminations.is_empty(),
        "parameter-dependent Z_1_1 must decline Pass 4 nc_2d collapse"
    );
}

/// P1 #2: `to_vector(array[M] vector[N])` tracks `RowMajor` flatten order separately from
/// `to_vector(matrix[M, N])` (`ColMajor`), accepting exchangeable priors while failing closed on
/// mixed-origin elementwise or density pairings.
#[test]
fn stan_import_to_vector_row_vs_col_major_order_checked() {
    // Valid exchangeable prior: `to_vector(array[M] vector[N]) ~ std_normal()`.
    let valid_stan = r"
data {
  int<lower=1> M;
  int<lower=1> N;
}
parameters {
  array[M] vector[N] z;
}
model {
  to_vector(z) ~ std_normal();
}
";
    let imported = import(valid_stan);
    assert!(
        !imported.num_source.contains("flat()"),
        "to_vector(array[M] vector[N]) ~ std_normal() should emit declarative normal(0, 1) prior:\n{}",
        imported.num_source
    );
    let z_vals = vec![0.3, -0.7, 1.1, -0.2, 0.5, 0.8];
    let ref_data = DataEnv::new().with_dim("M", 2).with_dim("N", 3);
    let params = ParamEnv::new().with_reals("z", z_vals.clone());
    let got = log_density(&imported, &ref_data, &params);
    let expected: f64 = z_vals
        .iter()
        .map(|&v| -0.5 * (2.0 * PI).ln() - 0.5 * v * v)
        .sum();
    assert!(
        (got - expected).abs() < 1e-12,
        "to_vector(array[M] vector[N]) density mismatch: {got} vs {expected}"
    );

    // Mixed-origin density pairing: `to_vector(array[M] vector[N]) ~ normal(to_vector(matrix[M, N]), 1)`
    // MUST fail closed because Stan flattens arrays row-major and matrices column-major.
    let mixed_density = r"
data {
  int<lower=1> M;
  int<lower=1> N;
  matrix[M, N] A;
}
parameters {
  array[M] vector[N] z;
}
model {
  to_vector(z) ~ normal(to_vector(A), 1);
}
";
    refused(mixed_density);

    // Mixed-origin elementwise addition: `to_vector(array_of_vec) + to_vector(matrix)` MUST fail closed.
    let mixed_elwise = r"
data {
  int<lower=1> M;
  int<lower=1> N;
  matrix[M, N] A;
}
parameters {
  array[M] vector[N] z;
}
model {
  to_vector(z) ~ std_normal();
  target += sum(to_vector(z) + to_vector(A));
}
";
    refused(mixed_elwise);
}

/// P2 #4: An `if (flag)`-guarded prior followed by an unconditional prior on the same parameter
/// (`if (flag) x ~ normal(0, 1); x ~ normal(0, 2);`) must preserve exact Stan log-density parity
/// for both `flag = 0` and `flag = 1`.
#[test]
fn stan_import_if_guarded_prior_plus_unconditional_prior_exact_parity() {
    let stan = r"
data {
  int flag;
}
parameters {
  real x;
}
model {
  if (flag) {
    x ~ normal(0, 1);
  }
  x ~ normal(0, 2);
}
";
    let imported = import(stan);
    let x = 0.75_f64;
    let normal_lp = |v: f64, sd: f64| -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * (v / sd).powi(2);

    for flag in [0_i64, 1_i64] {
        let ref_data = DataEnv::new().with_ints("flag", vec![flag]);
        let params = ParamEnv::new().with_real("x", x);
        let got_ref = log_density(&imported, &ref_data, &params);
        let expected = normal_lp(x, 2.0) + if flag != 0 { normal_lp(x, 1.0) } else { 0.0 };
        assert!(
            (got_ref - expected).abs() < 1e-12,
            "flag={flag}: RefInterpreter ({got_ref}) != expected ({expected})\n{}",
            imported.num_source
        );

        let bound_data = BoundData::new().with_ints("flag", vec![flag]);
        let plan = compile_plan_for_data(
            &imported.model,
            CompileOptions::default(),
            Some(&bound_data),
        )
        .expect("compile guarded+unconditional prior");
        let post = ReducedPosterior::bind(plan, &bound_data).expect("bind");
        let mut scratch = ReducedScratch::default();
        let Outcome::Finite(got_compiled) = post.eval_value(&[x], &mut scratch) else {
            panic!("flag={flag}: compiled eval failed");
        };
        assert!(
            (got_compiled - expected).abs() < 1e-12,
            "flag={flag}: compiled ({got_compiled}) != expected ({expected})"
        );
    }
}

/// P2 #6: Slice-prior consolidation negative controls:
/// 1. Non-contiguous slices (`z_1[1]` and `z_1[3]` without `z_1[2]`) decline consolidation cleanly.
/// 2. Non-`std_normal` sibling slice (`z_1[1] ~ std_normal()`, `z_1[2] ~ normal(0, 2)`) declines consolidation cleanly.
/// 3. Conditional `z_1` slice prior (`if (!prior_only) { target += std_normal_lupdf(z_1[1]); }`) declines consolidation cleanly.
#[test]
fn stan_import_slice_prior_consolidation_negative_controls() {
    let normal_lp = |v: f64, sd: f64| -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * (v / sd).powi(2);

    // 1. Non-contiguous slices `z_1[1]` and `z_1[3]` (missing `z_1[2]`).
    let non_contig = r"
data {
  int<lower=1> M_1;
  int<lower=1> N_1;
}
parameters {
  array[M_1] vector[N_1] z_1;
}
model {
  target += std_normal_lpdf(z_1[1]);
  target += std_normal_lpdf(z_1[3]);
}
";
    let imp_nc = import(non_contig);
    assert!(
        imp_nc.num_source.contains("flat()"),
        "non-contiguous slice priors must decline consolidation:\n{}",
        imp_nc.num_source
    );
    let z_vals = vec![0.2, -0.4, 9.9, -8.8, 0.5, 0.1]; // 3 x 2; middle row unprioritized
    let ref_data = DataEnv::new().with_dim("M_1", 3).with_dim("N_1", 2);
    let got_nc = log_density(
        &imp_nc,
        &ref_data,
        &ParamEnv::new().with_reals("z_1", z_vals.clone()),
    );
    let exp_nc =
        normal_lp(0.2, 1.0) + normal_lp(-0.4, 1.0) + normal_lp(0.5, 1.0) + normal_lp(0.1, 1.0);
    assert!((got_nc - exp_nc).abs() < 1e-12);

    // 2. Non-`std_normal` sibling slice (`z_1[1]` std_normal + `z_1[2]` normal(0, 2)).
    let mixed_sibling = r"
data {
  int<lower=1> M_1;
  int<lower=1> N_1;
}
parameters {
  array[M_1] vector[N_1] z_1;
}
model {
  target += std_normal_lpdf(z_1[1]);
  target += normal_lpdf(z_1[2] | 0, 2);
}
";
    let imp_ms = import(mixed_sibling);
    assert!(
        imp_ms.num_source.contains("flat()"),
        "non-std_normal sibling slice must decline consolidation:\n{}",
        imp_ms.num_source
    );
    let z2_vals = vec![0.3, -0.6, 0.9, -1.2]; // 2 x 2
    let ref_data2 = DataEnv::new().with_dim("M_1", 2).with_dim("N_1", 2);
    let got_ms = log_density(
        &imp_ms,
        &ref_data2,
        &ParamEnv::new().with_reals("z_1", z2_vals),
    );
    let exp_ms =
        normal_lp(0.3, 1.0) + normal_lp(-0.6, 1.0) + normal_lp(0.9, 2.0) + normal_lp(-1.2, 2.0);
    assert!((got_ms - exp_ms).abs() < 1e-12);

    // 3. Conditional `z_1[1]` slice prior inside `if (!prior_only)`.
    let cond_slice = r"
data {
  int<lower=1> M_1;
  int<lower=1> N_1;
  int prior_only;
}
parameters {
  array[M_1] vector[N_1] z_1;
}
model {
  if (!prior_only) {
    target += std_normal_lpdf(z_1[1]);
  }
}
";
    let imp_cs = import(cond_slice);
    assert!(
        imp_cs.num_source.contains("flat()"),
        "conditional slice prior must decline consolidation:\n{}",
        imp_cs.num_source
    );
    for prior_only in [0_i64, 1_i64] {
        let rd = DataEnv::new()
            .with_dim("M_1", 1)
            .with_dim("N_1", 2)
            .with_ints("prior_only", vec![prior_only]);
        let got_cs = log_density(
            &imp_cs,
            &rd,
            &ParamEnv::new().with_reals("z_1", vec![0.4, -0.8]),
        );
        let exp_cs = if prior_only == 0 {
            normal_lp(0.4, 1.0) + normal_lp(-0.8, 1.0)
        } else {
            0.0
        };
        assert!((got_cs - exp_cs).abs() < 1e-12);
    }

    // 4. Conditional `z_1[2]` slice use inside `if (flag)` when only `z_1[1]` has a slice prior:
    // axis-0 index `2 > K = 1` must decline consolidation (`M_1 == 1` would be unsound!).
    let cond_use = r"
data {
  int<lower=1> M_1;
  int<lower=1> N_1;
  int flag;
  real y;
}
parameters {
  array[M_1] vector[N_1] z_1;
}
model {
  target += std_normal_lpdf(z_1[1]);
  if (flag) {
    y ~ normal(z_1[2][1], 1);
  }
}
";
    let imp_cu = import(cond_use);
    assert!(
        imp_cu.num_source.contains("flat()"),
        "conditional out-of-range slice use z_1[2] must decline consolidation:\n{}",
        imp_cu.num_source
    );
    for flag in [0_i64, 1_i64] {
        let rd = DataEnv::new()
            .with_dim("M_1", 2)
            .with_dim("N_1", 2)
            .with_ints("flag", vec![flag])
            .with_real("y", 1.2);
        let got_cu = log_density(
            &imp_cu,
            &rd,
            &ParamEnv::new().with_reals("z_1", vec![0.3, -0.5, 0.7, 0.9]),
        );
        let exp_cu = normal_lp(0.3, 1.0)
            + normal_lp(-0.5, 1.0)
            + if flag != 0 {
                normal_lp(1.2 - 0.7, 1.0)
            } else {
                0.0
            };
        assert!((got_cu - exp_cu).abs() < 1e-12);
    }
}
