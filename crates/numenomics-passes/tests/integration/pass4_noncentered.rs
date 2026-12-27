//! Soundness, differential Bayes-factorization, gradient, reconstruction, and certificate-tampering
//! tests for certified Pass 4 non-centered Gaussian elimination (1D and multivariate `BlockDiag(k)`).

#![allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names,
    clippy::assert_is_empty
)]

use numenomics_cert::{
    CertError, CertWitness, RULE_LOGQUAD_NC_BLOCK_DIAG, RULE_LOGQUAD_NC_BLOCK_DIAG_MV,
    RewriteCertificate, THEOREM_LOGQUAD_NC_BLOCK_DIAG, THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV,
    verify_certificate,
};
use numenomics_model::{Outcome, Posterior};
use numenomics_passes::{
    BoundData, CompileOptions, ReducedPosterior, compile_plan, reconstruction_seed,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::f64::consts::PI;

const HALF_LN_2PI: f64 = 0.918_938_533_204_672_7;

const EIGHT_SCHOOLS_CENTERED: &str = r"
model eight_schools_centered[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    plate g in J {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], sigma[g])
    }
}
";

const EIGHT_SCHOOLS_NC_DIRECT: &str = r"
model eight_schools_noncentered[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    plate g in J {
        theta_trans[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * theta_trans[g], sigma[g])
    }
    emit theta = mu + tau * theta_trans
}
";

const EIGHT_SCHOOLS_NC_DET: &str = r"
model eight_schools_nc_det[J](y: real[J], sigma: positive[J]) {
    plate i in J {
        theta_trans[i] ~ normal(0, 1)
    }
    mu ~ normal(0, 5)
    tau: positive ~ half_cauchy(5)
    theta = theta_trans * tau + mu
    plate i in J {
        observe y[i] ~ normal(theta[i], sigma[i])
    }
}
";

const RADON_PP_NC: &str = r"
model radon_pp_nc[N, J](county_idx: index[J][N], log_radon: real[N]) {
    sigma_y: positive ~ half_normal(1)
    sigma_alpha: positive ~ half_normal(1)
    mu_alpha ~ normal(0, 10)
    plate i in J {
        alpha_raw[i] ~ normal(0, 1)
    }
    alpha = mu_alpha + sigma_alpha * alpha_raw
    plate n in N {
        observe log_radon[n] ~ normal(alpha[county_idx[n]], sigma_y)
    }
}
";

const RADON_VIS_NC: &str = r"
model radon_vis_nc[N, J](
    county_idx: index[J][N],
    floor_measure: real[N],
    log_radon: real[N]
) {
    sigma_y: positive ~ half_normal(1)
    sigma_beta: positive ~ half_normal(1)
    sigma_alpha: positive ~ half_normal(1)
    mu_alpha ~ normal(0, 10)
    mu_beta ~ normal(0, 10)
    plate i in J {
        alpha_raw[i] ~ normal(0, 1)
    }
    alpha = mu_alpha + sigma_alpha * alpha_raw
    plate i in J {
        beta_raw[i] ~ normal(0, 1)
    }
    beta = mu_beta + sigma_beta * beta_raw
    plate n in N {
        observe log_radon[n] ~ normal(alpha[county_idx[n]] + floor_measure[n] * beta[county_idx[n]], sigma_y)
    }
}
";

fn eval_fd(post: &ReducedPosterior, q: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
    let mut ev = post.evaluator();
    let d = q.len();
    let mut g = vec![0.0; d];
    let Outcome::Finite(lp) = ev.value_grad(q, &mut g) else {
        panic!("expected finite density at {q:?}");
    };
    let eps = 1e-6;
    let mut fd = vec![0.0; d];
    let mut g_tmp = vec![0.0; d];
    for i in 0..d {
        let mut qp = q.to_vec();
        let mut qm = q.to_vec();
        qp[i] += eps;
        qm[i] -= eps;
        let Outcome::Finite(lpp) = ev.value_grad(&qp, &mut g_tmp) else {
            panic!("expected finite +eps at {i}");
        };
        let Outcome::Finite(lpm) = ev.value_grad(&qm, &mut g_tmp) else {
            panic!("expected finite -eps at {i}");
        };
        fd[i] = (lpp - lpm) / (2.0 * eps);
    }
    (lp, g, fd)
}

fn assert_grad_parity(label: &str, analytic: &[f64], fd: &[f64], tol: f64) {
    assert_eq!(analytic.len(), fd.len());
    for (i, (&a, &f)) in analytic.iter().zip(fd).enumerate() {
        let scale = a.abs().max(f.abs()).max(1.0);
        let rel = (a - f).abs() / scale;
        assert!(
            rel < tol,
            "{label} grad[{i}] mismatch: analytic={a}, fd={f}, rel={rel:.3e}"
        );
    }
}

fn cholesky_lower_2x2_or_k(k: usize, mat: &[f64]) -> Vec<f64> {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = mat[i * k + j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            if i == j {
                assert!(sum > 0.0, "precision not SPD at diag {i}: {sum}");
                l[i * k + i] = sum.sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }
    l
}

fn log_mv_normal_precision(x: &[f64], mean: &[f64], prec: &[f64]) -> f64 {
    let k = mean.len();
    let l = cholesky_lower_2x2_or_k(k, prec);
    let mut log_det_half = 0.0;
    for i in 0..k {
        log_det_half += l[i * k + i].ln();
    }
    let mut quad = 0.0;
    for i in 0..k {
        let mut s = 0.0;
        for j in 0..k {
            s += prec[i * k + j] * (x[j] - mean[j]);
        }
        quad += (x[i] - mean[i]) * s;
    }
    #[allow(clippy::cast_precision_loss)]
    let k_f = k as f64;
    -k_f * HALF_LN_2PI + log_det_half - 0.5 * quad
}

#[test]
fn eight_schools_noncentered_direct_and_det_collapse_10_to_2_and_match_centered_and_ref() {
    let reg = ModuleRegistry::new();
    let m_cent = compile_source(EIGHT_SCHOOLS_CENTERED, &reg, None).expect("compile centered");
    let m_dir = compile_source(EIGHT_SCHOOLS_NC_DIRECT, &reg, None).expect("compile nc direct");
    let m_det = compile_source(EIGHT_SCHOOLS_NC_DET, &reg, None).expect("compile nc det");

    let p_cent = compile_plan(&m_cent, CompileOptions::default()).expect("plan centered");
    let p_dir = compile_plan(&m_dir, CompileOptions::default()).expect("plan nc direct");
    let p_det = compile_plan(&m_det, CompileOptions::default()).expect("plan nc det");

    assert_eq!(p_dir.eliminations.len(), 1);
    assert!(p_dir.eliminations[0].is_non_centered);
    assert_eq!(
        p_dir.eliminations[0].certificate.rule_id,
        RULE_LOGQUAD_NC_BLOCK_DIAG
    );
    assert_eq!(
        p_dir.eliminations[0].certificate.theorem,
        THEOREM_LOGQUAD_NC_BLOCK_DIAG
    );
    assert!(p_dir.non_centerings.is_empty());
    p_dir.replay_certificates().expect("replay direct certs");

    assert_eq!(p_det.eliminations.len(), 1);
    assert!(p_det.eliminations[0].is_non_centered);
    assert!(p_det.post_constrained.deterministic_vars.is_empty());
    assert!(p_det.non_centerings.is_empty());
    p_det.replay_certificates().expect("replay det certs");

    let y = vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
    let sigma = vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];
    let data = BoundData::new()
        .with_dim("J", 8)
        .with_reals("y", y.clone())
        .with_reals("sigma", sigma.clone());

    let post_cent = ReducedPosterior::bind(p_cent, &data).expect("bind centered");
    let post_dir = ReducedPosterior::bind(p_dir, &data).expect("bind direct");
    let post_det = ReducedPosterior::bind(p_det, &data).expect("bind det");

    assert_eq!(post_dir.layout().total_dim, 2);
    assert_eq!(post_det.layout().total_dim, 2);

    // 1. Exact marginal & gradient parity against centered Pass 4 (including extreme funnel neck tau=exp(-20)).
    for &(mu, log_tau) in &[(4.0, 1.2), (-2.5, -0.8), (7.5, -10.0), (1.0, -20.0)] {
        let q = [mu, log_tau];
        let (lp_c, g_c, _) = eval_fd(&post_cent, &q);
        let (lp_d, g_d, fd_d) = eval_fd(&post_dir, &q);
        let (lp_t, g_t, fd_t) = eval_fd(&post_det, &q);
        assert!(
            (lp_c - lp_d).abs() < 1e-12,
            "direct vs centered mismatch at {q:?}: {lp_c} vs {lp_d}"
        );
        assert!(
            (lp_c - lp_t).abs() < 1e-12,
            "det vs centered mismatch at {q:?}: {lp_c} vs {lp_t}"
        );
        for i in 0..2 {
            assert!((g_c[i] - g_d[i]).abs() < 1e-11);
            assert!((g_c[i] - g_t[i]).abs() < 1e-11);
        }
        assert_grad_parity("direct", &g_d, &fd_d, 1e-6);
        assert_grad_parity("det", &g_t, &fd_t, 1e-6);
    }

    // 2. Exact Bayes factorization against RefInterpreter at arbitrary `theta_trans` vectors.
    let mut ref_data = DataEnv::default();
    ref_data.dim_sizes.insert("J".to_owned(), 8);
    ref_data.reals.insert("y".to_owned(), y);
    ref_data.reals.insert("sigma".to_owned(), sigma);
    let q = [3.2, 0.7];
    let (theta_c, log_jac) = post_det.forward_transform(&q).expect("forward");
    let (lp_red, _, _) = eval_fd(&post_det, &q);
    let moments = post_det.conditional_moments(&q, 0).expect("cond moments");
    for shift in [-1.5, 0.0, 0.9] {
        let z_vals: Vec<f64> = (0..8)
            .map(|g| shift + 0.25 * (f64::from(g) - 3.5))
            .collect();
        let mut params = ParamEnv::default();
        params.reals.insert("mu".to_owned(), vec![theta_c[0]]);
        params.reals.insert("tau".to_owned(), vec![theta_c[1]]);
        params
            .reals
            .insert("theta_trans".to_owned(), z_vals.clone());
        let Outcome::Finite(lp_ref) =
            RefInterpreter::new(&m_det).eval_log_density(&ref_data, &params)
        else {
            panic!("ref finite");
        };
        let log_cond: f64 = z_vals
            .iter()
            .zip(&moments)
            .map(|(&z, &(m, sd))| {
                let r = (z - m) / sd;
                -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * r * r
            })
            .sum();
        let implied_marginal = lp_ref - log_cond + log_jac;
        assert!(
            (implied_marginal - lp_red).abs() < 1e-11,
            "Bayes identity failed at shift={shift}: {implied_marginal} vs {lp_red}"
        );
    }

    // 3. Exact conditional reconstruction moments for BOTH `theta_trans` AND deterministic `theta`.
    let n_mc = 16_000usize;
    let mut sum_z = [0.0; 8];
    let mut sum_z2 = [0.0; 8];
    let mut sum_t = [0.0; 8];
    for i in 0..n_mc {
        let seed = reconstruction_seed(2026, 0, i as u64);
        let draw = post_det.reconstruct(&q, seed).expect("reconstruct");
        let z = &draw.values["theta_trans"];
        let t = &draw.values["theta"];
        for g in 0..8 {
            assert!(
                (t[g] - (theta_c[0] + theta_c[1] * z[g])).abs() < 1e-12,
                "deterministic theta mismatch"
            );
            sum_z[g] += z[g];
            sum_z2[g] += z[g] * z[g];
            sum_t[g] += t[g];
        }
    }
    let nf = n_mc as f64;
    for (g, &(m_z, sd_z)) in moments.iter().enumerate() {
        let emp_m = sum_z[g] / nf;
        let emp_v = sum_z2[g] / nf - emp_m * emp_m;
        let se_m = sd_z / nf.sqrt();
        assert!(
            (emp_m - m_z).abs() < 5.0 * se_m,
            "group {g} z mean mismatch: emp={emp_m}, exact={m_z}"
        );
        assert!(
            (emp_v - sd_z * sd_z).abs() < 0.05 * (sd_z * sd_z).max(0.1),
            "group {g} z var mismatch: emp={emp_v}, exact={}",
            sd_z * sd_z
        );
        let emp_t = sum_t[g] / nf;
        let exact_t = theta_c[0] + theta_c[1] * m_z;
        assert!((emp_t - exact_t).abs() < 5.0 * theta_c[1] * se_m + 1e-9);
    }
}

#[test]
fn radon_partially_pooled_nc_collapses_88_to_3_including_empty_county() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_PP_NC, &reg, None).expect("compile radon pp nc");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    assert_eq!(plan.eliminations.len(), 1);
    assert!(plan.eliminations[0].is_non_centered);
    assert!(plan.non_centerings.is_empty());
    plan.replay_certificates().expect("replay");

    // 85 counties (county 42 deliberately empty!) -> 85 + 3 = 88D -> 3D.
    let j_dim = 85usize;
    let mut county_idx = Vec::new();
    let mut y = Vec::new();
    for g in 0..j_dim {
        if g == 42 {
            continue;
        }
        let n_g = 1 + (g % 4);
        for k in 0..n_g {
            county_idx.push(g);
            y.push(1.2 + 0.03 * (g as f64) - 0.15 * (k as f64));
        }
    }
    let n_obs = y.len();
    let data = BoundData::new()
        .with_dim("J", j_dim)
        .with_dim("N", n_obs)
        .with_indices("county_idx", &county_idx)
        .with_reals("log_radon", y.clone());

    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    assert_eq!(post.layout().total_dim, 3);

    // State order: sigma_y, sigma_alpha, mu_alpha
    let q = [-0.2, -0.6, 1.4];
    let (lp, g, fd) = eval_fd(&post, &q);
    assert_grad_parity("radon_pp_nc", &g, &fd, 1e-6);

    // Empty county 42 must have exact prior conditional (0.0, 1.0).
    let moments = post.conditional_moments(&q, 0).expect("moments");
    assert!((moments[42].0 - 0.0).abs() < 1e-15);
    assert!((moments[42].1 - 1.0).abs() < 1e-15);

    // Bayes factorization against RefInterpreter.
    let (theta_c, log_jac) = post.forward_transform(&q).expect("forward");
    let mut ref_data = DataEnv::default();
    ref_data.dim_sizes.insert("J".to_owned(), j_dim);
    ref_data.dim_sizes.insert("N".to_owned(), n_obs);
    ref_data.ints.insert(
        "county_idx".to_owned(),
        county_idx.iter().map(|&c| c as i64).collect(),
    );
    ref_data.reals.insert("log_radon".to_owned(), y);
    let z_vals: Vec<f64> = (0..j_dim).map(|g| ((g % 7) as f64 - 3.0) * 0.25).collect();
    let mut params = ParamEnv::default();
    params.reals.insert("sigma_y".to_owned(), vec![theta_c[0]]);
    params
        .reals
        .insert("sigma_alpha".to_owned(), vec![theta_c[1]]);
    params.reals.insert("mu_alpha".to_owned(), vec![theta_c[2]]);
    params.reals.insert("alpha_raw".to_owned(), z_vals.clone());
    let Outcome::Finite(lp_ref) = RefInterpreter::new(&model).eval_log_density(&ref_data, &params)
    else {
        panic!("ref finite");
    };
    let log_cond: f64 = z_vals
        .iter()
        .zip(&moments)
        .map(|(&z, &(m, sd))| {
            let r = (z - m) / sd;
            -HALF_LN_2PI - sd.ln() - 0.5 * r * r
        })
        .sum();
    assert!((lp_ref - log_cond + log_jac - lp).abs() < 1e-10);
}

#[test]
fn radon_variable_intercept_slope_nc_collapses_175_to_5_with_exact_bayes_grad_and_recon() {
    let reg = ModuleRegistry::new();
    let model = compile_source(RADON_VIS_NC, &reg, None).expect("compile radon vis nc");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan");

    assert!(plan.eliminations.is_empty());
    assert_eq!(plan.nc_mv_eliminations.len(), 1);
    assert_eq!(
        plan.nc_mv_eliminations[0].certificate.rule_id,
        RULE_LOGQUAD_NC_BLOCK_DIAG_MV
    );
    assert_eq!(
        plan.nc_mv_eliminations[0].certificate.theorem,
        THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV
    );
    assert!(plan.post_constrained.deterministic_vars.is_empty());
    assert!(plan.non_centerings.is_empty());
    plan.replay_certificates().expect("replay nc mv cert");

    // 85 counties (county 17 empty -> 85 + 85 + 5 = 175D -> 5D).
    let j_dim = 85usize;
    let mut county_idx = Vec::new();
    let mut floor = Vec::new();
    let mut y = Vec::new();
    for g in 0..j_dim {
        if g == 17 {
            continue;
        }
        let n_g = 2 + (g % 4);
        for k in 0..n_g {
            county_idx.push(g);
            let x = if (g + k) % 3 == 0 { 1.0 } else { 0.0 };
            floor.push(x);
            y.push(1.4 + 0.02 * (g as f64) - 0.65 * x + 0.1 * ((k as f64) - 1.0));
        }
    }
    let n_obs = y.len();
    let data = BoundData::new()
        .with_dim("J", j_dim)
        .with_dim("N", n_obs)
        .with_indices("county_idx", &county_idx)
        .with_reals("floor_measure", floor.clone())
        .with_reals("log_radon", y.clone());

    let post = ReducedPosterior::bind(plan, &data).expect("bind");
    assert_eq!(post.layout().total_dim, 5);

    // Test at both interior point AND extreme funnel neck (`log(sigma_alpha) = -18, log(sigma_beta) = -20`).
    for &q in &[
        [-0.3, -0.8, -0.5, 1.3, -0.6],
        [-0.2, -20.0, -18.0, 1.5, -0.7],
    ] {
        let (lp, g, fd) = eval_fd(&post, &q);
        assert_grad_parity("radon_vis_nc", &g, &fd, 1e-6);

        let (theta_c, log_jac) = post.forward_transform(&q).expect("forward");
        let moments = post
            .conditional_nc_mv_moments(&q, 0)
            .expect("nc mv moments");

        // Empty county 17 must have mean=[0, 0] and precision=I_2.
        assert!((moments[17].0[0]).abs() < 1e-14 && (moments[17].0[1]).abs() < 1e-14);
        assert!((moments[17].1[0] - 1.0).abs() < 1e-14 && (moments[17].1[3] - 1.0).abs() < 1e-14);
        assert!((moments[17].1[1]).abs() < 1e-14 && (moments[17].1[2]).abs() < 1e-14);

        // Bayes factorization against RefInterpreter at non-trivial `(alpha_raw, beta_raw)`.
        let mut ref_data = DataEnv::default();
        ref_data.dim_sizes.insert("J".to_owned(), j_dim);
        ref_data.dim_sizes.insert("N".to_owned(), n_obs);
        ref_data.ints.insert(
            "county_idx".to_owned(),
            county_idx.iter().map(|&c| c as i64).collect(),
        );
        ref_data
            .reals
            .insert("floor_measure".to_owned(), floor.clone());
        ref_data.reals.insert("log_radon".to_owned(), y.clone());

        let a_raw: Vec<f64> = (0..j_dim).map(|i| ((i % 5) as f64 - 2.0) * 0.3).collect();
        let b_raw: Vec<f64> = (0..j_dim).map(|i| ((i % 7) as f64 - 3.0) * 0.2).collect();
        let mut params = ParamEnv::default();
        params.reals.insert("sigma_y".to_owned(), vec![theta_c[0]]);
        params
            .reals
            .insert("sigma_beta".to_owned(), vec![theta_c[1]]);
        params
            .reals
            .insert("sigma_alpha".to_owned(), vec![theta_c[2]]);
        params.reals.insert("mu_alpha".to_owned(), vec![theta_c[3]]);
        params.reals.insert("mu_beta".to_owned(), vec![theta_c[4]]);
        params.reals.insert("alpha_raw".to_owned(), a_raw.clone());
        params.reals.insert("beta_raw".to_owned(), b_raw.clone());

        let Outcome::Finite(lp_ref) =
            RefInterpreter::new(&model).eval_log_density(&ref_data, &params)
        else {
            panic!("ref finite");
        };
        let log_cond: f64 = (0..j_dim)
            .map(|i| log_mv_normal_precision(&[a_raw[i], b_raw[i]], &moments[i].0, &moments[i].1))
            .sum();
        assert!(
            (lp_ref - log_cond + log_jac - lp).abs() < 1e-9,
            "MV Bayes identity failed at {q:?}: ref-cond+jac={} vs red={lp}",
            lp_ref - log_cond + log_jac
        );
    }

    // Verify joint conditional reconstruction of (alpha_raw, beta_raw) including cross-covariance
    // AND deterministic (alpha, beta) on a small 3-county instance.
    let small_data = BoundData::new()
        .with_dim("J", 3)
        .with_dim("N", 6)
        .with_indices("county_idx", &[0, 0, 1, 1, 2, 2])
        .with_reals("floor_measure", vec![0.0, 1.0, 0.2, 1.5, 0.5, 1.2])
        .with_reals("log_radon", vec![1.0, 0.2, 1.8, 0.5, 2.0, 1.1]);
    let small_plan = compile_plan(&model, CompileOptions::default()).expect("plan");
    let small_post = ReducedPosterior::bind(small_plan, &small_data).expect("bind");
    let q = [-0.4, -0.3, -0.2, 1.1, -0.5];
    let (theta_c, _) = small_post.forward_transform(&q).expect("forward");
    let moments = small_post
        .conditional_nc_mv_moments(&q, 0)
        .expect("moments");
    let n_mc = 16_000usize;
    let mut sum_a = [0.0; 3];
    let mut sum_b = [0.0; 3];
    let mut sum_ab = [0.0; 3];
    for i in 0..n_mc {
        let seed = reconstruction_seed(77, 0, i as u64);
        let draw = small_post.reconstruct(&q, seed).expect("reconstruct");
        let a_raw = &draw.values["alpha_raw"];
        let b_raw = &draw.values["beta_raw"];
        let a = &draw.values["alpha"];
        let b = &draw.values["beta"];
        for g in 0..3 {
            assert!((a[g] - (theta_c[3] + theta_c[2] * a_raw[g])).abs() < 1e-12);
            assert!((b[g] - (theta_c[4] + theta_c[1] * b_raw[g])).abs() < 1e-12);
            sum_a[g] += a_raw[g];
            sum_b[g] += b_raw[g];
            sum_ab[g] += a_raw[g] * b_raw[g];
        }
    }
    let nf = n_mc as f64;
    for g in 0..3 {
        let ma = sum_a[g] / nf;
        let mb = sum_b[g] / nf;
        let cov_ab = sum_ab[g] / nf - ma * mb;
        let p = &moments[g].1;
        let det = p[0] * p[3] - p[1] * p[2];
        let exact_cov_ab = -p[1] / det;
        assert!(
            (ma - moments[g].0[0]).abs() < 0.04,
            "group {g} alpha_raw mean mismatch: {ma} vs {}",
            moments[g].0[0]
        );
        assert!(
            (mb - moments[g].0[1]).abs() < 0.04,
            "group {g} beta_raw mean mismatch: {mb} vs {}",
            moments[g].0[1]
        );
        assert!(
            (cov_ab - exact_cov_ab).abs() < 0.04,
            "group {g} cross-cov mismatch: {cov_ab} vs {exact_cov_ab}"
        );
    }
}

#[test]
fn unconstrained_real_scale_allows_zero_and_negative_tau_in_1d_and_mv() {
    let reg = ModuleRegistry::new();
    let src_1d = r"
model unc_tau_1d[J](y: real[J], se: positive[J]) {
    mu ~ normal(0, 5)
    tau ~ normal(0, 2)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], se[g])
    }
}
";
    let m1 = compile_source(src_1d, &reg, None).expect("compile 1d");
    let p1 = compile_plan(&m1, CompileOptions::default()).expect("plan 1d");
    assert_eq!(p1.eliminations.len(), 1);
    assert!(p1.eliminations[0].is_non_centered);
    let data = BoundData::new()
        .with_dim("J", 3)
        .with_reals("y", vec![1.5, -0.8, 2.2])
        .with_reals("se", vec![0.7, 1.2, 0.9]);
    let post = ReducedPosterior::bind(p1, &data).expect("bind");
    let mut ref_data = DataEnv::default();
    ref_data.dim_sizes.insert("J".to_owned(), 3);
    ref_data.reals.insert("y".to_owned(), vec![1.5, -0.8, 2.2]);
    ref_data.reals.insert("se".to_owned(), vec![0.7, 1.2, 0.9]);

    for &q in &[[0.5, -1.7], [0.5, 0.0], [0.5, 1e-10], [0.5, 2.3]] {
        let (lp, g, fd) = eval_fd(&post, &q);
        assert_grad_parity("unc_tau_1d", &g, &fd, 1e-6);
        let moments = post.conditional_moments(&q, 0).expect("moments");
        let z_vals = vec![0.3, -0.5, 0.8];
        let mut params = ParamEnv::default();
        params.reals.insert("mu".to_owned(), vec![q[0]]);
        params.reals.insert("tau".to_owned(), vec![q[1]]);
        params.reals.insert("z".to_owned(), z_vals.clone());
        let Outcome::Finite(lp_ref) = RefInterpreter::new(&m1).eval_log_density(&ref_data, &params)
        else {
            panic!("ref finite");
        };
        let log_cond: f64 = z_vals
            .iter()
            .zip(&moments)
            .map(|(&z, &(m, sd))| {
                let r = (z - m) / sd;
                -HALF_LN_2PI - sd.ln() - 0.5 * r * r
            })
            .sum();
        assert!((lp_ref - log_cond - lp).abs() < 1e-11);
    }

    // MV with unconstrained real scales `sa` and `sb` tested at `sa = -0.8, sb = 0.0`.
    let src_mv = r"
model unc_tau_mv[N, J](g: index[J][N], x: real[N], y: real[N], se: positive[N]) {
    mu_a ~ normal(0, 5)
    mu_b ~ normal(0, 5)
    sa ~ normal(0, 2)
    sb ~ normal(0, 2)
    plate j in J {
        za[j] ~ normal(0, 1)
        zb[j] ~ normal(0, 1)
    }
    a = mu_a + sa * za
    b = mu_b + sb * zb
    plate i in N {
        observe y[i] ~ normal(a[g[i]] + x[i] * b[g[i]], se[i])
    }
}
";
    let m2 = compile_source(src_mv, &reg, None).expect("compile mv");
    let p2 = compile_plan(&m2, CompileOptions::default()).expect("plan mv");
    assert_eq!(p2.nc_mv_eliminations.len(), 1);
    let data2 = BoundData::new()
        .with_dim("J", 2)
        .with_dim("N", 4)
        .with_indices("g", &[0, 0, 1, 1])
        .with_reals("x", vec![0.0, 1.0, -0.5, 2.0])
        .with_reals("y", vec![1.0, 0.4, -0.3, 1.8])
        .with_reals("se", vec![0.5, 1.1, 0.8, 0.6]);
    let post2 = ReducedPosterior::bind(p2, &data2).expect("bind mv");
    let q2 = [0.6, -0.4, -0.8, 0.0];
    let (lp2, g2, fd2) = eval_fd(&post2, &q2);
    assert_grad_parity("unc_tau_mv", &g2, &fd2, 1e-6);

    let moments2 = post2.conditional_nc_mv_moments(&q2, 0).expect("moments mv");
    let mut ref_data2 = DataEnv::default();
    ref_data2.dim_sizes.insert("J".to_owned(), 2);
    ref_data2.dim_sizes.insert("N".to_owned(), 4);
    ref_data2.ints.insert("g".to_owned(), vec![0, 0, 1, 1]);
    ref_data2
        .reals
        .insert("x".to_owned(), vec![0.0, 1.0, -0.5, 2.0]);
    ref_data2
        .reals
        .insert("y".to_owned(), vec![1.0, 0.4, -0.3, 1.8]);
    ref_data2
        .reals
        .insert("se".to_owned(), vec![0.5, 1.1, 0.8, 0.6]);
    let za = vec![0.4, -0.7];
    let zb = vec![-0.2, 0.9];
    let mut params2 = ParamEnv::default();
    params2.reals.insert("mu_a".to_owned(), vec![q2[0]]);
    params2.reals.insert("mu_b".to_owned(), vec![q2[1]]);
    params2.reals.insert("sa".to_owned(), vec![q2[2]]);
    params2.reals.insert("sb".to_owned(), vec![q2[3]]);
    params2.reals.insert("za".to_owned(), za.clone());
    params2.reals.insert("zb".to_owned(), zb.clone());
    let Outcome::Finite(lp_ref2) = RefInterpreter::new(&m2).eval_log_density(&ref_data2, &params2)
    else {
        panic!("ref finite");
    };
    let log_cond2: f64 = (0..2)
        .map(|i| log_mv_normal_precision(&[za[i], zb[i]], &moments2[i].0, &moments2[i].1))
        .sum();
    assert!((lp_ref2 - log_cond2 - lp2).abs() < 1e-11);
}

#[test]
fn soundness_guards_refuse_leaked_refs_and_tampered_certificates() {
    let reg = ModuleRegistry::new();

    // 1. Leaked reference through deterministic `theta` into another likelihood MUST NOT eliminate.
    let leaked = r"
model leaked_nc[J](y: real[J], w: int[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
    }
    theta = mu + tau * z
    plate g in J {
        observe y[g] ~ normal(theta[g], 1.0)
        observe w[g] ~ bernoulli_logit(theta[g])
    }
}
";
    let m_leak = compile_source(leaked, &reg, None).expect("compile leaked");
    let p_leak = compile_plan(&m_leak, CompileOptions::default()).expect("plan leaked");
    assert!(p_leak.eliminations.is_empty());
    assert!(p_leak.nc_mv_eliminations.is_empty());

    // 2. Mismatched scale index `se[h[i]]` vs mean `alpha[g[i]]` MUST NOT eliminate.
    let bad_scale = r"
model bad_scale_nc[G, N](g: index[G][N], h: index[G][N], se: positive[G], y: real[N]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate j in G {
        z[j] ~ normal(0, 1)
    }
    alpha = mu + tau * z
    plate i in N {
        observe y[i] ~ normal(alpha[g[i]], se[h[i]])
    }
}
";
    let m_bad = compile_source(bad_scale, &reg, None).expect("compile bad scale");
    let p_bad = compile_plan(&m_bad, CompileOptions::default()).expect("plan bad scale");
    assert!(p_bad.eliminations.is_empty());

    // 3. Tampered 1D non-centered certificate: keeping dead deterministic `theta` in `post` MUST fail TCB.
    let m_det = compile_source(EIGHT_SCHOOLS_NC_DET, &reg, None).expect("compile det");
    let p_det = compile_plan(&m_det, CompileOptions::default()).expect("plan det");
    let elim = &p_det.eliminations[0];
    let CertWitness::LogQuadNonCenteredBlockDiag(mut w) = elim.certificate.witness.clone() else {
        panic!("expected 1D nc witness");
    };
    let mut bad_post = elim.rewrite.post.clone();
    bad_post.deterministic_vars = p_det.pre_density.deterministic_vars.clone();
    w.pruned_det_vars.clear();
    let forged = RewriteCertificate::seal(
        RULE_LOGQUAD_NC_BLOCK_DIAG,
        THEOREM_LOGQUAD_NC_BLOCK_DIAG,
        p_det.pre_density.model_hash,
        p_det.pre_density.content_hash(),
        bad_post.content_hash(),
        CertWitness::LogQuadNonCenteredBlockDiag(w),
    );
    assert!(
        matches!(
            verify_certificate(&p_det.pre_density, &bad_post, &forged),
            Err(CertError::LeakedVariableReference(_))
        ),
        "TCB must reject dangling deterministic variable referencing eliminated var"
    );

    // 4. Tampered MV certificate: swapping term order MUST fail TCB.
    let m_mv = compile_source(RADON_VIS_NC, &reg, None).expect("compile mv");
    let p_mv = compile_plan(&m_mv, CompileOptions::default()).expect("plan mv");
    let nc_mv = &p_mv.nc_mv_eliminations[0];
    let CertWitness::LogQuadNonCenteredBlockDiagMv(mut w_mv) = nc_mv.certificate.witness.clone()
    else {
        panic!("expected mv nc witness");
    };
    w_mv.terms.swap(0, 1);
    let forged_mv = RewriteCertificate::seal(
        RULE_LOGQUAD_NC_BLOCK_DIAG_MV,
        THEOREM_LOGQUAD_NC_BLOCK_DIAG_MV,
        p_mv.pre_density.model_hash,
        p_mv.pre_density.content_hash(),
        nc_mv.rewrite.post.content_hash(),
        CertWitness::LogQuadNonCenteredBlockDiagMv(w_mv),
    );
    assert!(
        verify_certificate(&p_mv.pre_density, &nc_mv.rewrite.post, &forged_mv).is_err(),
        "TCB must reject swapped MV terms"
    );
}

#[test]
fn hybrid_general_path_with_nc_mv_and_extra_potential_matches_ref_and_fd() {
    let reg = ModuleRegistry::new();
    let src = r"
model hybrid_nc_mv[N, J](g: index[J][N], x: real[N], y: real[N]) {
    sigma_y: positive ~ half_normal(1)
    sigma_a: positive ~ half_normal(1)
    sigma_b: positive ~ half_normal(1)
    mu_a ~ normal(0, 5)
    mu_b ~ normal(0, 5)
    potential(mu_a, mu_b) += -0.25 * (mu_a - mu_b) * (mu_a - mu_b)
    plate j in J {
        za[j] ~ normal(0, 1)
        zb[j] ~ normal(0, 1)
    }
    a = mu_a + sigma_a * za
    b = mu_b + sigma_b * zb
    plate i in N {
        observe y[i] ~ normal(a[g[i]] + x[i] * b[g[i]], sigma_y)
    }
}
";
    let model = compile_source(src, &reg, None).expect("compile hybrid");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan hybrid");
    assert_eq!(plan.nc_mv_eliminations.len(), 1);
    plan.replay_certificates().expect("replay");

    let data = BoundData::new()
        .with_dim("J", 3)
        .with_dim("N", 6)
        .with_indices("g", &[0, 0, 1, 1, 2, 2])
        .with_reals("x", vec![0.0, 1.0, -1.0, 0.5, 2.0, -0.5])
        .with_reals("y", vec![1.0, 0.4, 2.1, 1.3, -0.4, 0.8]);
    let post = ReducedPosterior::bind(plan, &data).expect("bind hybrid via general path");
    assert_eq!(post.layout().total_dim, 5);

    let q = [-0.2, -0.5, -0.3, 0.9, -0.4];
    let (lp, g, fd) = eval_fd(&post, &q);
    assert_grad_parity("hybrid_nc_mv", &g, &fd, 1e-6);

    let (theta_c, log_jac) = post.forward_transform(&q).expect("forward");
    let moments = post.conditional_nc_mv_moments(&q, 0).expect("moments");
    let mut ref_data = DataEnv::default();
    ref_data.dim_sizes.insert("J".to_owned(), 3);
    ref_data.dim_sizes.insert("N".to_owned(), 6);
    ref_data.ints.insert("g".to_owned(), vec![0, 0, 1, 1, 2, 2]);
    ref_data
        .reals
        .insert("x".to_owned(), vec![0.0, 1.0, -1.0, 0.5, 2.0, -0.5]);
    ref_data
        .reals
        .insert("y".to_owned(), vec![1.0, 0.4, 2.1, 1.3, -0.4, 0.8]);
    let za = vec![0.3, -0.4, 0.2];
    let zb = vec![-0.1, 0.5, -0.6];
    let mut params = ParamEnv::default();
    params.reals.insert("sigma_y".to_owned(), vec![theta_c[0]]);
    params.reals.insert("sigma_a".to_owned(), vec![theta_c[1]]);
    params.reals.insert("sigma_b".to_owned(), vec![theta_c[2]]);
    params.reals.insert("mu_a".to_owned(), vec![theta_c[3]]);
    params.reals.insert("mu_b".to_owned(), vec![theta_c[4]]);
    params.reals.insert("za".to_owned(), za.clone());
    params.reals.insert("zb".to_owned(), zb.clone());
    let Outcome::Finite(lp_ref) = RefInterpreter::new(&model).eval_log_density(&ref_data, &params)
    else {
        panic!("ref finite");
    };
    let log_cond: f64 = (0..3)
        .map(|i| log_mv_normal_precision(&[za[i], zb[i]], &moments[i].0, &moments[i].1))
        .sum();
    assert!((lp_ref - log_cond + log_jac - lp).abs() < 1e-10);
}

#[test]
fn replay_and_bind_reject_tampered_pass4_wrappers_scalar_and_mv() {
    use numenomics_cert::{
        KERNEL_LOGQUAD_COND_LINEAR, KERNEL_LOGQUAD_COND_PREC, KERNEL_LOGQUAD_MV_COND_LINEAR,
        KERNEL_LOGQUAD_MV_COND_PREC, KERNEL_LOGQUAD_NC_COND_LINEAR, KERNEL_LOGQUAD_NC_COND_PREC,
        KERNEL_LOGQUAD_NC_MV_COND_LINEAR, KERNEL_LOGQUAD_NC_MV_COND_PREC, RULE_LOGQUAD_BLOCK_DIAG,
        RULE_LOGQUAD_BLOCK_DIAG_MV, THEOREM_LOGQUAD_BLOCK_DIAG, THEOREM_LOGQUAD_BLOCK_DIAG_MV,
    };
    use numenomics_model::{ExprKind, KernelKind, LinOp};

    let reg = ModuleRegistry::new();

    // 1. Centered 1D wrapper tampering (`prior_sd` mutated from `tau` to `obs_sd`, or `is_non_centered` flipped).
    let centered_1d = r"
model centered_1d[J](y: real[J], sigma: positive[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        alpha[g] ~ normal(mu, tau)
        observe y[g] ~ normal(alpha[g], sigma[g])
    }
}
";
    let m_c1 = compile_source(centered_1d, &reg, None).expect("compile centered 1d");
    let p_c1 = compile_plan(&m_c1, CompileOptions::default()).expect("plan centered 1d");
    assert_eq!(p_c1.eliminations.len(), 1);
    assert!(!p_c1.eliminations[0].is_non_centered);
    let data_1d = BoundData::new()
        .with_dim("J", 2)
        .with_reals("y", vec![3.0, -1.0])
        .with_reals("sigma", vec![1.0, 1.0]);

    let mut bad_c1_sd = p_c1.clone();
    bad_c1_sd.eliminations[0].prior_sd = bad_c1_sd.eliminations[0].prior_mean;
    assert!(
        bad_c1_sd.replay_certificates().is_err(),
        "replay_certificates must reject tampered centered 1D prior_sd"
    );
    assert!(
        ReducedPosterior::bind(bad_c1_sd, &data_1d).is_err(),
        "ReducedPosterior::bind must reject tampered centered 1D prior_sd"
    );

    let mut bad_c1_flag = p_c1.clone();
    bad_c1_flag.eliminations[0].is_non_centered = true;
    assert!(bad_c1_flag.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_c1_flag, &data_1d).is_err());

    // Verify centered 1D reconstruction metadata uses certified precision/linear kernels.
    let c1_elim = &p_c1.eliminations[0];
    let CertWitness::LogQuadBlockDiag(w_c1) = &c1_elim.certificate.witness else {
        panic!("expected centered 1D witness");
    };
    let KernelKind::GaussianConditional {
        eliminated,
        precision: LinOp::BlockDiag { dim, block },
        linear,
    } = &c1_elim.rewrite.reconstruct.kind
    else {
        panic!("expected GaussianConditional centered 1D reconstruction kernel");
    };
    assert_eq!(eliminated.as_slice(), &[w_c1.eliminated_var]);
    assert_eq!(*dim, w_c1.plate_dim);
    assert_eq!(*linear, w_c1.reconstruct_linear);
    let LinOp::Diag { diag, .. } = block.as_ref() else {
        panic!("expected Diag inner block");
    };
    assert_eq!(*diag, w_c1.reconstruct_precision);
    assert!(matches!(
        &c1_elim.rewrite.post.exprs.get(*diag).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_COND_PREC && args.len() == 2
    ));
    assert!(matches!(
        &c1_elim.rewrite.post.exprs.get(*linear).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_COND_LINEAR && args.len() == 4
    ));

    // Tamper centered 1D reconstruction kernel (`linear` pointing at raw `prior_mean`): MUST reject!
    let mut bad_c1_recon = p_c1.clone();
    let bogus_c1_lin = bad_c1_recon.eliminations[0].prior_mean;
    if let KernelKind::GaussianConditional { linear, .. } =
        &mut bad_c1_recon.eliminations[0].rewrite.reconstruct.kind
    {
        *linear = bogus_c1_lin;
    }
    assert!(bad_c1_recon.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_c1_recon, &data_1d).is_err());

    // Forged centered 1D certificate whose witness points `reconstruct_linear` at raw `prior_mean`: MUST fail TCB!
    let mut forged_c1_w = w_c1.clone();
    forged_c1_w.reconstruct_linear = w_c1.prior_mean;
    let forged_c1_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG,
        THEOREM_LOGQUAD_BLOCK_DIAG,
        p_c1.pre_density.model_hash,
        p_c1.pre_density.content_hash(),
        c1_elim.rewrite.post.content_hash(),
        CertWitness::LogQuadBlockDiag(forged_c1_w),
    );
    assert!(
        verify_certificate(&p_c1.pre_density, &c1_elim.rewrite.post, &forged_c1_cert).is_err(),
        "TCB must reject centered 1D certificate with uncertified reconstruct_linear"
    );

    // 2. Non-centered 1D wrapper tampering (`prior_sd` mutated, e.g. from `2` to `1`, or reconstruct kernel altered).
    let nc_1d = r"
model nc_const_1d[J](y: real[J]) {
    mu ~ normal(0, 5)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + 2.0 * z[g], 1.0)
    }
}
";
    let m_nc1 = compile_source(nc_1d, &reg, None).expect("compile nc 1d");
    let p_nc1 = compile_plan(&m_nc1, CompileOptions::default()).expect("plan nc 1d");
    assert_eq!(p_nc1.eliminations.len(), 1);
    assert!(p_nc1.eliminations[0].is_non_centered);
    let data_nc1 = BoundData::new().with_dim("J", 1).with_reals("y", vec![3.0]);

    // Verify truthful reconstruction metadata (`P_g = 1 + tau^2 / sigma^2`, `b_g = tau*(y-mu)/sigma^2`).
    let elim = &p_nc1.eliminations[0];
    let CertWitness::LogQuadNonCenteredBlockDiag(w1) = &elim.certificate.witness else {
        panic!("expected 1D nc witness");
    };
    let KernelKind::GaussianConditional {
        eliminated,
        precision: LinOp::BlockDiag { dim, block },
        linear,
    } = &elim.rewrite.reconstruct.kind
    else {
        panic!("expected GaussianConditional reconstruction kernel");
    };
    assert_eq!(eliminated.as_slice(), &[w1.eliminated_var]);
    assert_eq!(*dim, w1.plate_dim);
    assert_eq!(*linear, w1.reconstruct_linear);
    let LinOp::Diag { diag, .. } = block.as_ref() else {
        panic!("expected Diag inner block");
    };
    assert_eq!(*diag, w1.reconstruct_precision);
    assert!(matches!(
        &elim.rewrite.post.exprs.get(*diag).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_NC_COND_PREC && args.len() == 2
    ));
    assert!(matches!(
        &elim.rewrite.post.exprs.get(*linear).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_NC_COND_LINEAR && args.len() == 4
    ));

    // Also verify exact numerical conditional moments at mu=0, tau=2, sigma=1, y=3 -> P=5, b=6 (mean=6/5, var=1/5).
    let post_nc1 = ReducedPosterior::bind(p_nc1.clone(), &data_nc1).expect("bind nc 1d");
    let mom_nc1 = post_nc1.conditional_moments(&[0.0], 0).expect("moments");
    let prec_num = 1.0 / (mom_nc1[0].1 * mom_nc1[0].1);
    let lin_num = mom_nc1[0].0 * prec_num;
    assert!((prec_num - 5.0).abs() < 1e-12, "prec={prec_num} != 5.0");
    assert!((lin_num - 6.0).abs() < 1e-12, "lin={lin_num} != 6.0");

    // Tamper `prior_sd` from `2.0` to `obs_sd` (`1.0`): BOTH replay and bind MUST reject!
    let mut bad_nc1_sd = p_nc1.clone();
    bad_nc1_sd.eliminations[0].prior_sd = bad_nc1_sd.eliminations[0].obs_sd;
    assert!(
        bad_nc1_sd.replay_certificates().is_err(),
        "replay_certificates must reject tampered NC 1D prior_sd"
    );
    assert!(
        ReducedPosterior::bind(bad_nc1_sd, &data_nc1).is_err(),
        "ReducedPosterior::bind must reject tampered NC 1D prior_sd"
    );

    // Coordinated tampering of BOTH `elim.prior_sd` AND `w.prior_sd` inside the unsealed
    // witness MUST also be rejected by `ReducedPosterior::bind` (certificate digest/replay)!
    let mut coord_nc1 = p_nc1.clone();
    let bogus_sd = coord_nc1.eliminations[0].obs_sd;
    coord_nc1.eliminations[0].prior_sd = bogus_sd;
    if let CertWitness::LogQuadNonCenteredBlockDiag(w) =
        &mut coord_nc1.eliminations[0].certificate.witness
    {
        w.prior_sd = Some(bogus_sd);
    }
    assert!(
        ReducedPosterior::bind(coord_nc1, &data_nc1).is_err(),
        "ReducedPosterior::bind must reject coordinated wrapper + witness tampering"
    );

    // Tamper reconstruction kernel linear term to placeholder `prior_mean`: MUST reject!
    let mut bad_nc1_recon = p_nc1.clone();
    let bogus_lin = bad_nc1_recon.eliminations[0].prior_mean;
    if let KernelKind::GaussianConditional { linear, .. } =
        &mut bad_nc1_recon.eliminations[0].rewrite.reconstruct.kind
    {
        *linear = bogus_lin;
    }
    assert!(bad_nc1_recon.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_nc1_recon, &data_nc1).is_err());

    // 3. Centered MV wrapper tampering (`obs_sigma_var` or `design_name` mutated).
    let centered_mv = r"
model centered_mv[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2.0)
    sigma: positive ~ half_normal(1)
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, diag(tau) @ l_omega)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";
    let m_cmv = compile_source(centered_mv, &reg, None).expect("compile centered mv");
    let p_cmv = compile_plan(&m_cmv, CompileOptions::default()).expect("plan centered mv");
    assert_eq!(p_cmv.mv_eliminations.len(), 1);
    let data_cmv = BoundData::new()
        .with_dim("Group", 2)
        .with_dim("K", 2)
        .with_dim("Obs", 4)
        .with_indices("group", &[0, 0, 1, 1])
        .with_reals("X", vec![1.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0, 0.5])
        .with_reals("y", vec![1.0, 2.0, 0.0, 1.5]);

    let mut bad_cmv_tau = p_cmv.clone();
    bad_cmv_tau.mv_eliminations[0].prior_tau_var = None;
    assert!(bad_cmv_tau.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_cmv_tau, &data_cmv).is_err());

    let mut bad_cmv_design = p_cmv.clone();
    bad_cmv_design.mv_eliminations[0].design_name = "y".to_owned();
    assert!(bad_cmv_design.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_cmv_design, &data_cmv).is_err());

    // Verify centered MV reconstruction metadata uses certified precision/linear kernels.
    let cmv_elim = &p_cmv.mv_eliminations[0];
    let CertWitness::LogQuadBlockDiagMv(w_cmv) = &cmv_elim.certificate.witness else {
        panic!("expected centered MV witness");
    };
    let KernelKind::GaussianConditional {
        eliminated,
        precision: LinOp::BlockDiag { dim, block },
        linear,
    } = &cmv_elim.rewrite.reconstruct.kind
    else {
        panic!("expected GaussianConditional centered MV reconstruction kernel");
    };
    assert_eq!(eliminated.as_slice(), &[w_cmv.eliminated_var]);
    assert_eq!(*dim, w_cmv.group_dim);
    assert_eq!(*linear, w_cmv.reconstruct_linear);
    let LinOp::Dense { matrix, .. } = block.as_ref() else {
        panic!("expected Dense inner block for centered MV reconstruction");
    };
    assert_eq!(*matrix, w_cmv.reconstruct_precision);
    assert!(matches!(
        &cmv_elim.rewrite.post.exprs.get(*matrix).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_MV_COND_PREC && args.len() == 5
    ));
    assert!(matches!(
        &cmv_elim.rewrite.post.exprs.get(*linear).unwrap().kind,
        ExprKind::Call { kernel, args } if kernel.0 == KERNEL_LOGQUAD_MV_COND_LINEAR && args.len() == 7
    ));

    // Tamper centered MV reconstruction kernel (`linear` swapped with `reconstruct_precision`): MUST reject!
    let mut bad_cmv_recon = p_cmv.clone();
    if let KernelKind::GaussianConditional { linear, .. } =
        &mut bad_cmv_recon.mv_eliminations[0].rewrite.reconstruct.kind
    {
        *linear = w_cmv.reconstruct_precision;
    }
    assert!(bad_cmv_recon.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_cmv_recon, &data_cmv).is_err());

    // Forged centered MV certificate swapping reconstruct_precision/reconstruct_linear: MUST fail TCB!
    let mut forged_cmv_w = w_cmv.clone();
    forged_cmv_w.reconstruct_precision = w_cmv.reconstruct_linear;
    let forged_cmv_cert = RewriteCertificate::seal(
        RULE_LOGQUAD_BLOCK_DIAG_MV,
        THEOREM_LOGQUAD_BLOCK_DIAG_MV,
        p_cmv.pre_density.model_hash,
        p_cmv.pre_density.content_hash(),
        cmv_elim.rewrite.post.content_hash(),
        CertWitness::LogQuadBlockDiagMv(forged_cmv_w),
    );
    assert!(
        verify_certificate(&p_cmv.pre_density, &cmv_elim.rewrite.post, &forged_cmv_cert).is_err(),
        "TCB must reject centered MV certificate with swapped reconstruct_precision"
    );

    // 4. Non-centered MV wrapper tampering (`terms[0].prior_sd` mutated, or reconstruct metadata altered).
    let m_ncmv = compile_source(RADON_VIS_NC, &reg, None).expect("compile nc mv");
    let p_ncmv = compile_plan(&m_ncmv, CompileOptions::default()).expect("plan nc mv");
    assert_eq!(p_ncmv.nc_mv_eliminations.len(), 1);
    let nc_mv = &p_ncmv.nc_mv_eliminations[0];
    let CertWitness::LogQuadNonCenteredBlockDiagMv(w_mv) = &nc_mv.certificate.witness else {
        panic!("expected mv nc witness");
    };
    let KernelKind::GaussianConditional {
        eliminated,
        precision: LinOp::BlockDiag { dim, block },
        linear,
    } = &nc_mv.rewrite.reconstruct.kind
    else {
        panic!("expected GaussianConditional mv reconstruction kernel");
    };
    assert_eq!(eliminated.len(), 2);
    assert_eq!(*dim, w_mv.group_dim);
    assert_eq!(*linear, w_mv.reconstruct_linear);
    let LinOp::Dense { matrix, .. } = block.as_ref() else {
        panic!("expected Dense inner block for MV reconstruction");
    };
    assert_eq!(*matrix, w_mv.reconstruct_precision);
    assert!(matches!(
        &nc_mv.rewrite.post.exprs.get(*matrix).unwrap().kind,
        ExprKind::Call { kernel, .. } if kernel.0 == KERNEL_LOGQUAD_NC_MV_COND_PREC
    ));
    assert!(matches!(
        &nc_mv.rewrite.post.exprs.get(*linear).unwrap().kind,
        ExprKind::Call { kernel, .. } if kernel.0 == KERNEL_LOGQUAD_NC_MV_COND_LINEAR
    ));

    let data_ncmv = BoundData::new()
        .with_dim("J", 2)
        .with_dim("N", 4)
        .with_indices("county_idx", &[0, 0, 1, 1])
        .with_reals("floor_measure", vec![0.0, 1.0, 0.5, 1.5])
        .with_reals("log_radon", vec![1.0, 0.4, 1.2, 0.8]);

    let mut bad_ncmv_sd = p_ncmv.clone();
    bad_ncmv_sd.nc_mv_eliminations[0].terms[0].prior_sd = None;
    assert!(bad_ncmv_sd.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_ncmv_sd, &data_ncmv).is_err());

    let mut bad_ncmv_recon = p_ncmv.clone();
    let bogus_mv_lin = bad_ncmv_recon.nc_mv_eliminations[0].obs_sd;
    if let KernelKind::GaussianConditional { linear, .. } = &mut bad_ncmv_recon.nc_mv_eliminations
        [0]
    .rewrite
    .reconstruct
    .kind
    {
        *linear = bogus_mv_lin;
    }
    assert!(bad_ncmv_recon.replay_certificates().is_err());
    assert!(ReducedPosterior::bind(bad_ncmv_recon, &data_ncmv).is_err());
}

#[test]
fn pass4_nc_cleanly_declines_nonlinear_modifiers_latent_scale_and_extra_z_uses() {
    let reg = ModuleRegistry::new();

    // 1. Nonlinear use of deterministic `alpha` (`exp(alpha[g])`).
    let nonlinear_src = r"
model nc_nonlinear[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
    }
    alpha = mu + tau * z
    plate g in J {
        observe y[g] ~ normal(exp(alpha[g]), 1.0)
    }
}
";
    let m_nl = compile_source(nonlinear_src, &reg, None).expect("compile nonlinear");
    let p_nl = compile_plan(&m_nl, CompileOptions::default()).expect("plan nonlinear");
    assert!(
        p_nl.eliminations.is_empty() && p_nl.nc_mv_eliminations.is_empty(),
        "nonlinear alpha usage must not trigger Pass 4 NC"
    );

    // 2. Modified prior or observation (`trunc`, `weight`, `cens`).
    let mod_cases = [
        r"
model nc_trunc_obs[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], 1.0) | trunc(-5.0, 5.0)
    }
}
",
        r"
model nc_weight_obs[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], 1.0) | weight(0.5)
    }
}
",
        r"
model nc_cens_obs[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], 1.0) | cens(0.0, 5.0)
    }
}
",
        r"
model nc_weight_prior[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1) | weight(0.5)
        observe y[g] ~ normal(mu + tau * z[g], 1.0)
    }
}
",
    ];
    for (idx, src) in mod_cases.iter().enumerate() {
        let m = compile_source(src, &reg, None).expect("compile modifier case");
        let p = compile_plan(&m, CompileOptions::default()).expect("plan modifier case");
        assert!(
            p.eliminations.is_empty() && p.nc_mv_eliminations.is_empty(),
            "modifier case {idx} must not trigger Pass 4 NC"
        );
    }

    // 3. Latent-dependent observation scale (`exp(z[g])` or `exp(alpha[g])`).
    let latent_scale_src = r"
model nc_latent_scale[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
        observe y[g] ~ normal(mu + tau * z[g], exp(z[g]))
    }
}
";
    let m_ls = compile_source(latent_scale_src, &reg, None).expect("compile latent scale");
    let p_ls = compile_plan(&m_ls, CompileOptions::default()).expect("plan latent scale");
    assert!(
        p_ls.eliminations.is_empty() && p_ls.nc_mv_eliminations.is_empty(),
        "latent-dependent obs scale must not trigger Pass 4 NC"
    );

    // 4. Extra direct use of `z` outside the affine deterministic (extra potential on `z`).
    let extra_z_src = r"
model nc_extra_z[J](y: real[J]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(2)
    plate g in J {
        z[g] ~ normal(0, 1)
        potential(z) += -0.1 * z[g] * z[g]
    }
    alpha = mu + tau * z
    plate g in J {
        observe y[g] ~ normal(alpha[g], 1.0)
    }
}
";
    let m_ez = compile_source(extra_z_src, &reg, None).expect("compile extra z");
    let p_ez = compile_plan(&m_ez, CompileOptions::default()).expect("plan extra z");
    assert!(
        p_ez.eliminations.is_empty() && p_ez.nc_mv_eliminations.is_empty(),
        "extra direct use of z outside affine deterministic must not trigger Pass 4 NC"
    );
}

#[test]
fn rosetta_stone_11_gmm_skips_pass4_on_latent_finite_index_issue_249() {
    let reg = ModuleRegistry::new();
    let gmm_src = r"
model gmm[Obs, K](y: real[Obs]) {
    w: simplex[K] ~ dirichlet(ones(K))
    plate k in K {
        mu[k] ~ normal(0, 5)
    }
    sigma: positive ~ exponential(1)
    plate i in Obs {
        z[i]: finite[K] ~ categorical(w)
        observe y[i] ~ normal(mu[z[i]], sigma)
    }
}
";
    let model = compile_source(gmm_src, &reg, None).expect("compile Rosetta Stone #11 GMM");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile GMM plan");
    assert!(
        plan.eliminations.is_empty()
            && plan.mv_eliminations.is_empty()
            && plan.nc_mv_eliminations.is_empty(),
        "Pass 4 must NOT fire on latent finite[K] index z[i]: decisions = {:?}",
        plan.decisions
    );
    assert!(
        !plan
            .decisions
            .iter()
            .any(|d| d.pass == 2 && d.rule.0 == "sufficient_stats"),
        "Pass 2 sufficient_stats must NOT fire on latent finite[K] index z[i]"
    );
    plan.replay_certificates()
        .expect("GMM plan certificates must replay cleanly");

    let mut data = BoundData::default();
    data.dim_sizes.insert("Obs".into(), 5);
    data.dim_sizes.insert("K".into(), 2);
    data.reals
        .insert("y".into(), vec![-2.0, -1.8, 2.1, 1.9, 2.3]);
    let err = ReducedPosterior::bind(plan, &data)
        .expect_err("un-marginalized finite latent z must be rejected cleanly");
    assert!(
        err.contains("un-marginalized discrete finite latent `z`"),
        "expected clean un-marginalized discrete error, got: {err}"
    );
}
