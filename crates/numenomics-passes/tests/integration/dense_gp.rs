//! Pass 4 dense GP scaffolding tests (`Numenomics/numenomics#186`):
//! - `.num` twin fixtures (centered `mv_normal`, centered `mv_normal_chol`, non-centered `f = mu + L @ z`,
//!   indexed/masked/heteroscedastic, general linear operator `H @ f`, and non-diagonal `mv_normal` noise)
//! - Exact marginal log-density `N(y | a + H mu, H K H^T + R)` + conditional factorization parity
//!   against `numenomics-ref` to `< 1e-12`
//! - Exact Matheron conditional reconstruction law (algebraic pushforward covariance to `< 1e-12` +
//!   Monte Carlo sample moments) and analytical RBF marginal gradient finite-difference parity
//! - Comprehensive negative controls verifying explicit `DenseGpDeclineReason` diagnostics
//! - Strict soundness gate: `enable_dense_gp: false` default invariance & `PlanCache` isolation

use numenomics_core::simd::cholesky_in_place;
use numenomics_model::{
    DecisionStatus, DistFamily, GpKernel, KernelKind, Model, Posterior, PsdStatus,
};
use numenomics_passes::dense_gp::math::{
    exact_dense_gp_factorization, matheron_pushforward_covariance, matheron_sample, mv_normal_logp,
    rbf_covariance_1d, rbf_marginal_grad_1d,
};
use numenomics_passes::{
    BoundData, CertError, CompileOptions, DenseGpCertDeclineReason, DenseGpDeclineReason,
    DenseGpObsIndex, DenseGpObsKind, DenseGpPriorForm, PlanCache, RULE_DENSE_GP_MARGINAL,
    ReconstructScratch, ReducedPosterior, ReducedScratch, THEOREM_DENSE_GP_MARGINAL,
    analyze_dense_gp, compile_plan,
};
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeSet;
use std::f64::consts::PI;

const FIXTURE_GP_RBF_CENTERED: &str = include_str!("../fixtures/gp_rbf_centered.num");
const FIXTURE_GP_CHOL_CENTERED: &str = include_str!("../fixtures/gp_chol_centered.num");
const FIXTURE_GP_CHOL_NONCENTERED: &str = include_str!("../fixtures/gp_chol_noncentered.num");
const FIXTURE_GP_INDEXED_HETERO: &str = include_str!("../fixtures/gp_indexed_heteroscedastic.num");

fn parse_model(src: &str, entry: &str) -> Model {
    compile_source(src, &ModuleRegistry::new(), Some(entry))
        .unwrap_or_else(|e| panic!("failed to compile `{entry}`: {e:?}"))
}

fn expect_single_decline(src: &str, entry: &str) -> DenseGpDeclineReason {
    let model = parse_model(src, entry);
    let analysis = analyze_dense_gp(&model.to_constrained_density());
    assert!(
        analysis.matches.is_empty(),
        "expected `{entry}` to decline, but matched: {:?}",
        analysis.matches
    );
    assert_eq!(
        analysis.declines.len(),
        1,
        "expected exactly 1 decline for `{entry}`, got: {:?}",
        analysis.declines
    );
    analysis.declines[0].reason.clone()
}

fn dep_names(model: &Model, ids: &BTreeSet<numenomics_model::VarId>) -> BTreeSet<String> {
    ids.iter()
        .map(|&id| {
            model
                .var(id)
                .map_or_else(|| format!("var_{}", id.0), |v| v.name.clone())
        })
        .collect()
}

fn identity_matrix(n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}

fn diag_matrix(d: &[f64]) -> Vec<f64> {
    let n = d.len();
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        out[i * n + i] = d[i];
    }
    out
}

fn half_normal_logp(x: f64, sigma: f64) -> f64 {
    assert!(x > 0.0 && sigma > 0.0);
    (2.0_f64 / PI).sqrt().ln() - sigma.ln() - 0.5 * (x / sigma).powi(2)
}

fn exponential_logp(x: f64, rate: f64) -> f64 {
    assert!(x > 0.0 && rate > 0.0);
    rate.ln() - rate * x
}

fn normal_logp(x: f64, mu: f64, sigma: f64) -> f64 {
    assert!(sigma > 0.0);
    -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * ((x - mu) / sigma).powi(2)
}

fn mat_mul_square_lt_transpose(n: usize, l: &[f64]) -> Vec<f64> {
    let mut k = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            for p in 0..=j.min(i) {
                s += l[i * n + p] * l[j * n + p];
            }
            k[i * n + j] = s;
            k[j * n + i] = s;
        }
    }
    k
}

struct DetRng(u64);

impl DetRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn next_unit(&mut self) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let u = ((self.next_u64() >> 11) as f64 + 0.5) / ((1u64 << 53) as f64);
        u
    }

    fn next_std_normal(&mut self) -> f64 {
        let u1 = self.next_unit();
        let u2 = self.next_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

// ============================================================================
// 1. POSITIVE MATCH + EXACT MARGINAL / MATHERON / REF PARITY TESTS
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn dense_gp_centered_rbf_fixture_matches_with_exact_marginal_matheron_and_grad_parity() {
    let model = parse_model(FIXTURE_GP_RBF_CENTERED, "gp_rbf_centered");
    let density = model.to_constrained_density();

    let analysis = analyze_dense_gp(&density);
    assert!(
        analysis.declines.is_empty(),
        "unexpected declines: {:?}",
        analysis.declines
    );
    assert_eq!(analysis.matches.len(), 1);
    let matched = &analysis.matches[0];

    assert_eq!(matched.latent_name, "f");
    assert_eq!(matched.latent_dim_name, "N");
    assert_eq!(matched.latent_alias, None);
    assert_eq!(matched.obs_sites.len(), 1);
    assert_eq!(matched.captured_factors.len(), 2); // prior on f + obs on y
    assert_eq!(matched.surviving_factors.len(), 3); // priors on alpha, ell, sigma

    let DenseGpPriorForm::CenteredCovariance { kernel_summary, .. } = &matched.prior else {
        panic!("expected CenteredCovariance, got {:?}", matched.prior);
    };
    assert_eq!(kernel_summary.kernels, vec![GpKernel::Rbf]);
    assert!(kernel_summary.has_additive_positive_jitter);
    assert_eq!(kernel_summary.psd_status, PsdStatus::GuaranteedPd);

    let site = &matched.obs_sites[0];
    assert_eq!(site.obs_var_name, "y");
    assert!(
        site.offsets.is_empty(),
        "expected zero offsets: {:?}",
        site.offsets
    );
    assert!(site.scale.is_none());
    assert!(!site.negate_scale);
    assert!(matches!(
        site.kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::DirectPlate,
            is_heteroscedastic: false,
            missing_mask: None,
            ..
        }
    ));

    assert_eq!(
        dep_names(&model, &matched.hyperparameter_deps),
        BTreeSet::from(["alpha".into(), "ell".into(), "sigma".into()])
    );
    assert_eq!(
        dep_names(&model, &matched.data_deps),
        BTreeSet::from(["x".into(), "y".into()])
    );

    // Exact marginal + conditional factorization parity against `RefInterpreter` at off-mean `f`.
    let inputs = vec![-1.5, -0.7, 0.0, 0.6, 1.3, 2.1];
    let obs_y = vec![0.4, -0.2, 0.9, 1.1, 0.3, -0.5];
    let dim = inputs.len();
    let alpha = 1.35;
    let ell = 0.85;
    let sigma = 0.42;
    let jitter = 1e-6;
    let f_test = vec![0.75, -0.45, 0.62, 1.41, -0.18, -0.83];

    let k0 = rbf_covariance_1d(&inputs, alpha, ell, jitter);
    let mut chol_k0 = k0.clone();
    cholesky_in_place(&mut chol_k0, dim).expect("K0 PD");
    let h_eye = identity_matrix(dim);
    let r_diag = diag_matrix(&vec![sigma * sigma; dim]);
    let chol_r = diag_matrix(&vec![sigma; dim]);
    let zeros = vec![0.0; dim];

    let fact = exact_dense_gp_factorization(dim, dim, &zeros, &k0, &zeros, &h_eye, &r_diag, &obs_y)
        .expect("exact factorization");
    let cond_lp =
        mv_normal_logp(&f_test, &fact.posterior_mean, &fact.posterior_cov).expect("cond logp");
    let hyper_lp =
        half_normal_logp(alpha, 2.0) + half_normal_logp(ell, 2.0) + exponential_logp(sigma, 1.0);

    let data = DataEnv::new()
        .with_dim("N", dim)
        .with_reals("x", inputs.clone())
        .with_reals("y", obs_y.clone());
    let params = ParamEnv::new()
        .with_real("alpha", alpha)
        .with_real("ell", ell)
        .with_real("sigma", sigma)
        .with_reals("f", f_test);
    let ref_joint = RefInterpreter::new(&model)
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("ref finite");

    let reconstructed_joint = hyper_lp + fact.marginal_logp + cond_lp;
    assert!(
        (ref_joint - reconstructed_joint).abs() < 1e-12,
        "joint factorization mismatch: ref={ref_joint:.15}, marg+cond+hyper={reconstructed_joint:.15}, diff={:.3e}",
        (ref_joint - reconstructed_joint).abs()
    );

    // Exact Matheron pushforward covariance algebraic identity: (I - GH) K (I - GH)^T + G R G^T == Sigma_post.
    let push_cov = matheron_pushforward_covariance(&fact, &k0, &h_eye, &r_diag);
    for idx in 0..(dim * dim) {
        assert!(
            (push_cov[idx] - fact.posterior_cov[idx]).abs() < 1e-12,
            "Matheron pushforward cov mismatch at {idx}: got {}, expected {}",
            push_cov[idx],
            fact.posterior_cov[idx]
        );
    }

    // Deterministic Monte Carlo verification of Matheron draws (mean + covariance).
    let draws = 20_000usize;
    let mut rng = DetRng(0x5eed_1860_cafe_u64);
    let mut sum_f = vec![0.0_f64; dim];
    let mut sum_ff = vec![0.0_f64; dim * dim];
    for _ in 0..draws {
        let eps_f: Vec<f64> = (0..dim).map(|_| rng.next_std_normal()).collect();
        let eps_y: Vec<f64> = (0..dim).map(|_| rng.next_std_normal()).collect();
        let f_draw = matheron_sample(
            &fact, &zeros, &chol_k0, &zeros, &h_eye, &chol_r, &obs_y, &eps_f, &eps_y,
        )
        .expect("matheron sample");
        for row in 0..dim {
            sum_f[row] += f_draw[row];
            for col in 0..dim {
                sum_ff[row * dim + col] += f_draw[row] * f_draw[col];
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let inv_d = 1.0 / (draws as f64);
    let emp_mean: Vec<f64> = sum_f.iter().map(|&s| s * inv_d).collect();
    for row in 0..dim {
        assert!(
            (emp_mean[row] - fact.posterior_mean[row]).abs() < 0.025,
            "Matheron MC mean[{row}] mismatch: emp={}, exact={}",
            emp_mean[row],
            fact.posterior_mean[row]
        );
        for col in 0..dim {
            let emp_cov = sum_ff[row * dim + col] * inv_d - emp_mean[row] * emp_mean[col];
            assert!(
                (emp_cov - fact.posterior_cov[row * dim + col]).abs() < 0.025,
                "Matheron MC cov[{row},{col}] mismatch: emp={emp_cov}, exact={}",
                fact.posterior_cov[row * dim + col]
            );
        }
    }

    // Analytical RBF marginal gradient parity vs central finite differences (Astra Audit §4.1).
    let (ga, gl, gs) =
        rbf_marginal_grad_1d(&inputs, &obs_y, alpha, ell, jitter, sigma).expect("grad");
    let eps = 1e-6;
    let eval_marg = |a_val: f64, l_val: f64, s_val: f64| {
        let k_loc = rbf_covariance_1d(&inputs, a_val, l_val, jitter);
        let r_loc = diag_matrix(&vec![s_val * s_val; dim]);
        exact_dense_gp_factorization(dim, dim, &zeros, &k_loc, &zeros, &h_eye, &r_loc, &obs_y)
            .expect("fact")
            .marginal_logp
    };
    let fd_a =
        (eval_marg(alpha + eps, ell, sigma) - eval_marg(alpha - eps, ell, sigma)) / (2.0 * eps);
    let fd_l =
        (eval_marg(alpha, ell + eps, sigma) - eval_marg(alpha, ell - eps, sigma)) / (2.0 * eps);
    let fd_s =
        (eval_marg(alpha, ell, sigma + eps) - eval_marg(alpha, ell, sigma - eps)) / (2.0 * eps);
    assert!((ga - fd_a).abs() < 1e-7, "d/d_alpha: {ga} vs {fd_a}");
    assert!((gl - fd_l).abs() < 1e-7, "d/d_ell: {gl} vs {fd_l}");
    assert!((gs - fd_s).abs() < 1e-7, "d/d_sigma: {gs} vs {fd_s}");
}

#[test]
#[allow(clippy::too_many_lines)]
fn dense_gp_centered_and_noncentered_cholesky_twins_match_with_exact_jacobian_and_ref_parity() {
    let m_centered = parse_model(FIXTURE_GP_CHOL_CENTERED, "gp_chol_centered");
    let m_noncentered = parse_model(FIXTURE_GP_CHOL_NONCENTERED, "gp_chol_noncentered");

    let centered_analysis = analyze_dense_gp(&m_centered.to_constrained_density());
    let noncentered_analysis = analyze_dense_gp(&m_noncentered.to_constrained_density());

    assert!(
        centered_analysis.declines.is_empty(),
        "centered declines: {:?}",
        centered_analysis.declines
    );
    assert!(
        noncentered_analysis.declines.is_empty(),
        "noncentered declines: {:?}",
        noncentered_analysis.declines
    );
    assert_eq!(centered_analysis.matches.len(), 1);
    assert_eq!(noncentered_analysis.matches.len(), 1);

    let mc = &centered_analysis.matches[0];
    let mnc = &noncentered_analysis.matches[0];

    // Verify centered Cholesky structural metadata.
    assert_eq!(mc.latent_name, "f");
    assert_eq!(mc.latent_alias, None);
    assert!(matches!(
        mc.prior,
        DenseGpPriorForm::CenteredCholesky { .. }
    ));
    assert!(matches!(
        mc.obs_sites[0].kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::DirectPlate,
            is_heteroscedastic: true,
            missing_mask: None,
            ..
        }
    ));
    assert_eq!(mc.obs_sites[0].offsets.len(), 1);
    assert_eq!(
        dep_names(&m_centered, &mc.hyperparameter_deps),
        BTreeSet::from(["mu".into(), "alpha".into(), "a".into()])
    );
    assert_eq!(
        dep_names(&m_centered, &mc.data_deps),
        BTreeSet::from(["l_unit".into(), "se".into(), "y".into()])
    );

    // Verify non-centered Cholesky structural metadata.
    assert_eq!(mnc.latent_name, "z");
    assert!(mnc.latent_alias.is_some());
    assert_eq!(
        m_noncentered.var(mnc.latent_alias.unwrap()).unwrap().name,
        "f"
    );
    assert!(matches!(
        mnc.prior,
        DenseGpPriorForm::NonCenteredCholesky {
            mean: Some(_),
            latent_alias: Some(_),
            ..
        }
    ));
    assert!(matches!(
        mnc.obs_sites[0].kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::DirectPlate,
            is_heteroscedastic: true,
            missing_mask: None,
            ..
        }
    ));
    assert_eq!(
        dep_names(&m_noncentered, &mnc.hyperparameter_deps),
        BTreeSet::from(["mu".into(), "alpha".into(), "a".into()])
    );
    assert_eq!(
        dep_names(&m_noncentered, &mnc.data_deps),
        BTreeSet::from(["l_unit".into(), "se".into(), "y".into()])
    );

    // Twin numerical parity against `RefInterpreter` to < 1e-12!
    let inputs = vec![-1.2, -0.3, 0.5, 1.4, 2.0];
    let dim = inputs.len();
    let k_unit = rbf_covariance_1d(&inputs, 1.0, 0.9, 1e-5);
    let mut l_unit = k_unit;
    cholesky_in_place(&mut l_unit, dim).expect("L_unit PD");
    let se = vec![0.25, 0.40, 0.30, 0.55, 0.20];
    let obs_y = vec![0.9, -0.1, 0.4, 1.3, 0.2];

    let mu = 0.35;
    let alpha = 1.4;
    let a_val = -0.25;
    let std_z = vec![0.6, -0.9, 0.25, 1.15, -0.4];

    // l_cov = alpha * l_unit, f = mu + l_cov @ z
    let l_cov: Vec<f64> = l_unit.iter().map(|&v| alpha * v).collect();
    let k_cov = mat_mul_square_lt_transpose(dim, &l_cov);
    let mut latent_f = vec![mu; dim];
    for row in 0..dim {
        for col in 0..=row {
            latent_f[row] += l_cov[row * dim + col] * std_z[col];
        }
    }
    let log_det_l_cov: f64 = (0..dim).map(|idx| l_cov[idx * dim + idx].ln()).sum();

    let data = DataEnv::new()
        .with_dim("N", dim)
        .with_reals("l_unit", l_unit)
        .with_reals("se", se.clone())
        .with_reals("y", obs_y.clone());
    let centered_params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("alpha", alpha)
        .with_real("a", a_val)
        .with_reals("f", latent_f.clone());
    let noncentered_params = ParamEnv::new()
        .with_real("mu", mu)
        .with_real("alpha", alpha)
        .with_real("a", a_val)
        .with_reals("z", std_z);

    let centered_lp = RefInterpreter::new(&m_centered)
        .eval_log_density(&data, &centered_params)
        .as_finite()
        .expect("centered finite");
    let noncentered_lp = RefInterpreter::new(&m_noncentered)
        .eval_log_density(&data, &noncentered_params)
        .as_finite()
        .expect("noncentered finite");

    // Change-of-variables Jacobian twin parity: log p_c(theta, mu + L z) + log|det L| == log p_nc(theta, z).
    assert!(
        ((centered_lp + log_det_l_cov) - noncentered_lp).abs() < 1e-12,
        "twin Jacobian parity mismatch: centered_lp+log|L|={}, noncentered_lp={}",
        centered_lp + log_det_l_cov,
        noncentered_lp
    );

    // Exact marginal + conditional factorization parity for BOTH centered `f` and non-centered `z`.
    let mu_vec = vec![mu; dim];
    let a_vec = vec![a_val; dim];
    let h_eye = identity_matrix(dim);
    let r_diag = diag_matrix(&se.iter().map(|s| s * s).collect::<Vec<_>>());
    let fact =
        exact_dense_gp_factorization(dim, dim, &mu_vec, &k_cov, &a_vec, &h_eye, &r_diag, &obs_y)
            .expect("exact factorization");
    let hyper_lp =
        normal_logp(mu, 0.0, 2.0) + half_normal_logp(alpha, 2.0) + normal_logp(a_val, 0.0, 2.0);
    let cond_latent_f_lp =
        mv_normal_logp(&latent_f, &fact.posterior_mean, &fact.posterior_cov).expect("cond f");
    assert!(
        (centered_lp - (hyper_lp + fact.marginal_logp + cond_latent_f_lp)).abs() < 1e-12,
        "centered marginal+cond mismatch"
    );

    // Non-centered conditional law: z | y ~ N(L^{-1} (mu_post - mu), L^{-1} Sigma_post L^{-T}),
    // so log p(z | y) == log p(f | y) + log|det L|.
    let cond_std_z_lp = cond_latent_f_lp + log_det_l_cov;
    assert!(
        (noncentered_lp - (hyper_lp + fact.marginal_logp + cond_std_z_lp)).abs() < 1e-12,
        "noncentered marginal+cond mismatch"
    );

    let push_cov = matheron_pushforward_covariance(&fact, &k_cov, &h_eye, &r_diag);
    for idx in 0..(dim * dim) {
        assert!((push_cov[idx] - fact.posterior_cov[idx]).abs() < 1e-12);
    }
}

#[test]
fn dense_gp_indexed_masked_heteroscedastic_fixture_matches_with_ref_parity() {
    let model = parse_model(FIXTURE_GP_INDEXED_HETERO, "gp_indexed_heteroscedastic");
    let analysis = analyze_dense_gp(&model.to_constrained_density());

    assert!(analysis.declines.is_empty(), "{:?}", analysis.declines);
    assert_eq!(analysis.matches.len(), 1);
    let matched = &analysis.matches[0];
    assert_eq!(matched.latent_name, "f");
    assert_eq!(matched.latent_dim_name, "Grid");
    assert_eq!(matched.obs_sites.len(), 1);
    assert!(matches!(
        matched.obs_sites[0].kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::IndexedMap { .. },
            is_heteroscedastic: true,
            missing_mask: Some(_),
            ..
        }
    ));
    assert_eq!(
        dep_names(&model, &matched.hyperparameter_deps),
        BTreeSet::from(["alpha".into(), "ell".into()])
    );

    // Exact marginal parity dropping masked observations (`is_missing[i] == true`).
    let inputs = vec![-1.0, 0.0, 1.0, 2.0];
    let grid = inputs.len();
    let idx = vec![0usize, 1, 1, 2, 3, 3];
    let offset_a = vec![0.1, -0.2, 0.3, 0.0, -0.1, 0.2];
    let se = vec![0.3, 0.5, 0.25, 0.4, 0.35, 0.6];
    let is_missing = vec![false, false, true, false, false, true];
    let obs_y = vec![0.5, -0.1, f64::NAN, 0.8, 0.2, f64::NAN];

    let alpha = 1.2;
    let ell = 1.1;
    let f_test = vec![0.3, -0.5, 0.7, 0.1];

    // Build H, a, R, y over the active (non-missing) rows only.
    let active: Vec<usize> = (0..idx.len()).filter(|&i| !is_missing[i]).collect();
    let m_obs = active.len();
    let mut h_sel = vec![0.0_f64; m_obs * grid];
    let mut a_act = Vec::with_capacity(m_obs);
    let mut y_act = Vec::with_capacity(m_obs);
    let mut var_act = Vec::with_capacity(m_obs);
    for (row, &i) in active.iter().enumerate() {
        h_sel[row * grid + idx[i]] = 1.0;
        a_act.push(offset_a[i]);
        y_act.push(obs_y[i]);
        var_act.push(se[i] * se[i]);
    }
    let k0 = rbf_covariance_1d(&inputs, alpha, ell, 1e-6);
    let r_diag = diag_matrix(&var_act);
    let zeros = vec![0.0; grid];

    let fact =
        exact_dense_gp_factorization(grid, m_obs, &zeros, &k0, &a_act, &h_sel, &r_diag, &y_act)
            .expect("exact masked factorization");
    let cond_lp =
        mv_normal_logp(&f_test, &fact.posterior_mean, &fact.posterior_cov).expect("cond lp");
    let hyper_lp = half_normal_logp(alpha, 2.0) + half_normal_logp(ell, 2.0);

    let data = DataEnv::new()
        .with_dim("Grid", grid)
        .with_dim("Obs", idx.len())
        .with_reals("x", inputs)
        .with_indices("idx", &idx)
        .with_reals("offset_a", offset_a)
        .with_reals("se", se)
        .with_bools("is_missing", &is_missing)
        .with_reals("y", obs_y);
    let params = ParamEnv::new()
        .with_real("alpha", alpha)
        .with_real("ell", ell)
        .with_reals("f", f_test);

    let ref_joint = RefInterpreter::new(&model)
        .eval_log_density(&data, &params)
        .as_finite()
        .expect("ref finite with NaN masked");
    assert!(
        (ref_joint - (hyper_lp + fact.marginal_logp + cond_lp)).abs() < 1e-12,
        "indexed masked GP parity mismatch: ref={ref_joint}, exact={}",
        hyper_lp + fact.marginal_logp + cond_lp
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn dense_gp_linear_projection_h_and_nondiagonal_mv_normal_obs_match_with_ref_parity() {
    // (A) Plated scalar normal with linear operator `(H @ f)[i]`
    let src_h = r"
model gp_linear_h[Grid, Obs](x: real[Grid], H: real[Obs, Grid], a: real[Obs], y: real[Obs]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, Grid)
    f: real[Grid] ~ mv_normal(zeros(Grid), k_cov)
    pred = a + H @ f
    plate i in Obs {
        observe y[i] ~ normal(pred[i], sigma)
    }
}
";
    let model_h = parse_model(src_h, "gp_linear_h");
    let analysis_h = analyze_dense_gp(&model_h.to_constrained_density());
    assert!(analysis_h.declines.is_empty(), "{:?}", analysis_h.declines);
    assert_eq!(analysis_h.matches.len(), 1);
    assert!(matches!(
        analysis_h.matches[0].obs_sites[0].kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::LinearProjection { .. },
            is_heteroscedastic: false,
            ..
        }
    ));

    let inputs = vec![-1.0, 0.0, 1.0];
    let h_mat = vec![0.5, 0.5, 0.0, 0.0, 0.4, 0.6, 1.0, -0.5, 0.2, 0.2, 0.3, 0.5];
    let offset_a = vec![0.1, -0.2, 0.3, 0.0];
    let obs_y = vec![0.4, -0.3, 0.8, 0.2];
    let alpha = 1.1;
    let ell = 0.9;
    let sigma = 0.35;
    let f_test = vec![0.5, -0.2, 0.7];
    let k0 = rbf_covariance_1d(&inputs, alpha, ell, 1e-6);
    let r_diag = diag_matrix(&[sigma * sigma; 4]);
    let fact =
        exact_dense_gp_factorization(3, 4, &[0.0; 3], &k0, &offset_a, &h_mat, &r_diag, &obs_y)
            .expect("exact H@f factorization");
    let cond_lp = mv_normal_logp(&f_test, &fact.posterior_mean, &fact.posterior_cov).unwrap();
    let hyper_lp =
        half_normal_logp(alpha, 2.0) + half_normal_logp(ell, 2.0) + exponential_logp(sigma, 1.0);
    let ref_h = RefInterpreter::new(&model_h)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("Grid", 3)
                .with_dim("Obs", 4)
                .with_reals("x", inputs.clone())
                .with_reals("H", h_mat.clone())
                .with_reals("a", offset_a.clone())
                .with_reals("y", obs_y.clone()),
            &ParamEnv::new()
                .with_real("alpha", alpha)
                .with_real("ell", ell)
                .with_real("sigma", sigma)
                .with_reals("f", f_test.clone()),
        )
        .as_finite()
        .expect("ref H@f finite");
    assert!((ref_h - (hyper_lp + fact.marginal_logp + cond_lp)).abs() < 1e-12);

    // (B) Non-diagonal multivariate Gaussian observation noise `y ~ mv_normal(a + H @ f, R)`
    let src_mv = r"
model gp_nondiag_obs[Grid, Obs](
    x: real[Grid],
    H: real[Obs, Grid],
    a: real[Obs],
    R: real[Obs, Obs],
    y: real[Obs]
) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, Grid)
    f: real[Grid] ~ mv_normal(zeros(Grid), k_cov)
    observe y ~ mv_normal(a + H @ f, R)
}
";
    let model_mv = parse_model(src_mv, "gp_nondiag_obs");
    let analysis_mv = analyze_dense_gp(&model_mv.to_constrained_density());
    assert!(
        analysis_mv.declines.is_empty(),
        "{:?}",
        analysis_mv.declines
    );
    assert_eq!(analysis_mv.matches.len(), 1);
    assert!(matches!(
        analysis_mv.matches[0].obs_sites[0].kind,
        DenseGpObsKind::MultivariateNormal {
            design_expr: Some(_),
            is_cholesky: false,
            ..
        }
    ));

    // Correlated SPD observation noise matrix R (4 x 4).
    let r_nondiag = vec![
        0.25, 0.08, 0.03, 0.01, 0.08, 0.30, 0.06, 0.02, 0.03, 0.06, 0.20, 0.05, 0.01, 0.02, 0.05,
        0.28,
    ];
    let fact_mv =
        exact_dense_gp_factorization(3, 4, &[0.0; 3], &k0, &offset_a, &h_mat, &r_nondiag, &obs_y)
            .expect("exact nondiag factorization");
    let cond_mv = mv_normal_logp(&f_test, &fact_mv.posterior_mean, &fact_mv.posterior_cov).unwrap();
    let hyper_mv = half_normal_logp(alpha, 2.0) + half_normal_logp(ell, 2.0);
    let ref_mv = RefInterpreter::new(&model_mv)
        .eval_log_density(
            &DataEnv::new()
                .with_dim("Grid", 3)
                .with_dim("Obs", 4)
                .with_reals("x", inputs)
                .with_reals("H", h_mat.clone())
                .with_reals("a", offset_a)
                .with_reals("R", r_nondiag.clone())
                .with_reals("y", obs_y),
            &ParamEnv::new()
                .with_real("alpha", alpha)
                .with_real("ell", ell)
                .with_reals("f", f_test),
        )
        .as_finite()
        .expect("ref nondiag finite");
    assert!((ref_mv - (hyper_mv + fact_mv.marginal_logp + cond_mv)).abs() < 1e-12);

    let push_mv = matheron_pushforward_covariance(&fact_mv, &k0, &h_mat, &r_nondiag);
    for idx in 0..9 {
        assert!((push_mv[idx] - fact_mv.posterior_cov[idx]).abs() < 1e-12);
    }
}

// ============================================================================
// 2. NEGATIVE-CONTROL TESTS (ALL MUST DECLINE CLEANLY WITH EXPLICIT REASONS)
// ============================================================================

#[test]
fn dense_gp_declines_non_gaussian_observations() {
    let src_bern = r"
model gp_bernoulli[N](x: real[N], y: int[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ bernoulli_logit(f[i])
    }
}
";
    assert!(matches!(
        expect_single_decline(src_bern, "gp_bernoulli"),
        DenseGpDeclineReason::NonGaussianObservation {
            family: DistFamily::BernoulliLogit,
            ..
        }
    ));

    let src_pois = r"
model gp_poisson[N](x: real[N], y: int[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ poisson_log(f[i])
    }
}
";
    assert!(matches!(
        expect_single_decline(src_pois, "gp_poisson"),
        DenseGpDeclineReason::NonGaussianObservation {
            family: DistFamily::PoissonLog,
            ..
        }
    ));
}

#[test]
fn dense_gp_declines_nonlinear_observation_mean() {
    let src_exp = r"
model gp_exp_mean[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(exp(f[i]), sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_exp, "gp_exp_mean"),
        DenseGpDeclineReason::NonlinearObservationMean { .. }
    ));

    let src_sq = r"
model gp_sq_mean[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(square(f[i]), sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_sq, "gp_sq_mean"),
        DenseGpDeclineReason::NonlinearObservationMean { .. }
    ));
}

#[test]
fn dense_gp_declines_latent_dependent_observation_noise() {
    let src_centered = r"
model gp_hetero_latent_sigma[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], exp(f[i]))
    }
}
";
    assert!(matches!(
        expect_single_decline(src_centered, "gp_hetero_latent_sigma"),
        DenseGpDeclineReason::LatentDependentObsNoise { .. }
    ));

    let src_nc = r"
model gp_nc_latent_sigma[N](l_unit: real[N, N], y: real[N]) {
    z: real[N] ~ normal(0.0, 1.0)
    f = l_unit @ z
    plate i in N {
        observe y[i] ~ normal(0.0, softplus(f[i]))
    }
}
";
    assert!(matches!(
        expect_single_decline(src_nc, "gp_nc_latent_sigma"),
        DenseGpDeclineReason::LatentDependentObsNoise { .. }
    ));
}

#[test]
fn dense_gp_declines_cyclic_covariance_or_cholesky() {
    let src_cyclic_k = r"
model gp_cyclic_k[N](y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    f: real[N] ~ mv_normal(zeros(N), rbf(f, alpha, ell) + diag(1e-6, N))
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_cyclic_k, "gp_cyclic_k"),
        DenseGpDeclineReason::CyclicPriorDependency { .. }
    ));

    let src_cyclic_nc = r"
model gp_cyclic_nc[N](y: real[N]) {
    sigma: positive ~ exponential(1.0)
    z: real[N] ~ normal(0.0, 1.0)
    l_bad = diag(exp(z))
    f = l_bad @ z
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_cyclic_nc, "gp_cyclic_nc"),
        DenseGpDeclineReason::CyclicPriorDependency { .. }
    ));
}

#[test]
fn dense_gp_declines_leaked_latent_factor() {
    let src_potential = r"
model gp_leaked_potential[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    potential(f) += -0.1 * sum(f ^ 2)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_potential, "gp_leaked_potential"),
        DenseGpDeclineReason::LeakedIntoUncapturedFactor { .. }
    ));

    let src_secondary = r"
model gp_leaked_secondary_obs[N](x: real[N], y: real[N], y2: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
        observe y2[i] ~ student_t(3.0, f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_secondary, "gp_leaked_secondary_obs"),
        DenseGpDeclineReason::NonGaussianObservation {
            family: DistFamily::StudentT,
            ..
        }
    ));
}

#[test]
fn dense_gp_declines_bounded_or_truncated_latent_support() {
    let src_pos_cov = r"
model gp_positive_f[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: positive[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_pos_cov, "gp_positive_f"),
        DenseGpDeclineReason::NonRealLatentSupport { .. }
    ));

    let src_pos_chol = r"
model gp_positive_chol[N](l_unit: real[N, N], y: real[N]) {
    sigma: positive ~ exponential(1.0)
    f: positive[N] ~ mv_normal_chol(zeros(N), l_unit)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_pos_chol, "gp_positive_chol"),
        DenseGpDeclineReason::NonRealLatentSupport { .. }
    ));

    let src_pos_nc = r"
model gp_positive_nc[N](l_unit: real[N, N], y: real[N]) {
    sigma: positive ~ exponential(1.0)
    z: positive[N] ~ normal(0.0, 1.0)
    f = l_unit @ z
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_pos_nc, "gp_positive_nc"),
        DenseGpDeclineReason::NonRealLatentSupport { .. }
    ));
}

#[test]
fn dense_gp_declines_nonpositive_scale_unsupported_modifier_and_missing_obs() {
    let src_unconstrained_sigma = r"
model gp_bad_sigma[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma ~ normal(1.0, 0.5)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_unconstrained_sigma, "gp_bad_sigma"),
        DenseGpDeclineReason::NonPositiveObsNoise { .. }
    ));

    let src_weighted = r"
model gp_weighted_obs[N](x: real[N], w: positive[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma) | weight(w[i])
    }
}
";
    assert!(matches!(
        expect_single_decline(src_weighted, "gp_weighted_obs"),
        DenseGpDeclineReason::UnsupportedObsModifier { .. }
    ));

    let src_no_obs = r"
model gp_prior_only[N](x: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
}
";
    assert_eq!(
        expect_single_decline(src_no_obs, "gp_prior_only"),
        DenseGpDeclineReason::MissingObservationSite
    );
}

// ============================================================================
// 3. CERTIFIED SOUNDNESS GATE, DEFAULT COMPILATION, AND CACHE ISOLATION
// ============================================================================

#[test]
fn dense_gp_certified_by_default_and_togglable_in_compile_plan_and_cache() {
    let default_opts = CompileOptions::default();
    assert!(
        default_opts.enable_dense_gp,
        "enable_dense_gp MUST default to true for models passing the 5-point Lean certifier"
    );

    let model = parse_model(FIXTURE_GP_RBF_CENTERED, "gp_rbf_centered");

    // Default compilation on certified RBF+jitter model: eliminates f (N+3 -> 3),
    // emits Proved CertWitness::DenseGp + Tono positivity receipt, and replays cleanly!
    let plan_default = compile_plan(&model, default_opts).expect("default compile");
    assert_eq!(plan_default.dense_gp_eliminations.len(), 1);
    assert_eq!(plan_default.dense_gp_cert_declines.len(), 0);
    assert_eq!(plan_default.dense_gp_analysis.declines.len(), 0);
    assert!(
        plan_default
            .post_constrained
            .state_vars
            .iter()
            .all(|v| v.name != "f"),
        "certified compile must eliminate f"
    );
    assert!(
        plan_default.decisions.iter().any(|d| {
            d.rule.0 == RULE_DENSE_GP_MARGINAL
                && d.status == DecisionStatus::Fired
                && d.reason.contains("cert=Proved@")
        }),
        "certified compile must log Fired Proved decision: {:?}",
        plan_default.decisions
    );
    assert_eq!(
        plan_default.dense_gp_eliminations[0].certificate.theorem,
        THEOREM_DENSE_GP_MARGINAL
    );
    plan_default
        .replay_certificates()
        .expect("certified dense GP plan certificates replay cleanly");

    // Opt-out mode (`enable_dense_gp: false`): zero dense GP eliminations, zero decisions,
    // `f` remains in `post_constrained.state_vars`.
    let disabled_opts = default_opts.with_dense_gp(false);
    let plan_disabled = compile_plan(&model, disabled_opts).expect("disabled compile");
    assert_eq!(plan_disabled.dense_gp_eliminations.len(), 0);
    assert_eq!(plan_disabled.dense_gp_analysis.matches.len(), 0);
    assert!(
        plan_disabled
            .decisions
            .iter()
            .all(|d| d.rule.0 != RULE_DENSE_GP_MARGINAL),
        "disabled compile must emit zero dense GP decisions"
    );
    assert!(
        plan_disabled
            .post_constrained
            .state_vars
            .iter()
            .any(|v| v.name == "f"),
        "disabled compile must not eliminate f"
    );
    assert_ne!(
        plan_default.post_constrained.content_hash(),
        plan_disabled.post_constrained.content_hash(),
        "certified elimination must transform post_constrained density"
    );
    plan_disabled
        .replay_certificates()
        .expect("disabled plan certificates replay cleanly");

    // PlanCache MUST distinguish `enable_dense_gp: true` from `enable_dense_gp: false`.
    let mut cache = PlanCache::new();
    let cached_default = cache
        .get_or_compile(&model, default_opts)
        .expect("cache default");
    let cached_disabled = cache
        .get_or_compile(&model, disabled_opts)
        .expect("cache disabled");
    assert_eq!(
        cache.misses(),
        2,
        "cache must not alias enable_dense_gp flags"
    );
    assert_eq!(cached_default.dense_gp_eliminations.len(), 1);
    assert_eq!(cached_disabled.dense_gp_eliminations.len(), 0);
}

#[test]
fn dense_gp_inline_noncentered_and_dot_projection_and_duplicate_inputs_n1_parity() {
    // Inline non-centered `(l_cov @ z)[i]` (no deterministic alias)
    let src_inline_nc = r"
model gp_inline_nc[N](l_unit: real[N, N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    l_cov = alpha * l_unit
    z: real[N] ~ normal(0.0, 1.0)
    plate i in N {
        observe y[i] ~ normal((l_cov @ z)[i], sigma)
    }
}
";
    let m_inc = parse_model(src_inline_nc, "gp_inline_nc");
    let a_inc = analyze_dense_gp(&m_inc.to_constrained_density());
    assert!(a_inc.declines.is_empty(), "{:?}", a_inc.declines);
    assert_eq!(a_inc.matches.len(), 1);
    assert!(matches!(
        a_inc.matches[0].prior,
        DenseGpPriorForm::NonCenteredCholesky {
            latent_alias: None,
            ..
        }
    ));

    // Row-wise `dot(H[i], f)` observation
    let src_dot = r"
model gp_dot_h[Grid, Obs](x: real[Grid], H: real[Obs, Grid], y: real[Obs]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, Grid)
    f: real[Grid] ~ mv_normal(zeros(Grid), k_cov)
    plate i in Obs {
        observe y[i] ~ normal(dot(H[i], f), sigma)
    }
}
";
    let m_dot = parse_model(src_dot, "gp_dot_h");
    let a_dot = analyze_dense_gp(&m_dot.to_constrained_density());
    assert!(a_dot.declines.is_empty(), "{:?}", a_dot.declines);
    assert_eq!(a_dot.matches.len(), 1);
    assert!(matches!(
        a_dot.matches[0].obs_sites[0].kind,
        DenseGpObsKind::ScalarNormal {
            obs_index: DenseGpObsIndex::LinearProjection { .. },
            ..
        }
    ));

    // Edge cases from Issue #186: n = 1 AND duplicate inputs with positive jitter
    let model = parse_model(FIXTURE_GP_RBF_CENTERED, "gp_rbf_centered");
    for (inputs, obs_y, f_test, tol_rel) in [
        (vec![0.42], vec![1.25], vec![0.8], 1e-12),
        // Duplicate inputs with jitter=1e-6 have kappa(K_0) ~ alpha^2 / jitter ~ 1.4e6,
        // so IEEE-754 f64 Cholesky parity is O(kappa * eps_mach) ~ 1e-10 relative.
        (
            vec![0.0, 0.0, 1.5, 1.5],
            vec![0.2, 0.4, -0.5, -0.3],
            vec![0.1, 0.15, -0.4, -0.35],
            1e-9,
        ),
    ] {
        let dim = inputs.len();
        let (alpha, ell, sigma, jitter) = (1.2, 0.7, 0.35, 1e-6);
        let k0 = rbf_covariance_1d(&inputs, alpha, ell, jitter);
        let h_eye = identity_matrix(dim);
        let r_diag = diag_matrix(&vec![sigma * sigma; dim]);
        let zeros = vec![0.0; dim];
        let fact =
            exact_dense_gp_factorization(dim, dim, &zeros, &k0, &zeros, &h_eye, &r_diag, &obs_y)
                .expect("edge-case factorization");
        let cond_lp =
            mv_normal_logp(&f_test, &fact.posterior_mean, &fact.posterior_cov).expect("cond lp");
        let hyper_lp = half_normal_logp(alpha, 2.0)
            + half_normal_logp(ell, 2.0)
            + exponential_logp(sigma, 1.0);
        let ref_lp = RefInterpreter::new(&model)
            .eval_log_density(
                &DataEnv::new()
                    .with_dim("N", dim)
                    .with_reals("x", inputs)
                    .with_reals("y", obs_y),
                &ParamEnv::new()
                    .with_real("alpha", alpha)
                    .with_real("ell", ell)
                    .with_real("sigma", sigma)
                    .with_reals("f", f_test),
            )
            .as_finite()
            .expect("ref finite");
        let reconstructed = hyper_lp + fact.marginal_logp + cond_lp;
        let abs_err = (ref_lp - reconstructed).abs();
        let rel_err = abs_err / ref_lp.abs().max(1.0);
        assert!(
            rel_err < tol_rel,
            "edge-case n={dim} parity mismatch: ref={ref_lp:.15}, exact={reconstructed:.15}, abs={abs_err:.3e}, rel={rel_err:.3e}"
        );
    }
}

#[test]
fn dense_gp_declines_secondary_latent_child_and_ignores_non_gp_models() {
    // Secondary latent factor consuming `f` (`eta[i] ~ normal(f[i], tau)`) -> LeakedIntoUncapturedFactor
    let src_secondary_latent = r"
model gp_secondary_latent[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    tau: positive ~ exponential(1.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        eta[i] ~ normal(f[i], tau)
        observe y[i] ~ normal(f[i] + eta[i], sigma)
    }
}
";
    assert!(matches!(
        expect_single_decline(src_secondary_latent, "gp_secondary_latent"),
        DenseGpDeclineReason::LeakedIntoUncapturedFactor { .. }
    ));

    // Non-GP models (already-marginalized GP & eight schools) must produce zero matches and zero declines.
    let src_already_marg = r"
model already_marg_gp[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    cov = rbf(x, alpha, ell) + diag(sigma ^ 2 + 1e-6, N)
    observe y ~ mv_normal(zeros(N), cov)
}
";
    let marg_model = parse_model(src_already_marg, "already_marg_gp");
    let marg_analysis = analyze_dense_gp(&marg_model.to_constrained_density());
    assert_eq!(marg_analysis.matches.len(), 0);
    assert_eq!(marg_analysis.declines.len(), 0);

    let src_schools = r"
model schools[School](y: real[School], se: positive[School]) {
    mu ~ normal(0.0, 5.0)
    tau: positive ~ half_normal(5.0)
    plate g in School {
        theta[g] ~ normal(mu, tau)
        observe y[g] ~ normal(theta[g], se[g])
    }
}
";
    let schools_model = parse_model(src_schools, "schools");
    let schools_analysis = analyze_dense_gp(&schools_model.to_constrained_density());
    assert_eq!(schools_analysis.matches.len(), 0);
    assert_eq!(schools_analysis.declines.len(), 0);
}

// ============================================================================
// 4. PHASE 2 MANDATORY 5-POINT LEAN CONTRACT & RUNTIME VERIFICATION TESTS
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn phase2_contract_points_1_and_2_decline_all_outside_lean_subset_patterns() {
    let expect_cert_decline = |src: &str, entry: &str| -> DenseGpCertDeclineReason {
        let model = parse_model(src, entry);
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        assert!(
            plan.dense_gp_eliminations.is_empty(),
            "`{entry}` fell outside pudding#149 Lean subset and MUST NOT emit CertWitness::DenseGp"
        );
        assert!(
            plan.decisions.iter().any(|d| {
                d.rule.0 == RULE_DENSE_GP_MARGINAL && d.status == DecisionStatus::Refused
            }),
            "`{entry}` must emit DecisionStatus::Refused diagnostic: {:?}",
            plan.decisions
        );
        assert_eq!(
            plan.dense_gp_cert_declines.len(),
            1,
            "`{entry}` expected 1 cert decline, got: {:?}",
            plan.dense_gp_cert_declines
        );
        plan.dense_gp_cert_declines[0].reason.clone()
    };

    // 1a. Zero jitter literal (`diag(0.0, N)`).
    let src_zero_j = r"
model gp_zero_j[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(0.0, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert!(matches!(
        expect_cert_decline(src_zero_j, "gp_zero_j"),
        DenseGpCertDeclineReason::InvalidJitter { .. }
    ));

    // 1b. Missing jitter altogether (`rbf(x, alpha, ell)` with no `diag`).
    let src_no_j = r"
model gp_no_j[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert_eq!(
        expect_cert_decline(src_no_j, "gp_no_j"),
        DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter
    );

    // 1c. Parameter-stage jitter (`j: positive ~ exponential(1.0)`).
    let src_param_j = r"
model gp_param_j[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    j: positive ~ exponential(10.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(j, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert!(matches!(
        expect_cert_decline(src_param_j, "gp_param_j"),
        DenseGpCertDeclineReason::InvalidJitter { .. }
    ));

    // 1d. Jitter strictly INSIDE amplitude (`alpha^2 * (rbf(x, 1.0, ell) + diag(1e-6, N))`).
    let src_inside_amp = r"
model gp_inside_amp[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = (alpha ^ 2) * (rbf(x, 1.0, ell) + diag(1e-6, N))
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert_eq!(
        expect_cert_decline(src_inside_amp, "gp_inside_amp"),
        DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter
    );

    // 1e. Vector data jitter (`j_vec: positive[N]`).
    let src_vec_j = r"
model gp_vec_j[N](x: real[N], j_vec: positive[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(j_vec)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert!(matches!(
        expect_cert_decline(src_vec_j, "gp_vec_j"),
        DenseGpCertDeclineReason::InvalidJitter { .. }
    ));

    // 2a. Non-RBF kernel (`matern32`).
    let src_matern32 = r"
model gp_matern32[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = matern32(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
";
    assert_eq!(
        expect_cert_decline(src_matern32, "gp_matern32"),
        DenseGpCertDeclineReason::NonRbfOrMissingOutsideJitter
    );

    // 2b. Heteroscedastic observation noise (`se[i]`).
    let src_hetero = r"
model gp_hetero[N](x: real[N], se: positive[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], se[i]) }
}
";
    assert_eq!(
        expect_cert_decline(src_hetero, "gp_hetero"),
        DenseGpCertDeclineReason::NonScalarObsNoise
    );

    // 2c. Broader #308 fixtures outside the Lean-proved subset MUST decline cleanly:
    assert!(matches!(
        expect_cert_decline(FIXTURE_GP_CHOL_CENTERED, "gp_chol_centered"),
        DenseGpCertDeclineReason::PriorNotCenteredCovariance { .. }
    ));
    assert!(matches!(
        expect_cert_decline(FIXTURE_GP_CHOL_NONCENTERED, "gp_chol_noncentered"),
        DenseGpCertDeclineReason::PriorNotCenteredCovariance { .. }
    ));
    assert!(matches!(
        expect_cert_decline(FIXTURE_GP_INDEXED_HETERO, "gp_indexed_heteroscedastic"),
        DenseGpCertDeclineReason::NonDirectIdentityObservation { .. }
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase2_contract_point_5_exact_amplitude_gradient_without_jitter_to_1e12() {
    // Use an appreciable jitter `j = 0.25` so that erroneously differentiating jitter into
    // `d_alpha C = 2 (K_signal + j I) / alpha` produces a glaring ~0.2+ error (analogous to
    // the 16.057 vs 15.826 discrepancy documented in pudding#149!), while the exact
    // `d_alpha C = 2 K_signal / alpha` matches central FD and analytical formula to < 1e-12!
    let src = r"
model gp_large_jitter[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(0.25, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    let model = parse_model(src, "gp_large_jitter");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    plan.replay_certificates().expect("replay cert");

    let inputs = vec![-1.5, -0.7, 0.0, 0.6, 1.3, 2.1];
    let obs_y = vec![0.4, -0.2, 0.9, 1.1, 0.3, -0.5];
    let dim = inputs.len();
    let jitter = 0.25;

    let bound = BoundData::new()
        .with_dim("N", dim)
        .with_reals("x", inputs.clone())
        .with_reals("y", obs_y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind");
    assert_eq!(posterior.layout().total_dim, 3);

    let alpha = 1.35_f64;
    let ell = 0.85_f64;
    let sigma = 0.42_f64;
    let q = vec![alpha.ln(), ell.ln(), sigma.ln()];

    let mut scratch = ReducedScratch::default();
    let mut grad_u = vec![0.0_f64; 3];
    let lp = posterior
        .eval_value_grad(&q, &mut grad_u, &mut scratch)
        .as_finite()
        .expect("finite marginal logp");

    // Expected constrained gradients = prior grad + marginal grad (WITHOUT jitter in d_alpha!).
    let (marg_alpha_g, marg_ell_g, marg_sigma_g) =
        rbf_marginal_grad_1d(&inputs, &obs_y, alpha, ell, jitter, sigma).expect("analytic grad");
    // half_normal(2.0): d/dx [-0.5 (x/2)^2] = -x/4; exponential(1.0): d/dx [-x] = -1.0.
    // Unconstrained log-bijector: q = ln(x), d/dq = x * d/dx + 1 (Jacobian term +q -> +1).
    let expected_gu_alpha = alpha * (-alpha / 4.0 + marg_alpha_g) + 1.0;
    let expected_gu_ell = ell * (-ell / 4.0 + marg_ell_g) + 1.0;
    let expected_gu_sigma = sigma * (-1.0 + marg_sigma_g) + 1.0;

    assert!(
        (grad_u[0] - expected_gu_alpha).abs() < 1e-12,
        "d/d(log alpha) mismatch: got {:.15}, expected {:.15}, diff={:.3e}",
        grad_u[0],
        expected_gu_alpha,
        (grad_u[0] - expected_gu_alpha).abs()
    );
    assert!(
        (grad_u[1] - expected_gu_ell).abs() < 1e-12,
        "d/d(log ell) mismatch: got {:.15}, expected {:.15}, diff={:.3e}",
        grad_u[1],
        expected_gu_ell,
        (grad_u[1] - expected_gu_ell).abs()
    );
    assert!(
        (grad_u[2] - expected_gu_sigma).abs() < 1e-12,
        "d/d(log sigma) mismatch: got {:.15}, expected {:.15}, diff={:.3e}",
        grad_u[2],
        expected_gu_sigma,
        (grad_u[2] - expected_gu_sigma).abs()
    );

    // 6th-order Richardson central finite-difference check to < 1e-12 on all 3 coords!
    let eval_at = |q_pt: &[f64]| -> f64 {
        let mut s = ReducedScratch::default();
        posterior
            .eval_value(q_pt, &mut s)
            .as_finite()
            .expect("finite")
    };
    assert!((eval_at(&q) - lp).abs() < 1e-14);
    let h = 2e-3_f64;
    for idx in 0..3 {
        let shift = |delta: f64| {
            let mut pt = q.clone();
            pt[idx] += delta;
            eval_at(&pt)
        };
        let d1 = (shift(h) - shift(-h)) / (2.0 * h);
        let d2 = (shift(2.0 * h) - shift(-2.0 * h)) / (4.0 * h);
        let d3 = (shift(3.0 * h) - shift(-3.0 * h)) / (6.0 * h);
        // Exact 6th-order central difference: (45 d1 - 9 d2 + d3) / 37 -> wait: standard weights:
        // f'(0) = (45*(f(h)-f(-h)) - 9*(f(2h)-f(-2h)) + (f(3h)-f(-3h))) / (60*h)
        //       = (90/60)*d1 - (36/60)*d2 + (6/60)*d3 = 1.5*d1 - 0.6*d2 + 0.1*d3
        let fd = 1.5 * d1 - 0.6 * d2 + 0.1 * d3;
        assert!(
            (grad_u[idx] - fd).abs() < 1e-12,
            "6th-order Richardson FD mismatch at coord {idx}: analytic={:.15}, fd={:.15}, diff={:.3e}",
            grad_u[idx],
            fd,
            (grad_u[idx] - fd).abs()
        );
    }

    // Explicitly demonstrate the buggy jitter-in-d_alpha formula differs markedly!
    let mut c_mat = rbf_covariance_1d(&inputs, alpha, ell, jitter + sigma * sigma);
    cholesky_in_place(&mut c_mat, dim).expect("chol C");
    let fact = exact_dense_gp_factorization(
        dim,
        dim,
        &vec![0.0; dim],
        &rbf_covariance_1d(&inputs, alpha, ell, jitter),
        &vec![0.0; dim],
        &identity_matrix(dim),
        &diag_matrix(&vec![sigma * sigma; dim]),
        &obs_y,
    )
    .expect("fact");
    // Extra erroneous diagonal trace term if jitter were included in d_alpha C:
    // 0.5 * sum_i (a_i^2 - C_inv_ii) * (2 * jitter / alpha)
    let mut c_inv_diag = vec![0.0; dim];
    for col in 0..dim {
        let mut basis = vec![0.0; dim];
        basis[col] = 1.0;
        let fwd =
            numenomics_passes::dense_gp::math::solve_lower_vec(dim, &c_mat, &basis).expect("fwd");
        let inv_col =
            numenomics_passes::dense_gp::math::solve_upper_transpose_vec(dim, &c_mat, &fwd)
                .expect("inv_col");
        c_inv_diag[col] = inv_col[col];
    }
    let buggy_extra_d_alpha: f64 = (0..dim)
        .map(|i| (fact.alpha_vec[i] * fact.alpha_vec[i] - c_inv_diag[i]) * jitter / alpha)
        .sum();
    assert!(
        buggy_extra_d_alpha.abs() > 0.1,
        "sanity check: jitter-in-d_alpha bug would introduce large error ({buggy_extra_d_alpha:.4})"
    );
    let buggy_gu_alpha = alpha * (-alpha / 4.0 + marg_alpha_g + buggy_extra_d_alpha) + 1.0;
    assert!(
        (grad_u[0] - buggy_gu_alpha).abs() > 0.1,
        "runtime gradient must NOT match buggy jitter-included d_alpha"
    );
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn phase2_contract_points_3_and_4_non_dedup_matheron_and_no_jitter_folding() {
    // Appreciable jitter `j = 0.25` with EXACT DUPLICATE INPUTS `x[1] == x[2]` and `x[3] == x[4]`:
    // 1. Proves non-deduplicating Matheron reconstruction: coincident rows have independent jitter
    //    so `Var(f[1] - f[2] | y) = 2 j sigma^2 / (j + sigma^2) > 0` (NOT 0 as deduped gp_marginal.rs!).
    // 2. Proves jitter is NEVER folded into observation noise: true posterior `f | y` under
    //    `K = alpha^2 R_ell + j I, R = sigma^2 I` differs dramatically from folded
    //    `K' = alpha^2 R_ell, R' = (sigma^2 + j) I`, and our Matheron draws match the TRUE law!
    let src = r"
model gp_dup_no_fold[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(0.25, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    let model = parse_model(src, "gp_dup_no_fold");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    plan.replay_certificates().expect("replay cert");

    // Exact duplicate inputs at indices (1, 2) and (3, 4)!
    let inputs = vec![-1.0, 0.0, 0.0, 1.0, 1.0];
    let obs_y = vec![-0.4, 1.2, -0.8, 0.9, -0.3];
    let dim = inputs.len();
    let jitter = 0.25;
    let alpha = 1.1_f64;
    let ell = 0.9_f64;
    let sigma = 0.5_f64;
    let q = vec![alpha.ln(), ell.ln(), sigma.ln()];

    let bound = BoundData::new()
        .with_dim("N", dim)
        .with_reals("x", inputs.clone())
        .with_reals("y", obs_y.clone());
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind");

    // Exact TRUE conditional moments (`K = alpha^2 R + j I, R = sigma^2 I`).
    let k_true = rbf_covariance_1d(&inputs, alpha, ell, jitter);
    let r_true = diag_matrix(&vec![sigma * sigma; dim]);
    let true_fact = exact_dense_gp_factorization(
        dim,
        dim,
        &vec![0.0; dim],
        &k_true,
        &vec![0.0; dim],
        &identity_matrix(dim),
        &r_true,
        &obs_y,
    )
    .expect("true fact");

    // Exact WRONG folded conditional moments (`K' = alpha^2 R, R' = (sigma^2 + j) I`).
    let k_folded = rbf_covariance_1d(&inputs, alpha, ell, 0.0);
    let r_folded = diag_matrix(&vec![sigma * sigma + jitter; dim]);
    let folded_fact = exact_dense_gp_factorization(
        dim,
        dim,
        &vec![0.0; dim],
        &k_folded,
        &vec![0.0; dim],
        &identity_matrix(dim),
        &r_folded,
        &obs_y,
    )
    .expect("folded fact");

    // Confirm marginal log-densities match identically (why folding is such a dangerous bug!).
    assert!((true_fact.marginal_logp - folded_fact.marginal_logp).abs() < 1e-12);
    // Confirm conditional posterior means differ strongly between true and folded laws!
    assert!(
        (true_fact.posterior_mean[1] - folded_fact.posterior_mean[1]).abs() > 0.3,
        "true vs folded posterior mean must differ substantially"
    );

    // Check `ReducedPosterior::conditional_dense_gp_moments` matches TRUE law to < 1e-12.
    let (rt_mean, rt_cov) = posterior
        .conditional_dense_gp_moments(&q, 0)
        .expect("conditional moments");
    for i in 0..dim {
        assert!((rt_mean[i] - true_fact.posterior_mean[i]).abs() < 1e-12);
        for j in 0..dim {
            assert!((rt_cov[i * dim + j] - true_fact.posterior_cov[i * dim + j]).abs() < 1e-12);
        }
    }

    // Check `reconstruct_flat_into` is BIT-FOR-BIT identical to `Posterior::reconstruct`.
    let flat_slots: Vec<(&str, usize)> = (0..dim).map(|i| ("f", i)).collect();
    let flat_plan = posterior
        .compile_flat_reconstruct_plan(&flat_slots, &[])
        .expect("flat plan");
    let mut flat_scratch = ReconstructScratch::default();
    let mut flat_row = vec![0.0_f64; dim];

    let n_draws = 12_000usize;
    let mut mean_acc = vec![0.0_f64; dim];
    let mut cov_acc = vec![0.0_f64; dim * dim];
    let mut diff12_sq_acc = 0.0_f64;
    let mut diff12_acc = 0.0_f64;

    for draw_idx in 0..n_draws {
        let seed = 0xD35E_6B00_u64 + draw_idx as u64;
        posterior
            .reconstruct_flat_into(&q, seed, &flat_plan, &mut flat_scratch, &mut flat_row)
            .expect("flat reconstruct");
        if draw_idx < 16 {
            let draw = posterior.reconstruct(&q, seed).expect("reconstruct");
            let f_map = &draw.values["f"];
            for i in 0..dim {
                assert_eq!(
                    flat_row[i].to_bits(),
                    f_map[i].to_bits(),
                    "reconstruct_flat_into must be bitwise identical to Posterior::reconstruct"
                );
            }
        }
        // Duplicate rows MUST NOT be identical!
        assert_ne!(
            flat_row[1].to_bits(),
            flat_row[2].to_bits(),
            "non-deduplicating Matheron MUST NOT force coincident rows f[1] == f[2]"
        );
        for i in 0..dim {
            mean_acc[i] += flat_row[i];
            for j in 0..dim {
                cov_acc[i * dim + j] += flat_row[i] * flat_row[j];
            }
        }
        let d12 = flat_row[1] - flat_row[2];
        diff12_acc += d12;
        diff12_sq_acc += d12 * d12;
    }

    let nf = n_draws as f64;
    for i in 0..dim {
        let emp_mean = mean_acc[i] / nf;
        let post_sd = true_fact.posterior_cov[i * dim + i].sqrt();
        let mc_se = post_sd / nf.sqrt();
        assert!(
            (emp_mean - true_fact.posterior_mean[i]).abs() < 5.0 * mc_se,
            "Matheron mean mismatch at f[{i}]: emp={emp_mean:.5}, true={:.5}, folded={:.5}",
            true_fact.posterior_mean[i],
            folded_fact.posterior_mean[i]
        );
        for j in 0..dim {
            let emp_cov = cov_acc[i * dim + j] / nf - (mean_acc[i] / nf) * (mean_acc[j] / nf);
            assert!(
                (emp_cov - true_fact.posterior_cov[i * dim + j]).abs() < 0.025,
                "Matheron cov[{i},{j}] mismatch: emp={emp_cov:.5}, true={:.5}, folded={:.5}",
                true_fact.posterior_cov[i * dim + j],
                folded_fact.posterior_cov[i * dim + j]
            );
        }
    }

    // Verify exact non-zero conditional difference variance for duplicate inputs:
    // Var(f[1] - f[2] | y) = 2 * j * sigma^2 / (j + sigma^2) = 2 * 0.25 * 0.25 / 0.5 = 0.25!
    let expected_var_diff12 = 2.0 * jitter * (sigma * sigma) / (jitter + sigma * sigma);
    let emp_var_diff12 = diff12_sq_acc / nf - (diff12_acc / nf).powi(2);
    assert!(
        (emp_var_diff12 - expected_var_diff12).abs() < 0.02,
        "duplicate-row difference variance mismatch: emp={emp_var_diff12:.5}, expected={expected_var_diff12:.5} (deduped sampler would give 0.0!)"
    );
}

#[test]
fn phase2_wrapper_tampering_and_2d_inputs_with_nonzero_mean() {
    // 1. 2D inputs `X: real[N, D]` + non-zero scalar prior mean `mu ~ normal(0, 2)` + Stage::Data scalar jitter!
    let src_2d = r"
model gp_2d_mean_data_j[N, D](x: real[N, D], j_data: positive, y: real[N]) {
    mu ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(j_data, N)
    f: real[N] ~ mv_normal(mu, k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    let model = parse_model(src_2d, "gp_2d_mean_data_j");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile 2d GP");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    plan.replay_certificates().expect("replay 2d GP cert");

    // Non-positive runtime data jitter MUST be rejected at bind time!
    let bad_bound = BoundData::new()
        .with_dim("N", 4)
        .with_dim("D", 2)
        .with_reals("x", vec![0.0, 0.1, 0.5, -0.2, 1.0, 0.4, 1.5, -0.5])
        .with_reals("j_data", vec![0.0])
        .with_reals("y", vec![0.2, -0.1, 0.5, 0.3]);
    let bind_err = ReducedPosterior::bind(plan.clone(), &bad_bound)
        .expect_err("zero runtime data jitter must fail at bind");
    assert!(
        bind_err.contains("strictly positive and finite"),
        "unexpected bind error: {bind_err}"
    );

    // Positive data jitter binds cleanly with 4 surviving dims (`mu, alpha, ell, sigma`).
    let good_bound = BoundData::new()
        .with_dim("N", 4)
        .with_dim("D", 2)
        .with_reals("x", vec![0.0, 0.1, 0.5, -0.2, 1.0, 0.4, 1.5, -0.5])
        .with_reals("j_data", vec![1e-4])
        .with_reals("y", vec![0.2, -0.1, 0.5, 0.3]);
    let post = ReducedPosterior::bind(plan.clone(), &good_bound).expect("bind 2d GP");
    assert_eq!(post.layout().total_dim, 4);

    // 2. Red-team wrapper tampering: mutating jitter_expr or reconstruct kernel MUST fail replay!
    let mut bad_jitter_wrapper = plan.clone();
    bad_jitter_wrapper.dense_gp_eliminations[0].jitter_expr =
        bad_jitter_wrapper.dense_gp_eliminations[0].obs_sd;
    assert!(matches!(
        bad_jitter_wrapper.replay_certificates(),
        Err(CertError::InvalidDenseGp(_))
    ));

    let mut bad_recon_wrapper = plan;
    bad_recon_wrapper.dense_gp_eliminations[0]
        .rewrite
        .reconstruct
        .kind = KernelKind::Identity;
    assert!(matches!(
        bad_recon_wrapper.replay_certificates(),
        Err(CertError::InvalidPostFactors(_))
    ));
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase2_default_on_bindability_declines_compound_means_and_aliased_hyperparams() {
    // Regression test for Opus review blocker: with `enable_dense_gp = true` by default,
    // compound/aliased prior means and deterministic-alias scalar hyperparameters MUST
    // cleanly decline Pass 4 Dense GP certification (so they stay uncollapsed and bind cleanly!)
    // rather than certifying a plan that `ReducedPosterior::bind` rejects.
    let cases: &[(&str, &str, bool)] = &[
        // 1. Compound prior mean `mu + b * w`
        (
            "gp_compound_mean",
            r"
model gp_compound_mean[N](x: real[N], w: real[N], y: real[N]) {
    mu ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(mu + b * w, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            true,
        ),
        // 2. Deterministic-aliased compound prior mean `mm = mu + b * w`
        (
            "gp_aliased_mean",
            r"
model gp_aliased_mean[N](x: real[N], w: real[N], y: real[N]) {
    mu ~ normal(0.0, 2.0)
    b ~ normal(0.0, 1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    mm = mu + b * w
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(mm, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            true,
        ),
        // 3. Negative scalar literal prior mean `-1.5` (`MapOp::Neg`)
        (
            "gp_neg_const_mean",
            r"
model gp_neg_const_mean[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(-1.5, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            false,
        ),
        // 4. Scaled prior mean `2.0 * mu`
        (
            "gp_scaled_mean",
            r"
model gp_scaled_mean[N](x: real[N], y: real[N]) {
    mu ~ normal(0.0, 2.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(2.0 * mu, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            false,
        ),
        // 5. Deterministic-aliased amplitude `aa = alpha`
        (
            "gp_aliased_alpha",
            r"
model gp_aliased_alpha[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    aa = alpha
    k_cov = rbf(x, aa, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            false,
        ),
        // 6. Derived deterministic observation noise `ss = sigma * 2.0`
        (
            "gp_derived_sigma",
            r"
model gp_derived_sigma[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    ss: positive = sigma * 2.0
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], ss) }
}
",
            false,
        ),
    ];

    for &(entry, src, has_w) in cases {
        let model = parse_model(src, entry);
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("default compile failed for `{entry}`: {e}"));
        assert!(
            plan.dense_gp_eliminations.is_empty(),
            "`{entry}` must decline Dense GP certification cleanly instead of failing at bind time"
        );
        assert_eq!(
            plan.dense_gp_cert_declines.len(),
            1,
            "`{entry}` must record explicit DenseGpCertDecline"
        );
        plan.replay_certificates()
            .unwrap_or_else(|e| panic!("cert replay failed for `{entry}`: {e}"));

        let mut bound = BoundData::new()
            .with_dim("N", 4)
            .with_reals("x", vec![-1.5, -0.5, 0.5, 1.5])
            .with_reals("y", vec![0.2, -0.1, 0.5, 0.3]);
        if has_w {
            bound = bound.with_reals("w", vec![0.1, 0.4, -0.3, 0.8]);
        }
        let post = ReducedPosterior::bind(plan, &bound)
            .unwrap_or_else(|e| panic!("default bind failed for `{entry}`: {e}"));
        let q = vec![0.1_f64; post.layout().total_dim];
        let mut g = vec![0.0_f64; post.layout().total_dim];
        let mut scratch = ReducedScratch::default();
        assert!(
            post.eval_value_grad(&q, &mut g, &mut scratch)
                .as_finite()
                .is_some(),
            "`{entry}` uncollapsed fallback must evaluate cleanly"
        );
    }

    // Positive invariant: every certified Dense GP variant binds & evaluates cleanly!
    let certified_variants: &[(&str, &str)] = &[
        (
            "gp_cert_const_mean",
            r"
model gp_cert_const_mean[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(1.5, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
        ),
        (
            "gp_cert_data_vec_mean",
            r"
model gp_cert_data_vec_mean[N](x: real[N], m0: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(m0, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
        ),
        (
            "gp_cert_state_vec_mean",
            r"
model gp_cert_state_vec_mean[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N { m[i] ~ normal(0.0, 2.0) }
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(m, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
        ),
        (
            "gp_cert_const_sigma",
            r"
model gp_cert_const_sigma[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N { observe y[i] ~ normal(f[i], 0.35) }
}
",
        ),
    ];

    for &(entry, src) in certified_variants {
        let model = parse_model(src, entry);
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile failed for `{entry}`: {e}"));
        assert_eq!(
            plan.dense_gp_eliminations.len(),
            1,
            "`{entry}` should certify Dense GP elimination"
        );
        plan.replay_certificates()
            .unwrap_or_else(|e| panic!("cert replay failed for `{entry}`: {e}"));
        let bound = BoundData::new()
            .with_dim("N", 4)
            .with_reals("x", vec![-1.5, -0.5, 0.5, 1.5])
            .with_reals("m0", vec![0.1, -0.2, 0.3, -0.1])
            .with_reals("y", vec![0.2, -0.1, 0.5, 0.3]);
        let post = ReducedPosterior::bind(plan, &bound)
            .unwrap_or_else(|e| panic!("certified `{entry}` MUST bind cleanly: {e}"));
        let q = vec![0.1_f64; post.layout().total_dim];
        let mut g = vec![0.0_f64; post.layout().total_dim];
        let mut scratch = ReducedScratch::default();
        assert!(
            post.eval_value_grad(&q, &mut g, &mut scratch)
                .as_finite()
                .is_some(),
            "certified `{entry}` must evaluate finite value+grad"
        );
        let draw = post
            .reconstruct(&q, 42)
            .unwrap_or_else(|e| panic!("certified `{entry}` must reconstruct cleanly: {e}"));
        assert_eq!(draw.values["f"].len(), 4);
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn phase2_pass4_dense_gp_blocks_pass5_non_centering_on_hierarchical_vector_means() {
    // Regression test for Opus Pass 4 -> Pass 5 interaction blocker:
    // Hierarchical vector means `m: real[N] ~ normal(m0, tau)` are eligible for Pass 5
    // non-centering unless Pass 5 explicitly skips variables referenced by a certified Pass 4
    // Dense GP block. All 3 variants MUST certify Dense GP, keep `m` in `state_vars`,
    // replay certificates, bind cleanly, and reconstruct `(m, f)`!
    let cases: &[(&str, &str, bool)] = &[
        // 1. Vectorized `m: real[N] ~ normal(m0, tau)`
        (
            "gp_hier_mean_vec",
            r"
model gp_hier_mean_vec[N](x: real[N], y: real[N]) {
    m0 ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    m: real[N] ~ normal(m0, tau)
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(m, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            false,
        ),
        // 2. Plated `plate i in N { m[i] ~ normal(m0, tau) }`
        (
            "gp_hier_mean_plated",
            r"
model gp_hier_mean_plated[N](x: real[N], y: real[N]) {
    m0 ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N { m[i] ~ normal(m0, tau) }
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(m, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            false,
        ),
        // 3. Hierarchical `m` also observed elsewhere (`observe z[i] ~ normal(m[i], s_z)`)
        (
            "gp_hier_mean_obs_elsewhere",
            r"
model gp_hier_mean_obs_elsewhere[N](x: real[N], z: real[N], y: real[N]) {
    m0 ~ normal(0.0, 2.0)
    tau: positive ~ half_normal(1.0)
    s_z: positive ~ exponential(1.0)
    alpha: positive ~ half_normal(2.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        m[i] ~ normal(m0, tau)
        observe z[i] ~ normal(m[i], s_z)
    }
    k_cov = rbf(x, alpha, ell) + diag(1e-6, N)
    f: real[N] ~ mv_normal(m, k_cov)
    plate i in N { observe y[i] ~ normal(f[i], sigma) }
}
",
            true,
        ),
    ];

    for &(entry, src, has_z) in cases {
        let model = parse_model(src, entry);
        let plan = compile_plan(&model, CompileOptions::default())
            .unwrap_or_else(|e| panic!("compile_plan failed for `{entry}`: {e}"));
        assert_eq!(
            plan.dense_gp_eliminations.len(),
            1,
            "`{entry}` should certify Pass 4 Dense GP elimination"
        );
        assert!(
            plan.non_centerings.is_empty(),
            "Pass 5 must skip non-centering hierarchical vector mean `m` referenced by Dense GP in `{entry}`"
        );
        assert!(
            plan.post_constrained
                .state_vars
                .iter()
                .any(|v| v.name == "m"),
            "`m` must remain in post_constrained.state_vars for `{entry}`"
        );
        plan.replay_certificates()
            .unwrap_or_else(|e| panic!("cert replay failed for `{entry}`: {e}"));

        let mut bound = BoundData::new()
            .with_dim("N", 5)
            .with_reals("x", vec![-2.0, -1.0, 0.0, 1.0, 2.0])
            .with_reals("y", vec![0.3, -0.2, 0.5, 0.1, -0.4]);
        if has_z {
            bound = bound.with_reals("z", vec![0.1, -0.1, 0.2, 0.0, -0.2]);
        }
        let post = ReducedPosterior::bind(plan, &bound)
            .unwrap_or_else(|e| panic!("ReducedPosterior::bind failed for `{entry}`: {e}"));
        let q = vec![0.1_f64; post.layout().total_dim];
        let mut g = vec![0.0_f64; post.layout().total_dim];
        let mut scratch = ReducedScratch::default();
        assert!(
            post.eval_value_grad(&q, &mut g, &mut scratch)
                .as_finite()
                .is_some(),
            "`{entry}` must evaluate finite value+grad"
        );
        let draw = post
            .reconstruct(&q, 77)
            .unwrap_or_else(|e| panic!("reconstruct failed for `{entry}`: {e}"));
        assert_eq!(draw.values["m"].len(), 5);
        assert_eq!(draw.values["f"].len(), 5);
        assert!(draw.values["f"].iter().all(|v| v.is_finite()));
    }
}
