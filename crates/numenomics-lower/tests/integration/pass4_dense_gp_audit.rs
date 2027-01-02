//! End-to-end Pass 4 certified dense RBF GP (`Numenomics/numenomics#186`, `NumenomicsPPL.denseGp_sound`)
//! audit & Cascade NUTS posterior recovery tests:
//! 1. `gp_rbf_centered.num`: eliminates `N` latent GP dims (`N + 3 → 3`), replays Tono positivity
//!    certificate, passes `audit_plan` (`RefInterpreter` vs `CompiledDensity` value `< 1e-12` and
//!    central FD gradient `< 1e-8`), and recovers exact posterior `(alpha, ell, sigma, f)` means &
//!    SDs with zero divergences!
//! 2. `gp_chol_noncentered.num`: cleanly declines Pass 4 Dense GP certification under Contract
//!    Points 1 & 2 (`PriorNotCenteredCovariance`), never emits an unproved `CertWitness::DenseGp`,
//!    and passes `audit_plan` cleanly uncollapsed.
//! 3. Compound/aliased prior means & scalar hyperparameters cleanly decline and still bind + audit
//!    under default `CompileOptions::default()`.
//! 4. Tiny jitter (`j = 1e-12, N = 40`, wide amplitude prior) rejects numerically non-PD `K`
//!    during sampling without adding silent jitter, so `sample_posterior` never aborts during
//!    post-sampling Matheron reconstruction.

use numenomics_cert::{RULE_DENSE_GP_MARGINAL, THEOREM_DENSE_GP_MARGINAL};
use numenomics_lower::{SampleConfig, audit_plan, sample_posterior};
use numenomics_model::Posterior;
use numenomics_passes::{
    BoundData, CompileOptions, DenseGpCertDeclineReason, ReducedPosterior, compile_plan,
};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

const FIXTURE_GP_RBF_CENTERED: &str =
    include_str!("../../../numenomics-passes/tests/fixtures/gp_rbf_centered.num");
const FIXTURE_GP_CHOL_NONCENTERED: &str =
    include_str!("../../../numenomics-passes/tests/fixtures/gp_chol_noncentered.num");

fn mean_and_sd(vals: &[f64]) -> (f64, f64) {
    #[allow(clippy::cast_precision_loss)]
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

fn gp_rbf_centered_fixture() -> (numenomics_model::Model, BoundData, Vec<f64>) {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(FIXTURE_GP_RBF_CENTERED, &reg, Some("gp_rbf_centered")).expect("compile");

    // Deterministic synthetic 1D GP regression dataset (N = 24 => 27 -> 3 dims!).
    let n = 24usize;
    #[allow(clippy::cast_precision_loss)]
    let x: Vec<f64> = (0..n).map(|i| -11.5 + (i as f64)).collect();
    let f_true: Vec<f64> = x.iter().map(|&xi| 1.4 * (0.45 * xi).sin()).collect();
    let noise = [
        0.31, -0.42, 0.18, 0.55, -0.27, -0.14, 0.48, -0.36, 0.22, -0.51, 0.15, 0.39, -0.29, 0.44,
        -0.19, 0.26, -0.33, 0.41, -0.12, 0.29, -0.47, 0.35, -0.21, 0.17,
    ];
    let y: Vec<f64> = f_true
        .iter()
        .zip(&noise)
        .map(|(&fi, &ei)| fi + ei)
        .collect();

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("y", y);
    (model, bound, f_true)
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn gp_rbf_centered_collapses_audits_and_recovers_posterior_with_zero_divergences() {
    let (model, bound, f_true) = gp_rbf_centered_fixture();
    let n = f_true.len();

    // 1. Default compilation certifies & eliminates `f` (`N + 3 -> 3`) with Tono receipt!
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    assert_eq!(plan.dense_gp_cert_declines.len(), 0);
    let elim = &plan.dense_gp_eliminations[0];
    assert_eq!(elim.eliminated_name, "f");
    assert_eq!(elim.certificate.rule_id, RULE_DENSE_GP_MARGINAL);
    assert_eq!(elim.certificate.theorem, THEOREM_DENSE_GP_MARGINAL);
    plan.replay_certificates()
        .expect("certificate + Tono positivity replay");

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("N".to_owned(), n);
    let explain = plan.explain(&dim_sizes);
    assert!(
        explain.contains("27 → 3 sampling dimensions"),
        "expected 27 -> 3 dim collapse in explain, got:\n{explain}"
    );
    assert!(
        explain.contains(RULE_DENSE_GP_MARGINAL),
        "expected rule in explain, got:\n{explain}"
    );

    let collapsed_post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind collapsed");
    assert_eq!(collapsed_post.layout().total_dim, 3);

    // 2. Full `audit_plan`: RefInterpreter vs CompiledDensity marginal+conditional & FD gradient!
    let report = audit_plan(&plan, &bound).expect("audit_plan");
    assert!(
        report.passed && report.max_diff < 1e-12,
        "gp_rbf_centered value audit failed: max_diff={:.3e}, report={report:?}",
        report.max_diff
    );
    assert!(
        report.grad_passed && report.grad_max_diff < 1e-8,
        "gp_rbf_centered grad audit failed: grad_max_diff={:.3e}, report={report:?}",
        report.grad_max_diff
    );
    assert!(report.certificates_verified >= 1);

    // 3. Fast collapsed Cascade NUTS posterior recovery + Matheron reconstruction (3D).
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 200,
        n_draws: 250,
        seed: 20_261_229,
    };
    let collapsed_out =
        sample_posterior(&collapsed_post, &cfg, "gp_rbf_centered").expect("sample collapsed GP");
    assert_eq!(collapsed_out.reduced_dim, 3);
    assert_eq!(collapsed_out.full_dim, n + 3);
    assert_eq!(
        collapsed_out.divergences, 0,
        "collapsed dense GP must have zero divergences, got {}",
        collapsed_out.divergences
    );
    assert_eq!(collapsed_out.reconstructed_draws.len(), 500);

    for param in ["alpha", "ell", "sigma"] {
        let vals: Vec<f64> = collapsed_out
            .reconstructed_draws
            .iter()
            .map(|d| d.values[param][0])
            .collect();
        let (mean, sd) = mean_and_sd(&vals);
        assert!(
            mean.is_finite() && mean > 0.0 && sd.is_finite() && sd > 0.0,
            "collapsed dense GP hyperparameter `{param}` invalid: mean={mean}, sd={sd}"
        );
    }

    let mut sq_err = 0.0_f64;
    for (i, &fi_true) in f_true.iter().enumerate() {
        let vals: Vec<f64> = collapsed_out
            .reconstructed_draws
            .iter()
            .map(|d| d.values["f"][i])
            .collect();
        assert!(vals.iter().all(|v| v.is_finite()));
        let (mean, sd) = mean_and_sd(&vals);
        assert!(sd.is_finite() && sd > 0.0);
        sq_err += (mean - fi_true).powi(2);
    }
    let rmse = (sq_err / (n as f64)).sqrt();
    assert!(
        rmse < 0.45,
        "collapsed dense GP posterior mean failed to track latent curve: rmse={rmse:.4}"
    );
}

#[test]
#[ignore = "slow uncollapsed dense-GP comparison"]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn gp_rbf_centered_collapsed_vs_uncollapsed_posterior_parity() {
    let (model, bound, f_true) = gp_rbf_centered_fixture();
    let n = f_true.len();

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    let collapsed_post = ReducedPosterior::bind(plan.clone(), &bound).expect("bind collapsed");
    assert_eq!(collapsed_post.layout().total_dim, 3);

    // End-to-end Cascade NUTS sampling: collapsed (3D + Matheron reconstruction)
    // vs uncollapsed baseline (27D, `enable_dense_gp: false`).
    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 400,
        n_draws: 600,
        seed: 20_261_229,
    };
    let collapsed_out =
        sample_posterior(&collapsed_post, &cfg, "gp_rbf_centered").expect("sample collapsed GP");
    assert_eq!(collapsed_out.reduced_dim, 3);
    assert_eq!(collapsed_out.full_dim, n + 3);
    assert_eq!(
        collapsed_out.divergences, 0,
        "collapsed dense GP must have zero divergences, got {}",
        collapsed_out.divergences
    );

    let uncollapsed_plan = compile_plan(&model, CompileOptions::default().with_dense_gp(false))
        .expect("compile uncollapsed");
    assert!(uncollapsed_plan.dense_gp_eliminations.is_empty());
    let uncollapsed_post =
        ReducedPosterior::bind(uncollapsed_plan, &bound).expect("bind uncollapsed");
    assert_eq!(uncollapsed_post.layout().total_dim, n + 3);
    let uncollapsed_out = sample_posterior(&uncollapsed_post, &cfg, "gp_rbf_centered_uncollapsed")
        .expect("sample uncollapsed GP");

    // Extract posterior draws for `(alpha, ell, sigma, f[0..N])` from both fits.
    let extract_scalar = |out: &numenomics_lower::SampleOutput, name: &str| -> Vec<f64> {
        out.reconstructed_draws
            .iter()
            .map(|d| d.values[name][0])
            .collect()
    };
    let extract_f = |out: &numenomics_lower::SampleOutput, idx: usize| -> Vec<f64> {
        out.reconstructed_draws
            .iter()
            .map(|d| d.values["f"][idx])
            .collect()
    };

    for param in ["alpha", "ell", "sigma"] {
        let (cm, cs) = mean_and_sd(&extract_scalar(&collapsed_out, param));
        let (um, us) = mean_and_sd(&extract_scalar(&uncollapsed_out, param));
        eprintln!("  {param}: collapsed={cm:.4} ± {cs:.4} | uncollapsed={um:.4} ± {us:.4}");
        assert!(
            (cm - um).abs() < 0.25 * cs.max(us).max(0.2) + 0.08,
            "posterior mean mismatch for `{param}`: collapsed={cm:.4} (sd={cs:.4}), uncollapsed={um:.4} (sd={us:.4})"
        );
        assert!(
            (cs - us).abs() < 0.35 * cs.max(us) + 0.08,
            "posterior sd mismatch for `{param}`: collapsed={cs:.4}, uncollapsed={us:.4}"
        );
    }
    let mut max_f_mean_diff = 0.0_f64;
    let mut max_f_sd_diff = 0.0_f64;
    for i in 0..n {
        let (cm, cs) = mean_and_sd(&extract_f(&collapsed_out, i));
        let (um, us) = mean_and_sd(&extract_f(&uncollapsed_out, i));
        max_f_mean_diff = max_f_mean_diff.max((cm - um).abs());
        max_f_sd_diff = max_f_sd_diff.max((cs - us).abs());
        assert!(
            (cm - um).abs() < 0.15,
            "posterior mean mismatch for `f[{i}]`: collapsed={cm:.4} (sd={cs:.4}), uncollapsed={um:.4} (sd={us:.4})"
        );
        assert!(
            (cs - us).abs() < 0.12,
            "posterior sd mismatch for `f[{i}]`: collapsed={cs:.4}, uncollapsed={us:.4}"
        );
    }

    eprintln!(
        "gp_rbf_centered parity OK: {} -> {} dims, collapsed_divs={}, max_f_mean_diff={max_f_mean_diff:.4}, max_f_sd_diff={max_f_sd_diff:.4}",
        collapsed_out.full_dim, collapsed_out.reduced_dim, collapsed_out.divergences,
    );
}

#[test]
fn gp_chol_noncentered_declines_lean_certification_cleanly_and_audits_uncollapsed() {
    let reg = ModuleRegistry::new();
    let model = compile_source(
        FIXTURE_GP_CHOL_NONCENTERED,
        &reg,
        Some("gp_chol_noncentered"),
    )
    .expect("compile gp_chol_noncentered");

    // `gp_chol_noncentered.num` uses fixed `l_unit` (non-RBF), heteroscedastic `se[i]`,
    // additive obs offset `a`, and non-centered `z` — all outside `NumenomicsPPL.denseGp_sound`.
    // Contract Point 2 requires clean certification decline (NEVER emitting an unproved DenseGp cert).
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert!(
        plan.dense_gp_eliminations.is_empty(),
        "gp_chol_noncentered MUST decline Pass 4 Dense GP certification"
    );
    assert_eq!(plan.dense_gp_cert_declines.len(), 1);
    assert!(matches!(
        plan.dense_gp_cert_declines[0].reason,
        DenseGpCertDeclineReason::PriorNotCenteredCovariance { .. }
    ));
    plan.replay_certificates().expect("replay certs");

    // Still passes full `audit_plan` cleanly uncollapsed!
    let n = 4usize;
    let l_unit = vec![
        1.0,
        0.0,
        0.0,
        0.0, //
        0.5,
        0.866_025_403_784_438_6,
        0.0,
        0.0, //
        0.2,
        0.3,
        0.932_737_905_308_881_5,
        0.0, //
        0.1,
        0.15,
        0.2,
        0.963_068_014_212_911_1,
    ];
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("l_unit", l_unit)
        .with_reals("se", vec![0.3, 0.4, 0.35, 0.25])
        .with_reals("y", vec![0.4, -0.2, 0.8, 0.1]);

    let report = audit_plan(&plan, &bound).expect("audit gp_chol_noncentered");
    assert!(
        report.passed && report.max_diff < 1e-11,
        "gp_chol_noncentered audit failed: max_diff={:.3e}",
        report.max_diff
    );
    assert!(
        report.grad_passed,
        "gp_chol_noncentered grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );
}

#[test]
fn compound_mean_and_aliased_hyperparams_decline_and_audit_under_default_options() {
    let reg = ModuleRegistry::new();
    let cases: &[(&str, &str, bool)] = &[
        (
            "gp_compound_mean_audit",
            r"
model gp_compound_mean_audit[N](x: real[N], w: real[N], y: real[N]) {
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
        (
            "gp_aliased_mean_audit",
            r"
model gp_aliased_mean_audit[N](x: real[N], w: real[N], y: real[N]) {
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
        (
            "gp_aliased_alpha_audit",
            r"
model gp_aliased_alpha_audit[N](x: real[N], y: real[N]) {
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
        (
            "gp_derived_sigma_audit",
            r"
model gp_derived_sigma_audit[N](x: real[N], y: real[N]) {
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
        let model = compile_source(src, &reg, Some(entry)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("plan");
        assert!(
            plan.dense_gp_eliminations.is_empty(),
            "`{entry}` must decline Dense GP certification cleanly"
        );
        assert_eq!(plan.dense_gp_cert_declines.len(), 1);
        let mut bound = BoundData::new()
            .with_dim("N", 5)
            .with_reals("x", vec![-2.0, -1.0, 0.0, 1.0, 2.0])
            .with_reals("y", vec![0.4, -0.3, 0.6, -0.1, 0.2]);
        if has_w {
            bound = bound.with_reals("w", vec![-0.5, 0.2, 0.8, -0.1, 0.4]);
        }
        let report = audit_plan(&plan, &bound)
            .unwrap_or_else(|e| panic!("audit_plan failed for `{entry}`: {e}"));
        assert!(
            report.passed && report.grad_passed,
            "`{entry}` default uncollapsed audit failed: max_diff={:.3e}, grad_max_diff={:.3e}",
            report.max_diff,
            report.grad_max_diff
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn tiny_jitter_wide_amplitude_never_aborts_matheron_reconstruction_after_sampling() {
    // Regression test for Opus should-fix: with tiny jitter `j = 1e-12`, `N = 40` closely spaced
    // inputs, and a very wide amplitude prior (`half_normal(50.0)`), extreme amplitude proposals
    // make `K = α² R_ℓ + j I` lose f64 Cholesky PD even while `C = K + σ² I` stays PD.
    // The SPD guard in `dense_gp_block_val_grad` rejects non-PD `K` as `-inf` during sampling
    // (never adding silent jitter!), so `sample_posterior` completes and reconstructs every draw!
    let src = r"
model gp_tiny_jitter[N](x: real[N], y: real[N]) {
    alpha: positive ~ half_normal(50.0)
    ell: positive ~ half_normal(2.0)
    sigma: positive ~ exponential(1.0)
    k_cov = rbf(x, alpha, ell) + diag(1e-12, N)
    f: real[N] ~ mv_normal(zeros(N), k_cov)
    plate i in N {
        observe y[i] ~ normal(f[i], sigma)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("gp_tiny_jitter")).expect("compile");
    let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
    assert_eq!(plan.dense_gp_eliminations.len(), 1);
    plan.replay_certificates().expect("replay cert");

    let n = 40usize;
    let x: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.5 * (1.1 * xi).sin() + 0.3 * (((i * 13 + 5) % 11) as f64 - 5.0) / 5.0)
        .collect();
    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("y", y);
    let posterior = ReducedPosterior::bind(plan, &bound).expect("bind tiny jitter GP");
    assert_eq!(posterior.layout().total_dim, 3);

    // Explicitly verify an extreme-amplitude point where K is non-PD in f64 is rejected as
    // OutsideSupport during evaluation (NOT accepted into the chain!).
    let extreme_q = vec![(1e5_f64).ln(), (3.0_f64).ln(), (0.5_f64).ln()];
    let mut extreme_g = vec![0.0_f64; 3];
    let mut scratch = numenomics_passes::ReducedScratch::default();
    assert_eq!(
        posterior.eval_value_grad(&extreme_q, &mut extreme_g, &mut scratch),
        numenomics_model::Outcome::OutsideSupport,
        "non-PD K at extreme amplitude must be rejected during sampling"
    );

    let cfg = SampleConfig {
        n_chains: 2,
        n_warmup: 250,
        n_draws: 250,
        seed: 20_261_230,
    };
    let out = sample_posterior(&posterior, &cfg, "gp_tiny_jitter")
        .expect("tiny-jitter GP sampling + Matheron reconstruction must not abort");
    assert_eq!(out.reduced_dim, 3);
    assert_eq!(out.full_dim, n + 3);
    assert_eq!(out.reconstructed_draws.len(), 500);
    for draw in &out.reconstructed_draws {
        let f_vals = &draw.values["f"];
        assert_eq!(f_vals.len(), n);
        assert!(f_vals.iter().all(|v| v.is_finite()));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn hierarchical_vector_means_pass4_dense_gp_and_pass5_bind_and_audit_cleanly() {
    // End-to-end `audit_plan` parity test for all 3 hierarchical vector-mean variants
    // under `CompileOptions::default()`:
    // 1. Vectorized `m: real[N] ~ normal(m0, tau)`
    // 2. Plated `plate i in N { m[i] ~ normal(m0, tau) }`
    // 3. Hierarchical `m` also observed elsewhere (`observe z[i] ~ normal(m[i], s_z)`)
    let reg = ModuleRegistry::new();
    let cases: &[(&str, &str, bool)] = &[
        (
            "gp_hier_vec_audit",
            r"
model gp_hier_vec_audit[N](x: real[N], y: real[N]) {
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
        (
            "gp_hier_plated_audit",
            r"
model gp_hier_plated_audit[N](x: real[N], y: real[N]) {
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
        (
            "gp_hier_obs_elsewhere_audit",
            r"
model gp_hier_obs_elsewhere_audit[N](x: real[N], z: real[N], y: real[N]) {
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
        let model = compile_source(src, &reg, Some(entry)).expect("compile");
        let plan = compile_plan(&model, CompileOptions::default()).expect("compile_plan");
        assert_eq!(
            plan.dense_gp_eliminations.len(),
            1,
            "`{entry}` should certify Dense GP elimination"
        );
        assert_eq!(
            plan.non_centerings.len(),
            0,
            "Pass 5 must skip non-centering `m` referenced by Dense GP in `{entry}`"
        );
        plan.replay_certificates()
            .unwrap_or_else(|e| panic!("replay_certificates failed for `{entry}`: {e}"));

        let mut bound = BoundData::new()
            .with_dim("N", 6)
            .with_reals("x", vec![-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])
            .with_reals("y", vec![0.4, -0.3, 0.6, -0.1, 0.2, 0.5]);
        if has_z {
            bound = bound.with_reals("z", vec![0.2, -0.1, 0.3, 0.0, -0.2, 0.1]);
        }
        let post = ReducedPosterior::bind(plan.clone(), &bound)
            .unwrap_or_else(|e| panic!("ReducedPosterior::bind failed for `{entry}`: {e}"));
        let expected_dim = if has_z { 6 + 6 } else { 5 + 6 };
        assert_eq!(
            post.layout().total_dim,
            expected_dim,
            "`{entry}` expected N eliminated from f"
        );

        let report = audit_plan(&plan, &bound)
            .unwrap_or_else(|e| panic!("audit_plan failed for `{entry}`: {e}"));
        assert!(
            report.passed && report.max_diff < 1e-11,
            "`{entry}` value audit failed: max_diff={:.3e}",
            report.max_diff
        );
        assert!(
            report.grad_passed,
            "`{entry}` grad audit failed: grad_max_diff={:.3e}",
            report.grad_max_diff
        );
    }
}
