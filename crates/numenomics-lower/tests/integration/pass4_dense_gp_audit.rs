//! End-to-end Pass 4 certified dense RBF GP (`Numenomics/numenomics#186`, `NumenomicsPPL.denseGp_sound`)
//! audit & Cascade NUTS posterior recovery tests:
//! 1. `gp_rbf_centered.num`: eliminates `N` latent GP dims (`N + 3 → 3`), replays Tono positivity
//!    certificate, passes `audit_plan` (`RefInterpreter` vs `CompiledDensity` + FD gradient `< 1e-12`),
//!    and recovers exact posterior `(alpha, ell, sigma, f)` means & SDs with zero divergences!
//! 2. `gp_chol_noncentered.num`: cleanly declines Pass 4 Dense GP certification under Contract
//!    Points 1 & 2 (`PriorNotCenteredCovariance`), never emits an unproved `CertWitness::DenseGp`,
//!    and passes `audit_plan` cleanly uncollapsed.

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

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn gp_rbf_centered_collapses_audits_and_recovers_posterior_with_zero_divergences() {
    let reg = ModuleRegistry::new();
    let model =
        compile_source(FIXTURE_GP_RBF_CENTERED, &reg, Some("gp_rbf_centered")).expect("compile");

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

    // Deterministic synthetic 1D GP regression dataset (N = 24 => 27 -> 3 dims!).
    let n = 24usize;
    let x: Vec<f64> = (0..n).map(|i| -11.5 + (i as f64)).collect();
    let noise = [
        0.31, -0.42, 0.18, 0.55, -0.27, -0.14, 0.48, -0.36, 0.22, -0.51, 0.15, 0.39, -0.29, 0.44,
        -0.19, 0.26, -0.33, 0.41, -0.12, 0.29, -0.47, 0.35, -0.21, 0.17,
    ];
    let y: Vec<f64> = x
        .iter()
        .zip(&noise)
        .map(|(&xi, &ei)| 1.4 * (0.45 * xi).sin() + ei)
        .collect();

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

    let bound = BoundData::new()
        .with_dim("N", n)
        .with_reals("x", x)
        .with_reals("y", y);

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

    // 3. End-to-end Cascade NUTS sampling: collapsed (3D + Matheron reconstruction)
    //    vs uncollapsed baseline (15D, `enable_dense_gp: false`).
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
        "gp_rbf_centered E2E OK: {} -> {} dims, audit max_diff={:.3e}, grad_max_diff={:.3e}, collapsed_divs={}, max_f_mean_diff={max_f_mean_diff:.4}, max_f_sd_diff={max_f_sd_diff:.4}",
        collapsed_out.full_dim,
        collapsed_out.reduced_dim,
        report.max_diff,
        report.grad_max_diff,
        collapsed_out.divergences,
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
