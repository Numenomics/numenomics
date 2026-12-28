//! End-to-end `audit_plan` parity tests (value + FD gradient + conditional reconstruction
//! against `RefInterpreter`) for Pass 4 multi-observation affine-Gaussian + `Stage::Data` `| mi(mask)`
//! elimination, including the full 199D → 19D `exposure.num`-style measurement-error model with
//! `f64::NAN` at missing entries.

use numenomics_cert::{RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG, THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG};
use numenomics_lower::audit_plan;
use numenomics_model::Posterior;
use numenomics_passes::{BoundData, CompileOptions, ReducedPosterior, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

/// Full `exposure.num`-style measurement-error + `| mi` model:
/// 180 latent `x_true[i]` + 19 surviving parameters (199D -> 19D!).
///
/// Surviving 19 parameters:
/// - `beta_x[8]` (8) + `mu_x` (1) + `sigma_x` (1) = 10 exposure-model params
/// - `alpha` (1) + `beta_exp` (1) + `beta_y[6]` (6) + `sigma_y` (1) = 9 outcome-model params
///
/// Total = 19 surviving + 180 eliminated = 199D -> 19D!
const EXPOSURE_199D_SRC: &str = r"
model exposure_199d[N, Px, Py](
    Z_x: real[N, Px],
    Z_y: real[N, Py],
    x_meas: real[N],
    se: positive[N],
    x_missing: bool[N],
    y: real[N]
) {
    mu_x ~ normal(0.0, 3.0)
    plate p in Px {
        beta_x[p] ~ normal(0.0, 1.0)
    }
    sigma_x: positive ~ half_normal(2.0)

    alpha ~ normal(0.0, 5.0)
    beta_exp ~ normal(0.0, 2.0)
    plate q in Py {
        beta_y[q] ~ normal(0.0, 1.0)
    }
    sigma_y: positive ~ half_normal(2.0)

    x_pred = mu_x + Z_x @ beta_x
    y_cov = alpha + Z_y @ beta_y

    plate i in N {
        x_true[i] ~ normal(x_pred[i], sigma_x)
        observe x_meas[i] ~ normal(x_true[i], se[i]) | mi(x_missing[i])
        observe y[i] ~ normal(y_cov[i] + beta_exp * x_true[i], sigma_y)
    }
}
";

#[test]
#[allow(clippy::cast_precision_loss)]
fn exposure_199d_to_19d_collapses_and_passes_audit_with_nan_missing() {
    let reg = ModuleRegistry::new();
    let model = compile_source(EXPOSURE_199D_SRC, &reg, None).expect("compile exposure_199d");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan exposure_199d");

    assert_eq!(plan.multi_obs_eliminations.len(), 1);
    let elim = &plan.multi_obs_eliminations[0];
    assert_eq!(elim.eliminated_name, "x_true");
    assert_eq!(elim.obs_factors.len(), 2);
    assert_eq!(elim.certificate.rule_id, RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG);
    assert_eq!(
        elim.certificate.theorem,
        THEOREM_LOGQUAD_MULTI_OBS_BLOCK_DIAG
    );

    let n = 180usize;
    let px = 8usize;
    let py = 6usize;

    let mut dim_sizes = BTreeMap::new();
    dim_sizes.insert("N".to_owned(), n);
    dim_sizes.insert("Px".to_owned(), px);
    dim_sizes.insert("Py".to_owned(), py);

    let explain = plan.explain(&dim_sizes);
    assert!(
        explain.contains("199 → 19 sampling dimensions"),
        "expected 199 -> 19 collapse in explain, got:\n{explain}"
    );
    assert!(
        explain.contains(RULE_LOGQUAD_MULTI_OBS_BLOCK_DIAG),
        "expected rule in explain, got:\n{explain}"
    );

    let mut z_x = Vec::with_capacity(n * px);
    for i in 0..n {
        for p in 0..px {
            z_x.push(((i * 7 + p * 13) as f64 * 0.17).sin() * 0.5);
        }
    }
    let mut z_y = Vec::with_capacity(n * py);
    for i in 0..n {
        for q in 0..py {
            z_y.push(((i * 5 + q * 11) as f64 * 0.23).cos() * 0.5);
        }
    }

    // ~30% missing x_meas entries filled with ACTUAL f64::NAN!
    let mut x_missing = Vec::with_capacity(n);
    let mut x_meas = Vec::with_capacity(n);
    let mut se = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for i in 0..n {
        let is_miss = i % 3 == 0;
        x_missing.push(i64::from(is_miss));
        let x_val = ((i as f64) * 0.13).sin() * 1.4 + 0.2;
        if is_miss {
            x_meas.push(f64::NAN);
        } else {
            x_meas.push(x_val + ((i as f64) * 0.31).cos() * 0.15);
        }
        se.push(0.2 + 0.05 * ((i % 7) as f64));
        y.push(0.6 + 1.25 * x_val + ((i as f64) * 0.41).sin() * 0.4);
    }

    let data = BoundData::new()
        .with_dim("N", n)
        .with_dim("Px", px)
        .with_dim("Py", py)
        .with_reals("Z_x", z_x)
        .with_reals("Z_y", z_y)
        .with_reals("x_meas", x_meas)
        .with_reals("se", se)
        .with_ints("x_missing", x_missing)
        .with_reals("y", y);

    let post = ReducedPosterior::bind(plan.clone(), &data).expect("bind exposure_199d");
    assert_eq!(post.layout().total_dim, 19);

    let report = audit_plan(&plan, &data).expect("audit exposure_199d");
    assert!(
        report.passed,
        "exposure_199d value audit failed: max_diff={:.3e}, report={report:?}",
        report.max_diff
    );
    assert!(
        report.max_diff < 1e-10,
        "expected max_diff < 1e-10, got {:.3e}",
        report.max_diff
    );
    assert!(
        report.grad_passed,
        "exposure_199d grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified certificate"
    );
    eprintln!(
        "exposure_199d audit OK: 199 -> {} dims, max_diff={:.3e}, grad_max_diff={:.3e}",
        post.layout().total_dim,
        report.max_diff,
        report.grad_max_diff
    );
}

#[test]
fn affine_variants_indexed_map_and_all_missing_pass_audit() {
    let reg = ModuleRegistry::new();

    // 1. Subtracted slope `a - b * x[i]`, commuted `b * x[i] + a`, 3-term `a + b * x[i] + c * z[i]`,
    //    AND `IndexedMap` with an all-missing group (group 2 has all obs masked with NaN!).
    let src = r"
model multi_variants[G, N](
    grp: index[G][N],
    z: real[N],
    y1: real[G],
    se1: positive[G],
    m1: bool[G],
    y2: real[N],
    m2: bool[N],
    y3: real[G]
) {
    mu ~ normal(0.0, 3.0)
    tau: positive ~ half_normal(2.0)
    a ~ normal(0.0, 3.0)
    b ~ normal(0.0, 2.0)
    c ~ normal(0.0, 2.0)
    sigma2: positive ~ half_normal(2.0)
    sigma3: positive ~ half_normal(2.0)

    plate g in G {
        x[g] ~ normal(mu, tau)
        observe y1[g] ~ normal(a - b * x[g], se1[g]) | mi(m1[g])
        observe y3[g] ~ normal(b * x[g] + a, sigma3) | mi(m1[g])
    }
    plate i in N {
        observe y2[i] ~ normal(a + b * x[grp[i]] + c * z[i], sigma2) | mi(m2[i])
    }
}
";
    let model = compile_source(src, &reg, None).expect("compile multi_variants");
    let plan = compile_plan(&model, CompileOptions::default()).expect("plan multi_variants");
    assert_eq!(plan.multi_obs_eliminations.len(), 1);
    assert_eq!(plan.multi_obs_eliminations[0].obs_factors.len(), 3);

    // Group 2 has ALL observations masked (both direct plate and indexed map) with NaN!
    let data = BoundData::new()
        .with_dim("G", 4)
        .with_dim("N", 6)
        .with_indices("grp", &[0, 0, 1, 2, 2, 3])
        .with_reals("z", vec![0.4, -0.7, 1.2, 0.3, -0.5, 0.8])
        .with_reals("y1", vec![1.1, -0.4, f64::NAN, 0.9])
        .with_reals("se1", vec![0.3, 0.5, 0.4, 0.25])
        .with_ints("m1", vec![0, 0, 1, 0])
        .with_reals("y2", vec![0.5, 1.2, -0.3, f64::NAN, f64::NAN, 2.0])
        .with_ints("m2", vec![0, 0, 0, 1, 1, 0])
        .with_reals("y3", vec![-0.2, 0.7, f64::NAN, 1.5]);

    let report = audit_plan(&plan, &data).expect("audit multi_variants");
    assert!(
        report.passed && report.max_diff < 1e-10,
        "multi_variants value audit failed: max_diff={:.3e}",
        report.max_diff
    );
    assert!(
        report.grad_passed,
        "multi_variants grad audit failed: grad_max_diff={:.3e}",
        report.grad_max_diff
    );

    // 2. All groups completely missing with NaN observations.
    let all_miss_src = r"
model all_miss_audit[N](x_meas: real[N], se: positive[N], x_missing: bool[N]) {
    mu ~ normal(0.0, 4.0)
    tau: positive ~ half_normal(2.0)
    plate i in N {
        x[i] ~ normal(mu, tau)
        observe x_meas[i] ~ normal(x[i], se[i]) | mi(x_missing[i])
    }
}
";
    let m_all = compile_source(all_miss_src, &reg, None).expect("compile all_miss_audit");
    let p_all = compile_plan(&m_all, CompileOptions::default()).expect("plan all_miss_audit");
    assert_eq!(p_all.multi_obs_eliminations.len(), 1);
    let d_all = BoundData::new()
        .with_dim("N", 5)
        .with_reals("x_meas", vec![f64::NAN; 5])
        .with_reals("se", vec![0.4; 5])
        .with_ints("x_missing", vec![1; 5]);
    let rep_all = audit_plan(&p_all, &d_all).expect("audit all_miss_audit");
    assert!(
        rep_all.passed && rep_all.max_diff < 1e-10,
        "all_miss_audit value failed: max_diff={:.3e}",
        rep_all.max_diff
    );
    assert!(
        rep_all.grad_passed,
        "all_miss_audit grad failed: grad_max_diff={:.3e}",
        rep_all.grad_max_diff
    );
}
