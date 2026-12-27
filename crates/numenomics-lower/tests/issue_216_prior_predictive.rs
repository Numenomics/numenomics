//! Regression tests for Numenomics/numenomics#216 in `numenomics-lower`:
//! - `PriorPredictive` forward sampling for `kumaraswamy(a, b)` (exact inverse-CDF moments & bounds)
//! - `PriorPredictive` forward sampling for `pow(x, a)` and `atan(...)`
//! - `PriorPredictive` / `SBC` handling of chained modifiers (`| trunc(...) | weight(...)`, `| cens(...) | weight(...)`)

use numenomics_lower::{PointwiseLogLik, PriorPredictive, SbcConfig, run_sbc};
use numenomics_model::{FactorKind, FactorRole, Outcome};
use numenomics_passes::BoundData;
use numenomics_ref::{DataEnv, ParamEnv, RefInterpreter};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

#[test]
fn prior_predictive_samples_kumaraswamy_accurately() {
    let src = r"
model kum_pp[Obs](y: real[Obs]) {
    p: unit ~ kumaraswamy(2.0, 3.0)
    plate i in Obs {
        observe y[i] ~ kumaraswamy(2.0, 3.0)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("kum_pp")).expect("compile");
    let data = DataEnv::new().with_dim("Obs", 4);

    let n_draws = 4000u64;
    let mut sum_p = 0.0;
    let mut sum_y = 0.0;
    let mut count_y = 0usize;
    for seed in 0..n_draws {
        let draw = PriorPredictive
            .sample(&model, &data, seed)
            .expect("kumaraswamy prior predictive draw");
        let p = draw.params.reals["p"][0];
        assert!(p > 0.0 && p < 1.0, "p out of (0, 1): {p}");
        sum_p += p;
        for &y in &draw.y_sim["y"] {
            assert!(y > 0.0 && y < 1.0, "y out of (0, 1): {y}");
            sum_y += y;
            count_y += 1;
        }
    }
    // Analytical mean of Kumaraswamy(2, 3) is 3 * B(1.5, 3) = 16 / 35 ≈ 0.457142857.
    let expected_mean = 16.0 / 35.0;
    #[allow(clippy::cast_precision_loss)]
    let mean_p = sum_p / (n_draws as f64);
    #[allow(clippy::cast_precision_loss)]
    let mean_y = sum_y / (count_y as f64);
    assert!(
        (mean_p - expected_mean).abs() < 0.02,
        "mean_p={mean_p}, expected={expected_mean}"
    );
    assert!(
        (mean_y - expected_mean).abs() < 0.015,
        "mean_y={mean_y}, expected={expected_mean}"
    );
}

#[test]
fn prior_predictive_handles_pow_and_atan() {
    let src = r"
model trig_and_pow[Obs](x: real[Obs], y: real[Obs]) {
    a: positive ~ exponential(1)
    plate i in Obs {
        observe y[i] ~ normal(atan(pow(x[i], a)), 1.0)
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("trig_and_pow")).expect("compile");
    let data = DataEnv::new()
        .with_dim("Obs", 3)
        .with_reals("x", vec![0.5, 1.2, 2.0]);
    let draw = PriorPredictive
        .sample(&model, &data, 42)
        .expect("pow + atan prior predictive draw");
    assert_eq!(draw.y_sim["y"].len(), 3);
    assert!(draw.y_sim["y"].iter().all(|v| v.is_finite()));
}

#[test]
fn chained_modifiers_respected_in_prior_predictive_and_sbc() {
    // `| trunc(0.0, 2.0) | weight(w[i])`: PriorPredictive must still honor `trunc(0.0, 2.0)`,
    // and SBC must refuse the model because `weight` is present inside the chain.
    let src = r"
model trunc_weighted[N](y: real[N], w: real[N]) {
    mu ~ normal(1.0, 0.5)
    plate i in N {
        observe y[i] ~ normal(mu, 1.0) | trunc(0.0, 2.0) | weight(w[i])
    }
}
";
    let reg = ModuleRegistry::new();
    let model = compile_source(src, &reg, Some("trunc_weighted")).expect("compile");
    let data = DataEnv::new()
        .with_dim("N", 4)
        .with_reals("w", vec![1.0, 2.0, 0.5, 1.5]);
    for seed in 0..20 {
        let draw = PriorPredictive
            .sample(&model, &data, seed)
            .expect("trunc + weight prior predictive");
        assert!(
            draw.y_sim["y"].iter().all(|&y| (0.0..=2.0).contains(&y)),
            "truncated draw escaped [0, 2]: {:?}",
            draw.y_sim["y"]
        );
    }

    let bound = BoundData::new()
        .with_dim("N", 4)
        .with_reals("w", vec![1.0, 2.0, 0.5, 1.5]);
    let err = run_sbc(&model, &bound, &SbcConfig::default())
        .expect_err("SBC must refuse chained weight modifier");
    assert!(
        err.contains("weight"),
        "expected weight refusal, got: {err}"
    );
}

#[test]
fn pointwise_log_lik_matches_ref_on_chained_modifiers() {
    let reg = ModuleRegistry::new();

    // 1. `| cens(...) | weight(...)`
    let cens_src = r"
model surv[NCens](t_cens: real[NCens], w_cens: real[NCens]) {
    rate: positive ~ gamma(2.0, 1.0)
    plate j in NCens {
        observe t_cens[j] ~ exponential(rate) | cens(t_cens[j], _) | weight(w_cens[j])
    }
}
";
    let cens_model = compile_source(cens_src, &reg, Some("surv")).expect("compile surv");
    let cens_data = DataEnv::new()
        .with_dim("NCens", 3)
        .with_reals("t_cens", vec![0.5, 1.2, 2.5])
        .with_reals("w_cens", vec![1.0, 2.5, 0.0]);
    let cens_params = ParamEnv {
        reals: BTreeMap::from([("rate".into(), vec![1.4])]),
        discrete: BTreeMap::new(),
    };
    let pw = PointwiseLogLik
        .eval(&cens_model, &cens_data, &cens_params)
        .expect("pointwise cens+weight");
    let mut obs_only = cens_model.clone();
    obs_only.factors.retain(|f| {
        matches!(
            f.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            }
        )
    });
    let Outcome::Finite(ref_total) =
        RefInterpreter::new(&obs_only).eval_log_density(&cens_data, &cens_params)
    else {
        panic!("expected finite ref total for cens+weight");
    };
    assert_eq!(pw.log_lik.len(), 3);
    // Exponential right-censored lccdf(t) = -rate * t, scaled by w.
    for (idx, (&got, (&t, &w))) in pw
        .log_lik
        .iter()
        .zip([0.5, 1.2, 2.5].iter().zip(&[1.0, 2.5, 0.0]))
        .enumerate()
    {
        let want = w * (-1.4 * t);
        assert!(
            (got - want).abs() < 1e-12,
            "cens+weight obs {idx}: got={got}, want={want}"
        );
    }
    assert!(
        (pw.total - ref_total).abs() < 1e-12,
        "cens+weight total={}, ref={ref_total}",
        pw.total
    );
}

#[test]
fn pointwise_log_lik_matches_ref_on_mi_trunc_weight() {
    let reg = ModuleRegistry::new();
    let mi_src = r"
model mi_trunc_w[N](y: real[N], miss: bool[N], w: real[N]) {
    mu ~ normal(0.0, 2.0)
    sigma: positive ~ exponential(1.0)
    plate i in N {
        observe y[i] ~ normal(mu, sigma) | mi(miss[i]) | trunc(0.0, 5.0) | weight(w[i])
    }
}
";
    let mi_model = compile_source(mi_src, &reg, Some("mi_trunc_w")).expect("compile mi_trunc_w");
    let mi_data = DataEnv::new()
        .with_dim("N", 3)
        .with_reals("y", vec![1.2, f64::NAN, 3.4])
        .with_bools("miss", &[false, true, false])
        .with_reals("w", vec![2.0, 1.5, 0.0]);
    let mi_params = ParamEnv {
        reals: BTreeMap::from([("mu".into(), vec![1.5]), ("sigma".into(), vec![0.8])]),
        discrete: BTreeMap::new(),
    };
    let pw_mi = PointwiseLogLik
        .eval(&mi_model, &mi_data, &mi_params)
        .expect("pointwise mi+trunc+weight");
    let mut mi_obs_only = mi_model.clone();
    mi_obs_only.factors.retain(|f| {
        matches!(
            f.kind,
            FactorKind::Dist {
                role: FactorRole::Observed,
                ..
            }
        )
    });
    let Outcome::Finite(ref_mi_total) =
        RefInterpreter::new(&mi_obs_only).eval_log_density(&mi_data, &mi_params)
    else {
        panic!("expected finite ref total for mi+trunc+weight");
    };
    assert_eq!(
        pw_mi.log_lik.len(),
        2,
        "missing observation must be excluded from pointwise log_lik"
    );
    assert_eq!(
        pw_mi.log_lik[1], 0.0,
        "zero-weight observed entry y[2] must contribute 0.0"
    );
    assert!(
        (pw_mi.total - ref_mi_total).abs() < 1e-12,
        "mi+trunc+weight total={}, ref={ref_mi_total}",
        pw_mi.total
    );
}
