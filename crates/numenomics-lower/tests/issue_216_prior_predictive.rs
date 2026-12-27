//! Regression tests for Numenomics/numenomics#216 in `numenomics-lower`:
//! - `PriorPredictive` forward sampling for `kumaraswamy(a, b)` (exact inverse-CDF moments & bounds)
//! - `PriorPredictive` forward sampling for `pow(x, a)` and `atan(...)`
//! - `PriorPredictive` / `SBC` handling of chained modifiers (`| trunc(...) | weight(...)`, `| cens(...) | weight(...)`)

use numenomics_lower::{PriorPredictive, SbcConfig, run_sbc};
use numenomics_passes::BoundData;
use numenomics_ref::DataEnv;
use numenomics_syntax::{ModuleRegistry, compile_source};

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
