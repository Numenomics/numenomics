//! Prior SBC regression tests:
//! 1. Pass 4 `LogQuad`/`BlockDiag` collapse (`demo.schools`: `7 -> 3 -> 7`) is SBC-calibrated
//!    including the derived `joint_log_lik` test quantity.
//! 2. Pass 5 automatic non-centering (`schools_logit`) is SBC-calibrated with verified
//!    rewrite certificates.
//! 3. `evaluate_sbc_ranks` reliably rejects miscalibrated ranks and `primed_bounds`
//!    (Primed-Prior SBC, arXiv:2408.06504) truncates the prior of generator and sampler alike.

use numenomics_lower::{
    JOINT_LOG_LIK_NAME, PriorPredictive, SampleConfig, SbcConfig, evaluate_sbc_ranks, run_sbc,
};
use numenomics_model::Model;
use numenomics_passes::BoundData;
use numenomics_ref::DataEnv;
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

const SCHOOLS_NUM: &str = r"
module demo.schools

model schools[School, Obs](school: index[School][Obs], y: real[Obs]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    sigma: positive ~ exponential(1)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ normal(alpha[school[i]], sigma)
    }
    emit school_mean = alpha
}
";

const SCHOOLS_LOGIT_NUM: &str = r"
module demo.schools_logit

model schools_logit[School, Obs: nested(School, school)](
    school: index[School][Obs],
    y: int[Obs]
) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate g in School {
        alpha[g] ~ normal(mu, tau)
    }
    plate i in Obs {
        observe y[i] ~ bernoulli_logit(alpha[school[i]])
    }
    emit school_effect = alpha
}
";

#[test]
fn gate5_sbc_pass4_schools_collapse_calibrated() {
    let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");
    let school_idx = vec![0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 12)
        .with_indices("school", &school_idx);

    let cfg = SbcConfig {
        n_sims: 24,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 42,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -6.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run sbc on schools");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 7, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 3, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 4 cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(report.passed, "expected Pass 4 SBC to pass:\n{summary}");

    let joint_ll = report
        .quantities
        .iter()
        .find(|q| q.name == JOINT_LOG_LIK_NAME)
        .expect("joint_log_lik must be tracked");
    assert!(
        joint_ll.passed,
        "expected joint_log_lik to be calibrated:\n{summary}"
    );
    assert_eq!(joint_ll.n_sims, 24);
    assert_eq!(joint_ll.max_rank, 160);
}

#[test]
fn gate5_sbc_pass5_non_center_funnel_calibrated() {
    let model = compile_source(
        SCHOOLS_LOGIT_NUM,
        &ModuleRegistry::new(),
        Some("schools_logit"),
    )
    .expect("compile schools_logit");
    let school_idx = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &school_idx);

    let cfg = SbcConfig {
        n_sims: 20,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 101,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -6.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run sbc on schools_logit");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 6, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 6, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 5 cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(report.passed, "expected Pass 5 SBC to pass:\n{summary}");
}

#[test]
fn gate5_sbc_detects_miscalibration_and_supports_primed_bounds() {
    // 1. Strongly biased ranks must decisively fail Säilynoja/Modrák log_gamma check.
    let biased_ranks: Vec<usize> = (0..24).collect();
    let bad = evaluate_sbc_ranks("biased_param", &biased_ranks, 160, -6.0);
    assert!(!bad.passed, "biased ranks must fail SBC: {bad:?}");
    assert!(
        bad.log_gamma < -10.0,
        "expected log_gamma < -10.0, got {}",
        bad.log_gamma
    );

    // 2. Well-spread uniform ranks must pass calibration cleanly.
    let uniform_ranks: Vec<usize> = (0..24).map(|i| i * 7).collect();
    let good = evaluate_sbc_ranks("uniform_param", &uniform_ranks, 160, -6.0);
    assert!(good.passed, "uniform ranks should pass SBC: {good:?}");
    assert!(good.coverage_50 > 0.3 && good.coverage_50 < 0.7);

    // 3. Primed-Prior SBC (2408.06504) filters prior draws outside bounds and records acceptance rate.
    let model = compile_source(SCHOOLS_NUM, &ModuleRegistry::new(), Some("schools"))
        .expect("compile schools");
    let school_idx = vec![0, 0, 1, 1, 2, 2, 3, 3];
    let template = BoundData::new()
        .with_dim("School", 4)
        .with_dim("Obs", 8)
        .with_indices("school", &school_idx);

    let mut primed_bounds = BTreeMap::new();
    primed_bounds.insert("mu".to_owned(), (-1.0, 1.0));
    primed_bounds.insert("tau".to_owned(), (0.1, 2.0));

    let cfg = SbcConfig {
        n_sims: 6,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 40,
            n_draws: 40,
            seed: 7,
        },
        optimize_level: 6,
        primed_bounds,
        include_joint_log_lik: true,
        max_tracked_params: 6,
        log_gamma_threshold: -12.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run primed sbc");
    assert_eq!(report.n_sims, 6);
    assert_eq!(report.n_failed_sims, 0);
    assert!(
        report.primed_acceptance_rate > 0.0 && report.primed_acceptance_rate < 1.0,
        "expected priming to reject some out-of-bounds prior draws, got {}",
        report.primed_acceptance_rate
    );
}

fn compile(source: &str) -> Model {
    compile_source(source, &ModuleRegistry::new(), None).expect("compile")
}

fn primed_cfg(n_sims: usize, bounds: &[(&str, (f64, f64))]) -> SbcConfig {
    SbcConfig {
        n_sims,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 200,
            n_draws: 100,
            seed: 11,
        },
        primed_bounds: bounds.iter().map(|&(k, v)| (k.to_owned(), v)).collect(),
        // Many simulations and a strict threshold: chance rarely reaches it, a wrong prior does.
        log_gamma_threshold: -10.0,
        ..SbcConfig::default()
    }
}

const WEAK: &str = "model weak[N](y: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1000)
    }
}
";

/// The data say nothing here, so the posterior is the prior. Fitting the unrestricted prior to
/// parameters drawn inside `[-0.1, 0.1]` put every rank within `[68, 125]` of 200.
#[test]
fn primed_sbc_infers_under_the_prior_it_simulates_from() {
    let template = BoundData::new().with_dim("N", 2);
    let cfg = primed_cfg(1000, &[("mu", (-0.1, 0.1))]);
    let model = compile(WEAK);
    let report = run_sbc(&model, &template, &cfg).expect("primed sbc");
    assert!(report.passed, "{}", report.to_text());
    assert_eq!(report.model_hash, model.content_hash().to_hex());
    assert!((report.primed_acceptance_rate - 0.0797).abs() < 0.02);
    let mu = &report.quantities[0];
    assert_eq!((mu.name.as_str(), mu.max_rank), ("mu", 200));
    assert!((mu.coverage_50 - 0.5).abs() < 0.07, "{}", mu.coverage_50);
    let (lo, hi) = (mu.ranks.iter().min(), mu.ranks.iter().max());
    assert!(lo < Some(&10) && hi > Some(&190), "{lo:?} {hi:?}");
}

#[test]
fn primed_sbc_is_calibrated_through_an_elimination() {
    let source = "model m[School](y: real[School], sigma: positive[School]) {
    mu ~ normal(0, 5)
    tau: positive ~ half_normal(5)
    plate j in School {
        theta[j] ~ normal(mu, tau)
        observe y[j] ~ normal(theta[j], sigma[j])
    }
}
";
    let template = BoundData::new()
        .with_dim("School", 3)
        .with_reals("sigma", vec![4.0, 6.0, 9.0]);
    let cfg = primed_cfg(300, &[("mu", (-3.0, 2.0)), ("tau", (0.5, 4.0))]);
    let report = run_sbc(&compile(source), &template, &cfg).expect("primed sbc");
    assert!(report.passed, "{}", report.to_text());
    assert!(report.primed_acceptance_rate < 1.0);
    assert_eq!(report.certificates_verified, 1);
}

#[test]
fn primed_bounds_that_cannot_be_applied_are_refused() {
    let source = "model m[N, K](y: real[N], s: positive) {
    mu ~ normal(0, 1)
    tau: positive ~ exponential(1)
    x: interval(-1, 2) ~ uniform(-1, 2)
    v: real[K] ~ normal(0, 1)
    p: simplex[K] ~ dirichlet(ones(K))
    d = 2 * mu
    plate i in N {
        observe y[i] ~ normal(mu, s)
    }
}
";
    let source = source.replace("[N, K]", "[N, seq K]");
    let model = compile(&source);
    let template = BoundData::new()
        .with_dim("N", 2)
        .with_dim("K", 2)
        .with_reals("s", vec![1.0]);
    let run = |name, bounds| run_sbc(&model, &template, &primed_cfg(2, &[(name, bounds)]));
    for (name, bounds, why) in [
        ("nope", (0.0, 1.0), "no parameter of this name"),
        ("v[0]", (0.0, 1.0), "name the whole parameter"),
        ("y", (0.0, 1.0), "only a parameter"),
        ("d", (0.0, 1.0), "only a parameter"),
        ("p", (0.0, 1.0), "cannot be combined"),
        ("tau", (-2.0, -1.0), "do not overlap"),
        ("x", (2.0, 3.0), "do not overlap"),
        ("mu", (1.0, 1.0), "lo < hi"),
    ] {
        let err = run(name, bounds).expect_err(name);
        assert!(err.contains(name) && err.contains(why), "{name}: {err}");
    }
    // Bounds that overlap the declared support are intersected with it.
    for (name, bounds) in [("x", (0.0, 5.0)), ("tau", (-1.0, 1.0)), ("v", (-1.0, 1.0))] {
        let report = run(name, bounds).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(report.n_failed_sims, 0, "{name}");
    }
}

/// `positive ~ normal` is a half-normal and `trunc` a truncated one, in the generator as in the
/// density.
#[test]
fn prior_draws_respect_declared_supports_and_truncation() {
    let model = compile(
        "model m[N](y: real[N]) {
    tau: positive ~ normal(0, 1)
    c: ordered[N] ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(0.1 * c[i], 1 + tau) | trunc(0, 1)
    }
}
",
    );
    let data = DataEnv::new().with_dim("N", 2);
    for seed in 0..200 {
        let draw = PriorPredictive.sample(&model, &data, seed).expect("draw");
        assert!(draw.params.reals["tau"][0] > 0.0);
        let c = &draw.params.reals["c"];
        assert!(c[0] < c[1]);
        assert!(draw.y_sim["y"].iter().all(|y| (0.0..=1.0).contains(y)));
    }

    let half_normal = compile(&WEAK.replace("mu ~", "mu: positive ~"));
    let template = BoundData::new().with_dim("N", 2);
    let report = run_sbc(&half_normal, &template, &primed_cfg(200, &[])).expect("sbc");
    assert!(report.passed, "{}", report.to_text());
}

#[test]
fn models_that_cannot_be_simulated_are_refused() {
    let template = BoundData::new()
        .with_dim("N", 2)
        .with_reals("w", vec![1.0, 2.0]);
    let base = "model m[N](y: real[N], w: real[N]) {
    mu ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(mu, 1)
    }
}
";
    let observe = "observe y[i] ~ normal(mu, 1)";
    for (from, to, why) in [
        (
            observe,
            "observe y[i] ~ normal(mu, 1)\n        observe y[i] ~ normal(mu, 2)",
            "more than one",
        ),
        (
            observe,
            "observe y[i] ~ normal(mu, 1) | weight(w[i])",
            "weight",
        ),
        (
            "mu ~ normal(0, 1)",
            "mu ~ normal(0, 1)\n    potential(mu) += mu * mu",
            "potential",
        ),
    ] {
        let source = base.replace(from, to);
        let err = run_sbc(&compile(&source), &template, &primed_cfg(2, &[])).expect_err(why);
        assert!(err.contains(why), "{source}: {err}");
    }
}

/// Prior draws of `param` in a model whose one parameter is declared as `decl`.
fn prior_draw(decl: &str, seed: u64) -> Result<Vec<f64>, String> {
    let model = compile(&format!(
        "model m[N, K](y: real[N]) {{
    {decl}
    plate i in N {{
        observe y[i] ~ normal(0, 1)
    }}
}}
"
    ));
    let data = DataEnv::new().with_dim("N", 3).with_dim("K", 3);
    let draw = PriorPredictive.sample(&model, &data, seed)?;
    Ok(draw.params.reals.get("v").cloned().unwrap_or_else(|| {
        let states = &draw.params.discrete["v"];
        (states.iter())
            .map(|&s| f64::from(u32::try_from(s).expect("state")))
            .collect()
    }))
}

/// `v: simplex[N] ~ normal(0, 1)` used to be simulated as three free normals (SBC scores near
/// -150). No amount of rejection draws from a set without volume.
#[test]
fn priors_that_cannot_reach_the_support_are_refused() {
    for (decl, why) in [
        ("v: simplex[K] ~ normal(0, 1)", "needs a `dirichlet` prior"),
        ("v: simplex[K] ~ beta(1, 1)", "needs a `dirichlet` prior"),
        (
            "v: chol_corr[K] ~ mv_normal(zeros(K), diag(ones(K)))",
            "needs a `lkj_corr_chol` prior",
        ),
        ("v: zero_sum[K] ~ normal(0, 1)", "a `zero_sum` vector"),
        ("v: unit_vector[K] ~ normal(0, 1)", "a `unit_vector`"),
        ("v: spd[K] ~ lkj_corr_chol(2)", "an `spd` matrix"),
        (
            "v: real[K] ~ dirichlet(ones(K))",
            "need a `simplex` parameter",
        ),
        (
            "v: ordered[K] ~ dirichlet(ones(K))",
            "need a `simplex` parameter",
        ),
        (
            "v: real[K, K] ~ lkj_corr_chol(2)",
            "need a `chol_corr` parameter",
        ),
        ("v: finite[K] ~ normal(0, 1)", "needs a discrete prior"),
        ("v ~ poisson(3)", "needs a continuous prior"),
        ("v: positive ~ poisson(3)", "needs a continuous prior"),
    ] {
        let err = prior_draw(decl, 1).expect_err(decl);
        assert!(err.contains(why) && err.contains("`v`"), "{decl}: {err}");
    }

    // SBC refuses the model at once instead of failing every simulation.
    let model = compile(
        "model m[N](y: real[N]) {
    v: simplex[N] ~ normal(0, 1)
    plate i in N {
        observe y[i] ~ normal(v[i], 1000)
    }
}
",
    );
    let template = BoundData::new().with_dim("N", 3);
    let err = run_sbc(&model, &template, &primed_cfg(2, &[])).expect_err("simplex ~ normal");
    assert!(err.contains("needs a `dirichlet` prior"), "{err}");
}

#[test]
fn supported_structured_priors_satisfy_their_constraint() {
    for seed in 0..50 {
        let draw = |decl: &str| prior_draw(decl, seed).unwrap_or_else(|e| panic!("{decl}: {e}"));
        let p = draw("v: simplex[K] ~ dirichlet(ones(K))");
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let z = draw("v: finite[K] ~ poisson(3)");
        assert!((0.0..3.0).contains(&z[0]), "{z:?}");
        // A correlation factor per level of a plate.
        let l = draw("plate i in N {\n        v[i]: chol_corr[K] ~ lkj_corr_chol(2)\n    }");
        assert_eq!(l.len(), 27);
        for (row, entries) in l.chunks(3).enumerate() {
            let norm: f64 = entries.iter().map(|x| x * x).sum();
            assert!((norm - 1.0).abs() < 1e-12 && entries[row % 3] > 0.0);
        }
        let c = draw("plate i in N {\n        v[i]: ordered[K] ~ normal(0, 1)\n    }");
        for row in c.chunks(3) {
            assert!(row[0] < row[1] && row[1] < row[2], "{c:?}");
        }
    }
}

/// Sorting independent draws is conditioning on their order only if they share a distribution.
#[test]
fn ordered_draws_with_different_means_are_conditioned_not_sorted() {
    let model = compile(
        "model m[N, seq K](y: real[N], m: real[K], s: real[K, K]) {
    c: ordered[K] ~ mv_normal(m, s)
    plate i in N {
        observe y[i] ~ normal(c[0], 1)
    }
}
",
    );
    let data = DataEnv::new()
        .with_dim("N", 1)
        .with_dim("K", 2)
        .with_reals("m", vec![1.0, -1.0])
        .with_reals("s", vec![1.0, 0.0, 0.0, 1.0]);
    let n = 4000_u32;
    let gap = (0..n)
        .map(|seed| {
            let draw = PriorPredictive.sample(&model, &data, u64::from(seed));
            let c = draw.expect("draw").params.reals["c"].clone();
            assert!(c[0] < c[1]);
            c[1] - c[0]
        })
        .sum::<f64>()
        / f64::from(n);
    // The gap is N(-2, 2) given that it is positive: its mean is 0.639, and 2.10 after sorting.
    assert!((gap - 0.639).abs() < 0.04, "{gap}");
}

#[test]
fn support_bounds_may_be_indexed_by_the_plate() {
    let model = compile(
        "model m[M](y: real[M], lo: real[M], hi: real[M]) {
    plate m in M {
        x[m]: interval(lo[m], hi[m]) ~ normal(0, 5)
        observe y[m] ~ normal(x[m], 1)
    }
}
",
    );
    let data = DataEnv::new()
        .with_dim("M", 3)
        .with_reals("lo", vec![-9.0, 0.0, 2.0])
        .with_reals("hi", vec![-1.0, 3.0, 9.0]);
    for seed in 0..100 {
        let draw = PriorPredictive.sample(&model, &data, seed).expect("draw");
        let x = &draw.params.reals["x"];
        assert!(-9.0 < x[0] && x[0] < -1.0, "{x:?}");
        assert!(0.0 < x[1] && x[1] < 3.0, "{x:?}");
        assert!(2.0 < x[2] && x[2] < 9.0, "{x:?}");
    }
}

/// `y[1, 0]` used to land on `y[2 * 1 + 2 * 0]` and `y[0, 1]` on `y[2 * 0 + 2 * 1]`.
#[test]
fn indexed_targets_land_on_the_element_they_name() {
    for (outer, inner) in [("a in A", "b in B"), ("b in B", "a in A")] {
        let model = compile(
            &format!(
                "model m[A, B, C](y: real[A, B, C], mean: real[A, B, C]) {{
    plate {outer} {{
        plate {inner} {{
            u[a, b] ~ normal(mean[a, b, 0], 0.001)
            plate c in C {{
                observe y[a, b, c] ~ normal(mean[a, b, c], 0.001)
            }}
        }}
    }}
}}
"
            )
            .replace("B, C](y", "B, seq C](y"),
        );
        for (a, b, c) in [(2, 2, 1), (2, 2, 2), (2, 3, 4), (3, 2, 2)] {
            let len = u32::try_from(a * b * c).expect("small");
            let mean: Vec<f64> = (0..len).map(f64::from).collect();
            let data = DataEnv::new()
                .with_dim("A", a)
                .with_dim("B", b)
                .with_dim("C", c)
                .with_reals("mean", mean.clone());
            let draw = PriorPredictive.sample(&model, &data, 1).expect("draw");
            let near = |x: &[f64], m: &mut dyn Iterator<Item = f64>| {
                x.iter().zip(m).all(|(x, m)| (x - m).abs() < 0.1)
            };
            assert_eq!(draw.y_sim["y"].len(), mean.len());
            assert!(near(&draw.y_sim["y"], &mut mean.iter().copied()));
            let u = &draw.params.reals["u"];
            assert_eq!(u.len(), a * b);
            assert!(near(u, &mut mean.iter().copied().step_by(c)));
        }
    }
}

#[test]
fn a_matrix_that_is_not_a_covariance_is_refused() {
    let run = |family: &str, matrix: [f64; 4]| {
        let model = compile(&format!(
            "model m[N, K](y: real[N], s: real[K, K]) {{
    v: real[K] ~ {family}(zeros(K), s)
    plate i in N {{
        observe y[i] ~ normal(0, 1)
    }}
}}
"
        ));
        let data = DataEnv::new()
            .with_dim("N", 1)
            .with_dim("K", 2)
            .with_reals("s", matrix.to_vec());
        PriorPredictive.sample(&model, &data, 1).map(|_| ())
    };
    let shear = [1.0, 99.0, 0.0, 1.0];
    let err = run("mv_normal", shear).expect_err("asymmetric");
    assert!(err.contains("symmetric"), "{err}");
    let err = run("mv_normal_chol", shear).expect_err("upper entry");
    assert!(err.contains("lower triangular"), "{err}");
    assert_eq!(run("mv_normal", [2.0, 0.5, 0.5, 1.0]), Ok(()));
    assert_eq!(run("mv_normal_chol", [2.0, 0.0, 0.5, 1.0]), Ok(()));
}

/// From the second element on, `v[t]` used to read its own undrawn value as 0.
#[test]
fn reading_an_element_before_it_is_drawn_is_an_error() {
    let chain = "model m[seq T](y: real[T]) {
    plate t in T {
        v[t] ~ normal(select(t > 0, v[t - 1], 5), 0.001)
        observe y[t] ~ normal(v[t], 1)
    }
}
";
    let data = DataEnv::new().with_dim("T", 4);
    let circular = compile(&chain.replace("v[t - 1]", "v[t]"));
    let err = PriorPredictive
        .sample(&circular, &data, 1)
        .expect_err("circular prior");
    assert!(err.contains("finite mean"), "{err}");
    let draw = PriorPredictive.sample(&compile(chain), &data, 1);
    let v = draw.expect("random walk").params.reals["v"].clone();
    assert!(v.iter().all(|x| (x - 5.0).abs() < 0.1), "{v:?}");
}

/// Mean of `f(c)` over `n` prior draws.
fn prior_mean(model: &Model, data: &DataEnv, n: u32, f: impl Fn(&[f64]) -> f64) -> f64 {
    let value = |seed| {
        let draw = PriorPredictive.sample(model, data, u64::from(seed));
        f(&draw.expect("draw").params.reals["c"])
    };
    (0..n).map(value).sum::<f64>() / f64::from(n)
}

/// Row 1 reads row 0 while it is drawn, so row 0 must not be sorted afterwards: the mean of row
/// 1 is centered at `c[0, 0]`, and used to end up 0.55 above it.
#[test]
fn ordered_rows_that_read_earlier_rows_are_not_sorted_afterwards() {
    let source = "model m[seq T, seq K](y: real[T]) {
    plate t in T {
        c[t]: ordered[K] ~ normal(select(t > 0, c[t - 1, 0], 0), 1)
        observe y[t] ~ normal(c[t, 0], 1)
    }
}
";
    let data = DataEnv::new().with_dim("T", 2).with_dim("K", 2);
    let gap = |c: &[f64]| {
        assert!(c[0] < c[1] && c[2] < c[3], "{c:?}");
        f64::midpoint(c[2], c[3]) - c[0]
    };
    let mean = prior_mean(&compile(source), &data, 6000, gap);
    assert!(mean.abs() < 0.05, "{mean}");

    // The same read, in a truncation bound: every element of row 1 is above `c[0, 0]`.
    let truncated = source.replace(
        "normal(select(t > 0, c[t - 1, 0], 0), 1)",
        "normal(0, 1) | trunc(select(t > 0, c[t - 1, 0], -9), 9)",
    );
    assert_ne!(source, truncated);
    let above = |c: &[f64]| {
        assert!(c[0] < c[1] && c[2] < c[3], "{c:?}");
        f64::from(u8::from(c[2] >= c[0]))
    };
    let share = prior_mean(&compile(&truncated), &data, 500, above);
    assert!((share - 1.0).abs() < 1e-12, "{share}");
}

/// `s` was computed when only `v[0]` was drawn and never again, so `relu(v)` was 0 from the
/// second element on and `v` itself NaN.
#[test]
fn definitions_of_a_random_walk_are_evaluated_from_all_of_it() {
    for (definition, inverse) in [
        ("relu(v)", (|s| s) as fn(f64) -> f64),
        ("v", |s| s),
        ("exp(v)", f64::ln),
    ] {
        let model = compile(&format!(
            "model m[seq T](y: real[T]) {{
    plate t in T {{
        v[t] ~ normal(select(t > 0, v[t - 1], 5), 0.01)
    }}
    s = {definition}
    r = 2 * s
    plate t in T {{
        observe y[t] ~ normal(r[t], 0.001)
    }}
}}
"
        ));
        let data = DataEnv::new().with_dim("T", 5);
        for seed in 0..20 {
            let draw = PriorPredictive
                .sample(&model, &data, seed)
                .unwrap_or_else(|e| panic!("{definition}: {e}"));
            let v = &draw.params.reals["v"];
            for (v, y) in v.iter().zip(&draw.y_sim["y"]) {
                let got = inverse(y / 2.0);
                assert!((got - v).abs() < 0.005, "{definition}: {got} {v}");
            }
        }
    }
}
