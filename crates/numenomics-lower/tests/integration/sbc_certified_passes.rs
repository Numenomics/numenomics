//! SBC conformance suite across certified compiler passes:
//! 1. Zero-boilerplate [`run_sbc`] directly on Pass 3 exact HMM marginalization
//!    (`hmm_ordered` with `mu: ordered[State] ~ normal(0, 2)` and `select(t > 0, ...)`).
//! 2. Zero-boilerplate [`run_sbc`] directly on Pass 4 multivariate `BlockDiag(k)`
//!    varying slopes (`radon`-style `(1 + x | group)` with `diag(tau) @ l_omega` and
//!    `lkj_corr_chol(2)`).
//! 3. `slean`-style structural bounds and non-finite validation in
//!    [`NumFit::from_json_str`].

use numenomics_lower::{JOINT_LOG_LIK_NAME, NumFit, SampleConfig, SbcConfig, run_sbc};
use numenomics_passes::{BoundData, CompileOptions, compile_plan};
use numenomics_syntax::{ModuleRegistry, compile_source};
use std::collections::BTreeMap;

const HMM_ORDERED_NUM: &str = r"
module demo.hmm_ordered

model hmm_ordered[seq Time, State](y: real[Time]) {
    pi: simplex[State] ~ dirichlet(ones(State))
    plate s in State {
        trans[s]: simplex[State] ~ dirichlet(ones(State))
    }
    mu: ordered[State] ~ normal(0, 2)
    sigma: positive ~ exponential(1)
    plate t in Time {
        z[t]: finite[State] ~ categorical(select(t > 0, trans[z[t - 1]], pi))
        observe y[t] ~ normal(mu[z[t]], sigma)
    }
}
";

const RADON_VARYING_SLOPES_NUM: &str = r"
module canonical.radon

model varying_slopes[Group, K, Obs](
    X: real[Obs, K],
    group: index[Group][Obs],
    y: real[Obs]
) {
    mu: real[K] ~ normal(0, 5)
    tau: positive[K] ~ half_normal(2)
    l_omega: chol_corr[K] ~ lkj_corr_chol(2)
    sigma: positive ~ half_normal(2)
    l_cov = diag(tau) @ l_omega
    plate g in Group {
        beta[g]: real[K] ~ mv_normal_chol(mu, l_cov)
    }
    plate i in Obs {
        observe y[i] ~ normal(dot(X[i], beta[group[i]]), sigma)
    }
}
";

#[test]
fn gate9_run_sbc_directly_on_pass3_hmm() {
    let model = compile_source(HMM_ORDERED_NUM, &ModuleRegistry::new(), Some("hmm_ordered"))
        .expect("compile hmm_ordered");
    let template = BoundData::new().with_dim("Time", 12).with_dim("State", 2);

    let cfg = SbcConfig {
        n_sims: 16,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 2026_0901,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        // Each of the 13 quantities of a calibrated model scores below -6 with probability 5%.
        log_gamma_threshold: -7.5,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run_sbc directly on hmm_ordered");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 21, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 6, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 3 HMM cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(
        report.passed,
        "expected direct run_sbc on Pass 3 HMM to pass:\n{summary}"
    );

    let joint_ll = report
        .quantities
        .iter()
        .find(|q| q.name == JOINT_LOG_LIK_NAME)
        .expect("joint_log_lik must be tracked");
    assert!(
        joint_ll.passed,
        "expected joint_log_lik to be calibrated:\n{summary}"
    );
}

#[test]
fn gate9_run_sbc_directly_on_pass4_varying_slopes() {
    let model = compile_source(
        RADON_VARYING_SLOPES_NUM,
        &ModuleRegistry::new(),
        Some("varying_slopes"),
    )
    .expect("compile varying_slopes");

    let plan = compile_plan(&model, CompileOptions::default()).expect("compile plan");
    assert_eq!(
        plan.mv_eliminations.len(),
        1,
        "Pass 4 BlockDiag(k) must eliminate beta"
    );

    let groups = 6usize;
    let features = 2usize;
    let obs_per_group = 4usize;
    let obs = groups * obs_per_group;

    let mut x_flat = Vec::with_capacity(obs * features);
    let mut group_map = Vec::with_capacity(obs);
    for grp in 0..groups {
        for slot in 0..obs_per_group {
            #[allow(clippy::cast_precision_loss)]
            let x_val = (slot as f64) - 1.5;
            x_flat.push(1.0);
            x_flat.push(x_val);
            group_map.push(grp);
        }
    }

    let template = BoundData::new()
        .with_dim("Group", groups)
        .with_dim("K", features)
        .with_dim("Obs", obs)
        .with_reals("X", x_flat)
        .with_indices("group", &group_map);

    let cfg = SbcConfig {
        n_sims: 16,
        sample: SampleConfig {
            n_chains: 2,
            n_warmup: 80,
            n_draws: 80,
            seed: 2026_0902,
        },
        optimize_level: 6,
        primed_bounds: BTreeMap::new(),
        include_joint_log_lik: true,
        max_tracked_params: 12,
        log_gamma_threshold: -6.0,
    };

    let report = run_sbc(&model, &template, &cfg).expect("run_sbc directly on varying_slopes");
    let summary = report.to_text();
    assert_eq!(report.orig_dim, 21, "orig_dim:\n{summary}");
    assert_eq!(report.reduced_dim, 6, "reduced_dim:\n{summary}");
    assert!(
        report.certificates_verified >= 1,
        "expected >= 1 verified Pass 4 mv cert:\n{summary}"
    );
    assert_eq!(
        report.n_failed_sims, 0,
        "unexpected failed sims:\n{summary}"
    );
    assert!(
        report.passed,
        "expected direct run_sbc on Pass 4 varying_slopes to pass:\n{summary}"
    );
}

#[test]
fn gate9_numfit_rejects_corrupted_bounds_and_nans() {
    let valid_json = r#"{
        "schema_version": "numfit/v1",
        "model_name": "m",
        "model_hash": "abc",
        "num_source": "module t\nmodel m() { mu ~ normal(0, 1) }",
        "dim_sizes": {"Obs": 4},
        "orig_dim": 2,
        "reduced_dim": 1,
        "explain_text": "",
        "certificates_verified": 1,
        "param_names": ["mu"],
        "draws": [[0.1], [0.2]],
        "summaries": [],
        "divergences": 0,
        "chains": 1,
        "warmup": 10,
        "draws_per_chain": 2
    }"#;
    assert!(NumFit::from_json_str(valid_json).is_ok());

    // Reject bare NaN literal in draws.
    let nan_json = valid_json.replace("[0.1]", "[NaN]");
    assert!(NumFit::from_json_str(&nan_json).is_err());

    // Reject Infinity overflow literal in draws.
    let inf_json = valid_json.replace("[0.1]", "[1e309]");
    assert!(NumFit::from_json_str(&inf_json).is_err());

    // Reject reduced_dim > orig_dim when orig_dim > 0.
    let bad_reduced = valid_json.replace(r#""reduced_dim": 1"#, r#""reduced_dim": 3"#);
    assert!(NumFit::from_json_str(&bad_reduced).is_err());

    // Reject excessive orig_dim exceeding MAX_NUMFIT_DIM.
    let huge_dim = valid_json.replace(r#""orig_dim": 2"#, r#""orig_dim": 2000000"#);
    assert!(NumFit::from_json_str(&huge_dim).is_err());

    // Reject excessive dim_sizes entry exceeding MAX_NUMFIT_DIM.
    let huge_dim_entry = valid_json.replace(r#""Obs": 4"#, r#""Obs": 2000000"#);
    assert!(NumFit::from_json_str(&huge_dim_entry).is_err());

    // Reject draws.len() != chains * draws_per_chain.
    let bad_chain_count = valid_json.replace(r#""chains": 1"#, r#""chains": 2"#);
    assert!(NumFit::from_json_str(&bad_chain_count).is_err());
}
