//! Integration tests for Layer 3 (`numenomics-engine`).
//!
//! Proves bit-identical NUTS and Coalescence HMC output between local execution,
//! 1-thread rayon pool, and 4-thread rayon pool on `CorrelatedGaussian`.

use numenomics_core::golden::CorrelatedGaussian;
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_engine::{
    CoalescenceConfig, NutsConfig, run_coalescence_local, run_coalescence_parallel,
    run_nuts_local_with_config, run_nuts_parallel,
};

fn assert_slices_bit_identical(a: &[f64], b: &[f64], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: bit mismatch at index {i}: {x} vs {y}"
        );
    }
}

#[test]
fn nuts_bit_identical_local_vs_rayon_1_vs_rayon_4() {
    let target = CorrelatedGaussian::bivariate([1.5, -0.75], 0.8).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 80, 120, 0xDEAD_BEEF_CAFE_BABE);
    let config = NutsConfig::default();

    // 1. Local single-thread execution
    let prepared_local = plan.prepare(&target, &device).expect("prepare local");
    let res_local = run_nuts_local_with_config(prepared_local, &config).expect("run local");

    // 2. Rayon pool with 1 thread
    let pool_1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("build 1-thread pool");
    let res_par_1 = pool_1.install(|| {
        let prepared = plan
            .prepare_parallel(&target, &device)
            .expect("prepare parallel 1");
        run_nuts_parallel(prepared, &config).expect("run parallel 1")
    });

    // 3. Rayon pool with 4 threads
    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build 4-thread pool");
    let res_par_4 = pool_4.install(|| {
        let prepared = plan
            .prepare_parallel(&target, &device)
            .expect("prepare parallel 4");
        run_nuts_parallel(prepared, &config).expect("run parallel 4")
    });

    let (
        ResultPayload::ChainDraws {
            data: d_loc,
            diagnostics: diag_loc,
        },
        ResultPayload::ChainDraws {
            data: d_p1,
            diagnostics: diag_p1,
        },
        ResultPayload::ChainDraws {
            data: d_p4,
            diagnostics: diag_p4,
        },
    ) = (
        res_local.payload(),
        res_par_1.payload(),
        res_par_4.payload(),
    )
    else {
        panic!("expected ChainDraws payloads");
    };

    assert_slices_bit_identical(
        d_loc.draws_unconstrained(),
        d_p1.draws_unconstrained(),
        "local vs par_1 draws",
    );
    assert_slices_bit_identical(
        d_loc.draws_unconstrained(),
        d_p4.draws_unconstrained(),
        "local vs par_4 draws",
    );
    assert_slices_bit_identical(
        &diag_loc.split_rank_rhat,
        &diag_p1.split_rank_rhat,
        "local vs par_1 rhat",
    );
    assert_slices_bit_identical(
        &diag_loc.split_rank_rhat,
        &diag_p4.split_rank_rhat,
        "local vs par_4 rhat",
    );
    assert_slices_bit_identical(
        &diag_loc.ess_bulk,
        &diag_p4.ess_bulk,
        "local vs par_4 ess_bulk",
    );
    assert_slices_bit_identical(
        &diag_loc.ess_tail,
        &diag_p4.ess_tail,
        "local vs par_4 ess_tail",
    );
    assert_slices_bit_identical(&diag_loc.e_bfmi, &diag_p4.e_bfmi, "local vs par_4 e_bfmi");
    assert_eq!(diag_loc.n_divergent, diag_p1.n_divergent);
    assert_eq!(diag_loc.n_divergent, diag_p4.n_divergent);
}

#[test]
fn coalescence_bit_identical_local_vs_parallel() {
    let target = CorrelatedGaussian::bivariate([1.0, -0.5], 0.5).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(1, 0, 16, 0x1234_5678_9ABC_DEF0);
    let config = CoalescenceConfig {
        observable_id: "theta[0]".to_owned(),
        lag: 3,
        window_start: 3,
        window_end: 10,
        max_steps: 200,
        ..CoalescenceConfig::default()
    };

    let obs = |theta: &[f64]| theta[0];

    let prepared_local = plan.prepare(&target, &device).expect("prepare local");
    let res_local = run_coalescence_local(prepared_local, &config, obs).expect("run local");

    let pool_4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .expect("build 4-thread pool");
    let res_par = pool_4.install(|| {
        let prepared = plan
            .prepare_parallel(&target, &device)
            .expect("prepare parallel");
        run_coalescence_parallel(prepared, &config, obs).expect("run parallel")
    });

    let (
        ResultPayload::SignedUnbiasedEstimate {
            data: d_loc,
            diagnostics: diag_loc,
        },
        ResultPayload::SignedUnbiasedEstimate {
            data: d_par,
            diagnostics: diag_par,
        },
    ) = (res_local.payload(), res_par.payload())
    else {
        panic!("expected SignedUnbiasedEstimate payloads");
    };

    assert_slices_bit_identical(
        &d_loc.replicates,
        &d_par.replicates,
        "local vs par coalescence replicates",
    );
    assert_eq!(d_loc.meeting_times, d_par.meeting_times);
    assert_eq!(d_loc.completion_status, d_par.completion_status);
    assert_eq!(
        diag_loc.estimate_mean.map(f64::to_bits),
        diag_par.estimate_mean.map(f64::to_bits)
    );
    assert_eq!(
        diag_loc.replicate_se.map(f64::to_bits),
        diag_par.replicate_se.map(f64::to_bits)
    );
}
