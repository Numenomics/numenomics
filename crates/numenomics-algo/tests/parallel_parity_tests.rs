//! Deterministic bit-identical parity tests proving that Rayon-parallel (`default`)
//! and single-threaded (`--no-default-features` or `*_local`) executions produce
//! identical draws, weights, bounds, and diagnostics on the same seed.

use std::sync::Arc;

use numenomics_algo::coalescence::{
    CoalescenceConfig, run_coalescence_local, run_coalescence_parallel,
};
use numenomics_algo::crown_os::{CrownOsConfig, run_crown_os};
use numenomics_algo::importance::{
    ImportanceConfig, ProposalDist, run_importance_local, run_importance_parallel,
};
use numenomics_algo::jet_sheaf::{
    AffineChartSpec, JetSheafConfig, run_jet_sheaf_fd_fallback, run_jet_sheaf_fd_fallback_parallel,
    run_jet_sheaf_local, run_jet_sheaf_parallel,
};
use numenomics_algo::levy_curl::{LevyCurlConfig, run_levy_curl_local, run_levy_curl_parallel};
use numenomics_algo::nuts::{
    NutsConfig, run_nuts_local_with_config, run_nuts_parallel, run_nuts_plan_local,
    run_nuts_plan_parallel,
};
use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_hessian,
    run_polished_inla_hessian_parallel, run_polished_inla_local, run_polished_inla_parallel,
};
use numenomics_core::cert::{CrownOsTargetSpec, QuadraticLogTarget};
use numenomics_core::golden::{CorrelatedGaussian, Rosenbrock2D, StandardNormal};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, NutsPlan};
use numenomics_core::result::ResultPayload;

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

fn assert_opt_f64_bit_identical(a: Option<f64>, b: Option<f64>, label: &str) {
    assert_eq!(
        a.map(f64::to_bits),
        b.map(f64::to_bits),
        "{label}: {a:?} vs {b:?}"
    );
}

fn assert_weighted_particles_bit_identical(
    res_a: &numenomics_core::result::InferenceResult,
    res_b: &numenomics_core::result::InferenceResult,
    label: &str,
) {
    let (
        ResultPayload::WeightedParticles {
            data: data_a,
            diagnostics: diag_a,
        },
        ResultPayload::WeightedParticles {
            data: data_b,
            diagnostics: diag_b,
        },
    ) = (res_a.payload(), res_b.payload())
    else {
        panic!("{label}: expected WeightedParticles payloads");
    };

    assert_slices_bit_identical(
        &data_a.particles,
        &data_b.particles,
        &format!("{label} particles"),
    );
    assert_slices_bit_identical(
        &data_a.log_weights,
        &data_b.log_weights,
        &format!("{label} log_weights"),
    );
    assert_opt_f64_bit_identical(
        data_a.log_evidence_est,
        data_b.log_evidence_est,
        &format!("{label} log_evidence_est"),
    );
    assert_eq!(diag_a.tail_index, diag_b.tail_index);
    assert_opt_f64_bit_identical(
        diag_a.k_hat_safe,
        diag_b.k_hat_safe,
        &format!("{label} k_hat_safe"),
    );
    assert_eq!(diag_a.ess_is.to_bits(), diag_b.ess_is.to_bits());
    assert_eq!(diag_a.quality, diag_b.quality);
}

#[test]
fn nuts_local_vs_parallel_bit_identical() {
    let target = CorrelatedGaussian::bivariate([1.25, -0.5], 0.75).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(4, 60, 80, 0xCAFE_BABE_1234_5678);
    let config = NutsConfig::default();

    let res_local =
        run_nuts_local_with_config(plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let res_par =
        run_nuts_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config).unwrap();

    let (
        ResultPayload::ChainDraws {
            data: d_loc,
            diagnostics: diag_loc,
        },
        ResultPayload::ChainDraws {
            data: d_par,
            diagnostics: diag_par,
        },
    ) = (res_local.payload(), res_par.payload())
    else {
        panic!("expected ChainDraws");
    };

    assert_slices_bit_identical(
        d_loc.draws_unconstrained(),
        d_par.draws_unconstrained(),
        "NUTS local vs parallel draws",
    );
    assert_slices_bit_identical(
        &diag_loc.split_rank_rhat,
        &diag_par.split_rank_rhat,
        "NUTS rhat",
    );
    assert_slices_bit_identical(&diag_loc.ess_bulk, &diag_par.ess_bulk, "NUTS ess_bulk");
    assert_slices_bit_identical(&diag_loc.ess_tail, &diag_par.ess_tail, "NUTS ess_tail");
    assert_eq!(diag_loc.n_divergent, diag_par.n_divergent);

    // Also verify typed NutsPlan parallel entry point.
    let typed_plan = NutsPlan::new(4, 40, 50, 0x9999_8888);
    let typed_local =
        run_nuts_plan_local(typed_plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let typed_par = run_nuts_plan_parallel(
        typed_plan.prepare_parallel(&target, &device).unwrap(),
        &config,
    )
    .unwrap();
    let (
        ResultPayload::ChainDraws { data: td_loc, .. },
        ResultPayload::ChainDraws { data: td_par, .. },
    ) = (typed_local.payload(), typed_par.payload())
    else {
        panic!("expected ChainDraws");
    };
    assert_slices_bit_identical(
        td_loc.draws_unconstrained(),
        td_par.draws_unconstrained(),
        "NutsPlan local vs parallel draws",
    );
}

#[test]
fn snis_local_vs_parallel_bit_identical() {
    let target = StandardNormal::new(4);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(512, 2026);
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(4, 1.4, 5.0));

    let res_local = run_importance_local(plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let res_par =
        run_importance_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config).unwrap();

    assert_weighted_particles_bit_identical(&res_local, &res_par, "SNIS");
}

#[test]
fn jet_sheaf_local_vs_parallel_bit_identical() {
    let device = ExecutionDevice::cpu();

    // 1. Exact TaylorJet4 path with multi-chart atlas (tests parallel chart compilation + rays).
    let target = StandardNormal::new(3);
    let plan = InferencePlan::absolute_evidence(256, 7777);
    let config = JetSheafConfig {
        charts: vec![
            AffineChartSpec {
                center: vec![0.0, 0.0, 0.0],
                diag_scale: None,
                weight: 0.6,
            },
            AffineChartSpec {
                center: vec![0.5, -0.5, 0.25],
                diag_scale: None,
                weight: 0.4,
            },
        ],
        ..JetSheafConfig::default()
    };

    let res_local = run_jet_sheaf_local(plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let res_par =
        run_jet_sheaf_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config).unwrap();
    assert_weighted_particles_bit_identical(&res_local, &res_par, "Jet-Sheaf exact");

    // 2. Finite-difference fallback path on Rosenbrock2D.
    let rosen = Rosenbrock2D::default();
    let plan_fd = InferencePlan::weighted_importance(128, 8888);
    let config_fd = JetSheafConfig::default();

    let res_fd_local =
        run_jet_sheaf_fd_fallback(plan_fd.prepare(&rosen, &device).unwrap(), &config_fd).unwrap();
    let res_fd_par = run_jet_sheaf_fd_fallback_parallel(
        plan_fd.prepare_parallel(&rosen, &device).unwrap(),
        &config_fd,
    )
    .unwrap();
    assert_weighted_particles_bit_identical(&res_fd_local, &res_fd_par, "Jet-Sheaf FD");
}

#[test]
fn levy_curl_local_vs_parallel_bit_identical() {
    let target = CorrelatedGaussian::bivariate([0.8, -0.4], 0.6).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(128, 4242);
    let config = LevyCurlConfig {
        n_steps: 8,
        pilot_budget: 16,
        ..LevyCurlConfig::default()
    };

    let res_local = run_levy_curl_local(plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let res_par =
        run_levy_curl_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config).unwrap();

    assert_weighted_particles_bit_identical(&res_local, &res_par, "Levy-Curl");
    assert_eq!(res_local.provenance().notes, res_par.provenance().notes);
}

#[test]
fn crown_os_deterministic_and_thread_count_invariant() {
    let target = Arc::new(QuadraticLogTarget {
        target_digest: [0x55; 32],
        const_term: -0.215,
        linear: vec![0.5, -0.6],
        quad_prec: vec![1.0, 2.0],
        exterior_tail_bound: 0.01,
    });
    let spec = CrownOsTargetSpec {
        domain_lower: vec![-4.0, -4.0],
        domain_upper: vec![4.0, 4.0],
        target,
    };
    let config = CrownOsConfig {
        max_cells: 64,
        target_relative_gap: 1e-3,
        n_exact_samples: 256,
        max_rejection_proposals: 50_000,
        seed: 2026,
        ..CrownOsConfig::default()
    };

    let out_a = run_crown_os(&spec, &config).expect("CROWN-OS* run A");
    let out_b = run_crown_os(&spec, &config).expect("CROWN-OS* run B");

    assert_eq!(out_a.n_cells, out_b.n_cells);
    assert_eq!(out_a.n_accepted, out_b.n_accepted);
    assert_eq!(out_a.n_proposals, out_b.n_proposals);
    assert_slices_bit_identical(
        &out_a.accepted_samples,
        &out_b.accepted_samples,
        "CROWN-OS* repeated runs",
    );

    #[cfg(feature = "parallel")]
    {
        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("1-thread pool");
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("4-thread pool");

        let out_1 = pool_1.install(|| run_crown_os(&spec, &config).expect("CROWN-OS* 1-thread"));
        let out_4 = pool_4.install(|| run_crown_os(&spec, &config).expect("CROWN-OS* 4-thread"));

        assert_eq!(out_1.n_cells, out_4.n_cells);
        assert_eq!(out_1.n_accepted, out_4.n_accepted);
        assert_eq!(out_1.n_proposals, out_4.n_proposals);
        assert_eq!(
            out_1.acceptance_rate.to_bits(),
            out_4.acceptance_rate.to_bits()
        );
        assert_slices_bit_identical(
            &out_1.accepted_samples,
            &out_4.accepted_samples,
            "CROWN-OS* 1-thread vs 4-thread",
        );
        assert_eq!(out_1.proof_artifact, out_4.proof_artifact);
    }
}

#[test]
fn polished_inla_local_vs_parallel_bit_identical() {
    let target = CorrelatedGaussian::bivariate([1.0, -0.75], 0.65).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(256, 5150);

    // 1. Finite-difference Hessian path (no IMH polish).
    let config_fd = PolishedInlaConfig {
        partition: PartitionMode::UserSupplied {
            latent_indices: vec![0],
            hyper_indices: vec![1],
        },
        ..PolishedInlaConfig::default()
    };
    let res_local =
        run_polished_inla_local(plan.prepare(&target, &device).unwrap(), &config_fd).unwrap();
    let res_par =
        run_polished_inla_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config_fd)
            .unwrap();
    assert_weighted_particles_bit_identical(&res_local, &res_par, "Polished INLA FD");

    // 2. Exact Hessian path + forced IMH polish (`polish_k_threshold = -10.0`).
    let config_polish = PolishedInlaConfig {
        partition: PartitionMode::UserSupplied {
            latent_indices: vec![0],
            hyper_indices: vec![1],
        },
        polish_k_threshold: -10.0,
        ..PolishedInlaConfig::default()
    };
    let res_h_local =
        run_polished_inla_hessian(plan.prepare(&target, &device).unwrap(), &config_polish).unwrap();
    let res_h_par = run_polished_inla_hessian_parallel(
        plan.prepare_parallel(&target, &device).unwrap(),
        &config_polish,
    )
    .unwrap();
    assert_weighted_particles_bit_identical(&res_h_local, &res_h_par, "Polished INLA Hessian+IMH");
    assert_eq!(res_h_local.provenance().notes, res_h_par.provenance().notes);
}

#[test]
fn coalescence_local_vs_parallel_bit_identical() {
    let target = CorrelatedGaussian::bivariate([1.0, -0.5], 0.5).expect("valid bivariate");
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(1, 0, 24, 0x1234_5678_9ABC_DEF0);
    let config = CoalescenceConfig {
        observable_id: "theta[0]".to_owned(),
        lag: 3,
        window_start: 3,
        window_end: 10,
        max_steps: 200,
        ..CoalescenceConfig::default()
    };
    let obs = |theta: &[f64]| theta[0];

    let res_local =
        run_coalescence_local(plan.prepare(&target, &device).unwrap(), &config, obs).unwrap();
    let res_par = run_coalescence_parallel(
        plan.prepare_parallel(&target, &device).unwrap(),
        &config,
        obs,
    )
    .unwrap();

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
        panic!("expected SignedUnbiasedEstimate");
    };

    assert_slices_bit_identical(
        &d_loc.replicates,
        &d_par.replicates,
        "Coalescence replicates",
    );
    assert_eq!(d_loc.meeting_times, d_par.meeting_times);
    assert_eq!(d_loc.completion_status, d_par.completion_status);
    assert_opt_f64_bit_identical(
        diag_loc.estimate_mean,
        diag_par.estimate_mean,
        "Coalescence mean",
    );
    assert_opt_f64_bit_identical(
        diag_loc.replicate_se,
        diag_par.replicate_se,
        "Coalescence SE",
    );
}

#[test]
fn nuts_d65_fisher_local_vs_parallel_bit_identical() {
    // Dimension 65 crosses faer's former Rayon thread-spawning cliff; verify strict bitwise parity.
    let target = StandardNormal::new(65);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::nuts(2, 40, 20, 0x6565_CAFE_BABE_0065);
    let config = NutsConfig {
        metric_adaptation: numenomics_algo::nuts::MetricAdaptation::BlockDiagLowRankFisher,
        ..NutsConfig::default()
    };

    let res_local =
        run_nuts_local_with_config(plan.prepare(&target, &device).unwrap(), &config).unwrap();
    let res_par =
        run_nuts_parallel(plan.prepare_parallel(&target, &device).unwrap(), &config).unwrap();

    let (
        ResultPayload::ChainDraws {
            data: d_loc,
            diagnostics: diag_loc,
        },
        ResultPayload::ChainDraws {
            data: d_par,
            diagnostics: diag_par,
        },
    ) = (res_local.payload(), res_par.payload())
    else {
        panic!("expected ChainDraws payloads");
    };

    assert_slices_bit_identical(
        d_loc.draws_unconstrained(),
        d_par.draws_unconstrained(),
        "NUTS d=65 draws",
    );
    assert_slices_bit_identical(
        &diag_loc.split_rank_rhat,
        &diag_par.split_rank_rhat,
        "NUTS d=65 rhat",
    );
    assert_slices_bit_identical(&diag_loc.ess_bulk, &diag_par.ess_bulk, "NUTS d=65 ess_bulk");
    assert_slices_bit_identical(&diag_loc.ess_tail, &diag_par.ess_tail, "NUTS d=65 ess_tail");
    assert_eq!(diag_loc.n_divergent, diag_par.n_divergent);
}
