//! Integration tests for Layer 2a (`numenomics-algo`):
//! - Baseline Multinomial NUTS (`StandardNormal(4)`, `CorrelatedGaussian`, borrowed-slice local oracle)
//! - Self-Normalized Importance Sampling (SNIS) with exact evidence & Paper 14 `HzPsis`
//! - Paper 01 Jet-Sheaf Atlas (`StandardNormal` exact `TaylorJet4` + `Rosenbrock2D` FD fallback)
//! - Paper 04 Lévy-Curl Transport (Pilot -> Frozen Plan -> Production, antithetic even particles, unbiased `Z_hat`)
//! - Paper 08 Polished Black-Box INLA (4D correlated Gaussian with user-supplied partition & PSIS check)
//! - Paper 10 Coalescence Unbiased HMC (exact meeting `x == y`, unbiased mean, streaming == stored-path, censoring)

use numenomics_algo::coalescence::{
    CoalescenceConfig, glynn_rhee_from_stored_path, run_coalescence_local,
    run_coalescence_traced_replicate,
};
use numenomics_algo::importance::{
    ImportanceConfig, ProposalDist, run_importance_defensive, run_importance_local,
};
use numenomics_algo::jet_sheaf::{
    AffineChartSpec, JetSheafConfig, run_jet_sheaf_fd_fallback, run_jet_sheaf_local,
};
use numenomics_algo::levy_curl::{
    FittedTransportPlan, LevyCurlConfig, fit_levy_curl_plan, run_levy_curl_with_plan,
    summarize_levy_curl_evidence,
};
use numenomics_algo::nuts::{NutsConfig, run_nuts_local, run_nuts_local_with_config};
use numenomics_algo::polished_inla::{
    PartitionMode, PolishedInlaConfig, run_polished_inla_hessian, run_polished_inla_local,
};
use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::golden::{CorrelatedGaussian, Rosenbrock2D, StandardNormal};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, DerivativeSource,
    EvalOutcome, ExecutionAffinity, GradEvaluator, LocalOracle, OracleDescriptor, OracleError,
    OracleKind,
};
use numenomics_core::plan::{ExecutionDevice, ExecutionPrecision, InferencePlan, OutputRequest};
use numenomics_core::result::{CompletionStatus, ResultPayload, RhatStatus, TailIndexOutcome};

/// Helper to compute weighted mean of each coordinate from `WeightedParticles`.
fn weighted_means(particles: &[f64], log_weights: &[f64], dim: usize) -> Vec<f64> {
    let n = log_weights.len();
    let max_lw = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sum_w = 0.0;
    let mut means = vec![0.0; dim];
    for i in 0..n {
        let w = (log_weights[i] - max_lw).exp();
        sum_w += w;
        for d in 0..dim {
            means[d] += w * particles[i * dim + d];
        }
    }
    for m in &mut means {
        *m /= sum_w;
    }
    means
}

// ============================================================================
// 1. NUTS Tests (StandardNormal(4), CorrelatedGaussian, Borrowed-Slice Local Oracle)
// ============================================================================

#[test]
#[allow(clippy::cast_precision_loss)]
fn nuts_recovers_standard_normal_4d_mean_variance_rhat_ess() {
    let target = StandardNormal::new(4);
    let plan = InferencePlan::nuts(4, 250, 400, 2026);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let res = run_nuts_local(prepared).unwrap();

    assert_eq!(res.guarantee(), &GuaranteeLevel::ExactReplay);
    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        panic!("expected ChainDraws");
    };

    assert_eq!(data.n_draws(), 400);
    assert_eq!(data.n_chains(), 4);
    assert_eq!(data.n_params(), 4);
    assert_eq!(diagnostics.n_divergent, 0);

    let total = (data.n_draws() * data.n_chains()) as f64;
    for p in 0..4 {
        assert_eq!(diagnostics.rhat_status[p], RhatStatus::Finite);
        assert!(
            diagnostics.split_rank_rhat[p] < 1.05,
            "param {p} rhat too high: {}",
            diagnostics.split_rank_rhat[p]
        );
        assert!(
            diagnostics.ess_bulk[p] > 200.0,
            "param {p} ess_bulk too low: {}",
            diagnostics.ess_bulk[p]
        );

        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for c in 0..4 {
            for d in 0..400 {
                let x = data.get(d, c, p).unwrap();
                sum += x;
                sum_sq += x * x;
            }
        }
        let mean = sum / total;
        let var = sum_sq / total - mean * mean;
        assert!(mean.abs() < 0.12, "param {p} mean={mean}");
        assert!((var - 1.0).abs() < 0.18, "param {p} var={var}");
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn nuts_recovers_correlated_gaussian() {
    let target = CorrelatedGaussian::bivariate([1.5, -0.75], 0.8).unwrap();
    let plan = InferencePlan::nuts(4, 300, 500, 99);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let res = run_nuts_local(prepared).unwrap();

    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        panic!("expected ChainDraws");
    };

    for p in 0..2 {
        assert!(
            diagnostics.split_rank_rhat[p] < 1.05,
            "param {p} rhat={}",
            diagnostics.split_rank_rhat[p]
        );
        assert!(
            diagnostics.ess_bulk[p] > 150.0,
            "param {p} ess_bulk={}",
            diagnostics.ess_bulk[p]
        );
    }

    let total = (data.n_draws() * data.n_chains()) as f64;
    let mut m0 = 0.0;
    let mut m1 = 0.0;
    for c in 0..4 {
        for d in 0..500 {
            m0 += data.get(d, c, 0).unwrap();
            m1 += data.get(d, c, 1).unwrap();
        }
    }
    m0 /= total;
    m1 /= total;
    assert!((m0 - 1.5).abs() < 0.15, "m0={m0}");
    assert!((m1 - (-0.75)).abs() < 0.15, "m1={m1}");

    let mut cov01 = 0.0;
    for c in 0..4 {
        for d in 0..500 {
            let x0 = data.get(d, c, 0).unwrap() - m0;
            let x1 = data.get(d, c, 1).unwrap() - m1;
            cov01 += x0 * x1;
        }
    }
    cov01 /= total - 1.0;
    assert!((cov01 - 0.8).abs() < 0.15, "cov01={cov01}");
}

/// Non-`'static` local oracle borrowing a caller stack slice (`!Send` / `!Sync` allowed).
/// Verifies zero HRTB `E0521` when passing to `run_nuts_local`.
struct BorrowedSliceGaussian<'d> {
    mean: &'d [f64],
}

struct BorrowedSliceEval<'d> {
    mean: &'d [f64],
}

impl LocalOracle for BorrowedSliceGaussian<'_> {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "BorrowedSliceGaussian".to_owned(),
            dim: self.mean.len(),
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            affinity: ExecutionAffinity::CallerThreadOnly,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..self.mean.len()).map(|i| format!("b[{i}]")).collect(),
        }
    }
}

impl DensityOracle for BorrowedSliceGaussian<'_> {
    type Evaluator<'a>
        = BorrowedSliceEval<'a>
    where
        Self: 'a;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(BorrowedSliceEval { mean: self.mean })
    }
}

impl DensityEvaluator for BorrowedSliceEval<'_> {
    fn dim(&self) -> usize {
        self.mean.len()
    }

    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let mut sq = 0.0;
        for (&x, &m) in theta.iter().zip(self.mean.iter()) {
            let d = x - m;
            sq += d * d;
        }
        Ok(EvalOutcome::Finite(-0.5 * sq))
    }
}

impl GradEvaluator for BorrowedSliceEval<'_> {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut sq = 0.0;
        for ((g, &x), &m) in grad_out.iter_mut().zip(theta.iter()).zip(self.mean.iter()) {
            let d = x - m;
            *g = -d;
            sq += d * d;
        }
        Ok(EvalOutcome::Finite(-0.5 * sq))
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn nuts_works_with_borrowed_slice_local_oracle_without_hrtb_e0521() {
    let local_mean = [2.0_f64, -1.0_f64];
    let oracle = BorrowedSliceGaussian { mean: &local_mean };
    let plan = InferencePlan::nuts(2, 120, 200, 77);
    let prepared = plan.prepare(&oracle, &ExecutionDevice::cpu()).unwrap();
    let res = run_nuts_local(prepared).unwrap();

    let ResultPayload::ChainDraws { data, diagnostics } = res.payload() else {
        panic!("expected ChainDraws");
    };
    let total = (data.n_draws() * data.n_chains()) as f64;
    let m0: f64 = (0..2)
        .flat_map(|c| (0..200).map(move |d| data.get(d, c, 0).unwrap()))
        .sum::<f64>()
        / total;
    let m1: f64 = (0..2)
        .flat_map(|c| (0..200).map(move |d| data.get(d, c, 1).unwrap()))
        .sum::<f64>()
        / total;
    assert!((m0 - 2.0).abs() < 0.2, "m0={m0}");
    assert!((m1 - (-1.0)).abs() < 0.2, "m1={m1}");
    assert!(diagnostics.split_rank_rhat[0] < 1.08);
}

// ============================================================================
// 2. SNIS Tests (Exact Log-Evidence + Paper 14 HzPsis + Honest Unnormalized Check)
// ============================================================================

#[test]
fn snis_recovers_exact_log_evidence_of_standard_normal_3d_with_hz_psis() {
    let target = StandardNormal::new(3);
    let plan = InferencePlan::absolute_evidence(4000, 12345);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(3, 1.3, 6.0));
    let res = run_importance_local(prepared, &config).unwrap();

    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    let log_z = data
        .log_evidence_est
        .expect("Exact target must report log Z");
    // True log Z of StandardNormal(3) is exactly 0.0.
    assert!(log_z.abs() < 0.06, "expected log Z ~ 0.0, got {log_z}");
    assert!(matches!(diagnostics.tail_index, TailIndexOutcome::Finite(k) if k < 0.5));
    assert!(diagnostics.ess_is > 1000.0, "ess_is={}", diagnostics.ess_is);
}

#[test]
fn snis_withholds_evidence_on_unnormalized_target() {
    let target = Rosenbrock2D::default();
    let plan = InferencePlan::weighted_importance(200, 55);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let config = ImportanceConfig::new(ProposalDist::isotropic_student_t(2, 2.0, 5.0));
    let res = run_importance_local(prepared, &config).unwrap();

    let ResultPayload::WeightedParticles { data, .. } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    assert!(data.log_evidence_est.is_none());
}

// ============================================================================
// 3. Paper 01: Jet-Sheaf Atlas Tests
// ============================================================================

#[test]
fn paper01_jet_sheaf_recovers_standard_normal_and_rosenbrock() {
    // 3a. Exact TaylorJet4Evaluator on StandardNormal(3)
    let sn = StandardNormal::new(3);
    let plan = InferencePlan::weighted_importance(1500, 101);
    let prepared = plan.prepare(&sn, &ExecutionDevice::cpu()).unwrap();
    let res = run_jet_sheaf_local(prepared, &JetSheafConfig::default()).unwrap();

    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    let means = weighted_means(&data.particles, &data.log_weights, 3);
    for (i, &m) in means.iter().enumerate() {
        assert!(m.abs() < 0.15, "StandardNormal jet-sheaf mean[{i}]={m}");
    }
    assert!(matches!(
        diagnostics.tail_index,
        TailIndexOutcome::Finite(_)
    ));
    let log_z = data.log_evidence_est.expect("Exact target reports log Z");
    assert!(log_z.abs() < 0.15, "StandardNormal jet-sheaf log Z={log_z}");

    // 3b. Finite-difference fallback on Rosenbrock2D (a=1.0, b=10.0) centered near mode (1, 1)
    let rb = Rosenbrock2D { a: 1.0, b: 10.0 };
    let rb_plan = InferencePlan::weighted_importance(1500, 202);
    let rb_prepared = rb_plan.prepare(&rb, &ExecutionDevice::cpu()).unwrap();
    let rb_cfg = JetSheafConfig {
        charts: vec![AffineChartSpec {
            center: vec![1.0, 1.0],
            diag_scale: None,
            weight: 1.0,
        }],
        ..JetSheafConfig::default()
    };
    let rb_res = run_jet_sheaf_fd_fallback(rb_prepared, &rb_cfg).unwrap();
    assert!(
        rb_res
            .provenance()
            .notes
            .iter()
            .any(|n| n.contains("FiniteDifference"))
    );
    let ResultPayload::WeightedParticles {
        data: rb_data,
        diagnostics: rb_diag,
    } = rb_res.payload()
    else {
        panic!("expected WeightedParticles");
    };
    let rb_means = weighted_means(&rb_data.particles, &rb_data.log_weights, 2);
    // True mean of exp(-(1-x)^2 - b(y-x^2)^2) has E[x] = 1.0, E[y] = E[x^2] = 1.5!
    assert!((rb_means[0] - 1.0).abs() < 0.25, "rb E[x]={}", rb_means[0]);
    assert!((rb_means[1] - 1.5).abs() < 0.35, "rb E[y]={}", rb_means[1]);
    assert!(matches!(rb_diag.tail_index, TailIndexOutcome::Finite(_)));
}

// ============================================================================
// 4. Paper 04: Lévy-Curl Transport Tests
// ============================================================================

#[test]
fn paper04_levy_curl_pilot_frozen_production_and_unbiased_z_hat() {
    let target = StandardNormal::new(3);
    let plan = InferencePlan {
        method_name: "Levy-Curl".to_owned(),
        output_request: OutputRequest::AbsoluteEvidence,
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        execution_precision: ExecutionPrecision::Fp64,
        requires_continuous_lebesgue: true,
        requires_unconstrained_jacobian: true,
        n_chains: 1,
        n_warmup: 0,
        n_draws: 400, // even antithetic particle count
        seed: 404,
    };
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let cfg = LevyCurlConfig::default();

    // Explicit pilot -> frozen plan -> production separation!
    let fitted = fit_levy_curl_plan(&prepared, &cfg).unwrap();
    let res = run_levy_curl_with_plan(prepared, &fitted).unwrap();

    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    let ev = summarize_levy_curl_evidence(&data.log_weights).unwrap();
    // True Z = 1.0 for StandardNormal(3)!
    assert!(
        (ev.z_hat_unbiased - 1.0).abs() < 0.2,
        "expected unbiased Z_hat ~ 1.0, got {}",
        ev.z_hat_unbiased
    );
    assert!(data.log_evidence_est.is_some());
    assert!(diagnostics.ess_is > 50.0);

    // Odd particle count must be explicitly rejected.
    let mut odd_plan = plan;
    odd_plan.n_draws = 101;
    let odd_prepared = odd_plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let err = run_levy_curl_with_plan(odd_prepared, &fitted).unwrap_err();
    assert!(matches!(err, OracleError::DomainError { .. }));
}

// ============================================================================
// 5. Paper 08: Polished Black-Box INLA Tests
// ============================================================================

#[test]
fn paper08_polished_inla_4d_correlated_gaussian_with_supplied_partition() {
    // 4D correlated Gaussian with SPD precision matrix:
    // P = [[2.0, -0.4, 0.0, -0.3], [-0.4, 2.0, -0.4, -0.2], [0.0, -0.4, 2.0, -0.3], [-0.3, -0.2, -0.3, 1.5]]
    let mean = vec![0.5, -0.5, 0.25, 1.0];
    let prec = vec![
        2.0, -0.4, 0.0, -0.3, -0.4, 2.0, -0.4, -0.2, 0.0, -0.4, 2.0, -0.3, -0.3, -0.2, -0.3, 1.5,
    ];
    // Compute exact log_det_prec via Cholesky check (approx 2.288; exact value only shifts log Z).
    let target = CorrelatedGaussian::from_precision(mean.clone(), prec, 2.288).unwrap();
    let plan = InferencePlan {
        method_name: "Polished-INLA".to_owned(),
        output_request: OutputRequest::WeightedImportance,
        required_capabilities: CapabilitySet::LOG_DENSITY
            | CapabilitySet::GRAD
            | CapabilitySet::HESSIAN,
        execution_precision: ExecutionPrecision::Fp64,
        requires_continuous_lebesgue: true,
        requires_unconstrained_jacobian: true,
        n_chains: 1,
        n_warmup: 0,
        n_draws: 1200,
        seed: 808,
    };
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let cfg = PolishedInlaConfig {
        partition: PartitionMode::UserSupplied {
            latent_indices: vec![0, 1, 2],
            hyper_indices: vec![3],
        },
        ..PolishedInlaConfig::default()
    };

    let res = run_polished_inla_hessian(prepared, &cfg).unwrap();
    let ResultPayload::WeightedParticles { data, diagnostics } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    let est_means = weighted_means(&data.particles, &data.log_weights, 4);
    for i in 0..4 {
        assert!(
            (est_means[i] - mean[i]).abs() < 0.15,
            "INLA mean[{i}]={}, true={}",
            est_means[i],
            mean[i]
        );
    }
    assert!(matches!(diagnostics.tail_index, TailIndexOutcome::Finite(k) if k < 0.5));
    assert!(diagnostics.ess_is > 300.0, "ess_is={}", diagnostics.ess_is);

    // Also verify FiniteDiffHeuristic partition mode works cleanly with GradEvaluator only.
    let fd_plan = InferencePlan {
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        n_draws: 300,
        ..plan
    };
    let fd_prepared = fd_plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let fd_cfg = PolishedInlaConfig::default();
    let fd_res = run_polished_inla_local(fd_prepared, &fd_cfg).unwrap();
    assert!(
        fd_res
            .provenance()
            .notes
            .iter()
            .any(|n| n.contains("FiniteDiffHeuristic"))
    );
}

// ============================================================================
// 6. Paper 10: Coalescence Unbiased HMC Tests
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn paper10_coalescence_exact_meeting_unbiased_mean_and_streaming_stored_equivalence() {
    let target = StandardNormal::new(2);
    let plan = InferencePlan {
        method_name: "Coalescence-HMC".to_owned(),
        output_request: OutputRequest::UnbiasedExpectation,
        required_capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
        execution_precision: ExecutionPrecision::Fp64,
        requires_continuous_lebesgue: true,
        requires_unconstrained_jacobian: true,
        n_chains: 1,
        n_warmup: 0,
        n_draws: 64,
        seed: 1010,
    };
    let cfg = CoalescenceConfig {
        observable_id: "x[0]".to_owned(),
        lag: 4,
        window_start: 4,
        window_end: 20,
        max_steps: 400,
        ..CoalescenceConfig::default()
    };

    // 6a. Verify streaming == stored-path exact equivalence on traced replicate!
    let prepared_trace = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let trace = run_coalescence_traced_replicate(&prepared_trace, &cfg, 0, |x| x[0]).unwrap();
    let tau = usize::try_from(trace.meeting_time.expect("replicate 0 must meet")).unwrap();
    assert_eq!(
        trace.x_path[tau],
        trace.y_path[tau - cfg.lag],
        "must meet in exact equality X_tau == Y_{{tau - L}}"
    );
    let stored_est = glynn_rhee_from_stored_path(
        &trace.x_path,
        &trace.y_path,
        tau,
        cfg.lag,
        cfg.window_start,
        cfg.window_end,
        |x| x[0],
    );
    assert!(
        (trace.streaming_estimate - stored_est).abs() < 1e-12,
        "streaming={} != stored={}",
        trace.streaming_estimate,
        stored_est
    );

    // 6b. Run full 64-replicate unbiased estimator for E[x[0]] = 0.0.
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let res = run_coalescence_local(prepared, &cfg, |x| x[0]).unwrap();
    assert_eq!(res.guarantee(), &GuaranteeLevel::ExactReplay);
    let ResultPayload::SignedUnbiasedEstimate { data, diagnostics } = res.payload() else {
        panic!("expected SignedUnbiasedEstimate");
    };
    assert_eq!(data.completion_status, CompletionStatus::AllMet);
    assert!(diagnostics.all_met);
    assert_eq!(diagnostics.n_censored, 0);
    let mean = diagnostics
        .estimate_mean
        .expect("AllMet must have Some(estimate_mean)");
    let se = diagnostics
        .replicate_se
        .expect("AllMet with 64 replicates must have Some(replicate_se)");
    assert!(mean.abs() < 3.5 * se + 0.05, "mean={mean}, se={se}");

    // 6c. Verify explicit censoring honesty when max_steps is too small to meet:
    // MUST preserve ResumablePairState and NEVER emit a biased unbiased-mean/SE!
    let tiny_cfg = CoalescenceConfig {
        lag: 2,
        window_start: 2,
        window_end: 3,
        max_steps: 3,
        hmc_prob: 1.0, // synchronous HMC alone does not coalesce in 1 step
        ..CoalescenceConfig::default()
    };
    let mut small_plan = plan;
    small_plan.n_draws = 6;
    let prepared_cens = small_plan
        .prepare(&target, &ExecutionDevice::cpu())
        .unwrap();
    let cens_res = run_coalescence_local(prepared_cens, &tiny_cfg, |x| x[0]).unwrap();
    let ResultPayload::SignedUnbiasedEstimate {
        data: c_data,
        diagnostics: c_diag,
    } = cens_res.payload()
    else {
        panic!("expected SignedUnbiasedEstimate");
    };
    assert!(matches!(
        c_data.completion_status,
        CompletionStatus::CensoredWithResumableState { unfinished_pairs } if unfinished_pairs > 0
    ));
    assert!(!c_diag.all_met);
    assert_eq!(c_data.replicates.len(), 6);
    assert!(
        c_diag.estimate_mean.is_none(),
        "censored run must NOT emit biased estimate_mean"
    );
    assert!(
        c_diag.replicate_se.is_none(),
        "censored run must NOT emit biased replicate_se"
    );
    assert_eq!(
        c_data.resumable_states.len(),
        c_diag.n_censored,
        "every censored pair must preserve its ResumablePairState"
    );
    for st in &c_data.resumable_states {
        assert_eq!(st.x.len(), 2);
        assert_eq!(st.y.len(), 2);
        assert!(st.step >= tiny_cfg.lag);
        assert_eq!(st.next_substream_step, (st.step + 3) as u64);
    }
}

#[test]
fn polished_inla_imh_polish_resets_weights_uniform_and_preserves_pre_polish_evidence() {
    let target = CorrelatedGaussian::bivariate([0.5, -0.5], 0.6).unwrap();
    let plan = InferencePlan::weighted_importance(120, 42);
    let cfg = PolishedInlaConfig {
        // Force IMH polish to trigger unconditionally so we verify post-polish uniform weights.
        polish_k_threshold: -10.0,
        ..PolishedInlaConfig::default()
    };
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let res = run_polished_inla_local(prepared, &cfg).unwrap();
    let ResultPayload::WeightedParticles { data, .. } = res.payload() else {
        panic!("expected WeightedParticles");
    };
    assert!(
        data.log_weights.iter().all(|&lw| lw == 0.0),
        "post-IMH-polish log_weights must be uniform 0.0"
    );
    assert!(
        data.log_evidence_est.is_some_and(f64::is_finite),
        "pre-polish IS log_evidence_est must be preserved"
    );
}

struct FailingProposalOracle;
struct FailingProposalEval {
    calls: usize,
}
impl DensityEvaluator for FailingProposalEval {
    fn dim(&self) -> usize {
        2
    }
    fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = -0.5 * theta.iter().map(|x| x * x).sum::<f64>();
        Ok(EvalOutcome::Finite(lp))
    }
}
impl GradEvaluator for FailingProposalEval {
    fn log_density_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        self.calls += 1;
        if self.calls == 2 {
            return Err(OracleError::BackendFailure {
                message: "injected fatal backend failure".to_owned(),
            });
        }
        for (g, &x) in grad_out.iter_mut().zip(theta.iter()) {
            *g = -x;
        }
        let lp = -0.5 * theta.iter().map(|x| x * x).sum::<f64>();
        Ok(EvalOutcome::Finite(lp))
    }
}
impl LocalOracle for FailingProposalOracle {
    fn descriptor(&self) -> OracleDescriptor {
        StandardNormal::new(2).descriptor()
    }
}
impl DensityOracle for FailingProposalOracle {
    type Evaluator<'a> = FailingProposalEval;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(FailingProposalEval { calls: 0 })
    }
}

struct KnownRelativeOracle(StandardNormal);
impl LocalOracle for KnownRelativeOracle {
    fn descriptor(&self) -> OracleDescriptor {
        let mut d = self.0.descriptor();
        if let OracleKind::Density(ref mut semantics) = d.kind {
            semantics.normalization =
                numenomics_core::oracle::NormalizationProvenance::KnownRelative {
                    ref_id: "test-family".to_owned(),
                };
        }
        d
    }
}
impl DensityOracle for KnownRelativeOracle {
    type Evaluator<'a> = <StandardNormal as DensityOracle>::Evaluator<'a>;
    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        self.0.acquire_evaluator()
    }
}

#[test]
fn levy_curl_rejects_invalid_schedule_and_propagates_backend_failure() {
    let target = StandardNormal::new(2);
    let plan = InferencePlan::nuts(1, 0, 8, 123);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();

    // Invalid schedule [0.0, 0.0] must be rejected with DomainError.
    let bad_plan = FittedTransportPlan {
        dim: 2,
        alpha: 1.85,
        betas: vec![0.0, 0.0],
        step_sizes: vec![0.2],
        curl_matrix: vec![0.0; 4],
        base_mean: vec![0.0, 0.0],
        base_scale: vec![1.0, 1.0],
    };
    let err = run_levy_curl_with_plan(prepared, &bad_plan).unwrap_err();
    assert!(matches!(err, OracleError::DomainError { .. }));

    // BackendFailure inside proposal evaluation must propagate immediately (never swallowed).
    let valid_plan = FittedTransportPlan {
        dim: 2,
        alpha: 2.0,
        betas: vec![0.0, 0.5, 1.0],
        step_sizes: vec![0.2, 0.2],
        curl_matrix: vec![0.0; 4],
        base_mean: vec![0.0, 0.0],
        base_scale: vec![1.0, 1.0],
    };
    let failing = FailingProposalOracle;
    let prep_fail = plan.prepare(&failing, &ExecutionDevice::cpu()).unwrap();
    let err = run_levy_curl_with_plan(prep_fail, &valid_plan).unwrap_err();
    assert!(matches!(err, OracleError::BackendFailure { .. }));
}

#[test]
fn nuts_rejects_zero_max_tree_depth_and_known_relative_omits_absolute_evidence() {
    let target = StandardNormal::new(2);
    let plan = InferencePlan::nuts(1, 5, 5, 7);
    let prepared = plan.prepare(&target, &ExecutionDevice::cpu()).unwrap();
    let bad_cfg = NutsConfig {
        max_tree_depth: 0,
        ..NutsConfig::default()
    };
    let err = run_nuts_local_with_config(prepared, &bad_cfg).unwrap_err();
    assert!(matches!(err, OracleError::DomainError { .. }));

    // KnownRelative normalization provenance must NOT populate absolute log_evidence_est!
    let rel_oracle = KnownRelativeOracle(StandardNormal::new(2));
    let is_plan = InferencePlan::weighted_importance(40, 11);
    let prep_rel = is_plan
        .prepare(&rel_oracle, &ExecutionDevice::cpu())
        .unwrap();
    let res_rel = run_importance_defensive(prep_rel).unwrap();
    let ResultPayload::WeightedParticles { data, .. } = res_rel.payload() else {
        panic!("expected WeightedParticles");
    };
    assert!(
        data.log_evidence_est.is_none(),
        "KnownRelative oracle must NOT populate absolute log_evidence_est"
    );
}
