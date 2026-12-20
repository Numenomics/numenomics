//! Integration tests for Paper 12: Aegis-ABI (all 4 layers).

use numenomics_algo::aegis_abi::{
    AegisConfig, AmortizedPosterior, AmortizedProposal, GaussianProposal, HodgeConfig, HodgeEdge,
    LocalVsGlobalSummary, MixtureComponent, MixtureProposal, NeuralAffineProposal, PriorDensity,
    PsisLooStatus, SelfHealingAction, StudentTProposal, ar1_prewhitened_hac_inflation,
    compute_local_diagnostics, compute_power_scaling, compute_psis_loo, compute_sbc_ranks,
    compute_tarp_coverage, energy_distance_point, exchangeable_order_statistic_threshold,
    godambe_sandwich_eta, lyddon_fisher_eta, reweight_prior_shift, run_aegis_sbi,
    run_aegis_sbi_parallel, run_aegis_tractable_local, run_aegis_tractable_parallel,
    solve_hodge_model_comparison, summary_mahalanobis, summary_mmd_score,
};
use numenomics_core::golden::StandardNormal;
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, DensitySemantics, EvalOutcome,
    ExecutionAffinity, LocalOracle, OracleDescriptor, OracleError, OracleKind, SimulatorEvaluator,
    SimulatorOracle, SimulatorSemantics, SyncOracle, SyncSimulatorOracle,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan};
use numenomics_core::result::ResultPayload;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::psis::TiedWeightsPolicy;

/// Pure likelihood-free `SimulatorOnly` oracle (`y | theta ~ N(theta, sigma_y^2 I_d)`).
/// Implements `SimulatorOracle` and `SyncSimulatorOracle` with NO `DensityOracle`.
#[derive(Clone, Debug)]
struct PureGaussianSimulator {
    dim: usize,
    sigma_y: f64,
}

#[derive(Clone, Debug)]
struct PureGaussianSimEval {
    dim: usize,
    sigma_y: f64,
}

impl LocalOracle for PureGaussianSimulator {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("PureGaussianSimulator(d={})", self.dim),
            dim: self.dim,
            kind: OracleKind::SimulatorOnly(SimulatorSemantics {
                param_dim: self.dim,
                data_dim: self.dim,
                supports_conditioning: false,
            }),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::SIMULATOR,
            grad_source: None,
            hessian_source: None,
            param_names: (0..self.dim).map(|i| format!("theta[{i}]")).collect(),
        }
    }
}

impl SimulatorEvaluator for PureGaussianSimEval {
    fn param_dim(&self) -> usize {
        self.dim
    }

    fn data_dim(&self) -> usize {
        self.dim
    }

    fn sample_prior(
        &mut self,
        substream: &mut Substream,
        theta_out: &mut [f64],
    ) -> Result<(), OracleError> {
        if theta_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: theta_out.len(),
            });
        }
        substream.fill_normal_f64(theta_out);
        Ok(())
    }

    fn simulate_data(
        &mut self,
        theta: &[f64],
        substream: &mut Substream,
        y_out: &mut [f64],
    ) -> Result<(), OracleError> {
        if theta.len() != self.dim || y_out.len() != self.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.dim,
                actual: y_out.len(),
            });
        }
        for (dst, &th) in y_out.iter_mut().zip(theta.iter()) {
            *dst = th + self.sigma_y * substream.normal_f64();
        }
        Ok(())
    }
}

impl SimulatorOracle for PureGaussianSimulator {
    type Simulator<'a>
        = PureGaussianSimEval
    where
        Self: 'a;
    type Conditioned = ();

    fn acquire_simulator(&self) -> Result<Self::Simulator<'_>, OracleError> {
        Ok(PureGaussianSimEval {
            dim: self.dim,
            sigma_y: self.sigma_y,
        })
    }

    fn condition_on(&self, _y_obs: &[f64]) -> Result<Self::Conditioned, OracleError> {
        Err(OracleError::UnsupportedCapability(
            CapabilitySet::CONDITIONABLE,
        ))
    }
}

impl SyncSimulatorOracle for PureGaussianSimulator {
    type WorkerSimulator = PureGaussianSimEval;

    fn spawn_worker_simulator(&self) -> Result<Self::WorkerSimulator, OracleError> {
        Ok(PureGaussianSimEval {
            dim: self.dim,
            sigma_y: self.sigma_y,
        })
    }
}

#[test]
fn layer1_zero_retrain_prior_shift_recovers_exact_conjugate_posterior() {
    // Likelihood: y | theta ~ N(theta, sigma_y^2 I_2), sigma_y = 1.0, y_obs = [2.0, -1.5].
    // Reference prior: pi_0 = N(0, sigma_0^2 I_2), sigma_0 = 2.0 (prec_0 = 0.25).
    // Exact posterior under pi_0: prec_post_0 = 1.0 + 0.25 = 1.25 -> var_0 = 0.8, mu_0 = y / 1.25.
    let dim = 2;
    let y_obs = [2.0_f64, -1.5_f64];
    let prec_lik = 1.0_f64;
    let prec_0 = 0.25_f64;
    let post_var_0 = 1.0 / (prec_lik + prec_0);
    let post_sd_0 = post_var_0.sqrt();
    let post_mu_0 = [y_obs[0] * post_var_0, y_obs[1] * post_var_0];

    let proposal = GaussianProposal {
        mean: post_mu_0.to_vec(),
        scale: vec![post_sd_0; dim],
    };
    let ref_prior = PriorDensity::isotropic_normal(dim, 0.0, 2.0);
    let posterior =
        AmortizedPosterior::sample_from_proposal(&proposal, &y_obs, ref_prior, 8192, 42)
            .expect("amortized posterior sampling");

    // Shift to unseen target prior pi_new = N([0.5, -0.5], 1.0^2 I_2) (prec_new = 1.0).
    // Exact conjugate posterior under pi_new:
    //   prec_new_post = 1.0 + 1.0 = 2.0 -> var_new = 0.5, sd_new = sqrt(0.5)
    //   mu_new_post   = (1.0 * y_obs + 1.0 * mu_prior_new) / 2.0
    let mu_prior_new = [0.5_f64, -0.5_f64];
    let new_prior = PriorDensity::Normal {
        loc: mu_prior_new.to_vec(),
        scale: vec![1.0; dim],
    };
    let expected_var = 1.0 / (prec_lik + 1.0);
    let expected_sd = expected_var.sqrt();
    let expected_mu = [
        (prec_lik * y_obs[0] + mu_prior_new[0]) * expected_var,
        (prec_lik * y_obs[1] + mu_prior_new[1]) * expected_var,
    ];

    let config = AegisConfig::default();
    let shifted =
        reweight_prior_shift(&posterior, &new_prior, &config).expect("prior shift reweighting");

    assert!(shifted.diagnostics.certified_local);
    assert_eq!(shifted.diagnostics.tier, 1);
    assert!(shifted.diagnostics.k_hat < 0.5);
    let mean = shifted.mean.expect("finite posterior mean");
    let sd = shifted.sd.expect("finite posterior sd");
    for j in 0..dim {
        assert!(
            (mean[j] - expected_mu[j]).abs() < 0.05,
            "coord {j}: got mean {}, expected {}",
            mean[j],
            expected_mu[j]
        );
        assert!(
            (sd[j] - expected_sd).abs() < 0.05,
            "coord {j}: got sd {}, expected {}",
            sd[j],
            expected_sd
        );
    }

    // Verify 12-prior suite evaluates cleanly + extreme OOS prior triggers Tier 2.
    let broad_prop = StudentTProposal::isotropic(4, 0.0, 2.0, 3.5);
    let broad_ref = PriorDensity::broad_reference(4);
    let broad_post = AmortizedPosterior::sample_from_proposal(&broad_prop, &[], broad_ref, 2000, 7)
        .expect("broad posterior");
    let suite = PriorDensity::twelve_prior_suite(4);
    assert_eq!(suite.len(), 12);
    for (name, spec) in &suite {
        let res = reweight_prior_shift(&broad_post, spec, &config)
            .unwrap_or_else(|e| panic!("prior {name} failed: {e}"));
        let n_fin = res.log_weights.iter().filter(|w| w.is_finite()).count();
        assert!(
            n_fin > 50,
            "prior {name} had too few finite weights: {n_fin}"
        );
    }

    let oos_prior = PriorDensity::isotropic_normal(4, 9.0, 0.5);
    let oos_res = reweight_prior_shift(&broad_post, &oos_prior, &config).expect("oos shift");
    assert!(!oos_res.diagnostics.certified_local);
    assert_eq!(oos_res.diagnostics.tier, 2);

    // Kallioinen power-scaling sensitivity
    let base_norm = PriorDensity::isotropic_normal(4, 0.0, 1.0);
    let lp_base: Vec<f64> = (0..broad_post.n_particles)
        .map(|i| {
            base_norm
                .log_pdf(&broad_post.particles[i * 4..(i + 1) * 4])
                .expect("log_pdf")
        })
        .collect();
    let ps = compute_power_scaling(
        &broad_post.particles,
        broad_post.n_particles,
        4,
        &lp_base,
        None,
        &[0.5, 1.0, 2.0],
        TiedWeightsPolicy::Sentinel(-0.5),
    )
    .expect("power scaling");
    assert!(ps.sensitivity_score.is_finite() && ps.sensitivity_score >= 0.0);
}

#[test]
fn layer1_and_2_m5_dominant_particle_nonfinite_and_psis_loo_guards() {
    let config = AegisConfig::default();

    // M5 counterexample: [0.0; 4095] + [20.0] must NEVER pass Tier 1.
    let mut lw_dom = vec![0.0_f64; 4096];
    lw_dom[4095] = 20.0;
    let (diag_dom, _) = compute_local_diagnostics(&lw_dom, None, None, &config);
    assert_eq!(diag_dom.status, "indeterminate_sparse_tail");
    assert!(diag_dom.k_hat.is_infinite());
    assert!((diag_dom.raw_ess - 1.000_017).abs() < 1e-3);
    assert!(diag_dom.max_raw_weight > 0.9999);
    assert!(!diag_dom.certified_local);
    assert_eq!(diag_dom.tier, 2);

    // NaN and +inf force Tier 2 nonfinite refusal.
    let mut lw_nan = vec![0.0_f64; 256];
    lw_nan[0] = f64::NAN;
    let (diag_nan, _) = compute_local_diagnostics(&lw_nan, None, None, &config);
    assert_eq!(diag_nan.status, "nonfinite");
    assert!(!diag_nan.certified_local);
    assert_eq!(diag_nan.tier, 2);

    let mut lw_inf = vec![0.0_f64; 256];
    lw_inf[10] = f64::INFINITY;
    let (diag_inf, _) = compute_local_diagnostics(&lw_inf, None, None, &config);
    assert_eq!(diag_inf.status, "nonfinite");
    assert!(!diag_inf.certified_local);

    // Over-dispersed proposal: k_hat is small, but ESS/M < 0.15 -> caught by joint certificate!
    let mut rng = Substream::new(42, PhaseDomain::Production, 0, 0);
    let m = 4096;
    let mut lw_over = Vec::with_capacity(m);
    for _ in 0..m {
        let x0 = 3.0 * rng.normal_f64();
        let x1 = 3.0 * rng.normal_f64();
        let log_p = -0.5 * ((x0 / 0.5).powi(2) + (x1 / 0.5).powi(2)) - 2.0 * 0.5_f64.ln();
        let log_q = -0.5 * ((x0 / 3.0).powi(2) + (x1 / 3.0).powi(2)) - 2.0 * 3.0_f64.ln();
        lw_over.push(log_p - log_q);
    }
    let (diag_over, _) = compute_local_diagnostics(&lw_over, None, None, &config);
    assert!(diag_over.k_hat < 0.2, "got k_hat={}", diag_over.k_hat);
    assert!(
        diag_over.ess_ratio < 0.10,
        "got ess_ratio={}",
        diag_over.ess_ratio
    );
    assert!(!diag_over.certified_local);
    assert_eq!(diag_over.tier, 2);

    // PSIS-LOO: valid matrix vs zero-mass refusal.
    let mut rng_loo = Substream::new(909, PhaseDomain::Production, 0, 0);
    let n_draws = 200;
    let n_obs = 12;
    let ll: Vec<f64> = (0..n_draws * n_obs)
        .map(|_| -1.0 + 0.2 * rng_loo.normal_f64())
        .collect();
    let loo_ok = compute_psis_loo(&ll, n_draws, n_obs, None, TiedWeightsPolicy::Sentinel(-0.5))
        .expect("valid psis_loo");
    assert_eq!(loo_ok.status, PsisLooStatus::Ok);
    assert!(loo_ok.elpd_loo.is_some_and(f64::is_finite));
    assert!(loo_ok.se_elpd_loo.is_some_and(f64::is_finite));

    let zero_w = vec![0.0_f64; n_draws];
    let loo_zero = compute_psis_loo(
        &ll,
        n_draws,
        n_obs,
        Some(&zero_w),
        TiedWeightsPolicy::Sentinel(-0.5),
    )
    .expect("zero-mass psis_loo");
    assert_eq!(loo_zero.status, PsisLooStatus::ZeroMass);
    assert!(loo_zero.elpd_loo.is_none());
    assert!(loo_zero.se_elpd_loo.is_none());
}

#[test]
fn layer2_global_sbc_illusion_ood_and_calibrator_invariants() {
    // Global SBC passes on well-calibrated draws.
    let n_trials = 200;
    let m_draws = 64;
    let dim = 2;
    let mut rng = Substream::new(11, PhaseDomain::Pilot, 0, 0);
    let mut theta_true = vec![0.0; n_trials * dim];
    let mut draws = vec![0.0; n_trials * m_draws * dim];
    rng.fill_normal_f64(&mut theta_true);
    rng.fill_normal_f64(&mut draws);

    let sbc = compute_sbc_ranks(&theta_true, &draws, n_trials, m_draws, dim, 0.05, 42)
        .expect("sbc ranks");
    assert!(sbc.passes_global_sbc);

    let tarp = compute_tarp_coverage(&theta_true, &draws, n_trials, m_draws, dim, 0.10, 42)
        .expect("tarp coverage");
    assert!(tarp > 0.70 && tarp < 1.0, "unexpected TARP coverage {tarp}");

    // Local OOD dataset fails certification even though Global SBC passed!
    let n_ref = 80;
    let d_s = 4;
    let mut y_ref = vec![0.0; n_ref * d_s];
    rng.fill_normal_f64(&mut y_ref);
    let y_id = [0.1, -0.2, 0.05, 0.3];
    let y_ood = [8.0, 8.0, 8.0, 8.0];

    let mmd_id = summary_mmd_score(&y_ref, n_ref, d_s, &y_id).expect("mmd id");
    let mmd_ood = summary_mmd_score(&y_ref, n_ref, d_s, &y_ood).expect("mmd ood");
    assert!(mmd_ood > mmd_id + 0.1);

    let mahal_id = summary_mahalanobis(&y_ref, n_ref, d_s, &y_id).expect("mahal id");
    let mahal_ood = summary_mahalanobis(&y_ref, n_ref, d_s, &y_ood).expect("mahal ood");
    assert!(mahal_ood > 5.0 * mahal_id.max(1.0));

    let energy_id = energy_distance_point(&y_ref, n_ref, d_s, &y_id).expect("energy id");
    let energy_ood = energy_distance_point(&y_ref, n_ref, d_s, &y_ood).expect("energy ood");
    assert!(energy_ood > 5.0 * energy_id.max(0.5));

    let lw_ok = vec![0.0_f64; 256];
    let config = AegisConfig::default();
    let (local_id, _) =
        compute_local_diagnostics(&lw_ok, Some(&y_id), Some((&y_ref, n_ref, d_s)), &config);
    let (local_ood, _) =
        compute_local_diagnostics(&lw_ok, Some(&y_ood), Some((&y_ref, n_ref, d_s)), &config);
    assert!(local_id.certified_local);
    assert!(!local_ood.certified_local);
    assert_eq!(local_ood.status, "ood_exceeded");

    let summary = LocalVsGlobalSummary::new(sbc, &[local_id, local_ood]);
    assert!(summary.global_sbc_illusion_detected);
    assert_eq!(summary.n_local_failures, 1);

    // Calibrator invariants from Paper 12 M9:
    // 1. Exchangeable order statistic: ceil(401 * 0.975) = 391 -> value 391.0 in 1..=400.
    let vals: Vec<f64> = (1..=400).map(f64::from).collect();
    let thr = exchangeable_order_statistic_threshold(&vals, 0.025).expect("exchangeable threshold");
    assert!((thr - 391.0).abs() < 1e-12);

    // 2. Anisotropic Godambe trace-matching vs Lyddon Fisher eta: H = I_2, J = diag(1, 9).
    let h2 = [1.0, 0.0, 0.0, 1.0];
    let g2 = [1.0, 0.0, 0.0, 3.0];
    let eta_g = godambe_sandwich_eta(&g2, 2, &h2, 2, 0.02, 0.0).expect("godambe eta");
    let eta_l = lyddon_fisher_eta(&g2, 2, &h2, 2, 0.02, 0.0).expect("lyddon eta");
    assert!((eta_g - 0.2).abs() < 1e-6, "got eta_g={eta_g}");
    assert!((eta_l - (5.0 / 9.0)).abs() < 1e-6, "got eta_l={eta_l}");

    // 3. AR(1)-prewhitened HAC inflation detects strong autocorrelation vs white noise.
    let sigma = 0.3;
    let n_obs = 80;
    let mut r_white = vec![0.0; n_obs];
    for x in &mut r_white {
        *x = sigma * rng.normal_f64();
    }
    let mut r_ar1 = vec![0.0; n_obs];
    r_ar1[0] = 2.5 * sigma * rng.normal_f64();
    let innov_sd = 2.5 * sigma * (1.0 - 0.75_f64 * 0.75_f64).sqrt();
    for t in 1..n_obs {
        r_ar1[t] = 0.75 * r_ar1[t - 1] + innov_sd * rng.normal_f64();
    }
    let tau_white = ar1_prewhitened_hac_inflation(&r_white, sigma, 2, 6, 0.88);
    let tau_ar1 = ar1_prewhitened_hac_inflation(&r_ar1, sigma, 2, 6, 0.88);
    assert!(
        tau_ar1 > 5.0 * tau_white,
        "tau_ar1={tau_ar1}, tau_white={tau_white}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn layer3_tractable_fast_path_self_healing_and_local_parallel_bit_parity() {
    let oracle = StandardNormal::new(2);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(1024, 2026);
    let config = AegisConfig::default();

    // 1. Well-matched NeuralAffineProposal -> Tier 1 certified fast path + bit-identical parallel.
    let good_prop = NeuralAffineProposal {
        dim: 2,
        data_dim: 2,
        mean_bias: vec![0.0, 0.0],
        mean_weights: vec![0.0, 0.0, 0.0, 0.0],
        log_scale_bias: vec![0.05, 0.05],
        log_scale_weights: vec![0.0, 0.0, 0.0, 0.0],
        df: None,
    };
    let y_obs = [0.0, 0.0];
    let run_loc = plan.prepare(&oracle, &device).expect("prepare local");
    let run_par = plan
        .prepare_parallel(&oracle, &device)
        .expect("prepare parallel");

    let out_loc = run_aegis_tractable_local(run_loc, &good_prop, &y_obs, None, &config)
        .expect("tractable local fast path");
    let out_par = run_aegis_tractable_parallel(run_par, &good_prop, &y_obs, None, &config)
        .expect("tractable parallel fast path");

    assert_eq!(out_loc.action, SelfHealingAction::CertifiedFastPath);
    assert!(out_loc.initial_diagnostics.certified_local);
    assert_eq!(out_loc.action, out_par.action);

    match (out_loc.result.payload(), out_par.result.payload()) {
        (
            ResultPayload::WeightedParticles { data: d_loc, .. },
            ResultPayload::WeightedParticles { data: d_par, .. },
        ) => {
            // Exact bit-for-bit parity between local and parallel!
            assert_eq!(d_loc.particles.as_ref(), d_par.particles.as_ref());
            assert_eq!(d_loc.log_weights.as_ref(), d_par.log_weights.as_ref());
            let log_z = d_loc.log_evidence_est.expect("exact evidence reported");
            assert!(log_z.abs() < 0.05, "expected log Z ~ 0.0, got {log_z}");
        }
        _ => panic!("expected WeightedParticles payload"),
    }

    // 2. Misspecified / shifted narrow proposal -> fails local cert -> triggers self-healing!
    let bad_prop = GaussianProposal {
        mean: vec![3.0, -3.0],
        scale: vec![0.4, 0.4],
    };
    let heal_cfg = AegisConfig {
        defensive_t_scale_mult: 2.5,
        defensive_mix_weight: 0.5,
        n_heal_particles: 2048,
        ..Default::default()
    };

    let run_bad_loc = plan.prepare(&oracle, &device).expect("prepare bad local");
    let run_bad_par = plan
        .prepare_parallel(&oracle, &device)
        .expect("prepare bad parallel");

    let heal_loc = run_aegis_tractable_local(run_bad_loc, &bad_prop, &y_obs, None, &heal_cfg)
        .expect("tractable local heal");
    let heal_par = run_aegis_tractable_parallel(run_bad_par, &bad_prop, &y_obs, None, &heal_cfg)
        .expect("tractable parallel heal");

    assert!(!heal_loc.initial_diagnostics.certified_local);
    assert!(matches!(
        heal_loc.action,
        SelfHealingAction::DefensiveMixtureAugmented { .. }
    ));

    // Bit-for-bit parity between local and parallel in Tier-2 self-healing!
    match (heal_loc.result.payload(), heal_par.result.payload()) {
        (
            ResultPayload::WeightedParticles { data: d_loc, .. },
            ResultPayload::WeightedParticles { data: d_par, .. },
        ) => {
            assert_eq!(d_loc.particles.as_ref(), d_par.particles.as_ref());
            assert_eq!(d_loc.log_weights.as_ref(), d_par.log_weights.as_ref());
            // Compute healed weighted posterior mean -> must be much closer to [0, 0] than raw [3, -3]!
            let max_lw = d_loc
                .log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = d_loc
                .log_weights
                .iter()
                .map(|&lw| {
                    if lw.is_finite() {
                        (lw - max_lw).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let w_sum: f64 = ws.iter().sum();
            let mut mean = [0.0; 2];
            for (i, &w) in ws.iter().enumerate() {
                let wn = w / w_sum;
                mean[0] += wn * d_loc.particles[i * 2];
                mean[1] += wn * d_loc.particles[i * 2 + 1];
            }
            let healed_err = (mean[0] * mean[0] + mean[1] * mean[1]).sqrt();
            let raw_err = (3.0_f64 * 3.0 + 3.0 * 3.0).sqrt();
            assert!(
                healed_err < 0.5 && healed_err < 0.2 * raw_err,
                "healed mean {mean:?} (err={healed_err}) did not recover target [0, 0]"
            );
        }
        _ => panic!("expected WeightedParticles payload after self-healing"),
    }

    // 3. Optional IMH polish mode triggers DefensiveImhPolished.
    let mut imh_cfg = heal_cfg;
    imh_cfg.imh_polish_steps = 4;
    imh_cfg.n_heal_particles = 512;
    let run_imh = plan.prepare(&oracle, &device).expect("prepare imh");
    let imh_out =
        run_aegis_tractable_local(run_imh, &bad_prop, &y_obs, None, &imh_cfg).expect("imh polish");
    match imh_out.action {
        SelfHealingAction::DefensiveImhPolished {
            imh_accept_rate, ..
        } => {
            assert!(imh_accept_rate > 0.0 && imh_accept_rate <= 1.0);
        }
        other => panic!("expected DefensiveImhPolished, got {other:?}"),
    }

    // Exercise MixtureProposal adapter as well.
    let mix = MixtureProposal {
        weights: vec![0.5, 0.5],
        components: vec![
            MixtureComponent::Gaussian(GaussianProposal::isotropic(2, 0.0, 1.0)),
            MixtureComponent::StudentT(StudentTProposal::isotropic(2, 0.0, 1.5, 4.0)),
        ],
    };
    let mut rng_m = Substream::new(5, PhaseDomain::Production, 0, 0);
    let mut pt = [0.0; 2];
    let lq_m = mix
        .sample_and_log_density(&y_obs, &mut rng_m, &mut pt)
        .expect("mixture sample");
    assert!(lq_m.is_finite());
}

#[test]
fn layer3_simulator_only_sbi_mode_certifies_id_refuses_ood_and_has_parallel_parity() {
    let sim_oracle = PureGaussianSimulator {
        dim: 2,
        sigma_y: 0.5,
    };
    assert!(sim_oracle.descriptor().kind.is_simulator_only());

    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::sbi(512, 777);
    let config = AegisConfig::default();

    let ref_prior = PriorDensity::isotropic_normal(2, 0.0, 2.0);
    let target_prior = PriorDensity::isotropic_normal(2, 0.2, 1.5);

    // 1. In-distribution observation -> Tier 1 accepted with WeightedParticles (log_evidence_est == None!).
    let y_id = [0.25, -0.15];
    let prop_id = GaussianProposal {
        mean: y_id.to_vec(),
        scale: vec![0.5, 0.5],
    };
    let run_id_loc = plan
        .prepare_simulator(&sim_oracle, &device)
        .expect("prepare sbi loc");
    let run_id_par = plan
        .prepare_simulator(&sim_oracle, &device)
        .expect("prepare sbi par");

    let out_loc = run_aegis_sbi(
        run_id_loc,
        &prop_id,
        &y_id,
        &ref_prior,
        &target_prior,
        &config,
    )
    .expect("sbi local id");
    let out_par = run_aegis_sbi_parallel(
        run_id_par,
        &prop_id,
        &y_id,
        &ref_prior,
        &target_prior,
        &config,
    )
    .expect("sbi parallel id");

    assert_eq!(out_loc.action, SelfHealingAction::CertifiedFastPath);
    assert!(out_loc.final_diagnostics.certified_local);
    assert!(out_loc.log_z_ratio.is_some_and(f64::is_finite));
    assert_eq!(out_loc.log_z_ratio, out_par.log_z_ratio);

    match (out_loc.result.payload(), out_par.result.payload()) {
        (
            ResultPayload::WeightedParticles { data: d_loc, .. },
            ResultPayload::WeightedParticles { data: d_par, .. },
        ) => {
            assert!(d_loc.log_evidence_est.is_none());
            assert_eq!(d_loc.particles.as_ref(), d_par.particles.as_ref());
            assert_eq!(d_loc.log_weights.as_ref(), d_par.log_weights.as_ref());
        }
        _ => panic!("expected WeightedParticles payload for certified SBI"),
    }

    // 2. OOD observation (far from posterior predictive simulations) -> honest AuditVerdict refusal!
    let y_ood = [15.0, -15.0];
    let run_ood = plan
        .prepare_simulator(&sim_oracle, &device)
        .expect("prepare sbi ood");
    let out_ood = run_aegis_sbi(
        run_ood,
        &prop_id,
        &y_ood,
        &ref_prior,
        &target_prior,
        &config,
    )
    .expect("sbi ood refusal");

    assert!(!out_ood.final_diagnostics.certified_local);
    assert_eq!(out_ood.final_diagnostics.tier, 2);
    assert!(out_ood.log_z_ratio.is_none());
    assert!(matches!(
        out_ood.action,
        SelfHealingAction::RefusedSimulatorOod { .. }
    ));
    match out_ood.result.payload() {
        ResultPayload::AuditVerdict { data, diagnostics } => {
            assert!(!data.passed);
            assert_ne!(data.refusal_reasons, [] as [String; 0]);
            assert!(diagnostics.checks_failed >= 1);
        }
        _ => panic!("expected AuditVerdict payload on SBI refusal"),
    }
}

#[test]
fn layer4_hodge_model_comparison_exact_curl_fault_localization_and_validation() {
    // 1. Exact conservative pairwise differences on K_5 -> zero curl, exact log-evidences up to constant.
    let true_log_z = [1.5_f64, -0.5, 2.8, 0.2, -1.0];
    let k = true_log_z.len();
    let mut exact_edges = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            exact_edges.push(HodgeEdge::new(i, j, true_log_z[j] - true_log_z[i]));
        }
    }
    let cfg = HodgeConfig::default();
    let res = solve_hodge_model_comparison(k, &exact_edges, &cfg).expect("exact K_5 hodge");

    assert!(res.is_two_edge_connected);
    assert!(res.is_single_edge_identifiable);
    assert!(res.cycle_inconsistency_norm < 1e-12);
    assert!(res.chi_squared < 1e-12);
    assert!(res.max_abs_curl_residual < 1e-12);
    assert_eq!(res.degrees_of_freedom, exact_edges.len() - (k - 1));

    // Zero-sum centered potentials match true_log_z - mean(true_log_z).
    let mean_z = true_log_z.iter().sum::<f64>() / f64::from(u32::try_from(k).expect("k fits u32"));
    for (&pot, &lz) in res.potentials.iter().zip(&true_log_z) {
        assert!((pot - (lz - mean_z)).abs() < 1e-11);
    }

    // Posterior model probabilities match softmax(true_log_z).
    let max_z = true_log_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = true_log_z.iter().map(|&z| (z - max_z).exp()).collect();
    let sum_e: f64 = exps.iter().sum();
    for (&prob, &e) in res.posterior_model_probs.iter().zip(&exps) {
        assert!((prob - e / sum_e).abs() < 1e-12);
    }

    // Canonical ResultPayload::ModelGraphEvidence check.
    match res.result.payload() {
        ResultPayload::ModelGraphEvidence { data, diagnostics } => {
            assert_eq!(data.vertex_ids.len(), k);
            assert_eq!(diagnostics.edge_count, exact_edges.len());
            assert!(diagnostics.max_cycle_residual < 1e-12);
            assert!(data.relative_log_evidences[0].abs() < 1e-12);
        }
        _ => panic!("expected ModelGraphEvidence payload"),
    }

    // 2. Single-edge fault localization on K_5 uniquely identifies corrupted edge.
    let mut corrupt_edges = exact_edges;
    let fault_idx = 3;
    corrupt_edges[fault_idx].delta += 6.0;
    let res_fault =
        solve_hodge_model_comparison(k, &corrupt_edges, &cfg).expect("corrupt K_5 hodge");
    assert!(res_fault.cycle_inconsistency_norm > 1.0);
    assert_eq!(res_fault.localized_fault_edge, Some(fault_idx));

    // 3. Inconsistent triangle K_3: non-zero curl, 2-edge-connected, NOT single-edge identifiable (tied 1/3 scores).
    let tri_edges = [
        HodgeEdge::new(0, 1, 1.0),
        HodgeEdge::new(1, 2, 0.0),
        HodgeEdge::new(0, 2, 0.0),
    ];
    let res_tri = solve_hodge_model_comparison(3, &tri_edges, &cfg).expect("K_3 hodge");
    assert!(res_tri.is_two_edge_connected);
    assert!(!res_tri.is_single_edge_identifiable);
    assert!(res_tri.cycle_inconsistency_norm > 0.5);
    assert_eq!(res_tri.localized_fault_edge, None);
    for &sc in &res_tri.fault_scores {
        assert!((sc - 1.0 / 3.0).abs() < 1e-11, "expected 1/3, got {sc}");
    }

    // 4. Validation rejects self-loops, duplicates, disconnected graphs, and bridges when allow_bridges=false.
    assert!(solve_hodge_model_comparison(3, &[HodgeEdge::new(0, 0, 0.0)], &cfg).is_err());
    assert!(
        solve_hodge_model_comparison(
            3,
            &[
                HodgeEdge::new(0, 1, 1.0),
                HodgeEdge::new(1, 0, -1.0),
                HodgeEdge::new(1, 2, 0.5),
            ],
            &cfg,
        )
        .is_err()
    );
    assert!(
        solve_hodge_model_comparison(
            4,
            &[
                HodgeEdge::new(0, 1, 1.0),
                HodgeEdge::new(1, 2, 1.0),
                HodgeEdge::new(0, 2, 2.0),
            ],
            &cfg,
        )
        .is_err()
    );
    let strict_cfg = HodgeConfig {
        allow_bridges: false,
        ..HodgeConfig::default()
    };
    assert!(
        solve_hodge_model_comparison(
            4,
            &[
                HodgeEdge::new(0, 1, 1.0),
                HodgeEdge::new(1, 2, 1.0),
                HodgeEdge::new(0, 2, 2.0),
                HodgeEdge::new(2, 3, 0.5),
            ],
            &strict_cfg,
        )
        .is_err()
    );
}

#[test]
fn regression_s1_imh_resamples_from_weighted_cloud_and_reports_truthful_diagnostics() {
    let oracle = StandardNormal::new(1);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(1024, 2027);
    let shifted_prop = GaussianProposal {
        mean: vec![5.0],
        scale: vec![0.5],
    };
    let cfg = AegisConfig {
        defensive_t_scale_mult: 2.5,
        defensive_mix_weight: 0.5,
        n_heal_particles: 2048,
        imh_polish_steps: 1,
        ..Default::default()
    };

    let run_loc = plan.prepare(&oracle, &device).expect("prepare local");
    let run_par = plan
        .prepare_parallel(&oracle, &device)
        .expect("prepare parallel");
    let out_loc = run_aegis_tractable_local(run_loc, &shifted_prop, &[0.0], None, &cfg)
        .expect("local imh polish");
    let out_par = run_aegis_tractable_parallel(run_par, &shifted_prop, &[0.0], None, &cfg)
        .expect("parallel imh polish");

    assert!(matches!(
        out_loc.action,
        SelfHealingAction::DefensiveImhPolished { .. }
    ));
    assert_eq!(out_loc.action, out_par.action);
    assert_eq!(out_loc.final_diagnostics, out_par.final_diagnostics);

    // Truthful diagnostics reflect pre-resampling defensive IS repair, NOT a fake ESS/N == 1.0!
    assert!(
        out_loc.final_diagnostics.ess_ratio < 0.95,
        "expected truthful pre-resampling ESS ratio < 0.95, got {}",
        out_loc.final_diagnostics.ess_ratio
    );

    match (out_loc.result.payload(), out_par.result.payload()) {
        (
            ResultPayload::WeightedParticles { data: d_loc, .. },
            ResultPayload::WeightedParticles { data: d_par, .. },
        ) => {
            // Exact bit-for-bit local vs parallel parity.
            assert_eq!(d_loc.particles.as_ref(), d_par.particles.as_ref());
            assert_eq!(d_loc.log_weights.as_ref(), d_par.log_weights.as_ref());
            assert_eq!(d_loc.log_evidence_est, d_par.log_evidence_est);

            // Output log-weights are uniform 0.0 (unweighted resampled+rejuvenated draws).
            assert!(d_loc.log_weights.iter().all(|&w| w == 0.0));

            // Pre-resampling defensive IS log-evidence is preserved (StandardNormal log Z = 0).
            let log_z = d_loc
                .log_evidence_est
                .expect("pre-resampling log_evidence_est preserved");
            assert!(log_z.abs() < 0.25, "expected log Z ~ 0.0, got {log_z}");

            // After just 1 IMH step, mean must already target N(0, 1) (not shifted ~4.8!).
            let n_f = f64::from(u32::try_from(d_loc.n_particles).expect("n_particles fits u32"));
            let mean: f64 = d_loc.particles.iter().sum::<f64>() / n_f;
            assert!(
                mean.abs() < 0.35,
                "expected IMH mean near 0.0 after resampling + 1 step, got {mean}"
            );
        }
        _ => panic!("expected WeightedParticles payload"),
    }
}

#[test]
fn regression_s2_likelihood_tempering_requires_prior_separation_and_preserves_prior_scale() {
    let oracle = StandardNormal::new(1);
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::absolute_evidence(2048, 2028);
    let prop = GaussianProposal {
        mean: vec![0.0],
        scale: vec![1.2],
    };
    let unit_norm = PriorDensity::isotropic_normal(1, 0.0, 1.0);

    // 1. Tempering with prior_shift = None MUST be rejected with DomainError.
    let cfg_temp = AegisConfig {
        tempered_eta: Some(0.5),
        ..Default::default()
    };
    let err_loc = run_aegis_tractable_local(
        plan.prepare(&oracle, &device).expect("prepare"),
        &prop,
        &[0.0],
        None,
        &cfg_temp,
    )
    .expect_err("tempering without prior_shift must fail locally");
    assert!(matches!(err_loc, OracleError::DomainError { .. }));

    let err_par = run_aegis_tractable_parallel(
        plan.prepare_parallel(&oracle, &device)
            .expect("prepare par"),
        &prop,
        &[0.0],
        None,
        &cfg_temp,
    )
    .expect_err("tempering without prior_shift must fail in parallel");
    assert!(matches!(err_par, OracleError::DomainError { .. }));

    // Invalid eta values (<= 0 or NaN) must be rejected.
    for bad_eta in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let bad_cfg = AegisConfig {
            tempered_eta: Some(bad_eta),
            ..Default::default()
        };
        let err = run_aegis_tractable_local(
            plan.prepare(&oracle, &device).expect("prepare"),
            &prop,
            &[0.0],
            Some((&unit_norm, &unit_norm)),
            &bad_cfg,
        )
        .expect_err("invalid eta must fail");
        assert!(matches!(err, OracleError::DomainError { .. }));
    }

    // 2. Flat likelihood (oracle = N(0, 1) prior) with eta = 0.5 and prior_shift = (N(0,1), N(0,1)):
    //    only the likelihood (0) is tempered, so target remains N(0, 1) with second moment ~ 1.0!
    let out = run_aegis_tractable_local(
        plan.prepare(&oracle, &device).expect("prepare"),
        &prop,
        &[0.0],
        Some((&unit_norm, &unit_norm)),
        &cfg_temp,
    )
    .expect("tempered run with prior_shift");
    match out.result.payload() {
        ResultPayload::WeightedParticles { data, .. } => {
            let max_lw = data
                .log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = data
                .log_weights
                .iter()
                .map(|&lw| {
                    if lw.is_finite() {
                        (lw - max_lw).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let w_sum: f64 = ws.iter().sum();
            let second_moment: f64 = data
                .particles
                .iter()
                .zip(ws.iter())
                .map(|(&x, &w)| (w / w_sum) * x * x)
                .sum();
            assert!(
                (second_moment - 1.0).abs() < 0.15,
                "expected unit-normal second moment ~ 1.0 under flat likelihood + eta=0.5, got {second_moment}"
            );
        }
        _ => panic!("expected WeightedParticles payload"),
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn regression_s8_nonfinite_observations_and_summaries_fail_ood_and_sbi_certification() {
    let mut rng = Substream::new(99, PhaseDomain::Pilot, 0, 0);
    let n_ref = 32;
    let d_s = 2;
    let mut y_ref = vec![0.0; n_ref * d_s];
    rng.fill_normal_f64(&mut y_ref);
    let y_nan = [f64::NAN, 0.0];
    let y_ok = [0.1, -0.1];

    // 1. All three OOD metrics reject non-finite y_obs or y_ref with NonFiniteOutput.
    assert!(matches!(
        summary_mmd_score(&y_ref, n_ref, d_s, &y_nan),
        Err(OracleError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        summary_mahalanobis(&y_ref, n_ref, d_s, &y_nan),
        Err(OracleError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        energy_distance_point(&y_ref, n_ref, d_s, &y_nan),
        Err(OracleError::NonFiniteOutput { .. })
    ));

    let mut y_ref_nan = y_ref.clone();
    y_ref_nan[3] = f64::INFINITY;
    assert!(matches!(
        summary_mmd_score(&y_ref_nan, n_ref, d_s, &y_ok),
        Err(OracleError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        summary_mahalanobis(&y_ref_nan, n_ref, d_s, &y_ok),
        Err(OracleError::NonFiniteOutput { .. })
    ));
    assert!(matches!(
        energy_distance_point(&y_ref_nan, n_ref, d_s, &y_ok),
        Err(OracleError::NonFiniteOutput { .. })
    ));

    // 2. compute_local_diagnostics rejects NaN observation even with finite y_sim & tied weights.
    let lw_tied = vec![0.0_f64; 256];
    let config = AegisConfig::default();
    let (diag_nan_obs, _) =
        compute_local_diagnostics(&lw_tied, Some(&y_nan), Some((&y_ref, n_ref, d_s)), &config);
    assert!(!diag_nan_obs.certified_local);
    assert_eq!(diag_nan_obs.tier, 2);
    assert_eq!(diag_nan_obs.status, "nonfinite_summary");
    assert!(diag_nan_obs.ood_score.is_infinite());

    // Non-finite simulated predictive summaries also fail certification.
    let (diag_nan_sim, _) = compute_local_diagnostics(
        &lw_tied,
        Some(&y_ok),
        Some((&y_ref_nan, n_ref, d_s)),
        &config,
    );
    assert!(!diag_nan_sim.certified_local);
    assert_eq!(diag_nan_sim.tier, 2);
    assert_eq!(diag_nan_sim.status, "nonfinite_summary");
    assert!(diag_nan_sim.ood_score.is_infinite());

    // When (Some(obs), Some(sim)) is supplied and all OOD metrics fail (e.g., n_sim < 2),
    // ood_score must NOT default to 0.0 — it must be +inf and fail certification.
    let (diag_fail_ood, _) = compute_local_diagnostics(
        &lw_tied,
        Some(&y_ok),
        Some((&y_ref[..d_s], 1, d_s)),
        &config,
    );
    assert!(!diag_fail_ood.certified_local);
    assert!(diag_fail_ood.ood_score.is_infinite());

    // 3. End-to-end SBI run with NaN observation refuses honestly via AuditVerdict.
    let sim_oracle = PureGaussianSimulator {
        dim: 2,
        sigma_y: 0.5,
    };
    let device = ExecutionDevice::cpu();
    let plan = InferencePlan::sbi(256, 778);
    let ref_prior = PriorDensity::isotropic_normal(2, 0.0, 2.0);
    let prop = GaussianProposal::isotropic(2, 0.0, 0.5);
    let out_nan = run_aegis_sbi(
        plan.prepare_simulator(&sim_oracle, &device)
            .expect("prepare sbi"),
        &prop,
        &y_nan,
        &ref_prior,
        &ref_prior,
        &config,
    )
    .expect("sbi nan obs refusal");
    assert!(!out_nan.final_diagnostics.certified_local);
    assert_eq!(out_nan.final_diagnostics.status, "nonfinite_summary");
    assert!(out_nan.final_diagnostics.ood_score.is_infinite());
    assert!(matches!(
        out_nan.action,
        SelfHealingAction::RefusedSimulatorOod { .. }
    ));
    assert!(matches!(
        out_nan.result.payload(),
        ResultPayload::AuditVerdict { data, .. } if !data.passed
    ));

    // 4. Extreme-scale finite observation (y_ref = [-1, 1], y_obs = [1e200] or [1e308]):
    //    must NOT drop overflowing Mahalanobis/Energy to fall back to bounded RBF MMD (~1.0 < 5.0).
    let y_ref_1d = [-1.0_f64, 1.0_f64];
    for extreme in [1e200_f64, 1e308_f64] {
        let y_ext = [extreme];
        let mahal = summary_mahalanobis(&y_ref_1d, 2, 1, &y_ext).expect("mahalanobis");
        let energy = energy_distance_point(&y_ref_1d, 2, 1, &y_ext).expect("energy");
        assert!(
            mahal > 1e100,
            "expected huge/infinite mahalanobis for y_obs={extreme:e}, got {mahal}"
        );
        assert!(
            energy > 1e100,
            "expected huge/infinite energy for y_obs={extreme:e}, got {energy}"
        );
        let (diag_ext, _) =
            compute_local_diagnostics(&lw_tied, Some(&y_ext), Some((&y_ref_1d, 2, 1)), &config);
        assert!(
            !diag_ext.certified_local,
            "extreme observation y_obs={extreme:e} must fail OOD certification (got ood_score={})",
            diag_ext.ood_score
        );
        assert_eq!(diag_ext.tier, 2);
        assert!(
            diag_ext.ood_score > config.ood_threshold,
            "expected ood_score > {}, got {}",
            config.ood_threshold,
            diag_ext.ood_score
        );
    }
}

/// Oracle that always returns a constant huge negative log-density (-1e20) or -inf (all-zero mass)
/// to test max-shifted normalization and invalid-cloud IMH guarding (Sol R2 S1).
#[derive(Clone, Debug)]
struct ConstantLogDensityOracle {
    dim: usize,
    value: f64,
}

#[derive(Clone, Debug)]
struct ConstantLogDensityEval {
    dim: usize,
    value: f64,
}

impl DensityEvaluator for ConstantLogDensityEval {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&mut self, _theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if self.value.is_finite() {
            Ok(EvalOutcome::Finite(self.value))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl LocalOracle for ConstantLogDensityOracle {
    fn descriptor(&self) -> OracleDescriptor {
        OracleDescriptor {
            name: "constant_log_density".to_owned(),
            dim: self.dim,
            param_names: (0..self.dim).map(|i| format!("x_{i}")).collect(),
            kind: OracleKind::Density(DensitySemantics::exact_lebesgue()),
            capabilities: CapabilitySet::LOG_DENSITY,
            grad_source: None,
            hessian_source: None,
            affinity: ExecutionAffinity::ConcurrentWorkers,
        }
    }
}

impl DensityOracle for ConstantLogDensityOracle {
    type Evaluator<'a> = ConstantLogDensityEval;

    fn acquire_evaluator(&self) -> Result<Self::Evaluator<'_>, OracleError> {
        Ok(ConstantLogDensityEval {
            dim: self.dim,
            value: self.value,
        })
    }
}

impl SyncOracle for ConstantLogDensityOracle {
    type WorkerEvaluator = ConstantLogDensityEval;

    fn spawn_worker_evaluator(&self) -> Result<Self::WorkerEvaluator, OracleError> {
        Ok(ConstantLogDensityEval {
            dim: self.dim,
            value: self.value,
        })
    }
}

#[test]
fn regression_s1_r2_max_shifted_normalization_and_zero_mass_cloud_refuses_imh() {
    let device = ExecutionDevice::cpu();
    let cfg = AegisConfig {
        imh_polish_steps: 2,
        n_heal_particles: 64,
        ..Default::default()
    };

    // 1. Massive constant negative log-weights (-1e20): max-shifted normalization must yield
    //    uniform weights summing to 1.0 (raw_ess == N, NOT 1.0 or collapsed to ancestor 0).
    let huge_neg_lw = vec![-1e20_f64; 64];
    let (diag_neg, _) = compute_local_diagnostics(&huge_neg_lw, None, None, &cfg);
    assert!(
        (diag_neg.raw_ess - 64.0).abs() < 1e-6,
        "expected raw_ess == 64.0 for [-1e20; 64], got {}",
        diag_neg.raw_ess
    );
    assert!(
        (diag_neg.max_raw_weight - (1.0 / 64.0)).abs() < 1e-12,
        "expected max_raw_weight == 1/64, got {}",
        diag_neg.max_raw_weight
    );

    // 2. All-outside-support target (-inf everywhere): Tier-2 IMH must NOT run or claim
    //    DefensiveImhPolished on a zero-mass cloud — retain weighted failure diagnostics.
    let zero_mass_oracle = ConstantLogDensityOracle {
        dim: 1,
        value: f64::NEG_INFINITY,
    };
    let prop = GaussianProposal::isotropic(1, 0.0, 1.0);
    let plan = InferencePlan::weighted_importance(64, 3030);
    let out_loc = run_aegis_tractable_local(
        plan.prepare(&zero_mass_oracle, &device).expect("prepare"),
        &prop,
        &[0.0],
        None,
        &cfg,
    )
    .expect("zero-mass local run");
    let out_par = run_aegis_tractable_parallel(
        plan.prepare_parallel(&zero_mass_oracle, &device)
            .expect("prepare par"),
        &prop,
        &[0.0],
        None,
        &cfg,
    )
    .expect("zero-mass parallel run");

    assert!(!out_loc.final_diagnostics.certified_local);
    assert_eq!(out_loc.final_diagnostics.status, "all_zero");
    assert!(matches!(
        out_loc.action,
        SelfHealingAction::DefensiveMixtureAugmented { .. }
    ));
    assert_eq!(out_loc.action, out_par.action);
    assert_eq!(out_loc.final_diagnostics, out_par.final_diagnostics);
}

#[test]
#[allow(clippy::too_many_lines)]
fn regression_s8_and_s15_r3_energy_common_scaling_and_hodge_softmax_overflow() {
    // S8 R3 (1): y_ref = [-1, 1, -1, 1] and y_obs = [6e307] must return finite ~1.2e308, not inf.
    let y_ref = [-1.0_f64, 1.0_f64, -1.0_f64, 1.0_f64];
    let y_obs = [6e307_f64];
    let ed = energy_distance_point(&y_ref, 4, 1, &y_obs).expect("energy 6e307");
    assert!(ed.is_finite(), "expected finite energy ~1.2e308, got {ed}");
    let rel_err = (ed - 1.2e308_f64).abs() / 1.2e308_f64;
    assert!(
        rel_err < 1e-6,
        "expected energy ~1.2e308, got {ed:e} (rel_err={rel_err:e})"
    );

    // S8 R3 (2): huge reference spread [-1e308, 1e308, -1e308, 1e308] and y_obs = [1e308]
    // must NOT overflow both sums and collapse to 0.0 via (inf - inf).max(0.0).
    let y_ref_huge = [-1e308_f64, 1e308_f64, -1e308_f64, 1e308_f64];
    let y_obs_huge = [1e308_f64];
    let ed_huge = energy_distance_point(&y_ref_huge, 4, 1, &y_obs_huge).expect("energy huge");
    let expected_huge = (2.0 / 3.0) * 1e308_f64;
    assert!(ed_huge.is_finite(), "expected finite energy, got {ed_huge}");
    assert!(
        (ed_huge - expected_huge).abs() / expected_huge < 1e-6,
        "expected {expected_huge:e}, got {ed_huge:e}"
    );

    // S15 R3: two-model Hodge graph with delta = 1e308 and log_model_priors = [0, 1.5e308]
    // must return posterior_model_probs = [0.0, 1.0], NOT [1.0, 0.0].
    let edges = vec![HodgeEdge::new(0, 1, 1e308_f64)];
    let hodge_cfg = HodgeConfig {
        log_model_priors: Some(vec![0.0, 1.5e308_f64]),
        allow_bridges: true,
        ..Default::default()
    };
    let res = solve_hodge_model_comparison(2, &edges, &hodge_cfg).expect("hodge extreme prior");
    assert!(
        res.posterior_model_probs[0] < 1e-12 && (res.posterior_model_probs[1] - 1.0).abs() < 1e-12,
        "expected [0.0, 1.0], got {:?}",
        res.posterior_model_probs
    );

    // S8 R4: tiny subnormal span between f64::MIN_POSITIVE and its next representable float
    // must NOT be erased by halving endpoints before subtraction.
    let tiny_obs = [f64::MIN_POSITIVE];
    let next_f = f64::MIN_POSITIVE.next_up();
    let tiny_ref = [next_f, next_f];
    let ed_tiny = energy_distance_point(&tiny_ref, 2, 1, &tiny_obs).expect("energy tiny span");
    let expected_tiny = 2.0 * f64::from_bits(1);
    assert_eq!(
        ed_tiny, expected_tiny,
        "expected exact 2*ulp subnormal energy {expected_tiny:e}, got {ed_tiny:e}"
    );

    // S8 R5, R6 & R7: near-MAX exact energy distances must equal exact f64::MAX without overflow.
    for a in [0.91 * f64::MAX, (0.91 * f64::MAX).next_down().next_down()] {
        let near_max_ref = [-a, -f64::MAX / 2.0];
        let ed_near_max =
            energy_distance_point(&near_max_ref, 2, 1, &[0.0]).expect("energy near max");
        assert_eq!(
            ed_near_max,
            f64::MAX,
            "expected exact f64::MAX for a={a:e}, got {ed_near_max:e}"
        );
    }
    let pos_max_ref = [0.75 * 2.0_f64.powi(970), f64::MAX / 2.0];
    let ed_pos_max =
        energy_distance_point(&pos_max_ref, 2, 1, &[f64::MAX]).expect("energy pos max");
    assert_eq!(
        ed_pos_max,
        f64::MAX,
        "expected exact f64::MAX for y_obs=[MAX], y_ref=[0.75*2^970, MAX/2], got {ed_pos_max:e}"
    );

    // S8 R8: translation invariance with huge x = 2^550 and unit gap in coordinate 1.
    let x_big = 2.0_f64.powi(550);
    let trans_obs = [x_big, 0.0];
    let trans_ref = [x_big, 1.0, x_big.next_up(), 1.0];
    let ed_trans = energy_distance_point(&trans_ref, 2, 2, &trans_obs).expect("energy translation");
    assert!(
        (ed_trans - 1.0).abs() < 1e-12,
        "expected translation-invariant energy == 1.0, got {ed_trans:e}"
    );

    // S8 R9 (1): obs = [0], ref = [2^-400, 2^700] => exact energy = 2^-399 (1100-bit exponent gap).
    let wide_ref = [2.0_f64.powi(-400), 2.0_f64.powi(700)];
    let ed_wide = energy_distance_point(&wide_ref, 2, 1, &[0.0]).expect("energy wide gap");
    assert_eq!(
        ed_wide,
        2.0_f64.powi(-399),
        "expected exact 2^-399, got {ed_wide:e}"
    );

    // S8 R9 (2): obs = [0, 1], ref = [[-L, 0], [L, 0]] for L = 2^550 => exact energy = 2^-550.
    let l_big = 2.0_f64.powi(550);
    let ortho_ref = [-l_big, 0.0, l_big, 0.0];
    let ed_ortho =
        energy_distance_point(&ortho_ref, 2, 2, &[0.0, 1.0]).expect("energy ortho residual");
    assert_eq!(
        ed_ortho,
        2.0_f64.powi(-550),
        "expected exact 2^-550, got {ed_ortho:e}"
    );

    // S8 R10: irrational leading norm sqrt(2)*L cancellation with L = 2^550, obs = [1, -1],
    // ref = [[-L, -L], [L, L]] => exact energy = 2 / (L * sqrt(2)) = sqrt(2) * 2^-550.
    let diag_ref = [-l_big, -l_big, l_big, l_big];
    let ed_diag =
        energy_distance_point(&diag_ref, 2, 2, &[1.0, -1.0]).expect("energy irrational cancel");
    let expected_diag = std::f64::consts::SQRT_2 * 2.0_f64.powi(-550);
    assert!(
        (ed_diag - expected_diag).abs() <= 4.0 * expected_diag * f64::EPSILON,
        "expected {expected_diag:.17e}, got {ed_diag:.17e}"
    );

    // S15 R4: edges (0,1,-1e16) and (0,2,1e16) with priors [1, 0, -1e16] must preserve the
    // +1.0 logit difference via compensated summation (~[0.731, 0.0, 0.269]), NOT [0.5, 0, 0.5].
    let edges_r4 = vec![
        HodgeEdge::new(0, 1, -1e16_f64),
        HodgeEdge::new(0, 2, 1e16_f64),
    ];
    let cfg_r4 = HodgeConfig {
        log_model_priors: Some(vec![1.0, 0.0, -1e16_f64]),
        allow_bridges: true,
        ..Default::default()
    };
    let res_r4 = solve_hodge_model_comparison(3, &edges_r4, &cfg_r4).expect("hodge cancel");
    let p0_expected = 1.0 / (1.0 + (-1.0_f64).exp());
    let p2_expected = 1.0 - p0_expected;
    assert!(
        (res_r4.posterior_model_probs[0] - p0_expected).abs() < 1e-6
            && res_r4.posterior_model_probs[1] < 1e-12
            && (res_r4.posterior_model_probs[2] - p2_expected).abs() < 1e-6,
        "expected ~[{p0_expected:.6}, 0.0, {p2_expected:.6}], got {:?}",
        res_r4.posterior_model_probs
    );
}
