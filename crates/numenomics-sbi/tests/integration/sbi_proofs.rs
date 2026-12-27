//! Comprehensive deterministic numerical proof tests for `numenomics-sbi`.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

use core::f64::consts::PI;

use numenomics_core::oracle::EvalOutcome;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_sbi::adapter::{
    DefensiveMixtureAdapter, ExternalProposalAdapter, ProposalContext, ProposalScope,
    SbiAmortizedResult, SbiEvidenceTier, StudentTDefensiveProposal, should_stop_training,
    should_train_amortizer,
};
use numenomics_sbi::calibration::{
    CalibrationReport, Lc2stConfig, Lc2stTest, SplitConformalCalibrator,
};
use numenomics_sbi::cap::{
    CapBlockExample, CapBlockProposal, CapConfig, CapHeadKind, DeepSetEncoder, RqsCouplingHead,
    StudentTMixtureHead, block_csir_step, square_root_allocation_k,
};
use numenomics_sbi::tailflow::{
    BaseDistribution, DivergenceMethod, MultiFidelityConfig, OdeIntegrator, TailFlowConfig,
    TailFlowSbi, compute_coupled_gradient, optimal_neyman_allocation,
};

fn log_normal_pdf(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    -0.5 * (2.0 * PI).ln() - sd.ln() - 0.5 * z * z
}

fn log_mvn_iso_pdf(x: &[f64], mean: &[f64], sd: f64) -> f64 {
    x.iter()
        .zip(mean.iter())
        .map(|(&xi, &mi)| log_normal_pdf(xi, mi, sd))
        .sum()
}

// ============================================================================
// 1. Adapter, Typestate, & Amortization Budget Laws
// ============================================================================

#[test]
fn test_adapter_defensive_mixture_and_budget_laws() {
    let primary =
        StudentTDefensiveProposal::new(vec![0.5, -0.5], vec![0.8, 1.2], 8.0, ProposalScope::Global)
            .expect("valid primary");
    let defensive = StudentTDefensiveProposal::isotropic(2, 2.5, 4.0, ProposalScope::Global)
        .expect("valid defensive");
    let mix = DefensiveMixtureAdapter::new(primary, defensive, 0.15).expect("valid mixture");

    let mut rng = Substream::new(101, PhaseDomain::Production, 0, 0);
    let ctx = ProposalContext::global(&[]);
    let n = 4000;
    let draws = mix.sample(n, ctx, &mut rng).expect("sample");
    let mut ratios = Vec::with_capacity(n);
    for th in &draws {
        let lp_ref = log_mvn_iso_pdf(th, &[0.2, -0.3], 0.9);
        let lp_q = mix.log_prob(th, ctx).expect("log_prob");
        ratios.push((lp_ref - lp_q).exp());
    }
    let mean = ratios.iter().sum::<f64>() / (n as f64);
    let var = ratios.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    assert!(
        (mean - 1.0).abs() <= 2.5 * se,
        "defensive mixture normalization parity failed: mean={mean:.4}, se={se:.4}"
    );

    // Typestate SbiAmortizedResult enforces can_report_evidence == false
    let report = CalibrationReport {
        lc2st_stat: 0.001,
        lc2st_p_value: 0.42,
        lc2st_alpha: 0.05,
        lc2st_passed: true,
        conformal_threshold: 2.1,
        conformal_alpha: 0.1,
        n_calibration: 200,
        proper_log_score: Some(-1.2),
        sharpness_volume: Some(0.18),
    };
    let res = SbiAmortizedResult::new(
        vec![vec![0.1, 0.2], vec![0.3, 0.4]],
        SbiEvidenceTier::T4LocalCalibrated,
        0.001,
        0.42,
        2.1,
        0.1,
        0.02,
        report,
        vec!["test".to_owned()],
    )
    .expect("valid result");
    assert!(!res.can_report_evidence());
    let json = serde_json::to_string(&res).expect("serialize SbiAmortizedResult");
    assert!(!json.contains("can_report_evidence"));
    let roundtrip: SbiAmortizedResult =
        serde_json::from_str(&json).expect("deserialize SbiAmortizedResult");
    assert!(!roundtrip.can_report_evidence());

    // Zero-magic-number break-even amortization rule
    let dec_no = should_train_amortizer(100.0, 10.0, 2.0, 10.0);
    assert!(!dec_no.should_train);
    assert!((dec_no.break_even_reuse - 12.5).abs() < 1e-12);

    let dec_yes = should_train_amortizer(100.0, 10.0, 2.0, 20.0);
    assert!(dec_yes.should_train);
    assert!((dec_yes.predicted_savings - 60.0).abs() < 1e-12);

    // Marginal training stopping rule
    assert!(!should_stop_training(0.05, 1.0, 100.0, 0.5)); // 2.5 > 1.0 -> keep training
    assert!(should_stop_training(0.01, 1.0, 100.0, 0.5)); // 0.5 <= 1.0 -> stop
}

// ============================================================================
// 2. CAP Exact Density Normalization, Sampling==Density Parity, & Permutation Invariance
// ============================================================================

#[test]
fn test_cap_student_t_and_rqs_normalization_parity() {
    let mut rng = Substream::new(202, PhaseDomain::Pilot, 0, 0);
    let summary = vec![0.4, -0.7, 0.2, 0.9, -0.1, 0.3];

    // 2a. StudentTMixtureHead (2D, 3 components, df=6)
    let st_head =
        StudentTMixtureHead::new(summary.len(), 2, 3, 6.0, 16, &mut rng).expect("st head");
    let n = 4000;
    let mut ratios = Vec::with_capacity(n);
    for _ in 0..n {
        let th = st_head.sample_one(&summary, &mut rng);
        let lp_q = st_head.log_prob(&th, &summary);
        let lp_ref = log_mvn_iso_pdf(&th, &[0.0, 0.0], 0.8);
        ratios.push((lp_ref - lp_q).exp());
    }
    let mean = ratios.iter().sum::<f64>() / (n as f64);
    let var = ratios.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / ((n - 1) as f64);
    let se = (var / (n as f64)).sqrt();
    assert!(
        (mean - 1.0).abs() <= 2.5 * se,
        "StudentTMixtureHead sampling==density parity failed: mean={mean:.4}, se={se:.4}"
    );

    // 2b. RqsCouplingHead (2D, 2 layers, 8 bins, Student-t base df=6)
    let rqs_head = RqsCouplingHead::new(summary.len(), 2, 2, 8, 5.0, Some(6.0), 16, &mut rng)
        .expect("rqs head");
    let mut ratios_rqs = Vec::with_capacity(n);
    for _ in 0..n {
        let th = rqs_head.sample_one(&summary, &mut rng);
        let lp_q = rqs_head.log_prob(&th, &summary);
        let lp_ref = log_mvn_iso_pdf(&th, &[0.0, 0.0], 0.9);
        ratios_rqs.push((lp_ref - lp_q).exp());
    }
    let mean_r = ratios_rqs.iter().sum::<f64>() / (n as f64);
    let var_r = ratios_rqs
        .iter()
        .map(|r| (r - mean_r) * (r - mean_r))
        .sum::<f64>()
        / ((n - 1) as f64);
    let se_r = (var_r / (n as f64)).sqrt();
    assert!(
        (mean_r - 1.0).abs() <= 2.5 * se_r,
        "RqsCouplingHead sampling==density parity failed: mean={mean_r:.4}, se={se_r:.4}"
    );

    // 2c. DeepSetEncoder exact permutation invariance for variable M
    let enc = DeepSetEncoder::new(2, 1, 12, 8, &mut rng).expect("encoder");
    let items_a = vec![
        vec![1.0, -0.5],
        vec![0.3, 2.1],
        vec![-1.2, 0.4],
        vec![0.7, 0.8],
    ];
    let items_b = vec![
        vec![-1.2, 0.4],
        vec![0.7, 0.8],
        vec![1.0, -0.5],
        vec![0.3, 2.1],
    ];
    let s_a = enc.encode(&items_a, &[0.25]).expect("encode a");
    let s_b = enc.encode(&items_b, &[0.25]).expect("encode b");
    for (va, vb) in s_a.iter().zip(s_b.iter()) {
        assert!(
            (va - vb).abs() < 1e-12,
            "DeepSetEncoder not permutation-invariant: {va} vs {vb}"
        );
    }
}

// ============================================================================
// 3. CAP End-to-End: Nonlinear Block CSIR, Prior Shift, Unbiased Z, Self-Distillation, & K_i*
// ============================================================================

#[test]
#[allow(clippy::too_many_lines)]
fn test_cap_end_to_end_block_csir_prior_shift_and_self_distillation() {
    // Verify Square-Root Allocation Law K_i* = 1 + ceil(sqrt(2 * (1 + chi2) * C_i))
    assert_eq!(square_root_allocation_k(0.0, 2.0), 3); // 1 + ceil(sqrt(4)) = 3
    assert_eq!(square_root_allocation_k(3.0, 4.0), 7); // 1 + ceil(sqrt(32)) = 1 + 6 = 7
    assert!(square_root_allocation_k(5.0, 4.0) > square_root_allocation_k(0.5, 4.0));

    // Synthetic 2D nonlinear hierarchical block model:
    //   theta = (theta_1, theta_2) ~ N(0, 1^2 I_2)
    //   y_m | theta ~ N(theta_1 + 0.3 * theta_2^2, sigma_y^2), sigma_y = 0.6, M in {4, 6, 8}
    let sigma_y = 0.6;
    let mut rng = Substream::new(303, PhaseDomain::Pilot, 0, 0);
    let n_blocks = 120;
    let mut all_items: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_blocks);
    let mut all_thetas: Vec<Vec<f64>> = Vec::with_capacity(n_blocks);
    let mut all_lps: Vec<f64> = Vec::with_capacity(n_blocks);

    let eval_nonlinear_log_joint =
        |theta: &[f64], items: &[Vec<f64>], prior_mean: &[f64], prior_sd: f64| -> f64 {
            let lp_prior = log_mvn_iso_pdf(theta, prior_mean, prior_sd);
            let mu_y = theta[0] + 0.3 * theta[1] * theta[1];
            let lp_lik: f64 = items
                .iter()
                .map(|y| log_normal_pdf(y[0], mu_y, sigma_y))
                .sum();
            lp_prior + lp_lik
        };

    for b in 0..n_blocks {
        let th = vec![rng.normal_f64(), rng.normal_f64()];
        let m = 4 + 2 * (b % 3); // variable trial count M = 4, 6, 8
        let mu_y = th[0] + 0.3 * th[1] * th[1];
        let mut items = Vec::with_capacity(m);
        for _ in 0..m {
            items.push(vec![mu_y + sigma_y * rng.normal_f64()]);
        }
        let lp = eval_nonlinear_log_joint(&th, &items, &[0.0, 0.0], 1.0);
        all_items.push(items);
        all_thetas.push(th);
        all_lps.push(lp);
    }

    let examples: Vec<CapBlockExample<'_>> = (0..n_blocks)
        .map(|i| CapBlockExample {
            items: &all_items[i],
            hyperparams: &[],
            theta: &all_thetas[i],
            target_log_prob: Some(all_lps[i]),
        })
        .collect();

    let cfg = CapConfig {
        item_dim: 1,
        hyper_dim: 0,
        param_dim: 2,
        elem_hidden: 16,
        summary_dim: 12,
        head_hidden: 16,
        head_kind: CapHeadKind::StudentTMixture {
            n_components: 2,
            df: 6.0,
        },
        defensive_lambda: 0.15,
        defensive_scale: 2.5,
        defensive_df: 5.0,
        nll_epochs: 25,
        chi2_epochs: 10,
        batch_size: 24,
        learning_rate: 8e-3,
        weight_decay: 1e-4,
        seed: 303,
    };

    let mut cap = CapBlockProposal::new(cfg, 0).expect("cap init");
    let train_sum = cap.fit(&examples).expect("cap fit");
    assert!(
        train_sum.final_nll < train_sum.initial_nll,
        "CAP training did not reduce NLL: {} -> {}",
        train_sum.initial_nll,
        train_sum.final_nll
    );

    // Evaluate on a SHIFTED prior (prior shift + misspecification):
    // True prior at test time is N([1.2, -0.8], 0.9^2 I_2) instead of training N(0, I_2)!
    let test_items = vec![vec![1.5], vec![1.2], vec![1.7], vec![1.3], vec![1.6]];
    let shifted_prior_mean = [1.2, -0.8];
    let shifted_prior_sd = 0.9;

    // Exact ground-truth moments & normalizing constant Z via 2D midpoint quadrature on [-5, 6]^2
    let n_grid = 120_usize;
    let lo = -4.5_f64;
    let hi = 5.5_f64;
    let step = (hi - lo) / (n_grid as f64);
    let mut z_true = 0.0;
    let mut m1_true = [0.0_f64; 2];
    for ix in 0..n_grid {
        let t0 = lo + (ix as f64 + 0.5) * step;
        for iy in 0..n_grid {
            let t1 = lo + (iy as f64 + 0.5) * step;
            let w = eval_nonlinear_log_joint(
                &[t0, t1],
                &test_items,
                &shifted_prior_mean,
                shifted_prior_sd,
            )
            .exp()
                * step
                * step;
            z_true += w;
            m1_true[0] += w * t0;
            m1_true[1] += w * t1;
        }
    }
    m1_true[0] /= z_true;
    m1_true[1] /= z_true;

    // Run Block CSIR chain under the shifted prior
    let flat_items: Vec<f64> = test_items.iter().flat_map(|v| v.iter().copied()).collect();
    let ctx = ProposalContext::block(0, &flat_items, &[]);
    let mut csir_rng = Substream::new(304, PhaseDomain::Production, 0, 0);
    let mut state = vec![1.0, -0.5];
    let n_steps = 250;
    let k_cand = square_root_allocation_k(2.0, 8.0); // equation-derived K*
    let mut z_hat_sum = 0.0;
    let mut rb_mean_acc = [0.0_f64; 2];
    let mut chi2_before_sum = 0.0;
    let mut exact_draws: Vec<Vec<f64>> = Vec::with_capacity(n_steps);

    let mut cached_lp: Option<f64> = None;
    for step_idx in 0..n_steps {
        let res = block_csir_step(
            &state,
            cached_lp,
            k_cand,
            &cap,
            ctx,
            |th| {
                Ok(EvalOutcome::Finite(eval_nonlinear_log_joint(
                    th,
                    &test_items,
                    &shifted_prior_mean,
                    shifted_prior_sd,
                )))
            },
            &mut csir_rng,
        )
        .expect("block csir");
        state = res.next_state;
        cached_lp = res.next_log_target;
        z_hat_sum += res.log_evidence_est.exp();
        chi2_before_sum += res.chi2_hat;
        if step_idx >= 30 {
            rb_mean_acc[0] += res.rb_mean[0];
            rb_mean_acc[1] += res.rb_mean[1];
            exact_draws.push(state.clone());
        }
    }
    let post_steps = (n_steps - 30) as f64;
    let est_mean = [rb_mean_acc[0] / post_steps, rb_mean_acc[1] / post_steps];
    let z_hat_mean = z_hat_sum / (n_steps as f64);
    let chi2_before = chi2_before_sum / (n_steps as f64);

    // Verify exact posterior mean recovery under prior shift!
    assert!(
        (est_mean[0] - m1_true[0]).abs() < 0.08 && (est_mean[1] - m1_true[1]).abs() < 0.08,
        "Block CSIR failed to recover shifted posterior mean: est={est_mean:?}, true={m1_true:?}"
    );
    // Verify unbiased block evidence Z_hat!
    let rel_z_err = (z_hat_mean - z_true).abs() / z_true;
    assert!(
        rel_z_err < 0.12,
        "Block CSIR unbiased Z_hat drifted: z_hat={z_hat_mean:.6e}, z_true={z_true:.6e}, rel_err={rel_z_err:.3}"
    );

    // Online Self-Distillation: distill exact CSIR draws from the shifted target into CAP
    // and verify chi^2 strictly decreases!
    let distill_lps: Vec<f64> = exact_draws
        .iter()
        .map(|th| eval_nonlinear_log_joint(th, &test_items, &shifted_prior_mean, shifted_prior_sd))
        .collect();
    let distill_examples: Vec<CapBlockExample<'_>> = exact_draws
        .iter()
        .zip(distill_lps.iter())
        .map(|(th, &lp)| CapBlockExample {
            items: &test_items,
            hyperparams: &[],
            theta: th,
            target_log_prob: Some(lp),
        })
        .collect();
    let _ = cap
        .distill_exact_draws(&distill_examples, 25, 8e-3, 305)
        .expect("self-distill");

    let mut chi2_after_sum = 0.0;
    for _ in 0..100 {
        let res = block_csir_step(
            &state,
            cached_lp,
            k_cand,
            &cap,
            ctx,
            |th| {
                Ok(EvalOutcome::Finite(eval_nonlinear_log_joint(
                    th,
                    &test_items,
                    &shifted_prior_mean,
                    shifted_prior_sd,
                )))
            },
            &mut csir_rng,
        )
        .expect("block csir after distill");
        state = res.next_state;
        cached_lp = res.next_log_target;
        chi2_after_sum += res.chi2_hat;
    }
    let chi2_after = chi2_after_sum / 100.0;
    assert!(
        chi2_after < chi2_before,
        "self-distillation did not reduce chi^2: before={chi2_before:.3}, after={chi2_after:.3}"
    );
}

// ============================================================================
// 4. TailFlow-SBI: Heavy-Tailed Base, Multi-Fidelity Control Variates, Prior Shift, & OOD
// ============================================================================

#[test]
fn test_tailflow_heavy_tail_base_vs_gaussian_collapse() {
    // Heavy-tailed 1D simulator: theta ~ t_5(0, 1), y | theta ~ N(theta, 0.4^2)
    let mut rng = Substream::new(404, PhaseDomain::Pilot, 0, 0);
    let n = 220;
    let mut ys = Vec::with_capacity(n);
    let mut thetas = Vec::with_capacity(n);
    for _ in 0..n {
        // Draw heavy-tailed theta via normal / sqrt(chi2/df)
        let z = rng.normal_f64();
        let mut s_sq = 0.0;
        for _ in 0..5 {
            let g = rng.normal_f64();
            s_sq += g * g;
        }
        let th = z / (s_sq / 5.0).sqrt();
        let y = th + 0.4 * rng.normal_f64();
        ys.push(vec![y]);
        thetas.push(vec![th]);
    }

    let base_cfg = |base_dist| TailFlowConfig {
        data_dim: 1,
        param_dim: 1,
        summary_dim: 8,
        hidden_dim: 16,
        base_dist,
        integrator: OdeIntegrator::Rk4,
        n_ode_steps: 12,
        divergence: DivergenceMethod::Exact,
        epochs: 35,
        batch_size: 32,
        learning_rate: 5e-3,
        weight_decay: 1e-4,
        ratio_loss_weight: 0.3,
        score_loss_weight: 0.0,
        max_ref_summaries: 64,
        seed: 404,
    };

    let mut tf_student =
        TailFlowSbi::new(base_cfg(BaseDistribution::StudentT { df: 5.0 })).expect("student tf");
    let mut tf_gauss = TailFlowSbi::new(base_cfg(BaseDistribution::Gaussian)).expect("gauss tf");
    let _ = tf_student.fit(&ys, &thetas, None).expect("fit student");
    let _ = tf_gauss.fit(&ys, &thetas, None).expect("fit gauss");

    // Evaluate extreme tail point: y_obs = 0.0, extreme theta = 8.0 (far tail!)
    // Student-t base maintains polynomial tail density (finite, much higher log-density),
    // while Gaussian base suffers exponential tail collapse!
    let ctx = ProposalContext {
        data: &[0.0],
        block_id: None,
        hyperparams: &[],
    };
    // S20: Exact ExternalProposalAdapter::log_prob is withheld (returns None),
    // while explicit approx_log_prob remains available for T4/T5 diagnostics.
    assert!(tf_student.log_prob(&[8.0], ctx).is_none());
    assert!(tf_gauss.log_prob(&[8.0], ctx).is_none());

    let lp_tail_student = tf_student
        .approx_log_prob(&[8.0], ctx)
        .expect("student tail lp");
    let lp_tail_gauss = tf_gauss
        .approx_log_prob(&[8.0], ctx)
        .expect("gauss tail lp");
    assert!(
        lp_tail_student.is_finite() && lp_tail_student > lp_tail_gauss + 5.0,
        "Student-t base did not preserve polynomial tail over Gaussian collapse: student={lp_tail_student:.2}, gauss={lp_tail_gauss:.2}"
    );
}

#[test]
fn test_tailflow_multifidelity_coupled_control_variate_and_neyman() {
    // Verify Neyman optimal allocation: n_m propto mass_m * sd_m / sqrt(cost_m)
    let alloc =
        optimal_neyman_allocation(&[1.0, 1.0], &[2.0, 0.5], &[1.0, 16.0], 200.0).expect("neyman");
    // Ratio n_0 / n_1 = (2.0 / 1.0) / (0.5 / 4.0) = 2.0 / 0.125 = 16.0
    let ratio = alloc.continuous_counts[0] / alloc.continuous_counts[1];
    assert!(
        (ratio - 16.0).abs() < 1e-10,
        "Neyman allocation ratio mismatch: {ratio}"
    );

    // Verify coupled control-variate gradient lowers variance vs high-fidelity-only at equal cost
    // Model: g_H = signal + eps_shared + 0.15 * eps_h, g_L = 0.95 * (signal + eps_shared) + 0.15 * eps_l
    let mut rng = Substream::new(505, PhaseDomain::Pilot, 0, 0);
    let dim = 8;
    let n_low_only = 200;
    let n_coupled = 25;
    let mut g_low_only = Vec::with_capacity(n_low_only);
    for _ in 0..n_low_only {
        let mut g = Vec::with_capacity(dim);
        for j in 0..dim {
            let shared = rng.normal_f64();
            g.push(0.95 * (0.2 * (j as f64) + shared) + 0.15 * rng.normal_f64());
        }
        g_low_only.push(g);
    }
    let mut g_ch = Vec::with_capacity(n_coupled);
    let mut g_cl = Vec::with_capacity(n_coupled);
    for _ in 0..n_coupled {
        let mut gh = Vec::with_capacity(dim);
        let mut gl = Vec::with_capacity(dim);
        for j in 0..dim {
            let shared = rng.normal_f64();
            let sig = 0.2 * (j as f64);
            gh.push(sig + shared + 0.15 * rng.normal_f64());
            gl.push(0.95 * (sig + shared) + 0.15 * rng.normal_f64());
        }
        g_ch.push(gh);
        g_cl.push(gl);
    }
    let est = compute_coupled_gradient(&g_low_only, &g_ch, &g_cl).expect("coupled grad");
    assert!(
        est.coupling_correlation > 0.9,
        "expected strong high/low coupling correlation, got {}",
        est.coupling_correlation
    );
    assert!(
        est.mf_variance_trace < 0.25 * est.high_only_variance_trace,
        "coupled control variate did not strongly reduce variance: mf={:.4}, high_only={:.4}",
        est.mf_variance_trace,
        est.high_only_variance_trace
    );

    // End-to-end fit_multifidelity smoke + loss decrease
    let mut ys_l = Vec::new();
    let mut th_l = Vec::new();
    for _ in 0..64 {
        let th = rng.normal_f64();
        ys_l.push(vec![0.95 * th + 0.4 * rng.normal_f64()]);
        th_l.push(vec![th]);
    }
    let mut ys_ch = Vec::new();
    let mut ys_cl = Vec::new();
    let mut th_c = Vec::new();
    for _ in 0..32 {
        let th = rng.normal_f64();
        let eps = rng.normal_f64();
        ys_ch.push(vec![th + 0.4 * eps]);
        ys_cl.push(vec![0.95 * th + 0.4 * eps]);
        th_c.push(vec![th]);
    }
    let cfg = TailFlowConfig {
        data_dim: 1,
        param_dim: 1,
        summary_dim: 6,
        hidden_dim: 12,
        n_ode_steps: 8,
        epochs: 15,
        ..TailFlowConfig::default()
    };
    let mut tf = TailFlowSbi::new(cfg).expect("tf init");
    let mf_sum = tf
        .fit_multifidelity(
            &ys_l,
            &th_l,
            &ys_ch,
            &ys_cl,
            &th_c,
            &MultiFidelityConfig {
                epochs: 20,
                low_batch_size: 16,
                coupled_batch_size: 8,
                learning_rate: 5e-3,
                weight_decay: 1e-4,
            },
        )
        .expect("mf fit");
    assert!(mf_sum.final_flow_loss < mf_sum.initial_flow_loss);
}

#[test]
fn test_tailflow_zero_retrain_prior_shift_and_ood_refinement() {
    // 1D conjugate Gaussian simulator:
    //   Training prior: theta ~ N(0, 1.5^2)
    //   Likelihood:     y | theta ~ N(theta, 0.5^2)
    let prior_sd_train = 1.5;
    let lik_sd = 0.5;
    let mut rng = Substream::new(606, PhaseDomain::Pilot, 0, 0);
    let n = 350;
    let mut ys = Vec::with_capacity(n);
    let mut thetas = Vec::with_capacity(n);
    for _ in 0..n {
        let th = prior_sd_train * rng.normal_f64();
        let y = th + lik_sd * rng.normal_f64();
        ys.push(vec![y]);
        thetas.push(vec![th]);
    }

    let cfg = TailFlowConfig {
        data_dim: 1,
        param_dim: 1,
        summary_dim: 8,
        hidden_dim: 20,
        base_dist: BaseDistribution::StudentT { df: 6.0 },
        integrator: OdeIntegrator::Rk4,
        n_ode_steps: 12,
        divergence: DivergenceMethod::Exact,
        epochs: 55,
        batch_size: 32,
        learning_rate: 5e-3,
        weight_decay: 1e-4,
        ratio_loss_weight: 0.8,
        score_loss_weight: 0.0,
        max_ref_summaries: 100,
        seed: 606,
    };
    let mut tf = TailFlowSbi::new(cfg).expect("tf init");
    let _ = tf.fit(&ys, &thetas, None).expect("tf fit");

    // Zero-retrain prior shift at y_obs = 0.4:
    // New prior: N(mu_new = 1.8, sd_new = 0.6)
    let y_obs = [0.4];
    let mu_new = 1.8;
    let sd_new = 0.6;
    let prec_lik = 1.0 / (lik_sd * lik_sd);
    let prec_new = 1.0 / (sd_new * sd_new);
    let exact_shifted_mean = (prec_lik * y_obs[0] + prec_new * mu_new) / (prec_lik + prec_new);
    let prec_train = 1.0 / (prior_sd_train * prior_sd_train);
    let exact_unshifted_mean = (prec_lik * y_obs[0]) / (prec_lik + prec_train);

    let mut prod_rng = Substream::new(607, PhaseDomain::Production, 0, 0);
    let shifted = tf
        .sample_with_prior_shift(
            &y_obs,
            300,
            1.0,
            |th| log_normal_pdf(th[0], mu_new, sd_new),
            &mut prod_rng,
        )
        .expect("prior shift");

    // Verify shifted posterior mean moves strongly away from unshifted mean and tracks exact shifted mean!
    let err_shifted = (shifted.weighted_mean[0] - exact_shifted_mean).abs();
    let err_unshifted = (shifted.weighted_mean[0] - exact_unshifted_mean).abs();
    assert!(
        err_shifted < 0.25 && err_shifted < err_unshifted,
        "zero-retrain prior shift failed to track shifted posterior: est={:.3}, exact_shifted={:.3}, unshifted={:.3}",
        shifted.weighted_mean[0],
        exact_shifted_mean,
        exact_unshifted_mean
    );

    // Online OOD detection: y_ood = [12.0] far outside training cloud vs y_id = [0.4]
    let ood_id = tf
        .detect_ood(
            &y_obs,
            32,
            |th| log_normal_pdf(th[0], 0.0, prior_sd_train),
            2.0,
            1.5,
            &mut prod_rng,
        )
        .expect("ood id");
    let ood_far = tf
        .detect_ood(
            &[12.0],
            32,
            |th| log_normal_pdf(th[0], 0.0, prior_sd_train),
            2.0,
            1.5,
            &mut prod_rng,
        )
        .expect("ood far");
    assert!(
        ood_far.summary_energy_distance > ood_id.summary_energy_distance * 2.0 && ood_far.is_ood,
        "OOD detector failed to separate far OOD from in-distribution: id={ood_id:?}, far={ood_far:?}"
    );

    // Local active sequential refinement (TSNPE)
    let refine_sum = tf
        .refine_local_tsnpe(
            &y_obs,
            40,
            0.7,
            10,
            2e-3,
            |th, r| Ok(vec![th[0] + lik_sd * r.normal_f64()]),
            &mut prod_rng,
        )
        .expect("tsnpe refine");
    assert!(refine_sum.final_flow_loss.is_finite());
}

// ============================================================================
// 5. Split-Conformal Coverage & LC2ST Calibration Tests
// ============================================================================

#[test]
fn test_split_conformal_500_exchangeable_coverage_and_edge_cases() {
    // Edge case: ceil((n + 1) * (1 - alpha)) > n => threshold == +inf
    let tiny = SplitConformalCalibrator::from_scores(&[0.5, 1.2, 2.0], 0.05).expect("tiny");
    assert!(tiny.threshold().is_infinite() && tiny.threshold().is_sign_positive());
    assert_eq!(tiny.order_rank(), 4);

    // 500 exchangeable held-out calibration datasets & 500 exchangeable test datasets
    let mut rng = Substream::new(707, PhaseDomain::Production, 0, 0);
    let alpha = 0.10;
    let n_cal = 500;
    let n_test = 500;

    // Exact conjugate Gaussian posterior q(theta | y) = N(0.8 * y, 0.4^2)
    let mut cal_lps = Vec::with_capacity(n_cal);
    for _ in 0..n_cal {
        let th = rng.normal_f64();
        let y = th + 0.5 * rng.normal_f64();
        let lp = log_normal_pdf(th, 0.8 * y, 0.447_213_6);
        cal_lps.push(lp);
    }
    let cal = SplitConformalCalibrator::from_log_densities(&cal_lps, alpha).expect("calibrator");
    assert!(cal.proper_log_score().is_some());

    let mut test_scores = Vec::with_capacity(n_test);
    for _ in 0..n_test {
        let th = rng.normal_f64();
        let y = th + 0.5 * rng.normal_f64();
        let lp = log_normal_pdf(th, 0.8 * y, 0.447_213_6);
        test_scores.push(-lp);
    }
    let cov = cal.empirical_coverage(&test_scores);
    // Finite-sample Beta(n+1-l, l) standard deviation at n=500, alpha=0.10 is ~0.019;
    // 3-sigma lower bound is ~0.84, nominal is 0.90.
    assert!(
        (0.85..=0.96).contains(&cov),
        "Split-Conformal empirical coverage out of finite-sample Beta bounds: cov={cov:.4}"
    );

    // Mahalanobis score sanity check
    let m_dist = SplitConformalCalibrator::mahalanobis_score(
        &[2.0, 0.0],
        &[0.0, 0.0],
        &[4.0, 0.0, 0.0, 1.0],
    )
    .expect("mahalanobis");
    assert!((m_dist - 1.0).abs() < 1e-12);
}

#[test]
fn test_lc2st_catches_miscalibrated_and_passes_calibrated() {
    let mut rng = Substream::new(808, PhaseDomain::Production, 0, 0);
    let n = 220;
    let y_obs = vec![0.5];
    let mut ys = Vec::with_capacity(n);
    let mut th_true = Vec::with_capacity(n);
    let mut th_cal = Vec::with_capacity(n);
    let mut th_miscal = Vec::with_capacity(n);

    // True posterior: theta | y ~ N(0.8 * y, 0.45^2)
    let post_sd = 0.45;
    for _ in 0..n {
        let y = rng.normal_f64();
        let mu = 0.8 * y;
        ys.push(vec![y]);
        th_true.push(vec![mu + post_sd * rng.normal_f64()]);
        // Well-calibrated posterior draw from exact posterior
        th_cal.push(vec![mu + post_sd * rng.normal_f64()]);
        // Miscalibrated posterior: biased mean (+0.55) and under-dispersed scale (0.25)
        th_miscal.push(vec![mu + 0.55 + 0.25 * rng.normal_f64()]);
    }

    let cfg = Lc2stConfig {
        n_rff: 16,
        rff_bandwidth: 1.0,
        l2_reg: 1e-2,
        max_newton_iters: 10,
        n_permutations: 60,
        alpha: 0.05,
        seed: 808,
    };

    let test_cal = Lc2stTest::fit(&ys, &th_true, &th_cal, cfg.clone()).expect("fit cal");
    let test_miscal = Lc2stTest::fit(&ys, &th_true, &th_miscal, cfg).expect("fit miscal");

    let mu_obs = 0.8 * y_obs[0];
    let draws_cal: Vec<Vec<f64>> = (0..120)
        .map(|_| vec![mu_obs + post_sd * rng.normal_f64()])
        .collect();
    let draws_miscal: Vec<Vec<f64>> = (0..120)
        .map(|_| vec![mu_obs + 0.55 + 0.25 * rng.normal_f64()])
        .collect();

    let res_cal = test_cal
        .evaluate_local(&y_obs, &draws_cal)
        .expect("eval cal");
    let res_miscal = test_miscal
        .evaluate_local(&y_obs, &draws_miscal)
        .expect("eval miscal");

    assert!(
        res_cal.passed && res_cal.p_value >= 0.05,
        "LC2ST falsely rejected a calibrated posterior: {res_cal:?}"
    );
    assert!(
        !res_miscal.passed
            && res_miscal.p_value < 0.05
            && res_miscal.statistic > res_cal.statistic * 5.0,
        "LC2ST failed to catch a miscalibrated posterior: cal={res_cal:?}, miscal={res_miscal:?}"
    );
}

// ============================================================================
// 8. Formalization Upgrades: F-1 (Discrete CSIR + Incumbent Cache) & F-4 (Strict lambda + Prior)
// ============================================================================

#[test]
fn test_f1_sqrt_alloc_integer_step_and_incumbent_caching() {
    use numenomics_sbi::sqrt_alloc_integer_step;

    // F-1: Lean `sqrt_alloc_integer_step` says m -> m+1 helps iff ab > m*(m+1).
    // For ab = 1.2 (chi2 = 0.0, c_ratio = 0.6, cached): sqrt(1.2) = 1.095 -> ceil gives m=2,
    // but exact discrete optimum is m=1 (K=2) because 1.2 <= 1*2 = 2.
    assert_eq!(sqrt_alloc_integer_step(0.0, 0.6, true), 2);
    // For (C=0.2, chi2=0.2): cached ab = 2 * 1.2 * 0.2 = 0.48 -> m=1 (K=2);
    // uncached ab = 2 * 1.2 * 1.2 = 2.88 > 1*2 = 2 -> m=2 (K=3).
    assert_eq!(sqrt_alloc_integer_step(0.2, 0.2, true), 2);
    assert_eq!(sqrt_alloc_integer_step(0.2, 0.2, false), 3);

    // Verify exact discrete optimality against brute-force search over m in 1..=200.
    for &(chi2, c_ratio, cached) in &[
        (0.0, 0.6, true),
        (0.2, 0.2, false),
        (0.5, 1.0, true),
        (1.0, 0.5, false),
        (2.0, 2.0, true),
        (4.0, 10.0, false),
    ] {
        let a = if cached { c_ratio } else { c_ratio + 1.0 };
        let b = 2.0 * (1.0 + chi2);
        let obj = |m: usize| (a + m as f64) * (1.0 + b / m as f64);
        let k_opt = sqrt_alloc_integer_step(chi2, c_ratio, cached);
        let m_opt = k_opt - 1;
        for m in 1..=200 {
            assert!(
                obj(m_opt) <= obj(m) + 1e-12,
                "sqrt_alloc_integer_step({chi2}, {c_ratio}, {cached}) = {k_opt} suboptimal vs m={m}"
            );
        }
    }

    // Incumbent caching: bit-identical transitions with strictly K-1 target evaluations per step.
    let prop =
        StudentTDefensiveProposal::isotropic(2, 1.5, 5.0, ProposalScope::Global).expect("prop");
    let ctx = ProposalContext::global(&[]);
    let log_t = |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]);

    let mut rng_uncached = Substream::new(901, PhaseDomain::Production, 0, 0);
    let mut rng_cached = Substream::new(901, PhaseDomain::Production, 0, 0);
    let mut s_uncached = vec![0.3, -0.4];
    let mut s_cached = vec![0.3, -0.4];
    let mut cached_lp = Some(log_t(&s_cached));
    let mut evals_uncached = 0usize;
    let mut evals_cached = 0usize;
    let k = 4usize;

    for _ in 0..20 {
        let r_u = block_csir_step(
            &s_uncached,
            None,
            k,
            &prop,
            ctx,
            |x| {
                evals_uncached += 1;
                Ok(EvalOutcome::Finite(log_t(x)))
            },
            &mut rng_uncached,
        )
        .expect("uncached csir");
        let r_c = block_csir_step(
            &s_cached,
            cached_lp,
            k,
            &prop,
            ctx,
            |x| {
                evals_cached += 1;
                Ok(EvalOutcome::Finite(log_t(x)))
            },
            &mut rng_cached,
        )
        .expect("cached csir");

        assert_eq!(r_u.next_state, r_c.next_state);
        assert_eq!(r_u.rb_mean, r_c.rb_mean);
        assert_eq!(
            r_u.log_evidence_est.to_bits(),
            r_c.log_evidence_est.to_bits()
        );
        s_uncached = r_u.next_state;
        s_cached = r_c.next_state;
        cached_lp = r_c.next_log_target;
    }
    assert_eq!(evals_uncached, 20 * k);
    assert_eq!(evals_cached, 20 * (k - 1));
}

#[test]
fn test_f4_strict_defensive_lambda_and_prior_defensive() {
    use numenomics_sbi::{PriorDefensiveProposal, PriorMarginal};

    // F-4A: defensive_lambda <= 0.0 or >= 1.0 MUST be rejected.
    for &bad_lam in &[0.0, -0.05, 1.0, 1.5, f64::NAN, f64::INFINITY] {
        let cfg = CapConfig {
            defensive_lambda: bad_lam,
            ..CapConfig::default()
        };
        assert!(
            CapBlockProposal::new(cfg, 0).is_err(),
            "CapBlockProposal::new should reject defensive_lambda = {bad_lam}"
        );
    }

    // F-4B: PriorDefensiveProposal on constrained support [0, 1] x (0, inf) yields
    // zero out-of-support defensive draws and obeys Lean's `cap_weight_bounded_likelihood`
    // w(theta) <= L_max / lambda!
    let prior = PriorDefensiveProposal::new(
        vec![
            PriorMarginal::Uniform { lo: 0.0, hi: 1.0 },
            PriorMarginal::HalfNormal { scale: 1.0 },
        ],
        ProposalScope::Block {
            block_id: 0,
            dim: 2,
        },
    )
    .expect("prior");

    let mut rng = Substream::new(902, PhaseDomain::Production, 0, 0);
    let prior_draws = prior
        .sample(500, ProposalContext::block(0, &[], &[]), &mut rng)
        .expect("prior sample");
    for d in &prior_draws {
        assert!(
            (0.0..=1.0).contains(&d[0]),
            "Uniform draw out of support: {}",
            d[0]
        );
        assert!(d[1] >= 0.0, "HalfNormal draw out of support: {}", d[1]);
        assert!(prior.eval_log_prob(d).is_some_and(f64::is_finite));
    }

    let lam = 0.2;
    let cfg = CapConfig {
        item_dim: 1,
        hyper_dim: 0,
        param_dim: 2,
        defensive_lambda: lam,
        ..CapConfig::default()
    };
    let cap = CapBlockProposal::with_prior_defensive(cfg, 0, prior.clone()).expect("cap prior");
    let items = vec![vec![0.5], vec![0.4]];

    // Bounded likelihood L(theta) <= L_max = 1.0 (e.g., exp(-0.5 * ((theta0 - 0.5)^2 + theta1^2))).
    let l_max = 1.0_f64;
    for d in &prior_draws {
        let log_lik = -0.5 * ((d[0] - 0.5).powi(2) + d[1].powi(2));
        let log_prior = prior.eval_log_prob(d).expect("prior lp");
        let log_q = cap.log_prob_block(d, &items, &[]).expect("cap lp");
        let weight = (log_prior + log_lik - log_q).exp();
        assert!(
            weight <= l_max / lam + 1e-12,
            "cap_weight_bounded_likelihood violated: w={weight} > {}",
            l_max / lam
        );
    }
}

// ============================================================================
// 9. Workstream C: Weighted Split-Conformal, Trial-Set DeepSet, & OOD Tempering
// ============================================================================

#[test]
fn test_weighted_split_conformal_uniform_parity_and_shift() {
    use numenomics_sbi::{
        split_conformal_quantile, weighted_conformal_quantile,
        weighted_conformal_quantile_with_test_weight,
    };

    let scores = [0.2, 1.4, 0.5, 2.3, 0.9, 1.1, 0.4, 3.0, 1.7];
    let uniform_w = vec![2.5_f64; scores.len()];
    for &alpha in &[0.05, 0.10, 0.25, 0.50] {
        let q_unw = split_conformal_quantile(&scores, alpha).expect("unweighted");
        let q_w = weighted_conformal_quantile(&scores, &uniform_w, alpha).expect("weighted");
        assert_eq!(
            q_unw.to_bits(),
            q_w.to_bits(),
            "uniform weighted quantile diverged from unweighted at alpha={alpha}: {q_w} vs {q_unw}"
        );
    }

    // Skewed importance weights up-weight high-score tail -> larger conformal threshold.
    let tail_weights = [0.1, 0.5, 0.1, 4.0, 0.2, 0.3, 0.1, 8.0, 1.5];
    let q_unw = split_conformal_quantile(&scores, 0.20).expect("unw");
    let q_shift = weighted_conformal_quantile(&scores, &tail_weights, 0.20).expect("shift");
    assert!(
        q_shift >= q_unw,
        "up-weighting tail scores should not shrink quantile: shift={q_shift}, unw={q_unw}"
    );
    let q_inf = weighted_conformal_quantile_with_test_weight(&scores, &tail_weights, 100.0, 0.10)
        .expect("high test_weight");
    assert!(q_inf.is_infinite() && q_inf.is_sign_positive());

    let cal_w =
        SplitConformalCalibrator::from_weighted_scores(&scores, &tail_weights, 0.20).expect("cal");
    assert!((cal_w.threshold() - q_shift).abs() < 1e-12);
}

#[test]
fn test_tailflow_trial_set_deepset_and_ood_tempering() {
    let mut rng = Substream::new(9901, PhaseDomain::Pilot, 0, 0);
    let n = 48;
    let mut trial_sets = Vec::with_capacity(n);
    let mut hyperparams = Vec::with_capacity(n);
    let mut thetas = Vec::with_capacity(n);
    for b in 0..n {
        let th = rng.normal_f64();
        let m = 4 + (b % 4);
        let mut items = Vec::with_capacity(m);
        for _ in 0..m {
            items.push(vec![th + 0.35 * rng.normal_f64()]);
        }
        trial_sets.push(items);
        hyperparams.push(Vec::new());
        thetas.push(vec![th]);
    }

    let cfg = TailFlowConfig {
        data_dim: 1,
        param_dim: 1,
        summary_dim: 8,
        hidden_dim: 16,
        n_ode_steps: 8,
        epochs: 18,
        batch_size: 16,
        learning_rate: 5e-3,
        seed: 9901,
        ..TailFlowConfig::default()
    };
    let mut tf_ds =
        TailFlowSbi::new_with_trial_set_encoder(cfg, 1, 0, 12).expect("trial set tailflow");
    assert!(tf_ds.has_trial_set_encoder());
    let sum = tf_ds
        .fit_trial_sets(&trial_sets, &hyperparams, &thetas)
        .expect("fit_trial_sets");
    assert!(sum.final_flow_loss < sum.initial_flow_loss);

    let items_a = vec![vec![0.8], vec![1.1], vec![0.6], vec![0.9]];
    let items_b = vec![vec![0.9], vec![0.6], vec![0.8], vec![1.1]];
    let s_a = tf_ds.encode_trial_set_summary(&items_a, &[]).expect("sa");
    let s_b = tf_ds.encode_trial_set_summary(&items_b, &[]).expect("sb");
    for (a, b) in s_a.iter().zip(s_b.iter()) {
        assert!(
            (a - b).abs() < 1e-12,
            "trial-set summary not permutation-invariant"
        );
    }
    let draws = tf_ds
        .sample_posterior_trial_set(24, &items_a, &[], &mut rng)
        .expect("sample trial set");
    assert_eq!(draws.len(), 24);

    // OOD tempering test on standard TailFlowSbi
    let mut ys = Vec::with_capacity(64);
    let mut ths = Vec::with_capacity(64);
    for _ in 0..64 {
        let th = rng.normal_f64();
        ys.push(vec![th + 0.4 * rng.normal_f64()]);
        ths.push(vec![th]);
    }
    let mut tf = TailFlowSbi::new(TailFlowConfig {
        data_dim: 1,
        param_dim: 1,
        summary_dim: 6,
        hidden_dim: 14,
        n_ode_steps: 8,
        epochs: 20,
        batch_size: 16,
        seed: 9902,
        ..TailFlowConfig::default()
    })
    .expect("tf");
    let _ = tf.fit(&ys, &ths, None).expect("fit");

    let mut prod_rng = Substream::new(9903, PhaseDomain::Production, 0, 0);
    let tempered = tf
        .sample_with_ood_tempering(
            &[10.0],
            64,
            |th| log_normal_pdf(th[0], 0.0, 1.0),
            |th| log_normal_pdf(th[0], 0.0, 1.0),
            1.5,
            1.2,
            0.20,
            0.7,
            &mut prod_rng,
        )
        .expect("ood tempering");
    assert!(tempered.ood.is_ood);
    assert!(tempered.beta_star > 0.0 && tempered.beta_star <= 1.0);
    assert!(tempered.posterior.ess.is_finite() && tempered.posterior.ess > 1.0);
}
