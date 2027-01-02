//! Unit tests for `LowRankDiagMetric`, dense/block/plate SPD factors, Fisher fitting, and eigensolvers.

#![allow(unused_imports)]

use super::{
    CountingDiagGaussian, DiagGaussian, EquicorrelatedGaussian, MultivariateCauchy,
    TruncatedStandardNormal, set_start,
};
use faer::{Mat, Par, Side};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensitySemantics, DerivativeSource, EvalOutcome,
    ExecutionAffinity, GradEvaluator, OracleDescriptor, OracleError,
};
use numenomics_core::plan::{ExecutionDevice, InferencePlan, NutsExecutionToken};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;
use numenomics_core::stats;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;

use super::super::integrator::{
    NutsWorkspace, OrbitId, OrbitMeta, OrbitPool, WalnutsStepOutcome, leapfrog_step_in_place,
    log_continue, omelyan_mn2_step_in_place, walnuts_leapfrog_step,
};
use super::super::metric::{LOW_RANK_EIG_MAX, LR_TILE};
use super::super::metric_fit::{all_finite_mat, spd_fisher_geom_mean, symmetric_jacobi_eigen};
use super::super::pooled::median_finite;
use super::super::tree::{
    OrbitSpan, build_tree, check_merged_no_u_turn, no_u_turn_rho, nuts_transition,
    nuts_transition_with_walnuts_da,
};
use super::super::warmup::build_warmup_schedule;
use super::super::*;

#[test]
fn low_rank_diag_metric_exact_identity_and_kinetic_energy() {
    let dim = 16;
    let mut rng = Substream::new(2026_0601, PhaseDomain::Pilot, 0, 0);
    let raw_basis: Vec<Vec<f64>> = (0..4)
        .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
        .collect();
    let deltas = vec![11.0, -0.8, 4.5, -0.6]; // lambdas = [12.0, 0.2, 5.5, 0.4]

    // Case 1: Uniform diagonal D = I -> M^{1/2} is symmetric and M^{1/2} M^{-1} M^{1/2} = I.
    let metric_iso = LowRankDiagMetric::from_parts(&vec![1.0; dim], raw_basis.clone(), &deltas);
    assert_eq!(metric_iso.rank(), 4);

    let mut tmp1 = vec![0.0; dim];
    let mut tmp2 = vec![0.0; dim];
    let mut out = vec![0.0; dim];
    let mut e = vec![0.0; dim];
    for j in 0..dim {
        e.fill(0.0);
        e[j] = 1.0;
        metric_iso.apply_sqrt_mass(&e, &mut tmp1);
        metric_iso.apply_inv_mass(&tmp1, &mut tmp2);
        metric_iso.apply_sqrt_mass(&tmp2, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1e-12,
                "uniform D: (M^1/2 M^-1 M^1/2)[{i},{j}] = {val}, expected {expected}",
            );
        }
    }

    // Case 2: Heterogeneous diagonal D -> (M^{1/2})^T M^{-1} M^{1/2} = I,
    // M^{1/2} (M^{1/2})^T M^{-1} = I, and K(M^{1/2} z) == 0.5 * ||z||^2 to < 1e-12.
    let diag: Vec<f64> = (0..i32::try_from(dim).unwrap())
        .map(|i| 0.15 * (1.35_f64).powi(i))
        .collect();
    let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
    assert_eq!(metric.rank(), 4);

    for j in 0..dim {
        e.fill(0.0);
        e[j] = 1.0;
        // (M^{1/2})^T M^{-1} M^{1/2} e_j == e_j
        metric.apply_sqrt_mass(&e, &mut tmp1);
        metric.apply_inv_mass(&tmp1, &mut tmp2);
        metric.apply_sqrt_mass_transpose(&tmp2, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1e-12,
                "hetero D: ((M^1/2)^T M^-1 M^1/2)[{i},{j}] = {val}, expected {expected}",
            );
        }
        // M^{1/2} (M^{1/2})^T M^{-1} e_j == e_j
        metric.apply_inv_mass(&e, &mut tmp1);
        metric.apply_sqrt_mass_transpose(&tmp1, &mut tmp2);
        metric.apply_sqrt_mass(&tmp2, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1e-12,
                "hetero D: (M^1/2 (M^1/2)^T M^-1)[{i},{j}] = {val}, expected {expected}",
            );
        }
    }

    // Verify exact kinetic energy invariance K(M^{1/2} z) == 0.5 * ||z||^2.
    let z: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    metric.apply_sqrt_mass(&z, &mut tmp1);
    let ke = metric.kinetic_energy(&tmp1);
    let expected_ke = 0.5 * simd::dot(&z, &z);
    assert!(
        (ke - expected_ke).abs() < 1e-12,
        "kinetic energy mismatch: got {ke}, expected {expected_ke}"
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn low_rank_fit_from_history_recovers_spike_and_rejects_isotropic_noise() {
    // 1. Strongly correlated 64D Gaussian (rho = 0.95): should recover rank-1 ones mode.
    let dim = 64;
    let rho = 0.95_f64;
    let sqrt_rho = rho.sqrt();
    let sqrt_one_minus_rho = (1.0 - rho).sqrt();
    let mut rng = Substream::new(2026_0602, PhaseDomain::Pilot, 0, 0);
    let mut eval = EquicorrelatedGaussian::new(dim, rho);
    let mut positions = Vec::with_capacity(80);
    let mut grads = Vec::with_capacity(80);
    for _ in 0..80 {
        let shared = rng.normal_f64();
        let q: Vec<f64> = (0..dim)
            .map(|_| sqrt_rho * shared + sqrt_one_minus_rho * rng.normal_f64())
            .collect();
        let mut g = vec![0.0; dim];
        eval.log_density_grad(&q, &mut g).unwrap();
        positions.push(q);
        grads.push(g);
    }

    let inv_diag = vec![0.225; dim];
    let fitted = LowRankDiagMetric::fit_from_history(&positions, &grads, &inv_diag);
    assert_eq!(
        fitted.rank(),
        1,
        "equicorrelated 64D Gaussian should recover exact rank 1, got {}",
        fitted.rank()
    );
    let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
    let align = fitted.basis[0]
        .iter()
        .map(|&v| v * inv_sqrt_d)
        .sum::<f64>()
        .abs();
    assert!(
        align > 0.99,
        "recovered direction should align with (1/sqrt(d))*1, got |dot| = {align}"
    );
    assert!(
        fitted.eig_delta[0] > 18.0 && fitted.eig_delta[0] <= LOW_RANK_EIG_MAX - 1.0 + 1e-12,
        "spike eigenvalue delta should saturate near upper clamp 19.0, got {}",
        fitted.eig_delta[0]
    );

    // 2. Isotropic 128D Gaussian with n = 60 < d: paired Fisher must reject Marchenko-Pastur noise.
    let iso_dim = 128;
    let mut iso_pos = Vec::with_capacity(60);
    let mut iso_grad = Vec::with_capacity(60);
    for _ in 0..60 {
        let q: Vec<f64> = (0..iso_dim).map(|_| rng.normal_f64()).collect();
        let g: Vec<f64> = q.iter().map(|&x| -x).collect();
        iso_pos.push(q);
        iso_grad.push(g);
    }
    let iso_fitted = LowRankDiagMetric::fit_from_history(&iso_pos, &iso_grad, &vec![1.0; iso_dim]);
    assert_eq!(
        iso_fitted.rank(),
        0,
        "isotropic 128D Gaussian with n < d must not activate spurious low-rank directions, got rank {}",
        iso_fitted.rank()
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn low_rank_fisher_speeds_up_strongly_correlated_64d_gaussian() {
    let dim = 64;
    let rho = 0.95_f64;
    let n_chains = 4;
    let n_warmup = 250;
    let n_draws = 250;
    let seed = 2026_0603;

    let diag_cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        ..NutsConfig::default()
    };
    let lr_cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::LowRankFisher,
        ..NutsConfig::default()
    };

    let mode_series = |draws: &[f64]| -> Vec<f64> {
        let inv_sqrt_d = 1.0 / (dim as f64).sqrt();
        (0..n_draws)
            .map(|t| {
                let slice = &draws[t * dim..(t + 1) * dim];
                slice.iter().sum::<f64>() * inv_sqrt_d
            })
            .collect()
    };

    let mut diag_evals = 0_usize;
    let mut diag_series = Vec::with_capacity(n_chains);
    for c in 0..u32::try_from(n_chains).unwrap() {
        let mut eval = EquicorrelatedGaussian::new(dim, rho);
        let out = run_nuts_chain_core(&mut eval, dim, c, n_warmup, n_draws, seed, &diag_cfg, &[])
            .expect("diagonal Fisher NUTS must succeed");
        diag_evals += eval.eval_count;
        diag_series.push(mode_series(&out.draws));
    }

    let mut lr_evals = 0_usize;
    let mut lr_divergent = 0_u64;
    let mut lr_series = Vec::with_capacity(n_chains);
    for c in 0..u32::try_from(n_chains).unwrap() {
        let mut eval = EquicorrelatedGaussian::new(dim, rho);
        let out = run_nuts_chain_core(&mut eval, dim, c, n_warmup, n_draws, seed, &lr_cfg, &[])
            .expect("low-rank Fisher NUTS must succeed");
        lr_evals += eval.eval_count;
        lr_divergent += out.n_divergent;
        lr_series.push(mode_series(&out.draws));
    }

    assert_eq!(
        lr_divergent, 0,
        "LowRankFisher must have zero divergences on correlated 64D Gaussian"
    );

    let diag_slices: Vec<&[f64]> = diag_series.iter().map(Vec::as_slice).collect();
    let lr_slices: Vec<&[f64]> = lr_series.iter().map(Vec::as_slice).collect();

    let ess_diag = bulk_tail_ess(&diag_slices).ess_bulk;
    let ess_lr = bulk_tail_ess(&lr_slices).ess_bulk;
    let rhat_diag = rank_split_rhat(&diag_slices).value;
    let rhat_lr = rank_split_rhat(&lr_slices).value;
    let eff_diag = ess_diag / (diag_evals as f64);
    let eff_lr = ess_lr / (lr_evals as f64);

    let all_lr: Vec<f64> = lr_series.iter().flatten().copied().collect();
    let mean_lr = all_lr.iter().sum::<f64>() / (all_lr.len() as f64);
    let var_lr = all_lr
        .iter()
        .map(|&x| (x - mean_lr) * (x - mean_lr))
        .sum::<f64>()
        / ((all_lr.len() - 1) as f64);

    assert!(
        eff_lr > 3.0 * eff_diag,
        "LowRankFisher ESS/eval ({eff_lr:.6}, ess={ess_lr:.1}, evals={lr_evals}) should beat diagonal Fisher ({eff_diag:.6}, ess={ess_diag:.1}, evals={diag_evals}) by >3x"
    );
    assert!(
        rhat_lr < 1.15 && rhat_lr < rhat_diag,
        "LowRankFisher R-hat ({rhat_lr:.3}) should converge and beat diagonal Fisher ({rhat_diag:.3})"
    );
    assert!(
        mean_lr.abs() < 2.0,
        "shared mode posterior mean too far from 0: {mean_lr}"
    );
    assert!(
        (35.0..=95.0).contains(&var_lr),
        "shared mode variance should be near 60.85, got {var_lr}"
    );
}

#[test]
fn low_rank_diag_metric_whiten_inverse_and_adjoint_exact() {
    let dim = 20;
    let mut rng = Substream::new(2026_0701, PhaseDomain::Pilot, 0, 0);
    let raw_basis: Vec<Vec<f64>> = (0..5)
        .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
        .collect();
    let deltas = vec![14.0, -0.85, 6.2, -0.55, 2.7];
    let diag: Vec<f64> = (0..i32::try_from(dim).unwrap())
        .map(|i| 0.2 * (1.28_f64).powi(i))
        .collect();
    let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
    assert!(!metric.is_diagonal());
    assert_eq!(metric.rank(), 5);

    // Verify from_diag_scales and diagonal fast path.
    let scales: Vec<f64> = diag.iter().map(|&d| d.sqrt()).collect();
    let diag_metric = LowRankDiagMetric::from_diag_scales(&scales);
    assert!(diag_metric.is_diagonal());
    for (&d, &im) in diag.iter().zip(diag_metric.inv_mass_diag.iter()) {
        assert!((d - im).abs() < 1e-12);
    }

    // Exact log_det_inv_mass = sum ln(D_j) + sum ln(lambda_m).
    let expected_log_det: f64 = diag.iter().map(|&d| d.ln()).sum::<f64>()
        + metric
            .eig_delta
            .iter()
            .map(|&d| (1.0 + d).ln())
            .sum::<f64>();
    assert!((metric.log_det_inv_mass() - expected_log_det).abs() < 1e-12);

    // Exact inverse: S_lr * S_lr^{-1} = I and S_lr^{-1} * S_lr = I to < 1e-12.
    let mut tmp = vec![0.0; dim];
    let mut back = vec![0.0; dim];
    for _ in 0..16 {
        let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
        let g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();

        metric.apply_whiten_forward(&x, &mut tmp);
        metric.apply_sqrt_mass_transpose(&tmp, &mut back);
        let fwd_inv_err = x
            .iter()
            .zip(back.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            fwd_inv_err < 1e-12,
            "S_lr^{{-1}} S_lr x != x: max err = {fwd_inv_err:e}"
        );

        metric.apply_sqrt_mass_transpose(&x, &mut tmp);
        metric.apply_whiten_forward(&tmp, &mut back);
        let inv_fwd_err = x
            .iter()
            .zip(back.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            inv_fwd_err < 1e-12,
            "S_lr S_lr^{{-1}} x != x: max err = {inv_fwd_err:e}"
        );

        // Exact adjoint: <S_lr x, g> == <x, S_lr^T g> to < 1e-12.
        metric.apply_whiten_forward(&x, &mut tmp);
        metric.apply_whiten_force(&g, &mut back);
        let lhs = simd::dot(&tmp, &g);
        let rhs = simd::dot(&x, &back);
        assert!(
            (lhs - rhs).abs() < 1e-12,
            "adjoint mismatch: <S_lr x, g> = {lhs}, <x, S_lr^T g> = {rhs}"
        );

        // Diagonal fast path inverse & adjoint.
        diag_metric.apply_whiten_forward(&x, &mut tmp);
        diag_metric.apply_sqrt_mass_transpose(&tmp, &mut back);
        let diag_inv_err = x
            .iter()
            .zip(back.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diag_inv_err < 1e-12);
        diag_metric.apply_whiten_force(&g, &mut back);
        assert!((simd::dot(&tmp, &g) - simd::dot(&x, &back)).abs() < 1e-12);
    }
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn tiled_low_rank_301d_and_all_finite_edge_cases() {
    // Verify branchless SIMD all_finite across all IEEE-754 edge cases & remainders.
    assert!(all_finite(&[]));
    assert!(all_finite(&[
        0.0,
        -0.0,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        1e-320
    ]));
    for &bad in &[f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        for len in 1..=11 {
            for pos in 0..len {
                let mut v = vec![1.0_f64; len];
                v[pos] = bad;
                assert!(!all_finite(&v), "len={len} pos={pos} bad={bad}");
            }
        }
    }

    // Prime dim > LR_TILE (256) exercises both multi-tile loops and non-multiple-of-4/8 tails.
    let dim = 301_usize;
    let mut rng = Substream::new(2026_0709, PhaseDomain::Pilot, 0, 0);
    let diag: Vec<f64> = (0..dim).map(|i| 0.25 + ((i % 19) as f64) * 0.15).collect();
    let raw_basis: Vec<Vec<f64>> = (0..6)
        .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
        .collect();
    let deltas = [9.0, -0.75, 4.2, -0.5, 2.1, -0.35];
    let metric = LowRankDiagMetric::from_parts(&diag, raw_basis, &deltas);
    assert_eq!(metric.rank(), 6);

    let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let u: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();

    // Exact inverse S_lr^{-1} S_lr x == x and adjoint <S_lr x, g> == <x, S_lr^T g>.
    let mut tmp = vec![0.0; dim];
    let mut back = vec![0.0; dim];
    metric.apply_whiten_forward(&x, &mut tmp);
    metric.apply_sqrt_mass_transpose(&tmp, &mut back);
    let inv_err = x
        .iter()
        .zip(&back)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(inv_err < 1e-12, "301D S_lr inverse err={inv_err:e}");

    metric.apply_whiten_force(&g, &mut back);
    assert!((simd::dot(&tmp, &g) - simd::dot(&x, &back)).abs() < 1e-11);

    // Fused init_drift_and_whiten_forward and drift_and_whiten_forward match unfused reference.
    let drift = 0.37;
    let mut x_fused = vec![0.0; dim];
    let mut th_fused = vec![0.0; dim];
    assert!(metric.init_drift_and_whiten_forward(&x, &u, drift, &mut x_fused, &mut th_fused));
    let x_ref: Vec<f64> = x.iter().zip(&u).map(|(&xi, &ui)| xi + drift * ui).collect();
    let mut th_ref = vec![0.0; dim];
    metric.apply_whiten_forward(&x_ref, &mut th_ref);
    let th_err = th_fused
        .iter()
        .zip(&th_ref)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(th_err < 1e-12, "301D init_drift_and_whiten err={th_err:e}");

    // Fused whiten_force_with_stats matches apply_whiten_force + norm_sq + dot.
    let mut f_fused = vec![0.0; dim];
    let (ok, f_sq, d_fu) = metric.whiten_force_with_stats(&g, &u, &mut f_fused);
    assert!(ok);
    let f_err = f_fused
        .iter()
        .zip(&back)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(f_err < 1e-12, "301D whiten_force_with_stats err={f_err:e}");
    assert!((f_sq - norm_sq_slice(&back)).abs() < 1e-10);
    assert!((d_fu - simd::dot(&back, &u)).abs() < 1e-10);

    // Exact kinetic energy K(M^{1/2} z) == 0.5 * ||z||^2 and M^{1/2} (M^{1/2})^T M^{-1} x == x.
    metric.apply_sqrt_mass(&x, &mut tmp);
    assert!((metric.kinetic_energy(&tmp) - 0.5 * norm_sq_slice(&x)).abs() < 1e-11);
    metric.apply_inv_mass(&tmp, &mut back);
    metric.apply_sqrt_mass_transpose(&back, &mut tmp);
    let m_err = x
        .iter()
        .zip(&tmp)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(m_err < 1e-12, "301D M^-1 identity err={m_err:e}");

    // no_u_turn_rho agrees with explicit rho . (M^{-1} p)
    // and is strictly invariant under orbit reversal (rho, pm, pp) -> (-rho, -pp, -pm).
    let rho: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let pm: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let pp: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    metric.apply_inv_mass(&pm, &mut tmp);
    let ref_m = simd::dot(&rho, &tmp);
    metric.apply_inv_mass(&pp, &mut back);
    let ref_p = simd::dot(&rho, &back);
    let res_fwd = no_u_turn_rho(&rho, &pm, &pp, &metric);
    assert_eq!(res_fwd, ref_m >= 0.0 && ref_p >= 0.0);
    let rev_rho: Vec<f64> = rho.iter().map(|&v| -v).collect();
    let rev_left: Vec<f64> = pp.iter().map(|&v| -v).collect();
    let rev_right: Vec<f64> = pm.iter().map(|&v| -v).collect();
    assert_eq!(
        res_fwd,
        no_u_turn_rho(&rev_rho, &rev_left, &rev_right, &metric)
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn low_rank_fit_rejects_1006d_non_gaussian_diagonal_and_recovers_500d_equicorr() {
    let mut rng = Substream::new(2026_0803, PhaseDomain::Pilot, 0, 0);

    // 1. 1,006-D diagonally-dominated non-Gaussian target (independent skewed logistic/IRT-like
    //    coordinates: log p(q_j) = -0.5 * q_j^2 / s_j^2 - 0.5 * ln(1 + exp(-q_j / s_j))) with
    //    n = 120 << d = 1006: LowRankDiagMetric::fit_from_history must return rank == 0!
    let dim_lsat = 1006_usize;
    let scales: Vec<f64> = (0..dim_lsat)
        .map(|j| 0.3 + 2.0 * (((j * 37) % 100) as f64 / 100.0))
        .collect();
    let inv_diag: Vec<f64> = scales.iter().map(|&s| s * s).collect();
    let n_hist = 120_usize;
    let mut pos_lsat = Vec::with_capacity(n_hist);
    let mut grad_lsat = Vec::with_capacity(n_hist);
    for _ in 0..n_hist {
        let mut pos_row = Vec::with_capacity(dim_lsat);
        let mut grad_row = Vec::with_capacity(dim_lsat);
        for &scale in &scales {
            // Slightly skewed non-Gaussian marginal draw around scale * N(0, 1).
            let std_norm = rng.normal_f64();
            let val = scale * (std_norm + 0.08 * (std_norm * std_norm - 1.0));
            let unit = val / scale;
            let sig = 1.0 / (1.0 + unit.exp());
            let gx = -(val / (scale * scale)) + 0.5 * sig / scale;
            pos_row.push(val);
            grad_row.push(gx);
        }
        pos_lsat.push(pos_row);
        grad_lsat.push(grad_row);
    }
    let fitted_lsat = LowRankDiagMetric::fit_from_history(&pos_lsat, &grad_lsat, &inv_diag);
    assert_eq!(
        fitted_lsat.rank(),
        0,
        "1,006-D diagonally-dominated non-Gaussian target must yield rank 0, got {}",
        fitted_lsat.rank()
    );

    // 2. 500-D equicorrelated Gaussian (rho = 0.95) with n = 120 < d: must recover exact rank 1!
    let dim_eq = 500_usize;
    let rho = 0.95_f64;
    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (1.0 - rho).sqrt();
    let mut eval_eq = EquicorrelatedGaussian::new(dim_eq, rho);
    let mut pos_eq = Vec::with_capacity(120);
    let mut grad_eq = Vec::with_capacity(120);
    for _ in 0..120 {
        let shared = rng.normal_f64();
        let q: Vec<f64> = (0..dim_eq)
            .map(|_| sqrt_rho * shared + sqrt_1m_rho * rng.normal_f64())
            .collect();
        let mut g = vec![0.0; dim_eq];
        eval_eq.log_density_grad(&q, &mut g).unwrap();
        pos_eq.push(q);
        grad_eq.push(g);
    }
    let fitted_eq = LowRankDiagMetric::fit_from_history(&pos_eq, &grad_eq, &vec![0.225; dim_eq]);
    assert_eq!(
        fitted_eq.rank(),
        1,
        "500-D equicorrelated Gaussian must recover exact rank 1, got {}",
        fitted_eq.rank()
    );
    let inv_sqrt_d = 1.0 / (dim_eq as f64).sqrt();
    let align = fitted_eq.basis[0]
        .iter()
        .map(|&v| v * inv_sqrt_d)
        .sum::<f64>()
        .abs();
    assert!(
        align > 0.99,
        "500-D equicorr recovered direction alignment = {align}, expected > 0.99"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn bdlr_metric_exact_identities_and_20_blocks_plus_global_coupling() {
    struct BlockCorrGaussian {
        n_blocks: usize,
        rho: f64,
    }
    impl DensityEvaluator for BlockCorrGaussian {
        fn dim(&self) -> usize {
            self.n_blocks * 3
        }
        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let a = 1.0 / (1.0 - self.rho);
            let c = self.rho / ((1.0 - self.rho) * (1.0 + 2.0 * self.rho));
            let mut quad = 0.0;
            for b in 0..self.n_blocks {
                let s = &theta[b * 3..b * 3 + 3];
                let sum = s[0] + s[1] + s[2];
                let sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                quad += a * sq - c * sum * sum;
            }
            Ok(EvalOutcome::Finite(-0.5 * quad))
        }
    }
    impl GradEvaluator for BlockCorrGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let a = 1.0 / (1.0 - self.rho);
            let c = self.rho / ((1.0 - self.rho) * (1.0 + 2.0 * self.rho));
            let mut quad = 0.0;
            for b in 0..self.n_blocks {
                let base = b * 3;
                let s = &theta[base..base + 3];
                let sum = s[0] + s[1] + s[2];
                let sq = s[0] * s[0] + s[1] * s[1] + s[2] * s[2];
                quad += a * sq - c * sum * sum;
                for r in 0..3 {
                    grad_out[base + r] = -(a * s[r] - c * sum);
                }
            }
            Ok(EvalOutcome::Finite(-0.5 * quad))
        }
    }

    // Part 1: Exact algebraic identities on heterogeneous BdLr metric (D + disjoint blocks + global LR).
    let dim = 24_usize;
    let mut rng = Substream::new(2026_0904, PhaseDomain::Pilot, 0, 0);
    let diag: Vec<f64> = (0..dim).map(|i| 0.25 + 0.17 * (i as f64)).collect();
    let blocks = vec![
        SpdBlock::from_lower_cholesky(vec![0, 1], &[1.4, 0.0, -0.6, 0.8]).unwrap(),
        SpdBlock::from_lower_cholesky(
            vec![2, 5, 9],
            &[1.2, 0.0, 0.0, 0.5, 0.9, 0.0, -0.4, 0.35, 1.3],
        )
        .unwrap(),
        SpdBlock::from_lower_cholesky(
            vec![10, 11, 12, 13],
            &[
                0.9, 0.0, 0.0, 0.0, //
                0.3, 1.1, 0.0, 0.0, //
                -0.25, 0.4, 0.85, 0.0, //
                0.15, -0.2, 0.5, 1.25,
            ],
        )
        .unwrap(),
    ];
    let raw_basis: Vec<Vec<f64>> = (0..3)
        .map(|_| (0..dim).map(|_| rng.normal_f64()).collect())
        .collect();
    let deltas = [5.5, -0.7, 2.3];
    let metric = LowRankDiagMetric::from_parts_with_blocks(&diag, blocks, raw_basis, &deltas);
    assert!(!metric.is_diagonal());
    assert_eq!(metric.num_blocks(), 3);
    assert_eq!(metric.rank(), 3);

    // Build exact dense M^{-1} and M column-by-column to verify log_det and M^{-1} (M v) == v.
    let mut m_inv_dense = Mat::<f64>::zeros(dim, dim);
    let mut m_dense = Mat::<f64>::zeros(dim, dim);
    let mut basis_e = vec![0.0; dim];
    let mut tmp1 = vec![0.0; dim];
    let mut tmp2 = vec![0.0; dim];
    let mut out = vec![0.0; dim];
    for j in 0..dim {
        basis_e.fill(0.0);
        basis_e[j] = 1.0;
        metric.apply_inv_mass(&basis_e, &mut tmp1);
        for i in 0..dim {
            m_inv_dense[(i, j)] = tmp1[i];
        }
        // M e_j = M^{1/2} (M^{1/2})^T e_j
        metric.apply_sqrt_mass_transpose(&basis_e, &mut tmp1);
        metric.apply_sqrt_mass(&tmp1, &mut tmp2);
        for i in 0..dim {
            m_dense[(i, j)] = tmp2[i];
        }
        // Verify M^{-1} (M e_j) == e_j
        metric.apply_inv_mass(&tmp2, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (val - expected).abs() < 1e-12,
                "BdLr (M^-1 M)[{i},{j}] = {val}, expected {expected}"
            );
        }
        // Verify (M^{1/2})^T M^{-1} M^{1/2} e_j == e_j
        metric.apply_sqrt_mass(&basis_e, &mut tmp1);
        metric.apply_inv_mass(&tmp1, &mut tmp2);
        metric.apply_sqrt_mass_transpose(&tmp2, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-12);
        }
        // Verify S^{-1} S e_j == e_j
        metric.apply_whiten_forward(&basis_e, &mut tmp1);
        metric.apply_sqrt_mass_transpose(&tmp1, &mut out);
        for (i, &val) in out.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((val - expected).abs() < 1e-12);
        }
    }

    // Exact log_det_inv_mass via dense Cholesky of M^{-1}.
    let chol = m_inv_dense
        .as_ref()
        .llt(faer::Side::Lower)
        .expect("BdLr M^{-1} must be strictly SPD");
    let l_dense = chol.L();
    let dense_log_det: f64 = (0..dim).map(|i| 2.0 * l_dense[(i, i)].ln()).sum();
    assert!(
        (metric.log_det_inv_mass() - dense_log_det).abs() < 1e-11,
        "BdLr log_det_inv_mass={} vs dense={dense_log_det}",
        metric.log_det_inv_mass()
    );

    // Verify adjoint <S x, g> == <x, S^T g>, fused helpers, kinetic_energy, and no_u_turn_rho.
    let vec_x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let vec_g: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let vec_u: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    metric.apply_whiten_forward(&vec_x, &mut tmp1);
    metric.apply_whiten_force(&vec_g, &mut tmp2);
    assert!((simd::dot(&tmp1, &vec_g) - simd::dot(&vec_x, &tmp2)).abs() < 1e-11);

    let mut f_buf = vec![0.0; dim];
    let (ok, f_sq, d_fu) = metric.whiten_force_with_stats(&vec_g, &vec_u, &mut f_buf);
    assert!(ok);
    assert!((f_sq - norm_sq_slice(&tmp2)).abs() < 1e-11);
    assert!((d_fu - simd::dot(&tmp2, &vec_u)).abs() < 1e-11);

    metric.apply_sqrt_mass(&vec_x, &mut tmp1);
    assert!((metric.kinetic_energy(&tmp1) - 0.5 * norm_sq_slice(&vec_x)).abs() < 1e-11);

    let rho: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let p_minus: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    let p_plus: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
    metric.apply_inv_mass(&p_minus, &mut tmp1);
    let ref_m = simd::dot(&rho, &tmp1);
    metric.apply_inv_mass(&p_plus, &mut tmp2);
    let ref_p = simd::dot(&rho, &tmp2);
    let res_fwd = no_u_turn_rho(&rho, &p_minus, &p_plus, &metric);
    assert_eq!(res_fwd, ref_m >= 0.0 && ref_p >= 0.0);
    let rev_rho: Vec<f64> = rho.iter().map(|&v| -v).collect();
    let rev_p_minus: Vec<f64> = p_plus.iter().map(|&v| -v).collect();
    let rev_p_plus: Vec<f64> = p_minus.iter().map(|&v| -v).collect();
    assert_eq!(
        res_fwd,
        no_u_turn_rho(&rev_rho, &rev_p_minus, &rev_p_plus, &metric)
    );

    // Verify empirical p ~ N(0, M) has exact E[p^T M^{-1} p] == d and Cov(p) == M.
    let n_mc = 16_000_usize;
    let mut p_buf = vec![0.0; dim];
    let mut quad_sum = 0.0_f64;
    let mut emp_cov_01 = 0.0_f64;
    let mut emp_var_0 = 0.0_f64;
    for _ in 0..n_mc {
        metric.sample_momentum(&mut rng, &mut p_buf);
        quad_sum += 2.0 * metric.kinetic_energy(&p_buf);
        emp_var_0 += p_buf[0] * p_buf[0];
        emp_cov_01 += p_buf[0] * p_buf[1];
    }
    let mean_quad = quad_sum / (n_mc as f64);
    assert!(
        (mean_quad - (dim as f64)).abs() < 0.25,
        "E[p^T M^-1 p] = {mean_quad:.3}, expected {dim}"
    );
    assert!(
        (emp_var_0 / (n_mc as f64) - m_dense[(0, 0)]).abs() < 0.08 * m_dense[(0, 0)].abs().max(1.0)
    );
    assert!(
        (emp_cov_01 / (n_mc as f64) - m_dense[(0, 1)]).abs()
            < 0.08 * m_dense[(0, 0)].abs().max(1.0)
    );

    // Part 2: Statistical recovery on 20 blocks of 3x3 correlated Gaussians + global coupling (60D).
    // Construct Sigma = B + alpha * u_g u_g^T where B is 20 blocks of 3x3 equicorrelated
    // covariance (rho_b = 0.85) and u_g = 1 / sqrt(60) has large global variance alpha = 12.0.
    let n_blocks = 20_usize;
    let b_dim = 3_usize;
    let d_tot = n_blocks * b_dim;
    let rho_b = 0.85_f64;
    let alpha_g = 12.0_f64;
    // Exact precision of each 3x3 block: a_b I - c_b 1 1^T
    let a_b = 1.0 / (1.0 - rho_b);
    let c_b = rho_b / ((1.0 - rho_b) * (1.0 + 2.0 * rho_b));
    // B^{-1} 1 = (a_b - 3 c_b) 1 = (1 / (1 + 2 rho_b)) 1
    let inv_block_row_sum = 1.0 / (1.0 + 2.0 * rho_b);
    // Sherman-Morrison for (B + alpha u_g u_g^T)^{-1}:
    // u_g^T B^{-1} u_g = inv_block_row_sum
    let sm_denom = 1.0 + alpha_g * inv_block_row_sum;
    let sm_coeff = (alpha_g * inv_block_row_sum * inv_block_row_sum) / (sm_denom * (d_tot as f64));

    let sqrt_rho_b = rho_b.sqrt();
    let sqrt_1m_rho_b = (1.0 - rho_b).sqrt();
    let sqrt_alpha = alpha_g.sqrt();
    let inv_sqrt_d = 1.0 / (d_tot as f64).sqrt();

    let n_samples = 256_usize;
    let mut pos_bdlr = Vec::with_capacity(n_samples);
    let mut grad_bdlr = Vec::with_capacity(n_samples);
    let mut adapter = PairedMetricAdapter::new(d_tot);
    for _ in 0..n_samples {
        let z_global = rng.normal_f64();
        let mut sample_q = vec![0.0; d_tot];
        for blk_idx in 0..n_blocks {
            let z_blk = rng.normal_f64();
            for r in 0..b_dim {
                let idx = blk_idx * b_dim + r;
                sample_q[idx] = sqrt_rho_b * z_blk
                    + sqrt_1m_rho_b * rng.normal_f64()
                    + sqrt_alpha * inv_sqrt_d * z_global;
            }
        }
        // Exact gradient g = -Sigma^{-1} q = -(B^{-1} q - sm_coeff * (1^T q) * 1)
        let q_sum: f64 = sample_q.iter().sum();
        let mut sample_g = vec![0.0; d_tot];
        for blk_idx in 0..n_blocks {
            let base = blk_idx * b_dim;
            let blk_sum = sample_q[base] + sample_q[base + 1] + sample_q[base + 2];
            for r in 0..b_dim {
                let b_inv_q = a_b * sample_q[base + r] - c_b * blk_sum;
                sample_g[base + r] = -(b_inv_q - sm_coeff * q_sum);
            }
        }
        adapter.push(&sample_q, &sample_g, false);
        pos_bdlr.push(sample_q);
        grad_bdlr.push(sample_g);
    }

    let mut inv_diag = vec![1.0; d_tot];
    adapter.write_fisher_inv_mass(&mut inv_diag);
    let fitted =
        LowRankDiagMetric::fit_block_diag_low_rank_from_history(&pos_bdlr, &grad_bdlr, &inv_diag);
    assert_eq!(
        fitted.num_blocks(),
        n_blocks,
        "expected all {n_blocks} disjoint 3x3 blocks recovered, got {}",
        fitted.num_blocks()
    );
    for blk in fitted.blocks() {
        assert_eq!(blk.block_dim(), 3);
    }
    assert!(
        fitted.rank() >= 1,
        "expected global coupling direction recovered on block-whitened residual, got rank {}",
        fitted.rank()
    );

    // Part 3: Isotropic 64D Gaussian must yield zero blocks and zero low-rank directions.
    let iso_dim = 64_usize;
    let mut iso_pos = Vec::with_capacity(120);
    let mut iso_grad = Vec::with_capacity(120);
    for _ in 0..120 {
        let iso_q: Vec<f64> = (0..iso_dim).map(|_| rng.normal_f64()).collect();
        let iso_g: Vec<f64> = iso_q.iter().map(|&v| -v).collect();
        iso_pos.push(iso_q);
        iso_grad.push(iso_g);
    }
    let iso_bdlr = LowRankDiagMetric::fit_block_diag_low_rank_from_history(
        &iso_pos,
        &iso_grad,
        &vec![1.0; iso_dim],
    );
    assert_eq!(iso_bdlr.num_blocks(), 0);
    assert_eq!(iso_bdlr.rank(), 0);

    // Part 4: End-to-end BlockDiagLowRankFisher NUTS on a 12D block-correlated Gaussian.
    let mut b_eval = BlockCorrGaussian {
        n_blocks: 4,
        rho: 0.90,
    };
    let bdlr_cfg = NutsConfig {
        metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
        ..NutsConfig::default()
    };
    let out = run_nuts_chain_core(&mut b_eval, 12, 0, 250, 300, 2026_0905, &bdlr_cfg, &[])
        .expect("BlockDiagLowRankFisher NUTS must succeed");
    assert_eq!(out.n_divergent, 0);
    let m0: f64 = (0..300).map(|t| out.draws[t * 12]).sum::<f64>() / 300.0;
    assert!(
        m0.abs() < 0.35,
        "BdLr NUTS coord 0 mean {m0} too far from 0"
    );
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
fn dense_spd_factor_exact_identities_and_uturn_d24() {
    let d = 24_usize;
    let mut rng = Substream::new(0xD35E_0001, PhaseDomain::Pilot, 0, 0);

    // Build a correlated SPD matrix A = B B^T / d + 0.5 I and diagonal D.
    let mut b = Mat::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            b[(i, j)] = rng.normal_f64();
        }
    }
    let mut a = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        a.as_mut(),
        faer::Accum::Replace,
        b.as_ref(),
        b.transpose(),
        1.0 / (d as f64),
        faer::Par::Seq,
    );
    for i in 0..d {
        a[(i, i)] += 0.5;
    }
    let llt = a.llt(Side::Lower).expect("SPD Cholesky");
    let l_ref = llt.L();
    let mut l_flat = vec![0.0_f64; d * d];
    let mut log_det_a = 0.0_f64;
    for i in 0..d {
        log_det_a += 2.0 * l_ref[(i, i)].ln();
        for j in 0..=i {
            l_flat[i * d + j] = l_ref[(i, j)];
        }
    }
    let inv_mass_diag: Vec<f64> = (0..d)
        .map(|i| 0.25 + 4.0 * ((i as f64) / ((d - 1) as f64)))
        .collect();
    let sqrt_d: Vec<f64> = inv_mass_diag.iter().map(|v| v.sqrt()).collect();

    // Explicit M^{-1} = D^{1/2} A D^{1/2}.
    let mut m_inv = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            m_inv[i * d + j] = sqrt_d[i] * a[(i, j)] * sqrt_d[j];
        }
    }
    let mat_vec = |mat: &[f64], v: &[f64]| -> Vec<f64> {
        (0..d)
            .map(|i| (0..d).map(|j| mat[i * d + j] * v[j]).sum())
            .collect()
    };

    let metric = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &l_flat);
    assert!(metric.has_dense());
    assert!(!metric.is_diagonal());

    // 1. log_det_inv_mass matches sum log(D) + log det(A).
    let expected_ld: f64 = inv_mass_diag.iter().map(|v| v.ln()).sum::<f64>() + log_det_a;
    assert!(
        (metric.log_det_inv_mass() - expected_ld).abs() < 1e-10,
        "log_det mismatch: {} vs {expected_ld}",
        metric.log_det_inv_mass()
    );

    // 2. Whitening identity (M^{1/2})^T M^{-1} M^{1/2} z == z and S S^{-1} v == v.
    let mut z = vec![0.0_f64; d];
    rng.fill_normal_f64(&mut z);
    let mut tmp1 = vec![0.0_f64; d];
    let mut tmp2 = vec![0.0_f64; d];
    let mut tmp3 = vec![0.0_f64; d];
    metric.apply_sqrt_mass(&z, &mut tmp1);
    metric.apply_inv_mass(&tmp1, &mut tmp2);
    metric.apply_sqrt_mass_transpose(&tmp2, &mut tmp3);
    for i in 0..d {
        assert!((tmp3[i] - z[i]).abs() < 1e-10, "whitening identity[{i}]");
    }
    metric.apply_sqrt_mass_transpose(&z, &mut tmp1);
    metric.apply_whiten_forward(&tmp1, &mut tmp2);
    for i in 0..d {
        assert!((tmp2[i] - z[i]).abs() < 1e-10, "S S^{{-1}}[{i}]");
    }

    // 3. apply_inv_mass vs explicit M^{-1} p and kinetic_energy vs 0.5 * p^T M^{-1} p.
    let mut p = vec![0.0_f64; d];
    rng.fill_normal_f64(&mut p);
    let ref_m_inv_p = mat_vec(&m_inv, &p);
    metric.apply_inv_mass(&p, &mut tmp1);
    for i in 0..d {
        assert!((tmp1[i] - ref_m_inv_p[i]).abs() < 1e-10, "inv_mass[{i}]");
    }
    let ke_ref = 0.5 * simd::dot(&p, &ref_m_inv_p);
    assert!((metric.kinetic_energy(&p) - ke_ref).abs() < 1e-10);

    // 4. Adjoint <S x, g> == <x, S^T g> and fused helpers.
    let mut x = vec![0.0_f64; d];
    let mut g = vec![0.0_f64; d];
    rng.fill_normal_f64(&mut x);
    rng.fill_normal_f64(&mut g);
    metric.apply_whiten_forward(&x, &mut tmp1);
    metric.apply_whiten_force(&g, &mut tmp2);
    assert!((simd::dot(&tmp1, &g) - simd::dot(&x, &tmp2)).abs() < 1e-10);

    let mut x_d = x.clone();
    let mut x_out = vec![0.0_f64; d];
    let mut th1 = vec![0.0_f64; d];
    let mut th2 = vec![0.0_f64; d];
    assert!(metric.drift_and_whiten_forward(&mut x_d, &p, 0.3, &mut th1));
    assert!(metric.init_drift_and_whiten_forward(&x, &p, 0.3, &mut x_out, &mut th2));
    for i in 0..d {
        assert!((x_d[i] - x_out[i]).abs() < 1e-14);
        assert!((th1[i] - th2[i]).abs() < 1e-14);
    }
    let (ok, fsq, dfu) = metric.whiten_force_with_stats(&g, &p, &mut tmp3);
    assert!(ok);
    assert!((fsq - norm_sq_slice(&tmp2)).abs() < 1e-10);
    assert!((dfu - simd::dot(&tmp2, &p)).abs() < 1e-10);

    // 5. no_u_turn_rho matches explicit r^T M^{-1} p and is reversal-invariant.
    for trial in 0..32_u64 {
        let mut trng = Substream::new(0xD35E_0002, PhaseDomain::Pilot, 0, trial);
        let mut rho = vec![0.0_f64; d];
        let mut pm = vec![0.0_f64; d];
        let mut pp = vec![0.0_f64; d];
        trng.fill_normal_f64(&mut rho);
        trng.fill_normal_f64(&mut pm);
        trng.fill_normal_f64(&mut pp);
        let dm = simd::dot(&rho, &mat_vec(&m_inv, &pm));
        let dp = simd::dot(&rho, &mat_vec(&m_inv, &pp));
        let expected = dm >= 0.0 && dp >= 0.0;
        let got = no_u_turn_rho(&rho, &pm, &pp, &metric);
        assert_eq!(got, expected, "trial {trial}: dm={dm}, dp={dp}");
        let rev_rho: Vec<f64> = rho.iter().map(|v| -v).collect();
        let rev_pm: Vec<f64> = pp.iter().map(|v| -v).collect();
        let rev_pp: Vec<f64> = pm.iter().map(|v| -v).collect();
        assert_eq!(got, no_u_turn_rho(&rev_rho, &rev_pm, &rev_pp, &metric));
    }

    // 6. sample_momentum empirical covariance satisfies Cov(S^T p) ~ I (since S^T M^{1/2} = I).
    let n_mc = 4000_usize;
    let mut s_rng = Substream::new(0xD35E_0003, PhaseDomain::Pilot, 1, 0);
    let mut cov_z = vec![0.0_f64; d * d];
    let mut sample = vec![0.0_f64; d];
    let mut wz = vec![0.0_f64; d];
    for _ in 0..n_mc {
        metric.sample_momentum(&mut s_rng, &mut sample);
        metric.apply_whiten_force(&sample, &mut wz);
        for i in 0..d {
            for j in 0..d {
                cov_z[i * d + j] += wz[i] * wz[j];
            }
        }
    }
    let inv_mc = (n_mc as f64).recip();
    for i in 0..d {
        let diag = cov_z[i * d + i] * inv_mc;
        assert!((diag - 1.0).abs() < 0.12, "cov_z[{i},{i}] = {diag}");
        for j in (i + 1)..d {
            let off = (cov_z[i * d + j] * inv_mc).abs();
            assert!(off < 0.10, "cov_z[{i},{j}] = {off}");
        }
    }

    // 7. update_diagonal clears dense factor; invalid Cholesky falls back to diagonal.
    let mut m2 = metric.clone();
    m2.update_diagonal(&inv_mass_diag);
    assert!(!m2.has_dense());
    assert!(m2.is_diagonal());
    let bad = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &[1.0, 2.0]);
    assert!(!bad.has_dense());
    assert!(bad.is_diagonal());
}

#[test]
fn fisher_diagonal_follows_the_units_of_the_parameters() {
    // One coordinate with an sd of 1e-3 (a well-identified coefficient) and one of 1e5.
    // Clamped or shrunk toward 1, the first used to come out 1000 times too large.
    let mut rng = Substream::new(11, PhaseDomain::Pilot, 0, 0);
    let base: Vec<[f64; 2]> = (0..40)
        .map(|_| [rng.normal_f64(), rng.normal_f64()])
        .collect();
    let fit = |unit: [f64; 2]| {
        let pos: Vec<Vec<f64>> = base
            .iter()
            .map(|z| vec![z[0] * unit[0], z[1] * unit[1]])
            .collect();
        let grad: Vec<Vec<f64>> = base
            .iter()
            .map(|z| vec![-z[0] / unit[0], -z[1] / unit[1]])
            .collect();
        let incumbent = [2.0 * unit[0].powi(2), 0.5 * unit[1].powi(2)];
        fit_fisher_diagonal_from_history(&pos, &grad, &incumbent)
    };
    let reference = fit([1.0, 1.0]);
    let scaled = fit([1e-3, 1e5]);
    for (j, unit) in [1e-3_f64, 1e5].into_iter().enumerate() {
        let ratio = scaled[j] / unit.powi(2) / reference[j];
        assert!((ratio - 1.0).abs() < 1e-9, "coordinate {j}: {ratio}");
        assert!((0.5..2.0).contains(&reference[j]));
    }
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
fn fit_dense_fisher_recovers_correlated_d32_and_falls_back_on_isotropic() {
    let d = 32_usize;
    let n = 800_usize;
    let mut rng = Substream::new(0xF154_0032, PhaseDomain::Pilot, 0, 0);

    // Correlated AR(1) covariance Sigma_{ij} = rho^{|i-j|}, rho = 0.85.
    let rho = 0.85_f64;
    let mut sigma = Mat::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            sigma[(i, j)] = rho.powi(i32::try_from(i.abs_diff(j)).unwrap());
        }
    }
    let chol_sigma = sigma.llt(Side::Lower).expect("AR(1) SPD").L().to_owned();
    let inv_chol = {
        let mut m = Mat::zeros(d, d);
        for i in 0..d {
            let inv_d = chol_sigma[(i, i)].recip();
            m[(i, i)] = inv_d;
            for j in 0..i {
                let mut sum = 0.0_f64;
                for k in j..i {
                    sum += chol_sigma[(i, k)] * m[(k, j)];
                }
                m[(i, j)] = -sum * inv_d;
            }
        }
        m
    };
    let mut prec = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        prec.as_mut(),
        faer::Accum::Replace,
        inv_chol.transpose(),
        inv_chol.as_ref(),
        1.0,
        faer::Par::Seq,
    );

    let mut positions = Vec::with_capacity(n);
    let mut grads = Vec::with_capacity(n);
    let mut z = vec![0.0_f64; d];
    for _ in 0..n {
        rng.fill_normal_f64(&mut z);
        let mut q = vec![0.0_f64; d];
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..=i {
                acc += chol_sigma[(i, j)] * z[j];
            }
            q[i] = acc;
        }
        let mut g = vec![0.0_f64; d];
        for i in 0..d {
            let mut acc = 0.0_f64;
            for j in 0..d {
                acc += prec[(i, j)] * q[j];
            }
            g[i] = -acc;
        }
        positions.push(q);
        grads.push(g);
    }

    let diag_ones = vec![1.0_f64; d];
    let dense = LowRankDiagMetric::fit_dense_fisher_from_history(&positions, &grads, &diag_ones);
    assert!(dense.has_dense(), "expected dense SPD factor on AR(1) d=32");

    // Verify preconditioned precision M^{-1} * Prec is much closer to I than raw Prec.
    let mut off_raw = 0.0_f64;
    let mut off_pre = 0.0_f64;
    let mut col = vec![0.0_f64; d];
    let mut pre_col = vec![0.0_f64; d];
    for j in 0..d {
        for i in 0..d {
            col[i] = prec[(i, j)];
        }
        dense.apply_inv_mass(&col, &mut pre_col);
        for i in 0..d {
            let raw_err = if i == j {
                prec[(i, j)] - 1.0
            } else {
                prec[(i, j)]
            };
            let pre_err = if i == j { pre_col[i] - 1.0 } else { pre_col[i] };
            off_raw += raw_err * raw_err;
            off_pre += pre_err * pre_err;
        }
    }
    assert!(
        off_pre < 0.05 * off_raw,
        "expected >20x Frobenius reduction: off_pre={off_pre} vs off_raw={off_raw}"
    );

    // Isotropic Gaussian with plenty of samples should fall back to pure diagonal.
    let n_iso = 6000_usize;
    let mut iso_pos = Vec::with_capacity(n_iso);
    let mut iso_grad = Vec::with_capacity(n_iso);
    for _ in 0..n_iso {
        rng.fill_normal_f64(&mut z);
        let g: Vec<f64> = z.iter().map(|v| -v).collect();
        iso_pos.push(z.clone());
        iso_grad.push(g);
    }
    let iso_diag = fit_fisher_diagonal_from_history(&iso_pos, &iso_grad, &vec![1.0; d]);
    let iso_fit = LowRankDiagMetric::fit_dense_fisher_from_history(&iso_pos, &iso_grad, &iso_diag);
    assert!(
        !iso_fit.has_dense() && iso_fit.is_diagonal(),
        "isotropic d=32 should stay diagonal"
    );
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
fn fit_block_diag_low_rank_with_budget_captures_pairs_d100() {
    let d = 100_usize;
    let n = 400_usize;
    let rho = 0.85_f64;
    let s = (1.0 - rho * rho).sqrt();
    let inv_det = (1.0 - rho * rho).recip();
    let mut rng = Substream::new(0xBD10_0100, PhaseDomain::Pilot, 0, 0);

    let mut positions = Vec::with_capacity(n);
    let mut grads = Vec::with_capacity(n);
    for _ in 0..n {
        let mut q = vec![0.0_f64; d];
        let mut g = vec![0.0_f64; d];
        for pair in 0..5 {
            let i = 2 * pair;
            let j = i + 1;
            let z0 = rng.normal_f64();
            let z1 = rng.normal_f64();
            q[i] = z0;
            q[j] = rho * z0 + s * z1;
            g[i] = -inv_det * (q[i] - rho * q[j]);
            g[j] = -inv_det * (q[j] - rho * q[i]);
        }
        for i in 10..d {
            let z = rng.normal_f64();
            q[i] = z;
            g[i] = -z;
        }
        positions.push(q);
        grads.push(g);
    }

    let inv_mass_diag = fit_fisher_diagonal_from_history(&positions, &grads, &vec![1.0; d]);
    let metric = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
        &positions,
        &grads,
        &inv_mass_diag,
        8,
        0.35,
    );
    assert_eq!(metric.num_blocks(), 5, "expected 5 paired 2x2 blocks");
    for pair in 0..5 {
        let expected = vec![2 * pair, 2 * pair + 1];
        assert!(
            metric.blocks().iter().any(|b| b.indices == expected),
            "missing 2x2 block {expected:?}"
        );
    }
    assert!(metric.rank() <= 8);

    // With max_rank = 0, v06_dplr_rank_budget returns 0 so no low-rank basis is attached.
    let blocks_only = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
        &positions,
        &grads,
        &inv_mass_diag,
        0,
        0.35,
    );
    assert_eq!(blocks_only.num_blocks(), 5);
    assert_eq!(blocks_only.rank(), 0);
}

#[test]
fn from_diag_scales_uses_full_inv_mass_range() {
    let tiny = 1e-8_f64;
    let huge = 1e8_f64;
    let metric = LowRankDiagMetric::from_diag_scales(&[tiny, 1.0, huge]);
    assert!((metric.inv_mass_diag()[0] - tiny * tiny).abs() / (tiny * tiny) < 1e-12);
    assert!((metric.inv_mass_diag()[1] - 1.0).abs() < 1e-12);
    assert!((metric.inv_mass_diag()[2] - huge * huge).abs() / (huge * huge) < 1e-12);
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names
)]
fn plate_shared_block_metric_algebra_and_fit() {
    // K = 3 exchangeable blocks of size m = 4 (dim = 12).
    let dim = 12_usize;
    let blocks = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
    let chol_b = vec![
        1.2, 0.0, 0.0, 0.0, //
        0.3, 0.9, 0.0, 0.0, //
        -0.2, 0.4, 1.1, 0.0, //
        0.1, -0.3, 0.2, 0.8, //
    ];
    let diag: Vec<f64> = (0..dim).map(|i| 0.5 + 0.1 * (i as f64)).collect();
    let metric = LowRankDiagMetric::from_plate_shared_blocks(&diag, blocks.clone(), &chol_b);
    assert!(metric.has_plate());
    assert!(!metric.is_diagonal());

    let p: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.37).sin()).collect();
    let mut v = vec![0.0_f64; dim];
    metric.apply_inv_mass(&p, &mut v);
    let ke = metric.kinetic_energy(&p);
    let ke_ref = 0.5 * simd::dot(&p, &v);
    assert!((ke - ke_ref).abs() < 1e-12, "ke={ke} vs {ke_ref}");

    // Exact inverse: apply_whiten_forward(apply_sqrt_mass_transpose(x)) == x.
    let mut w = vec![0.0_f64; dim];
    let mut back = vec![0.0_f64; dim];
    metric.apply_sqrt_mass_transpose(&p, &mut w);
    metric.apply_whiten_forward(&w, &mut back);
    for (a, b) in back.iter().zip(&p) {
        assert!((a - b).abs() < 1e-11, "roundtrip {a} vs {b}");
    }

    // Exact adjoint: <S x, g> == <x, S^T g>.
    let g: Vec<f64> = (0..dim).map(|i| ((i as f64) * 0.73).cos()).collect();
    let mut sx = vec![0.0_f64; dim];
    let mut stg = vec![0.0_f64; dim];
    metric.apply_whiten_forward(&p, &mut sx);
    metric.apply_whiten_force(&g, &mut stg);
    let lhs = simd::dot(&sx, &g);
    let rhs = simd::dot(&p, &stg);
    assert!((lhs - rhs).abs() < 1e-11, "adjoint {lhs} vs {rhs}");

    // Reversal invariance of U-turn check.
    let pm = p.clone();
    let pp: Vec<f64> = p.iter().map(|x| x * 0.5 + 0.2).collect();
    let rho: Vec<f64> = pm.iter().zip(&pp).map(|(a, b)| a + b).collect();
    let rev_rho: Vec<f64> = rho.iter().map(|x| -x).collect();
    let rev_pm: Vec<f64> = pp.iter().map(|x| -x).collect();
    let rev_pp: Vec<f64> = pm.iter().map(|x| -x).collect();
    assert_eq!(
        no_u_turn_rho(&rho, &pm, &pp, &metric),
        no_u_turn_rho(&rev_rho, &rev_pm, &rev_pp, &metric)
    );

    // Fit plate-shared Fisher block from correlated synthetic samples across all K units.
    let mut rng = Substream::new(2026_1222, PhaseDomain::Pilot, 0, 0);
    let n = 60_usize;
    let mut pos = Vec::with_capacity(n);
    let mut grd = Vec::with_capacity(n);
    let rho_corr = 0.85_f64;
    let s_orth = (1.0 - rho_corr * rho_corr).sqrt();
    for _ in 0..n {
        let mut q = vec![0.0_f64; dim];
        let mut g_vec = vec![0.0_f64; dim];
        for blk in &blocks {
            let z0 = rng.normal_f64();
            let z1 = rng.normal_f64();
            let z2 = rng.normal_f64();
            let z3 = rng.normal_f64();
            let x0 = z0;
            let x1 = rho_corr * z0 + s_orth * z1;
            q[blk[0]] = x0;
            q[blk[1]] = x1;
            q[blk[2]] = z2;
            q[blk[3]] = z3;
            // Exact negative-gradient of N(0, Sigma) with Sigma_{01} = rho_corr.
            let inv_det = (1.0 - rho_corr * rho_corr).recip();
            g_vec[blk[0]] = -(x0 - rho_corr * x1) * inv_det;
            g_vec[blk[1]] = -(x1 - rho_corr * x0) * inv_det;
            g_vec[blk[2]] = -z2;
            g_vec[blk[3]] = -z3;
        }
        pos.push(q);
        grd.push(g_vec);
    }
    let unit = vec![1.0_f64; dim];
    let fitted =
        LowRankDiagMetric::fit_plate_shared_fisher_from_history(&pos, &grd, &unit, &blocks);
    assert!(fitted.has_plate(), "expected fitted plate-shared SPD block");
    let mut e0 = vec![0.0_f64; dim];
    e0[0] = 1.0;
    let mut col0 = vec![0.0_f64; dim];
    fitted.apply_inv_mass(&e0, &mut col0);
    assert!(
        col0[1] > 0.5,
        "expected strong recovered correlation, got {}",
        col0[1]
    );
    assert!(
        col0[4].abs() < 1e-12,
        "blocks must remain strictly decoupled"
    );
}

#[test]
#[allow(clippy::cast_precision_loss)]
fn kinetic_energy_matches_half_dot_vel_all_variants_and_dense_64d_nuts() {
    let mut rng = Substream::new(2026_1226, PhaseDomain::Production, 0, 0);

    let check_metric = |metric: &LowRankDiagMetric, rng: &mut Substream| {
        let dim = metric.dim();
        let mut p = vec![0.0; dim];
        let mut vel = vec![0.0; dim];
        metric.sample_momentum(rng, &mut p);
        metric.apply_inv_mass(&p, &mut vel);
        let ke_dot = 0.5 * simd::dot(&p, &vel);
        let ke_ref = metric.kinetic_energy(&p);
        assert!(
            (ke_dot - ke_ref).abs() <= 1e-11 * (1.0 + ke_ref.abs()),
            "ke_dot={ke_dot} vs ke_ref={ke_ref} (dim={dim})"
        );
    };

    // 1. Diagonal
    let diag_m = LowRankDiagMetric::diagonal(&[0.5, 1.2, 2.3, 0.8, 3.1, 0.4]);
    check_metric(&diag_m, &mut rng);

    // 2. Dense 64D
    let d64 = 64_usize;
    let inv_diag64: Vec<f64> = (0..d64).map(|i| 0.5 + 0.03 * (i as f64)).collect();
    let mut chol64 = vec![0.0; d64 * d64];
    for i in 0..d64 {
        chol64[i * d64 + i] = 1.0 + 0.01 * (i as f64);
        for j in 0..i {
            chol64[i * d64 + j] = 0.02 / (1.0 + (i - j) as f64);
        }
    }
    let dense64 = LowRankDiagMetric::from_dense_cholesky(&inv_diag64, &chol64);
    assert!(dense64.has_dense());
    check_metric(&dense64, &mut rng);

    // 3. Low-rank only
    let u0: Vec<f64> = (0..d64)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 } / (d64 as f64).sqrt())
        .collect();
    let lr_m = LowRankDiagMetric::from_parts(&inv_diag64, vec![u0.clone()], &[4.5]);
    check_metric(&lr_m, &mut rng);

    // 4. Blocks only
    let blk = SpdBlock::from_lower_cholesky(
        vec![0, 1, 2, 3],
        &[
            1.0, 0.0, 0.0, 0.0, 0.3, 0.9, 0.0, 0.0, -0.2, 0.1, 1.1, 0.0, 0.15, -0.25, 0.2, 0.95,
        ],
    )
    .expect("block");
    let blk_m =
        LowRankDiagMetric::from_parts_with_blocks(&inv_diag64, vec![blk.clone()], Vec::new(), &[]);
    check_metric(&blk_m, &mut rng);

    // 5. Blocks + Low-rank (BdLr)
    let bdlr_m =
        LowRankDiagMetric::from_parts_with_blocks(&inv_diag64, vec![blk], vec![u0], &[3.2]);
    check_metric(&bdlr_m, &mut rng);

    // 6. Plate
    let plate_chol = vec![1.0, 0.0, 0.0, 0.25, 0.95, 0.0, -0.15, 0.2, 1.05];
    let plate_blocks = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
    let plate_m =
        LowRankDiagMetric::from_plate_shared_blocks(&inv_diag64[..12], plate_blocks, &plate_chol);
    check_metric(&plate_m, &mut rng);

    // 7. End-to-end 64D dense-metric NUTS & WALNUTS transitions verify exact cached velocity.
    verify_dense_64d_nuts_cached_velocity(&dense64, d64);
}

#[allow(clippy::cast_precision_loss)]
fn verify_dense_64d_nuts_cached_velocity(dense64: &LowRankDiagMetric, d64: usize) {
    for enable_walnuts in [false, true] {
        let mut eval = CountingDiagGaussian {
            prec: vec![1.0; d64],
            evals: 0,
        };
        let cfg = NutsConfig {
            max_tree_depth: 6,
            enable_walnuts_microstep: enable_walnuts,
            walnuts_max_halvings: if enable_walnuts { 2 } else { 0 },
            ..NutsConfig::default()
        };
        let mut theta = vec![0.1; d64];
        let mut grad = vec![0.0; d64];
        let EvalOutcome::Finite(mut lp) = eval.log_density_grad(&theta, &mut grad).unwrap() else {
            panic!("finite");
        };
        eval.evals = 0;
        let mut ws = NutsWorkspace::new(d64, cfg.max_tree_depth);
        let mut tr_rng = Substream::new(2026_1227, PhaseDomain::Production, 0, 0);
        let t0 = std::time::Instant::now();
        for _ in 0..40 {
            let (_, div, _) = nuts_transition(
                &mut eval,
                &mut theta,
                &mut lp,
                &mut grad,
                dense64,
                0.25,
                &cfg,
                &mut tr_rng,
                &mut ws,
            )
            .unwrap();
            assert!(!div, "unexpected divergence (walnuts={enable_walnuts})");
            let mut expected_vel = vec![0.0; d64];
            dense64.apply_inv_mass(ws.pool.p(ws.plus), &mut expected_vel);
            for (a, b) in ws.pool.vel(ws.plus).iter().zip(&expected_vel) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;
        let us_per_eval = elapsed_us / (eval.evals.max(1) as f64);
        eprintln!(
            "dense_64d (walnuts={enable_walnuts}): evals={} total={elapsed_us:.1}us us/eval={us_per_eval:.3}",
            eval.evals
        );
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn spd_fisher_geom_mean_riccati_and_bad_conditions() {
    // Verify M * C_g * M == C_q across d = 1, 2, 64, 65, 100.
    for &d in &[1_usize, 2, 64, 65, 100] {
        let mut rng = Substream::new(
            0xF15E_0001,
            PhaseDomain::Pilot,
            u32::try_from(d).unwrap_or(0),
            0,
        );
        let mut a = Mat::<f64>::zeros(d, d);
        let mut b = Mat::<f64>::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                a[(i, j)] = rng.normal_f64() / (d as f64).sqrt();
                b[(i, j)] = rng.normal_f64() / (d as f64).sqrt();
            }
        }
        let mut c_q = Mat::<f64>::zeros(d, d);
        let mut c_g = Mat::<f64>::zeros(d, d);
        faer::linalg::matmul::matmul(
            c_q.as_mut(),
            faer::Accum::Replace,
            a.transpose(),
            a.as_ref(),
            1.0,
            Par::Seq,
        );
        faer::linalg::matmul::matmul(
            c_g.as_mut(),
            faer::Accum::Replace,
            b.transpose(),
            b.as_ref(),
            1.0,
            Par::Seq,
        );
        for i in 0..d {
            c_q[(i, i)] += 0.5;
            c_g[(i, i)] += 0.5;
        }
        let m = spd_fisher_geom_mean(&c_q, &c_g).expect("geom mean");
        // M must be symmetric, SPD, and satisfy M * C_g * M == C_q.
        assert!(m.llt(Side::Lower).is_ok(), "d={d}: M must be SPD");
        let mut tmp = Mat::<f64>::zeros(d, d);
        let mut prod = Mat::<f64>::zeros(d, d);
        faer::linalg::matmul::matmul(
            tmp.as_mut(),
            faer::Accum::Replace,
            m.as_ref(),
            c_g.as_ref(),
            1.0,
            Par::Seq,
        );
        faer::linalg::matmul::matmul(
            prod.as_mut(),
            faer::Accum::Replace,
            tmp.as_ref(),
            m.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut scale = 1.0_f64;
        let mut max_err = 0.0_f64;
        for i in 0..d {
            for j in 0..d {
                assert_eq!(m[(i, j)].to_bits(), m[(j, i)].to_bits());
                scale = scale.max(c_q[(i, j)].abs());
                max_err = max_err.max((prod[(i, j)] - c_q[(i, j)]).abs());
            }
        }
        assert!(
            max_err / scale < 1e-10,
            "d={d}: Riccati residual {:.3e} >= 1e-10",
            max_err / scale
        );
    }

    // Ill-conditioned C_q and C_g (cond = 1e10, 1e12, 1e14 — exercises both Cholesky & EVD fallback).
    for exp in [10.0_f64, 12.0, 14.0] {
        let d = 8_usize;
        let mut c_q = Mat::<f64>::zeros(d, d);
        let mut c_g = Mat::<f64>::zeros(d, d);
        for i in 0..d {
            let frac = (i as f64) / ((d - 1) as f64);
            c_q[(i, i)] = 10.0_f64.powf(exp * (frac - 0.5));
            c_g[(i, i)] = 10.0_f64.powf(exp * (0.5 - frac));
        }
        let m = spd_fisher_geom_mean(&c_q, &c_g).expect("ill-conditioned geom mean");
        assert!(all_finite_mat(&m), "cond=1e{exp}: non-finite M");
        assert!(m.llt(Side::Lower).is_ok(), "cond=1e{exp}: M must be SPD");
        if exp <= 10.0 {
            // Exact geometric mean of diag(a_i) and diag(b_i^{-1}) is diag(sqrt(a_i / b_i)).
            for i in 0..d {
                let want = (c_q[(i, i)] / c_g[(i, i)]).sqrt();
                let rel = (m[(i, i)] - want).abs() / want.max(1.0);
                assert!(
                    rel < 1e-7,
                    "cond=1e{exp} diag[{i}]: got {} want {want}",
                    m[(i, i)]
                );
            }
        }
    }

    // Near-singular / rank-deficient C_q (zero eigenvalue -> LLT fails -> EVD fallback).
    let mut c_q_sing = Mat::<f64>::zeros(4, 4);
    c_q_sing[(0, 0)] = 2.0;
    c_q_sing[(1, 1)] = 1.0;
    // rows 2, 3 are zero -> singular
    let c_g_id = Mat::<f64>::identity(4, 4);
    let m_sing = spd_fisher_geom_mean(&c_q_sing, &c_g_id).expect("EVD fallback on singular C_q");
    assert!(all_finite_mat(&m_sing));
    assert!(m_sing.llt(Side::Lower).is_ok());

    // Extreme scales (1e-100, 1e100) do not panic and never return non-finite matrices.
    for scale in [1e-100_f64, 1e100_f64] {
        let mut cq = Mat::<f64>::zeros(3, 3);
        let mut cg = Mat::<f64>::zeros(3, 3);
        for i in 0..3 {
            cq[(i, i)] = scale;
            cg[(i, i)] = scale;
        }
        if let Some(m) = spd_fisher_geom_mean(&cq, &cg) {
            assert!(all_finite_mat(&m));
        }
    }

    // NaN / Inf inputs return None cleanly.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut cq = Mat::<f64>::identity(3, 3);
        let cg = Mat::<f64>::identity(3, 3);
        cq[(1, 1)] = bad;
        assert!(spd_fisher_geom_mean(&cq, &cg).is_none());
        assert!(spd_fisher_geom_mean(&cg, &cq).is_none());
    }
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn fit_dense_and_plate_fisher_bad_conditions() {
    // 1. Rank-deficient / tiny-sample histories (n < d) for d = 65 and d = 100.
    for &d in &[65_usize, 100] {
        let diag = vec![1.0_f64; d];
        for n in [0_usize, 1, 5, d / 2, d - 1] {
            let pos: Vec<Vec<f64>> = (0..n)
                .map(|t| (0..d).map(|j| ((t + j) as f64) * 0.01).collect())
                .collect();
            let grad: Vec<Vec<f64>> = pos.iter().map(|q| q.iter().map(|v| -v).collect()).collect();
            let m = LowRankDiagMetric::fit_dense_fisher_from_history(&pos, &grad, &diag);
            let p = vec![1.0_f64; d];
            let mut out = vec![0.0_f64; d];
            m.apply_inv_mass(&p, &mut out);
            assert!(all_finite(&out), "d={d} n={n}: non-finite apply_inv_mass");
            assert!(m.kinetic_energy(&p).is_finite() && m.kinetic_energy(&p) > 0.0);
        }
    }

    // 2. Extreme-scale (1e-100, 1e100) and NaN/Inf history rows degrade safely.
    let d = 8_usize;
    let diag = vec![1.0_f64; d];
    for bad_val in [
        1e-100_f64,
        1e100_f64,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let pos = vec![vec![bad_val; d]; 40];
        let grad = vec![vec![-bad_val; d]; 40];
        let m = LowRankDiagMetric::fit_dense_fisher_from_history(&pos, &grad, &diag);
        let p = vec![1.0_f64; d];
        assert!(m.kinetic_energy(&p).is_finite() && m.kinetic_energy(&p) > 0.0);

        let blocks = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]];
        let mp =
            LowRankDiagMetric::fit_plate_shared_fisher_from_history(&pos, &grad, &diag, &blocks);
        assert!(mp.kinetic_energy(&p).is_finite() && mp.kinetic_energy(&p) > 0.0);
    }

    // 3. DenseSpdFactor::from_lower_cholesky & install_dense accuracy at d = 2, 64, 65, 100.
    for &d in &[2_usize, 64, 65, 100] {
        let mut rng = Substream::new(
            0xD35E_0001,
            PhaseDomain::Pilot,
            u32::try_from(d).unwrap_or(0),
            0,
        );
        let mut l = vec![0.0_f64; d * d];
        for i in 0..d {
            l[i * d + i] = 1.5 + 0.1 * ((i % 5) as f64);
            for j in 0..i {
                l[i * d + j] = 0.05 * rng.normal_f64();
            }
        }
        let df = DenseSpdFactor::from_lower_cholesky(d, &l).expect("valid L");
        // Verify L * L^{-1} = I, where R = chol_mass = L^{-T} => (L^{-1})_{kj} = R_{jk}.
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for k in 0..d {
                    acc += df.chol_inv_mass[i * d + k] * df.chol_mass[j * d + k];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (acc - want).abs() < 1e-11,
                    "d={d} (L * L^-1)[({i},{j})] = {acc} want {want}"
                );
            }
        }
        // Verify install_dense matches D^{1/2} L L^T D^{1/2}.
        let scales: Vec<f64> = (0..d).map(|i| 0.5 + 0.03 * (i as f64)).collect();
        let diag_m: Vec<f64> = scales.iter().map(|s| s * s).collect();
        let metric = LowRankDiagMetric::from_dense_cholesky(&diag_m, &l);
        let p: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut got = vec![0.0_f64; d];
        metric.apply_inv_mass(&p, &mut got);
        // Reference: D^{1/2} L (L^T (D^{1/2} p))
        let sp: Vec<f64> = (0..d).map(|i| scales[i] * p[i]).collect();
        let mut lt_sp = vec![0.0_f64; d];
        for j in 0..d {
            for i in 0..=j {
                lt_sp[i] += l[j * d + i] * sp[j];
            }
        }
        for i in 0..d {
            let mut acc = 0.0;
            for j in 0..=i {
                acc += l[i * d + j] * lt_sp[j];
            }
            let want = scales[i] * acc;
            assert!(
                (got[i] - want).abs() < 1e-11 * want.abs().max(1.0),
                "d={d} install_dense[{i}]: got {} want {want}",
                got[i]
            );
        }
    }

    // Singular / NaN / Inf Cholesky rejected cleanly.
    assert!(DenseSpdFactor::from_lower_cholesky(2, &[1.0, 0.0, 0.0, 0.0]).is_none());
    assert!(DenseSpdFactor::from_lower_cholesky(2, &[f64::NAN, 0.0, 0.0, 1.0]).is_none());
    assert!(DenseSpdFactor::from_lower_cholesky(2, &[1.0, 0.0, f64::INFINITY, 1.0]).is_none());
}

#[test]
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn symmetric_jacobi_eigen_edge_cases_and_repeated_eigenvalues() {
    // Empty and 1x1.
    let (w0, v0) = symmetric_jacobi_eigen(Vec::new(), 0);
    assert_eq!((w0.len(), v0.len()), (0, 0));
    let (w1, v1) = symmetric_jacobi_eigen(vec![-4.5], 1);
    assert_eq!(w1, vec![-4.5]);
    assert_eq!(v1, vec![vec![1.0]]);

    // Random + repeated eigenvalues across r = 2, 8, 16, 31, 32, 48 (crossing r=32 boundary).
    for &r in &[2_usize, 8, 16, 31, 32, 48] {
        let mut rng = Substream::new(
            0xE16E_0001,
            PhaseDomain::Pilot,
            u32::try_from(r).unwrap_or(0),
            0,
        );
        // Build deterministic orthonormal Q via MGS.
        let mut q = vec![0.0_f64; r * r];
        for col in 0..r {
            let mut u: Vec<f64> = (0..r).map(|_| rng.normal_f64()).collect();
            for _ in 0..2 {
                for prev in 0..col {
                    let mut proj = 0.0;
                    for i in 0..r {
                        proj += q[i * r + prev] * u[i];
                    }
                    for i in 0..r {
                        u[i] -= proj * q[i * r + prev];
                    }
                }
            }
            let nrm = norm_sq_slice(&u).sqrt();
            for i in 0..r {
                q[i * r + col] = u[i] / nrm;
            }
        }
        // Repeated eigenvalues including 0 and negative values.
        let mut eigs: Vec<f64> = (0..r)
            .map(|i| match i % 4 {
                0 | 1 => 5.0,
                2 => 0.0,
                _ => -2.5,
            })
            .collect();
        let mut a = vec![0.0_f64; r * r];
        for i in 0..r {
            for j in 0..r {
                let mut acc = 0.0;
                for k in 0..r {
                    acc += q[i * r + k] * eigs[k] * q[j * r + k];
                }
                a[i * r + j] = acc;
            }
        }

        let (vals, vecs) = symmetric_jacobi_eigen(a.clone(), r);
        assert_eq!(vals.len(), r);
        assert_eq!(vecs.len(), r);
        // Must be sorted descending.
        for k in 1..r {
            assert!(vals[k - 1] >= vals[k], "r={r}: not descending at {k}");
        }
        eigs.sort_by(|x, y| y.total_cmp(x));
        for (k, (&got, &want)) in vals.iter().zip(&eigs).enumerate() {
            assert!(
                (got - want).abs() < 1e-11,
                "r={r} repeated eig[{k}]: got={got} want={want}"
            );
        }
        // Verify reconstruction V diag(vals) V^T == A and V^T V == I.
        for i in 0..r {
            for j in 0..r {
                let mut recon = 0.0;
                for k in 0..r {
                    recon += vecs[k][i] * vals[k] * vecs[k][j];
                }
                assert!(
                    (recon - a[i * r + j]).abs() < 1e-11,
                    "r={r} recon({i},{j}): {recon} vs {}",
                    a[i * r + j]
                );
                let ip = simd::dot(&vecs[i], &vecs[j]);
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((ip - want).abs() < 1e-11, "r={r} orth({i},{j})={ip}");
            }
        }
    }

    // Extreme scales (1e-100, 1e100) and NaN/Inf inputs do not panic.
    for scale in [1e-100_f64, 1e100_f64] {
        let mut a = vec![0.0_f64; 16];
        for i in 0..4 {
            a[i * 4 + i] = scale * ((i + 1) as f64);
        }
        let (vals, _) = symmetric_jacobi_eigen(a, 4);
        assert_eq!(vals.len(), 4);
        assert!((vals[0] - 4.0 * scale).abs() <= 1e-11 * scale);
    }
    let (wn, vn) = symmetric_jacobi_eigen(vec![1.0, f64::NAN, f64::NAN, 2.0], 2);
    assert_eq!((wn.len(), vn.len()), (2, 2));
    let (wi, vi) = symmetric_jacobi_eigen(vec![1.0, f64::INFINITY, f64::INFINITY, 2.0], 2);
    assert_eq!((wi.len(), vi.len()), (2, 2));
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
fn fit_block_diag_low_rank_with_budget_has_no_d2048_cliff() {
    // Verify smooth local-band block discovery across the d = 2048 -> 2049 boundary with
    // paired adjacent correlations (0.85 within adjacent pairs) and zero OOM / cliff collapse.
    for &dim in &[2048_usize, 2049_usize] {
        let n = 64_usize;
        let mut rng = Substream::new(0x2048_0001, PhaseDomain::Pilot, dim as u32, 0);
        let mut positions = Vec::with_capacity(n);
        let mut grads = Vec::with_capacity(n);
        let rho = 0.85_f64;
        let s_perp = (1.0 - rho * rho).sqrt();
        let inv_omr2 = 1.0 / (1.0 - rho * rho);
        for _ in 0..n {
            let mut q = vec![0.0_f64; dim];
            let mut g = vec![0.0_f64; dim];
            let mut i = 0;
            while i + 1 < dim {
                let z0 = rng.normal_f64();
                let z1 = rng.normal_f64();
                let x0 = z0;
                let x1 = rho * z0 + s_perp * z1;
                q[i] = x0;
                q[i + 1] = x1;
                g[i] = -inv_omr2 * (x0 - rho * x1);
                g[i + 1] = -inv_omr2 * (x1 - rho * x0);
                i += 2;
            }
            if dim % 2 == 1 {
                let z = rng.normal_f64();
                q[dim - 1] = z;
                g[dim - 1] = -z;
            }
            positions.push(q);
            grads.push(g);
        }
        let diag = vec![1.0_f64; dim];
        let m = LowRankDiagMetric::fit_block_diag_low_rank_with_budget(
            &positions, &grads, &diag, 48, 0.30,
        );
        assert!(
            m.num_blocks() >= dim / 4,
            "dim={dim}: expected banded/tiled block discovery without cliff, got {} blocks",
            m.num_blocks()
        );
        assert!(m.log_det_inv_mass().is_finite());
    }
}
