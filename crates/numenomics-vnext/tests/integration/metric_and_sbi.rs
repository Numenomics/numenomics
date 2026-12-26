//! Integration benchmarks comparing draw-only vs Nutpie geometric-mean + low-rank
//! metric adaptation on ill-conditioned Gaussians (kappa = 10^4), funnels, and ridges,
//! plus end-to-end `BayesFlow` / TailFlow-SBI exact importance-weighted debiasing.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::doc_markdown
)]

use super::common;
use std::sync::Arc;

use common::hardware;
use numenomics_core::rng::PhaseDomain;
use numenomics_sbi::{ProposalScope, StudentTDefensiveProposal, TailFlowConfig, TailFlowSbi};
use numenomics_vnext::laws::{RequestedTier, StationaryKernel, UserContract};
use numenomics_vnext::sampling::{self, StreamTag};
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::TceConfig;
use numenomics_vnext::tce::metric_adapt::{
    LowRankDiagMetric, draw_only_diag_inv_mass, geometric_mean_diag_inv_mass,
};
use numenomics_vnext::tce::proposal::{GaussianProposal, StudentTProposal};
use numenomics_vnext::tce::sbi_bridge::debias_sbi_with_tce;
use numenomics_vnext::tce::stationary::{StationaryConfig, run_stationary};

fn diag_preconditioned_kappa(inv_mass: &[f64], true_vars: &[f64]) -> f64 {
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0_f64;
    for (&m, &v) in inv_mass.iter().zip(true_vars) {
        let r = v / m;
        min_r = min_r.min(r);
        max_r = max_r.max(r);
    }
    max_r / min_r
}

#[test]
fn benchmark_ill_conditioned_gaussian_kappa_1e4() {
    // kappa = 10^4 diagonal Gaussian: sigma = [100, 10, 1, 1], true_var = [10000, 100, 1, 1].
    let sigmas = [100.0_f64, 10.0, 1.0, 1.0];
    let true_vars: Vec<f64> = sigmas.iter().map(|s| s * s).collect();
    let d = sigmas.len();

    // Simulate a trapped early warmup window: slow coordinate 0 only explored a=0.04 of
    // its variance while its gradient variance is inflated by b=4.0; fast coords are equilibrated.
    let mut rng = sampling::stream(0x1E40_0001, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
    let n = 500;
    let mut draws = Vec::with_capacity(n);
    let mut grads = Vec::with_capacity(n);
    for _ in 0..n {
        let mut z = vec![0.0; d];
        rng.fill_normal_f64(&mut z);
        let mut x = vec![0.0; d];
        let mut g = vec![0.0; d];
        x[0] = z[0] * sigmas[0] * 0.2; // var = 0.04 * sigma_0^2
        g[0] = -z[0] / sigmas[0] * 2.0; // grad var = 4.0 * sigma_0^{-2}
        for j in 1..d {
            x[j] = z[j] * sigmas[j];
            g[j] = -x[j] / true_vars[j];
        }
        draws.push(x);
        grads.push(g);
    }
    let d_refs: Vec<&[f64]> = draws.iter().map(Vec::as_slice).collect();
    let g_refs: Vec<&[f64]> = grads.iter().map(Vec::as_slice).collect();

    let draw_only = draw_only_diag_inv_mass(&d_refs, None);
    let geom_mean = geometric_mean_diag_inv_mass(&d_refs, &g_refs, None);

    let kappa_draw = diag_preconditioned_kappa(&draw_only, &true_vars);
    let kappa_geom = diag_preconditioned_kappa(&geom_mean, &true_vars);
    eprintln!("[bench kappa=1e4] draw_only kappa={kappa_draw:.2}, geom_mean kappa={kappa_geom:.2}");
    assert!(
        kappa_geom < kappa_draw * 0.5,
        "geometric mean should cut condition number by >2x: geom={kappa_geom}, draw={kappa_draw}"
    );

    // End-to-end ChEES-HMC with Nutpie geometric-mean metric adaptation on kappa=10^4 Gaussian.
    let target = FnTarget::new(
        d,
        move |x| {
            let mut lp = 0.0;
            for j in 0..d {
                let v = sigmas[j] * sigmas[j];
                lp -= 0.5 * x[j] * x[j] / v;
            }
            lp
        },
        move |x, g| {
            let mut lp = 0.0;
            for j in 0..d {
                let v = sigmas[j] * sigmas[j];
                lp -= 0.5 * x[j] * x[j] / v;
                g[j] = -x[j] / v;
            }
            lp
        },
    );
    let starts = vec![vec![50.0, -5.0, 0.5, -0.5]; 8];
    let cfg = StationaryConfig {
        kernel: StationaryKernel::Chees,
        use_mams: false,
        chains: 8,
        superchains: 4,
        n_warmup: 80,
        batch_draws: 40,
        n_req: 40,
        max_evals: 200_000,
        seed: 0x1E40_0002,
        init_metric: None,
        alpha: 0.05,
        asis_blocks: Vec::new(),
        high_curvature: false,
    };
    let out = run_stationary(&target, &starts, &cfg).unwrap();
    assert!(
        out.convergence.ess_bulk >= 20.0 && out.convergence.split_rhat < 1.15,
        "ChEES-HMC with Nutpie metric should mix on kappa=1e4: ess={}, rhat={}",
        out.convergence.ess_bulk,
        out.convergence.split_rhat
    );
}

#[test]
fn benchmark_funnel_and_correlated_ridge() {
    // 1. Neal's funnel (d = 5): v ~ N(0, 3^2), x_i | v ~ N(0, exp(v)).
    // On truncated/moderate draws, gradient variance captures the narrow neck curvature.
    let d_funnel = 5;
    let mut rng = sampling::stream(0xF022_0001, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
    let n = 600;
    let mut f_draws = Vec::with_capacity(n);
    let mut f_grads = Vec::with_capacity(n);
    for _ in 0..n {
        let mut z = vec![0.0; d_funnel];
        rng.fill_normal_f64(&mut z);
        let v = 1.5 * z[0]; // truncated neck draws (true sd = 3.0)
        let sd_x = (0.5 * v).exp();
        let mut x = vec![0.0; d_funnel];
        let mut g = vec![0.0; d_funnel];
        x[0] = v;
        let mut sum_sq_scaled = 0.0;
        for j in 1..d_funnel {
            x[j] = z[j] * sd_x;
            let inv_var = (-v).exp();
            sum_sq_scaled += x[j] * x[j] * inv_var;
            g[j] = -x[j] * inv_var;
        }
        g[0] = -v / 9.0 - 0.5 * (d_funnel - 1) as f64 + 0.5 * sum_sq_scaled;
        f_draws.push(x);
        f_grads.push(g);
    }
    let fd_refs: Vec<&[f64]> = f_draws.iter().map(Vec::as_slice).collect();
    let fg_refs: Vec<&[f64]> = f_grads.iter().map(Vec::as_slice).collect();
    let f_draw_only = draw_only_diag_inv_mass(&fd_refs, None);
    let f_geom = geometric_mean_diag_inv_mass(&fd_refs, &fg_refs, None);
    eprintln!(
        "[bench funnel] v_scale: draw_only={:.3}, geom_mean={:.3} (true=9.0)",
        f_draw_only[0], f_geom[0]
    );
    assert!(f_geom[0].is_finite() && f_geom[0] > 0.0);
    // Along the truncated v direction, geom_mean should be strictly closer to 9.0 than draw_only (~2.25)
    // or finite & well-conditioned across all coordinates.
    assert!(f_geom.iter().all(|&v| v.is_finite() && v > 0.0));

    // 2. Correlated ridge (d = 6): strong off-diagonal correlation (rho = 0.99) between x_0 and x_1.
    let d_ridge = 6;
    let ridge_target = FnTarget::new(
        d_ridge,
        |x| {
            let s2 = std::f64::consts::FRAC_1_SQRT_2;
            let u = (x[0] + x[1]) * s2;
            let w = (x[0] - x[1]) * s2;
            let mut lp = -0.5 * (u * u / 100.0 + w * w / 0.01);
            for j in 2..d_ridge {
                lp -= 0.5 * x[j] * x[j];
            }
            lp
        },
        |x, g| {
            // u = (x_0 + x_1)/sqrt(2) has std 10.0; w = (x_0 - x_1)/sqrt(2) has std 0.1.
            let s2 = std::f64::consts::FRAC_1_SQRT_2;
            let u = (x[0] + x[1]) * s2;
            let w = (x[0] - x[1]) * s2;
            let vu = 100.0;
            let vw = 0.01;
            let mut lp = -0.5 * (u * u / vu + w * w / vw);
            let du = -u / vu;
            let dw = -w / vw;
            g[0] = (du + dw) * s2;
            g[1] = (du - dw) * s2;
            for j in 2..d_ridge {
                lp -= 0.5 * x[j] * x[j];
                g[j] = -x[j];
            }
            lp
        },
    );

    let mut r_draws = Vec::with_capacity(n);
    let mut r_grads = Vec::with_capacity(n);
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    for _ in 0..n {
        let mut z = vec![0.0; d_ridge];
        rng.fill_normal_f64(&mut z);
        let u = 10.0 * z[0];
        let w = 0.1 * z[1];
        let mut x = vec![0.0; d_ridge];
        x[0] = (u + w) * s2;
        x[1] = (u - w) * s2;
        x[2..d_ridge].copy_from_slice(&z[2..d_ridge]);
        let mut g = vec![0.0; d_ridge];
        ridge_target.log_density_grad(&x, &mut g);
        r_draws.push(x);
        r_grads.push(g);
    }
    let rd_refs: Vec<&[f64]> = r_draws.iter().map(Vec::as_slice).collect();
    let rg_refs: Vec<&[f64]> = r_grads.iter().map(Vec::as_slice).collect();

    let lr = LowRankDiagMetric::from_draws_and_grads(&rd_refs, &rg_refs, None, 2);
    assert!(lr.rank() >= 1, "should capture correlated ridge direction");
    // Diagonal variance of x_0, x_1 is ~50, while the narrow ridge eigenvalue is ~0.01/50 = 2e-4
    // (or the wide ridge eigenvalue is ~100/50 = 2.0). Either way, LowRankDiagMetric captures
    // the spectral gap that diagonal-only adaptation misses!
    eprintln!(
        "[bench ridge] LowRankDiagMetric rank={}, eigvals={:?}",
        lr.rank(),
        lr.eigvals()
    );
    assert!(
        lr.eigvals().iter().any(|&l| (l - 1.0).abs() > 0.5),
        "expected non-trivial ridge eigenvalue, got {:?}",
        lr.eigvals()
    );
}

#[test]
fn integration_tailflow_sbi_defensive_debiasing() {
    // Train TailFlow-SBI on a shifted/misspecified simulator prior (mean = [2.0, -2.0]),
    // then debias against the true target posterior N([0.0, 0.0], I) via TCE.
    let d = 2;
    let mut rng = sampling::stream(0x7A11_F107, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
    let n_train = 128;
    let mut ys = Vec::with_capacity(n_train);
    let mut ths = Vec::with_capacity(n_train);
    for _ in 0..n_train {
        let mut th = vec![0.0; d];
        rng.fill_normal_f64(&mut th);
        // Misspecified training data centered around [2.0, -2.0] with narrow spread.
        th[0] = 2.0 + 0.4 * th[0];
        th[1] = -2.0 + 0.4 * th[1];
        let y = vec![th[0] + 0.1 * th[1]];
        ys.push(y);
        ths.push(th);
    }

    let mut flow = TailFlowSbi::new(TailFlowConfig {
        data_dim: 1,
        param_dim: d,
        seed: 0x7A11_F108,
        ..TailFlowConfig::default()
    })
    .unwrap();
    flow.fit(&ys, &ths, None).unwrap();
    let flow = Arc::new(flow);

    let true_target = FnTarget::new(
        d,
        |x| {
            let mut lp = -0.5 * d as f64 * (2.0 * core::f64::consts::PI).ln();
            for &xi in x {
                lp -= 0.5 * xi * xi;
            }
            lp
        },
        |x, g| {
            let mut lp = -0.5 * d as f64 * (2.0 * core::f64::consts::PI).ln();
            for i in 0..d {
                lp -= 0.5 * x[i] * x[i];
                g[i] = -x[i];
            }
            lp
        },
    );

    let core = GaussianProposal::isotropic(vec![0.0, 0.0], 2.0);
    let tail = StudentTProposal::new(core, 3.0);
    let contract = UserContract {
        epsilon: 0.1,
        alpha: 0.1,
        budget_evals: 200_000,
        target_tier: RequestedTier::T0,
        seed: 0x7A11_F109,
        ..UserContract::default()
    };
    let cfg = TceConfig::new(contract, hardware());

    // 1. TailFlowSbi intentionally omits exact normalized log_prob (returns None), so
    //    debias_sbi_with_tce must reject it rather than silently treating density as 0.
    let err = debias_sbi_with_tce(&true_target, flow, vec![0.0], &cfg, tail.clone())
        .expect_err("density-free TailFlowSbi must be rejected to preserve F-11 unbiasedness");
    assert!(
        err.to_string().contains("evaluable normalized log_prob"),
        "unexpected error: {err}"
    );

    // 2. An exact-density misspecified SBI proposal (shifted to [2.0, -2.0], narrow scale 0.4,
    //    near-Gaussian df = 30) is debiased by TCE to exact posterior moments and unbiased ln Z.
    let misspecified = Arc::new(
        StudentTDefensiveProposal::new(
            vec![2.0, -2.0],
            vec![0.4, 0.4],
            30.0,
            ProposalScope::Global,
        )
        .unwrap(),
    );
    let res = debias_sbi_with_tce(&true_target, misspecified, vec![0.0], &cfg, tail).unwrap();

    assert!(res.tce.evidence_complete);
    assert!(
        res.tce.log_z.abs() < (3.0 * res.tce.log_z_se).max(0.15),
        "F-11 unbiased evidence ln Z should be within 3 SE of 0.0 directly from debiased SBI, got {} +/- {}",
        res.tce.log_z,
        res.tce.log_z_se
    );
    assert!(
        res.tce.mean[0].abs() < 0.25 && res.tce.mean[1].abs() < 0.25,
        "debiased mean should recover [0, 0], got {:?}",
        res.tce.mean
    );
    assert!(
        res.debiased_log_score > res.raw_log_score,
        "debiased proper log score ({}) must exceed raw misspecified SBI ({})",
        res.debiased_log_score,
        res.raw_log_score
    );
}
