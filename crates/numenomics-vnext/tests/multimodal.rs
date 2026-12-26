//! Multimodal target through the TCE: mode weights, `ln Z` within 2 SE, `StateGraph` holonomy
//! calibration, and `T0` `L`-lag coupled HMC (unbiased expectation and meeting counts).

#![allow(clippy::cast_precision_loss)]

mod common;

use std::sync::Arc;

use common::hardware;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_vnext::UserContract;
use numenomics_vnext::laws::RequestedTier;
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::tce::{Readout, TceConfig, run_tce};

/// `|x - (m, 0)|^2 / 2`.
fn half_sq(x: &[f64], m: f64) -> f64 {
    let u = x[0] - m;
    0.5 * u * u + 0.5 * x[1] * x[1]
}

/// `Z * [0.3 N(m_-, I) + 0.7 N(m_+, I)]` in 2-D, `ln Z = 1.5`, modes at `x0 = -/+ 2`.
fn bimodal() -> impl Target {
    const LZ: f64 = 1.5;
    let lp = |x: &[f64]| {
        let a = 0.3f64.ln() - half_sq(x, -2.0);
        let b = 0.7f64.ln() - half_sq(x, 2.0);
        LZ + log_sum_exp(&[a, b]) - 2.0 * HALF_LN_2PI
    };
    let g = move |x: &[f64], gr: &mut [f64]| {
        let a = 0.3f64.ln() - half_sq(x, -2.0);
        let b = 0.7f64.ln() - half_sq(x, 2.0);
        let l = log_sum_exp(&[a, b]);
        let (ra, rb) = ((a - l).exp(), (b - l).exp());
        gr[0] = ra * (-(x[0] + 2.0)) + rb * (-(x[0] - 2.0));
        gr[1] = -x[1];
        LZ + l - 2.0 * HALF_LN_2PI
    };
    FnTarget::new(2, lp, g).with_normalization(NormalizationProvenance::Exact)
}

#[test]
fn multimodal_tce_stategraph_and_coupled_hmc() {
    let t = bimodal();
    let contract = UserContract {
        // A 2-D target is cheap: n_req = 400 in both profiles keeps the checks statistical.
        epsilon: 0.05,
        target_tier: RequestedTier::T0,
        seed: 404,
        ..UserContract::default()
    };
    let mut cfg = TceConfig::new(contract, hardware());
    cfg.force_depth = Some(1);
    let out = run_tce(&t, &cfg).unwrap();
    // ln Z within 2 SE (plus a small floor for the SE estimate itself).
    let se = out.log_z_se.max(0.02);
    assert!(
        (out.log_z - 1.5).abs() < 2.0 * se + 0.05,
        "ln Z {} +- {}",
        out.log_z,
        out.log_z_se
    );
    // Mode weights from the SMC particles of the production islands.
    let parts: Vec<&[f64]> = out
        .smc_runs
        .iter()
        .flat_map(|r| r.particles.iter().map(|p| p.x.as_slice()))
        .collect();
    let w_plus = parts.iter().filter(|x| x[0] > 0.0).count() as f64 / parts.len() as f64;
    // P(x0 > 0) = 0.7 Phi(2) + 0.3 Phi(-2).
    let truth = 0.7 * 0.977_249_868 + 0.3 * 0.022_750_132;
    // Mode membership is fixed along a waste-free chain: the effective count is the number
    // of resampled ancestors (`N / P`).
    let n_eff = parts.len() as f64 / numenomics_vnext::tce::WASTE_FREE_STEPS as f64;
    let tol_w = 4.0 * (truth * (1.0 - truth) / n_eff).sqrt() + 0.02;
    assert!(
        (w_plus - truth).abs() < tol_w,
        "mode weight {w_plus} vs {truth} (tol {tol_w})"
    );
    assert!(out.evidence_complete);
    // The *public* readout carries the same mode masses.
    let w_pub = out.draws.iter().filter(|x| x[0] > 0.0).count() as f64 / out.draws.len() as f64;
    assert!(
        (w_pub - truth).abs() < tol_w,
        "public mode weight {w_pub} vs {truth} ({:?}, tol {tol_w})",
        out.readout
    );
    assert!(out.readout != Readout::Stationary || out.stationary_consistent == Some(true));
    // StateGraph: holonomy chi^2 calibrated (not rejected at a strict level).
    let gls = out.gls.as_ref().expect("state graph");
    assert!(gls.dof >= 1);
    assert!(
        gls.p_value > 1e-3,
        "holonomy p = {} (chi2 {}, dof {})",
        gls.p_value,
        gls.holonomy_chi2,
        gls.dof
    );
    let mbar = out.mbar.as_ref().expect("MBAR over rungs");
    let k_last = mbar.n_states() - 1;
    let lz_mbar = mbar.log_z[k_last];
    let se_mbar = mbar.var_diff(0, k_last).sqrt();
    assert!(
        (lz_mbar - 1.5).abs() < 4.0 * se_mbar + 0.15,
        "MBAR ln Z {lz_mbar} +- {se_mbar} over {} rungs",
        k_last + 1
    );
    // T0 coupled HMC: unbiased E[x0] = 0.7*2 - 0.3*2 = 0.8 and decreasing meeting counts.
    let c = out.coupled.as_ref().expect("coupled HMC");
    assert!(c.complete(), "censored pairs: {}", c.n_censored);
    let z = 3.0;
    assert!(
        (c.mean[0] - 0.8).abs() < z * c.mean_se[0] + 0.05,
        "E[x0] {} +- {}",
        c.mean[0],
        c.mean_se[0]
    );
    assert!((c.mean[1]).abs() < z * c.mean_se[1] + 0.05);
    let initial = c.mean_lagged_meeting_count(0).unwrap();
    let late = c
        .mean_lagged_meeting_count(c.meeting_times.iter().copied().max().unwrap_or(0))
        .unwrap();
    assert!(late <= initial && late == 0.0);
    let _ = Arc::new(0);
}

/// `0.3 N((-5, 0), I) + 0.7 N((5, 0), I)`, `ln Z = 0` (barrier `e^{-12.5}`: HMC never crosses).
fn separated() -> impl Target {
    let parts = |x: &[f64]| {
        [
            0.3f64.ln() - half_sq(x, -5.0),
            0.7f64.ln() - half_sq(x, 5.0),
        ]
    };
    let lp = move |x: &[f64]| log_sum_exp(&parts(x)) - 2.0 * HALF_LN_2PI;
    let g = move |x: &[f64], gr: &mut [f64]| {
        let [a, b] = parts(x);
        let l = log_sum_exp(&[a, b]);
        let (ra, rb) = ((a - l).exp(), (b - l).exp());
        gr[0] = ra * (-(x[0] + 5.0)) + rb * (-(x[0] - 5.0));
        gr[1] = -x[1];
        l - 2.0 * HALF_LN_2PI
    };
    FnTarget::new(2, lp, g).with_normalization(NormalizationProvenance::Exact)
}

/// S4: stationary chains seeded from a few ensemble rows stay in their basins; the public
/// draws and means must still carry the SMC ensemble's mode masses (0.3 / 0.7), not the seed
/// allocation.
#[test]
fn separated_modes_public_readout_keeps_mode_masses() {
    let contract = UserContract {
        epsilon: 0.05,
        // Stuck chains never pass nested R-hat: cap the continuation's budget.
        budget_evals: 300_000,
        seed: 405,
        ..UserContract::default()
    };
    let mut cfg = TceConfig::new(contract, hardware());
    cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![0.0, 0.0], 5.0)));
    cfg.force_depth = Some(1);
    let out = run_tce(&separated(), &cfg).unwrap();
    assert!(out.evidence_complete);
    let n_eff = (out
        .smc_runs
        .iter()
        .map(|r| r.particles.len())
        .sum::<usize>()
        / numenomics_vnext::tce::WASTE_FREE_STEPS) as f64;
    let tol = 4.0 * (0.21 / n_eff).sqrt() + 0.02;
    let w_smc = out
        .smc_runs
        .iter()
        .flat_map(|r| r.particles.iter())
        .filter(|p| p.x[0] > 0.0)
        .count() as f64
        / (n_eff * numenomics_vnext::tce::WASTE_FREE_STEPS as f64);
    assert!(
        (w_smc - 0.7).abs() < tol,
        "SMC mode weight {w_smc} (tol {tol})"
    );
    let w_pub = out.draws.iter().filter(|x| x[0] > 0.0).count() as f64 / out.draws.len() as f64;
    assert!(
        (w_pub - 0.7).abs() < tol,
        "public mode weight {w_pub} ({:?}, consistent {:?}, tol {tol})",
        out.readout,
        out.stationary_consistent
    );
    // E[x0] = 0.7 * 5 - 0.3 * 5 = 2; sd(x0) = sqrt(1 + 100 * 0.21).
    let tol_m = 4.0 * (22.0 / n_eff).sqrt() + 0.05;
    assert!(
        (out.mean[0] - 2.0).abs() < tol_m,
        "public mean {} (tol {tol_m})",
        out.mean[0]
    );
    assert!(out.readout != Readout::Stationary || out.stationary_consistent == Some(true));
}
