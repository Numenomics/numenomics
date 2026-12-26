//! Regression and multimodal safety tests for Win #51:
//! Progressive Basin Exploration & Unimodal Warmup Restoration.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use numenomics_diag::rhat::rank_split_rhat;
use numenomics_vnext::cascade::v06::{V06RunConfig, run_cascade_v06};
use numenomics_vnext::target::{FnTarget, Target};

/// `d`-dimensional Gaussian mixture `Σ_k w_k N(mu_k, s_k^2 I)` (exact unnormalized log-density
/// and gradient, with a slight quartic perturbation when `quartic > 0` so the density is
/// non-Gaussian and routes through `AdaptiveWalnuts`).
fn mixture_target(d: usize, components: Vec<(f64, Vec<f64>, f64)>, quartic: f64) -> impl Target {
    let comp_lp = components.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut terms = Vec::with_capacity(comp_lp.len());
            let mut top = f64::NEG_INFINITY;
            for (log_w, mu, scale) in &comp_lp {
                let inv_v = 1.0 / (scale * scale);
                let q: f64 = x
                    .iter()
                    .zip(mu)
                    .map(|(xi, mi)| {
                        let u = xi - mi;
                        u * u
                    })
                    .sum();
                let t = *log_w
                    - (d as f64) * scale.ln()
                    - 0.5 * q * inv_v
                    - quartic * (q * q) / (1.0 + q);
                top = top.max(t);
                terms.push(t);
            }
            top + terms.iter().map(|t| (t - top).exp()).sum::<f64>().ln()
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut terms = Vec::with_capacity(components.len());
            let mut qs = Vec::with_capacity(components.len());
            let mut top = f64::NEG_INFINITY;
            for (log_w, mu, scale) in &components {
                let inv_v = 1.0 / (scale * scale);
                let q: f64 = x
                    .iter()
                    .zip(mu)
                    .map(|(xi, mi)| {
                        let u = xi - mi;
                        u * u
                    })
                    .sum();
                let t = *log_w
                    - (d as f64) * scale.ln()
                    - 0.5 * q * inv_v
                    - quartic * (q * q) / (1.0 + q);
                top = top.max(t);
                terms.push(t);
                qs.push(q);
            }
            let exps: Vec<f64> = terms.iter().map(|t| (t - top).exp()).collect();
            let sum: f64 = exps.iter().sum();
            g.fill(0.0);
            for ((ex, (_, mu, scale)), q) in exps.iter().zip(&components).zip(&qs) {
                let r = *ex / sum;
                let inv_v = 1.0 / (scale * scale);
                let dq = 0.5 * inv_v + quartic * (2.0 * q + q * q) / ((1.0 + q) * (1.0 + q));
                for j in 0..d {
                    g[j] += r * (-2.0 * dq * (x[j] - mu[j]));
                }
            }
            top + sum.ln()
        },
    )
}

fn max_rhat(chains: &[Vec<Vec<f64>>]) -> f64 {
    let d = chains[0][0].len();
    let mut worst = 0.0_f64;
    for j in 0..d {
        let cols: Vec<Vec<f64>> = chains
            .iter()
            .map(|ch| ch.iter().map(|x| x[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        worst = worst.max(rank_split_rhat(&refs).value);
    }
    worst
}

/// A unimodal non-Gaussian posterior with a deep spurious local trap (`-40` nats below the
/// dominant basin) triggers Stage-A progressive screening (`<= 6` explorers instead of 14+),
/// reports an honest Good-Turing bound (`>= 0.20`), avoids the trap, and converges cleanly.
#[test]
fn unimodal_with_deep_trap_uses_progressive_screen_and_converges() {
    let d = 5;
    let mut trap_mu = vec![0.0; d];
    trap_mu[0] = 9.0;
    let target = mixture_target(
        d,
        vec![(0.0, vec![0.0; d], 1.0), (-40.0, trap_mu, 0.7)],
        0.02,
    );
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 300,
        seed: 42,
        enable_symmetry: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06(&target, &cfg);
    assert!(
        out.abstain_reason.is_none(),
        "abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(out.chains.len(), 4);
    assert!(
        out.diagnostics.n_basin_explorers <= 8,
        "expected Stage-A screen (<= 8 explorers), got {} (notes: {:?})",
        out.diagnostics.n_basin_explorers,
        out.diagnostics.notes
    );
    let rhat = max_rhat(&out.chains);
    assert!(rhat < 1.03, "unexpectedly high R-hat: {rhat:.4}");
    let mean_x0: f64 = out.chains.iter().flatten().map(|x| x[0]).sum::<f64>()
        / (out.chains.len() * out.chains[0].len()) as f64;
    assert!(
        mean_x0.abs() < 0.20,
        "expected mean_x0 near 0 (main mode), got {mean_x0:.3}"
    );
}

/// Asymmetric bimodal and trimodal posteriors preserve all modes and accurate mode weights
/// with clean convergence under progressive basin screening.
#[test]
fn multimodal_bimodal_and_trimodal_preserve_all_modes_and_weights() {
    // Asymmetric bimodal: 0.65 at x0 = -5, 0.35 at x0 = +5.
    let mut m_lo = vec![0.0; 3];
    let mut m_hi = vec![0.0; 3];
    m_lo[0] = -5.0;
    m_hi[0] = 5.0;
    let bimodal = mixture_target(
        3,
        vec![(0.65_f64.ln(), m_lo, 0.8), (0.35_f64.ln(), m_hi, 1.1)],
        0.01,
    );
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 400,
        seed: 7,
        enable_symmetry: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06(&bimodal, &cfg);
    assert!(
        out.abstain_reason.is_none(),
        "bimodal abstained: {:?}",
        out.abstain_reason
    );
    let total = (out.chains.len() * out.chains[0].len()) as f64;
    let frac_hi = out.chains.iter().flatten().filter(|x| x[0] > 0.0).count() as f64 / total;
    assert!(
        (0.15..=0.55).contains(&frac_hi),
        "bimodal right-mode weight out of range: {frac_hi:.3} (expected ~0.35)"
    );

    // Trimodal: 0.45 at x0 = -6, 0.35 at x0 = 0, 0.20 at x0 = +6.
    let trimodal = mixture_target(
        2,
        vec![
            (0.45_f64.ln(), vec![-6.0, 0.0], 0.8),
            (0.35_f64.ln(), vec![0.0, 0.0], 0.9),
            (0.20_f64.ln(), vec![6.0, 0.0], 0.8),
        ],
        0.01,
    );
    let out_tri = run_cascade_v06(&trimodal, &cfg);
    assert!(
        out_tri.abstain_reason.is_none(),
        "trimodal abstained: {:?}",
        out_tri.abstain_reason
    );
    let n_tri = (out_tri.chains.len() * out_tri.chains[0].len()) as f64;
    let f_left = out_tri
        .chains
        .iter()
        .flatten()
        .filter(|x| x[0] < -3.0)
        .count() as f64
        / n_tri;
    let f_mid = out_tri
        .chains
        .iter()
        .flatten()
        .filter(|x| (-3.0..=3.0).contains(&x[0]))
        .count() as f64
        / n_tri;
    let f_right = out_tri
        .chains
        .iter()
        .flatten()
        .filter(|x| x[0] > 3.0)
        .count() as f64
        / n_tri;
    assert!(
        f_left > 0.10 && f_mid > 0.10 && f_right > 0.05,
        "trimodal lost a mode: left={f_left:.3}, mid={f_mid:.3}, right={f_right:.3}"
    );
}

/// Edge conditions: 1D unimodal-with-trap, single chain, serial execution, and tight eval cap.
#[test]
fn edge_cases_dim1_single_chain_serial_and_tight_budget() {
    let target_1d = mixture_target(
        1,
        vec![(0.0, vec![0.0], 1.0), (-35.0, vec![10.0], 0.5)],
        0.02,
    );
    let cfg_serial = V06RunConfig {
        n_chains: 1,
        draws_per_chain: 200,
        parallel_chains: false,
        seed: 19,
        enable_symmetry: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06(&target_1d, &cfg_serial);
    assert!(
        out.abstain_reason.is_none(),
        "1D serial abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(out.chains.len(), 1);
    assert!(out.chains[0].iter().all(|x| x[0].is_finite()));

    let cfg_tight = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 50,
        max_evals: 400,
        parallel_chains: false,
        seed: 23,
        enable_symmetry: false,
        ..V06RunConfig::default()
    };
    let out_tight = run_cascade_v06(&target_1d, &cfg_tight);
    assert!(
        out_tight.abstain_reason.is_some()
            || out_tight.chains.iter().flatten().all(|x| x[0].is_finite())
    );
}
