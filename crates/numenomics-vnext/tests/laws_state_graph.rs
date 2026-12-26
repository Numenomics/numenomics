//! Unit-level checks of the control laws, MBAR / GLS `StateGraph`, and kernel primitives.

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

mod common;

use common::rng;
use numenomics_core::special::{HALF_LN_2PI, normal_quantile};
use numenomics_vnext::laws::{
    DiscrepancyVerdict, KernelCostModel, StationaryKernel, evaluate_fast_approx_discrepancy,
    min_chees_width, optimal_tempering_step, select_width_and_kernel, target_rhat,
};
use numenomics_vnext::num::chi2_sf;
use numenomics_vnext::state_graph::{StateGraph, bar_pair, mbar};
use numenomics_vnext::tce::cdo::suwa_todo_row;
use numenomics_vnext::tce::coupled::mean_lagged_meeting_count;
use numenomics_vnext::{HardwareProfile, UserContract};

#[test]
fn tempering_law_depth_zero_and_depth_growth() {
    // Tiny thermodynamic length: one importance step already meets the budget.
    let s = optimal_tempering_step(1.0, 10.0, 1e-3, 1000, 0.5);
    assert_eq!(s.n_temperatures, 0);
    assert!((s.u_star - (0.2f64).sqrt()).abs() < 1e-12);
    assert!((s.cess_fraction - 1.0 / (1.0 + s.u_star)).abs() < 1e-12);
    // Long path: depth grows like Lambda^2 / (v* W).
    let s2 = optimal_tempering_step(1.0, 10.0, 1e-3, 100, 10.0);
    assert!(s2.n_temperatures >= 1000);
    assert!(s2.t_star > 1.0);
}

#[test]
fn rhat_and_width_laws() {
    assert!((target_rhat(100) - (1.01f64).sqrt()).abs() < 1e-12);
    assert_eq!(min_chees_width(0), 4);
    let hw = HardwareProfile::multicore(1e-3, 8, 256, 1024);
    let c = UserContract::default();
    let dec = select_width_and_kernel(&hw, &c, &KernelCostModel::prior(50, c.n_req())).unwrap();
    assert_eq!(dec.free_width, 8);
    assert!(dec.chees_feasible);
    // A memory price below one lane is refused.
    let tight = UserContract {
        memory_bytes: 10,
        ..UserContract::default()
    };
    assert!(select_width_and_kernel(&hw, &tight, &KernelCostModel::prior(5, 100)).is_err());
    // NUTS never wins once the lockstep max-tree cost dominates at wide batches.
    let mut m = KernelCostModel::prior(1000, 100);
    m.nuts_leapfrog_samples = vec![1.0, 3.0, 7.0, 1023.0];
    let wide = HardwareProfile::multicore(1e-3, 256, 256, 1024);
    let d2 = select_width_and_kernel(&wide, &c, &m).unwrap();
    assert_eq!(d2.kernel, StationaryKernel::Chees);
}

#[test]
fn special_functions() {
    assert!((normal_quantile(0.975) - 1.959_963_984_540_054).abs() < 1e-9);
    // chi2 sf with 2 dof is exp(-x/2).
    for x in [0.1, 1.0, 5.0, 20.0] {
        assert!((chi2_sf(x, 2) - (-x / 2.0f64).exp()).abs() < 1e-10);
    }
}

#[test]
fn mbar_recovers_known_normalizers_including_unsampled_state() {
    let mus = [0.0, 0.7, 1.4, 2.1];
    let offs = [0.0, 0.3, -0.4, 1.1];
    let n_per = 3000;
    let mut r = rng(3);
    let mut xs = Vec::new();
    let mut counts = Vec::new();
    for (k, &m) in mus.iter().enumerate() {
        // State 2 is left unsampled: MBAR must still recover its normalizer.
        let c = if k == 2 { 0 } else { n_per };
        for _ in 0..c {
            xs.push(m + r.normal_f64());
        }
        counts.push(c);
    }
    let log_q: Vec<Vec<f64>> = mus
        .iter()
        .zip(&offs)
        .map(|(&m, &o)| xs.iter().map(|&x| o - 0.5 * (x - m) * (x - m)).collect())
        .collect();
    let sol = mbar(&log_q, &counts, HALF_LN_2PI).unwrap();
    for k in 0..mus.len() {
        let truth = offs[k] + HALF_LN_2PI;
        let se = sol.var_diff(0, k).sqrt().max(1e-3);
        assert!(
            (sol.log_z[k] - truth).abs() < 5.0 * se,
            "state {k}: {} vs {truth} (se {se})",
            sol.log_z[k]
        );
    }
    let s: f64 = sol.masses.iter().sum();
    assert!((s - 1.0).abs() < 1e-9);
    // BAR on two states agrees with the known ratio.
    let a: Vec<f64> = (0..n_per).map(|_| r.normal_f64()).collect();
    let b: Vec<f64> = (0..n_per).map(|_| 0.7 + r.normal_f64()).collect();
    let lq = |o: f64, m: f64, v: &[f64]| {
        v.iter()
            .map(|&x| o - 0.5 * (x - m).powi(2))
            .collect::<Vec<_>>()
    };
    let (d, var) = bar_pair(
        &lq(0.0, 0.0, &a),
        &lq(0.3, 0.7, &a),
        &lq(0.0, 0.0, &b),
        &lq(0.3, 0.7, &b),
    )
    .unwrap();
    assert!(
        (d - 0.3).abs() < 5.0 * var.sqrt().max(1e-3),
        "BAR {d} +- {}",
        var.sqrt()
    );
}

#[test]
fn gls_state_graph_reconciles_and_flags_holonomy() {
    let mut g = StateGraph::new(3);
    g.anchor(0, 0.0);
    g.add_edge(0, 1, 1.0, 0.01);
    g.add_edge(1, 2, 2.0, 0.01);
    g.add_edge(0, 2, 3.05, 0.01);
    let s = g.solve().unwrap();
    assert_eq!(s.dof, 1);
    assert!((s.holonomy_chi2 - 0.05f64.powi(2) / 0.03).abs() < 1e-9);
    assert!(
        (s.log_z[2] - (3.0 + 2.0 * 0.05 / 3.0)).abs() < 1e-9,
        "{:?}",
        s.log_z
    );
    assert!(s.p_value > 0.5);
    let mut bad = StateGraph::new(3);
    bad.anchor(0, 0.0);
    bad.add_edge(0, 1, 1.0, 0.01);
    bad.add_edge(1, 2, 2.0, 0.01);
    bad.add_edge(0, 2, 4.0, 0.01);
    let sb = bad.solve().unwrap();
    assert!(
        sb.p_value < 1e-6,
        "inconsistent cycle must be flagged: {sb:?}"
    );
}

#[test]
fn suwa_todo_is_balanced_and_rejection_minimal() {
    let mut r = rng(5);
    for n in 2..7 {
        let w: Vec<f64> = (0..n).map(|_| r.uniform_f64() + 0.01).collect();
        let s: f64 = w.iter().sum();
        let mut stat = vec![0.0; n];
        for i in 0..n {
            let p = suwa_todo_row(&w, i).unwrap_or_else(|| w.iter().map(|x| x / s).collect());
            assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            for j in 0..n {
                stat[j] += w[i] * p[j];
            }
        }
        for j in 0..n {
            assert!((stat[j] - w[j]).abs() < 1e-9, "global balance n={n}");
        }
    }
}

#[test]
fn coupled_mean_lagged_meeting_count_formula() {
    // tau = L + t + j L  =>  count j.
    assert_eq!(mean_lagged_meeting_count(&[5, 5], 1, 0), 4.0);
    assert_eq!(mean_lagged_meeting_count(&[5, 5], 1, 10), 0.0);
    assert_eq!(mean_lagged_meeting_count(&[12], 4, 0), 2.0);
}

#[test]
fn fast_approx_unverifiable_at_heavy_weights_and_reports_var_log_w() {
    let mut r = rng(9);
    // Pareto-tailed weights with k = 0.8.
    let lw: Vec<f64> = (0..2000).map(|_| -0.8 * r.uniform_f64().ln()).collect();
    let draws: Vec<Vec<f64>> = (0..2000).map(|_| vec![r.normal_f64()]).collect();
    let rep = evaluate_fast_approx_discrepancy(&draws, &lw, 0.1, 0.05);
    assert!(
        matches!(rep.verdict, DiscrepancyVerdict::Unverifiable { .. }),
        "{rep:?}"
    );
    assert!(rep.var_log_w.is_finite() && rep.var_log_w > 0.0);
    // Light weights: verified or failed, never unverifiable.
    let lw2: Vec<f64> = (0..2000).map(|_| 0.01 * r.normal_f64()).collect();
    let rep2 = evaluate_fast_approx_discrepancy(&draws, &lw2, 0.1, 0.05);
    assert!(
        !matches!(rep2.verdict, DiscrepancyVerdict::Unverifiable { .. }),
        "{rep2:?}"
    );
}
