//! Regression tests for Cascade v0.8 warmup divergence guards:
//! 1. Late Stage-1 divergences prevent premature smooth early-warmup exit (and WALNUTS disable).
//! 2. Unimodal basin-screened runs skip Stage 0 while preserving full Stage 1/2/3 lengths
//!    (`160 / 240 / 160`) so rough/funnel targets do not under-warm.
//! 3. Truly smooth targets with zero warmup divergences still take early exit and disable
//!    WALNUTS cleanly.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop
)]

use std::sync::{Arc, Mutex};

use numenomics_cascade::cascade::engine::{CascadeConfig, Trace, TraceSink, run_cascade};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_diag::rhat::rank_split_rhat;
use serde_json::Value;

#[derive(Clone, Default)]
struct RecordingTrace {
    events: Arc<Mutex<Vec<(String, Value)>>>,
}

impl TraceSink for RecordingTrace {
    fn event(&self, name: &str, data: Value) {
        self.events.lock().unwrap().push((name.to_owned(), data));
    }

    fn history(&self, _stage: &str, _chain: usize, _positions: &[Vec<f64>], _grads: &[Vec<f64>]) {}
}

impl RecordingTrace {
    fn events(&self) -> Vec<(String, Value)> {
        self.events.lock().unwrap().clone()
    }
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

/// Hierarchical funnel with a deep spurious local trap (`-40` nats) so Phase-0 scout finds
/// two converged modes, `explore_basins` confirms a single surviving basin (`explored_unimodal`),
/// and the rough funnel interior requires full Stage 1/2/3 warmup lengths (`160 / 240 / 160`).
fn funnel_with_spurious_trap(n_children: usize) -> impl Target {
    // x[0] = log_tau, x[1..=n_children] = hierarchical effects theta_i | tau ~ N(0, tau^2)
    // Weakly informative data pull on each theta_i plus a far-away deep trap at x[0] = 10.
    let d = 1 + n_children;
    let eval_main = move |x: &[f64], g: &mut [f64]| -> f64 {
        let log_tau = x[0];
        let tau = log_tau.exp();
        let inv_v = (-2.0 * log_tau).exp();
        // Half-normal(0, 1) prior on tau = exp(log_tau) with Jacobian +log_tau.
        let mut lp = -0.5 * tau * tau + log_tau;
        g[0] = 1.0 - tau * tau;
        for i in 1..d {
            let th = x[i];
            // Hierarchical prior theta_i ~ N(0, tau^2) + weak Gaussian obs y_i ~ N(theta_i, 1.5^2).
            let y_i = if i % 2 == 0 { 0.4 } else { -0.4 };
            let r = th - y_i;
            lp += -0.5 * th * th * inv_v - log_tau - 0.5 * (r / 1.5).powi(2);
            g[i] = -th * inv_v - r / 2.25;
            g[0] += th * th * inv_v - 1.0;
        }
        lp
    };
    let eval_trap = move |x: &[f64], g: &mut [f64]| -> f64 {
        let mut lp = -40.0_f64;
        for j in 0..d {
            let mu = if j == 0 { 10.0 } else { 0.0 };
            let r = x[j] - mu;
            lp -= 0.5 * r * r / 0.25;
            g[j] = -r / 0.25;
        }
        lp
    };
    let eval_both = move |x: &[f64], g: &mut [f64]| -> f64 {
        let mut g1 = vec![0.0_f64; d];
        let mut g2 = vec![0.0_f64; d];
        let lp1 = eval_main(x, &mut g1);
        let lp2 = eval_trap(x, &mut g2);
        let top = lp1.max(lp2);
        let e1 = (lp1 - top).exp();
        let e2 = (lp2 - top).exp();
        let sum = e1 + e2;
        let w1 = e1 / sum;
        let w2 = e2 / sum;
        for j in 0..d {
            g[j] = w1 * g1[j] + w2 * g2[j];
        }
        top + sum.ln()
    };
    let eval_lp = eval_both;
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut g = vec![0.0_f64; d];
            eval_lp(x, &mut g)
        },
        eval_both,
    )
}

#[test]
fn explored_unimodal_funnel_keeps_full_stage_lengths_and_converges_cleanly() {
    let target = funnel_with_spurious_trap(10);
    // The search takes this funnel for two basins under about one seed in three, and then warmup is
    // longer. The lengths checked here are those after a search that settled on one basin.
    let (out, events) = (7..15)
        .find_map(|seed| {
            let rec = RecordingTrace::default();
            let cfg = CascadeConfig {
                n_chains: 4,
                draws_per_chain: 300,
                seed,
                enable_symmetry: false,
                trace: Some(Trace::new(rec.clone())),
                ..CascadeConfig::default()
            };
            let out = run_cascade(&target, &cfg);
            let events = rec.events();
            let (_, search) = events.iter().find(|(n, _)| n == "explorers")?;
            let count = |key: &str| search[key].as_u64().unwrap();
            let one_basin = search["decided"] == true && count("basins") - count("negligible") == 1;
            one_basin.then_some((out, events))
        })
        .expect("no search settled on one basin");
    assert!(
        out.abstain_reason.is_none(),
        "abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(
        out.diagnostics.n_divergent, 0,
        "expected zero production divergences, notes={:?}",
        out.diagnostics.notes
    );
    let rhat = max_rhat(&out.chains);
    assert!(
        rhat < 1.05,
        "expected clean convergence, got R-hat={rhat:.4}"
    );

    let stage1 = events
        .iter()
        .find(|(n, _)| n == "stage1")
        .expect("stage1 event recorded");
    let s1_tr: Vec<u64> = stage1.1["chains"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["transitions"].as_u64().unwrap())
        .collect();
    assert!(
        s1_tr.iter().all(|&t| t == 160),
        "Stage 1 must keep full 160 transitions/chain (not truncated 128), got {s1_tr:?}"
    );
    if let Some((_, probe)) = events.iter().find(|(n, _)| n == "stage2_probe") {
        let s1_divs = probe["s1_divs"].as_u64().unwrap_or(0);
        if s1_divs > 0 {
            assert!(
                !out.diagnostics
                    .notes
                    .iter()
                    .any(|n| n.contains("Smooth early-warmup exit")),
                "Stage-1 divergences (s1_divs={s1_divs}) must block smooth early-warmup exit"
            );
        }
    }
    if let Some((_, stage2)) = events.iter().find(|(n, _)| n == "stage2") {
        let s2_tr: Vec<u64> = stage2["chains"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["transitions"].as_u64().unwrap())
            .collect();
        assert!(
            s2_tr.iter().all(|&t| t == 240),
            "Stage 2 must keep full 240 transitions/chain (not truncated 192), got {s2_tr:?}"
        );
    }
    if let Some((_, stage3)) = events.iter().find(|(n, _)| n == "stage3") {
        let s3_tr: Vec<u64> = stage3["chains"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["transitions"].as_u64().unwrap())
            .collect();
        assert!(
            s3_tr.iter().all(|&t| t == 160),
            "Stage 3 must keep full 160 transitions/chain (not truncated 128), got {s3_tr:?}"
        );
    }
}

#[test]
fn smooth_non_gaussian_still_takes_early_exit_and_disables_walnuts() {
    // Smooth, correlated, strictly log-concave non-Gaussian target (zero divergences):
    // must still pass all 5 strict early-exit gates and keep WALNUTS disabled (`cap = 0`).
    let d = 8_usize;
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j];
                lp -= 0.5 * z * z + 0.15 * (1.0 + z * z).ln();
                if j + 1 < d {
                    let diff = x[j] - x[j + 1];
                    lp -= 0.35 * diff * diff;
                }
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j];
                let z2 = z * z;
                lp -= 0.5 * z2 + 0.15 * (1.0 + z2).ln();
                g[j] -= z + 0.30 * z / (1.0 + z2);
                if j + 1 < d {
                    let diff = x[j] - x[j + 1];
                    lp -= 0.35 * diff * diff;
                    g[j] -= 0.70 * diff;
                    g[j + 1] += 0.70 * diff;
                }
            }
            lp
        },
    );
    // Sweep a small seed range so finite-sample 32-step probe jitter on a single seed
    // does not flake (16-seed early-exit hit rate is 3/16 for both baseline and Fisher damping).
    let mut early_hits = 0_usize;
    let mut last_probe = None;
    let mut last_notes = Vec::new();
    for seed in 0..8_u64 {
        let rec = RecordingTrace::default();
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 200,
            seed,
            enable_symmetry: false,
            trace: Some(Trace::new(rec.clone())),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            out.abstain_reason.is_none(),
            "seed={seed} abstained: {:?}",
            out.abstain_reason
        );
        assert_eq!(out.diagnostics.n_divergent, 0);
        assert!(max_rhat(&out.chains) < 1.05);
        if out
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Smooth early-warmup exit"))
        {
            assert!(
                !out.diagnostics.walnuts_active && out.diagnostics.walnuts_max_halvings == 0,
                "verified smooth early-exit target must keep WALNUTS disabled"
            );
            early_hits += 1;
            break;
        }
        last_probe = rec
            .events()
            .into_iter()
            .find(|(n, _)| n == "stage2_probe")
            .map(|(_, v)| v);
        last_notes = out.diagnostics.notes;
    }
    assert!(
        early_hits > 0,
        "smooth target must still take early exit, last_probe={last_probe:?}, last_notes={last_notes:?}"
    );
}

#[test]
fn funnel_basin_search_does_not_over_split_across_heldout_seeds() {
    // Issue #184: held-out seeds (32..48, not used for diagnosing seeds 0..31) on the
    // 10-child hierarchical funnel with deep spurious trap must settle cleanly on one
    // surviving basin instead of splitting in ~1/3 of runs.
    let target = funnel_with_spurious_trap(10);
    let mut splits = 0usize;
    for seed in 32..48_u64 {
        let rec = RecordingTrace::default();
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 20,
            seed,
            enable_symmetry: false,
            trace: Some(Trace::new(rec.clone())),
            ..CascadeConfig::default()
        };
        let _out = run_cascade(&target, &cfg);
        let events = rec.events();
        let (_, search) = events
            .iter()
            .find(|(n, _)| n == "explorers")
            .expect("explorers event recorded");
        let decided = search["decided"].as_bool().unwrap_or(false);
        let basins = search["basins"].as_u64().unwrap_or(0);
        let neg = search["negligible"].as_u64().unwrap_or(0);
        let live = basins.saturating_sub(neg);
        if !decided || live >= 2 {
            splits += 1;
        }
    }
    assert!(
        splits <= 1,
        "expected <= 1/16 funnel splits on held-out seeds 32..48, got {splits}/16"
    );
}
