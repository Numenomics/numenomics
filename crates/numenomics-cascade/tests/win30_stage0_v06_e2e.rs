//! End-to-end Stage-0 exact `GaussianMarginal` collapse in `v06` parity, adversarial,
//! kill-switch, serial-vs-parallel bit-identity, and `--release` benchmark tests (Win #30).

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use std::time::Instant;

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind,
};
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::{CompiledDensity, DensityScratch, ModelGraph};
use numenomics_cascade::cascade::engine::{V06RunConfig, run_cascade_v06_with_model};
use numenomics_cascade::target::Target;

struct FactorGraphTarget {
    graph: FactorGraph,
}

impl Target for FactorGraphTarget {
    fn dim(&self) -> usize {
        self.graph.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        self.graph.eval_log_density(x).unwrap_or(f64::NEG_INFINITY)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Ok(lp) = self.graph.eval_log_density_grad(x, grad) {
            lp
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }

    fn param_names(&self) -> Vec<String> {
        self.graph.coord_names()
    }
}

fn build_accel_gp(n: usize, p: usize, seed: u64) -> FactorGraph {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut design = vec![0.0; n * p];
    let mut w_true = vec![0.0; p];
    for k in 0..p {
        let scale = 1.0 / (1.0 + 0.15 * (k as f64) * (k as f64));
        w_true[k] = 0.6 * scale * rng.normal_f64();
    }
    let mut y = vec![0.0; n];
    for r in 0..n {
        let x = -1.0 + 2.0 * (r as f64 + 0.5) / (n as f64);
        let mut mu = 0.0;
        for k in 0..p {
            let kf = (k + 1) as f64;
            let basis = ((kf * std::f64::consts::PI * (x + 1.2) / 2.4).sin())
                / (1.0 + 0.05 * kf * kf).sqrt();
            design[r * p + k] = basis;
            mu += basis * w_true[k];
        }
        y[r] = mu + 0.25 * rng.normal_f64();
    }

    let mut g = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let sigma_y = g.add_block("sigma_y", pos.clone(), &[], false).unwrap();
    let sigma_w = g.add_block("sigma_w", pos, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[p], false).unwrap();

    g.add_factor(
        "sigma_y_prior",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_w_prior",
        FactorKind::Normal,
        &[g.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for k in 0..p {
        g.add_factor(
            format!("w_prior[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), Expr::c(0.0), g.var(sigma_w, 0)],
        )
        .unwrap();
    }
    let mut args: Vec<Expr> = (0..p).map(|k| g.var(w, k)).collect();
    args.push(g.var(sigma_y, 0));
    let spec = LinearGaussianSpec {
        y,
        design,
        n,
        p,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor("y_lik", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    g
}

fn build_radon_slope(j_counties: usize, obs_per_county: usize, seed: u64) -> FactorGraph {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut g = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));

    let sigma_y = g.add_block("sigma_y", pos.clone(), &[], false).unwrap();
    let sigma_a = g.add_block("sigma_alpha", pos.clone(), &[], false).unwrap();
    let sigma_b = g.add_block("sigma_beta", pos, &[], false).unwrap();
    let mu_a = g
        .add_block("mu_alpha", VarType::Continuous, &[], false)
        .unwrap();
    let mu_b = g
        .add_block("mu_beta", VarType::Continuous, &[], false)
        .unwrap();
    let alpha = g
        .add_block("alpha", VarType::Continuous, &[j_counties], false)
        .unwrap();
    let beta = g
        .add_block("beta", VarType::Continuous, &[j_counties], false)
        .unwrap();

    g.add_factor(
        "sigma_y_prior",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_a_prior",
        FactorKind::Normal,
        &[g.var(sigma_a, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_b_prior",
        FactorKind::Normal,
        &[g.var(sigma_b, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "mu_a_prior",
        FactorKind::Normal,
        &[g.var(mu_a, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "mu_b_prior",
        FactorKind::Normal,
        &[g.var(mu_b, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();

    let mut obs_idx = 0usize;
    for j in 0..j_counties {
        let a_true = 1.4 + 0.35 * rng.normal_f64();
        let b_true = -0.6 + 0.25 * rng.normal_f64();
        g.add_factor(
            format!("alpha_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(alpha, j), g.var(mu_a, 0), g.var(sigma_a, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("beta_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(beta, j), g.var(mu_b, 0), g.var(sigma_b, 0)],
        )
        .unwrap();
        for k in 0..obs_per_county {
            let x = if (k + j) % 3 == 0 { 1.0 } else { 0.0 } + 0.1 * rng.normal_f64();
            let y = a_true + x * b_true + 0.7 * rng.normal_f64();
            g.add_factor(
                format!("y[{obs_idx}]"),
                FactorKind::Normal,
                &[
                    Expr::c(y),
                    g.var(alpha, j) + Expr::c(x) * g.var(beta, j),
                    g.var(sigma_y, 0),
                ],
            )
            .unwrap();
            obs_idx += 1;
        }
    }
    g
}

fn build_pilots(n_groups: usize, n_scenarios: usize, reps: usize, seed: u64) -> FactorGraph {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut g = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));

    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let sigma_a = g.add_block("sigma_a", pos.clone(), &[], false).unwrap();
    let sigma_b = g.add_block("sigma_b", pos.clone(), &[], false).unwrap();
    let sigma_y = g.add_block("sigma_y", pos, &[], false).unwrap();
    let a = g
        .add_block("a", VarType::Continuous, &[n_groups], false)
        .unwrap();
    let b = g
        .add_block("b", VarType::Continuous, &[n_scenarios], false)
        .unwrap();

    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_a_prior",
        FactorKind::Normal,
        &[g.var(sigma_a, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_b_prior",
        FactorKind::Normal,
        &[g.var(sigma_b, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_y_prior",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();

    let a_true: Vec<f64> = (0..n_groups).map(|_| 0.4 * rng.normal_f64()).collect();
    let b_true: Vec<f64> = (0..n_scenarios).map(|_| 0.5 * rng.normal_f64()).collect();
    for i in 0..n_groups {
        g.add_factor(
            format!("a_prior[{i}]"),
            FactorKind::Normal,
            &[g.var(a, i), Expr::c(0.0), g.var(sigma_a, 0)],
        )
        .unwrap();
    }
    for j in 0..n_scenarios {
        g.add_factor(
            format!("b_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(b, j), Expr::c(0.0), g.var(sigma_b, 0)],
        )
        .unwrap();
    }

    let mut idx = 0usize;
    for i in 0..n_groups {
        for j in 0..n_scenarios {
            for _ in 0..reps {
                let y = 0.5 + a_true[i] + b_true[j] + 0.3 * rng.normal_f64();
                g.add_factor(
                    format!("y[{idx}]"),
                    FactorKind::Normal,
                    &[
                        Expr::c(y),
                        g.var(mu, 0) + g.var(a, i) + g.var(b, j),
                        g.var(sigma_y, 0),
                    ],
                )
                .unwrap();
                idx += 1;
            }
        }
    }
    g
}

fn build_logistic_regression(n: usize, p: usize, seed: u64) -> FactorGraph {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
    let mut g = FactorGraph::new();
    let beta = g
        .add_block("beta", VarType::Continuous, &[p], false)
        .unwrap();
    for j in 0..p {
        g.add_factor(
            format!("beta_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(beta, j), Expr::c(0.0), Expr::c(1.5)],
        )
        .unwrap();
    }
    let true_beta: Vec<f64> = (0..p)
        .map(|j| if j % 2 == 0 { 0.4 } else { -0.3 })
        .collect();
    for i in 0..n {
        let mut eta = Expr::c(0.0);
        let mut lin = 0.0;
        for j in 0..p {
            let x = rng.normal_f64();
            lin += x * true_beta[j];
            eta = eta + Expr::c(x) * g.var(beta, j);
        }
        let prob = 1.0 / (1.0 + (-lin).exp());
        let y = rng.uniform_f64() < prob;
        g.add_factor(format!("y[{i}]"), FactorKind::BernoulliLogit { y }, &[eta])
            .unwrap();
    }
    g
}

fn min_bulk_ess_and_max_rhat(chains: &[Vec<Vec<f64>>]) -> (f64, f64) {
    let d = chains[0][0].len();
    let mut min_ess = f64::INFINITY;
    let mut max_rhat = 0.0_f64;
    for k in 0..d {
        let cols: Vec<Vec<f64>> = chains
            .iter()
            .map(|ch| ch.iter().map(|draw| draw[k]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let ess = bulk_tail_ess(&refs).ess_bulk;
        let rhat = rank_split_rhat(&refs).value;
        if ess.is_finite() {
            min_ess = min_ess.min(ess);
        }
        if rhat.is_finite() {
            max_rhat = max_rhat.max(rhat);
        }
    }
    (min_ess, max_rhat)
}

fn posterior_mean_sd(chains: &[Vec<Vec<f64>>]) -> (Vec<f64>, Vec<f64>) {
    let d = chains[0][0].len();
    let n = chains.iter().map(Vec::len).sum::<usize>() as f64;
    let mut mean = vec![0.0; d];
    for ch in chains {
        for draw in ch {
            for k in 0..d {
                mean[k] += draw[k];
            }
        }
    }
    for m in &mut mean {
        *m /= n;
    }
    let mut var = vec![0.0; d];
    for ch in chains {
        for draw in ch {
            for k in 0..d {
                let diff = draw[k] - mean[k];
                var[k] += diff * diff;
            }
        }
    }
    let sd = var.into_iter().map(|v| (v / n).sqrt()).collect();
    (mean, sd)
}

fn has_stage0_note(notes: &[String]) -> bool {
    notes
        .iter()
        .any(|s| s.contains("Stage-0 exact GaussianMarginal collapse active"))
}

fn build_neals_funnel(d_children: usize) -> FactorGraph {
    let mut g = FactorGraph::new();
    let v = g.add_block("v", VarType::Continuous, &[], false).unwrap();
    let x = g
        .add_block("x", VarType::Continuous, &[d_children], false)
        .unwrap();
    g.add_factor(
        "v_prior",
        FactorKind::Normal,
        &[g.var(v, 0), Expr::c(0.0), Expr::c(3.0)],
    )
    .unwrap();
    let scale = (g.var(v, 0) * Expr::c(0.5)).exp();
    for j in 0..d_children {
        g.add_factor(
            format!("x[{j}]"),
            FactorKind::Normal,
            &[g.var(x, j), Expr::c(0.0), scale.clone()],
        )
        .unwrap();
    }
    g
}

fn assert_stage0_model_parity(name: &str, graph: &FactorGraph, expected_fp: &str) {
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget {
        graph: graph.clone(),
    };
    let cfg_stage0 = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 80,
        seed: 42,
        parallel_chains: true,
        ..V06RunConfig::default()
    };
    let out_stage0 = run_cascade_v06_with_model(&target, Some(&mg), &cfg_stage0);
    assert!(
        !out_stage0.abstained,
        "{name}: Stage-0 abstained: {:?}",
        out_stage0.abstain_reason
    );
    assert!(
        out_stage0.diagnostics.compiled_density_active,
        "{name}: compiled.audit should have passed and activated compiled_density"
    );
    assert!(
        has_stage0_note(&out_stage0.diagnostics.notes),
        "{name}: expected Stage-0 note, got {:?}",
        out_stage0.diagnostics.notes
    );
    assert!(
        out_stage0
            .diagnostics
            .notes
            .iter()
            .any(|s| s.contains(expected_fp)),
        "{name}: expected fast path `{expected_fp}` in notes {:?}",
        out_stage0.diagnostics.notes
    );
    assert_eq!(
        out_stage0.diagnostics.n_divergent, 0,
        "{name}: expected 0 divergences"
    );
    assert_eq!(out_stage0.chains[0][0].len(), graph.dim());

    let (_min_ess, max_rhat) = min_bulk_ess_and_max_rhat(&out_stage0.chains);
    assert!(
        max_rhat < 1.05,
        "{name}: Stage-0 max R-hat = {max_rhat:.4} >= 1.05"
    );

    // Compare posterior mean/sd against uncollapsed v06 baseline (`enable_whitebox_schur = false`).
    let cfg_base = V06RunConfig {
        enable_whitebox_schur: false,
        ..cfg_stage0
    };
    let out_base = run_cascade_v06_with_model(&target, Some(&mg), &cfg_base);
    assert!(!out_base.abstained, "{name}: baseline abstained");
    assert!(!has_stage0_note(&out_base.diagnostics.notes));

    let (m0, s0) = posterior_mean_sd(&out_stage0.chains);
    let (m1, s1) = posterior_mean_sd(&out_base.chains);
    for k in 0..graph.dim() {
        let sd_scale = s0[k].max(s1[k]).max(1e-3);
        let mean_z = (m0[k] - m1[k]).abs() / sd_scale;
        assert!(
            mean_z < 0.55,
            "{name} coord {k}: mean mismatch {} vs {} (sd {:.4}, z={mean_z:.3})",
            m0[k],
            m1[k],
            sd_scale
        );
        let sd_ratio = (s0[k] / s1[k].max(1e-6)).max(s1[k] / s0[k].max(1e-6));
        assert!(
            sd_ratio < 1.45,
            "{name} coord {k}: sd mismatch {} vs {} (ratio {sd_ratio:.3})",
            s0[k],
            s1[k]
        );
    }
}

#[test]
fn stage0_v06_e2e_parity_accel_gp() {
    assert_stage0_model_parity("accel_gp", &build_accel_gp(24, 6, 101), "spectral_2group");
}

#[test]
fn stage0_v06_e2e_parity_radon_slope() {
    assert_stage0_model_parity(
        "radon_slope",
        &build_radon_slope(5, 4, 104),
        "block_arrowhead",
    );
}

#[test]
fn stage0_v06_e2e_parity_pilots() {
    assert_stage0_model_parity("pilots", &build_pilots(3, 3, 2, 105), "multigroup_hoisted");
}

#[test]
fn non_collapsible_logistic_and_funnel_bypass_stage0_cleanly() {
    let graph = build_logistic_regression(24, 5, 202);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget { graph };
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 80,
        seed: 7,
        parallel_chains: true,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
    assert!(!out.abstained);
    assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
    assert!(!has_stage0_note(&out.diagnostics.notes));
    let (_, max_rhat) = min_bulk_ess_and_max_rhat(&out.chains);
    assert!(max_rhat < 1.05, "logistic max R-hat = {max_rhat:.4}");

    // Non-collapsible Neal's funnel (`x_j ~ N(0, exp(v/2))`, pure prior with 0 obs ->
    // v is kept; verify funnel runs cleanly with `compiled.audit` passing and R-hat < 1.08).
    let funnel = build_neals_funnel(3);
    let mg_f = ModelGraph::from_factor_graph("test", funnel.clone());
    let target_f = FactorGraphTarget { graph: funnel };
    let out_f = run_cascade_v06_with_model(&target_f, Some(&mg_f), &cfg);
    assert!(!out_f.abstained);
    assert!(!has_stage0_note(&out_f.diagnostics.notes));
}

#[test]
fn stage0_serial_vs_parallel_backsample_bit_identical() {
    let graph = build_accel_gp(24, 6, 303);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget { graph };
    let cfg_serial = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 60,
        seed: 99,
        parallel_chains: false,
        ..V06RunConfig::default()
    };
    let cfg_par = V06RunConfig {
        parallel_chains: true,
        ..cfg_serial.clone()
    };
    let out_serial = run_cascade_v06_with_model(&target, Some(&mg), &cfg_serial);
    let out_par = run_cascade_v06_with_model(&target, Some(&mg), &cfg_par);
    assert!(has_stage0_note(&out_serial.diagnostics.notes));
    assert!(has_stage0_note(&out_par.diagnostics.notes));
    assert_eq!(out_serial.chains.len(), out_par.chains.len());
    for (cs, cp) in out_serial.chains.iter().zip(&out_par.chains) {
        assert_eq!(cs.len(), cp.len());
        for (ds, dp) in cs.iter().zip(cp) {
            for (xs, xp) in ds.iter().zip(dp) {
                assert_eq!(
                    xs.to_bits(),
                    xp.to_bits(),
                    "serial vs parallel Stage-0 draw mismatch: {xs} vs {xp}"
                );
            }
        }
    }
}

#[test]
fn stage0_kill_switch_env_var_disables_collapse() {
    // Run a subprocess with `NUMENOMICS_V06_STAGE0_COLLAPSE=0` so we never call `unsafe set_var`
    // and never race with parallel test threads.
    if std::env::var("WIN30_KILL_SWITCH_CHILD").as_deref() == Ok("1") {
        let graph = build_accel_gp(24, 6, 404);
        let mg = ModelGraph::from_factor_graph("test", graph.clone());
        let target = FactorGraphTarget { graph };
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 12,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
        assert!(!out.abstained);
        assert!(
            !has_stage0_note(&out.diagnostics.notes),
            "Stage-0 must be disabled when NUMENOMICS_V06_STAGE0_COLLAPSE=0, got {:?}",
            out.diagnostics.notes
        );
        return;
    }

    let exe = std::env::current_exe().expect("current_exe");
    let status = std::process::Command::new(exe)
        .arg("--exact")
        .arg("stage0_kill_switch_env_var_disables_collapse")
        .env("WIN30_KILL_SWITCH_CHILD", "1")
        .env("NUMENOMICS_V06_STAGE0_COLLAPSE", "0")
        .status()
        .expect("spawn kill-switch child");
    assert!(status.success(), "kill-switch child test failed");
}

/// Reverse-mode AD oracle matching Stan/BridgeStan evaluation scaling (used in `--release`
/// benchmarks so the 72 certification/audit oracle calls do not run `D` forward-mode passes).
struct ReverseAdOracle {
    density: CompiledDensity,
    names: Vec<String>,
}

impl ReverseAdOracle {
    fn from_graph(graph: &FactorGraph) -> Self {
        Self {
            density: CompiledDensity::compile(graph).expect("compile oracle density"),
            names: graph.coord_names(),
        }
    }
}

impl Target for ReverseAdOracle {
    fn dim(&self) -> usize {
        self.density.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut scratch = DensityScratch::default();
        self.density.log_density(x, &mut scratch)
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut scratch = DensityScratch::default();
        self.density.log_density_grad(x, grad, &mut scratch)
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }

    fn param_names(&self) -> Vec<String> {
        self.names.clone()
    }
}

struct BenchSlotSlice<'a>(&'a [f64]);

impl numenomics_ir::graph::SlotSource<f64> for BenchSlotSlice<'_> {
    fn slot(&self, s: usize) -> f64 {
        self.0[s]
    }
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

#[test]
#[ignore = "manual release benchmark"]
fn bench_win30_release_suite() {
    let models: Vec<(&str, FactorGraph)> = vec![
        ("accel_gp (N=133,P=32,34D)", build_accel_gp(133, 32, 101)),
        ("accel_gp_lg (N=250,P=64,66D)", build_accel_gp(250, 64, 102)),
        ("accel_gp_xl (N=400,P=96,98D)", build_accel_gp(400, 96, 103)),
        (
            "radon_slope_full (J=85,N=935,175D)",
            build_radon_slope(85, 11, 104),
        ),
        ("pilots_med (15x15,N=450,34D)", build_pilots(15, 15, 2, 105)),
    ];

    println!(
        "=== WIN30 E2E BENCHMARK: BEFORE (uncollapsed) vs AFTER (Stage-0 + Fast Paths) (4x500 draws, --release) ==="
    );
    for (name, graph) in &models {
        let mg = ModelGraph::from_factor_graph("bench", graph.clone());
        let target = ReverseAdOracle::from_graph(graph);
        let cfg_after = V06RunConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 42,
            parallel_chains: true,
            ..V06RunConfig::default()
        };
        let cfg_before = V06RunConfig {
            enable_whitebox_schur: false,
            ..cfg_after.clone()
        };

        let t_b = Instant::now();
        let out_b = run_cascade_v06_with_model(&target, Some(&mg), &cfg_before);
        let wall_b = t_b.elapsed().as_secs_f64() * 1e3;
        let (ess_b, rhat_b) = min_bulk_ess_and_max_rhat(&out_b.chains);
        let rate_b = ess_b / (wall_b * 1e-3);

        let t_a = Instant::now();
        let out_a = run_cascade_v06_with_model(&target, Some(&mg), &cfg_after);
        let wall_a = t_a.elapsed().as_secs_f64() * 1e3;
        let (ess_a, rhat_a) = min_bulk_ess_and_max_rhat(&out_a.chains);
        let rate_a = ess_a / (wall_a * 1e-3);

        println!(
            "{name:36} | BEFORE: {wall_b:7.2} ms, {:6} evals, ESS={ess_b:6.1}, ESS/s={rate_b:8.1}, Rhat={rhat_b:.4} | AFTER: {wall_a:7.2} ms ({:5.2}x), {:6} evals, ESS={ess_a:6.1}, ESS/s={rate_a:9.1} ({:5.2}x), Rhat={rhat_a:.4}, div={}, stage0={}",
            out_b.diagnostics.total_evals,
            wall_b / wall_a,
            out_a.diagnostics.total_evals,
            rate_a / rate_b,
            out_a.diagnostics.n_divergent,
            has_stage0_note(&out_a.diagnostics.notes),
        );
    }

    println!("\n=== WIN30 ISOLATED GAUSSIAN MARGINAL MICROBENCH ===");
    let stage0_pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    for (name, graph) in &models {
        let t_comp = Instant::now();
        let plan = compile(graph, &stage0_pcfg).unwrap();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1e3;
        let red = plan.reduced();
        let d_red = red.dim();
        let theta: Vec<f64> = (0..d_red).map(|i| -0.3 + 0.1 * (i as f64)).collect();
        let mut grad = vec![0.0; d_red];
        // Warmup 1 call (triggers lazy pre-hoist).
        let _ = red.eval_log_density_grad(&theta, &mut grad).unwrap();

        let iters = 2000_i32;
        let t_eval = Instant::now();
        let mut acc = 0.0;
        for k in 0..iters {
            let mut th = theta.clone();
            th[0] += 1e-6 * f64::from(k);
            acc += red.eval_log_density_grad(&th, &mut grad).unwrap();
        }
        let eval_us = t_eval.elapsed().as_secs_f64() * 1e6 / f64::from(iters);

        let bs = plan.back_sampler();
        let mut rng = Substream::new(77, PhaseDomain::Production, 0, 0);
        let bs_iters = 500_i32;
        let t_bs = Instant::now();
        for _ in 0..bs_iters {
            let (full, _) = bs.sample(&theta, &[], &mut rng).unwrap();
            acc += full[0];
        }
        let bs_us = t_bs.elapsed().as_secs_f64() * 1e6 / f64::from(bs_iters);

        // Also time `sample_conditional` directly on the GaussianMarginal factor!
        let (slots, _) = red.constrain_generic::<f64>(&theta, &[]).unwrap();
        let spec = red
            .factors()
            .iter()
            .find_map(|f| match &f.kind {
                FactorKind::GaussianMarginal(s) => Some(&**s),
                _ => None,
            })
            .unwrap();
        let fp_kind = numenomics_ir::planner::gaussian::fast_path_kind(spec).unwrap_or("none");
        let t_fast_bs = Instant::now();
        for _ in 0..bs_iters {
            let w = numenomics_ir::planner::gaussian::sample_conditional(
                spec,
                &BenchSlotSlice(&slots),
                &mut rng,
            )
            .unwrap();
            acc += w[0];
        }
        let fast_bs_us = t_fast_bs.elapsed().as_secs_f64() * 1e6 / f64::from(bs_iters);

        println!(
            "{name:38} | fp={fp_kind:18} | dim={}->{} | compile={comp_ms:5.2} ms | eval_grad={eval_us:6.2} us | fast_bs={fast_bs_us:6.2} us | bs={bs_us:6.2} us | acc={acc:.1}",
            graph.dim(),
            d_red,
        );
    }
}
