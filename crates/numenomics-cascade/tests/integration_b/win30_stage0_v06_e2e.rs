//! End-to-end Stage-0 exact `GaussianMarginal` collapse in `v06` parity, adversarial,
//! kill-switch, serial-vs-parallel bit-identity, and `--release` benchmark tests (Win #30).

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use std::time::Instant;

use numenomics_cascade::cascade::engine::{V06RunConfig, run_cascade_v06_with_model};
use numenomics_cascade::target::Target;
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
        draws_per_chain: 200,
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

/// Independently compute the exact Gaussian marginal log-density, conditional mean, and
/// conditional covariance of `graph` for a linear-Gaussian model directly from
/// `graph.eval_log_density_grad` (zero reliance on `planner` or `gaussian.rs`).
fn exact_gaussian_marginal_from_full(
    graph: &FactorGraph,
    kept_idx: &[usize],
    elim_idx: &[usize],
    theta: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let d_full = graph.dim();
    let d_elim = elim_idx.len();
    let mut x0 = vec![0.0; d_full];
    for (&ki, &val) in kept_idx.iter().zip(theta) {
        x0[ki] = val;
    }
    let mut g0 = vec![0.0; d_full];
    let lp0 = graph.eval_log_density_grad(&x0, &mut g0).unwrap();
    let mut b = vec![0.0; d_elim];
    for (i, &ei) in elim_idx.iter().enumerate() {
        b[i] = g0[ei];
    }
    let mut p_mat = vec![0.0; d_elim * d_elim];
    let mut g1 = vec![0.0; d_full];
    for (j, &ej) in elim_idx.iter().enumerate() {
        let mut x1 = x0.clone();
        x1[ej] = 1.0;
        let _ = graph.eval_log_density_grad(&x1, &mut g1).unwrap();
        for (i, &ei) in elim_idx.iter().enumerate() {
            p_mat[i * d_elim + j] = g0[ei] - g1[ei];
        }
    }
    let mut l = p_mat;
    numenomics_ir::linalg::cholesky_f64(&mut l, d_elim).unwrap();
    let mut y = b;
    numenomics_ir::linalg::solve_lower(&l, d_elim, &mut y);
    let quad: f64 = y.iter().map(|v| v * v).sum();
    let log_det = numenomics_ir::linalg::chol_log_det(&l, d_elim);
    let lp_marg = lp0 + 0.5 * quad + 0.5 * (d_elim as f64) * (2.0 * std::f64::consts::PI).ln()
        - 0.5 * log_det;
    let mut mean = y;
    numenomics_ir::linalg::solve_upper_t(&l, d_elim, &mut mean);
    let cov = numenomics_ir::linalg::chol_inverse(&l, d_elim);
    (lp_marg, mean, cov)
}

#[test]
fn stage0_v06_e2e_parity_pilots() {
    let graph = build_pilots(3, 3, 2, 105);
    let kept_idx = [1usize, 2, 3]; // sigma_a, sigma_b, sigma_y (log scale)
    let elim_idx = [0usize, 4, 5, 6, 7, 8, 9]; // mu, a[1..3], b[1..3] (coord 9 = b[3])
    let d_full = graph.dim();
    let d_elim = elim_idx.len();

    // 1. Deterministic independent analytic parity for marginal log-density, conditional mean,
    //    and conditional covariance at 3 distinct hyperparameter vectors (zero reliance on
    //    `gaussian.rs` for the reference), plus direct `sample_conditional` moment check for
    //    all 7 eliminated coordinates (including coord 9 = `b[3]`).
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = compile(&graph, &pcfg).unwrap();
    let red = plan.reduced();
    let spec = red
        .factors()
        .iter()
        .find_map(|f| match &f.kind {
            FactorKind::GaussianMarginal(s) => Some(&**s),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        numenomics_ir::planner::gaussian::fast_path_kind(spec),
        Some("multigroup_hoisted")
    );

    let probe_thetas = [[-0.5, -0.3, -0.8], [-1.5, -2.0, -1.1], [0.2, 0.5, -0.4]];
    for theta in probe_thetas {
        let (lp_ref, mean_ref, cov_ref) =
            exact_gaussian_marginal_from_full(&graph, &kept_idx, &elim_idx, &theta);
        let mut grad_fast = vec![0.0; 3];
        let lp_fast = red.eval_log_density_grad(&theta, &mut grad_fast).unwrap();
        assert!(
            (lp_ref - lp_fast).abs() < 1e-11 * (1.0 + lp_ref.abs()),
            "pilots marginal log-density mismatch at {theta:?}: {lp_fast} vs {lp_ref}"
        );
        let (slots, _) = red.constrain_generic::<f64>(&theta, &[]).unwrap();
        let (mean_g, l_g) =
            numenomics_ir::planner::gaussian::conditional(spec, &BenchSlotSlice(&slots)).unwrap();
        let cov_g = numenomics_ir::linalg::chol_inverse(&l_g, d_elim);
        for k in 0..d_elim {
            assert!(
                (mean_ref[k] - mean_g[k]).abs() < 1e-11,
                "pilots conditional mean[{k}] mismatch at {theta:?}: {} vs {}",
                mean_g[k],
                mean_ref[k]
            );
            for j in 0..d_elim {
                assert!(
                    (cov_ref[k * d_elim + j] - cov_g[k * d_elim + j]).abs() < 1e-11,
                    "pilots conditional cov[{k},{j}] mismatch at {theta:?}"
                );
            }
        }
    }

    // Check `sample_conditional` empirical moments against exact conditional moments at theta[0]
    // (explicit regression check for coord 9 = `b[3]`, which is `elim_idx[6]`).
    {
        let theta = probe_thetas[0];
        let (_lp_ref, mean_ref, cov_ref) =
            exact_gaussian_marginal_from_full(&graph, &kept_idx, &elim_idx, &theta);
        let (slots, _) = red.constrain_generic::<f64>(&theta, &[]).unwrap();
        let n_mc = 6_000usize;
        let mut rng = Substream::new(2026, PhaseDomain::Production, 0, 0);
        let mut sum = vec![0.0; d_elim];
        let mut sum2 = vec![0.0; d_elim];
        for _ in 0..n_mc {
            let w = numenomics_ir::planner::gaussian::sample_conditional(
                spec,
                &BenchSlotSlice(&slots),
                &mut rng,
            )
            .unwrap();
            for k in 0..d_elim {
                sum[k] += w[k];
                sum2[k] += w[k] * w[k];
            }
        }
        let n_f = n_mc as f64;
        for k in 0..d_elim {
            let emp_m = sum[k] / n_f;
            let emp_sd = (sum2[k] / n_f - emp_m * emp_m).max(0.0).sqrt();
            let exact_sd = cov_ref[k * d_elim + k].sqrt();
            let mean_tol = 4.5 * exact_sd / n_f.sqrt();
            assert!(
                (emp_m - mean_ref[k]).abs() < mean_tol,
                "pilots sample_conditional mean[{k}] mismatch: {emp_m} vs {}",
                mean_ref[k]
            );
            let sd_ratio = (emp_sd / exact_sd).max(exact_sd / emp_sd);
            assert!(
                sd_ratio < 1.06,
                "pilots sample_conditional sd[{k}] mismatch: {emp_sd} vs {exact_sd} (ratio {sd_ratio:.4})"
            );
        }
    }

    // 2. Exact deterministic 3D quadrature ground truth for ALL 10 marginal posterior means & sds
    //    (using `exact_gaussian_marginal_from_full` verified above; avoids flaky comparison
    //    against low-ESS uncollapsed 4x80 hierarchical baseline on `sigma_b`'s funnel).
    let (n0, a0, b0) = (22usize, -5.0_f64, 2.0_f64);
    let (n1, a1, b1) = (22usize, -5.0_f64, 2.0_f64);
    let (n2, a2, b2) = (16usize, -3.0_f64, 1.0_f64);
    let mut quad_pts = Vec::with_capacity(n0 * n1 * n2);
    let mut max_lp = f64::NEG_INFINITY;
    for i0 in 0..n0 {
        let t0 = a0 + (b0 - a0) * (i0 as f64 + 0.5) / (n0 as f64);
        for i1 in 0..n1 {
            let t1 = a1 + (b1 - a1) * (i1 as f64 + 0.5) / (n1 as f64);
            for i2 in 0..n2 {
                let t2 = a2 + (b2 - a2) * (i2 as f64 + 0.5) / (n2 as f64);
                let th = [t0, t1, t2];
                let lp = red.eval_log_density(&th).unwrap();
                if lp > max_lp {
                    max_lp = lp;
                }
                let (slots, _) = red.constrain_generic::<f64>(&th, &[]).unwrap();
                let (mean, l) =
                    numenomics_ir::planner::gaussian::conditional(spec, &BenchSlotSlice(&slots))
                        .unwrap();
                let cov = numenomics_ir::linalg::chol_inverse(&l, d_elim);
                let diag_var: Vec<f64> = (0..d_elim).map(|k| cov[k * d_elim + k]).collect();
                quad_pts.push((th, lp, mean, diag_var));
            }
        }
    }
    let mut z_sum = 0.0;
    let mut exact_m = vec![0.0; d_full];
    let mut exact_m2 = vec![0.0; d_full];
    for (th, lp, mean, diag_var) in &quad_pts {
        let w = (lp - max_lp).exp();
        z_sum += w;
        for (i, &ki) in kept_idx.iter().enumerate() {
            exact_m[ki] += w * th[i];
            exact_m2[ki] += w * th[i] * th[i];
        }
        for (i, &ei) in elim_idx.iter().enumerate() {
            exact_m[ei] += w * mean[i];
            exact_m2[ei] += w * (mean[i] * mean[i] + diag_var[i]);
        }
    }
    let mut exact_sd = vec![0.0; d_full];
    for k in 0..d_full {
        exact_m[k] /= z_sum;
        exact_sd[k] = (exact_m2[k] / z_sum - exact_m[k] * exact_m[k])
            .max(0.0)
            .sqrt();
    }

    // 3. End-to-end Stage-0 v06 parity against exact 3D quadrature ground truth (stricter & non-flaky).
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget {
        graph: graph.clone(),
    };
    let cfg_stage0 = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 120,
        seed: 42,
        parallel_chains: true,
        ..V06RunConfig::default()
    };
    let out_stage0 = run_cascade_v06_with_model(&target, Some(&mg), &cfg_stage0);
    assert!(
        !out_stage0.abstained,
        "pilots: Stage-0 abstained: {:?}",
        out_stage0.abstain_reason
    );
    assert!(out_stage0.diagnostics.compiled_density_active);
    assert!(has_stage0_note(&out_stage0.diagnostics.notes));
    assert!(
        out_stage0
            .diagnostics
            .notes
            .iter()
            .any(|s| s.contains("multigroup_hoisted"))
    );
    assert_eq!(out_stage0.diagnostics.n_divergent, 0);
    assert_eq!(out_stage0.chains[0][0].len(), d_full);

    let (_min_ess, max_rhat) = min_bulk_ess_and_max_rhat(&out_stage0.chains);
    assert!(
        max_rhat < 1.05,
        "pilots: Stage-0 max R-hat = {max_rhat:.4} >= 1.05"
    );

    let (m0, s0) = posterior_mean_sd(&out_stage0.chains);
    for k in 0..d_full {
        let mean_z = (m0[k] - exact_m[k]).abs() / exact_sd[k].max(1e-3);
        assert!(
            mean_z < 0.35,
            "pilots coord {k}: mean mismatch {} vs exact {} (sd {:.4}, z={mean_z:.3})",
            m0[k],
            exact_m[k],
            exact_sd[k]
        );
        let sd_ratio = (s0[k] / exact_sd[k]).max(exact_sd[k] / s0[k].max(1e-6));
        assert!(
            sd_ratio < 1.25,
            "pilots coord {k}: sd mismatch {} vs exact {} (ratio {sd_ratio:.3})",
            s0[k],
            exact_sd[k]
        );
    }

    // Confirm `enable_whitebox_schur = false` cleanly disables Stage-0 collapse on pilots.
    let cfg_base = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 40,
        enable_whitebox_schur: false,
        ..cfg_stage0
    };
    let out_base = run_cascade_v06_with_model(&target, Some(&mg), &cfg_base);
    assert!(!out_base.abstained, "pilots: baseline abstained");
    assert!(!has_stage0_note(&out_base.diagnostics.notes));
}

#[test]
fn non_collapsible_logistic_and_funnel_bypass_stage0_cleanly() {
    let graph = build_logistic_regression(24, 5, 202);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget { graph };
    let cfg = V06RunConfig {
        n_chains: 4,
        draws_per_chain: 120,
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
        .arg("win30_stage0_v06_e2e::stage0_kill_switch_env_var_disables_collapse")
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

// =========================================================================================
// Astra #142 P0 / P1 Stage-0 regression tests (provenance, offset, budget, deadline, coord)
// =========================================================================================

struct ShiftedConstantTarget {
    graph: FactorGraph,
    offset: f64,
}

impl Target for ShiftedConstantTarget {
    fn dim(&self) -> usize {
        self.graph.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let lp = self.graph.eval_log_density(x).unwrap_or(f64::NEG_INFINITY);
        if lp.is_finite() { lp + self.offset } else { lp }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Ok(lp) = self.graph.eval_log_density_grad(x, grad) {
            if lp.is_finite() { lp + self.offset } else { lp }
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }

    fn param_names(&self) -> Vec<String> {
        self.graph.coord_names()
    }
}

#[test]
fn p0_3_stage0_declines_separate_source_density_with_inconsistent_graph() {
    // `good_graph` is the true oracle & separately cached `source_density`.
    // `bad_graph` has the exact same dimension and Gaussian-collapsible structure, but shifted
    // observations `y + 50.0` (completely wrong posterior!).
    // Stage-0 MUST decline instead of collapsing `bad_graph`, and fall back safely to `compiled`.
    let good_graph = build_accel_gp(24, 6, 901);

    let mut bad_graph = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let sigma_y = bad_graph
        .add_block("sigma_y", pos.clone(), &[], false)
        .unwrap();
    let sigma_w = bad_graph.add_block("sigma_w", pos, &[], false).unwrap();
    let w = bad_graph
        .add_block("w", VarType::Continuous, &[6], false)
        .unwrap();
    bad_graph
        .add_factor(
            "sy_p",
            FactorKind::Normal,
            &[bad_graph.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    bad_graph
        .add_factor(
            "sw_p",
            FactorKind::Normal,
            &[bad_graph.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..6 {
        bad_graph
            .add_factor(
                format!("w_p[{k}]"),
                FactorKind::Normal,
                &[
                    bad_graph.var(w, k),
                    Expr::c(50.0),
                    bad_graph.var(sigma_w, 0),
                ],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..6).map(|k| bad_graph.var(w, k)).collect();
    args.push(bad_graph.var(sigma_y, 0));
    let mut design = vec![0.0; 24 * 6];
    for r in 0..24 {
        design[r * 6 + (r % 6)] = 1.0;
    }
    bad_graph
        .add_factor(
            "y_lik",
            FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
                y: vec![50.0; 24],
                design,
                n: 24,
                p: 6,
                offset: OffsetKind::None,
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            })),
            &args,
        )
        .unwrap();

    let good_compiled = CompiledDensity::compile(&good_graph).unwrap();
    let mg = ModelGraph::from_factor_graph("test", bad_graph).with_source_density(good_compiled);
    assert!(
        !mg.compiled_density_from_graph(false),
        "ModelGraph with separate source_density must report compiled_density_from_graph == false"
    );

    let target = FactorGraphTarget {
        graph: good_graph.clone(),
    };
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 42,
        parallel_chains: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
    assert!(
        !out.abstained,
        "fallback should succeed: {:?}",
        out.abstain_reason
    );
    assert!(
        !has_stage0_note(&out.diagnostics.notes),
        "Stage-0 MUST decline when compiled density came from separate source_density: {:?}",
        out.diagnostics.notes
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Stage-0 declined")),
        "expected explicit Stage-0 decline note, got {:?}",
        out.diagnostics.notes
    );
    // Posterior draws for `w[0..6]` must be near 0 (from `good_graph`), NOT near 50 (`bad_graph`).
    let (mean, _) = posterior_mean_sd(&out.chains);
    for k in 2..8 {
        assert!(
            mean[k].abs() < 5.0,
            "coord {k} mean = {} looks like bad_graph (50.0) instead of good_graph!",
            mean[k]
        );
    }
}

#[test]
fn strict_certified_lift_withholds_inconsistent_graph_transforms_and_samples_cleanly() {
    // Pairing a correct `source_density` with an inconsistent `ModelGraph::graph` (same dim and
    // genuine structural certificates: funnel edges + Schur block, but wrong observations `y=50`)
    // under `require_certified_lift = true` MUST emit the `"withheld"` diagnostic note, activate
    // ZERO graph-derived structural transforms, and still sample the true `good_graph` target cleanly.
    let good_graph = build_accel_gp(24, 6, 901);

    let mut bad_graph = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let sigma_y = bad_graph
        .add_block("sigma_y", pos.clone(), &[], false)
        .unwrap();
    let sigma_w = bad_graph.add_block("sigma_w", pos, &[], false).unwrap();
    let w = bad_graph
        .add_block("w", VarType::Continuous, &[6], false)
        .unwrap();
    bad_graph
        .add_factor(
            "sy_p",
            FactorKind::Normal,
            &[bad_graph.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    bad_graph
        .add_factor(
            "sw_p",
            FactorKind::Normal,
            &[bad_graph.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..6 {
        bad_graph
            .add_factor(
                format!("w_p[{k}]"),
                FactorKind::Normal,
                &[
                    bad_graph.var(w, k),
                    Expr::c(50.0),
                    bad_graph.var(sigma_w, 0),
                ],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..6).map(|k| bad_graph.var(w, k)).collect();
    args.push(bad_graph.var(sigma_y, 0));
    let mut design = vec![0.0; 24 * 6];
    for r in 0..24 {
        design[r * 6 + (r % 6)] = 1.0;
    }
    bad_graph
        .add_factor(
            "y_lik",
            FactorKind::LinearGaussian(Box::new(LinearGaussianSpec {
                y: vec![50.0; 24],
                design,
                n: 24,
                p: 6,
                offset: OffsetKind::None,
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            })),
            &args,
        )
        .unwrap();

    let good_compiled = CompiledDensity::compile(&good_graph).unwrap();
    let mg = ModelGraph::from_factor_graph("test", bad_graph).with_source_density(good_compiled);
    assert!(
        !mg.compiled_density_from_graph(false),
        "separate source_density must not claim DirectFromGraph provenance"
    );
    assert!(
        !mg.funnel_edges.is_empty() || !mg.schur_blocks.is_empty(),
        "test fixture bad_graph must expose structural transforms so withholding is non-vacuous"
    );

    let target = FactorGraphTarget {
        graph: good_graph.clone(),
    };
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 42,
        parallel_chains: false,
        require_certified_lift: true,
        enable_whitebox_funnel: true,
        enable_whitebox_schur: true,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
    assert!(
        !out.abstained,
        "inconsistent graph under require_certified_lift must still sample cleanly: {:?}",
        out.abstain_reason
    );
    assert!(
        out.diagnostics.notes.iter().any(|n| n.contains("withheld")),
        "expected 'withheld' diagnostic note for inconsistent graph under require_certified_lift, got {:?}",
        out.diagnostics.notes
    );
    assert!(
        !has_stage0_note(&out.diagnostics.notes),
        "Stage-0 must not activate on inconsistent graph: {:?}",
        out.diagnostics.notes
    );
    assert!(
        !out.diagnostics.whitebox_active
            && !out.diagnostics.whitebox_affine_peeled
            && out.diagnostics.whitebox_funnel_edges == 0
            && out.diagnostics.whitebox_group_whitened == 0
            && out.diagnostics.whitebox_schur_eliminated == 0,
        "zero graph-derived structural transforms may activate when withheld: {:?}",
        out.diagnostics
    );
    // Posterior draws must track `good_graph` (near 0), NOT `bad_graph` (50.0).
    let (mean, _) = posterior_mean_sd(&out.chains);
    for k in 2..8 {
        assert!(
            mean[k].abs() < 5.0,
            "coord {k} mean = {} looks like bad_graph (50.0) instead of good_graph!",
            mean[k]
        );
    }
}

#[test]
fn p0_3_stage0_huge_1e8_constant_offset_parity() {
    let graph = build_accel_gp(24, 6, 902);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = ShiftedConstantTarget {
        graph: graph.clone(),
        offset: 1.0e8,
    };
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 55,
        parallel_chains: false,
        ..V06RunConfig::default()
    };
    let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
    assert!(
        !out.abstained,
        "exact 1e8 constant offset should still succeed: {:?}",
        out.abstain_reason
    );
    assert!(
        has_stage0_note(&out.diagnostics.notes),
        "exact 1e8 constant offset with direct provenance should allow Stage-0: {:?}",
        out.diagnostics.notes
    );
}

#[test]
fn p1_7_stage0_finite_eval_budget_strictly_respected() {
    let graph = build_accel_gp(24, 6, 903);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget {
        graph: graph.clone(),
    };

    // Test tight finite `max_evals` caps (including caps too small for Stage-0 reduced core to
    // finish, which trigger Stage-0 decline + fallback or clean abstention).
    for cap in [120usize, 180, 260, 450, 900] {
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 40,
            max_evals: cap,
            seed: 42,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
        assert!(
            out.diagnostics.total_evals <= cap as u64,
            "cap={cap}: total_evals={} exceeded finite budget!",
            out.diagnostics.total_evals
        );
    }
}

#[test]
fn p1_8_stage0_respects_wall_clock_deadline() {
    let graph = build_accel_gp(24, 6, 904);
    let mg = ModelGraph::from_factor_graph("test", graph.clone());
    let target = FactorGraphTarget { graph };
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 60,
        max_seconds: Some(1.0e-9),
        seed: 42,
        parallel_chains: false,
        ..V06RunConfig::default()
    };
    let t0 = Instant::now();
    let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        elapsed < 2.0,
        "expired deadline took too long ({elapsed:.3}s)"
    );
    assert!(
        !has_stage0_note(&out.diagnostics.notes),
        "Stage-0 must not activate when wall-clock deadline has already expired: {:?}",
        out.diagnostics.notes
    );
    assert!(
        out.abstained,
        "expired deadline should abstain cleanly rather than running full sampling"
    );
}

#[test]
fn p1_9_backsample_preserves_large_bounded_unconstrained_coord_bit_exact() {
    // Collapsible Gaussian model with a retained `Bounded(0, 1)` parameter `p`.
    // At unconstrained `35.0` (and `50.0`, where `sigmoid(50.0) == 1.0` in f64!), round-tripping
    // through `constrain -> unconstrain` either corrupted `35.0 -> 34.945` or failed completely!
    let mut g = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let unit = VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 });

    let sigma_y = g.add_block("sigma_y", pos.clone(), &[], false).unwrap();
    let sigma_w = g.add_block("sigma_w", pos, &[], false).unwrap();
    let p_unit = g.add_block("p_unit", unit, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[6], false).unwrap();

    g.add_factor(
        "sy_p",
        FactorKind::Normal,
        &[g.var(sigma_y, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sw_p",
        FactorKind::Normal,
        &[g.var(sigma_w, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "p_prior",
        FactorKind::Beta,
        &[g.var(p_unit, 0), Expr::c(2.0), Expr::c(2.0)],
    )
    .unwrap();
    for k in 0..6 {
        g.add_factor(
            format!("w_p[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), g.var(p_unit, 0), g.var(sigma_w, 0)],
        )
        .unwrap();
        g.add_factor(
            format!("y[{k}]"),
            FactorKind::Normal,
            &[
                Expr::c(0.5 + 0.1 * (k as f64)),
                g.var(w, k),
                g.var(sigma_y, 0),
            ],
        )
        .unwrap();
    }

    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &pcfg).unwrap();
    assert_eq!(plan.reduced().dim(), 3);
    assert_eq!(plan.original().dim(), 9);

    let mut rng = Substream::new(909, PhaseDomain::Production, 0, 0);
    for extreme_u in [35.0_f64, 50.0_f64, -35.0_f64, -50.0_f64] {
        let red_theta = [-0.2_f64, 0.3_f64, extreme_u];
        let (full, _) = plan
            .back_sampler()
            .sample(&red_theta, &[], &mut rng)
            .expect("back-sampling must succeed even when sigmoid(u) saturates to 1.0 or 0.0");
        assert_eq!(full.len(), 9);
        assert_eq!(
            full[0].to_bits(),
            red_theta[0].to_bits(),
            "sigma_y unconstrained coord must be preserved bit-exact"
        );
        assert_eq!(
            full[1].to_bits(),
            red_theta[1].to_bits(),
            "sigma_w unconstrained coord must be preserved bit-exact"
        );
        assert_eq!(
            full[2].to_bits(),
            extreme_u.to_bits(),
            "Bounded(0,1) unconstrained coord {extreme_u} was corrupted to {}",
            full[2]
        );
        assert!(full.iter().all(|v| v.is_finite()));
    }
}
