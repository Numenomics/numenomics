//! Birthdays-style GP regression through the TCE (2-D reduced marginal) and the
//! Motorcycle-style heteroscedastic GP through ILT Sampler B, both with exact back-sampling.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use super::common;
use common::{RELEASE, contract, corr, hardware, mean_sd, rng};
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind,
};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_vnext::ilt_csir::IltSampler;
use numenomics_vnext::types::{ClaimKind, ModelInput, Route};
use numenomics_vnext::{dispatch, infer};

fn birthdays(n: usize, p: usize) -> (FactorGraph, Vec<f64>, Vec<f64>) {
    let mut design = vec![0.0; n * p];
    for r in 0..n {
        let x = r as f64 / n as f64;
        design[r * p] = 1.0;
        design[r * p + 1] = x;
        // Near-collinear with column 1: strong posterior anti-correlation of w_1, w_2.
        design[r * p + 2] = x + 0.05 * (7.0 * x).sin();
        for k in 3..p {
            design[r * p + k] = (k as f64 * std::f64::consts::PI * x).cos();
        }
    }
    let mut g = rng(11);
    let y: Vec<f64> = (0..n)
        .map(|r| (3.0 * r as f64 / n as f64).sin() + 0.3 * g.normal_f64())
        .collect();
    let mut graph = FactorGraph::new();
    let pos = VarType::Constrained(SupportConstraint::LowerBound(0.0));
    let phi = graph.add_block("phi", pos.clone(), &[], false).unwrap();
    let sigma = graph.add_block("sigma", pos, &[], false).unwrap();
    let w = graph
        .add_block("w", VarType::Continuous, &[p], false)
        .unwrap();
    graph
        .add_factor(
            "phi_prior",
            FactorKind::Normal,
            &[graph.var(phi, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    graph
        .add_factor(
            "sigma_prior",
            FactorKind::Normal,
            &[graph.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..p {
        graph
            .add_factor(
                format!("w_prior[{k}]"),
                FactorKind::Normal,
                &[graph.var(w, k), Expr::c(0.0), graph.var(phi, 0)],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..p).map(|k| graph.var(w, k)).collect();
    args.push(graph.var(sigma, 0));
    let spec = LinearGaussianSpec {
        y: y.clone(),
        design: design.clone(),
        n,
        p,
        offset: OffsetKind::None,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    (graph, design, y)
}

/// Rao–Blackwellised `corr(w1, w2)` over the reduced draws: the law of total covariance
/// over the exact conditional Gaussians `w | phi, sigma, y`.
fn rb_corr_w12(design: &[f64], y: &[f64], n: usize, p: usize, hyper: &[(f64, f64)]) -> f64 {
    let (mut ec, mut em, mut emm) = ([0.0; 3], [0.0; 2], [0.0; 3]);
    for &(phi, sigma) in hyper {
        let mut a = vec![0.0; p * p];
        let mut b = vec![0.0; p];
        for r in 0..n {
            let row = &design[r * p..(r + 1) * p];
            for i in 0..p {
                b[i] += row[i] * y[r] / (sigma * sigma);
                for j in 0..p {
                    a[i * p + j] += row[i] * row[j] / (sigma * sigma);
                }
            }
        }
        for i in 0..p {
            a[i * p + i] += 1.0 / (phi * phi);
        }
        numenomics_vnext::linalg::cholesky(&mut a, p).unwrap();
        let cov = numenomics_vnext::linalg::chol_inverse(&a, p);
        let mu = numenomics_vnext::linalg::chol_solve(&a, p, &b);
        ec[0] += cov[p + 1];
        ec[1] += cov[p + 2];
        ec[2] += cov[2 * p + 2];
        em[0] += mu[1];
        em[1] += mu[2];
        emm[0] += mu[1] * mu[1];
        emm[1] += mu[1] * mu[2];
        emm[2] += mu[2] * mu[2];
    }
    let k = hyper.len() as f64;
    let (m1, m2) = (em[0] / k, em[1] / k);
    let v1 = ec[0] / k + emm[0] / k - m1 * m1;
    let c12 = ec[1] / k + emm[1] / k - m1 * m2;
    let v2 = ec[2] / k + emm[2] / k - m2 * m2;
    c12 / (v1 * v2).sqrt()
}

#[test]
fn birthdays_gp_via_tce_with_backsampled_anticorrelation() {
    let (n, p) = (40, 8);
    let (graph, design, y) = birthdays(n, p);
    let c = contract(21);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let ModelInput::Plan(plan) = &input else {
        unreachable!()
    };
    assert_eq!(plan.reduced().dim(), 2);
    let hw = hardware();
    assert_eq!(dispatch(&input, &hw, &c).route, Route::Tce);
    let out = infer(&input, &hw, &c).unwrap();
    let res = out.result();
    assert!(
        res.claim(ClaimKind::Evidence).is_some(),
        "exact IR normalization => T0 evidence"
    );
    assert_ne!(res.full_draws.len(), 0);
    let w0 = graph.blocks()[2].unc_offset;
    let w1: Vec<f64> = res.full_draws.iter().map(|x| x[w0 + 1]).collect();
    let w2: Vec<f64> = res.full_draws.iter().map(|x| x[w0 + 2]).collect();
    let rho = corr(&w1, &w2);
    // Exact reference given the same hyperparameter draws (constrained: exp of unconstrained).
    let (po, so) = (graph.blocks()[0].unc_offset, graph.blocks()[1].unc_offset);
    let hyper: Vec<(f64, f64)> = res
        .full_draws
        .iter()
        .map(|x| (x[po].exp(), x[so].exp()))
        .collect();
    let rho_rb = rb_corr_w12(&design, &y, n, p, &hyper);
    let tol = 4.0 * (1.0 - rho_rb * rho_rb) / (w1.len() as f64).sqrt() + 0.02;
    // The near-collinear columns induce a clear anti-correlation; the back-sampled value must
    // match the exact Rao–Blackwellised one given the same hyperparameter draws.
    assert!(
        rho < -0.5 && rho_rb < -0.5,
        "back-sampled anti-correlation rho(w1, w2) = {rho}, exact {rho_rb}"
    );
    assert!(
        (rho - rho_rb).abs() < tol,
        "rho {rho} vs Rao-Blackwell {rho_rb} (tol {tol})"
    );
    if let Some(r) = res.diagnostics.rhat {
        assert!(r < 1.05, "R-hat {r}");
    }
}

/// Heteroscedastic GP: `f` (mean basis, eliminated exactly) and a latent log-variance field
/// `g` with hierarchical scale `ell` (kept; sampled by ILT Sampler B).
fn motorcycle(n: usize, pf: usize, pg: usize) -> FactorGraph {
    let mut df = vec![0.0; n * pf];
    let mut dg = vec![0.0; n * pg];
    let mut g = rng(5);
    let mut y = vec![0.0; n];
    for r in 0..n {
        let x = r as f64 / n as f64;
        for k in 0..pf {
            df[r * pf + k] = (k as f64 * std::f64::consts::PI * x).cos();
        }
        for k in 0..pg {
            dg[r * pg + k] = (k as f64 * std::f64::consts::PI * x).cos() * 0.7;
        }
        y[r] = (6.0 * x).sin() * (1.0 + x) + (0.2 + x) * g.normal_f64();
    }
    let mut graph = FactorGraph::new();
    let ell = graph
        .add_block(
            "ell",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let f = graph
        .add_block("f", VarType::Continuous, &[pf], false)
        .unwrap();
    let gb = graph
        .add_block("g", VarType::Continuous, &[pg], true)
        .unwrap();
    graph
        .add_factor(
            "ell_prior",
            FactorKind::Normal,
            &[graph.var(ell, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..pf {
        graph
            .add_factor(
                format!("f_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(f, k)],
            )
            .unwrap();
    }
    for k in 0..pg {
        graph
            .add_factor(
                format!("g_prior[{k}]"),
                FactorKind::Normal,
                &[graph.var(gb, k), Expr::c(0.0), graph.var(ell, 0)],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..pf).map(|k| graph.var(f, k)).collect();
    for r in 0..n {
        let lv = (0..pg).fold(Expr::c(0.0), |acc, k| {
            acc + Expr::c(dg[r * pg + k]) * graph.var(gb, k)
        });
        args.push(lv);
    }
    let spec = LinearGaussianSpec {
        y,
        design: df,
        n,
        p: pf,
        offset: OffsetKind::None,
        noise: NoiseKind::PerRowLogVariance,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    graph
}

#[test]
fn motorcycle_via_sampler_b_with_backsampled_f() {
    let (n, pf, pg) = if RELEASE { (60, 6, 5) } else { (30, 5, 3) };
    let graph = motorcycle(n, pf, pg);
    let c = contract(33);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let ModelInput::Plan(plan) = &input else {
        unreachable!()
    };
    assert_eq!(plan.reduced().dim(), 1 + pg, "f eliminated, (ell, g) kept");
    let hw = hardware();
    let dec = dispatch(&input, &hw, &c);
    assert_eq!(dec.route, Route::IltCsir(IltSampler::B), "{dec:?}");
    let out = infer(&input, &hw, &c).unwrap();
    let res = out.result();
    // Centered hierarchical funnel (`g_k ~ N(0, ell)`) sampled with fixed-step HMC targeting
    // `HMC_OPTIMAL_ACCEPT = 0.651` exhibits 1 isolated divergence on ~15% of seeds across platforms
    // while still converging cleanly (`rhat < 1.02`, `ess > 300`).
    assert!(res.diagnostics.divergences <= 2, "{:?}", res.diagnostics);
    let rhat = res.diagnostics.rhat.unwrap();
    assert!(rhat < 1.05, "R-hat {rhat}");
    // Back-sampled f has a finite, data-informed posterior.
    let f0 = graph.blocks()[1].unc_offset;
    assert_eq!(res.full_draws[0].len(), graph.dim());
    let col: Vec<f64> = res.full_draws.iter().map(|x| x[f0 + 1]).collect();
    let (m, s) = mean_sd(&col);
    assert!(
        m.is_finite() && s > 0.0 && s < 1.0,
        "f[1] posterior {m} +- {s} (prior sd 1)"
    );
    for full in res
        .full_draws
        .iter()
        .step_by(res.full_draws.len().div_ceil(20).max(1))
    {
        assert!(graph.eval_log_density(full).unwrap().is_finite());
    }
}

#[test]
fn non_centered_motorcycle_hsgp_via_sampler_b_pooled_nuts() {
    let (n, pf, pg) = if RELEASE { (60, 6, 5) } else { (30, 5, 3) };
    let mut df = vec![0.0; n * pf];
    let mut dg = vec![0.0; n * pg];
    let mut g = rng(17);
    let mut y = vec![0.0; n];
    for r in 0..n {
        let x = -1.0 + 2.0 * (r as f64 + 0.5) / n as f64;
        for k in 0..pf {
            df[r * pf + k] = (k as f64 * std::f64::consts::PI * x).cos();
        }
        for k in 0..pg {
            dg[r * pg + k] = (k as f64 * std::f64::consts::PI * x).cos() * 0.5;
        }
        y[r] = (-1.5 * x * x).exp() + (-1.0 + 0.6 * x).exp() * g.normal_f64();
    }
    let mut graph = FactorGraph::new();
    let log_ag = graph
        .add_block("log_ag", VarType::Continuous, &[], false)
        .unwrap();
    let mu_g = graph
        .add_block("mu_g", VarType::Continuous, &[], false)
        .unwrap();
    let f = graph
        .add_block("f", VarType::Continuous, &[pf], false)
        .unwrap();
    let zg = graph
        .add_block("z_g", VarType::Continuous, &[pg], true)
        .unwrap();
    graph
        .add_factor(
            "log_ag_prior",
            FactorKind::Normal,
            &[graph.var(log_ag, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
    graph
        .add_factor(
            "mu_g_prior",
            FactorKind::Normal,
            &[graph.var(mu_g, 0), Expr::c(-1.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..pf {
        graph
            .add_factor(
                format!("f_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(f, k)],
            )
            .unwrap();
    }
    for k in 0..pg {
        graph
            .add_factor(
                format!("zg_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(zg, k)],
            )
            .unwrap();
    }
    let ag = graph.var(log_ag, 0).exp();
    let mut args: Vec<Expr> = (0..pf).map(|k| graph.var(f, k)).collect();
    for r in 0..n {
        let lv = (0..pg).fold(graph.var(mu_g, 0), |acc, k| {
            acc + Expr::c(dg[r * pg + k]) * ag.clone() * graph.var(zg, k)
        });
        args.push(lv);
    }
    let spec = LinearGaussianSpec {
        y,
        design: df,
        n,
        p: pf,
        offset: OffsetKind::None,
        noise: NoiseKind::PerRowLogVariance,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();

    let c = contract(7);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let hw = hardware();
    let dec = dispatch(&input, &hw, &c);
    assert_eq!(dec.route, Route::IltCsir(IltSampler::B), "{dec:?}");
    let out = infer(&input, &hw, &c).unwrap();
    let res = out.result();
    let rhat = res.diagnostics.rhat.unwrap();
    assert!(rhat < 1.05, "R-hat {rhat}");
    assert!(res.diagnostics.n_evals > 0, "expected n_evals > 0");
    assert_eq!(res.full_draws[0].len(), graph.dim());
}

#[test]
fn heteroscedastic_per_row_log_variance_recovers_log_sigma_intercept() {
    let (n, pf, pg) = (60, 6, 4);
    let mu_g_true = -1.2;
    let mut df = vec![0.0; n * pf];
    let mut dg = vec![0.0; n * pg];
    let mut g = rng(42);
    let mut y = vec![0.0; n];
    for r in 0..n {
        let x = -1.0 + 2.0 * (r as f64 + 0.5) / n as f64;
        for k in 0..pf {
            df[r * pf + k] = (k as f64 * std::f64::consts::PI * x).cos();
        }
        for k in 0..pg {
            dg[r * pg + k] = (k as f64 * std::f64::consts::PI * x).cos() * 0.25;
        }
        let lsig = mu_g_true + 0.3 * x;
        y[r] = 0.8 * (-1.5 * x * x).exp() + lsig.exp() * g.normal_f64();
    }
    let mut graph = FactorGraph::new();
    let mu_g = graph
        .add_block("mu_g", VarType::Continuous, &[], false)
        .unwrap();
    let f = graph
        .add_block("f", VarType::Continuous, &[pf], false)
        .unwrap();
    let zg = graph
        .add_block("z_g", VarType::Continuous, &[pg], true)
        .unwrap();
    graph
        .add_factor(
            "mu_g_prior",
            FactorKind::Normal,
            &[graph.var(mu_g, 0), Expr::c(-1.0), Expr::c(1.0)],
        )
        .unwrap();
    for k in 0..pf {
        graph
            .add_factor(
                format!("f_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(f, k)],
            )
            .unwrap();
    }
    for k in 0..pg {
        graph
            .add_factor(
                format!("zg_prior[{k}]"),
                FactorKind::StdNormal,
                &[graph.var(zg, k)],
            )
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..pf).map(|k| graph.var(f, k)).collect();
    for r in 0..n {
        let lsig = (0..pg).fold(graph.var(mu_g, 0), |acc, k| {
            acc + Expr::c(dg[r * pg + k]) * graph.var(zg, k)
        });
        // PerRowLogVariance expects log(sigma^2) = 2 * log(sigma).
        args.push(lsig * Expr::c(2.0));
    }
    let spec = LinearGaussianSpec {
        y: y.clone(),
        design: df.clone(),
        n,
        p: pf,
        offset: OffsetKind::None,
        noise: NoiseKind::PerRowLogVariance,
        hoisted: None,
    };
    graph
        .add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();

    // Verify graph log-density matches -0.5 * ((y - f) / exp(lsig))^2 - lsig - 0.5 ln(2 pi).
    let probe = vec![0.1; graph.dim()];
    let got_lp = graph.eval_log_density(&probe).unwrap();
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let mut expected_lp = -0.5 * (probe[0] + 1.0).powi(2) - half_ln_2pi;
    for k in 0..(pf + pg) {
        expected_lp += -0.5 * probe[1 + k].powi(2) - half_ln_2pi;
    }
    for r in 0..n {
        let mut f_r = 0.0;
        for k in 0..pf {
            f_r += df[r * pf + k] * probe[1 + k];
        }
        let mut lsig = probe[0];
        for k in 0..pg {
            lsig += dg[r * pg + k] * probe[1 + pf + k];
        }
        let sig = lsig.exp();
        expected_lp += -0.5 * ((y[r] - f_r) / sig).powi(2) - lsig - half_ln_2pi;
    }
    assert!(
        (got_lp - expected_lp).abs() < 1e-10,
        "log-density mismatch: got {got_lp}, expected {expected_lp}"
    );

    let c = contract(11);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let hw = hardware();
    let dec = dispatch(&input, &hw, &c);
    assert_eq!(dec.route, Route::IltCsir(IltSampler::B), "{dec:?}");
    let out = infer(&input, &hw, &c).unwrap();
    let res = out.result();
    let rhat = res.diagnostics.rhat.unwrap();
    assert!(rhat < 1.05, "R-hat {rhat}");
    let mu_col: Vec<f64> = res.full_draws.iter().map(|x| x[0]).collect();
    let (mu_mean, _) = mean_sd(&mu_col);
    assert!(
        (-1.8..-0.6).contains(&mu_mean),
        "mu_g mean {mu_mean} should recover ~{mu_g_true} (not 2x)"
    );
}

/// End-to-end `run_cascade_v06` benchmark for 10WH Win #4 (IR `LinearGaussian`, `MultiNormalPrec`, `GpMarginal`).
/// Run with:
/// `cargo test --release -p numenomics-vnext --test integration gp_models::bench_e2e_cascade_v06_ir_models -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark"]
fn bench_e2e_cascade_v06_ir_models() {
    use numenomics_ir::graph::{MvnPrecSpec, PrecisionKind};
    use numenomics_ir::planner::gp_marginal::{GpKernel, GpMarginalModel};
    use numenomics_vnext::cascade::v06::{V06RunConfig, run_cascade_v06};
    use numenomics_vnext::target::{GraphTarget, Target};
    use std::time::Instant;

    let mut r = rng(4242);
    let cfg = V06RunConfig {
        n_chains: 2,
        draws_per_chain: 40,
        seed: 7,
        parallel_chains: false,
        ..V06RunConfig::default()
    };

    // 1. End-to-end `run_cascade_v06` on IR hoisted LinearGaussian (P=60, N=1000)
    {
        let (n, p) = (1000, 60);
        let design: Vec<f64> = (0..n * p).map(|_| 0.25 * r.normal_f64()).collect();
        let y: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[p], false).unwrap();
        let sigma = g
            .add_block(
                "sigma",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        for j in 0..p {
            g.add_factor(format!("xp[{j}]"), FactorKind::StdNormal, &[g.var(x, j)])
                .unwrap();
        }
        g.add_factor(
            "sp",
            FactorKind::Normal,
            &[g.var(sigma, 0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        let mut args: Vec<Expr> = (0..p).map(|j| g.var(x, j)).collect();
        args.push(g.var(sigma, 0));
        let mut spec = LinearGaussianSpec {
            y,
            design,
            n,
            p,
            offset: OffsetKind::None,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        };
        spec.hoist();
        g.add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
            .unwrap();
        let target = GraphTarget::new(std::sync::Arc::new(g));
        let t0 = Instant::now();
        let out = run_cascade_v06(&target, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_draws: usize = out.chains.iter().map(Vec::len).sum();
        println!(
            "E2E run_cascade_v06 LinearGaussian (P={p}, N={n}): {ms:.1} ms (evals={}, draws={n_draws})",
            out.diagnostics.total_evals,
        );
    }

    // 2. End-to-end `run_cascade_v06` on IR MultiNormalPrec (D=60)
    {
        let d = 60;
        let mut q0 = vec![0.0; d * d];
        for i in 0..d {
            q0[i * d + i] = 2.5;
            if i + 1 < d {
                q0[i * d + i + 1] = -0.7;
                q0[(i + 1) * d + i] = -0.7;
            }
        }
        let mut l = q0.clone();
        numenomics_ir::linalg::cholesky_f64(&mut l, d).unwrap();
        let log_det_q0 = numenomics_ir::linalg::chol_log_det(&l, d);
        let mut g = FactorGraph::new();
        let x = g.add_block("x", VarType::Continuous, &[d], false).unwrap();
        let s = g
            .add_block(
                "s",
                VarType::Constrained(SupportConstraint::LowerBound(0.0)),
                &[],
                false,
            )
            .unwrap();
        g.add_factor(
            "sp",
            FactorKind::Normal,
            &[g.var(s, 0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        let mut args: Vec<Expr> = (0..d).map(|i| g.var(x, i)).collect();
        args.extend((0..d).map(|_| Expr::c(0.0)));
        args.push(g.var(s, 0));
        g.add_factor(
            "mvn",
            FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec {
                d,
                prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
            })),
            &args,
        )
        .unwrap();
        let target = GraphTarget::new(std::sync::Arc::new(g));
        let t0 = Instant::now();
        let out = run_cascade_v06(&target, &cfg);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let n_draws: usize = out.chains.iter().map(Vec::len).sum();
        println!(
            "E2E run_cascade_v06 MultiNormalPrec (D={d}): {ms:.1} ms (evals={}, draws={n_draws})",
            out.diagnostics.total_evals,
        );
    }

    // 3. End-to-end `run_cascade_v06` on GpMarginalModel (N=120) hyperparameter target + conditional readout
    {
        struct GpHyperTarget(GpMarginalModel);
        impl Target for GpHyperTarget {
            fn dim(&self) -> usize {
                3
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let (a, l, s) = (x[0].exp(), x[1].exp(), x[2].exp());
                let prior = -0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                self.0
                    .marginal_log_density(None, a, l, s)
                    .map_or(f64::NEG_INFINITY, |lz| lz + prior)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let (a, l, s) = (x[0].exp(), x[1].exp(), x[2].exp());
                let prior = -0.5 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
                if let Ok(g) = self.0.marginal_log_density_grad(None, a, l, s) {
                    grad[0] = g.d_alpha * a - x[0];
                    grad[1] = g.d_ell * l - x[1];
                    grad[2] = g.d_sigma * s - x[2];
                    g.log_z + prior
                } else {
                    grad.fill(0.0);
                    f64::NEG_INFINITY
                }
            }
        }
        let n = 120_usize;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (4.0 * i as f64 / n as f64).sin() + 0.15 * r.normal_f64())
            .collect();
        let model = GpMarginalModel::new(xs, 1, y, GpKernel::SquaredExponential).unwrap();
        let target = GpHyperTarget(model);
        let t0 = Instant::now();
        let out = run_cascade_v06(&target, &cfg);
        let sample_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        for d in out.chains.iter().flatten().take(20) {
            let _ = target
                .0
                .conditional(None, d[0].exp(), d[1].exp(), d[2].exp())
                .unwrap();
        }
        let cond_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!(
            "E2E run_cascade_v06 GpMarginal (N={n}): sample={sample_ms:.1} ms (evals={}), 20x conditional={cond_ms:.1} ms",
            out.diagnostics.total_evals
        );
    }
}
