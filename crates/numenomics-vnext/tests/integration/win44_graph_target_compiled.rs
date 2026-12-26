//! Win #44: `CompiledDensity` wired into `GraphTarget` (and end-to-end `vNext::infer`).
//!
//! Includes exact parity tests, adversarial/edge-case tests, multi-threaded Rayon concurrency
//! tests, and an ignored release benchmark harness (`bench_win44_graph_compiled`).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::common;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use common::hardware;
use numenomics_core::oracle::{DensityOracle, EvalOutcome, GradEvaluator, NormalizationProvenance};
use numenomics_ir::graph::{
    BlockId, Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind, TableSpec,
    UnOp,
};
use numenomics_ir::oracle::GraphOracle;
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_vnext::target::{GraphTarget, MixedTarget, Target};
use numenomics_vnext::types::ModelInput;
use numenomics_vnext::{UserContract, infer, infer_fast_approx};

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));
const REAL: VarType = VarType::Continuous;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform();
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
    }
}

fn add_block(g: &mut FactorGraph, name: &str, ty: VarType, n: usize) -> BlockId {
    g.add_block(name, ty, &[n], false).unwrap()
}

fn add_factor(g: &mut FactorGraph, kind: FactorKind, args: &[Expr]) {
    let label = format!("f{}", g.factors().len());
    g.add_factor(label, kind, args).unwrap();
}

fn build_linear_regression(n: usize, p: usize, seed: u64) -> FactorGraph {
    let mut rng = SplitMix64(seed);
    let design: Vec<f64> = (0..n * p).map(|_| rng.normal() * 0.5).collect();
    let true_beta: Vec<f64> = (0..p)
        .map(|j| if j % 2 == 0 { 0.3 } else { -0.2 })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let mut m = 0.5;
            for j in 0..p {
                m += design[i * p + j] * true_beta[j];
            }
            m + 0.8 * rng.normal()
        })
        .collect();
    let mut g = FactorGraph::new();
    let beta = add_block(&mut g, "beta", REAL, p);
    let intercept = add_block(&mut g, "intercept", REAL, 1);
    let sigma = add_block(&mut g, "sigma", POS, 1);
    for j in 0..p {
        let args = [g.var(beta, j), Expr::c(0.0), Expr::c(2.0)];
        add_factor(&mut g, FactorKind::Normal, &args);
    }
    let args = [g.var(intercept, 0), Expr::c(0.0), Expr::c(5.0)];
    add_factor(&mut g, FactorKind::Normal, &args);
    let args = [g.var(sigma, 0), Expr::c(2.0), Expr::c(2.0)];
    add_factor(&mut g, FactorKind::Gamma, &args);
    let mut args: Vec<Expr> = (0..p).map(|j| g.var(beta, j)).collect();
    args.push(g.var(intercept, 0));
    args.push(g.var(sigma, 0));
    let spec = LinearGaussianSpec {
        y,
        design,
        n,
        p,
        offset: OffsetKind::Scalar,
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    add_factor(&mut g, FactorKind::LinearGaussian(Box::new(spec)), &args);
    g
}

fn build_logistic_regression(n: usize, p: usize, seed: u64) -> FactorGraph {
    let mut rng = SplitMix64(seed);
    let mut g = FactorGraph::new();
    let beta = add_block(&mut g, "beta", REAL, p);
    let intercept = add_block(&mut g, "intercept", REAL, 1);
    for j in 0..p {
        let args = [g.var(beta, j), Expr::c(0.0), Expr::c(1.5)];
        add_factor(&mut g, FactorKind::Normal, &args);
    }
    let args = [g.var(intercept, 0), Expr::c(0.0), Expr::c(2.0)];
    add_factor(&mut g, FactorKind::Normal, &args);
    let true_beta: Vec<f64> = (0..p)
        .map(|j| {
            if j < 3 {
                0.5
            } else {
                0.05 * ((j % 3) as f64 - 1.0)
            }
        })
        .collect();
    for _ in 0..n {
        let mut eta = g.var(intercept, 0);
        let mut true_eta = 0.2;
        for (j, &tb) in true_beta.iter().enumerate() {
            let xij = rng.normal() * 0.5;
            eta = eta + g.var(beta, j) * Expr::c(xij);
            true_eta += xij * tb;
        }
        let prob = 1.0 / (1.0 + (-true_eta).exp());
        let y = rng.uniform() < prob;
        add_factor(&mut g, FactorKind::BernoulliLogit { y }, &[eta]);
    }
    g
}

fn build_hierarchical_funnel(k: usize, seed: u64) -> FactorGraph {
    let mut rng = SplitMix64(seed);
    let mut g = FactorGraph::new();
    let mu = add_block(&mut g, "mu", REAL, 1);
    let log_tau = add_block(&mut g, "log_tau", REAL, 1);
    let theta = add_block(&mut g, "theta", REAL, k);
    let args = [g.var(mu, 0), Expr::c(0.0), Expr::c(3.0)];
    add_factor(&mut g, FactorKind::Normal, &args);
    let args = [g.var(log_tau, 0), Expr::c(0.0), Expr::c(1.0)];
    add_factor(&mut g, FactorKind::Normal, &args);
    let tau = g.var(log_tau, 0).exp();
    for j in 0..k {
        let args = [g.var(theta, j), g.var(mu, 0), tau.clone()];
        add_factor(&mut g, FactorKind::Normal, &args);
        let y = 0.3 + 0.6 * rng.normal();
        let args = [Expr::c(y), g.var(theta, j), Expr::c(0.8)];
        add_factor(&mut g, FactorKind::Normal, &args);
    }
    g
}

fn bench_target_and_oracle(label: &str, graph: FactorGraph, iters: usize) {
    let d = graph.dim();
    let mut rng = SplitMix64(0x10_44);
    let pts: Vec<Vec<f64>> = (0..16)
        .map(|_| (0..d).map(|_| 0.3 * rng.normal()).collect())
        .collect();
    let g_arc = Arc::new(graph);
    let target = GraphTarget::new(Arc::clone(&g_arc));
    let oracle = GraphOracle::new(Arc::clone(&g_arc), label);
    let mut eval = oracle.acquire_evaluator().unwrap();
    let mut grad = vec![0.0; d];

    // Warmup
    for p in &pts {
        black_box(target.log_density_grad(p, &mut grad));
        let _ = black_box(eval.log_density_grad(p, &mut grad).unwrap());
    }

    let t0 = Instant::now();
    let mut sum_t = 0.0;
    for i in 0..iters {
        let p = &pts[i & 15];
        sum_t += target.log_density_grad(p, &mut grad);
        black_box(&grad);
    }
    let dt_target = t0.elapsed();

    let t1 = Instant::now();
    let mut sum_o = 0.0;
    for i in 0..iters {
        let p = &pts[i & 15];
        if let EvalOutcome::Finite(v) = eval.log_density_grad(p, &mut grad).unwrap() {
            sum_o += v;
        }
        black_box(&grad);
    }
    let dt_oracle = t1.elapsed();

    println!(
        "{label:28} | dim={d:3} | iters={iters:5} | GraphTarget={:8.3} us/eval | GraphOracle={:8.3} us/eval | chk=({:.3}, {:.3})",
        dt_target.as_secs_f64() * 1e6 / iters as f64,
        dt_oracle.as_secs_f64() * 1e6 / iters as f64,
        sum_t / iters as f64,
        sum_o / iters as f64,
    );
}

#[test]
#[ignore = "release microbenchmark harness for Win #44 before/after comparison"]
fn bench_win44_graph_compiled() {
    println!("=== Win #44 GraphTarget / GraphOracle Benchmark ===");
    bench_target_and_oracle("linreg_N500_p20", build_linear_regression(500, 20, 1), 2000);
    bench_target_and_oracle(
        "linreg_N2000_p30",
        build_linear_regression(2000, 30, 2),
        1000,
    );
    bench_target_and_oracle(
        "logreg_N500_p20",
        build_logistic_regression(500, 20, 3),
        500,
    );
    bench_target_and_oracle(
        "logreg_N2000_p30",
        build_logistic_regression(2000, 30, 4),
        200,
    );
    bench_target_and_oracle("funnel_K50", build_hierarchical_funnel(50, 5), 5000);
    bench_target_and_oracle("funnel_K200", build_hierarchical_funnel(200, 6), 2000);

    // End-to-end vNext infer_fast_approx (Pathfinder) & infer (TCE) on logistic regression (N=300, p=12)
    let logreg = build_logistic_regression(300, 12, 7);
    let input = ModelInput::from_graph(&logreg, 256 << 20).unwrap();
    let contract = UserContract {
        epsilon: 0.2,
        budget_evals: 20_000,
        seed: 42,
        ..UserContract::default()
    };
    let hw = hardware();

    let t_pf = Instant::now();
    let pf = infer_fast_approx(&input, &hw, &contract).unwrap();
    let dt_pf = t_pf.elapsed();
    let pf_mean0 = pf.draws.iter().map(|d| d[0]).sum::<f64>() / pf.draws.len().max(1) as f64;
    println!(
        "e2e_pathfinder_logreg_300x12 | wall={:8.2} ms | draws={} | mean[0]={:.5}",
        dt_pf.as_secs_f64() * 1e3,
        pf.draws.len(),
        pf_mean0,
    );

    let t_inf = Instant::now();
    let out = infer(&input, &hw, &contract).unwrap();
    let dt_inf = t_inf.elapsed();
    let res = out.result();
    let n_draws = res.draws.len();
    let mean0 = res.draws.iter().map(|d| d[0]).sum::<f64>() / n_draws.max(1) as f64;
    println!(
        "e2e_infer_logreg_300x12      | wall={:8.2} ms | draws={} | mean[0]={:.5}",
        dt_inf.as_secs_f64() * 1e3,
        n_draws,
        mean0,
    );

    // End-to-end vNext infer on hierarchical funnel (K=50)
    let funnel = build_hierarchical_funnel(50, 8);
    let input_f = ModelInput::from_graph(&funnel, 256 << 20).unwrap();
    let t_f = Instant::now();
    let out_f = infer_fast_approx(&input_f, &hw, &contract).unwrap();
    let dt_f = t_f.elapsed();
    let f_mean0 = out_f.draws.iter().map(|d| d[0]).sum::<f64>() / out_f.draws.len().max(1) as f64;
    println!(
        "e2e_pathfinder_funnel_K50    | wall={:8.2} ms | draws={} | mean[0]={:.5}",
        dt_f.as_secs_f64() * 1e3,
        out_f.draws.len(),
        f_mean0,
    );
}

fn assert_target_matches_graph(g: FactorGraph, name: &str, expect_compiled: bool) {
    let d = g.dim();
    let g_arc = Arc::new(g);
    let target = GraphTarget::new(Arc::clone(&g_arc));
    assert_eq!(
        target.is_compiled(),
        expect_compiled,
        "{name}: expected is_compiled={expect_compiled}"
    );
    assert_eq!(target.normalization(), NormalizationProvenance::Exact);

    let mut rng = SplitMix64(0x44_00_01);
    for k in 0..8 {
        let scale = [0.15, 0.6, 1.3][k % 3];
        let x: Vec<f64> = (0..d).map(|_| scale * rng.normal()).collect();

        let ref_lp = g_arc.eval_log_density(&x).unwrap();
        let mut ref_grad = vec![0.0; d];
        let ref_lp_g = g_arc.eval_log_density_grad(&x, &mut ref_grad).unwrap();
        assert!(
            ref_lp.is_finite() && ref_lp_g.is_finite(),
            "{name}: non-finite ref"
        );

        let got_lp = target.log_density(&x);
        let mut got_grad = vec![f64::NAN; d];
        let got_lp_g = target.log_density_grad(&x, &mut got_grad);

        assert!(
            (got_lp - ref_lp).abs() <= 1e-11 * (1.0 + ref_lp.abs()),
            "{name}: lp mismatch got={got_lp} ref={ref_lp} diff={:e}",
            (got_lp - ref_lp).abs()
        );
        assert!(
            (got_lp_g - ref_lp_g).abs() <= 1e-11 * (1.0 + ref_lp_g.abs()),
            "{name}: lp_grad mismatch got={got_lp_g} ref={ref_lp_g}"
        );
        assert_eq!(
            got_lp.to_bits(),
            got_lp_g.to_bits(),
            "{name}: value-only vs grad-value mismatch"
        );
        let g_scale = ref_grad.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (i, (&a, &b)) in got_grad.iter().zip(&ref_grad).enumerate() {
            assert!(
                (a - b).abs() <= 1e-11 * g_scale,
                "{name}: grad[{i}] got={a} ref={b} diff={:e}",
                (a - b).abs()
            );
        }
    }
}

#[test]
fn graph_target_exact_normalized_parity_all_families() {
    assert_target_matches_graph(build_linear_regression(120, 6, 11), "linreg_qr", true);
    assert_target_matches_graph(build_logistic_regression(60, 5, 12), "logreg", true);
    assert_target_matches_graph(build_hierarchical_funnel(25, 13), "funnel_K25", true);

    // Student-t + Cauchy + Gamma + Exponential + Poisson + constant shift + bounded/upper
    let mut g = FactorGraph::new();
    let x = add_block(&mut g, "x", REAL, 3);
    let p = add_block(&mut g, "p", POS, 3);
    let b = add_block(
        &mut g,
        "b",
        VarType::Constrained(SupportConstraint::Bounded { lo: -1.0, hi: 4.0 }),
        1,
    );
    let u = add_block(
        &mut g,
        "u",
        VarType::Constrained(SupportConstraint::UpperBound(2.0)),
        1,
    );
    let a = [g.var(x, 0), g.var(p, 0), g.var(x, 1), g.var(p, 1)];
    add_factor(&mut g, FactorKind::StudentT, &a);
    let a = [g.var(x, 1), g.var(b, 0), g.var(p, 2)];
    add_factor(&mut g, FactorKind::Cauchy, &a);
    let a = [g.var(p, 0), g.var(p, 1), g.var(p, 2)];
    add_factor(&mut g, FactorKind::Gamma, &a);
    let a = [g.var(p, 1), g.var(p, 2)];
    add_factor(&mut g, FactorKind::Exponential, &a);
    let a = [g.var(x, 0).exp()];
    add_factor(&mut g, FactorKind::Poisson { k: 3 }, &a);
    let a = [g.var(u, 0), g.var(x, 2), g.var(p, 0)];
    add_factor(&mut g, FactorKind::Normal, &a);
    let shift = Expr::c(-42.5) + g.var(x, 2).apply(UnOp::Cos) * Expr::c(0.25);
    add_factor(&mut g, FactorKind::Expression, &[shift]);

    assert_target_matches_graph(g, "multi_family_const_shift", true);
}

#[test]
fn graph_target_discrete_and_unsupported_fallback() {
    // Discrete graph: n_discrete() > 0 MUST stay on FactorGraph
    {
        let mut g = FactorGraph::new();
        let x = add_block(&mut g, "x", REAL, 1);
        let z = add_block(&mut g, "z", VarType::Ordinal { lo: -1, hi: 1 }, 1);
        let a = [g.var(x, 0)];
        add_factor(&mut g, FactorKind::StdNormal, &a);
        let spec = TableSpec {
            vars: vec![g.blocks()[z.0].con_offset],
            cards: vec![3],
            los: vec![-1],
        };
        let tbl = [
            -g.var(x, 0) * Expr::c(0.5),
            Expr::c(0.0),
            g.var(x, 0) * Expr::c(0.5),
        ];
        add_factor(
            &mut g,
            FactorKind::FiniteDiscreteTable(Box::new(spec)),
            &tbl,
        );

        let g_arc = Arc::new(g);
        let target = GraphTarget::new(Arc::clone(&g_arc)).with_discrete(vec![1]);
        assert!(!target.is_compiled());
        let mut got_g = [0.0];
        let mut ref_g = [0.0];
        let ref_lp = g_arc
            .eval_log_density_grad_mixed(&[0.6], &[1], &mut ref_g)
            .unwrap();
        let got_lp = target.log_density_grad(&[0.6], &mut got_g);
        assert_eq!(got_lp.to_bits(), ref_lp.to_bits());
        assert_eq!(got_g[0].to_bits(), ref_g[0].to_bits());

        // MixedTarget path also exact
        let mut mix_g = [0.0];
        let mix_lp = target.log_density_grad_mixed(&[0.6], &[1], &mut mix_g);
        assert_eq!(mix_lp.to_bits(), ref_lp.to_bits());
        assert_eq!(mix_g[0].to_bits(), ref_g[0].to_bits());
    }

    // Passing spurious discrete vector to a continuous graph disables compiled fast path
    // so dimension mismatch returns -inf cleanly matching FactorGraph
    {
        let mut g = FactorGraph::new();
        let x = add_block(&mut g, "x", REAL, 1);
        let a = [g.var(x, 0)];
        add_factor(&mut g, FactorKind::StdNormal, &a);
        let target = GraphTarget::new(Arc::new(g)).with_discrete(vec![0]);
        assert!(!target.is_compiled());
        assert_eq!(target.log_density(&[0.0]), f64::NEG_INFINITY);
    }

    // Non-elementwise transform (Simplex): clean fallback
    {
        let mut g = FactorGraph::new();
        let s = add_block(
            &mut g,
            "s",
            VarType::Constrained(SupportConstraint::Simplex),
            3,
        );
        let a = [g.var(s, 0).ln() + g.var(s, 1).ln() + g.var(s, 2).ln()];
        add_factor(&mut g, FactorKind::Expression, &a);
        assert_target_matches_graph(g, "simplex_fallback", false);
    }
}

#[test]
fn graph_target_bad_conditions_and_boundary_parity() {
    let mut g = FactorGraph::new();
    let x = add_block(&mut g, "x", REAL, 2);
    for y in [0.25, -0.75] {
        let a = [Expr::c(y), g.var(x, 0), g.var(x, 1)];
        add_factor(&mut g, FactorKind::Normal, &a);
    }
    let g_arc = Arc::new(g);
    let target = GraphTarget::new(Arc::clone(&g_arc));
    assert!(target.is_compiled());

    for bad in [
        [0.0, -1.0],
        [0.0, 0.0],
        [f64::NAN, 1.0],
        [f64::INFINITY, 1.0],
        [f64::NEG_INFINITY, 1.0],
    ] {
        let lp = target.log_density(&bad);
        assert_eq!(lp, f64::NEG_INFINITY, "bad={bad:?}");
        let mut grad = [42.0; 2];
        let lp_g = target.log_density_grad(&bad, &mut grad);
        assert_eq!(lp_g, f64::NEG_INFINITY, "grad bad={bad:?}");
    }

    // Dimension mismatches return -inf without panicking
    assert_eq!(target.log_density(&[0.5]), f64::NEG_INFINITY);
    let mut short_grad = [0.0; 1];
    assert_eq!(
        target.log_density_grad(&[0.5, 1.0], &mut short_grad),
        f64::NEG_INFINITY
    );

    // Valid interior point after bad inputs stays exact
    let mut got_g = [0.0; 2];
    let mut ref_g = [0.0; 2];
    let ref_lp = g_arc
        .eval_log_density_grad(&[0.1, 1.2], &mut ref_g)
        .unwrap();
    let got_lp = target.log_density_grad(&[0.1, 1.2], &mut got_g);
    assert!((got_lp - ref_lp).abs() < 1e-12);
    for (a, b) in got_g.iter().zip(&ref_g) {
        assert!((a - b).abs() < 1e-12);
    }

    // dim = 1
    {
        let mut g1 = FactorGraph::new();
        let x = add_block(&mut g1, "x", REAL, 1);
        let a = [g1.var(x, 0), Expr::c(-0.5), Expr::c(1.3)];
        add_factor(&mut g1, FactorKind::Normal, &a);
        assert_target_matches_graph(g1, "dim1", true);
    }

    // Zero-factor graph
    {
        let mut g0 = FactorGraph::new();
        let _ = add_block(&mut g0, "x", REAL, 2);
        let _ = add_block(&mut g0, "p", POS, 1);
        assert_target_matches_graph(g0, "zero_factor", true);
    }

    // dim = 0 constant-only graph
    {
        let mut gc = FactorGraph::new();
        add_factor(&mut gc, FactorKind::Expression, &[Expr::c(2.75)]);
        assert_target_matches_graph(gc, "dim0_const", true);
    }
}

#[test]
fn graph_target_concurrent_threads_and_alternating_targets() {
    let t1 = GraphTarget::new(Arc::new(build_logistic_regression(40, 6, 71)));
    let t2 = GraphTarget::new(Arc::new(build_hierarchical_funnel(15, 72)));
    assert!(t1.is_compiled() && t2.is_compiled());

    let mut rng = SplitMix64(0x77_44);
    let pts1: Vec<Vec<f64>> = (0..24)
        .map(|_| (0..t1.dim()).map(|_| 0.4 * rng.normal()).collect())
        .collect();
    let pts2: Vec<Vec<f64>> = (0..24)
        .map(|_| (0..t2.dim()).map(|_| 0.4 * rng.normal()).collect())
        .collect();

    // Sequential reference
    let exp1: Vec<(u64, Vec<u64>)> = pts1
        .iter()
        .map(|p| {
            let mut g = vec![0.0; t1.dim()];
            let lp = t1.log_density_grad(p, &mut g);
            (lp.to_bits(), g.into_iter().map(f64::to_bits).collect())
        })
        .collect();
    let exp2: Vec<(u64, Vec<u64>)> = pts2
        .iter()
        .map(|p| {
            let mut g = vec![0.0; t2.dim()];
            let lp = t2.log_density_grad(p, &mut g);
            (lp.to_bits(), g.into_iter().map(f64::to_bits).collect())
        })
        .collect();

    // Multi-threaded concurrent evaluation alternating two distinct targets on shared TLS scratch
    std::thread::scope(|s| {
        for _ in 0..8 {
            let t1 = &t1;
            let t2 = &t2;
            let pts1 = &pts1;
            let pts2 = &pts2;
            let exp1 = &exp1;
            let exp2 = &exp2;
            s.spawn(move || {
                let mut g1 = vec![0.0; t1.dim()];
                let mut g2 = vec![0.0; t2.dim()];
                for idx in 0..pts1.len() {
                    let lp1 = t1.log_density_grad(&pts1[idx], &mut g1);
                    assert_eq!(lp1.to_bits(), exp1[idx].0);
                    for (a, &b) in g1.iter().zip(&exp1[idx].1) {
                        assert_eq!(a.to_bits(), b);
                    }
                    let lp2 = t2.log_density_grad(&pts2[idx], &mut g2);
                    assert_eq!(lp2.to_bits(), exp2[idx].0);
                    for (a, &b) in g2.iter().zip(&exp2[idx].1) {
                        assert_eq!(a.to_bits(), b);
                    }
                }
            });
        }
    });
}

#[test]
fn graph_target_e2e_vnext_infer_smoke() {
    let g = build_logistic_regression(30, 4, 99);
    let input = ModelInput::from_graph(&g, 256 << 20).unwrap();
    let c = UserContract {
        epsilon: 0.25,
        budget_evals: 4_000,
        seed: 7,
        ..UserContract::default()
    };
    let pf = infer_fast_approx(&input, &hardware(), &c).unwrap();
    assert_ne!(pf.draws.len(), 0);
    assert!(pf.draws[0].iter().all(|v| v.is_finite()));
}
