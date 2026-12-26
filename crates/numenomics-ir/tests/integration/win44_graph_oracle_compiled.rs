//! Win #44: `CompiledDensity` wired into `GraphOracle` / `GraphEvaluator`.
//!
//! Verifies exact normalized log-density and gradient parity (<= 1e-11, including exact
//! normalizing constants), clean fallback for discrete and uncovered graphs, exact boundary /
//! non-finite outcome parity (`OutsideSupport` vs `NonFiniteOutput` vs `DimensionMismatch`),
//! and bit-identical multi-threaded worker evaluations.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]

use super::common;
use std::sync::Arc;

use common::rng;
use numenomics_core::oracle::{
    DensityEvaluator, DensityOracle, EvalOutcome, GradEvaluator, LocalOracle,
    NormalizationProvenance, OracleError, SyncOracle,
};
use numenomics_ir::graph::{
    BlockId, Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind, TableSpec,
    UnOp,
};
use numenomics_ir::oracle::GraphOracle;
use numenomics_ir::schema::{SupportConstraint, VarType};

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));
const REAL: VarType = VarType::Continuous;

fn add_block(g: &mut FactorGraph, name: &str, ty: VarType, n: usize) -> BlockId {
    g.add_block(name, ty, &[n], false).unwrap()
}

fn add_factor(g: &mut FactorGraph, kind: FactorKind, args: &[Expr]) {
    let label = format!("f{}", g.factors().len());
    g.add_factor(label, kind, args).unwrap();
}

fn assert_oracle_matches_graph(g: FactorGraph, name: &str, expect_compiled: bool) {
    let d = g.dim();
    let g_arc = Arc::new(g);
    let oracle = GraphOracle::new(Arc::clone(&g_arc), name);
    assert_eq!(
        oracle.is_compiled(),
        expect_compiled,
        "{name}: expected is_compiled={expect_compiled}"
    );
    let desc = oracle.descriptor();
    let sem = desc.kind.density_semantics().expect("density semantics");
    assert_eq!(sem.normalization, NormalizationProvenance::Exact);

    let mut eval = oracle.acquire_evaluator().unwrap();
    let mut r = rng(4401);
    for k in 0..8 {
        let scale = [0.15, 0.6, 1.3][k % 3];
        let x: Vec<f64> = (0..d).map(|_| scale * r.normal_f64()).collect();

        let ref_lp = g_arc.eval_log_density(&x).unwrap();
        let mut ref_grad = vec![0.0; d];
        let ref_lp_g = g_arc.eval_log_density_grad(&x, &mut ref_grad).unwrap();
        assert!(
            ref_lp.is_finite() && ref_lp_g.is_finite(),
            "{name}: non-finite ref"
        );

        let EvalOutcome::Finite(got_lp) = eval.log_density(&x).unwrap() else {
            panic!("{name}: expected Finite log_density");
        };
        let mut got_grad = vec![f64::NAN; d];
        let EvalOutcome::Finite(got_lp_g) = eval.log_density_grad(&x, &mut got_grad).unwrap()
        else {
            panic!("{name}: expected Finite log_density_grad");
        };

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
fn graph_oracle_exact_normalized_parity_all_families() {
    // 1. Linear Gaussian regression (exercises QR sufficient-statistic reduction)
    {
        let mut r = rng(101);
        let (n, p) = (120, 6);
        let design: Vec<f64> = (0..n * p).map(|_| r.normal_f64() * 0.5).collect();
        let y: Vec<f64> = (0..n).map(|_| 1.5 + r.normal_f64()).collect();
        let mut g = FactorGraph::new();
        let b = add_block(&mut g, "b", REAL, p);
        let o = add_block(&mut g, "o", REAL, 1);
        let s = add_block(&mut g, "s", POS, 1);
        let mut args: Vec<Expr> = (0..p).map(|j| g.var(b, j)).collect();
        args.extend([g.var(o, 0), g.var(s, 0)]);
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
        assert_oracle_matches_graph(g, "linear_gaussian_qr", true);
    }

    // 2. Student-t + Cauchy + Gamma + Exponential + LogNormal + Beta + Poisson + Constant shift
    {
        let mut g = FactorGraph::new();
        let x = add_block(&mut g, "x", REAL, 3);
        let p = add_block(&mut g, "p", POS, 4);
        let u = add_block(
            &mut g,
            "u",
            VarType::Constrained(SupportConstraint::Bounded { lo: -2.0, hi: 5.0 }),
            1,
        );
        let hi = add_block(
            &mut g,
            "hi",
            VarType::Constrained(SupportConstraint::UpperBound(3.0)),
            1,
        );

        let a = [g.var(x, 0), g.var(p, 0), g.var(x, 1), g.var(p, 1)];
        add_factor(&mut g, FactorKind::StudentT, &a);
        let a = [g.var(x, 1), g.var(u, 0), g.var(p, 2)];
        add_factor(&mut g, FactorKind::Cauchy, &a);
        let a = [g.var(p, 0), g.var(p, 1), g.var(p, 2)];
        add_factor(&mut g, FactorKind::Gamma, &a);
        let a = [g.var(p, 3), g.var(p, 1), g.var(p, 2)];
        add_factor(&mut g, FactorKind::InvGamma, &a);
        let a = [g.var(p, 1), g.var(p, 2)];
        add_factor(&mut g, FactorKind::Exponential, &a);
        let a = [g.var(p, 2), g.var(hi, 0), g.var(p, 3)];
        add_factor(&mut g, FactorKind::LogNormal, &a);
        let a = [g.var(x, 2).sigmoid(), g.var(p, 0), g.var(p, 1)];
        add_factor(&mut g, FactorKind::Beta, &a);
        let a = [g.var(x, 0).exp()];
        add_factor(&mut g, FactorKind::Poisson { k: 5 }, &a);
        let a = [g.var(x, 1).exp()];
        add_factor(&mut g, FactorKind::Poisson { k: 0 }, &a);
        // Constant-shift expression (verifies exact additive constants are never dropped)
        let shift = Expr::c(17.25) + g.var(x, 2).apply(UnOp::Sin) * Expr::c(0.5);
        add_factor(&mut g, FactorKind::Expression, &[shift]);

        assert_oracle_matches_graph(g, "mixed_families_const_shift", true);
    }

    // 3. Logistic / Binomial-logit regression
    {
        let mut r = rng(202);
        let mut g = FactorGraph::new();
        let beta = add_block(&mut g, "beta", REAL, 5);
        for j in 0..5 {
            let a = [g.var(beta, j)];
            add_factor(&mut g, FactorKind::StdNormal, &a);
        }
        for i in 0u64..40 {
            let mut eta = Expr::c(0.1 * (i as f64 - 20.0) * 0.05);
            for j in 0..5 {
                eta = eta + g.var(beta, j) * Expr::c(r.normal_f64() * 0.4);
            }
            if i % 3 == 0 {
                add_factor(&mut g, FactorKind::BinomialLogit { y: i % 4, n: 5 }, &[eta]);
            } else {
                add_factor(&mut g, FactorKind::BernoulliLogit { y: i % 2 == 0 }, &[eta]);
            }
        }
        assert_oracle_matches_graph(g, "logistic_binomial_logit", true);
    }

    // 4. Hierarchical funnel
    {
        let mut r = rng(303);
        let mut g = FactorGraph::new();
        let mu = add_block(&mut g, "mu", REAL, 1);
        let log_tau = add_block(&mut g, "log_tau", REAL, 1);
        let theta = add_block(&mut g, "theta", REAL, 20);
        let a = [g.var(mu, 0), Expr::c(0.0), Expr::c(3.0)];
        add_factor(&mut g, FactorKind::Normal, &a);
        let a = [g.var(log_tau, 0), Expr::c(0.0), Expr::c(1.0)];
        add_factor(&mut g, FactorKind::Normal, &a);
        let tau = g.var(log_tau, 0).exp();
        for j in 0..20 {
            let a = [g.var(theta, j), g.var(mu, 0), tau.clone()];
            add_factor(&mut g, FactorKind::Normal, &a);
            let a = [Expr::c(r.normal_f64()), g.var(theta, j), Expr::c(0.5)];
            add_factor(&mut g, FactorKind::Normal, &a);
        }
        assert_oracle_matches_graph(g, "hierarchical_funnel", true);
    }
}

#[test]
fn graph_oracle_discrete_and_unsupported_fallback() {
    // Discrete graph: n_discrete() > 0 MUST stay on FactorGraph
    {
        let mut g = FactorGraph::new();
        let x = add_block(&mut g, "x", REAL, 1);
        let z = add_block(&mut g, "z", VarType::Categorical { k: 2 }, 1);
        let a = [g.var(x, 0)];
        add_factor(&mut g, FactorKind::StdNormal, &a);
        let spec = TableSpec {
            vars: vec![g.blocks()[z.0].con_offset],
            cards: vec![2],
            los: vec![0],
        };
        let tbl = [g.var(x, 0) * Expr::c(0.5), -g.var(x, 0) * Expr::c(0.5)];
        add_factor(
            &mut g,
            FactorKind::FiniteDiscreteTable(Box::new(spec)),
            &tbl,
        );

        let g_arc = Arc::new(g);
        let oracle = GraphOracle::new(Arc::clone(&g_arc), "discrete")
            .with_discrete(vec![1])
            .unwrap();
        assert!(!oracle.is_compiled());
        let mut ev = oracle.acquire_evaluator().unwrap();
        let x_pt = [0.7];
        let mut got_g = [0.0];
        let mut ref_g = [0.0];
        let ref_lp = g_arc
            .eval_log_density_grad_mixed(&x_pt, &[1], &mut ref_g)
            .unwrap();
        let EvalOutcome::Finite(got_lp) = ev.log_density_grad(&x_pt, &mut got_g).unwrap() else {
            panic!("expected finite");
        };
        assert_eq!(got_lp.to_bits(), ref_lp.to_bits());
        assert_eq!(got_g[0].to_bits(), ref_g[0].to_bits());
    }

    // Unsupported non-elementwise transform (Ordered): clean fallback
    {
        let mut g2 = FactorGraph::new();
        let c2 = add_block(
            &mut g2,
            "c",
            VarType::Constrained(SupportConstraint::Ordered),
            3,
        );
        for i in 0..3 {
            let a = [g2.var(c2, i)];
            add_factor(&mut g2, FactorKind::StdNormal, &a);
        }
        assert_oracle_matches_graph(g2, "ordered_fallback", false);
    }
}

#[test]
fn graph_oracle_bad_conditions_and_boundary_parity() {
    // Unconstrained sigma shared across two Normal rows: compiles, rejects sigma <= 0,
    // and cold-path fallback MUST preserve NonFiniteOutput vs OutsideSupport parity.
    let mut g = FactorGraph::new();
    let x = add_block(&mut g, "x", REAL, 2);
    for y in [0.4, -0.8] {
        let a = [Expr::c(y), g.var(x, 0), g.var(x, 1)];
        add_factor(&mut g, FactorKind::Normal, &a);
    }
    let g_arc = Arc::new(g);
    let oracle = GraphOracle::new(Arc::clone(&g_arc), "boundary");
    assert!(oracle.is_compiled());
    let mut ev = oracle.acquire_evaluator().unwrap();

    for bad in [
        [0.0, -1.0],
        [0.0, 0.0],
        [f64::NAN, 1.0],
        [f64::INFINITY, 1.0],
        [f64::NEG_INFINITY, 1.0],
    ] {
        let ref_lp = g_arc.eval_log_density(&bad).unwrap();
        let got_lp = ev.log_density(&bad);
        if ref_lp.is_nan() || ref_lp == f64::INFINITY {
            assert!(
                matches!(got_lp, Err(OracleError::NonFiniteOutput { .. })),
                "bad={bad:?}: expected NonFiniteOutput, got {got_lp:?}"
            );
        } else if ref_lp == f64::NEG_INFINITY {
            assert!(
                matches!(got_lp, Ok(EvalOutcome::OutsideSupport)),
                "bad={bad:?}: expected OutsideSupport, got {got_lp:?}"
            );
        }

        let mut ref_grad = [0.0; 2];
        let ref_lp_g = g_arc.eval_log_density_grad(&bad, &mut ref_grad).unwrap();
        let mut got_grad = [99.0; 2];
        let got_lp_g = ev.log_density_grad(&bad, &mut got_grad);
        if ref_lp_g.is_nan() || ref_lp_g == f64::INFINITY {
            assert!(
                matches!(got_lp_g, Err(OracleError::NonFiniteOutput { .. })),
                "grad bad={bad:?}: expected NonFiniteOutput, got {got_lp_g:?}"
            );
        } else if ref_lp_g == f64::NEG_INFINITY {
            assert!(
                matches!(got_lp_g, Ok(EvalOutcome::OutsideSupport)),
                "grad bad={bad:?}: expected OutsideSupport, got {got_lp_g:?}"
            );
        }
    }

    // Dimension mismatches must return Err(DimensionMismatch), never panic
    assert!(matches!(
        ev.log_density(&[1.0]),
        Err(OracleError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));
    let mut short_grad = [0.0; 1];
    assert!(matches!(
        ev.log_density_grad(&[1.0, 1.0], &mut short_grad),
        Err(OracleError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    ));

    // Scratch must still be clean for a valid finite point afterwards
    let mut grad = [0.0; 2];
    let mut ref_grad = [0.0; 2];
    let ref_lp = g_arc
        .eval_log_density_grad(&[0.2, 1.5], &mut ref_grad)
        .unwrap();
    let EvalOutcome::Finite(got_lp) = ev.log_density_grad(&[0.2, 1.5], &mut grad).unwrap() else {
        panic!("expected finite after bad points");
    };
    assert!((got_lp - ref_lp).abs() < 1e-12);
    for (a, b) in grad.iter().zip(&ref_grad) {
        assert!((a - b).abs() < 1e-12);
    }

    // dim = 1
    {
        let mut g1 = FactorGraph::new();
        let x = add_block(&mut g1, "x", REAL, 1);
        let a = [g1.var(x, 0), Expr::c(1.5), Expr::c(2.0)];
        add_factor(&mut g1, FactorKind::Normal, &a);
        assert_oracle_matches_graph(g1, "dim1", true);
    }

    // Zero-factor graph (pure Lebesgue + Jacobian of constrained block)
    {
        let mut g0 = FactorGraph::new();
        let _ = add_block(&mut g0, "x", REAL, 2);
        let _ = add_block(&mut g0, "p", POS, 1);
        assert_oracle_matches_graph(g0, "zero_factor", true);
    }

    // dim = 0 constant-only graph
    {
        let mut gc = FactorGraph::new();
        add_factor(&mut gc, FactorKind::Expression, &[Expr::c(-3.25)]);
        assert_oracle_matches_graph(gc, "dim0_const", true);
    }
}

#[test]
fn graph_oracle_concurrent_workers_bit_identical() {
    let mut r = rng(909);
    let mut g = FactorGraph::new();
    let mu = add_block(&mut g, "mu", REAL, 1);
    let log_tau = add_block(&mut g, "log_tau", REAL, 1);
    let theta = add_block(&mut g, "theta", REAL, 12);
    let a = [g.var(mu, 0)];
    add_factor(&mut g, FactorKind::StdNormal, &a);
    let a = [g.var(log_tau, 0)];
    add_factor(&mut g, FactorKind::StdNormal, &a);
    let tau = g.var(log_tau, 0).exp();
    for j in 0..12 {
        let a = [g.var(theta, j), g.var(mu, 0), tau.clone()];
        add_factor(&mut g, FactorKind::Normal, &a);
        let y = j % 2 == 0;
        let a = [g.var(theta, j)];
        add_factor(&mut g, FactorKind::BernoulliLogit { y }, &a);
    }

    let d = g.dim();
    let oracle = GraphOracle::new(Arc::new(g), "concurrent_oracle");
    assert!(oracle.is_compiled());
    let pts: Vec<Vec<f64>> = (0..32)
        .map(|_| (0..d).map(|_| 0.5 * r.normal_f64()).collect())
        .collect();

    // Sequential reference
    let mut seq = oracle.acquire_evaluator().unwrap();
    let expected: Vec<(u64, Vec<u64>)> = pts
        .iter()
        .map(|p| {
            let mut grad = vec![0.0; d];
            let EvalOutcome::Finite(lp) = seq.log_density_grad(p, &mut grad).unwrap() else {
                panic!("expected finite");
            };
            (lp.to_bits(), grad.into_iter().map(f64::to_bits).collect())
        })
        .collect();

    std::thread::scope(|s| {
        for _ in 0..8 {
            let oracle = &oracle;
            let pts = &pts;
            let expected = &expected;
            s.spawn(move || {
                let mut worker = oracle.spawn_worker_evaluator().unwrap();
                let mut grad = vec![0.0; d];
                for (p, (want_lp, want_g)) in pts.iter().zip(expected) {
                    let EvalOutcome::Finite(lp) = worker.log_density_grad(p, &mut grad).unwrap()
                    else {
                        panic!("expected finite");
                    };
                    assert_eq!(lp.to_bits(), *want_lp);
                    for (a, &b) in grad.iter().zip(want_g) {
                        assert_eq!(a.to_bits(), b);
                    }
                }
            });
        }
    });
}
