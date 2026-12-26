//! The four evaluation semantics on composite graphs: interval containment, Taylor jets,
//! ray Taylor models, and honest errors for opaque leaves.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::float_cmp
)]

use super::common;
use std::sync::Arc;

use common::{check_gradient, rng};
use numenomics_ir::error::IrError;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, OpaqueDensity, OpaqueLeafSpec, UnOp};
use numenomics_ir::interval::{Interval, RayQuantity};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::wiener::Boundary;

fn composite() -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
    let s = g
        .add_block(
            "s",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    let p = g
        .add_block(
            "p",
            VarType::Constrained(SupportConstraint::Bounded { lo: 0.0, hi: 1.0 }),
            &[],
            false,
        )
        .unwrap();
    let c = g
        .add_block(
            "c",
            VarType::Constrained(SupportConstraint::Ordered),
            &[3],
            false,
        )
        .unwrap();
    let sx = g
        .add_block(
            "simplex",
            VarType::Constrained(SupportConstraint::Simplex),
            &[3],
            false,
        )
        .unwrap();
    g.add_factor(
        "n",
        FactorKind::Normal,
        &[g.var(x, 0), g.var(x, 1).apply(UnOp::Sin), g.var(s, 0)],
    )
    .unwrap();
    g.add_factor(
        "t",
        FactorKind::StudentT,
        &[g.var(x, 1), Expr::c(4.0), Expr::c(0.0), Expr::c(1.5)],
    )
    .unwrap();
    g.add_factor(
        "gam",
        FactorKind::Gamma,
        &[g.var(s, 0), Expr::c(2.0), Expr::c(1.5)],
    )
    .unwrap();
    g.add_factor(
        "beta",
        FactorKind::Beta,
        &[g.var(p, 0), Expr::c(2.0), Expr::c(3.0)],
    )
    .unwrap();
    g.add_factor(
        "pois",
        FactorKind::Poisson { k: 3 },
        &[(g.var(x, 0) * Expr::c(0.3)).exp()],
    )
    .unwrap();
    g.add_factor(
        "bern",
        FactorKind::BernoulliLogit { y: true },
        &[g.var(x, 0) - g.var(x, 1)],
    )
    .unwrap();
    g.add_factor(
        "ol",
        FactorKind::OrderedLogistic { k: 2, n_cat: 4 },
        &[g.var(x, 1), g.var(c, 0), g.var(c, 1), g.var(c, 2)],
    )
    .unwrap();
    g.add_factor(
        "c_prior",
        FactorKind::Normal,
        &[g.var(c, 1), Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "sx",
        FactorKind::Expression,
        &[g.var(sx, 0).ln() + g.var(sx, 2).ln()],
    )
    .unwrap();
    g.add_factor(
        "wiener",
        FactorKind::WienerFirstPassage {
            rt: 2.5,
            boundary: Boundary::Upper,
        },
        &[
            Expr::c(1.0) + g.var(s, 0),
            (g.var(p, 0) - Expr::c(2.0)).exp(),
            Expr::c(0.5),
            g.var(x, 0),
        ],
    )
    .unwrap();
    g.add_factor("barrier", FactorKind::LogBarrier { n: 2.0 }, &[g.var(s, 0)])
        .unwrap();
    g
}

#[test]
fn interval_enclosure_contains_point_values_on_composite_graph() {
    let g = composite();
    let mut r = rng(4);
    for trial in 0..20 {
        let center: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
        let half = 0.02 * f64::from(trial % 5 + 1);
        let boxes: Vec<Interval> = center
            .iter()
            .map(|&c| Interval::new(c - half, c + half).unwrap())
            .collect();
        let enc = g.eval_interval_enclosure(&boxes).unwrap();
        for _ in 0..50 {
            let pt: Vec<f64> = boxes
                .iter()
                .map(|b| b.lo + (b.hi - b.lo) * r.uniform_f64())
                .collect();
            let v = g.eval_log_density(&pt).unwrap();
            assert!(enc.contains(v), "trial {trial}: {v} not in {enc:?}");
        }
        let at_center = g
            .eval_interval_enclosure(
                &center
                    .iter()
                    .map(|&c| Interval::point(c))
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        assert!(at_center.contains(g.eval_log_density(&center).unwrap()));
        assert!(
            at_center.width() < 1e-9,
            "point boxes stay tight: {at_center:?}"
        );
    }
}

#[test]
fn taylor_jet_and_gradient_match_finite_differences() {
    let g = composite();
    let mut r = rng(8);
    let theta: Vec<f64> = (0..g.dim()).map(|_| 0.4 * r.normal_f64()).collect();
    let jet = g.eval_taylor_jet(&theta).unwrap();
    check_gradient(&|t| g.eval_log_density(t).unwrap(), &jet.grad, &theta, 1e-6);
    for i in 0..theta.len() {
        let h = 1e-4;
        let mut tp = theta.clone();
        let mut tm = theta.clone();
        tp[i] += h;
        tm[i] -= h;
        let fd = (g.eval_log_density(&tp).unwrap() - 2.0 * jet.val
            + g.eval_log_density(&tm).unwrap())
            / (h * h);
        assert!(
            (fd - jet.hess_diag[i]).abs() < 1e-4 * fd.abs().max(1.0),
            "hess diag {i}: {} vs {fd}",
            jet.hess_diag[i]
        );
    }
}

#[test]
fn ray_taylor_model_encloses_the_ray() {
    let g = composite();
    let mut r = rng(10);
    let x: Vec<f64> = (0..g.dim()).map(|_| 0.3 * r.normal_f64()).collect();
    let v: Vec<f64> = (0..g.dim()).map(|_| r.normal_f64()).collect();
    let h = 0.05;
    let model = g.ray_taylor1(&x, &v, h, RayQuantity::Value, &[]).unwrap();
    for k in 0..=20 {
        let s = h * f64::from(k) / 20.0;
        let pt: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + s * b).collect();
        let val = g.eval_log_density(&pt).unwrap();
        let enc = model.enclose(s, s).unwrap();
        assert!(enc.contains(val), "s={s}: {val} not in {enc:?}");
        assert!(val <= model.upper_bound() + 1e-12);
    }
}

#[derive(Debug)]
struct Quadratic;

impl OpaqueDensity for Quadratic {
    fn log_density(&self, x: &[f64]) -> f64 {
        -0.5 * x.iter().map(|v| v * v).sum::<f64>()
    }
}

#[test]
fn opaque_leaves_fail_honestly_for_missing_extensions() {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
    g.add_factor(
        "leaf",
        FactorKind::OpaqueLeaf(OpaqueLeafSpec {
            name: "quadratic".into(),
            handle: Some(Arc::new(Quadratic)),
        }),
        &[g.var(x, 0), g.var(x, 1)],
    )
    .unwrap();
    let theta = [0.3, -0.4];
    assert!((g.eval_log_density(&theta).unwrap() + 0.125).abs() < 1e-15);
    let boxes = [
        Interval::new(0.0, 0.1).unwrap(),
        Interval::new(0.0, 0.1).unwrap(),
    ];
    assert!(matches!(
        g.eval_interval_enclosure(&boxes),
        Err(IrError::SemanticsUnavailable { .. })
    ));
    let mut grad = [0.0; 2];
    assert!(matches!(
        g.eval_log_density_grad(&theta, &mut grad),
        Err(IrError::SemanticsUnavailable { .. })
    ));
    // Without a backend even the value is unavailable.
    let mut g2 = FactorGraph::new();
    let y = g2.add_block("y", VarType::Continuous, &[], false).unwrap();
    g2.add_factor(
        "leaf",
        FactorKind::OpaqueLeaf(OpaqueLeafSpec::default()),
        &[g2.var(y, 0)],
    )
    .unwrap();
    assert!(matches!(
        g2.eval_log_density(&[0.0]),
        Err(IrError::SemanticsUnavailable { .. })
    ));
}
