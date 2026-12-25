//! [`FunnelMap`] against the edge-by-edge reference in `model_graph.rs`.

#![allow(clippy::cast_precision_loss)]

use numenomics_ir::graph::Expr;
use numenomics_ir::{
    CompiledScalarExpr, FunnelMap, FunnelMapScratch, StructuralFunnelEdge, TapeScratch,
    apply_funnel_forward, apply_funnel_vjp,
};

fn edge(child: usize, loc: Option<Expr>, log_scale: &Expr) -> StructuralFunnelEdge {
    StructuralFunnelEdge {
        child,
        parents: Vec::new(),
        loc_expr: loc.map(|e| CompiledScalarExpr::from_expr(&e)),
        log_scale_expr: CompiledScalarExpr::from_expr(log_scale),
        requires_affine_peel: false,
    }
}

/// A horseshoe, a plate, pairs correlated through their location, a random walk with a
/// changing scale, and children listed out of coordinate order.
fn nested_edges() -> (Vec<StructuralFunnelEdge>, usize) {
    let s = Expr::Slot;
    let mut edges = Vec::new();
    // Roots 0..4; local scales 4..24; coefficients 24..44.
    for j in (0..20).rev() {
        let wide = Expr::c(2.0) * (s(0) + s(4 + j));
        let log_scale = Expr::c(-0.5) * (-wide).log_add_exp(-s(1));
        edges.push(edge(24 + j, None, &log_scale));
    }
    // A plate 44..64 with a location, and partners 64..84 that read it.
    for j in 0..20 {
        edges.push(edge(44 + j, Some(s(2)), &s(3)));
    }
    for j in 0..20 {
        let loc = s(2).sigmoid() * s(44 + j);
        edges.push(edge(64 + j, Some(loc), &(s(3) - s(1).square())));
    }
    // A walk 84..124; its scale depends on the state before.
    edges.push(edge(84, None, &s(3)));
    for t in 85..124 {
        let loc = Expr::c(0.9) * s(t - 1);
        edges.push(edge(t, Some(loc), &(s(3) + Expr::c(0.1) * s(t - 1))));
    }
    (edges, 124)
}

fn point(dim: usize, k: usize) -> Vec<f64> {
    (0..dim)
        .map(|i| (1.7 * i as f64 + 0.9 * k as f64).sin() * (0.3 + 0.4 * k as f64))
        .collect()
}

#[test]
fn matches_the_edges_one_by_one() {
    let (edges, dim) = nested_edges();
    // One scratch for both programs and all points: nothing may leak from one to the other.
    let mut scratch = FunnelMapScratch::default();
    for partial in [false, true] {
        let alpha: Vec<f64> = (0..edges.len())
            .map(|i| if partial { (i % 5) as f64 / 4.0 } else { 1.0 })
            .collect();
        let reference: Vec<StructuralFunnelEdge> = edges
            .iter()
            .zip(&alpha)
            .map(|(e, &a)| {
                let phi = e.log_scale_expr.tape.to_expr(e.log_scale_expr.root);
                StructuralFunnelEdge {
                    log_scale_expr: CompiledScalarExpr::from_expr(&(Expr::c(a) * phi)),
                    ..e.clone()
                }
            })
            .collect();
        let map = FunnelMap::compile(&edges, &alpha, dim).unwrap();
        for k in 0..4 {
            let v = point(dim, k);
            let (mut u, mut want_u) = (vec![0.0; dim], vec![0.0; dim]);
            let mut tape = TapeScratch::default();
            let log_det = map.forward(&v, &mut u, &mut scratch);
            let want = apply_funnel_forward(&reference, &v, &mut want_u, &mut tape);
            assert!((log_det - want).abs() < 1e-11 * (1.0 + want.abs()));
            let grad_u = point(dim, k + 7);
            let (mut g, mut want_g, mut adj) = (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
            map.pull_back(&grad_u, &mut g, &mut scratch);
            apply_funnel_vjp(
                &reference,
                &want_u,
                &grad_u,
                &mut want_g,
                &mut adj,
                &mut tape,
            );
            for i in 0..dim {
                for (got, want) in [(u[i], want_u[i]), (g[i], want_g[i])] {
                    let tol = 1e-11 * (1.0 + want.abs());
                    assert!((got - want).abs() < tol, "{partial} {k} {i}: {got} {want}");
                }
            }
        }
    }
}

#[test]
fn refuses_edges_that_are_no_triangular_map() {
    let s = Expr::Slot;
    let bad = [
        // Read before it is known, by a later child and by itself.
        vec![edge(1, None, &s(2)), edge(2, None, &s(0))],
        vec![edge(1, None, &s(1))],
        // Two edges into one child; coordinates that do not exist.
        vec![edge(1, None, &s(0)), edge(1, None, &s(0))],
        vec![edge(3, None, &s(0))],
        vec![edge(1, None, &s(3))],
    ];
    for edges in bad {
        assert!(FunnelMap::compile(&edges, &vec![1.0; edges.len()], 3).is_err());
    }
    let mut scratch = FunnelMapScratch::default();
    let mut u = [0.0];
    let none = FunnelMap::compile(&[], &[], 1).unwrap();
    assert!(none.forward(&[0.5], &mut u, &mut scratch).abs() < f64::MIN_POSITIVE);
    assert_eq!(u, [0.5]);
}
