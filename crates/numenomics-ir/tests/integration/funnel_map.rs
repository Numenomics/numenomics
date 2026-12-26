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

fn reference_edges(edges: &[StructuralFunnelEdge], alpha: &[f64]) -> Vec<StructuralFunnelEdge> {
    edges
        .iter()
        .zip(alpha)
        .map(|(e, &a)| {
            let phi = e.log_scale_expr.tape.to_expr(e.log_scale_expr.root);
            StructuralFunnelEdge {
                log_scale_expr: CompiledScalarExpr::from_expr(&(Expr::c(a) * phi)),
                ..e.clone()
            }
        })
        .collect()
}

fn assert_matches_reference(
    edges: &[StructuralFunnelEdge],
    alpha: &[f64],
    dim: usize,
    v: &[f64],
    grad_u: &[f64],
    tol_rel: f64,
    scratch: &mut FunnelMapScratch,
) {
    let map = FunnelMap::compile(edges, alpha, dim).unwrap();
    let reference = reference_edges(edges, alpha);
    let mut tape = TapeScratch::default();
    let (mut u, mut want_u) = (vec![0.0; dim], vec![0.0; dim]);
    let log_det = map.forward(v, &mut u, scratch);
    let want_ld = apply_funnel_forward(&reference, v, &mut want_u, &mut tape);
    assert!(
        (log_det - want_ld).abs() <= tol_rel * (1.0 + want_ld.abs()),
        "log_det mismatch: got {log_det} vs want {want_ld}"
    );
    let (mut g, mut want_g, mut adj) = (vec![0.0; dim], vec![0.0; dim], vec![0.0; dim]);
    map.pull_back(grad_u, &mut g, scratch);
    apply_funnel_vjp(
        &reference,
        &want_u,
        grad_u,
        &mut want_g,
        &mut adj,
        &mut tape,
    );
    for i in 0..dim {
        for (name, got, want) in [("u", u[i], want_u[i]), ("grad_v", g[i], want_g[i])] {
            let tol = tol_rel * (1.0 + want.abs());
            assert!(
                (got - want).abs() <= tol,
                "{name}[{i}]: got {got} vs want {want} (diff={})",
                (got - want).abs()
            );
        }
    }
}

#[test]
fn empty_singleton_and_large_batches_match_reference() {
    let mut scratch = FunnelMapScratch::default();

    // Zero-length dimension and zero edges.
    let empty0 = FunnelMap::compile(&[], &[], 0).unwrap();
    let mut u0 = [];
    let mut g0 = [];
    assert_eq!(empty0.forward(&[], &mut u0, &mut scratch), 0.0);
    empty0.pull_back(&[], &mut g0, &mut scratch);

    // Non-empty dimension with zero edges.
    let empty4 = FunnelMap::compile(&[], &[], 4).unwrap();
    let v4 = [0.2, -0.5, 1.3, -2.1];
    let gu4 = [-0.7, 0.4, 0.9, -1.2];
    let mut u4 = [0.0; 4];
    let mut g4 = [0.0; 4];
    assert_eq!(empty4.forward(&v4, &mut u4, &mut scratch), 0.0);
    assert_eq!(u4, v4);
    empty4.pull_back(&gu4, &mut g4, &mut scratch);
    assert_eq!(g4, gu4);

    // Singleton edge (below MIN_BATCH = 4).
    let s = Expr::Slot;
    let single = [edge(1, Some(Expr::c(0.5) * s(0)), &(Expr::c(0.7) * s(0)))];
    assert_matches_reference(
        &single,
        &[1.0],
        2,
        &[0.4, -1.1],
        &[0.8, -0.3],
        1e-13,
        &mut scratch,
    );

    // Large mixed batch straddling MIN_BATCH (4) and MIN_STRETCH (16) boundaries:
    // plates of sizes 3, 4, 15, 16, 17, 128 plus 64 per-child horseshoe-like scales.
    let n_roots = 8_usize;
    let plate_sizes = [3_usize, 4, 15, 16, 17, 128];
    let n_horseshoe = 64_usize;
    let total_children: usize = plate_sizes.iter().sum::<usize>() + n_horseshoe;
    let dim = n_roots + n_horseshoe + total_children;
    let mut edges = Vec::with_capacity(total_children);
    let mut next_child = n_roots + n_horseshoe;
    for (p_idx, &sz) in plate_sizes.iter().enumerate() {
        let log_scale = s(p_idx % n_roots) * Expr::c(0.4);
        let loc = (p_idx % 2 == 0).then(|| s((p_idx + 1) % n_roots));
        for _ in 0..sz {
            edges.push(edge(next_child, loc.clone(), &log_scale));
            next_child += 1;
        }
    }
    for j in 0..n_horseshoe {
        let wide = Expr::c(2.0) * (s(0) + s(n_roots + j));
        let log_scale = Expr::c(-0.5) * (-wide).log_add_exp(-s(1));
        edges.push(edge(next_child, None, &log_scale));
        next_child += 1;
    }
    assert_eq!(next_child, dim);
    let alpha = vec![1.0; edges.len()];
    let v = point(dim, 2);
    let grad_u = point(dim, 5);
    assert_matches_reference(&edges, &alpha, dim, &v, &grad_u, 1e-13, &mut scratch);
}

#[test]
fn chained_layers_and_aliased_subexpressions_match_reference_and_finite_differences() {
    let s = Expr::Slot;
    // 4-level chain: roots 0..3 -> L1 (3..11) -> L2 (11..19) -> L3 (19..27) -> L4 (27..35).
    // Uses tanh (via 2*sigmoid(2*x)-1), softplus, log_add_exp, square, and shared subexprs.
    let dim = 35;
    let mut edges = Vec::new();
    let shared_tanh = Expr::c(2.0) * (Expr::c(2.0) * s(0)).sigmoid() - Expr::c(1.0);
    let shared_sp = s(1).softplus();
    for j in 0..8 {
        edges.push(edge(
            3 + j,
            Some(shared_tanh.clone() * Expr::c(0.5)),
            &(Expr::c(0.3) * s(2)),
        ));
    }
    for j in 0..8 {
        let loc = shared_tanh.clone() * s(3 + j);
        let ls = Expr::c(-0.2) * shared_sp.clone() + Expr::c(0.1) * s(3 + j);
        edges.push(edge(11 + j, Some(loc), &ls));
    }
    for j in 0..8 {
        let ls = Expr::c(-0.25) * (-s(11 + j)).log_add_exp(-s(0));
        edges.push(edge(19 + j, Some(s(11 + j) * Expr::c(0.4)), &ls));
    }
    for j in 0..8 {
        let ls = Expr::c(0.15) * (s(19 + j) - s(3 + j)).sigmoid();
        edges.push(edge(27 + j, Some(s(19 + j) + s(3 + j)), &ls));
    }

    let alpha: Vec<f64> = (0..edges.len())
        .map(|i| match i % 4 {
            0 => 1.0,
            1 => 0.0,
            2 => 0.5,
            _ => 0.75,
        })
        .collect();
    let mut scratch = FunnelMapScratch::default();
    let v = point(dim, 1);
    let grad_u = point(dim, 4);
    assert_matches_reference(&edges, &alpha, dim, &v, &grad_u, 1e-13, &mut scratch);

    // Central finite-difference verification of L(v) = sum_i w_i * sin(u_i(v)) + log_det(v).
    let map = FunnelMap::compile(&edges, &alpha, dim).unwrap();
    let weights = point(dim, 9);
    let eval_obj = |v_in: &[f64], sc: &mut FunnelMapScratch| -> f64 {
        let mut u = vec![0.0; dim];
        let ld = map.forward(v_in, &mut u, sc);
        let f_u: f64 = u.iter().zip(&weights).map(|(&ui, &wi)| wi * ui.sin()).sum();
        f_u + ld
    };
    let mut u0 = vec![0.0; dim];
    let _ = map.forward(&v, &mut u0, &mut scratch);
    let gu_obj: Vec<f64> = u0
        .iter()
        .zip(&weights)
        .map(|(&ui, &wi)| wi * ui.cos())
        .collect();
    let mut analytic_g = vec![0.0; dim];
    map.pull_back(&gu_obj, &mut analytic_g, &mut scratch);

    let eps = 1e-6_f64;
    let mut vp = v.clone();
    let mut vm = v.clone();
    for i in 0..dim {
        vp[i] = v[i] + eps;
        vm[i] = v[i] - eps;
        let fd = (eval_obj(&vp, &mut scratch) - eval_obj(&vm, &mut scratch)) / (2.0 * eps);
        vp[i] = v[i];
        vm[i] = v[i];
        let tol = 1e-6 * (1.0 + analytic_g[i].abs());
        assert!(
            (analytic_g[i] - fd).abs() <= tol,
            "FD mismatch at coord {i}: analytic={} vs fd={fd}",
            analytic_g[i]
        );
    }
}

#[test]
fn constant_zero_scale_and_alpha_zero_folding_preserve_values_and_adjoints() {
    let s = Expr::Slot;
    // Child 1: const log_scale=0, loc=None -> u[1] folds directly back to Slot(1).
    // Child 2: const log_scale=0, loc=Slot(0) -> pure shift.
    // Child 3 & 4: share phi=s(0), with alpha=0.0 and alpha=1.0 respectively.
    // Child 5: alpha=0.0 with chained loc reading child 4.
    let edges = vec![
        edge(1, None, &Expr::c(0.0)),
        edge(2, Some(s(0)), &Expr::c(0.0)),
        edge(3, Some(Expr::c(2.0) * s(0)), &s(0)),
        edge(4, None, &s(0)),
        edge(5, Some(s(4)), &(Expr::c(0.5) * s(0))),
    ];
    let alpha = [1.0, 1.0, 0.0, 1.0, 0.0];
    let v = [0.6, -1.2, 0.3, 0.9, -0.4, 1.5];
    let grad_u = [0.5, -0.8, 1.1, -0.3, 0.7, -1.4];
    let mut scratch = FunnelMapScratch::default();
    assert_matches_reference(&edges, &alpha, 6, &v, &grad_u, 1e-13, &mut scratch);
}

#[test]
fn extreme_scales_underflow_overflow_and_non_finite_inputs() {
    let s = Expr::Slot;
    // Plate of 6 children sharing scale s(0) so vmath::exp batch path runs (>= MIN_BATCH = 4).
    let dim = 7;
    let edges: Vec<StructuralFunnelEdge> = (1..dim)
        .map(|c| edge(c, Some(Expr::c(1.5) * s(0)), &s(0)))
        .collect();
    let alpha = vec![1.0; edges.len()];
    let map = FunnelMap::compile(&edges, &alpha, dim).unwrap();
    let mut scratch = FunnelMapScratch::default();

    // 1. Severe underflow: phi = -1000.0 -> exp(phi) = 0.0; u[c] == mu, finite log_det & grad.
    let v_under = [-1000.0, 1.0, -2.0, 3.0, -4.0, 5.0, -6.0];
    let gu = [0.2, -0.5, 0.3, 1.1, -0.7, 0.4, 0.9];
    assert_matches_reference(&edges, &alpha, dim, &v_under, &gu, 1e-13, &mut scratch);

    // 2. Near-overflow scale with tiny v[c]: phi = 500.0, v[c] = 1e-220 -> finite values.
    let v_hi = [500.0, 1e-220, -2e-220, 3e-220, -4e-220, 5e-220, -6e-220];
    assert_matches_reference(&edges, &alpha, dim, &v_hi, &gu, 1e-13, &mut scratch);

    // 3. Overflow: phi = 1000.0 -> exp(phi) = +inf -> non-finite u, no panic.
    let mut u = vec![0.0; dim];
    let v_over = [1000.0, 1.0, 0.0, -1.0, 2.0, -2.0, 0.5];
    let ld_over = map.forward(&v_over, &mut u, &mut scratch);
    assert!(ld_over.is_finite());
    assert!(u[1].is_infinite() && u[1].is_sign_positive());
    assert!(u[2].is_nan());

    // 4. Non-finite inputs (NaN / +inf / -inf) propagate cleanly without panicking.
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut v_bad = [0.1; 7];
        v_bad[0] = bad;
        let ld = map.forward(&v_bad, &mut u, &mut scratch);
        assert!(!ld.is_finite());
    }
}

#[test]
#[should_panic(expected = "assertion `left == right` failed")]
fn pull_back_panics_on_wrong_length() {
    let s = Expr::Slot;
    let map = FunnelMap::compile(&[edge(1, None, &s(0))], &[1.0], 3).unwrap();
    let mut scratch = FunnelMapScratch::default();
    let mut u = [0.0; 3];
    let _ = map.forward(&[0.1, 0.2, 0.3], &mut u, &mut scratch);
    let mut g = [0.0; 2];
    map.pull_back(&[1.0, 2.0], &mut g, &mut scratch);
}
