//! Funnel detection must see through the `AssertPosFinite` domain witnesses that native
//! lowering wraps around division, while densities and Schur elimination keep them.

use numenomics_ir::graph::{BlockId, Expr, FactorGraph, FactorKind, UnOp};
use numenomics_ir::model_graph::{
    ModelGraph, TapeScratch, apply_funnel_forward, apply_funnel_inverse,
};
use numenomics_ir::schema::VarType;
use numenomics_ir::{CompiledDensity, DensityScratch};

fn assert_finite(e: Expr) -> Expr {
    (e.abs() + Expr::c(1.0)).apply(UnOp::AssertPosFinite)
}

/// `a / b` exactly as the native `.num` lowering emits `MapOp::Div`.
fn guarded_div(a: Expr, b: Expr) -> Expr {
    let q = a / b.clone();
    let guard = if b.as_const().is_some() {
        assert_finite(q.clone())
    } else {
        b.abs().apply(UnOp::AssertPosFinite) + assert_finite(q.clone())
    };
    guard + q
}

fn plain_div(a: Expr, b: Expr) -> Expr {
    a / b
}

type Div = fn(Expr, Expr) -> Expr;

fn scalar(g: &mut FactorGraph, name: &str) -> BlockId {
    g.add_block(name, VarType::Continuous, &[], false).unwrap()
}

fn std_normal(g: &mut FactorGraph, b: BlockId) {
    let x = g.var(b, 0);
    g.add_factor("prior", FactorKind::StdNormal, &[x]).unwrap();
}

fn expression(g: &mut FactorGraph, e: Expr) {
    g.add_factor("expr", FactorKind::Expression, &[e]).unwrap();
}

fn children(mg: &ModelGraph) -> Vec<usize> {
    mg.funnel_edges.iter().map(|e| e.child).collect()
}

/// Same children, parents, locations and scales, in the same order.
fn assert_same_edges(a: &ModelGraph, b: &ModelGraph, u: &[f64]) {
    assert_eq!(children(a), children(b));
    let mut sc = TapeScratch::default();
    for (ea, eb) in a.funnel_edges.iter().zip(&b.funnel_edges) {
        assert_eq!(ea.parents, eb.parents, "parents of {}", ea.child);
        let (xa, la) = ea.forward_scalar(u, 0.7, &mut sc);
        let (xb, lb) = eb.forward_scalar(u, 0.7, &mut sc);
        assert!(
            (xa - xb).abs() < 1e-12 && (la - lb).abs() < 1e-12,
            "child {}: ({xa}, {la}) vs ({xb}, {lb})",
            ea.child
        );
    }
}

fn log_density(d: &CompiledDensity, u: &[f64]) -> f64 {
    d.log_density(u, &mut DensityScratch::default())
}

/// Slots: 0 = `log_sd`, 1 = `x`; `x ~ N(0, exp(log_sd))` written through `x / sd`.
fn scaled_child(div: Div) -> ModelGraph {
    let mut g = FactorGraph::new();
    let ls = scalar(&mut g, "log_sd");
    let x = scalar(&mut g, "x");
    std_normal(&mut g, ls);
    let r = div(g.var(x, 0), g.var(ls, 0).exp());
    let lp = Expr::c(-0.5) * (r.clone() * r) - g.var(ls, 0);
    expression(&mut g, lp);
    ModelGraph::from_factor_graph("manual", g)
}

#[test]
fn guarded_division_by_scale_extracts_funnel_edge() {
    let mg = scaled_child(guarded_div);
    assert_eq!(children(&mg), [1]);
    assert_eq!(mg.funnel_edges[0].parents, [0]);
    assert_same_edges(&mg, &scaled_child(plain_div), &[0.4, -1.3]);

    let v = [0.4, -1.3];
    let (mut u, mut back) = ([0.0; 2], [0.0; 2]);
    let mut sc = TapeScratch::default();
    let ld = apply_funnel_forward(&mg.funnel_edges, &v, &mut u, &mut sc);
    let ld_inv = apply_funnel_inverse(&mg.funnel_edges, &u, &mut back, &mut sc);
    assert!((ld - 0.4).abs() < 1e-14 && (ld_inv - ld).abs() < 1e-14);
    assert!((u[1] + 1.3 * 0.4_f64.exp()).abs() < 1e-14);
    assert!((back[1] - v[1]).abs() < 1e-14);
}

#[test]
fn stripping_for_detection_leaves_density_support_guarded() {
    let guarded = scaled_child(guarded_div);
    let plain = scaled_child(plain_div);
    let (dg, dp) = (
        guarded.compile_density().unwrap(),
        plain.compile_density().unwrap(),
    );
    let inside = [0.4, -1.3];
    assert!((log_density(&dg, &inside) - log_density(&dp, &inside)).abs() < 1e-14);

    // `sd = exp(800) = inf`: `x / sd` is a harmless-looking `0`, so only the witness rejects.
    let overflow = [800.0, 1.0];
    assert!(log_density(&dp, &overflow).is_finite());
    assert!(!log_density(&dg, &overflow).is_finite());
    let mut grad = [0.0; 2];
    let lp = dg.log_density_grad(&overflow, &mut grad, &mut DensityScratch::default());
    assert!(!lp.is_finite());
    assert!(
        !guarded
            .graph
            .eval_log_density(&overflow)
            .is_ok_and(f64::is_finite)
    );
}

#[test]
fn guarded_cholesky_pair_extracts_chained_edges() {
    // Slots: 0 = log_sg, 1 = log_sr, 2 = eta, 3 = g, 4 = r (one `friends_dyadic_network` pair).
    let build = |div: Div| {
        let mut g = FactorGraph::new();
        let [lg, lr, eta, gh, rh] =
            ["log_sg", "log_sr", "eta", "g", "r"].map(|n| scalar(&mut g, n));
        for b in [lg, lr, eta] {
            std_normal(&mut g, b);
        }
        let e = g.var(eta, 0);
        let rho = Expr::c(2.0) * (Expr::c(2.0) * e.clone()).sigmoid() - Expr::c(1.0);
        let a = e.abs();
        let lsech =
            -(a.clone() + (Expr::c(-2.0) * a).softplus() - Expr::c(core::f64::consts::LN_2));
        let z0 = div(g.var(gh, 0), g.var(lg, 0).exp());
        let z1 =
            (div(g.var(rh, 0), g.var(lr, 0).exp()) - rho * z0.clone()) * (-lsech.clone()).exp();
        let lp = Expr::c(-0.5) * (z0.clone() * z0 + z1.clone() * z1)
            - (g.var(lg, 0) + g.var(lr, 0) + lsech);
        expression(&mut g, lp);
        ModelGraph::from_factor_graph("manual", g)
    };
    let mg = build(guarded_div);
    assert_eq!(children(&mg), [3, 4]);
    assert_eq!(mg.funnel_edges[0].parents, [0]);
    assert_eq!(mg.funnel_edges[1].parents, [0, 1, 2, 3]);
    assert_same_edges(&mg, &build(plain_div), &[0.3, -0.4, 0.65, 1.2, -0.9]);
}

#[test]
fn guarded_division_by_constant_marks_location_parent() {
    // Slots: 0 = mu, 1 = log_tau, 2 = theta. `mu / 2.0` is a constant-scale prior, which is
    // the only evidence that `theta - mu` has child `theta` rather than `mu`.
    let build = |div: Div| {
        let mut g = FactorGraph::new();
        let [mu, lt, th] = ["mu", "log_tau", "theta"].map(|n| scalar(&mut g, n));
        std_normal(&mut g, lt);
        let prior = Expr::c(-0.5) * div(g.var(mu, 0), Expr::c(2.0)).square();
        expression(&mut g, prior);
        let r = div(g.var(th, 0) - g.var(mu, 0), g.var(lt, 0).exp());
        let lp = Expr::c(-0.5) * r.square() - g.var(lt, 0);
        expression(&mut g, lp);
        ModelGraph::from_factor_graph("manual", g)
    };
    let mg = build(guarded_div);
    assert_eq!(children(&mg), [2]);
    assert_eq!(mg.funnel_edges[0].parents, [0, 1]);
    assert!(mg.funnel_edges[0].loc_expr.is_some());
    assert_same_edges(&mg, &build(plain_div), &[0.8, -0.3, 1.1]);
}

/// Slots: 0 = mu, 1 = `log_tau`, 2.. = theta; `theta_j ~ Normal(mu / 2, exp(log_tau) / 3)`
/// with Gaussian observations.
fn normal_factors(div: Div) -> ModelGraph {
    let mut g = FactorGraph::new();
    let mu = scalar(&mut g, "mu");
    let lt = scalar(&mut g, "log_tau");
    let th = g
        .add_block("theta", VarType::Continuous, &[4], true)
        .unwrap();
    std_normal(&mut g, mu);
    std_normal(&mut g, lt);
    for j in 0..4_usize {
        let loc = div(g.var(mu, 0), Expr::c(2.0));
        let sd = div(g.var(lt, 0).exp(), Expr::c(3.0));
        let args = [g.var(th, j), loc, sd];
        g.add_factor(format!("theta[{j}]"), FactorKind::Normal, &args)
            .unwrap();
        #[allow(clippy::cast_precision_loss)]
        let y = Expr::c(0.5 * j as f64 - 0.7);
        let args = [y, g.var(th, j), Expr::c(1.5)];
        g.add_factor(format!("y[{j}]"), FactorKind::Normal, &args)
            .unwrap();
    }
    ModelGraph::from_factor_graph("manual", g)
}

#[test]
fn normal_factor_with_guarded_location_and_scale_extracts_edges() {
    let mg = normal_factors(guarded_div);
    assert_eq!(children(&mg), [2, 3, 4, 5]);
    for e in &mg.funnel_edges {
        assert_eq!(e.parents, [0, 1]);
    }
    let u = [0.8, -0.3, 0.1, 0.2, 0.3, 0.4];
    assert_same_edges(&mg, &normal_factors(plain_div), &u);
}

/// Detection sees the funnel, but elimination must not: integrating `x` out of a density
/// whose support witness mentions `x` would silently drop that witness.
#[test]
fn guard_on_eliminated_coordinate_still_blocks_schur() {
    let build = |div: Div| {
        let mut g = FactorGraph::new();
        let ls = scalar(&mut g, "log_sd");
        let x = g.add_block("x", VarType::Continuous, &[4], true).unwrap();
        std_normal(&mut g, ls);
        for j in 0..4 {
            let r = div(g.var(x, j), g.var(ls, 0).exp());
            let lp = Expr::c(-0.5) * r.square() - g.var(ls, 0);
            expression(&mut g, lp);
            let args = [Expr::c(0.5), g.var(x, j), Expr::c(1.5)];
            g.add_factor(format!("y[{j}]"), FactorKind::Normal, &args)
                .unwrap();
        }
        ModelGraph::from_factor_graph("manual", g)
    };
    let (guarded, plain) = (build(guarded_div), build(plain_div));
    assert_same_edges(&guarded, &plain, &[0.2, 0.1, 0.2, 0.3, 0.4]);
    assert_eq!(guarded.funnel_edges.len(), 4);
    assert_eq!(plain.schur_blocks.len(), 1);
    assert_eq!(guarded.schur_blocks.len(), 0);
    assert_eq!(guarded.woodbury_blocks.len(), 0);
}
