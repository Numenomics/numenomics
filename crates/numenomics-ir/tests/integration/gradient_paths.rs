//! The first-order gradient engine (`Dual<f64>` per coordinate + analytic reverse-mode
//! adjoint of eliminated Gaussian blocks) against the second-order `Jet2<f64>` path, finite
//! differences and closed forms; `eval_subset_grad_coords`; the new 1D families.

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

use common::{check_gradient, ln_normal, rng};
use numenomics_ir::error::IrError;
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, MvnPrecSpec, NoiseKind, OffsetKind,
    OpaqueDensity, OpaqueLeafSpec, PrecisionKind,
};
use numenomics_ir::interval::Interval;
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::special::{LN_PI, lgamma};
use numenomics_ir::wiener::Boundary;

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));

/// Value bit-identical to `eval_log_density`; gradient equal to the `Jet2` gradient to
/// `tol` (relative) and to central finite differences.
fn assert_engines_agree(g: &FactorGraph, theta: &[f64], tol: f64, what: &str) {
    let mut grad = vec![f64::NAN; g.dim()];
    let lp = g.eval_log_density_grad(theta, &mut grad).unwrap();
    let reference = g.eval_log_density(theta).unwrap();
    assert_eq!(
        lp.to_bits(),
        reference.to_bits(),
        "{what}: value {lp} vs {reference}"
    );
    let jet = g.eval_taylor_jet(theta).unwrap();
    assert_eq!(jet.val.to_bits(), reference.to_bits());
    for i in 0..theta.len() {
        let (a, b) = (grad[i], jet.grad[i]);
        assert!(
            (a - b).abs() <= tol * b.abs().max(1.0),
            "{what}: coord {i}: adjoint {a} vs jet {b} (diff {:.3e})",
            (a - b).abs()
        );
    }
    check_gradient(&|t| g.eval_log_density(t).unwrap(), &grad, theta, 1e-6);
    // The subset entry point returns the same numbers, in any order, with repeats.
    let coords: Vec<usize> = (0..g.dim()).rev().chain(0..g.dim().min(2)).collect();
    let mut out = vec![f64::NAN; coords.len()];
    let lp2 = g.eval_subset_grad_coords(theta, &coords, &mut out).unwrap();
    assert_eq!(lp2.to_bits(), reference.to_bits());
    for (o, &c) in out.iter().zip(&coords) {
        assert_eq!(o.to_bits(), grad[c].to_bits(), "{what}: subset coord {c}");
    }
}

fn has_gaussian_marginal(g: &FactorGraph) -> bool {
    g.factors()
        .iter()
        .any(|f| matches!(f.kind, FactorKind::GaussianMarginal(_)))
}

fn spec_hoisted(g: &FactorGraph) -> bool {
    g.factors().iter().any(|f| match &f.kind {
        FactorKind::GaussianMarginal(s) => s.hoisted,
        _ => false,
    })
}

// ------------------------------------------------------------------------------------
// Shared-sigma linear-Gaussian (Birthdays-style), hoisted and row-loop.
// ------------------------------------------------------------------------------------

fn linear_gaussian_graph(offset: bool) -> FactorGraph {
    let (n, p) = (30, 6);
    let mut r = rng(3);
    let mut design = vec![0.0; n * p];
    for i in 0..n {
        let x = i as f64 / n as f64;
        for k in 0..p {
            design[i * p + k] = (k as f64 * 2.1 * x).cos() + if k == 2 { x } else { 0.0 };
        }
    }
    let y: Vec<f64> = (0..n)
        .map(|i| (4.0 * i as f64 / n as f64).sin() + 0.2 * r.normal_f64())
        .collect();
    let mut g = FactorGraph::new();
    let phi = g.add_block("phi", POS, &[], false).unwrap();
    let sigma = g.add_block("sigma", POS, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[p], false).unwrap();
    let o = offset.then(|| g.add_block("o", VarType::Continuous, &[], false).unwrap());
    g.add_factor(
        "phi_prior",
        FactorKind::Normal,
        &[g.var(phi, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "sigma_prior",
        FactorKind::Normal,
        &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    for k in 0..p {
        g.add_factor(
            format!("w_prior[{k}]"),
            FactorKind::Normal,
            &[g.var(w, k), Expr::c(0.0), g.var(phi, 0)],
        )
        .unwrap();
    }
    let mut args: Vec<Expr> = (0..p).map(|k| g.var(w, k)).collect();
    if let Some(o) = o {
        g.add_factor(
            "o_prior",
            FactorKind::Normal,
            &[g.var(o, 0), Expr::c(0.0), Expr::c(2.0)],
        )
        .unwrap();
        // The intercept enters non-affinely (Gaussian in `exp`-space is not log-quadratic),
        // so it stays in the reduced graph as a Scalar offset argument.
        args.push(g.var(o, 0).exp());
    }
    args.push(g.var(sigma, 0));
    let spec = LinearGaussianSpec {
        y,
        design,
        n,
        p,
        offset: if offset {
            OffsetKind::Scalar
        } else {
            OffsetKind::None
        },
        noise: NoiseKind::SharedSigma,
        hoisted: None,
    };
    g.add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    g
}

#[test]
fn shared_sigma_marginal_adjoint_matches_jet_hoisted_and_row_loop() {
    for offset in [false, true] {
        let g = linear_gaussian_graph(offset);
        for hoist in [true, false] {
            let plan = compile(
                &g,
                &PlannerConfig {
                    hoist_sufficient_statistics: hoist,
                    ..PlannerConfig::default()
                },
            )
            .unwrap();
            let red = plan.reduced();
            assert!(has_gaussian_marginal(red), "{:#?}", plan.decisions);
            if hoist {
                assert!(spec_hoisted(red), "hoisted member expected");
            }
            let mut r = rng(17);
            for _ in 0..4 {
                let theta: Vec<f64> = (0..red.dim()).map(|_| 0.6 * r.normal_f64()).collect();
                assert_engines_agree(
                    red,
                    &theta,
                    1e-11,
                    &format!("offset={offset} hoist={hoist}"),
                );
            }
        }
    }
}

// ------------------------------------------------------------------------------------
// Per-row log-variance (Motorcycle-style): gamma' != 0 on every row.
// ------------------------------------------------------------------------------------

#[test]
fn per_row_log_variance_marginal_adjoint_matches_jet() {
    let (n, pf, pg) = (25, 5, 3);
    let mut r = rng(9);
    let mut df = vec![0.0; n * pf];
    let mut dg = vec![0.0; n * pg];
    let mut y = vec![0.0; n];
    for i in 0..n {
        let x = i as f64 / n as f64;
        for k in 0..pf {
            df[i * pf + k] = (k as f64 * std::f64::consts::PI * x).cos();
        }
        for k in 0..pg {
            dg[i * pg + k] = (k as f64 * std::f64::consts::PI * x).sin() * 0.6 + 0.3;
        }
        y[i] = (5.0 * x).sin() + (0.2 + x) * r.normal_f64();
    }
    let mut g = FactorGraph::new();
    let f = g.add_block("f", VarType::Continuous, &[pf], false).unwrap();
    let gb = g.add_block("g", VarType::Continuous, &[pg], false).unwrap();
    for k in 0..pf {
        g.add_factor(format!("f[{k}]"), FactorKind::StdNormal, &[g.var(f, k)])
            .unwrap();
    }
    for k in 0..pg {
        g.add_factor(format!("g[{k}]"), FactorKind::StdNormal, &[g.var(gb, k)])
            .unwrap();
    }
    let mut args: Vec<Expr> = (0..pf).map(|k| g.var(f, k)).collect();
    for i in 0..n {
        args.push((0..pg).fold(Expr::c(0.0), |acc, k| {
            acc + Expr::c(dg[i * pg + k]) * g.var(gb, k)
        }));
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
    g.add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    assert!(has_gaussian_marginal(red), "{:#?}", plan.decisions);
    assert_eq!(red.dim(), pg);
    for theta in [[0.0, 0.0, 0.0], [0.4, -0.3, 0.8], [-1.0, 0.5, -0.2]] {
        assert_engines_agree(red, &theta, 1e-11, "per-row log-variance");
    }
}

#[test]
fn extreme_normal_scale_reverse_adjoint_matches_dual() {
    let mut g = FactorGraph::new();
    let a = g.add_block("a", VarType::Continuous, &[], false).unwrap();
    let w = g.add_block("w", VarType::Continuous, &[], false).unwrap();
    g.add_factor("a_prior", FactorKind::StdNormal, &[g.var(a, 0)])
        .unwrap();
    let scale = (Expr::c(300.0) * g.var(a, 0)).exp();
    g.add_factor(
        "w_prior",
        FactorKind::Normal,
        &[g.var(w, 0), Expr::c(0.0), scale],
    )
    .unwrap();
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    assert!(has_gaussian_marginal(red), "{:#?}", plan.decisions);
    assert_eq!(red.dim(), 1);
    for a_val in [-1.0_f64, 1.0_f64] {
        let mut grad = [0.0_f64];
        let lp = red.eval_log_density_grad(&[a_val], &mut grad).unwrap();
        assert!(lp.is_finite(), "lp not finite at a={a_val}");
        assert!(
            (grad[0] - (-a_val)).abs() < 1e-11,
            "a={a_val}: expected grad {}, got {}",
            -a_val,
            grad[0]
        );
    }
}

// ------------------------------------------------------------------------------------
// Dense scaled precision (MVN member, `add_p` / `add_b` contraction) + Wiener drift.
// ------------------------------------------------------------------------------------

#[test]
fn dense_precision_and_wiener_drift_marginals_match_jet() {
    let d = 4;
    let mut g = FactorGraph::new();
    let tau = g.add_block("tau", POS, &[], false).unwrap();
    let a = g.add_block("a", POS, &[], false).unwrap();
    let x = g.add_block("x", VarType::Continuous, &[d], false).unwrap();
    let v = g.add_block("v", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::Normal,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "a_prior",
        FactorKind::Normal,
        &[g.var(a, 0), Expr::c(1.2), Expr::c(0.5)],
    )
    .unwrap();
    // Tridiagonal (RW-like, made SPD) precision s * Q0.
    let mut q0 = vec![0.0; d * d];
    for i in 0..d {
        q0[i * d + i] = 2.5;
        if i + 1 < d {
            q0[i * d + i + 1] = -1.0;
            q0[(i + 1) * d + i] = -1.0;
        }
    }
    let mut lchol = q0.clone();
    let log_det_q0 = common::chol(&mut lchol, d);
    let mut args: Vec<Expr> = (0..d).map(|i| g.var(x, i)).collect();
    args.extend((0..d).map(|_| g.var(v, 0) * Expr::c(0.5)));
    args.push(g.var(tau, 0));
    g.add_factor(
        "x_prior",
        FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec {
            d,
            prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
        })),
        &args,
    )
    .unwrap();
    for (i, yi) in [0.3, -0.5, 1.1, 0.2].iter().enumerate() {
        g.add_factor(
            format!("y[{i}]"),
            FactorKind::Normal,
            &[Expr::c(*yi), g.var(x, i), Expr::c(0.7)],
        )
        .unwrap();
    }
    g.add_factor(
        "v_prior",
        FactorKind::Normal,
        &[g.var(v, 0), Expr::c(0.0), Expr::c(1.5)],
    )
    .unwrap();
    for (j, (rt, up)) in [(0.55, true), (0.8, false), (1.3, true), (0.62, true)]
        .into_iter()
        .enumerate()
    {
        g.add_factor(
            format!("rt[{j}]"),
            FactorKind::WienerFirstPassage {
                rt,
                boundary: if up { Boundary::Upper } else { Boundary::Lower },
            },
            &[g.var(a, 0), Expr::c(0.2), Expr::c(0.45), g.var(v, 0)],
        )
        .unwrap();
    }
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    let red = plan.reduced();
    assert!(has_gaussian_marginal(red), "{:#?}", plan.decisions);
    let mut r = rng(23);
    for _ in 0..4 {
        let theta: Vec<f64> = (0..red.dim()).map(|_| 0.4 * r.normal_f64()).collect();
        assert_engines_agree(red, &theta, 1e-10, "dense precision + wiener drift");
    }
}

// ------------------------------------------------------------------------------------
// Subset gradients, new 1D families, and edge cases on an un-reduced graph.
// ------------------------------------------------------------------------------------

fn families_graph() -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
    let pos = g.add_block("pos", POS, &[3], false).unwrap();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let sig = g.add_block("sig", POS, &[], false).unwrap();
    let c = g
        .add_block(
            "c",
            VarType::Constrained(SupportConstraint::Ordered),
            &[3],
            false,
        )
        .unwrap();
    let s = g
        .add_block(
            "s",
            VarType::Constrained(SupportConstraint::Simplex),
            &[3],
            false,
        )
        .unwrap();
    let (vx, vmu, vsig) = (g.var(x, 0), g.var(mu, 0), g.var(sig, 0));
    g.add_factor(
        "cauchy",
        FactorKind::Cauchy,
        &[vx.clone(), vmu.clone(), vsig.clone()],
    )
    .unwrap();
    g.add_factor(
        "lognormal",
        FactorKind::LogNormal,
        &[g.var(pos, 0), vmu.clone(), vsig.clone()],
    )
    .unwrap();
    g.add_factor(
        "inv_gamma",
        FactorKind::InvGamma,
        &[g.var(pos, 1), Expr::c(2.5), vsig.clone()],
    )
    .unwrap();
    g.add_factor(
        "exponential",
        FactorKind::Exponential,
        &[g.var(pos, 2), vsig.clone()],
    )
    .unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[vmu, Expr::c(0.0), Expr::c(2.0)],
    )
    .unwrap();
    g.add_factor(
        "c_prior",
        FactorKind::StudentT,
        &[g.var(c, 2) - g.var(c, 0), Expr::c(3.0), Expr::c(1.0), vsig],
    )
    .unwrap();
    g.add_factor(
        "s_like",
        FactorKind::Expression,
        &[g.var(s, 0).ln() * Expr::c(3.0) + g.var(s, 2).ln() + vx * g.var(c, 1)],
    )
    .unwrap();
    g
}

#[test]
fn new_families_match_closed_forms_and_all_semantics() {
    let g = families_graph();
    let mut r = rng(31);
    let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
    // Closed forms for the four new families (Jacobians added by hand).
    let probe = {
        let mut h = FactorGraph::new();
        let x = h.add_block("x", VarType::Continuous, &[], false).unwrap();
        let pos = h.add_block("pos", POS, &[3], false).unwrap();
        let mu = h.add_block("mu", VarType::Continuous, &[], false).unwrap();
        let sig = h.add_block("sig", POS, &[], false).unwrap();
        let (vx, vmu, vsig) = (h.var(x, 0), h.var(mu, 0), h.var(sig, 0));
        h.add_factor("c", FactorKind::Cauchy, &[vx, vmu.clone(), vsig.clone()])
            .unwrap();
        h.add_factor(
            "l",
            FactorKind::LogNormal,
            &[h.var(pos, 0), vmu, vsig.clone()],
        )
        .unwrap();
        h.add_factor(
            "i",
            FactorKind::InvGamma,
            &[h.var(pos, 1), Expr::c(2.5), vsig.clone()],
        )
        .unwrap();
        h.add_factor("e", FactorKind::Exponential, &[h.var(pos, 2), vsig])
            .unwrap();
        h
    };
    let t = &theta[..6];
    let (x, p0, p1, p2, mu, s) = (t[0], t[1].exp(), t[2].exp(), t[3].exp(), t[4], t[5].exp());
    let z = (x - mu) / s;
    let want = (-LN_PI - s.ln() - (z * z).ln_1p())
        + (ln_normal(p0.ln(), mu, s) - p0.ln())
        + (2.5 * s.ln() - lgamma(2.5) - 3.5 * p1.ln() - s / p1)
        + (s.ln() - s * p2)
        + (t[1] + t[2] + t[3] + t[5]);
    let got = probe.eval_log_density(t).unwrap();
    assert!((got - want).abs() < 1e-12, "{got} vs {want}");
    // Gradient engines, subset, finite differences.
    assert_engines_agree(&g, &theta, 1e-12, "families");
    assert_engines_agree(&probe, t, 1e-12, "closed-form families");
    // Interval enclosure contains point values over a small box.
    let boxes: Vec<Interval> = theta
        .iter()
        .map(|&v| Interval::new(v - 1e-3, v + 1e-3).unwrap())
        .collect();
    let enc = g.eval_interval_enclosure(&boxes).unwrap();
    for k in 0..8 {
        let pt: Vec<f64> = theta
            .iter()
            .enumerate()
            .map(|(i, &v)| v + 1e-3 * ((i * 3 + k) as f64 * 0.7).sin())
            .collect();
        let val = g.eval_log_density(&pt).unwrap();
        assert!(enc.contains(val), "{val} not in {enc:?}");
    }
    // Exponential enforces nonnegative outcomes on unconstrained coordinates and intervals.
    let mut exp_g = FactorGraph::new();
    let ex = exp_g
        .add_block("x", VarType::Continuous, &[], false)
        .unwrap();
    exp_g
        .add_factor(
            "e",
            FactorKind::Exponential,
            &[exp_g.var(ex, 0), Expr::c(1.5)],
        )
        .unwrap();
    let mut eg = [9.0];
    assert_eq!(exp_g.eval_log_density(&[-0.5]).unwrap(), f64::NEG_INFINITY);
    assert_eq!(
        exp_g.eval_log_density_grad(&[-0.5], &mut eg).unwrap(),
        f64::NEG_INFINITY
    );
    assert_eq!(eg, [0.0]);
    assert!(
        exp_g
            .eval_interval_enclosure(&[Interval::new(-0.1, 0.5).unwrap()])
            .is_err()
    );
}

#[test]
fn subset_gradient_validates_inputs() {
    let g = families_graph();
    let theta = vec![0.1; g.dim()];
    let mut out = [0.0; 2];
    assert!(matches!(
        g.eval_subset_grad_coords(&theta, &[0], &mut out),
        Err(IrError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        g.eval_subset_grad_coords(&theta, &[0, g.dim()], &mut out),
        Err(IrError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        g.eval_subset_grad_coords(&theta[1..], &[0, 1], &mut out),
        Err(IrError::DimensionMismatch { .. })
    ));
    // Empty subset: just the value.
    let lp = g.eval_subset_grad_coords(&theta, &[], &mut []).unwrap();
    assert_eq!(lp.to_bits(), g.eval_log_density(&theta).unwrap().to_bits());
}

#[test]
fn outside_support_returns_value_with_zero_gradient() {
    let mut g = FactorGraph::new();
    let a = g.add_block("a", POS, &[], false).unwrap();
    let ndt = g.add_block("ndt", VarType::Continuous, &[], false).unwrap();
    g.add_factor(
        "rt",
        FactorKind::WienerFirstPassage {
            rt: 0.5,
            boundary: Boundary::Upper,
        },
        &[g.var(a, 0), g.var(ndt, 0), Expr::c(0.5), Expr::c(0.3)],
    )
    .unwrap();
    // ndt = 0.9 > rt: outside the support.
    let mut grad = [f64::NAN; 2];
    let lp = g.eval_log_density_grad(&[0.0, 0.9], &mut grad).unwrap();
    assert_eq!(lp, f64::NEG_INFINITY);
    assert_eq!(grad, [0.0, 0.0]);
    let mut out = [f64::NAN];
    let lp = g
        .eval_subset_grad_coords(&[0.0, 0.9], &[1], &mut out)
        .unwrap();
    assert_eq!(lp, f64::NEG_INFINITY);
    assert_eq!(out, [0.0]);
    // Inside: the Wiener derivative matches finite differences.
    assert_engines_agree(&g, &[0.1, 0.2], 1e-11, "wiener");
}

#[derive(Debug)]
struct GradOnly;

impl OpaqueDensity for GradOnly {
    fn log_density(&self, x: &[f64]) -> f64 {
        -0.5 * x.iter().map(|v| v * v).sum::<f64>() + x[0] * x[1]
    }
    fn gradient(&self, x: &[f64], grad: &mut [f64]) -> Option<f64> {
        grad[0] = -x[0] + x[1];
        grad[1] = -x[1] + x[0];
        Some(self.log_density(x))
    }
}

#[test]
fn gradient_only_opaque_leaves_differentiate_first_order() {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[2], false).unwrap();
    g.add_factor(
        "leaf",
        FactorKind::OpaqueLeaf(OpaqueLeafSpec {
            name: "grad-only".into(),
            handle: Some(Arc::new(GradOnly)),
        }),
        &[g.var(x, 0).exp(), g.var(x, 1)],
    )
    .unwrap();
    let theta = [0.3, -0.4];
    let mut grad = [0.0; 2];
    g.eval_log_density_grad(&theta, &mut grad).unwrap();
    check_gradient(&|t| g.eval_log_density(t).unwrap(), &grad, &theta, 1e-6);
    // The second-order semantics still needs a Hessian-vector product.
    assert!(matches!(
        g.eval_taylor_jet(&theta),
        Err(IrError::SemanticsUnavailable { .. })
    ));
}

// ------------------------------------------------------------------------------------
// Reverse mode through plain tape factors: few arguments, many coordinates per factor.
// ------------------------------------------------------------------------------------

#[test]
fn factors_reading_many_coordinates_match_jet() {
    let p = 7;
    let mut r = rng(41);
    let mut g = FactorGraph::new();
    let b = g.add_block("b", VarType::Continuous, &[p], false).unwrap();
    let s = g.add_block("s", POS, &[], false).unwrap();
    let q = VarType::Constrained(SupportConstraint::Simplex);
    let q = g.add_block("q", q, &[4], false).unwrap();
    let mut eta = |g: &FactorGraph| {
        (0..p).fold(Expr::c(0.2), |e, j| {
            e + g.var(b, j) * Expr::c(r.normal_f64())
        })
    };
    for i in 0..6_u64 {
        let e = eta(&g);
        let y = i % 2 == 0;
        g.add_factor(format!("bern{i}"), FactorKind::BernoulliLogit { y }, &[e])
            .unwrap();
        let e = eta(&g);
        g.add_factor(format!("pois{i}"), FactorKind::Poisson { k: i }, &[e.exp()])
            .unwrap();
        // The mean and the scale share slots, and one root is used for two arguments.
        let e = eta(&g);
        let sd = g.var(s, 0) * (g.var(b, 0) * Expr::c(0.3)).exp();
        g.add_factor(
            format!("norm{i}"),
            FactorKind::Normal,
            &[Expr::c(0.4), e, sd],
        )
        .unwrap();
        let e = eta(&g);
        g.add_factor(
            format!("same{i}"),
            FactorKind::Normal,
            &[e.clone(), Expr::c(0.0), e.exp()],
        )
        .unwrap();
    }
    // Simplex slots: the adjoint has to go back through a non-elementwise transform.
    let mix = (0..4).fold(Expr::c(0.0), |e, k| {
        e + g.var(q, k) * Expr::c(0.5 + k as f64)
    });
    g.add_factor("mix", FactorKind::Expression, &[mix.ln()])
        .unwrap();
    let mut r = rng(43);
    for _ in 0..5 {
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
        assert_engines_agree(&g, &theta, 1e-11, "many coordinates per factor");
    }
}
