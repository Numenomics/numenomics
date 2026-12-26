//! `CompiledDensity` against the reference evaluator of the same graph: every compiled factor
//! kind, every Gaussian row reduction, the support boundary and the refusals.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use super::common;
use common::rng;
use numenomics_ir::graph::{
    BlockId, Expr, FactorGraph, FactorKind, LinearGaussianSpec, NoiseKind, OffsetKind, UnOp,
};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_ir::{CompiledDensity, CompiledDensityStats, DensityScratch};

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));
const REAL: VarType = VarType::Continuous;

fn c(x: f64) -> Expr {
    Expr::c(x)
}

fn block(g: &mut FactorGraph, name: &str, ty: VarType, n: usize) -> BlockId {
    g.add_block(name, ty, &[n], false).unwrap()
}

fn factor(g: &mut FactorGraph, kind: FactorKind, args: &[Expr]) {
    let label = format!("f{}", g.factors().len());
    g.add_factor(label, kind, args).unwrap();
}

/// Value and gradient equal the reference at random points of several scales.
fn assert_matches(g: &FactorGraph, what: &str) -> CompiledDensityStats {
    let compiled = CompiledDensity::compile(g).unwrap_or_else(|e| panic!("{what}: {e}"));
    let mut scratch = DensityScratch::default();
    let mut r = rng(11);
    let d = g.dim();
    for k in 0..12 {
        let scale = [0.1, 0.7, 1.5][k % 3];
        let x: Vec<f64> = (0..d).map(|_| scale * r.normal_f64()).collect();
        let (mut want, mut got) = (vec![0.0; d], vec![f64::NAN; d]);
        let lp = g.eval_log_density_grad(&x, &mut want).unwrap();
        let v = compiled.log_density_grad(&x, &mut got, &mut scratch);
        assert!(lp.is_finite(), "{what}: reference {lp}");
        assert!(
            (v - lp).abs() <= 1e-11 * (1.0 + lp.abs()),
            "{what}: value {v} vs {lp}"
        );
        assert_eq!(
            v.to_bits(),
            compiled.log_density(&x, &mut scratch).to_bits(),
            "{what}: value-only call"
        );
        let top = want.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-10 * top, "{what}: d[{i}] {a} vs {b}");
        }
    }
    compiled.stats()
}

#[test]
fn every_factor_kind_matches_the_reference() {
    type Args = fn(&FactorGraph, BlockId, BlockId) -> Vec<Expr>;
    let cases: Vec<(&str, FactorKind, Args)> = vec![
        ("normal", FactorKind::Normal, |g, x, p| {
            vec![g.var(x, 0), g.var(x, 1), g.var(p, 0)]
        }),
        ("std_normal", FactorKind::StdNormal, |g, x, _| {
            vec![g.var(x, 0) * g.var(x, 1)]
        }),
        ("student_t", FactorKind::StudentT, |g, x, p| {
            vec![g.var(x, 0), g.var(p, 1), g.var(x, 1), g.var(p, 0)]
        }),
        ("cauchy", FactorKind::Cauchy, |g, x, p| {
            vec![g.var(x, 0), g.var(x, 1), g.var(p, 0)]
        }),
        ("lognormal", FactorKind::LogNormal, |g, x, p| {
            vec![g.var(p, 1), g.var(x, 1), g.var(p, 0)]
        }),
        ("gamma", FactorKind::Gamma, |g, _, p| {
            vec![g.var(p, 0), g.var(p, 1), g.var(p, 2)]
        }),
        ("inv_gamma", FactorKind::InvGamma, |g, _, p| {
            vec![g.var(p, 0), g.var(p, 1), g.var(p, 2)]
        }),
        ("beta", FactorKind::Beta, |g, x, p| {
            vec![g.var(x, 0).sigmoid(), g.var(p, 1), g.var(p, 2)]
        }),
        ("exponential", FactorKind::Exponential, |g, _, p| {
            vec![g.var(p, 0), g.var(p, 1)]
        }),
        ("poisson", FactorKind::Poisson { k: 3 }, |g, x, _| {
            vec![g.var(x, 0).exp()]
        }),
        ("poisson_0", FactorKind::Poisson { k: 0 }, |g, x, _| {
            vec![g.var(x, 0).exp()]
        }),
        (
            "bernoulli_1",
            FactorKind::BernoulliLogit { y: true },
            |g, x, _| vec![g.var(x, 0) - g.var(x, 1)],
        ),
        (
            "bernoulli_0",
            FactorKind::BernoulliLogit { y: false },
            |g, x, _| vec![g.var(x, 0) * g.var(x, 1)],
        ),
        (
            "binomial",
            FactorKind::BinomialLogit { y: 4, n: 9 },
            |g, x, _| vec![g.var(x, 0) + g.var(x, 1)],
        ),
        (
            "log_barrier",
            FactorKind::LogBarrier { n: 2.0 },
            |g, _, p| vec![g.var(p, 0) + g.var(p, 1)],
        ),
        ("expression", FactorKind::Expression, |g, x, p| {
            let mix = (g.var(x, 0) - c(1.0)).log_add_exp(g.var(x, 1) * c(0.5));
            vec![mix - g.var(p, 0) / g.var(p, 1) + g.var(x, 1).apply(UnOp::Sin)]
        }),
    ];
    for (name, kind, args) in cases {
        let mut g = FactorGraph::new();
        let x = block(&mut g, "x", REAL, 2);
        let p = block(&mut g, "p", POS, 3);
        let args = args(&g, x, p);
        factor(&mut g, kind, &args);
        assert_matches(&g, name);
    }
}

#[test]
fn bounded_and_upper_bounded_coordinates_match_the_reference() {
    let mut g = FactorGraph::new();
    let bounded = VarType::Constrained(SupportConstraint::Bounded { lo: -1.0, hi: 3.0 });
    let u = block(&mut g, "u", bounded, 2);
    let v = block(
        &mut g,
        "v",
        VarType::Constrained(SupportConstraint::UpperBound(2.0)),
        1,
    );
    let l = block(
        &mut g,
        "l",
        VarType::Constrained(SupportConstraint::LowerBound(-4.0)),
        1,
    );
    let args = [g.var(u, 0) * g.var(v, 0), g.var(l, 0), g.var(u, 1).exp()];
    factor(&mut g, FactorKind::Normal, &args);
    assert_matches(&g, "bounds");
}

/// `n` rows `y_i ~ normal(x_i' beta + offset, sigma)`.
fn regression(n: usize, p: usize, distinct_rows: usize) -> FactorGraph {
    let mut r = rng(5);
    let rows: Vec<f64> = (0..distinct_rows * p).map(|_| r.normal_f64()).collect();
    let design = (0..n)
        .flat_map(|i| rows[(i % distinct_rows) * p..][..p].to_vec())
        .collect();
    let y = (0..n).map(|_| 3.0 + r.normal_f64()).collect();
    let mut g = FactorGraph::new();
    let b = block(&mut g, "b", REAL, p);
    let o = block(&mut g, "o", REAL, 1);
    let s = block(&mut g, "s", POS, 1);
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
    factor(&mut g, FactorKind::LinearGaussian(Box::new(spec)), &args);
    g
}

#[test]
fn regression_rows_collapse_to_the_number_of_coefficients() {
    // 700 rows also cross the chunk boundary of the incremental QR.
    let s = assert_matches(&regression(700, 5, 700), "dense design");
    assert_eq!((s.gaussian_rows, s.reduced_rows), (700, 6));
    // Repeated rows merge into cells first; fewer rows than coefficients stay as they are.
    let s = assert_matches(&regression(90, 5, 3), "repeated rows");
    assert_eq!((s.gaussian_rows, s.reduced_rows), (90, 3));
    let s = assert_matches(&regression(4, 8, 4), "underdetermined");
    assert_eq!((s.gaussian_rows, s.reduced_rows), (4, 4));
}

#[test]
fn rank_deficient_design_matches_the_reference() {
    let mut g = FactorGraph::new();
    let b = block(&mut g, "b", REAL, 3);
    let s = block(&mut g, "s", POS, 1);
    for i in 0..40 {
        // The third column is the sum of the first two.
        let (u, v) = (f64::from(i).sin(), f64::from(i).cos());
        let mu = g.var(b, 0) * c(u) + g.var(b, 1) * c(v) + g.var(b, 2) * c(u + v);
        let args = [c(0.1 * f64::from(i)), mu, g.var(s, 0)];
        factor(&mut g, FactorKind::Normal, &args);
    }
    let s = assert_matches(&g, "rank deficient");
    assert!(s.reduced_rows <= 3, "{s:?}");
}

#[test]
fn varying_intercepts_reduce_per_group_and_keep_nonlinear_atoms() {
    // Non-centered: the residual is linear in `mu` and in the products `tau * z_j`.
    let (groups, per) = (12, 25);
    let mut r = rng(8);
    let mut g = FactorGraph::new();
    let mu = block(&mut g, "mu", REAL, 1);
    let z = block(&mut g, "z", REAL, groups);
    let tau = block(&mut g, "tau", POS, 1);
    let sigma = block(&mut g, "sigma", POS, 1);
    for j in 0..groups {
        let args = [g.var(z, j)];
        factor(&mut g, FactorKind::StdNormal, &args);
        for _ in 0..per {
            let mean = g.var(mu, 0) + g.var(tau, 0) * g.var(z, j);
            let args = [c(r.normal_f64()), mean, g.var(sigma, 0)];
            factor(&mut g, FactorKind::Normal, &args);
        }
    }
    let s = assert_matches(&g, "varying intercepts");
    assert_eq!(s.gaussian_rows, groups * per + groups);
    assert!(s.reduced_rows <= 2 * groups, "{s:?}");
}

#[test]
fn values_outside_the_support_are_rejected_with_a_zero_gradient() {
    let mut g = FactorGraph::new();
    let x = block(&mut g, "x", REAL, 2);
    // Two rows share the scale `x_1`, which may be negative.
    for y in [0.3, 0.9] {
        let args = [c(y), g.var(x, 0), g.var(x, 1)];
        factor(&mut g, FactorKind::Normal, &args);
    }
    let compiled = CompiledDensity::compile(&g).unwrap();
    let mut scratch = DensityScratch::default();
    let mut grad = [1.0; 2];
    for bad in [
        [0.0, -1.0],
        [0.0, 0.0],
        [f64::NAN, 1.0],
        [f64::INFINITY, 1.0],
    ] {
        let lp = compiled.log_density_grad(&bad, &mut grad, &mut scratch);
        assert_eq!((lp, grad), (f64::NEG_INFINITY, [0.0; 2]), "{bad:?}");
        let value_only = compiled.log_density(&bad, &mut scratch);
        assert_eq!(value_only.to_bits(), f64::NEG_INFINITY.to_bits());
    }
    // A rejected point leaves no trace in the scratch.
    assert!(
        compiled
            .log_density_grad(&[0.0, 1.0], &mut grad, &mut scratch)
            .is_finite()
    );
}

#[test]
fn unproven_supports_and_uncovered_parts_are_refused() {
    // `ln x` has coefficient `alpha - 1 = 0`: nothing in the formula would reject `x < 0`.
    let mut g = FactorGraph::new();
    let x = block(&mut g, "x", REAL, 1);
    let args = [g.var(x, 0), c(1.0), c(2.0)];
    factor(&mut g, FactorKind::Gamma, &args);
    let e = CompiledDensity::compile(&g).unwrap_err();
    assert!(e.contains("outcome is not known"), "{e}");

    let mut g = FactorGraph::new();
    let ordered = VarType::Constrained(SupportConstraint::Ordered);
    let x = block(&mut g, "x", ordered, 2);
    let args = [g.var(x, 0)];
    factor(&mut g, FactorKind::StdNormal, &args);
    let e = CompiledDensity::compile(&g).unwrap_err();
    assert!(e.contains("variable `x`"), "{e}");
}

#[test]
fn reusing_density_scratch_across_different_densities_is_exact() {
    let mut g1 = FactorGraph::new();
    let b1 = block(
        &mut g1,
        "b1",
        VarType::Constrained(SupportConstraint::Bounded { lo: -1.0, hi: 2.0 }),
        3,
    );
    let p1 = block(&mut g1, "p1", POS, 2);
    for i in 0..3 {
        let args = [g1.var(b1, i), c(0.25 * i as f64), g1.var(p1, i % 2)];
        factor(&mut g1, FactorKind::Normal, &args);
    }

    let mut g2 = FactorGraph::new();
    let u2 = block(
        &mut g2,
        "u2",
        VarType::Constrained(SupportConstraint::UpperBound(3.0)),
        2,
    );
    let r2 = block(&mut g2, "r2", REAL, 1);
    let args = [g2.var(u2, 0), g2.var(r2, 0) + c(1.5), c(0.8)];
    factor(&mut g2, FactorKind::Normal, &args);
    let args = [g2.var(u2, 1), c(-0.7), c(1.2)];
    factor(&mut g2, FactorKind::Normal, &args);

    let c1 = CompiledDensity::compile(&g1).unwrap();
    let c2 = CompiledDensity::compile(&g2).unwrap();
    let mut scratch = DensityScratch::default();

    let x1 = [0.3, -0.8, 1.1, -0.4, 0.6];
    let x2 = [-0.5, 0.9, 0.2];
    for _ in 0..3 {
        let (mut want1, mut got1) = (vec![0.0; x1.len()], vec![0.0; x1.len()]);
        let lp1 = g1.eval_log_density_grad(&x1, &mut want1).unwrap();
        let v1 = c1.log_density_grad(&x1, &mut got1, &mut scratch);
        assert!((v1 - lp1).abs() < 1e-11 * (1.0 + lp1.abs()));
        for (a, b) in got1.iter().zip(&want1) {
            assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()));
        }

        let (mut want2, mut got2) = (vec![0.0; x2.len()], vec![0.0; x2.len()]);
        let lp2 = g2.eval_log_density_grad(&x2, &mut want2).unwrap();
        let v2 = c2.log_density_grad(&x2, &mut got2, &mut scratch);
        assert!((v2 - lp2).abs() < 1e-11 * (1.0 + lp2.abs()));
        for (a, b) in got2.iter().zip(&want2) {
            assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()));
        }
    }
}
