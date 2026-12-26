//! Parity, bad-condition stress tests, and `--release` microbenchmarks for:
//! 1. `FactorGraph::eval_log_density_grad` reverse-mode adjoints for multi-argument factors:
//!    `LinearGaussian` (hoisted & unhoisted, scalar/per-row offsets, shared sigma & per-row
//!    log-variance), `MultiNormalPrec` (diagonal, dense-scaled, semi-definite-scaled),
//!    `MultinomialLogit`, `Multinomial`, `CategoricalLogit`, `Categorical`,
//!    `OrderedLogistic`, and `OrderedProbit`.
//! 2. `MarginalAdjoint::try_slot_grads` single-sweep reverse-mode adjoints for hoisted
//!    `LinearGaussian` and `MemberForm::Mvn` (`Diagonal`, `DenseScaled`, `SemiDefiniteScaled`).
//! 3. `GpMarginalModel::conditional` & `marginal_log_density_grad` optimizations across
//!    moderate, high-noise cancellation (`sigma = 100 * alpha`), near-noiseless
//!    (`sigma = 1e-4 * alpha`), duplicate-input, and `N = 1` regimes.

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
use common::{check_gradient, rng};
use numenomics_ir::graph::{
    Expr, FactorGraph, FactorKind, LinearGaussianSpec, MvnPrecSpec, NoiseKind, OffsetKind,
    PrecisionKind,
};
use numenomics_ir::planner::gp_marginal::{GpKernel, GpMarginalModel};
use numenomics_ir::planner::{PlannerConfig, compile};
use numenomics_ir::schema::{SupportConstraint, VarType};

const POS: VarType = VarType::Constrained(SupportConstraint::LowerBound(0.0));

/// Verify:
/// - `eval_log_density_grad` value is bit-identical to `eval_log_density`
/// - gradient matches `Jet2` forward mode to `tol` (relative)
/// - gradient matches central finite differences (when `check_fd` is true)
/// - `eval_subset_grad_coords` is bit-identical to `eval_log_density_grad` in any order
fn assert_full_parity(g: &FactorGraph, theta: &[f64], tol: f64, check_fd: bool, what: &str) {
    let reference = g.eval_log_density(theta).unwrap();
    let mut grad = vec![f64::NAN; g.dim()];
    let lp = g.eval_log_density_grad(theta, &mut grad).unwrap();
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
            "{what}: coord {i}: grad {a:e} vs jet {b:e} (diff {:e})",
            (a - b).abs()
        );
    }
    if check_fd {
        check_gradient(&|t| g.eval_log_density(t).unwrap(), &grad, theta, 1e-6);
    }
    // Subset gradient bit-identity (reversed + repeated coordinates).
    let coords: Vec<usize> = (0..g.dim()).rev().chain(0..g.dim().min(3)).collect();
    let mut sub = vec![f64::NAN; coords.len()];
    let lp_sub = g.eval_subset_grad_coords(theta, &coords, &mut sub).unwrap();
    assert_eq!(lp_sub.to_bits(), reference.to_bits());
    for (o, &c) in sub.iter().zip(&coords) {
        assert_eq!(
            o.to_bits(),
            grad[c].to_bits(),
            "{what}: subset coord {c} mismatch ({o} vs {})",
            grad[c]
        );
    }
    // Also test a single-coordinate subset for bit-identity.
    if g.dim() > 0 {
        let mid = g.dim() / 2;
        let mut one = [f64::NAN];
        let lp1 = g.eval_subset_grad_coords(theta, &[mid], &mut one).unwrap();
        assert_eq!(lp1.to_bits(), reference.to_bits());
        assert_eq!(one[0].to_bits(), grad[mid].to_bits());
    }
}

fn build_linear_gaussian(
    n: usize,
    p: usize,
    offset: OffsetKind,
    noise: NoiseKind,
    hoist: bool,
    seed: u64,
) -> FactorGraph {
    let mut r = rng(seed);
    let design: Vec<f64> = (0..n * p).map(|_| 0.4 * r.normal_f64()).collect();
    let y: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[p], false).unwrap();
    let mut args: Vec<Expr> = (0..p).map(|j| g.var(x, j)).collect();
    match offset {
        OffsetKind::None => {}
        OffsetKind::Scalar => {
            let o = g.add_block("o", VarType::Continuous, &[], false).unwrap();
            args.push(g.var(o, 0) * Expr::c(1.3) + Expr::c(0.2));
        }
        OffsetKind::PerRow => {
            let o = g.add_block("o", VarType::Continuous, &[n], false).unwrap();
            for i in 0..n {
                args.push(g.var(o, i));
            }
        }
    }
    match noise {
        NoiseKind::SharedSigma => {
            let s = g.add_block("sigma", POS, &[], false).unwrap();
            args.push(g.var(s, 0));
        }
        NoiseKind::PerRowLogVariance => {
            let lv = g.add_block("lv", VarType::Continuous, &[n], false).unwrap();
            for i in 0..n {
                args.push(g.var(lv, i));
            }
        }
    }
    let mut spec = LinearGaussianSpec {
        y,
        design,
        n,
        p,
        offset,
        noise,
        hoisted: None,
    };
    if hoist {
        spec.hoist();
    }
    g.add_factor("lg", FactorKind::LinearGaussian(Box::new(spec)), &args)
        .unwrap();
    g
}

fn spd_tridiag(d: usize) -> (Vec<f64>, f64) {
    let mut q0 = vec![0.0; d * d];
    for i in 0..d {
        q0[i * d + i] = 2.5;
        if i + 1 < d {
            q0[i * d + i + 1] = -0.8;
            q0[(i + 1) * d + i] = -0.8;
        }
    }
    let mut l = q0.clone();
    let log_det = common::chol(&mut l, d);
    (q0, log_det)
}

/// Rank-deficient (rank `d - 1`) RW1 graph Laplacian precision matrix.
fn rw1_semidefinite(d: usize) -> (Vec<f64>, usize, f64) {
    let mut q0 = vec![0.0; d * d];
    for i in 0..d {
        let deg = if i == 0 || i + 1 == d { 1.0 } else { 2.0 };
        q0[i * d + i] = deg;
        if i + 1 < d {
            q0[i * d + i + 1] = -1.0;
            q0[(i + 1) * d + i] = -1.0;
        }
    }
    // Nonzero eigenvalues of RW1 Laplacian: 2 - 2 cos(k pi / d), k = 1..d-1.
    let mut log_pdet = 0.0;
    for k in 1..d {
        let lam = 2.0 - 2.0 * (core::f64::consts::PI * k as f64 / d as f64).cos();
        log_pdet += lam.ln();
    }
    (q0, d - 1, log_pdet)
}

fn build_mvn_prec(d: usize, kind: &str) -> FactorGraph {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[d], false).unwrap();
    let mu = g.add_block("mu", VarType::Continuous, &[d], false).unwrap();
    let mut args: Vec<Expr> = (0..d).map(|i| g.var(x, i)).collect();
    args.extend((0..d).map(|i| g.var(mu, i) * Expr::c(0.7) + Expr::c(0.1)));
    let prec = match kind {
        "diagonal" => {
            let q = g.add_block("q", POS, &[d], false).unwrap();
            args.extend((0..d).map(|i| g.var(q, i)));
            PrecisionKind::Diagonal
        }
        "dense" => {
            let s = g.add_block("s", POS, &[], false).unwrap();
            args.push(g.var(s, 0));
            let (q0, log_det_q0) = spd_tridiag(d);
            PrecisionKind::DenseScaled { q0, log_det_q0 }
        }
        "semidefinite" => {
            let s = g.add_block("s", POS, &[], false).unwrap();
            args.push(g.var(s, 0));
            let (q0, rank, log_pdet_q0) = rw1_semidefinite(d);
            PrecisionKind::SemiDefiniteScaled {
                q0,
                rank,
                log_pdet_q0,
            }
        }
        _ => unreachable!(),
    };
    g.add_factor(
        "mvn",
        FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec { d, prec })),
        &args,
    )
    .unwrap();
    g
}

#[test]
fn linear_gaussian_reverse_adjoint_parity_all_variants() {
    let mut r = rng(101);
    for (offset, noise, hoist) in [
        (OffsetKind::None, NoiseKind::SharedSigma, true),
        (OffsetKind::Scalar, NoiseKind::SharedSigma, true),
        (OffsetKind::None, NoiseKind::SharedSigma, false),
        (OffsetKind::Scalar, NoiseKind::SharedSigma, false),
        (OffsetKind::PerRow, NoiseKind::SharedSigma, false),
        (OffsetKind::None, NoiseKind::PerRowLogVariance, false),
        (OffsetKind::Scalar, NoiseKind::PerRowLogVariance, false),
        (OffsetKind::PerRow, NoiseKind::PerRowLogVariance, false),
    ] {
        let g = build_linear_gaussian(12, 6, offset, noise, hoist, 102);
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.4 * r.normal_f64()).collect();
        assert_full_parity(
            &g,
            &theta,
            1e-12,
            true,
            &format!("LG offset={offset:?} noise={noise:?} hoist={hoist}"),
        );
    }
}

#[test]
fn mvn_prec_reverse_adjoint_parity_all_variants() {
    let mut r = rng(103);
    for kind in ["diagonal", "dense", "semidefinite"] {
        let g = build_mvn_prec(8, kind);
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
        assert_full_parity(&g, &theta, 1e-12, true, &format!("MVN {kind}"));
    }
    // Also test duplicate argument nodes (x[0] shared across two entries, constant mean).
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[4], false).unwrap();
    let s = g.add_block("s", POS, &[], false).unwrap();
    let (q0, log_det_q0) = spd_tridiag(4);
    let args = vec![
        g.var(x, 0),
        g.var(x, 0),
        g.var(x, 2),
        g.var(x, 3),
        Expr::c(0.1),
        g.var(x, 1),
        Expr::c(-0.2),
        g.var(x, 0),
        g.var(s, 0),
    ];
    g.add_factor(
        "mvn_shared",
        FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec {
            d: 4,
            prec: PrecisionKind::DenseScaled { q0, log_det_q0 },
        })),
        &args,
    )
    .unwrap();
    assert_full_parity(&g, &[0.3, -0.5, 0.7, -0.2, 0.4], 1e-12, true, "MVN shared");
}

#[test]
fn discrete_and_ordinal_reverse_adjoint_parity_and_bad_conditions() {
    let mut r = rng(104);

    // 1. MultinomialLogit: normal, huge logits ±500, and all-zero counts.
    {
        let counts = vec![0, 5, 0, 12, 3, 0, 1, 7];
        let k = counts.len();
        let mut g = FactorGraph::new();
        let eta = g
            .add_block("eta", VarType::Continuous, &[k], false)
            .unwrap();
        let args: Vec<Expr> = (0..k).map(|i| g.var(eta, i)).collect();
        g.add_factor("ml", FactorKind::MultinomialLogit { counts }, &args)
            .unwrap();
        let theta: Vec<f64> = (0..k).map(|_| r.normal_f64()).collect();
        assert_full_parity(&g, &theta, 1e-12, true, "MultinomialLogit normal");
        let extreme = vec![500.0, -500.0, 499.5, -499.0, 500.0, 0.0, -500.0, 498.0];
        assert_full_parity(&g, &extreme, 1e-12, false, "MultinomialLogit ±500");
        // All-zero counts: log-density is 0 and gradient is identically 0.
        let mut g0 = FactorGraph::new();
        let e0 = g0
            .add_block("eta", VarType::Continuous, &[5], false)
            .unwrap();
        let a0: Vec<Expr> = (0..5).map(|i| g0.var(e0, i)).collect();
        g0.add_factor(
            "ml0",
            FactorKind::MultinomialLogit { counts: vec![0; 5] },
            &a0,
        )
        .unwrap();
        assert_full_parity(
            &g0,
            &[500.0, -500.0, 0.0, 1.0, -2.0],
            1e-12,
            true,
            "ML zero counts",
        );
    }

    // 2. Multinomial: normal simplex + zero count on zero probability.
    {
        let counts = vec![0, 4, 0, 9, 2];
        let k = counts.len();
        let mut g = FactorGraph::new();
        let p = g
            .add_block(
                "p",
                VarType::Constrained(SupportConstraint::Simplex),
                &[k],
                false,
            )
            .unwrap();
        let args: Vec<Expr> = (0..k).map(|i| g.var(p, i)).collect();
        g.add_factor("m", FactorKind::Multinomial { counts }, &args)
            .unwrap();
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.6 * r.normal_f64()).collect();
        assert_full_parity(&g, &theta, 1e-12, true, "Multinomial simplex");

        // Zero probability on a zero-count bin must NOT produce NaN.
        let mut gz = FactorGraph::new();
        let q = gz.add_block("q", VarType::Continuous, &[4], false).unwrap();
        let az: Vec<Expr> = (0..4).map(|i| g_var(&gz, q, i)).collect();
        gz.add_factor(
            "mz",
            FactorKind::Multinomial {
                counts: vec![0, 3, 0, 5],
            },
            &az,
        )
        .unwrap();
        let mut grad = [f64::NAN; 4];
        let lp = gz
            .eval_log_density_grad(&[0.0, 0.4, 0.0, 0.6], &mut grad)
            .unwrap();
        assert!(lp.is_finite());
        assert_eq!(grad[0], 0.0);
        assert_eq!(grad[2], 0.0);
        assert!((grad[1] - 3.0 / 0.4).abs() < 1e-12);
        assert!((grad[3] - 5.0 / 0.6).abs() < 1e-12);
    }

    // 3. CategoricalLogit & Categorical
    {
        let k_n = 12;
        for obs_k in [1, 6, k_n] {
            let mut g = FactorGraph::new();
            let eta = g
                .add_block("eta", VarType::Continuous, &[k_n], false)
                .unwrap();
            let args: Vec<Expr> = (0..k_n).map(|i| g.var(eta, i)).collect();
            g.add_factor(
                "catl",
                FactorKind::CategoricalLogit {
                    k: obs_k,
                    n_cat: k_n,
                },
                &args,
            )
            .unwrap();
            let theta: Vec<f64> = (0..k_n).map(|_| 1.5 * r.normal_f64()).collect();
            assert_full_parity(
                &g,
                &theta,
                1e-12,
                true,
                &format!("CategoricalLogit k={obs_k}"),
            );
            let mut ext = vec![-400.0; k_n];
            ext[obs_k - 1] = 400.0;
            ext[(obs_k) % k_n] = 399.0;
            assert_full_parity(
                &g,
                &ext,
                1e-12,
                false,
                &format!("CategoricalLogit extreme k={obs_k}"),
            );
        }
        let mut gc = FactorGraph::new();
        let p = gc
            .add_block(
                "p",
                VarType::Constrained(SupportConstraint::Simplex),
                &[6],
                false,
            )
            .unwrap();
        let args: Vec<Expr> = (0..6).map(|i| gc.var(p, i)).collect();
        gc.add_factor("cat", FactorKind::Categorical { k: 3, n_cat: 6 }, &args)
            .unwrap();
        let theta: Vec<f64> = (0..gc.dim()).map(|_| 0.4 * r.normal_f64()).collect();
        assert_full_parity(&gc, &theta, 1e-12, true, "Categorical simplex");
    }

    // 4. OrderedLogistic & OrderedProbit: boundary k=1, interior, boundary k=n_cat,
    //    extreme cutpoints / eta, and unsorted invalid cutpoints!
    for is_probit in [false, true] {
        let name = if is_probit {
            "OrderedProbit"
        } else {
            "OrderedLogistic"
        };
        let n_cat = 7;
        for obs_k in [1, 2, 4, n_cat] {
            let mut g = FactorGraph::new();
            let eta = g.add_block("eta", VarType::Continuous, &[], false).unwrap();
            let cuts = g
                .add_block(
                    "c",
                    VarType::Constrained(SupportConstraint::Ordered),
                    &[n_cat - 1],
                    false,
                )
                .unwrap();
            let mut args = vec![g.var(eta, 0)];
            for j in 0..(n_cat - 1) {
                args.push(g.var(cuts, j));
            }
            let kind = if is_probit {
                FactorKind::OrderedProbit { k: obs_k, n_cat }
            } else {
                FactorKind::OrderedLogistic { k: obs_k, n_cat }
            };
            g.add_factor("ord", kind, &args).unwrap();
            let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
            assert_full_parity(&g, &theta, 1e-11, true, &format!("{name} k={obs_k}"));

            // Extreme tail eta (both positive and negative tails).
            let mut ext_pos = theta.clone();
            ext_pos[0] = if is_probit { 12.0 } else { 40.0 };
            assert_full_parity(
                &g,
                &ext_pos,
                1e-10,
                false,
                &format!("{name} extreme +eta k={obs_k}"),
            );
            let mut ext_neg = theta.clone();
            ext_neg[0] = if is_probit { -12.0 } else { -40.0 };
            assert_full_parity(
                &g,
                &ext_neg,
                1e-10,
                false,
                &format!("{name} extreme -eta k={obs_k}"),
            );
        }

        // Unsorted / invalid cutpoints (unconstrained slots with c_{k-1} >= c_k):
        // must return non-finite value and zero gradient, matching eval_log_density.
        let mut gu = FactorGraph::new();
        let eta = gu
            .add_block("eta", VarType::Continuous, &[], false)
            .unwrap();
        let cuts = gu.add_block("c", VarType::Continuous, &[4], false).unwrap();
        let mut args = vec![gu.var(eta, 0)];
        for j in 0..4 {
            args.push(gu.var(cuts, j));
        }
        let kind = if is_probit {
            FactorKind::OrderedProbit { k: 3, n_cat: 5 }
        } else {
            FactorKind::OrderedLogistic { k: 3, n_cat: 5 }
        };
        gu.add_factor("ord_bad", kind, &args).unwrap();
        for bad_theta in [
            [0.2, -1.0, 2.0, 1.0, 3.0], // c_2 > c_3 (reversed)
            [0.2, -1.0, 1.0, 1.0, 3.0], // c_2 == c_3 (equal)
        ] {
            let v_ref = gu.eval_log_density(&bad_theta).unwrap();
            assert!(
                !v_ref.is_finite(),
                "{name} invalid cutpoints must be non-finite"
            );
            let mut grad = [f64::NAN; 5];
            let v_got = gu.eval_log_density_grad(&bad_theta, &mut grad).unwrap();
            assert_eq!(v_got.to_bits(), v_ref.to_bits());
            assert_eq!(
                grad, [0.0; 5],
                "{name} invalid cutpoints must zero gradient"
            );
        }
    }
}

fn g_var(g: &FactorGraph, b: numenomics_ir::graph::BlockId, i: usize) -> Expr {
    g.var(b, i)
}

#[test]
fn marginal_adjoint_hoisted_lg_and_mvn_all_forms_parity() {
    let mut r = rng(201);

    // 1. Hoisted LinearGaussian with both kept & eliminated columns, variable sigma & scalar offset.
    {
        let (n, n_keep, n_elim) = (80, 10, 6);
        let p = n_keep + n_elim;
        let design: Vec<f64> = (0..n * p).map(|_| 0.3 * r.normal_f64()).collect();
        let y: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();
        for use_offset in [false, true] {
            let mut g = FactorGraph::new();
            let beta_keep = g
                .add_block("beta_keep", VarType::Continuous, &[n_keep], false)
                .unwrap();
            let w_elim = g
                .add_block("w_elim", VarType::Continuous, &[n_elim], false)
                .unwrap();
            let sigma = g.add_block("sigma", POS, &[], false).unwrap();
            let offset = use_offset.then(|| {
                g.add_block("offset", VarType::Continuous, &[], false)
                    .unwrap()
            });
            // Make beta_keep non-eliminable via a Student-T prior, and w_elim Gaussian-eliminable!
            for j in 0..n_keep {
                g.add_factor(
                    format!("bk_prior[{j}]"),
                    FactorKind::StudentT,
                    &[
                        g.var(beta_keep, j),
                        Expr::c(4.0),
                        Expr::c(0.0),
                        Expr::c(1.0),
                    ],
                )
                .unwrap();
            }
            for k in 0..n_elim {
                g.add_factor(
                    format!("w_prior[{k}]"),
                    FactorKind::Normal,
                    &[g.var(w_elim, k), Expr::c(0.0), Expr::c(1.5)],
                )
                .unwrap();
            }
            g.add_factor(
                "sigma_prior",
                FactorKind::Normal,
                &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
            let mut args: Vec<Expr> = (0..n_keep).map(|j| g.var(beta_keep, j)).collect();
            args.extend((0..n_elim).map(|k| g.var(w_elim, k)));
            if let Some(o) = offset {
                g.add_factor(
                    "off_prior",
                    FactorKind::StudentT,
                    &[g.var(o, 0), Expr::c(3.0), Expr::c(0.0), Expr::c(1.0)],
                )
                .unwrap();
                args.push(g.var(o, 0));
            }
            args.push(g.var(sigma, 0));
            let spec = LinearGaussianSpec {
                y: y.clone(),
                design: design.clone(),
                n,
                p,
                offset: if use_offset {
                    OffsetKind::Scalar
                } else {
                    OffsetKind::None
                },
                noise: NoiseKind::SharedSigma,
                hoisted: None,
            };
            g.add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
                .unwrap();
            let plan = compile(
                &g,
                &PlannerConfig {
                    hoist_sufficient_statistics: true,
                    ..PlannerConfig::default()
                },
            )
            .unwrap();
            let red = plan.reduced();
            assert!(
                red.factors().iter().any(|f| matches!(
                    &f.kind,
                    FactorKind::GaussianMarginal(s) if s.hoisted
                )),
                "expected hoisted GaussianMarginal"
            );
            let theta: Vec<f64> = (0..red.dim()).map(|_| 0.4 * r.normal_f64()).collect();
            assert_full_parity(
                red,
                &theta,
                1e-11,
                true,
                &format!("Hoisted LG Marginal offset={use_offset}"),
            );
        }
    }

    // 2. MemberForm::Mvn — Diagonal, DenseScaled, and SemiDefiniteScaled (rank-deficient RW1)
    //    with variable scale, variable mean, AND variable linear coefficient on w!
    for kind in ["diagonal", "dense", "semidefinite"] {
        let d = 6;
        let mut g = FactorGraph::new();
        let w = g.add_block("w", VarType::Continuous, &[d], false).unwrap();
        let mu = g.add_block("mu", VarType::Continuous, &[d], false).unwrap();
        let coef = g
            .add_block("coef", VarType::Continuous, &[], false)
            .unwrap();
        for i in 0..d {
            g.add_factor(
                format!("mu_p[{i}]"),
                FactorKind::StudentT,
                &[g.var(mu, i), Expr::c(5.0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
            g.add_factor(
                format!("obs[{i}]"),
                FactorKind::Normal,
                &[Expr::c(0.3 * i as f64 - 0.5), g.var(w, i), Expr::c(0.8)],
            )
            .unwrap();
        }
        g.add_factor(
            "coef_p",
            FactorKind::StudentT,
            &[g.var(coef, 0), Expr::c(5.0), Expr::c(1.0), Expr::c(0.5)],
        )
        .unwrap();
        // Use affine `coef * w[i]` (and a cross term on i=1) so non-constant C terms are tested too!
        let mut args: Vec<Expr> = (0..d)
            .map(|i| {
                let base = g.var(coef, 0).exp() * g.var(w, i);
                if i == 1 {
                    base + Expr::c(0.25) * g.var(w, 0)
                } else {
                    base
                }
            })
            .collect();
        args.extend((0..d).map(|i| g.var(mu, i)));
        let prec = match kind {
            "diagonal" => {
                let q = g.add_block("q", POS, &[d], false).unwrap();
                for i in 0..d {
                    g.add_factor(
                        format!("q_p[{i}]"),
                        FactorKind::Normal,
                        &[g.var(q, i), Expr::c(1.0), Expr::c(1.0)],
                    )
                    .unwrap();
                    args.push(g.var(q, i));
                }
                PrecisionKind::Diagonal
            }
            "dense" => {
                let s = g.add_block("s", POS, &[], false).unwrap();
                g.add_factor(
                    "s_p",
                    FactorKind::Normal,
                    &[g.var(s, 0), Expr::c(1.0), Expr::c(1.0)],
                )
                .unwrap();
                args.push(g.var(s, 0));
                let (q0, log_det_q0) = spd_tridiag(d);
                PrecisionKind::DenseScaled { q0, log_det_q0 }
            }
            "semidefinite" => {
                let s = g.add_block("s", POS, &[], false).unwrap();
                g.add_factor(
                    "s_p",
                    FactorKind::Normal,
                    &[g.var(s, 0), Expr::c(1.0), Expr::c(1.0)],
                )
                .unwrap();
                args.push(g.var(s, 0));
                let (q0, rank, log_pdet_q0) = rw1_semidefinite(d);
                PrecisionKind::SemiDefiniteScaled {
                    q0,
                    rank,
                    log_pdet_q0,
                }
            }
            _ => unreachable!(),
        };
        g.add_factor(
            "mvn_prior",
            FactorKind::MultiNormalPrec(Box::new(MvnPrecSpec { d, prec })),
            &args,
        )
        .unwrap();
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        assert!(
            red.factors()
                .iter()
                .any(|f| matches!(&f.kind, FactorKind::GaussianMarginal(_))),
            "MVN {kind}: expected GaussianMarginal"
        );
        let theta: Vec<f64> = (0..red.dim()).map(|_| 0.3 * r.normal_f64()).collect();
        assert_full_parity(red, &theta, 1e-11, true, &format!("MVN Marginal {kind}"));
    }
}

/// Reference exact `K - K C^{-1} K` computed via direct `C^{-1}` and matrix multiplications.
#[allow(clippy::too_many_arguments)]
fn reference_gp_conditional(
    xs: &[f64],
    d: usize,
    y: &[f64],
    mean: Option<&[f64]>,
    kernel: GpKernel,
    alpha: f64,
    ell: f64,
    sigma: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n = y.len();
    let dist = |i: usize, j: usize| -> f64 {
        let mut s2 = 0.0;
        for k in 0..d {
            let diff = xs[i * d + k] - xs[j * d + k];
            s2 += diff * diff;
        }
        s2.sqrt()
    };
    let mut k_mat = vec![0.0; n * n];
    let mut c_mat = vec![0.0; n * n];
    for i in 0..n {
        k_mat[i * n + i] = alpha * alpha;
        c_mat[i * n + i] = alpha * alpha + sigma * sigma;
        for j in 0..i {
            let k = kernel.eval_f64(dist(i, j), alpha, ell);
            k_mat[i * n + j] = k;
            k_mat[j * n + i] = k;
            c_mat[i * n + j] = k;
            c_mat[j * n + i] = k;
        }
    }
    numenomics_ir::linalg::cholesky_f64(&mut c_mat, n).unwrap();
    let mut beta: Vec<f64> = (0..n).map(|i| y[i] - mean.map_or(0.0, |m| m[i])).collect();
    numenomics_ir::linalg::solve_lower(&c_mat, n, &mut beta);
    numenomics_ir::linalg::solve_upper_t(&c_mat, n, &mut beta);
    let mut c_inv = vec![0.0; n * n];
    numenomics_ir::linalg::chol_inverse_sym(&c_mat, n, &mut c_inv);
    let mut cond_mean = vec![0.0; n];
    for i in 0..n {
        let mut s = mean.map_or(0.0, |m| m[i]);
        for j in 0..n {
            s += k_mat[i * n + j] * beta[j];
        }
        cond_mean[i] = s;
    }
    let mut c_inv_k = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for m in 0..n {
                s += c_inv[i * n + m] * k_mat[m * n + j];
            }
            c_inv_k[i * n + j] = s;
        }
    }
    let mut cond_cov = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for m in 0..n {
                s += k_mat[i * n + m] * c_inv_k[m * n + j];
            }
            cond_cov[i * n + j] = k_mat[i * n + j] - s;
        }
    }
    (cond_mean, cond_cov)
}

#[test]
fn gp_marginal_conditional_and_grad_severe_regimes() {
    let mut r = rng(301);

    // 1. High-noise cancellation regime (sigma = 100 * alpha), moderate, and near-noiseless
    //    (sigma = 1e-4 * alpha), across all three kernels and with non-zero prior mean.
    for kernel in [
        GpKernel::SquaredExponential,
        GpKernel::Matern12,
        GpKernel::Matern32,
    ] {
        let n = 24;
        let d = 2;
        let xs: Vec<f64> = (0..n * d).map(|_| r.normal_f64()).collect();
        let y: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();
        let prior_mean: Vec<f64> = (0..n).map(|_| 0.5 * r.normal_f64()).collect();
        let model = GpMarginalModel::new(xs.clone(), d, y.clone(), kernel).unwrap();

        for (alpha, ell, sigma, label) in [
            (1.2, 0.9, 0.4, "moderate"),
            (1.0, 0.8, 100.0, "high-noise 100x"),
            (1.0, 0.8, 1e-4, "near-noiseless 1e-4x"),
            (1.0, 0.8, 4.0, "boundary 4x"),
            (1.0, 0.8, 4.01, "just-above 4x"),
        ] {
            for use_mean in [false, true] {
                let m = use_mean.then_some(prior_mean.as_slice());
                let (got_mean, got_cov) = model.conditional(m, alpha, ell, sigma).unwrap();
                let (ref_mean, ref_cov) =
                    reference_gp_conditional(&xs, d, &y, m, kernel, alpha, ell, sigma);
                // In near-noiseless `sigma = 1e-4 * alpha`, `cond(C) ~ 1e8`, so naive `K * beta`
                // incurs `O(cond(C) * eps) ~ 1e-11` solve residual whereas `y - sigma^2 beta`
                // avoids `K * beta` cancellation; require `1e-12` everywhere else.
                let tol = if label == "near-noiseless 1e-4x" {
                    1e-10
                } else {
                    1e-12
                };
                for i in 0..n {
                    let scale = ref_mean[i].abs().max(1.0);
                    assert!(
                        (got_mean[i] - ref_mean[i]).abs() < tol * scale,
                        "{kernel:?} {label} mean[{i}]: {} vs {}",
                        got_mean[i],
                        ref_mean[i]
                    );
                }
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(
                            got_cov[i * n + j].to_bits(),
                            got_cov[j * n + i].to_bits(),
                            "{kernel:?} {label} symmetry ({i},{j})"
                        );
                        let scale = ref_cov[i * n + j].abs().max(alpha * alpha);
                        assert!(
                            (got_cov[i * n + j] - ref_cov[i * n + j]).abs() < tol * scale,
                            "{kernel:?} {label} cov[{i},{j}]: {} vs {}",
                            got_cov[i * n + j],
                            ref_cov[i * n + j]
                        );
                    }
                }
                // Verify PSD in high-noise cancellation regime (and all regimes with distinct xs).
                if label == "high-noise 100x" {
                    #[cfg(feature = "faer")]
                    {
                        let mat = faer::MatRef::from_row_major_slice(&got_cov, n, n);
                        let evd = mat.self_adjoint_eigen(faer::Side::Lower).unwrap();
                        for i in 0..n {
                            let ev = evd.S().column_vector()[i];
                            assert!(
                                ev >= -1e-13 * alpha * alpha,
                                "{kernel:?} {label} non-PSD eigenvalue {ev:e}"
                            );
                        }
                    }
                }
            }
            // Also verify marginal_log_density_grad against central FD for all kernels
            // (at `sigma = 1e-4 * alpha`, `|d^3 log_z| ~ 1e10`, so FD step `h = 1e-6` has ~1e-5..1e-4 truncation).
            let g = model
                .marginal_log_density_grad(Some(&prior_mean), alpha, ell, sigma)
                .unwrap();
            let lz = model
                .marginal_log_density(Some(&prior_mean), alpha, ell, sigma)
                .unwrap();
            assert!((g.log_z - lz).abs() < 1e-12 * lz.abs().max(1.0));
            let h = if label == "near-noiseless 1e-4x" {
                1e-7
            } else {
                1e-6
            };
            let fd_tol = if label == "near-noiseless 1e-4x" {
                1e-4
            } else {
                1e-5
            };
            let da_fd = (model
                .marginal_log_density(Some(&prior_mean), alpha + h, ell, sigma)
                .unwrap()
                - model
                    .marginal_log_density(Some(&prior_mean), alpha - h, ell, sigma)
                    .unwrap())
                / (2.0 * h);
            let dl_fd = (model
                .marginal_log_density(Some(&prior_mean), alpha, ell + h, sigma)
                .unwrap()
                - model
                    .marginal_log_density(Some(&prior_mean), alpha, ell - h, sigma)
                    .unwrap())
                / (2.0 * h);
            let ds_fd = (model
                .marginal_log_density(Some(&prior_mean), alpha, ell, sigma + h)
                .unwrap()
                - model
                    .marginal_log_density(Some(&prior_mean), alpha, ell, sigma - h)
                    .unwrap())
                / (2.0 * h);
            assert!(
                (g.d_alpha - da_fd).abs() < fd_tol * da_fd.abs().max(1.0),
                "{kernel:?} {label} d_alpha: {} vs {da_fd}",
                g.d_alpha
            );
            assert!(
                (g.d_ell - dl_fd).abs() < fd_tol * dl_fd.abs().max(1.0),
                "{kernel:?} {label} d_ell: {} vs {dl_fd}",
                g.d_ell
            );
            assert!(
                (g.d_sigma - ds_fd).abs() < fd_tol * ds_fd.abs().max(1.0),
                "{kernel:?} {label} d_sigma: {} vs {ds_fd}",
                g.d_sigma
            );
        }
    }

    // 2. Duplicate inputs x_i == x_j (rank-deficient K) across both branches (sigma <= 4*alpha and sigma = 100*alpha).
    {
        let xs = vec![0.0, 0.0, 1.0, 1.0, 2.5];
        let y = vec![0.4, -0.2, 1.1, 0.9, -0.7];
        let model =
            GpMarginalModel::new(xs.clone(), 1, y.clone(), GpKernel::SquaredExponential).unwrap();
        for sigma in [0.3, 100.0, 1e-4] {
            let (m_got, c_got) = model.conditional(None, 1.0, 0.8, sigma).unwrap();
            if sigma >= 1e-3 {
                let (m_ref, c_ref) = reference_gp_conditional(
                    &xs,
                    1,
                    &y,
                    None,
                    GpKernel::SquaredExponential,
                    1.0,
                    0.8,
                    sigma,
                );
                for i in 0..5 {
                    assert!(
                        (m_got[i] - m_ref[i]).abs() < 1e-12 * m_ref[i].abs().max(1.0),
                        "dup sigma={sigma} mean[{i}]: {} vs {}",
                        m_got[i],
                        m_ref[i]
                    );
                    for j in 0..5 {
                        assert!(
                            (c_got[i * 5 + j] - c_ref[i * 5 + j]).abs() < 1e-12,
                            "dup sigma={sigma} cov[{i},{j}]: {} vs {}",
                            c_got[i * 5 + j],
                            c_ref[i * 5 + j]
                        );
                    }
                }
            } else {
                // At `sigma = 1e-4` with duplicate inputs, naive `K - K C^{-1} K` suffers
                // catastrophic O(cond(C) * eps) cancellation (~4x wrong on cov[2,2]), whereas
                // `sigma^2 I - sigma^4 C^{-1}` recovers exact `sigma^2 / 2 = 5e-9` for pairs
                // and satisfies the exact linear identity `(K + sigma^2 I) Sigma = sigma^2 K`!
                let s2 = sigma * sigma;
                assert!(
                    (m_got[0] - 0.1).abs() < 1e-7,
                    "dup sigma={sigma} mean[0]={} should be ~0.1",
                    m_got[0]
                );
                assert!(
                    (m_got[2] - 1.0).abs() < 1e-7,
                    "dup sigma={sigma} mean[2]={} should be ~1.0",
                    m_got[2]
                );
                assert!(
                    (c_got[0] - 0.5 * s2).abs() < 1e-6 * s2,
                    "dup sigma={sigma} var[0]={} should be ~{:.3e}",
                    c_got[0],
                    0.5 * s2
                );
                assert!(
                    (c_got[2 * 5 + 2] - 0.5 * s2).abs() < 1e-6 * s2,
                    "dup sigma={sigma} var[2]={} should be ~{:.3e}",
                    c_got[2 * 5 + 2],
                    0.5 * s2
                );
                // Check exact residual `C * c_got == sigma^2 * K` to < 1e-12 relative.
                let mut k_mat = [0.0; 25];
                for i in 0..5 {
                    for j in 0..5 {
                        let d = (xs[i] - xs[j]).abs();
                        k_mat[i * 5 + j] = GpKernel::SquaredExponential.eval_f64(d, 1.0, 0.8);
                    }
                }
                for i in 0..5 {
                    for j in 0..5 {
                        let mut lhs = 0.0;
                        for m in 0..5 {
                            let c_im = k_mat[i * 5 + m] + if i == m { s2 } else { 0.0 };
                            lhs += c_im * c_got[m * 5 + j];
                        }
                        let rhs = s2 * k_mat[i * 5 + j];
                        assert!(
                            (lhs - rhs).abs() < 1e-12 * s2,
                            "dup sigma={sigma} residual ({i},{j}): {lhs:e} vs {rhs:e}"
                        );
                    }
                }
            }
            // Duplicate points have identical conditional mean and identical variance/covariance.
            let dup_tol = if sigma < 1e-3 { 1e-9 } else { 1e-12 };
            assert!(
                (m_got[0] - m_got[1]).abs() < dup_tol,
                "dup sigma={sigma}: m[0]={} vs m[1]={}",
                m_got[0],
                m_got[1]
            );
            assert!(
                (c_got[0] - c_got[1]).abs() < dup_tol,
                "dup sigma={sigma}: c[0,0]={} vs c[0,1]={}",
                c_got[0],
                c_got[1]
            );
        }
    }

    // 3. N = 1 edge case across regimes.
    {
        let model =
            GpMarginalModel::new(vec![0.5], 1, vec![2.0], GpKernel::SquaredExponential).unwrap();
        for (alpha, sigma) in [(1.5, 0.5), (1.0, 100.0), (1.0, 1e-4)] {
            let (m, c) = model.conditional(None, alpha, 1.0, sigma).unwrap();
            let a2 = alpha * alpha;
            let s2 = sigma * sigma;
            let want_m = 2.0 * a2 / (a2 + s2);
            let want_c = a2 * s2 / (a2 + s2);
            assert!((m[0] - want_m).abs() < 1e-12 * want_m.abs().max(1.0));
            assert!((c[0] - want_c).abs() < 1e-12 * want_c.abs().max(1.0));
        }
    }

    // 4. Serde roundtrip (ensuring cached `dist_sq` works after deserialization).
    {
        let model = GpMarginalModel::new(
            vec![0.0, 1.0, 2.5, 4.0],
            1,
            vec![0.1, -0.5, 0.8, 0.2],
            GpKernel::Matern32,
        )
        .unwrap();
        let json = serde_json::to_string(&model).unwrap();
        let restored: GpMarginalModel = serde_json::from_str(&json).unwrap();
        let (m1, c1) = model.conditional(None, 1.1, 0.7, 0.3).unwrap();
        let (m2, c2) = restored.conditional(None, 1.1, 0.7, 0.3).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(c1, c2);
        let g1 = model
            .marginal_log_density_grad(None, 1.1, 0.7, 0.3)
            .unwrap();
        let g2 = restored
            .marginal_log_density_grad(None, 1.1, 0.7, 0.3)
            .unwrap();
        assert_eq!(g1, g2);
    }
}

/// Release microbenchmark suite for 10WH Win #4.
/// Run with:
/// `cargo test --release -p numenomics-ir --test integration ir_adjoints_gp_parity::bench_ir_adjoints_and_gp -- --ignored --nocapture`
#[test]
#[ignore = "microbenchmark"]
fn bench_ir_adjoints_and_gp() {
    use std::hint::black_box;
    use std::time::Instant;

    fn time_us<F: FnMut()>(mut f: F, min_ms: f64) -> f64 {
        // Warmup
        f();
        let mut iters = 1_usize;
        loop {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if ms >= min_ms || iters >= 100_000 {
                return (ms * 1e3) / iters as f64;
            }
            iters = (iters * 2).min(100_000);
        }
    }

    let mut r = rng(777);
    println!("\n=== 10WH Win #4: numenomics-ir Benchmark ===");

    // 1. MultiNormalPrec (D=200)
    {
        let g = build_mvn_prec(200, "dense");
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "MultiNormalPrec (D=200): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 2. MultinomialLogit (K=300)
    {
        let k = 300;
        let counts: Vec<u64> = (0..k).map(|i| (i as u64 % 7) + 1).collect();
        let mut g = FactorGraph::new();
        let eta = g
            .add_block("eta", VarType::Continuous, &[k], false)
            .unwrap();
        let args: Vec<Expr> = (0..k).map(|i| g.var(eta, i)).collect();
        g.add_factor("ml", FactorKind::MultinomialLogit { counts }, &args)
            .unwrap();
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "MultinomialLogit (K=300): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 3. CategoricalLogit (K=200)
    {
        let k = 200;
        let mut g = FactorGraph::new();
        let eta = g
            .add_block("eta", VarType::Continuous, &[k], false)
            .unwrap();
        let args: Vec<Expr> = (0..k).map(|i| g.var(eta, i)).collect();
        g.add_factor(
            "cl",
            FactorKind::CategoricalLogit { k: 73, n_cat: k },
            &args,
        )
        .unwrap();
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.5 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "CategoricalLogit (K=200): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 4. OrderedLogistic (K=50)
    {
        let n_cat = 50;
        let mut g = FactorGraph::new();
        let eta = g.add_block("eta", VarType::Continuous, &[], false).unwrap();
        let cuts = g
            .add_block(
                "c",
                VarType::Constrained(SupportConstraint::Ordered),
                &[n_cat - 1],
                false,
            )
            .unwrap();
        let mut args = vec![g.var(eta, 0)];
        for j in 0..(n_cat - 1) {
            args.push(g.var(cuts, j));
        }
        g.add_factor("ol", FactorKind::OrderedLogistic { k: 25, n_cat }, &args)
            .unwrap();
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "OrderedLogistic (K=50): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 5. LinearGaussian hoisted (P=200, N=2000) & unhoisted (P=100, N=2000)
    {
        let g = build_linear_gaussian(
            2000,
            200,
            OffsetKind::Scalar,
            NoiseKind::SharedSigma,
            true,
            778,
        );
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "LinearGaussian hoisted (P=200, N=2000): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }
    {
        let g = build_linear_gaussian(
            2000,
            100,
            OffsetKind::Scalar,
            NoiseKind::SharedSigma,
            false,
            779,
        );
        let theta: Vec<f64> = (0..g.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; g.dim()];
        let v_us = time_us(
            || {
                black_box(g.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(g.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "LinearGaussian unhoisted (P=100, N=2000): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 6. Hoisted LG Marginal (keep=60/150/300, elim=40, N=2000)
    for n_keep in [60, 150, 300] {
        let (n, n_elim) = (2000, 40);
        let p = n_keep + n_elim;
        let design: Vec<f64> = (0..n * p).map(|_| 0.2 * r.normal_f64()).collect();
        let y: Vec<f64> = (0..n).map(|_| r.normal_f64()).collect();
        let mut g = FactorGraph::new();
        let bk = g
            .add_block("bk", VarType::Continuous, &[n_keep], false)
            .unwrap();
        let we = g
            .add_block("we", VarType::Continuous, &[n_elim], false)
            .unwrap();
        let sigma = g.add_block("sigma", POS, &[], false).unwrap();
        for j in 0..n_keep {
            g.add_factor(
                format!("bk[{j}]"),
                FactorKind::StudentT,
                &[g.var(bk, j), Expr::c(4.0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
        }
        for k in 0..n_elim {
            g.add_factor(format!("we[{k}]"), FactorKind::StdNormal, &[g.var(we, k)])
                .unwrap();
        }
        g.add_factor(
            "sp",
            FactorKind::Normal,
            &[g.var(sigma, 0), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        let mut args: Vec<Expr> = (0..n_keep).map(|j| g.var(bk, j)).collect();
        args.extend((0..n_elim).map(|k| g.var(we, k)));
        args.push(g.var(sigma, 0));
        let spec = LinearGaussianSpec {
            y,
            design,
            n,
            p,
            offset: OffsetKind::None,
            noise: NoiseKind::SharedSigma,
            hoisted: None,
        };
        g.add_factor("y", FactorKind::LinearGaussian(Box::new(spec)), &args)
            .unwrap();
        let plan = compile(
            &g,
            &PlannerConfig {
                hoist_sufficient_statistics: true,
                ..PlannerConfig::default()
            },
        )
        .unwrap();
        let red = plan.reduced();
        let theta: Vec<f64> = (0..red.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; red.dim()];
        let v_us = time_us(
            || {
                black_box(red.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(red.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "Hoisted LG Marginal (keep={n_keep}, elim={n_elim}, N={n}): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 7. MVN Marginal (dim=150)
    {
        let d = 150;
        let mut g = FactorGraph::new();
        let w = g.add_block("w", VarType::Continuous, &[d], false).unwrap();
        let mu = g.add_block("mu", VarType::Continuous, &[d], false).unwrap();
        let s = g.add_block("s", POS, &[], false).unwrap();
        for i in 0..d {
            g.add_factor(
                format!("mup[{i}]"),
                FactorKind::StudentT,
                &[g.var(mu, i), Expr::c(4.0), Expr::c(0.0), Expr::c(1.0)],
            )
            .unwrap();
            g.add_factor(
                format!("obs[{i}]"),
                FactorKind::Normal,
                &[Expr::c(0.1 * (i as f64).sin()), g.var(w, i), Expr::c(0.7)],
            )
            .unwrap();
        }
        g.add_factor(
            "sp",
            FactorKind::Normal,
            &[g.var(s, 0), Expr::c(1.0), Expr::c(1.0)],
        )
        .unwrap();
        let (q0, log_det_q0) = spd_tridiag(d);
        let mut args: Vec<Expr> = (0..d).map(|i| g.var(w, i)).collect();
        args.extend((0..d).map(|i| g.var(mu, i)));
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
        let plan = compile(&g, &PlannerConfig::default()).unwrap();
        let red = plan.reduced();
        let theta: Vec<f64> = (0..red.dim()).map(|_| 0.2 * r.normal_f64()).collect();
        let mut grad = vec![0.0; red.dim()];
        let v_us = time_us(
            || {
                black_box(red.eval_log_density(&theta).unwrap());
            },
            80.0,
        );
        let g_us = time_us(
            || {
                black_box(red.eval_log_density_grad(&theta, &mut grad).unwrap());
            },
            150.0,
        );
        println!(
            "MVN Marginal (dim=150): val={v_us:.1} us, grad={g_us:.1} us, grad/val={:.1}x",
            g_us / v_us
        );
    }

    // 8. GpMarginalModel::conditional & marginal_log_density_grad (N=100, 200, 400)
    for n in [100_usize, 200, 400] {
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / n as f64).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| (3.0 * i as f64 / n as f64).sin() + 0.1 * r.normal_f64())
            .collect();
        let model = GpMarginalModel::new(xs, 1, y, GpKernel::SquaredExponential).unwrap();
        let c_us = time_us(
            || {
                black_box(model.conditional(None, 1.2, 0.3, 0.25).unwrap());
            },
            150.0,
        );
        let c_hi_us = time_us(
            || {
                black_box(model.conditional(None, 1.0, 0.3, 100.0).unwrap());
            },
            150.0,
        );
        let mg_us = time_us(
            || {
                black_box(
                    model
                        .marginal_log_density_grad(None, 1.2, 0.3, 0.25)
                        .unwrap(),
                );
            },
            150.0,
        );
        println!(
            "GpMarginal SE (N={n}): conditional(mod)={c_us:.1} us, conditional(100x)={c_hi_us:.1} us, marginal_grad={mg_us:.1} us"
        );
    }
}
