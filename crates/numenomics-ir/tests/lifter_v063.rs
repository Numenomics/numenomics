//! Regression tests for three `stan_mir` lifter behaviours: composed leading affine peels,
//! summand-wise lowering of scalar `target +=`, and bounded unrolling of recurrences.
//!
//! Fixtures are `stanc --debug-mir` output (stanc 2.40.0) of the `.stan` files beside them.
//! Every expected value is computed here from the model's definition.

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_precision_loss
)]

mod common;

use std::f64::consts::PI;
use std::time::{Duration, Instant};

use common::{assert_rel, ln_normal};
use numenomics_ir::graph::FactorKind;
use numenomics_ir::model_graph::ModelGraph;
use numenomics_ir::stan_mir::{AffinePeel, LiftLevel};

macro_rules! mir {
    ($name:literal) => {
        include_str!(concat!("fixtures/lifter_v063/", $name, ".mir"))
    };
}

fn lift(mir: &str, data: &str) -> ModelGraph {
    ModelGraph::from_stan_mir(mir, None, data).unwrap()
}

fn is_opaque(k: &FactorKind) -> bool {
    matches!(k, FactorKind::OpaqueLeaf(_))
}

/// Sorted scope of every opaque leaf.
fn opaque_scopes(mg: &ModelGraph) -> Vec<Vec<usize>> {
    mg.graph
        .factors()
        .iter()
        .filter(|f| is_opaque(&f.kind))
        .map(|f| {
            let mut s = f.scope.clone();
            s.sort_unstable();
            s
        })
        .collect()
}

/// Log density of every factor that has evaluation semantics (all but opaque leaves).
fn white_lp(mg: &ModelGraph, theta: &[f64]) -> f64 {
    let ids: Vec<usize> = (0..mg.graph.factors().len())
        .filter(|&i| !is_opaque(&mg.graph.factors()[i].kind))
        .collect();
    mg.graph.eval_factor_subset(theta, &[], &ids).unwrap()
}

fn has_white_factor_on(mg: &ModelGraph, scope: &[usize]) -> bool {
    mg.graph
        .factors()
        .iter()
        .any(|f| !is_opaque(&f.kind) && f.scope == scope)
}

// ------------------------------------------------------------------------ dense helpers

type Mat = [[f64; 4]; 4];
type Vector = [f64; 4];

const A: Mat = [
    [2.0, 0.5, 0.0, -0.3],
    [0.2, 1.5, 0.4, 0.0],
    [0.0, -0.6, 1.2, 0.3],
    [0.7, 0.0, 0.1, 0.9],
];
/// Neither symmetric nor orthogonal.
const Q: Mat = [
    [1.0, 2.0, 0.0, 0.5],
    [0.0, 1.0, -1.0, 0.0],
    [0.3, 0.0, 2.0, 1.0],
    [-0.4, 0.0, 0.0, 1.5],
];
const Q_SINGULAR: Mat = [
    [1.0, 2.0, 0.0, 0.5],
    [2.0, 4.0, 0.0, 1.0],
    [0.3, 0.0, 2.0, 1.0],
    [-0.4, 0.0, 0.0, 1.5],
];
const B: Vector = [0.1, -0.2, 0.3, -0.4];
const C: Vector = [-0.7, 0.25, 0.0, 1.1];
/// Evaluation points.
const POINTS: [Vector; 3] = [
    [0.0, 0.0, 0.0, 0.0],
    [0.3, -1.1, 0.7, 0.2],
    [-0.8, 0.4, 1.3, -0.5],
];

fn mm(a: &Mat, b: &Mat) -> Mat {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

fn mv(a: &Mat, x: &Vector) -> Vector {
    std::array::from_fn(|i| (0..4).map(|k| a[i][k] * x[k]).sum())
}

fn add(a: &Vector, b: &Vector) -> Vector {
    std::array::from_fn(|i| a[i] + b[i])
}

fn tr(a: &Mat) -> Mat {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

/// `ln |det a|` by partially pivoted elimination.
fn ln_abs_det(a: &Mat) -> f64 {
    let mut m = *a;
    let mut out = 0.0;
    for c in 0..4 {
        let p = (c..4)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap();
        m.swap(c, p);
        out += m[c][c].abs().ln();
        for r in c + 1..4 {
            let f = m[r][c] / m[c][c];
            for k in c..4 {
                m[r][k] -= f * m[c][k];
            }
        }
    }
    out
}

fn peel_data(q: &Mat) -> String {
    format!(r#"{{"d": 4, "A": {A:?}, "Q": {q:?}, "b": {B:?}, "c": {C:?}}}"#)
}

fn assert_peel(peel: &AffinePeel, var: &str, a: &Mat, shift: &Vector, ln_det: f64) {
    assert_eq!(peel.peeled_var, var);
    assert_eq!(peel.dim, 4);
    for i in 0..4 {
        assert_rel(peel.shift_b[i], shift[i], 1e-12, "shift");
        for j in 0..4 {
            assert_rel(peel.matrix_a[i * 4 + j], a[i][j], 1e-12, "matrix_a");
            let prod: f64 = (0..4)
                .map(|k| peel.matrix_a[i * 4 + k] * peel.matrix_a_inv[k * 4 + j])
                .sum();
            let want = if i == j { 1.0 } else { 0.0 };
            assert!((prod - want).abs() < 1e-10, "A A^-1 ({i},{j}) = {prod}");
        }
    }
    assert_rel(peel.log_abs_det_a, ln_det, 1e-12, "ln|det|");
}

/// `normal(x1 | 0, 3) + normal(x[2:] | 0, exp(x1 / 2)) + 1.5`.
fn funnel_lp(x: &Vector) -> f64 {
    let s = (0.5 * x[0]).exp();
    ln_normal(x[0], 0.0, 3.0) + (1..4).map(|i| ln_normal(x[i], 0.0, s)).sum::<f64>() + 1.5
}

fn assert_funnel_edges(mg: &ModelGraph) {
    let children: Vec<usize> = mg.funnel_edges.iter().map(|e| e.child).collect();
    assert_eq!(children, vec![1, 2, 3]);
    for e in &mg.funnel_edges {
        assert_eq!(e.parents, vec![0]);
        assert!(e.requires_affine_peel);
    }
}

// ------------------------------------------------------------------ 1. composed peels

#[test]
fn two_maps_compose_into_one_peel() {
    let mg = lift(mir!("peel_two"), &peel_data(&Q));
    assert_eq!(mg.lift_level, LiftLevel::L2);
    let m = mm(&tr(&Q), &A);
    let s = add(&mv(&tr(&Q), &B), &C);
    let peel = mg.affine_peel.as_ref().expect("peel");
    assert_peel(peel, "w", &m, &s, ln_abs_det(&Q) + ln_abs_det(&A));
    assert!(mg.requires_affine_peel);
    assert_funnel_edges(&mg);
    // The graph lives in `w` coordinates.
    for w in &POINTS {
        assert_rel(
            mg.graph.eval_log_density(w).unwrap(),
            funnel_lp(w),
            1e-12,
            "lp(w)",
        );
    }
    // And, pulled back through the peel, reproduces the model as a function of `z`.
    for z in &POINTS {
        let w = add(&mv(&tr(&Q), &add(&mv(&A, z), &B)), &C);
        let pulled: Vector = std::array::from_fn(|i| {
            peel.shift_b[i] + (0..4).map(|k| peel.matrix_a[i * 4 + k] * z[k]).sum::<f64>()
        });
        assert_rel(
            mg.graph.eval_log_density(&pulled).unwrap(),
            funnel_lp(&w),
            1e-12,
            "lp(z)",
        );
    }
}

#[test]
fn chain_of_three_maps_composes() {
    let mg = lift(mir!("peel_three"), &peel_data(&Q));
    let two = mm(&tr(&Q), &A);
    let s2 = add(&mv(&tr(&Q), &B), &C);
    let m = mm(&A, &two);
    let s = add(&mv(&A, &s2), &C);
    let ln_det = 2.0 * ln_abs_det(&A) + ln_abs_det(&Q);
    assert_peel(mg.affine_peel.as_ref().expect("peel"), "v", &m, &s, ln_det);
    assert_funnel_edges(&mg);
    for v in &POINTS {
        assert_rel(
            mg.graph.eval_log_density(v).unwrap(),
            funnel_lp(v),
            1e-12,
            "lp(v)",
        );
    }
}

#[test]
fn same_name_reassignment_composes() {
    let mg = lift(mir!("peel_reassign"), &peel_data(&Q));
    let m = mm(&Q, &A);
    let s = add(&mv(&Q, &B), &C);
    let ln_det = ln_abs_det(&Q) + ln_abs_det(&A);
    assert_peel(mg.affine_peel.as_ref().expect("peel"), "u", &m, &s, ln_det);
    assert_funnel_edges(&mg);
    for u in &POINTS {
        assert_rel(
            mg.graph.eval_log_density(u).unwrap(),
            funnel_lp(u),
            1e-12,
            "lp(u)",
        );
    }
}

#[test]
fn chain_of_three_same_name_maps_composes() {
    let mg = lift(mir!("peel_reassign_three"), &peel_data(&Q));
    let m = mm(&A, &mm(&Q, &A));
    let s = add(&mv(&A, &add(&mv(&Q, &B), &C)), &C);
    let ln_det = 2.0 * ln_abs_det(&A) + ln_abs_det(&Q);
    assert_peel(mg.affine_peel.as_ref().expect("peel"), "u", &m, &s, ln_det);
    assert_funnel_edges(&mg);
    for u in &POINTS {
        assert_rel(
            mg.graph.eval_log_density(u).unwrap(),
            funnel_lp(u),
            1e-12,
            "lp(u)",
        );
    }
}

/// Only `u = A z + b` may be peeled; `extra(u)` is what the model adds to `funnel_lp(w)`.
fn assert_first_peel_only(mir: &str, q: &Mat, extra: impl Fn(&Vector) -> f64) {
    let mg = lift(mir, &peel_data(q));
    assert_eq!(mg.lift_level, LiftLevel::L2);
    let peel = mg.affine_peel.as_ref().expect("first peel");
    assert_peel(peel, "u", &A, &B, ln_abs_det(&A));
    for u in &POINTS {
        let w = add(&mv(&tr(q), u), &C);
        assert_rel(
            mg.graph.eval_log_density(u).unwrap(),
            funnel_lp(&w) + extra(u),
            1e-12,
            "lp(u)",
        );
    }
}

#[test]
fn intermediate_read_again_blocks_composition() {
    assert_first_peel_only(mir!("peel_reread"), &Q, |u| {
        u.iter().map(|&x| ln_normal(x, 0.0, 2.0)).sum()
    });
}

#[test]
fn singular_second_map_blocks_composition() {
    assert_first_peel_only(mir!("peel_two"), &Q_SINGULAR, |_| 0.0);
}

#[test]
fn factor_between_maps_blocks_composition() {
    assert_first_peel_only(mir!("peel_between"), &Q, |u| ln_normal(u[0], 0.0, 2.0));
}

#[test]
fn live_derived_variable_blocks_composition() {
    assert_first_peel_only(mir!("peel_derived"), &Q, |u| -(2.0 * u[1]).powi(2));
}

// -------------------------------------------------------------- 2. additive splitting

#[test]
fn opaque_summand_is_isolated_and_siblings_keep_their_signs() {
    // Slots: a, b, c, y[2].
    let lambda = 0.7_f64;
    let mg = lift(
        mir!("split_signs"),
        r#"{"lambda": 0.7, "S": [[1.0, 0.2], [0.2, 2.0]]}"#,
    );
    assert_eq!(mg.lift_level, LiftLevel::L1);
    // `multi_student_t(y | 4, rep_vector(c, 2), S)` reads `c` and `y` only.
    assert_eq!(opaque_scopes(&mg), vec![vec![2, 3, 4]]);
    for [a, b, c] in [[0.0, 0.0, 0.0], [0.4, -1.3, 0.9], [-1.7, 0.8, -0.2]] {
        // a - l e^b - (T - N(c|a,2)) + (a^2 - (b - c/4)), without T.
        let want = ln_normal(a, 0.0, 1.0) - lambda * f64::exp(b) + ln_normal(c, a, 2.0) + a * a
            - (b - 0.25 * c);
        assert_rel(white_lp(&mg, &[a, b, c, 5.0, -5.0]), want, 1e-12, "signs");
    }
}

#[test]
fn unliftable_user_function_under_minus_signs_is_one_leaf() {
    // Slots: a, b, k. `weird` uses `asin`, which the lifter cannot lower.
    let mg = lift(mir!("split_userfn"), "{}");
    assert_eq!(mg.lift_level, LiftLevel::L1);
    assert_eq!(opaque_scopes(&mg), vec![vec![2]]);
    for [a, b] in [[0.0, 0.0], [1.3, -0.4], [-0.6, 2.1]] {
        // -(a^2 - (W - b^2)) - (-3 a b), without W.
        let want = -a * a - b * b + 3.0 * a * b;
        assert_rel(white_lp(&mg, &[a, b, 0.5]), want, 1e-12, "signs");
    }
}

#[test]
fn stan_mir_atan_lifts_to_l2_with_exact_value_and_gradient() {
    // Same model as `split_userfn`, but using `atan` which now lifts cleanly to `UnOp::Atan`.
    let mir_atan = mir!("split_userfn").replace("(StanLib asin ", "(StanLib atan ");
    let mg = lift(&mir_atan, "{}");
    assert_eq!(mg.lift_level, LiftLevel::L2);
    for [a, b, k] in [[0.0_f64, 0.0, 0.0], [1.3, -0.4, 2.5], [-0.6, 2.1, -3.0]] {
        // -(a^2 - (atan(k) - b^2)) - (-3 a b) = -a^2 - b^2 + atan(k) + 3 a b.
        let want = -a * a - b * b + k.atan() + 3.0 * a * b;
        let mut grad = [0.0; 3];
        let lp = mg
            .graph
            .eval_log_density_grad(&[a, b, k], &mut grad)
            .unwrap();
        assert_rel(lp, want, 1e-12, "atan l2 lp");
        assert_rel(grad[0], -2.0 * a + 3.0 * b, 1e-12, "atan l2 da");
        assert_rel(grad[1], -2.0 * b + 3.0 * a, 1e-12, "atan l2 db");
        assert_rel(grad[2], 1.0 / (1.0 + k * k), 1e-12, "atan l2 dk");
    }
}

#[test]
fn funnel_prior_beside_opaque_likelihood_keeps_its_edges() {
    // Slots: tau, theta[3], y[3].
    let mg = lift(
        mir!("split_funnel"),
        r#"{"S": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}"#,
    );
    assert_eq!(mg.lift_level, LiftLevel::L1);
    assert_eq!(opaque_scopes(&mg), vec![vec![1, 2, 3, 4, 5, 6]]);
    let children: Vec<usize> = mg.funnel_edges.iter().map(|e| e.child).collect();
    assert_eq!(children, vec![1, 2, 3]);
    assert!(mg.funnel_edges.iter().all(|e| e.parents == [0]));
    let x = [0.6, -0.3, 1.2, 0.5, 4.0, 4.0, 4.0];
    let s = f64::exp(0.5 * x[0]);
    let want = ln_normal(x[0], 0.0, 3.0) + (1..4).map(|i| ln_normal(x[i], 0.0, s)).sum::<f64>();
    assert_rel(white_lp(&mg, &x), want, 1e-12, "prior");
}

#[test]
fn vector_operand_with_broadcast_scalar_is_not_split() {
    // target += v - s; target += square(v) + s * q; scalars broadcast over the vector, so
    // each counts three times. Slots: v[3], s, q.
    let mg = lift(mir!("split_vector"), "{}");
    assert_eq!(mg.lift_level, LiftLevel::L2);
    for x in [[1.0, 2.0, 3.0, 0.5, -1.0], [-0.4, 0.9, 0.1, -2.0, 0.3]] {
        let [v0, v1, v2, s, q] = x;
        let want: f64 = [v0, v1, v2].iter().map(|v| (v - s) + (v * v + s * q)).sum();
        assert_rel(mg.graph.eval_log_density(&x).unwrap(), want, 1e-12, "bcast");
    }
}

// ------------------------------------------------------------------------ 3. recurrences

/// Far above the expected lifting time even in a debug build.
const LIFT_BOUND: Duration = Duration::from_secs(30);

fn series(t: usize) -> Vec<f64> {
    (0..t)
        .map(|i| 0.8 * (0.37 * i as f64).sin() + 0.1)
        .collect()
}

fn series_data(t: usize) -> String {
    format!(r#"{{"T": {t}, "y": {:?}}}"#, series(t))
}

fn lift_timed(mir: &str, t: usize) -> ModelGraph {
    let data = series_data(t);
    let start = Instant::now();
    let mg = lift(mir, &data);
    let took = start.elapsed();
    assert!(took < LIFT_BOUND, "lifting took {took:?}");
    mg
}

/// Standard GARCH(1,1) `-inv_logit` parameterized log density.
fn garch_lp(y: &[f64], [la0, la1, lb1]: [f64; 3]) -> f64 {
    let (a0, a1) = (la0.exp(), la1.exp());
    let b1 = 1.0 / (1.0 + (-lb1).exp());
    let mut lp = ln_normal(la0, -1.0, 1.0) + ln_normal(la1, -2.0, 1.0) + ln_normal(lb1, 0.0, 2.0);
    let mut s = 1.0_f64;
    for t in 0..y.len() {
        if t > 0 {
            s = (a0 + a1 * y[t - 1] * y[t - 1] + b1 * s * s).sqrt();
        }
        lp += ln_normal(y[t], 0.0, s);
    }
    lp
}

#[test]
fn long_garch_recurrence_keeps_surrounding_priors() {
    let mg = lift_timed(mir!("garch"), 2000);
    assert_eq!(mg.lift_level, LiftLevel::L1, "not the L0 fallback");
    for c in 0..3 {
        assert!(has_white_factor_on(&mg, &[c]), "prior on slot {c}");
    }
    // Only the likelihood reading `s` is opaque.
    assert_eq!(opaque_scopes(&mg), vec![vec![0, 1, 2]]);
}

#[test]
fn short_garch_recurrence_is_fully_whitebox() {
    let mg = lift(mir!("garch"), &series_data(5));
    assert_eq!(mg.lift_level, LiftLevel::L2);
    for x in [[-1.0, -2.0, 0.0], [0.3, -0.7, 1.4]] {
        let want = garch_lp(&series(5), x);
        assert_rel(mg.graph.eval_log_density(&x).unwrap(), want, 1e-11, "garch");
    }
}

#[test]
fn recurrence_reading_itself_twice_stays_bounded() {
    let mg = lift_timed(mir!("twice"), 2000);
    assert_eq!(mg.lift_level, LiftLevel::L1, "not the L0 fallback");
    assert!(has_white_factor_on(&mg, &[0]), "prior on r");
    assert_eq!(opaque_scopes(&mg), vec![vec![0]]);
}

fn arma_lp(y: &[f64], [mu, phi, theta]: [f64; 3]) -> f64 {
    let mut lp = ln_normal(mu, 0.0, 1.0);
    let (mut nu, mut err) = (mu, y[0] - mu);
    lp += ln_normal(err, 0.0, 1.0);
    for &yt in &y[1..] {
        nu = mu + phi * nu + theta * err;
        err = yt - nu;
        lp += ln_normal(err, 0.0, 1.0);
    }
    lp
}

#[test]
fn long_mutual_recurrence_stays_bounded() {
    let mg = lift_timed(mir!("mutual"), 2000);
    assert_eq!(mg.lift_level, LiftLevel::L1, "not the L0 fallback");
    assert!(has_white_factor_on(&mg, &[0]), "prior on mu");
    assert_eq!(opaque_scopes(&mg), vec![vec![0, 1, 2]]);
}

#[test]
fn short_mutual_recurrence_is_fully_whitebox() {
    let mg = lift(mir!("mutual"), &series_data(5));
    assert_eq!(mg.lift_level, LiftLevel::L2);
    for x in [[0.2, 0.5, -0.3], [-1.0, 0.9, 0.7]] {
        let want = arma_lp(&series(5), x);
        assert_rel(mg.graph.eval_log_density(&x).unwrap(), want, 1e-11, "arma");
    }
}

#[test]
fn pure_accumulator_of_200_terms_stays_whitebox() {
    let t = 200;
    let mg = lift_timed(mir!("accumulate"), t);
    assert_eq!(mg.lift_level, LiftLevel::L2);
    assert_eq!(opaque_scopes(&mg), Vec::<Vec<usize>>::new());
    let y = series(t);
    for [a, b, ls] in [[0.0, 0.0, 0.0], [0.3, -0.8, 0.4]] {
        let want: f64 = (1..=t)
            .map(|i| {
                let r = i as f64 / t as f64;
                let mu = a + b * i as f64 / t as f64 + a * b * r * r;
                let z = (y[i - 1] - mu) / f64::exp(ls);
                -0.5 * z * z - ls - 0.5 * (2.0 * PI).ln()
            })
            .sum();
        let got = mg.graph.eval_log_density(&[a, b, ls]).unwrap();
        assert_rel(got, want, 1e-11, "accumulator");
    }
}
