//! Models lifted from their source against Stan itself.
//!
//! `fixtures/stan_density` holds, per model, the program, its MIR (`stanc 2.39 --debug-mir`)
//! and a data set with `BridgeStan`'s log-density (`propto`, with Jacobian) and gradient at a
//! few points. The programs cover what only the density lift lowers: matrix functions,
//! transforms that mix coordinates, long recurrences and differential equations.

#![allow(clippy::many_single_char_names)]

use super::common;
use common::fixture;
use numenomics_ir::{DensityScratch, ModelGraph};
use serde_json::Value;

struct Reference {
    x: Vec<f64>,
    /// Log-density and gradient, unless Stan rejects the point.
    want: Option<(f64, Vec<f64>)>,
}

fn load(name: &str) -> (ModelGraph, Vec<Reference>) {
    let mir = fixture(&format!("stan_density/{name}.mir"));
    let json: Value = serde_json::from_str(&fixture(&format!("stan_density/{name}.json"))).unwrap();
    let numbers = |v: &Value| -> Vec<f64> {
        let v = v.as_array().unwrap();
        v.iter().map(|x| x.as_f64().unwrap()).collect()
    };
    let points = json["points"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| Reference {
            x: numbers(&p["x"]),
            want: p["lp"].as_f64().map(|lp| (lp, numbers(&p["grad"]))),
        });
    let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
    (model, points.collect())
}

/// Compare at every point, up to the one constant that `propto` leaves open. Returns the
/// number of points Stan rejects.
fn assert_matches_stan(name: &str, tol: f64) -> usize {
    let (model, points) = load(name);
    let density = model
        .compile_density()
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut scratch = DensityScratch::default();
    let mut offset = None;
    let mut rejected = 0;
    for (k, p) in points.iter().enumerate() {
        let mut got = vec![f64::NAN; density.dim()];
        let lp = density.log_density_grad(&p.x, &mut got, &mut scratch);
        let Some((want_lp, want)) = &p.want else {
            assert_eq!(lp, f64::NEG_INFINITY, "{name}[{k}]");
            rejected += 1;
            continue;
        };
        let offset = *offset.get_or_insert(want_lp - lp);
        let diff = (lp + offset - want_lp).abs();
        assert!(
            diff <= tol * (1.0 + want_lp.abs()),
            "{name}[{k}]: {} vs {want_lp}",
            lp + offset
        );
        let top = want.iter().fold(1.0_f64, |m, g| m.max(g.abs()));
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() <= tol * top, "{name}[{k}]: d[{i}] {a} vs {b}");
        }
    }
    assert!(points.len() - rejected >= 4, "{name}: too few points");
    rejected
}

#[test]
fn matrix_functions_and_curved_transforms_match_stan() {
    assert_matches_stan("matrices", 1e-10);
}

#[test]
fn recursions_over_time_match_stan() {
    assert_matches_stan("recursions", 1e-11);
}

#[test]
fn an_ode_solution_matches_stan_step_for_step() {
    // The tolerances are far looser than this comparison, so another solver would fail it.
    assert_matches_stan("epidemic", 1e-10);
}

#[test]
fn a_density_the_lift_cannot_express_names_the_reason() {
    let mir =
        fixture("stan_density/matrices.mir").replace("lkj_corr_cholesky", "lkj_corr_choleskY");
    let json: Value = serde_json::from_str(&fixture("stan_density/matrices.json")).unwrap();
    let model = ModelGraph::from_stan_mir(&mir, None, &json["data"].to_string()).unwrap();
    let error = model.compile_density().unwrap_err();
    assert!(error.contains("lkj_corr_choleskY"), "{error}");
}
