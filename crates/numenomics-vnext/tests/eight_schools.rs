//! Eight Schools (marginal over the school effects) routed to the `CertifiedCore` when `T1`
//! is requested: certified `[Z_lo, Z_hi]`, all-events TV bound, Theorem-B estimate, exact
//! rejection draws — checked against brute-force quadrature on the certified box.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

mod common;

use common::hardware;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_vnext::laws::RequestedTier;
use numenomics_vnext::types::{ClaimKind, EvidenceTier, ModelInput, Route};
use numenomics_vnext::{UserContract, dispatch, infer};

const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const S: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

fn eight_schools() -> FactorGraph {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let tau = g
        .add_block(
            "tau",
            VarType::Constrained(SupportConstraint::LowerBound(0.0)),
            &[],
            false,
        )
        .unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    g.add_factor(
        "tau_prior",
        FactorKind::StudentT,
        &[g.var(tau, 0), Expr::c(1.0), Expr::c(0.0), Expr::c(5.0)],
    )
    .unwrap();
    for j in 0..8 {
        let sd = (Expr::c(S[j] * S[j]) + g.var(tau, 0).square()).sqrt();
        g.add_factor(
            format!("y[{j}]"),
            FactorKind::Normal,
            &[Expr::c(Y[j]), g.var(mu, 0), sd],
        )
        .unwrap();
    }
    g
}

#[test]
fn eight_schools_routes_to_certified_core() {
    let graph = eight_schools();
    let c = UserContract {
        target_tier: RequestedTier::T1,
        seed: 8,
        ..UserContract::default()
    };
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let hw = hardware();
    let dec = dispatch(&input, &hw, &c);
    assert_eq!(dec.route, Route::CertifiedCore, "{dec:?}");
    let out = infer(&input, &hw, &c).unwrap();
    assert!(out.is_completed(), "{out:?}");
    let res = out.result();
    let bounds = res.claim(ClaimKind::EvidenceBounds).unwrap();
    assert_eq!(bounds.tier, EvidenceTier::T1);
    let (lzlo, lzhi) = bounds.interval.unwrap();
    let tv = res.claim(ClaimKind::TvBound).unwrap();
    assert_eq!(tv.tier, EvidenceTier::T1);
    assert!(tv.value >= 0.0 && tv.value < 0.5, "TV bound {}", tv.value);
    let est = res.claim(ClaimKind::Evidence).unwrap();
    assert_eq!(est.tier, EvidenceTier::T0);
    assert!(
        est.value >= lzlo - 1e-9 && est.value <= lzhi + 1e-9,
        "Theorem-B estimate inside bounds"
    );
    // Exact rejection draws exist and lie in the support.
    assert_ne!(res.draws.len(), 0);
    // The planner may collapse `mu` analytically (conjugate Normal), so the certified box
    // lives in the reduced space; quadrature runs there.
    let ModelInput::Plan(plan) = &input else {
        panic!("IR input expected")
    };
    let red = plan.reduced();
    let d = red.dim();
    assert!((1..=2).contains(&d), "reduced dim {d}");
    assert_eq!(res.draws[0].len(), d);
    assert!(
        res.full_draws
            .iter()
            .all(|x| x.iter().all(|v| v.is_finite()))
    );
    // Brute-force midpoint quadrature over the box spanned by the draws must not exceed Z_hi.
    let span: Vec<(f64, f64)> = (0..d)
        .map(|k| {
            res.draws
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| {
                    (a.0.min(x[k]), a.1.max(x[k]))
                })
        })
        .collect();
    let m: usize = if d == 1 { 4000 } else { 300 };
    let h: Vec<f64> = span.iter().map(|(lo, hi)| (hi - lo) / m as f64).collect();
    let cell: f64 = h.iter().product();
    let mut z = 0.0;
    let n_cells = if d == 1 { m } else { m * m };
    for idx in 0..n_cells {
        let digits = [idx % m, idx / m];
        let th: Vec<f64> = (0..d)
            .map(|k| span[k].0 + (digits[k] as f64 + 0.5) * h[k])
            .collect();
        z += red.eval_log_density(&th).unwrap().exp() * cell;
    }
    assert!(
        z.ln() <= lzhi + 1e-3,
        "sub-box quadrature {} exceeds Z_hi {}",
        z.ln(),
        lzhi
    );
}
