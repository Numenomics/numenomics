//! Dispatcher routes for spike-and-slab graphs (sticky BPS: only `DiracAtom` coordinates
//! stick; draws claims need draws and an unexhausted event budget) and for plans with
//! residual discrete coordinates (sampled jointly, never held fixed).

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

mod common;

use std::sync::Arc;

use common::hardware;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, TableSpec};
use numenomics_ir::schema::VarType;
use numenomics_ir::{PlannerConfig, compile};
use numenomics_vnext::num::HALF_LN_2PI;
use numenomics_vnext::types::{ClaimKind, InferenceOutcome, ModelInput, Route};
use numenomics_vnext::{UserContract, dispatch, infer};

/// `mu ~ N(0, 1)`, `1 ~ N(mu, 0.5)`; `beta_j` spike-and-slab with `N(0, 1)` slab,
/// observations `2 ~ N(beta_0, 0.5)` (signal) and `0 ~ N(beta_1, 0.5)` (null).
fn spike_slab() -> Arc<FactorGraph> {
    let mut g = FactorGraph::new();
    let mu = g.add_block("mu", VarType::Continuous, &[], false).unwrap();
    let beta = g
        .add_block("beta", VarType::DiracAtom { slab_scale: 1.0 }, &[2], false)
        .unwrap();
    g.add_factor(
        "mu_prior",
        FactorKind::Normal,
        &[g.var(mu, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "y_mu",
        FactorKind::Normal,
        &[Expr::c(1.0), g.var(mu, 0), Expr::c(0.5)],
    )
    .unwrap();
    for (j, y) in [2.0, 0.0].into_iter().enumerate() {
        g.add_factor(
            format!("beta_prior[{j}]"),
            FactorKind::Normal,
            &[g.var(beta, j), Expr::c(0.0), Expr::c(1.0)],
        )
        .unwrap();
        g.add_factor(
            format!("y_beta[{j}]"),
            FactorKind::Normal,
            &[Expr::c(y), g.var(beta, j), Expr::c(0.5)],
        )
        .unwrap();
    }
    Arc::new(g)
}

/// S12: an exhausted event budget never yields a `PosteriorDraws` claim.
#[test]
fn sticky_bps_exhausted_budget_is_incomplete() {
    let c = UserContract {
        epsilon: 0.2,
        budget_evals: 40,
        seed: 3,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Spdmp(spike_slab()), &hardware(), &c).unwrap();
    let InferenceOutcome::Incomplete(inc) = out else {
        panic!("40 events cannot establish posterior draws")
    };
    assert!(inc.partial.claim(ClaimKind::PosteriorDraws).is_none());
    let u = inc
        .unresolved_claims
        .iter()
        .find(|u| u.kind == ClaimKind::PosteriorDraws)
        .expect("draws unresolved");
    assert!(u.reason.contains("budget exhausted"), "{}", u.reason);
}

/// S12 + S11: the route returns skeleton draws (a draws claim implies draws); `DiracAtom`
/// coordinates stick at exact zeros, the continuous `mu` never does.
#[test]
fn sticky_bps_returns_draws_and_sticks_only_atoms() {
    let c = UserContract {
        epsilon: 0.2,
        seed: 4,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Spdmp(spike_slab()), &hardware(), &c).unwrap();
    let res = out.result();
    assert_eq!(res.route, Route::AutoHorizonSpdmp);
    // Every outcome (claimed or not) carries the skeleton draws the moments came from.
    assert_ne!(res.draws.len(), 0, "skeleton draws");
    assert!(res.draws.iter().all(|x| x.len() == 3 && x[0] != 0.0));
    let null_zeros = res.draws.iter().filter(|x| x[2] == 0.0).count();
    assert!(null_zeros > 0, "the null coefficient sticks at its atom");
    // Moments are finite and the signal coefficient is clearly positive.
    assert!(res.mean.iter().all(|m| m.is_finite()));
    assert!(res.mean[1] > 0.5, "signal mean {}", res.mean[1]);
}

fn normal_lpdf(x: Expr, m: f64) -> Expr {
    (x - Expr::c(m)).square() * Expr::c(-0.5) - Expr::c(HALF_LN_2PI)
}

/// S13: `z ~ Cat(0.3, 0.7)`, `x | z ~ N(m_z, 1)` with `m = (-0.75, 0.75)`, discrete
/// contraction disabled so `z` stays in the residual graph. The plan must be sampled
/// jointly over `(x, z)` (P(z = 1) = 0.7, E[x] = 0.3) — never with `z` held at 0
/// (`E[x] = -0.75`) — and the sampled `z` must reach back-sampling and the result.
#[test]
fn residual_discrete_coordinates_are_sampled_and_restored() {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[], false)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    let table = || {
        Box::new(TableSpec {
            cards: vec![2],
            los: vec![0],
            vars: vec![zs],
        })
    };
    g.add_factor(
        "z_prior",
        FactorKind::FiniteDiscreteTable(table()),
        &[Expr::c(0.3f64.ln()), Expr::c(0.7f64.ln())],
    )
    .unwrap();
    g.add_factor(
        "x_given_z",
        FactorKind::FiniteDiscreteTable(table()),
        &[
            normal_lpdf(g.var(x, 0), -0.75),
            normal_lpdf(g.var(x, 0), 0.75),
        ],
    )
    .unwrap();
    let cfg = PlannerConfig {
        contract_discrete: false,
        ..PlannerConfig::default()
    };
    let plan = compile(&g, &cfg).unwrap();
    assert_eq!(plan.reduced().n_discrete(), 1, "z stays residual");
    let input = ModelInput::Plan(Arc::new(plan));
    let c = UserContract {
        epsilon: 0.1,
        seed: 13,
        ..UserContract::default()
    };
    let dec = dispatch(&input, &hardware(), &c);
    assert_eq!(dec.route, Route::Tce);
    assert!(dec.reason.contains("CDO-Kinetic"), "{dec:?}");
    let out = infer(&input, &hardware(), &c).unwrap();
    let res = out.result();
    let n = res.draws.len();
    assert!(n > 0);
    assert_eq!(res.discrete_draws.len(), n);
    assert_eq!(res.full_draws.len(), n);
    assert_eq!(res.full_discrete_draws.len(), n);
    assert_eq!(
        res.full_discrete_draws, res.discrete_draws,
        "restored z kept"
    );
    let p1 = res.discrete_draws.iter().filter(|k| k[0] == 1).count() as f64 / n as f64;
    let ess = res.diagnostics.ess.unwrap_or(1.0).max(1.0);
    let tol_p = 4.0 * (0.21 / ess).sqrt() + 0.02;
    assert!((p1 - 0.7).abs() < tol_p, "P(z = 1) {p1} (tol {tol_p})");
    // sd(x) = sqrt(1 + 1.5^2 * 0.21).
    let tol_x = 4.0 * (1.4725 / ess).sqrt() + 0.02;
    assert!(
        (res.mean[0] - 0.3).abs() < tol_x,
        "E[x] {} (tol {tol_x})",
        res.mean[0]
    );
}
