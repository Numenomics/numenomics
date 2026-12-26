//! Dispatcher routes for spike-and-slab graphs (sticky BPS: only `DiracAtom` coordinates
//! stick; draws claims need draws and an unexhausted event budget) and for plans with
//! residual discrete coordinates (sampled jointly, never held fixed).

#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names
)]

use super::common;
use std::sync::Arc;

use common::hardware;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind, TableSpec, UnOp};
use numenomics_ir::schema::VarType;
use numenomics_ir::{PlannerConfig, compile};
use numenomics_vnext::laws::{CertifiedScope, RequestedTier};
use numenomics_vnext::num::HALF_LN_2PI;
use numenomics_vnext::target::FnTarget;
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::tce::{TceConfig, run_tce};
use numenomics_vnext::types::{ClaimKind, InferenceOutcome, ModelInput, Route, TvSubject};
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

/// S5 (R2): even with `CertifiedScope::BoxConditional`, a `DiracAtom` graph must be
/// rejected at `T1` admission (never certified under Lebesgue measure).
#[test]
fn s5_box_conditional_t1_rejects_dirac_atom_graph() {
    let plan = compile(&spike_slab(), &PlannerConfig::default()).unwrap();
    let input = ModelInput::Plan(Arc::new(plan));
    let c = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: CertifiedScope::BoxConditional,
        epsilon: 0.25,
        budget_evals: 200,
        seed: 55,
        ..UserContract::default()
    };
    let dec = dispatch(&input, &hardware(), &c);
    assert_eq!(dec.route, Route::AutoHorizonSpdmp);
    let out = infer(&input, &hardware(), &c).unwrap();
    let InferenceOutcome::Incomplete(inc) = out else {
        panic!("DiracAtom T1 must stay Incomplete");
    };
    assert!(
        inc.unresolved_claims
            .iter()
            .any(|u| u.kind == ClaimKind::TvBound(TvSubject::ReturnedDraws))
    );
    assert!(
        inc.unresolved_claims
            .iter()
            .any(|u| u.kind == ClaimKind::EvidenceBounds)
    );
}

/// S13 + S27 (R2): a categorical table with log-weights `[-inf, 0, 0]` must find a finite
/// starting state (`k != 0`) instead of failing with `NoFinitePoint`, and exclude the
/// structurally impossible level 0 from indicator ESS so `T2` can complete.
#[test]
fn s13_s27_impossible_level_finds_finite_start_and_completes() {
    let mut g = FactorGraph::new();
    let z = g
        .add_block("z", VarType::Categorical { k: 3 }, &[], false)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    g.add_factor(
        "z_table",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            cards: vec![3],
            los: vec![0],
            vars: vec![zs],
        })),
        &[Expr::c(f64::NEG_INFINITY), Expr::c(0.0), Expr::c(0.0)],
    )
    .unwrap();
    let plan = compile(
        &g,
        &PlannerConfig {
            contract_discrete: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    let c = UserContract {
        epsilon: 0.15,
        seed: 27,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let InferenceOutcome::Completed(res) = out else {
        panic!("mixing on supported levels [1, 2] must complete T2: {out:?}");
    };
    assert!(res.discrete_draws.iter().all(|k| k[0] == 1 || k[0] == 2));
    let p1 = res.discrete_draws.iter().filter(|k| k[0] == 1).count() as f64
        / res.discrete_draws.len() as f64;
    assert!((p1 - 0.5).abs() < 0.15, "P(z = 1) = {p1}");
}

/// S22 (R2): mixed route must enforce `budget_evals` (even `budget_evals = 1`) and return
/// `Incomplete` on exhaustion.
#[test]
fn s22_mixed_route_honors_tiny_budget() {
    let mut g = FactorGraph::new();
    let x = g.add_block("x", VarType::Continuous, &[], false).unwrap();
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[], false)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    let table = Box::new(TableSpec {
        cards: vec![2],
        los: vec![0],
        vars: vec![zs],
    });
    g.add_factor(
        "xz",
        FactorKind::FiniteDiscreteTable(table),
        &[
            normal_lpdf(g.var(x, 0), -1.0),
            normal_lpdf(g.var(x, 0), 1.0),
        ],
    )
    .unwrap();
    let plan = compile(
        &g,
        &PlannerConfig {
            contract_discrete: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    let c = UserContract {
        epsilon: 0.2,
        budget_evals: 1,
        seed: 22,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let InferenceOutcome::Incomplete(inc) = out else {
        panic!("budget_evals = 1 must not complete");
    };
    assert!(
        inc.partial.diagnostics.n_evals <= 1,
        "spent {} evals under budget_evals = 1",
        inc.partial.diagnostics.n_evals
    );
    assert!(inc.partial.claim(ClaimKind::PosteriorDraws).is_none());
}

/// S28 (R2): a plan with a retained `DiracAtom` block and an eliminated conjugate block
/// must run `back_sample` so `full_draws` contains all original coordinates.
#[test]
fn s28_sticky_plan_restores_eliminated_block() {
    let mut g = FactorGraph::new();
    let beta = g
        .add_block("beta", VarType::DiracAtom { slab_scale: 1.0 }, &[], false)
        .unwrap();
    let theta = g
        .add_block("theta", VarType::Continuous, &[], false)
        .unwrap();
    g.add_factor(
        "beta_prior",
        FactorKind::Normal,
        &[g.var(beta, 0), Expr::c(0.0), Expr::c(1.0)],
    )
    .unwrap();
    g.add_factor(
        "theta_prior",
        FactorKind::Normal,
        &[g.var(theta, 0), Expr::c(2.0), Expr::c(0.5)],
    )
    .unwrap();
    let plan = compile(&g, &PlannerConfig::default()).unwrap();
    assert_eq!(plan.reduced().dim(), 1, "theta eliminated, beta retained");
    let c = UserContract {
        epsilon: 0.25,
        seed: 28,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let res = out.result();
    assert_eq!(res.route, Route::AutoHorizonSpdmp);
    assert_ne!(res.draws.len(), 0);
    assert_eq!(res.full_draws.len(), res.draws.len());
    assert!(res.full_draws.iter().all(|row| row.len() == 2));
    let mean_theta: f64 =
        res.full_draws.iter().map(|row| row[1]).sum::<f64>() / res.full_draws.len() as f64;
    assert!(
        (mean_theta - 2.0).abs() < 0.5,
        "S28: restored theta mean={mean_theta:.3} expected ~2.0"
    );
}

/// S29 (R2): depth-0 production batch must size from remaining budget and leave evidence
/// unresolved when the pilot already exhausted `budget_evals`.
#[test]
fn s29_depth_zero_production_batch_respects_budget() {
    let target = FnTarget::new(
        1,
        |x| -0.5 * x[0] * x[0] - HALF_LN_2PI,
        |x, g| {
            g[0] = -x[0];
            -0.5 * x[0] * x[0] - HALF_LN_2PI
        },
    );
    let contract = UserContract {
        epsilon: 0.2,
        budget_evals: 20,
        seed: 29,
        ..UserContract::default()
    };
    let cfg = TceConfig {
        contract,
        hardware: hardware(),
        stationary: false,
        coupled: false,
        use_mams: false,
        force_depth: Some(0),
        q0: None,
        prepared_basins: None,
        init: None,
        require_evidence: true,
        soa_backend: None,
    };
    let out = run_tce(&target, &cfg).unwrap();
    assert!(!out.evidence_complete);
    assert!(out.production_is.is_none());
    assert!(!out.completed);
}

/// S13 (R3): 13 equality-linked binary coordinates where `(0, 0)` is excluded on pair `(0, 1)`
/// (only all-ones is feasible, 2^13 = 8192 > 4096) must find `(1, ..., 1)` instead of failing
/// with `NoFinitePoint` under seed 27.
#[test]
fn s13_13_binary_equality_linked_finds_unique_feasible_start() {
    let mut g = FactorGraph::new();
    let n = 13usize;
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[n], false)
        .unwrap();
    let base = g.blocks()[z.0].con_offset;
    // Exclude (0, 0) on pair (0, 1)
    g.add_factor(
        "not_00",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            cards: vec![2, 2],
            los: vec![0, 0],
            vars: vec![base, base + 1],
        })),
        &[
            Expr::c(f64::NEG_INFINITY),
            Expr::c(0.0),
            Expr::c(0.0),
            Expr::c(0.0),
        ],
    )
    .unwrap();
    // Link z[i] == z[i + 1] for all i = 0..12
    for i in 0..(n - 1) {
        g.add_factor(
            format!("eq_{i}"),
            FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
                cards: vec![2, 2],
                los: vec![0, 0],
                vars: vec![base + i, base + i + 1],
            })),
            &[
                Expr::c(0.0),
                Expr::c(f64::NEG_INFINITY),
                Expr::c(f64::NEG_INFINITY),
                Expr::c(0.0),
            ],
        )
        .unwrap();
    }
    let plan = compile(
        &g,
        &PlannerConfig {
            contract_discrete: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    let c = UserContract {
        epsilon: 0.2,
        seed: 27,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let res = out.result();
    assert_ne!(res.discrete_draws.len(), 0);
    assert!(
        res.discrete_draws
            .iter()
            .all(|row| row.iter().all(|&v| v == 1)),
        "only all-ones is feasible"
    );
}

/// S22 (R3): conditioned Pathfinder in a 256-D mixed model with `budget_evals = 257`
/// must never spend more than `budget_evals`.
#[test]
fn s22_256d_mixed_conditioned_pathfinder_stays_within_budget() {
    let mut g = FactorGraph::new();
    let d = 256usize;
    let x = g.add_block("x", VarType::Continuous, &[d], false).unwrap();
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[], false)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    for j in 0..d {
        g.add_factor(format!("x_{j}"), FactorKind::StdNormal, &[g.var(x, j)])
            .unwrap();
    }
    g.add_factor(
        "z_prior",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            cards: vec![2],
            los: vec![0],
            vars: vec![zs],
        })),
        &[Expr::c(0.0), Expr::c(0.0)],
    )
    .unwrap();
    let plan = compile(
        &g,
        &PlannerConfig {
            contract_discrete: false,
            eliminate_gaussian: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    let c = UserContract {
        epsilon: 0.2,
        budget_evals: 257,
        seed: 22,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let InferenceOutcome::Incomplete(inc) = out else {
        panic!("budget_evals = 257 on 256-D mixed model must stay Incomplete");
    };
    assert!(
        inc.partial.diagnostics.n_evals <= 257,
        "S22 (R3): spent {} evals > budget 257",
        inc.partial.diagnostics.n_evals
    );
}

/// S27 (R3): `ln(sigmoid(-720)) + 720` is finite under the IR evaluator (overflow-safe
/// sigmoid / `log_sigmoid`); level 0 must remain feasible and keep its indicator.
#[test]
fn s27_overflow_safe_ir_constant_evaluator_keeps_feasible_level() {
    let mut g = FactorGraph::new();
    let z = g
        .add_block("z", VarType::Categorical { k: 2 }, &[], false)
        .unwrap();
    let zs = g.blocks()[z.0].con_offset;
    // Build `ln(sigmoid(-720.0)) + 720.0` explicitly as raw `Un(Ln, Un(Sigmoid, -720)) + 720`
    // (avoiding Expr constant folding) so the tape actually holds UnOp::Sigmoid + UnOp::Ln.
    let e0 = Expr::Un(
        UnOp::Ln,
        std::sync::Arc::new(Expr::Un(
            UnOp::Sigmoid,
            std::sync::Arc::new(Expr::c(-720.0)),
        )),
    ) + Expr::c(720.0);
    g.add_factor(
        "z_table",
        FactorKind::FiniteDiscreteTable(Box::new(TableSpec {
            cards: vec![2],
            los: vec![0],
            vars: vec![zs],
        })),
        &[e0, Expr::c(0.0)],
    )
    .unwrap();
    let plan = compile(
        &g,
        &PlannerConfig {
            contract_discrete: false,
            ..PlannerConfig::default()
        },
    )
    .unwrap();
    // Both levels have nearly equal finite log-weights (~0 and 0), so z must visit both.
    let c = UserContract {
        epsilon: 0.15,
        seed: 27,
        ..UserContract::default()
    };
    let out = infer(&ModelInput::Plan(Arc::new(plan)), &hardware(), &c).unwrap();
    let InferenceOutcome::Completed(res) = out else {
        panic!("expected Completed on two nearly-equal feasible levels: {out:?}");
    };
    let p0 = res.discrete_draws.iter().filter(|k| k[0] == 0).count() as f64
        / res.discrete_draws.len() as f64;
    assert!(
        (p0 - 0.5).abs() < 0.15,
        "S27 (R3): level 0 is feasible (~0.5), got p0={p0}"
    );
}

/// S31 (R3): a shortened depth-0 batch where every proposal lands outside the support
/// (all log-weights `-inf`) must return empty `draws`, never zero-density points.
#[test]
fn s31_depth_zero_all_zero_weights_returns_empty_draws() {
    let target = FnTarget::new(
        1,
        |x| {
            if x[0] > 0.0 {
                -0.5 * x[0] * x[0] - HALF_LN_2PI + std::f64::consts::LN_2
            } else {
                f64::NEG_INFINITY
            }
        },
        |x, g| {
            if x[0] > 0.0 {
                g[0] = -x[0];
                -0.5 * x[0] * x[0] - HALF_LN_2PI + std::f64::consts::LN_2
            } else {
                g[0] = 0.0;
                f64::NEG_INFINITY
            }
        },
    );
    let hw = hardware();
    let mut contract = UserContract {
        epsilon: 0.2,
        seed: 2,
        ..UserContract::default()
    };
    // Exact pilot batch size + 2 remaining evaluations so prod_n == 2 (under seed 2 both
    // standard-normal production proposals are negative, outside the positive half-line).
    let (w_free, _) = hw.free_width(contract.memory_bytes).unwrap();
    let steps = numenomics_vnext::tce::WASTE_FREE_STEPS;
    let pilot_n = contract.n_req().div_ceil(steps).max(w_free).max(2) * steps;
    contract.budget_evals = pilot_n + 2;
    let cfg = TceConfig {
        contract,
        hardware: hw,
        stationary: false,
        coupled: false,
        use_mams: false,
        force_depth: Some(0),
        q0: Some(Arc::new(GaussianProposal::isotropic(vec![0.0], 1.0))),
        prepared_basins: None,
        init: None,
        require_evidence: true,
        soa_backend: None,
    };
    let out = run_tce(&target, &cfg).unwrap();
    let prod = out
        .production_is
        .as_ref()
        .expect("shortened 2-eval production batch ran");
    assert_eq!(prod.draws.len(), 2);
    assert!(!out.evidence_complete);
    assert_eq!(
        out.draws.len(),
        0,
        "S31 (R3): all-zero-weight production batch must yield empty draws, got {:?}",
        out.draws
    );
}
