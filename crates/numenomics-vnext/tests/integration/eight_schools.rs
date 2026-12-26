//! Eight Schools (marginal over the school effects) routed to the `CertifiedCore` when `T1`
//! is requested: certified `[Z_lo, Z_hi]`, all-events TV bound, Theorem-B estimate, exact
//! rejection draws — checked against brute-force quadrature on the certified box.

#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use super::common;
use common::hardware;
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::{SupportConstraint, VarType};
use numenomics_vnext::laws::RequestedTier;
use numenomics_vnext::types::{
    ClaimDomain, ClaimKind, EvidenceTier, InferenceOutcome, ModelInput, Route, TvSubject,
};
use numenomics_vnext::{CertifiedScope, UserContract, dispatch, infer};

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

/// S5: the IR adapter has no verified exterior tail ceiling for the Pathfinder box, so a
/// (default) full-space `T1` request is never served by box-conditional certificates.
#[test]
fn full_space_t1_without_exterior_ceiling_stays_unresolved() {
    let graph = eight_schools();
    let c = UserContract {
        target_tier: RequestedTier::T1,
        seed: 8,
        ..UserContract::default()
    };
    assert_eq!(c.certified_scope, CertifiedScope::FullSpace);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let hw = hardware();
    let dec = dispatch(&input, &hw, &c);
    assert_ne!(dec.route, Route::CertifiedCore, "{dec:?}");
    let InferenceOutcome::Incomplete(inc) = infer(&input, &hw, &c).unwrap() else {
        panic!("full-space T1 must stay incomplete without an exterior ceiling")
    };
    for kind in [
        ClaimKind::EvidenceBounds,
        ClaimKind::TvBound(TvSubject::ReturnedDraws),
    ] {
        let u = inc
            .unresolved_claims
            .iter()
            .find(|u| u.kind == kind)
            .unwrap_or_else(|| panic!("{kind:?} unresolved: {:?}", inc.unresolved_claims));
        assert!(u.reason.contains("exterior tail ceiling"), "{}", u.reason);
    }
    assert!(
        inc.partial
            .claims
            .iter()
            .all(|c| c.domain == ClaimDomain::FullSpace)
    );
}

#[test]
fn eight_schools_routes_to_certified_core() {
    let graph = eight_schools();
    let c = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: CertifiedScope::BoxConditional,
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
    assert_eq!(bounds.domain, ClaimDomain::BoxConditional);
    let (lzlo, lzhi) = bounds.interval.unwrap();
    // The certificate bounds the normalized minorant g / M, not the returned draws.
    let tv = res
        .claim(ClaimKind::TvBound(TvSubject::NormalizedMinorant))
        .unwrap();
    assert_eq!(tv.tier, EvidenceTier::T1);
    assert_eq!(tv.domain, ClaimDomain::BoxConditional);
    assert!(tv.value >= 0.0 && tv.value < 0.5, "TV bound {}", tv.value);
    // The returned draws are exact rejection draws of p( . | Omega).
    let tv_draws = res
        .claim(ClaimKind::TvBound(TvSubject::ReturnedDraws))
        .unwrap();
    assert_eq!(tv_draws.tier, EvidenceTier::T1);
    assert_eq!(tv_draws.domain, ClaimDomain::BoxConditional);
    assert_eq!(tv_draws.value, 0.0);
    let est = res.claim(ClaimKind::Evidence).unwrap();
    assert_eq!(est.tier, EvidenceTier::T0);
    assert_eq!(
        est.domain,
        ClaimDomain::BoxConditional,
        "Theorem-B estimates Z_Omega"
    );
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

#[test]
fn eight_schools_certified_core_captures_funnel_neck() {
    use common::mean_sd;
    let graph = eight_schools();
    // Exact 2D quadrature truth for Eight Schools:
    // mu ~ (4.42, 3.31), tau ~ (3.62, 3.24), P(tau < 1 | y) = 0.199901.
    let c = UserContract {
        target_tier: RequestedTier::T1,
        certified_scope: CertifiedScope::BoxConditional,
        seed: 0,
        ..UserContract::default()
    };
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let hw = hardware();
    let out = infer(&input, &hw, &c).unwrap();
    assert!(out.is_completed(), "{out:?}");
    let res = out.result();
    assert_eq!(res.route, Route::CertifiedCore);
    let draws = if res.full_draws.is_empty() {
        &res.draws
    } else {
        &res.full_draws
    };
    let mu_vals: Vec<f64> = draws.iter().map(|x| x[0]).collect();
    let taus: Vec<f64> = draws
        .iter()
        .map(|x| x[1].clamp(-20.0, 20.0).exp())
        .collect();
    let (mu_m, mu_s) = mean_sd(&mu_vals);
    let (tau_m, _tau_s) = mean_sd(&taus);
    let p_lt1 = taus.iter().filter(|&&t| t < 1.0).count() as f64 / taus.len() as f64;
    assert!(
        (p_lt1 - 0.199_901).abs() < 0.04,
        "CertifiedCore P(tau < 1 | y) = {p_lt1:.4} vs 0.1999 (funnel neck truncated?)"
    );
    assert!(
        (tau_m - 3.62).abs() / 3.24 < 0.15,
        "CertifiedCore E[tau] = {tau_m:.4} vs 3.62"
    );
    assert!(
        (mu_m - 4.42).abs() / mu_s < 0.15,
        "CertifiedCore E[mu] = {mu_m:.4} vs 4.42"
    );
}
