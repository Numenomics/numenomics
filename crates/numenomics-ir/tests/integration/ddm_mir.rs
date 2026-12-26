//! Real `stanc 2.40 --debug-mir` DDM model: L2 lifting, N person plates, wiener walls,
//! Girsanov drift collapse with beta kept global, star coloring, oracle semantics.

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

use common::{assert_rel, check_gradient, fixture, rng};
use numenomics_core::oracle::{
    CapabilitySet, DensityEvaluator, DensityOracle, EvalOutcome, ExecutionAffinity, GradEvaluator,
    LocalOracle, SyncOracle,
};
use numenomics_ir::graph::FactorKind;
use numenomics_ir::oracle::GraphOracle;
use numenomics_ir::planner::{ChartStatus, DecisionKind, PlannerConfig, compile};
use numenomics_ir::stan_mir::{LiftLevel, Sexp, lift_stan_mir, parse_info};
use numenomics_ir::wiener::{
    Boundary, DriftPrior, GaussianLink, WienerTrial, collapse_wiener_drift_person,
};

const N: usize = 7;

struct Data {
    json: String,
    id: Vec<usize>,
    rt: Vec<f64>,
    dec: Vec<u8>,
    y: Vec<f64>,
}

fn data() -> Data {
    let mut g = rng(2024);
    let (mut id, mut rt, mut dec) = (Vec::new(), Vec::new(), Vec::new());
    for person in 0..N {
        let trials = 5 + person % 4;
        for _ in 0..trials {
            id.push(person + 1);
            let u = g.uniform_f64();
            rt.push(0.25 + 0.05 * (person as f64) + 0.6 * (-u.ln()).min(4.0) + 0.01);
            dec.push(u8::from(g.uniform_f64() < 0.65));
        }
    }
    let y: Vec<f64> = (0..N).map(|_| g.normal_f64()).collect();
    let json = serde_json::json!({
        "N": N, "n": id.len(), "id": id, "rt": rt, "dec": dec, "y": y, "drift_log": 0
    })
    .to_string();
    Data {
        json,
        id,
        rt,
        dec,
        y,
    }
}

fn lift() -> (numenomics_ir::LiftedModel, Data) {
    let d = data();
    let m = lift_stan_mir(
        &fixture("ddm.mir"),
        Some(&fixture("ddm.info.json")),
        &d.json,
    )
    .unwrap();
    (m, d)
}

#[test]
fn sexp_parser_handles_real_mir_and_errors() {
    let s = Sexp::parse(&fixture("ddm.mir")).unwrap().strip_meta();
    assert!(
        s.list()
            .unwrap()
            .iter()
            .any(|x| x.head() == Some("log_prob"))
    );
    assert!(Sexp::parse("(a (b").is_err());
    assert!(Sexp::parse("(a))").is_err());
    assert_eq!(
        Sexp::parse("(x \"q r\" <opaque>)").unwrap().list().unwrap()[1].atom(),
        Some("q r")
    );
    let info = parse_info(&fixture("ddm.info.json")).unwrap();
    assert_eq!(info.parameters.get("z"), Some(&2));
    assert!(info.distributions.iter().any(|d| d == "wiener_lupdf"));
}

#[test]
fn ddm_lifts_to_l2_with_person_plates() {
    let (m, d) = lift();
    assert_eq!(m.report.level, LiftLevel::L2, "{:#?}", m.report);
    assert!(
        m.report
            .statements
            .iter()
            .all(|s| s.opaque_reason.is_none())
    );
    assert_eq!(
        m.report.unsupported_distributions,
        [] as [std::string::String; 0]
    );
    for name in ["id", "up", "lo"] {
        assert!(
            m.report.index_arrays.iter().any(|x| x == name),
            "index array {name}"
        );
    }
    assert!(m.report.data_only.iter().any(|x| x == "rt"));
    assert!(m.report.autodiffable.iter().any(|x| x == "drift"));
    let g = &m.graph;
    assert_eq!(g.dim(), 3 * N + 11);
    let n_wiener = g
        .factors()
        .iter()
        .filter(|f| matches!(f.kind, FactorKind::WienerFirstPassage { .. }))
        .count();
    assert_eq!(n_wiener, d.rt.len());
    let plates = g.plates();
    assert_eq!(plates.len(), 1);
    assert_eq!(plates[0].count, N);
    assert!(plates[0].local_vars.iter().all(|v| v.len() == 3));
    // Exact log density vs a direct evaluation of the Stan program.
    let theta: Vec<f64> = {
        let mut r = rng(1);
        let mut t: Vec<f64> = (0..g.dim()).map(|_| 0.3 * r.normal_f64()).collect();
        t[2] = -2.5; // log ndt intercept well inside the walls
        t
    };
    let lp = g.eval_log_density(&theta).unwrap();
    assert_rel(lp, stan_log_prob(&theta, &d), 1e-11, "lifted log density");
    let mut grad = vec![0.0; g.dim()];
    g.eval_log_density_grad(&theta, &mut grad).unwrap();
    check_gradient(&|t| g.eval_log_density(t).unwrap(), &grad, &theta, 1e-6);
    // Structural Hessian sparsity and star coloring.
    let hs = g.hessian_sparsity();
    let col = hs.chromatic_coloring();
    assert!(hs.is_star_coloring(&col));
    assert!(
        col.n_colors < g.dim() / 2,
        "{} colors for {} coords",
        col.n_colors,
        g.dim()
    );
    let d2 = hs.distance2_coloring();
    assert!(hs.is_distance2_coloring(&d2));
}

/// Hand-written reference of the DDM `log_prob` (Jacobians included).
fn stan_log_prob(theta: &[f64], d: &Data) -> f64 {
    use common::ln_normal;
    use numenomics_ir::wiener::wiener_lpdf;
    let alpha = &theta[0..3];
    let tau: Vec<f64> = theta[3..6].iter().map(|t| t.exp()).collect();
    let z = &theta[6..6 + 3 * N];
    let beta0 = theta[6 + 3 * N];
    let beta = &theta[7 + 3 * N..10 + 3 * N];
    let sigma = theta[10 + 3 * N].exp();
    let u = |r: usize, i: usize| tau[r] * z[r + 3 * i];
    let mut lp = theta[3] + theta[4] + theta[5] + theta[10 + 3 * N];
    for k in 0..d.rt.len() {
        let i = d.id[k] - 1;
        let drift = alpha[0] + u(0, i);
        let bs = (alpha[1] + u(1, i)).exp();
        let ndt = (alpha[2] + u(2, i)).exp();
        lp += if d.dec[k] == 1 {
            wiener_lpdf(d.rt[k], bs, ndt, 0.5, drift)
        } else {
            wiener_lpdf(d.rt[k], bs, ndt, 0.5, -drift)
        };
    }
    for i in 0..N {
        lp += ln_normal(
            d.y[i],
            beta0 + u(0, i) * beta[0] + u(1, i) * beta[1] + u(2, i) * beta[2],
            sigma,
        );
    }
    lp += ln_normal(alpha[0], 0.0, 3.0)
        + ln_normal(alpha[1], -0.6, 1.3)
        + ln_normal(alpha[2], -0.5, 2.0);
    lp += tau.iter().map(|&t| ln_normal(t, 0.7, 0.25)).sum::<f64>();
    lp += z.iter().map(|&x| ln_normal(x, 0.0, 1.0)).sum::<f64>();
    let t3 = {
        // student_t(3, 0, 2.5)
        let nu: f64 = 3.0;
        let s: f64 = 2.5;
        let zz = beta0 / s;
        numenomics_ir::special::lgamma(f64::midpoint(nu, 1.0))
            - numenomics_ir::special::lgamma(nu / 2.0)
            - 0.5 * (nu * std::f64::consts::PI).ln()
            - s.ln()
            - f64::midpoint(nu, 1.0) * (zz * zz / nu).ln_1p()
    };
    lp += t3;
    lp += beta.iter().map(|&b| ln_normal(b, 0.0, 1.0)).sum::<f64>();
    lp + ln_normal(sigma, 1.0, 0.3)
}

#[test]
fn ddm_planner_charts_walls_collapses_drift_and_keeps_beta_global() {
    let (m, d) = lift();
    let plan = compile(&m.graph, &PlannerConfig::default()).unwrap();
    // One wall per person, all charted.
    assert_eq!(plan.walls.len(), N);
    assert!(
        plan.walls
            .iter()
            .all(|w| matches!(w.status, ChartStatus::Applied { .. })),
        "{:#?}",
        plan.walls
    );
    let mut mins: Vec<f64> = (0..N)
        .map(|i| {
            (0..d.rt.len())
                .filter(|&k| d.id[k] == i + 1)
                .map(|k| d.rt[k])
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    let mut wall_mins: Vec<f64> = plan.walls.iter().map(|w| w.min_rt).collect();
    mins.sort_by(f64::total_cmp);
    wall_mins.sort_by(f64::total_cmp);
    assert_eq!(mins, wall_mins);
    // Global coordinates refused (plate preservation), person drifts eliminated.
    for g in ["alpha", "beta", "beta0", "tau", "sigma"] {
        assert!(
            !plan
                .decisions_of(DecisionKind::Eliminated)
                .any(|x| x.subject == g),
            "{g} must stay global"
        );
    }
    assert!(
        plan.decisions_of(DecisionKind::Refused)
            .any(|x| x.subject == "beta"),
        "{:#?}",
        plan.decisions
    );
    assert!(
        plan.decisions_of(DecisionKind::Eliminated)
            .any(|x| x.subject == "z")
    );
    let red = plan.reduced();
    assert_eq!(red.dim(), 2 * N + 11);
    assert_eq!(plan.summary.original_dim, 3 * N + 11);
    let plates = red.plates();
    assert_eq!(plates.len(), 1);
    assert_eq!(plates[0].count, N);
    assert!(
        plates[0].local_vars.iter().all(|v| v.len() == 2),
        "person blocks 3D -> 2D"
    );
    let beta_block = red.blocks().iter().find(|b| b.name == "beta").unwrap();
    assert!(
        beta_block
            .coords()
            .all(|c| plates[0].shared_vars.contains(&c)),
        "beta is a shared global"
    );
    // Planner marginal per person == Girsanov collapse.
    let mut r = rng(77);
    let theta: Vec<f64> = (0..red.dim()).map(|_| 0.3 * r.normal_f64()).collect();
    let slots = red.constrain_generic::<f64>(&theta, &[]).unwrap().0;
    let block = |name: &str| {
        red.blocks()
            .iter()
            .find(|b| b.name == name)
            .unwrap()
            .con_offset
    };
    let (al, ta, zb, b0, be, si, hb) = (
        block("alpha"),
        block("tau"),
        block("z"),
        block("beta0"),
        block("beta"),
        block("sigma"),
        block("wall_chart"),
    );
    let names = red.coord_names();
    let _ = names;
    for i in 0..N {
        let person: Vec<usize> = (0..d.rt.len()).filter(|&k| d.id[k] == i + 1).collect();
        let min_rt = person
            .iter()
            .map(|&k| d.rt[k])
            .fold(f64::INFINITY, f64::min);
        let k_wall = plan
            .walls
            .iter()
            .position(|w| (w.min_rt - min_rt).abs() == 0.0)
            .unwrap();
        let h = slots[hb + k_wall];
        let z2 = slots[zb + i];
        let a = (slots[al + 1] + slots[ta + 1] * z2).exp();
        let ls = -(-h).exp().ln_1p();
        let ndt = min_rt * ls.exp();
        let z3 = (min_rt.ln() + ls - slots[al + 2]) / slots[ta + 2];
        let link = GaussianLink {
            y: d.y[i],
            m: slots[b0] + slots[be + 1] * slots[ta + 1] * z2 + slots[be + 2] * slots[ta + 2] * z3,
            beta1: slots[be],
            sigma: slots[si],
        };
        let trials: Vec<WienerTrial> = person
            .iter()
            .map(|&k| WienerTrial {
                rt: d.rt[k],
                boundary: if d.dec[k] == 1 {
                    Boundary::Upper
                } else {
                    Boundary::Lower
                },
            })
            .collect();
        let reference = collapse_wiener_drift_person(
            &trials,
            a,
            ndt,
            0.5,
            DriftPrior {
                alpha1: slots[al],
                tau1: slots[ta],
            },
            Some(link),
        );
        let target = format!("z[{}]", 3 * i + 1);
        let fid = red
            .factors()
            .iter()
            .position(|f| matches!(&f.kind, FactorKind::GaussianMarginal(s) if s.names == vec![target.clone()]))
            .unwrap_or_else(|| panic!("marginal for {target}"));
        let lp = red.eval_factor_subset(&theta, &[], &[fid]).unwrap();
        assert_rel(
            lp,
            reference.log_marginal,
            1e-12,
            &format!("person {i} collapse"),
        );
    }
    let mut grad = vec![0.0; red.dim()];
    red.eval_log_density_grad(&theta, &mut grad).unwrap();
    check_gradient(&|t| red.eval_log_density(t).unwrap(), &grad, &theta, 1e-6);
    // Back-sampling restores every original coordinate; walls hold by construction.
    let (full, _) = plan.back_sampler().sample(&theta, &[], &mut r).unwrap();
    assert_eq!(full.len(), 3 * N + 11);
    assert!(m.graph.eval_log_density(&full).unwrap().is_finite());
}

#[test]
fn ddm_oracle_semantics() {
    let (m, _) = lift();
    let plan = compile(&m.graph, &PlannerConfig::default()).unwrap();
    let oracle = plan.oracle("ddm_reduced");
    let desc = oracle.descriptor();
    assert_eq!(desc.dim, 2 * N + 11);
    assert_eq!(desc.affinity, ExecutionAffinity::ConcurrentWorkers);
    assert!(
        desc.capabilities
            .contains(CapabilitySet::GRAD | CapabilitySet::WHITEBOX_DAG)
    );
    let theta = vec![0.1; desc.dim];
    let mut ev = oracle.acquire_evaluator().unwrap();
    let EvalOutcome::Finite(lp) = ev.log_density(&theta).unwrap() else {
        panic!("finite")
    };
    assert_rel(
        lp,
        plan.reduced().eval_log_density(&theta).unwrap(),
        0.0,
        "oracle value",
    );
    let mut grad = vec![0.0; desc.dim];
    assert!(matches!(
        ev.log_density_grad(&theta, &mut grad).unwrap(),
        EvalOutcome::Finite(_)
    ));
    let mut worker = oracle.spawn_worker_evaluator().unwrap();
    assert!(matches!(
        worker.log_density(&theta).unwrap(),
        EvalOutcome::Finite(_)
    ));
    assert!(ev.log_density(&theta[1..]).is_err());
    // Original graph: ndt = exp(3) > rt is outside the support.
    let orig = GraphOracle::new(Arc::new(m.graph.clone()), "ddm");
    let mut t = vec![0.0; m.graph.dim()];
    t[2] = 3.0;
    assert_eq!(
        orig.acquire_evaluator().unwrap().log_density(&t).unwrap(),
        EvalOutcome::OutsideSupport
    );
}

#[test]
fn unsupported_statements_lower_the_level_honestly() {
    let d = data();
    // Replace the wiener likelihood by an unsupported distribution: L1 with opaque leaves.
    let mir = fixture("ddm.mir").replace("wiener_lpdf", "lognormal_lpdf");
    let m = lift_stan_mir(&mir, None, &d.json).unwrap();
    assert_eq!(m.report.level, LiftLevel::L1);
    assert!(
        m.report
            .unsupported_distributions
            .iter()
            .any(|x| x == "lognormal")
    );
    assert!(m.graph.has_opaque());
    let theta = vec![0.0; m.graph.dim()];
    assert!(
        m.graph.eval_log_density(&theta).is_err(),
        "opaque leaf without backend errors honestly"
    );
    // Structure is still known: plates survive.
    assert_eq!(m.graph.plates()[0].count, N);
    // A parameter-dependent ternary degrades only the affected value (L1 opaque leaves).
    // Normalize CRLF first so the multiline fixture mutation works under Windows autocrlf.
    let base_mir = fixture("ddm.mir").replace("\r\n", "\n");
    let mir = base_mir.replace(
        "(TernaryIf\n             ((pattern (Var drift_log))",
        "(TernaryIf\n             ((pattern (Var sigma))",
    );
    assert_ne!(mir, base_mir, "TernaryIf mutation must match fixture");
    let m1 = lift_stan_mir(&mir, None, &d.json).unwrap();
    assert_eq!(m1.report.level, LiftLevel::L1);
    let mir_crlf = mir.replace('\n', "\r\n");
    let m1_crlf = lift_stan_mir(&mir_crlf, None, &d.json).unwrap();
    assert_eq!(m1_crlf.report.level, LiftLevel::L1);
    // An unsupported parameter transform forces the L0 fallback.
    let mir = fixture("ddm.mir").replacen("(out_trans Identity)", "(out_trans CholeskyCorr)", 1);
    let m0 = lift_stan_mir(&mir, None, &d.json).unwrap();
    assert_eq!(m0.report.level, LiftLevel::L0);
    assert!(
        m0.report
            .l0_reason
            .as_deref()
            .unwrap_or("")
            .contains("CholeskyCorr")
    );
    assert_eq!(m0.graph.factors().len(), 1);
    assert_eq!(m0.graph.dim(), 3 * N + 11);
}

/// S17: constant `target +=` terms (`target += 0.5; target += log(2);`) are kept as a
/// slot-free log-offset factor, so `ln p` and the absolute evidence shift by exactly
/// `0.5 + ln 2` instead of silently dropping the constant.
#[test]
fn constant_target_increments_are_kept() {
    let d = data();
    let mir = fixture("ddm.mir");
    let at = mir.find("(TargetPE").expect("a target += statement");
    let stmt = mir[..at].rfind("((pattern").expect("statement start");
    let meta = "(meta ((type_ UReal) (loc <opaque>) (adlevel DataOnly)))";
    let lit = |ty: &str, v: &str| format!("((pattern (Lit {ty} {v})) {meta})");
    let extra = format!(
        "((pattern (TargetPE {})) (meta <opaque>))\n\
         ((pattern (TargetPE ((pattern (FunApp (StanLib log FnPlain AoS) ({}))) {meta}))) \
         (meta <opaque>))\n",
        lit("Real", "0.5"),
        lit("Int", "2"),
    );
    let injected = format!("{}{extra}{}", &mir[..stmt], &mir[stmt..]);
    let info = fixture("ddm.info.json");
    let base = lift_stan_mir(&mir, Some(&info), &d.json).unwrap();
    let with = lift_stan_mir(&injected, Some(&info), &d.json).unwrap();
    assert_eq!(
        with.report.statements.len(),
        base.report.statements.len() + 2
    );
    assert_eq!(with.graph.factors().len(), base.graph.factors().len() + 2);
    let theta: Vec<f64> = {
        let mut r = rng(1);
        let mut t: Vec<f64> = (0..base.graph.dim())
            .map(|_| 0.3 * r.normal_f64())
            .collect();
        t[2] = -2.5;
        t
    };
    let lp0 = base.graph.eval_log_density(&theta).unwrap();
    let lp1 = with.graph.eval_log_density(&theta).unwrap();
    assert_rel(lp1 - lp0, 0.5 + 2f64.ln(), 1e-12, "constant target offset");
    // The offset survives planning (exact normalization of the reduced marginal).
    let cfg = PlannerConfig::default();
    let p0 = compile(&base.graph, &cfg).unwrap();
    let p1 = compile(&with.graph, &cfg).unwrap();
    let th_red: Vec<f64> = vec![0.1; p0.reduced().dim()];
    let r0 = p0.reduced().eval_log_density(&th_red).unwrap();
    let r1 = p1.reduced().eval_log_density(&th_red).unwrap();
    assert!(r0.is_finite(), "reduced density at the probe point: {r0}");
    assert_rel(
        r1 - r0,
        0.5 + 2f64.ln(),
        1e-10,
        "constant offset after planning",
    );
}
