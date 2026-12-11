//! Matched ten-dimensional funnel. Keep both graph paths so that elimination
//! can be isolated from the cost of the general-purpose graph evaluator.
use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
use numenomics_ir::schema::VarType;
use numenomics_ir::{PlannerConfig, compile};
use numenomics_vnext::tce::experiment::{Policy, measure_readout};
use numenomics_vnext::{HardwareProfile, ModelInput, UserContract, infer};
use paper_evals::suites::nutpie::NutpieNealsFunnel10d;
use paper_evals::{EvalTarget, compute_moment_errors};
use serde_json::json;
use std::sync::Arc;
use std::time::Instant;

fn funnel() -> FactorGraph {
    let mut g = FactorGraph::new();
    let v = g.add_block("v", VarType::Continuous, &[], false).unwrap();
    let x = g.add_block("x", VarType::Continuous, &[9], false).unwrap();
    // Keep v as the marginal coordinate, including its normalizing constant.
    let log_prior = g.var(v, 0).square() * Expr::c(-1. / 18.)
        - Expr::c(3.0_f64.ln() + numenomics_vnext::num::HALF_LN_2PI);
    g.add_factor("log_prior", FactorKind::Expression, &[log_prior])
        .unwrap();
    for j in 0..9 {
        g.add_factor(
            format!("x_{j}"),
            FactorKind::Normal,
            &[g.var(x, j), Expr::c(0.), (g.var(v, 0) * Expr::c(0.5)).exp()],
        )
        .unwrap();
    }
    g
}

fn input(arm: &str) -> ModelInput {
    if arm == "opaque" {
        return ModelInput::Opaque(Arc::new(NutpieNealsFunnel10d::new()));
    }
    assert!(matches!(arm, "joint" | "marginal"));
    let cfg = PlannerConfig {
        eliminate_gaussian: arm == "marginal",
        ..PlannerConfig::default()
    };
    let plan = compile(&funnel(), &cfg).unwrap();
    assert_eq!(plan.reduced().dim(), if arm == "joint" { 10 } else { 1 });
    ModelInput::Plan(Arc::new(plan))
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [arm, seed, refine] = args.as_slice() else {
        panic!("expected ARM SEED REFINE")
    };
    let refine: bool = refine.parse().unwrap();
    let seed: u64 = seed.parse().unwrap();
    let hw = HardwareProfile::multicore(
        1e-5,
        std::thread::available_parallelism().unwrap().get(),
        16,
        1 << 16,
    );
    let contract = UserContract {
        seed: 0x5EED_0000 + seed,
        ..UserContract::default()
    };
    let start = Instant::now();
    let model = input(arm);
    let plan_s = start.elapsed().as_secs_f64();
    let (out, trace) = measure_readout(Policy::Current, refine, || infer(&model, &hw, &contract));
    let time_s = start.elapsed().as_secs_f64();
    let out = out.unwrap();
    let res = out.result();
    let draws = if arm == "opaque" {
        &res.draws
    } else {
        &res.full_draws
    };
    assert!(
        draws
            .iter()
            .all(|d| d.len() == 10 && d.iter().all(|x| x.is_finite()))
    );
    let (mu, sd) = NutpieNealsFunnel10d::new().ref_moments().unwrap();
    let (me, se) = compute_moment_errors(draws, &mu, &sd);
    let below = draws.iter().filter(|d| d[0] < -3.).count();
    let tail = (!draws.is_empty()).then(|| below as f64 / draws.len() as f64);
    println!(
        "{}",
        json!({
            "suite":"nutpie", "target":NutpieNealsFunnel10d::new().name(),
            "dim":10, "locked_ood":false, "method":arm, "seed":seed,
            "refine":refine, "polished":trace.polished,
            "status":if out.is_completed() {"ok"} else {"incomplete"},
            "readout":trace.readout, "route":res.route, "time_s":time_s, "plan_s":plan_s,
            "draws":draws.len(), "v_below_minus_three":tail, "mean_err":me, "sd_err":se,
            "max_rhat":res.diagnostics.rhat, "divs":res.diagnostics.divergences,
            "evals":res.diagnostics.n_evals, "phase_seconds":trace.phases
        })
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::PhaseDomain;
    use numenomics_vnext::sampling::{StreamTag, stream};
    use numenomics_vnext::{GraphTarget, Target};

    #[test]
    fn verify_joint_marginal_and_conditional() {
        let opaque = NutpieNealsFunnel10d::new();
        let ModelInput::Plan(full) = input("joint") else {
            unreachable!()
        };
        let joint = GraphTarget::new(Arc::new(full.reduced().clone()));
        let ModelInput::Plan(plan) = input("marginal") else {
            unreachable!()
        };
        let reduced = GraphTarget::new(Arc::new(plan.reduced().clone()));
        let sampler = plan.back_sampler();
        for v in [-6.0_f64, 0., 6.] {
            let scale = (0.5 * v).exp();
            let mut x = [0.35 * scale; 10];
            x[0] = v;
            let (mut a, mut b) = ([0.; 10], [0.; 10]);
            assert!(
                (joint.log_density_grad(&x, &mut a) - opaque.log_density_grad(&x, &mut b)).abs()
                    < 1e-10
            );
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-10));
            let mut grad = [0.];
            let truth = -v * v / 18. - 3.0_f64.ln() - numenomics_vnext::num::HALF_LN_2PI;
            assert!((reduced.log_density_grad(&[v], &mut grad) - truth).abs() < 1e-10);
            assert!((grad[0] + v / 9.).abs() < 1e-10);
            let mut rng = stream(73, PhaseDomain::Production, 0, StreamTag::BackSample, 0);
            let mut sums = [0.; 9];
            let mut products = [[0.; 9]; 9];
            for _ in 0..4096 {
                let (d, _) = sampler.sample(&[v], &[], &mut rng).unwrap();
                assert_eq!(d[0], v);
                for i in 0..9 {
                    sums[i] += d[i + 1] / scale;
                    for j in 0..9 {
                        products[i][j] += d[i + 1] * d[j + 1] / (scale * scale);
                    }
                }
            }
            for i in 0..9 {
                assert!((sums[i] / 4096.).abs() < 0.09);
                for j in 0..9 {
                    assert!((products[i][j] / 4096. - f64::from(i == j)).abs() < 0.13);
                }
            }
        }
    }
}
