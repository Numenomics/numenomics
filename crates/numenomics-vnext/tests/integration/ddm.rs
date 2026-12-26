//! DDM end-to-end from the real `stanc --debug-mir` fixture: lift → plan → dispatcher
//! (ILT Sampler A over person plates) → exact back-sampling of the collapsed drift latents.

#![allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use super::common;
use std::sync::Arc;

use common::{contract, fixture, hardware, mean_sd, rng};
use numenomics_ir::stan_mir::lift_stan_mir;
use numenomics_vnext::ilt_csir::IltSampler;
use numenomics_vnext::types::{ModelInput, Route};
use numenomics_vnext::{dispatch, infer};

struct Truth {
    alpha: [f64; 3],
    tau: [f64; 3],
    beta0: f64,
    beta: [f64; 3],
    sigma: f64,
}

const TRUTH: Truth = Truth {
    alpha: [0.8, 0.2, -1.4],
    tau: [0.7, 0.35, 0.25],
    beta0: 0.3,
    beta: [1.2, -0.8, 0.5],
    sigma: 0.6,
};

/// Simulate the DDM generative model (Euler–Maruyama first passage, `dt = 1e-4`).
fn simulate(n_person: usize, trials: usize, seed: u64) -> String {
    let mut g = rng(seed);
    let t = &TRUTH;
    let (mut id, mut rt, mut dec, mut y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for p in 0..n_person {
        let u: Vec<f64> = (0..3).map(|k| t.tau[k] * g.normal_f64()).collect();
        let v = t.alpha[0] + u[0];
        let a = (t.alpha[1] + u[1]).exp();
        let ndt = (t.alpha[2] + u[2]).exp();
        for _ in 0..trials {
            let dt = 1e-4;
            let mut x = 0.5 * a;
            let mut time = 0.0;
            while x > 0.0 && x < a {
                x += v * dt + dt.sqrt() * g.normal_f64();
                time += dt;
            }
            id.push(p + 1);
            rt.push(ndt + time);
            dec.push(u8::from(x >= a));
        }
        y.push(
            t.beta0
                + u.iter().zip(&t.beta).map(|(a, b)| a * b).sum::<f64>()
                + t.sigma * g.normal_f64(),
        );
    }
    serde_json::json!({
        "N": n_person, "n": id.len(), "id": id, "rt": rt, "dec": dec, "y": y, "drift_log": 0
    })
    .to_string()
}

/// The specified problem size (40 persons x 30 trials) needs optimized code (~7 min in
/// release on 2 cores); run with `cargo test --release`.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "end-to-end DDM at full size: run with --release"
)]
fn ddm_end_to_end_ilt_csir() {
    let (n_person, trials) = (40, 30);
    let json = simulate(n_person, trials, 2026);
    let lifted =
        lift_stan_mir(&fixture("ddm.mir"), Some(&fixture("ddm.info.json")), &json).unwrap();
    let graph = lifted.graph;
    assert_eq!(graph.dim(), 3 * n_person + 11);
    let c = contract(17);
    let input = ModelInput::from_graph(&graph, c.memory_bytes).unwrap();
    let ModelInput::Plan(plan) = &input else {
        unreachable!()
    };
    assert_eq!(
        plan.reduced().dim(),
        2 * n_person + 11,
        "Girsanov drift collapse"
    );
    let hw = hardware();
    let decision = dispatch(&input, &hw, &c);
    assert_eq!(
        decision.route,
        Route::IltCsir(IltSampler::A),
        "{decision:?}"
    );

    let out = infer(&input, &hw, &c).unwrap();
    let res = out.result();
    let names = &res.param_names;
    // Zero wall divergences, finite gradients.
    assert_eq!(res.diagnostics.divergences, 0, "wall divergences");
    let red = plan.reduced();
    let mut grad = vec![0.0; red.dim()];
    let lp = red.eval_log_density_grad(&res.mean, &mut grad).unwrap();
    assert!(
        lp.is_finite() && grad.iter().all(|g| g.is_finite()),
        "finite gradient at the mean"
    );
    // R-hat on globals.
    let rhat = res.diagnostics.rhat.unwrap();
    assert!(rhat < 1.05, "R-hat on globals {rhat}");
    // beta recovery: each coefficient's posterior covers the truth within 3.5 sd.
    let idx = |name: &str| {
        names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{name} in {names:?}"))
    };
    for (k, &b) in TRUTH.beta.iter().enumerate() {
        let j = idx(&format!("beta[{}]", k + 1));
        let col: Vec<f64> = res.draws.iter().map(|x| x[j]).collect();
        let (m, s) = mean_sd(&col);
        assert!(
            (m - b).abs() < 3.5 * s + 0.05,
            "beta[{}]: {m} +- {s} vs {b}",
            k + 1
        );
    }
    // Back-sampling restores the eliminated drift latents u_i1 (z[1, i]).
    assert_eq!(res.full_draws.len(), res.draws.len());
    let orig = plan.original();
    let orig_names = orig.coord_names();
    let z1: Vec<usize> = orig_names
        .iter()
        .enumerate()
        .filter(|(_, n)| (0..n_person).any(|i| **n == format!("z[{}]", 3 * i + 1)))
        .map(|(k, _)| k)
        .collect();
    assert_eq!(z1.len(), n_person, "{orig_names:?}");
    for full in res
        .full_draws
        .iter()
        .step_by(res.full_draws.len().div_ceil(50).max(1))
    {
        assert_eq!(full.len(), 3 * n_person + 11);
        assert!(
            orig.eval_log_density(full).unwrap().is_finite(),
            "back-sampled draw in support"
        );
    }
    // The drift latents are restored with a non-degenerate posterior spread.
    let col: Vec<f64> = res.full_draws.iter().map(|x| x[z1[0]]).collect();
    let (_, s) = mean_sd(&col);
    assert!(s > 0.05 && s.is_finite(), "u_11 posterior sd {s}");
    let _ = Arc::clone(plan);
}
