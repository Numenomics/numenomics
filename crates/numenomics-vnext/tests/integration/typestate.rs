//! Result typestate: budget exhaustion yields `Incomplete`; `FastApprox` always reports
//! `var_log_w` and is `Unverifiable` at `k_hat >= 1/2`; simulators require the SBI entry.

#![allow(clippy::cast_precision_loss)]

use super::common;
use std::sync::Arc;

use common::{contract, hardware};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_vnext::laws::DiscrepancyVerdict;
use numenomics_vnext::num::HALF_LN_2PI;
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::types::{InferenceOutcome, ModelInput, Route, SimulatorModel};
use numenomics_vnext::{UserContract, VNextError, dispatch, infer, infer_fast_approx};

fn gaussian(d: usize) -> Arc<dyn Target> {
    let lp = move |x: &[f64]| -0.5 * x.iter().map(|v| v * v).sum::<f64>() - d as f64 * HALF_LN_2PI;
    let g = move |x: &[f64], gr: &mut [f64]| {
        for (o, v) in gr.iter_mut().zip(x) {
            *o = -v;
        }
        -0.5 * x.iter().map(|v| v * v).sum::<f64>() - d as f64 * HALF_LN_2PI
    };
    Arc::new(FnTarget::new(d, lp, g).with_normalization(NormalizationProvenance::Exact))
}

/// Product of `d` Student-t(1.5) marginals with unit scale (heavy tails, `k_hat > 1/2`).
fn heavy(d: usize) -> Arc<dyn Target> {
    let nu = 1.5;
    let lp = move |x: &[f64]| {
        x.iter()
            .map(|v| -(nu + 1.0) / 2.0 * (1.0 + v * v / nu).ln())
            .sum::<f64>()
    };
    let g = move |x: &[f64], gr: &mut [f64]| {
        for (o, v) in gr.iter_mut().zip(x) {
            *o = -(nu + 1.0) * v / (nu + v * v);
        }
        x.iter()
            .map(|v| -(nu + 1.0) / 2.0 * (1.0 + v * v / nu).ln())
            .sum::<f64>()
    };
    Arc::new(FnTarget::new(d, lp, g))
}

#[test]
fn budget_exhaustion_yields_incomplete() {
    // 20-D at n_req = 400: stationary ESS alone needs far more than 3000 gradients.
    let input = ModelInput::Opaque(gaussian(20));
    let c = UserContract {
        budget_evals: 3_000,
        epsilon: 0.05,
        ..contract(5)
    };
    let out = infer(&input, &hardware(), &c).unwrap();
    let InferenceOutcome::Incomplete(inc) = out else {
        panic!("expected Incomplete under a 3000-evaluation budget");
    };
    assert_ne!(inc.unresolved_claims.len(), 0);
    assert_eq!(inc.partial.route, Route::Tce);
    // The budget is honoured up to one in-flight batch of work.
    let used = inc.partial.diagnostics.n_evals;
    assert!(
        used <= 2 * c.budget_evals as u64,
        "used {used} evaluations of {}",
        c.budget_evals
    );
}

#[test]
fn ample_budget_completes_on_a_gaussian() {
    let input = ModelInput::Opaque(gaussian(3));
    let out = infer(&input, &hardware(), &contract(6)).unwrap();
    assert!(
        out.is_completed(),
        "{:?}",
        match &out {
            InferenceOutcome::Incomplete(i) => i.unresolved_claims.clone(),
            InferenceOutcome::Completed(_) => vec![],
        }
    );
    let r = out.result();
    for m in &r.mean {
        assert!(m.abs() < 0.35, "mean {m}");
    }
}

#[test]
fn fast_approx_reports_var_log_w_and_unverifiable_on_heavy_tails() {
    let c = contract(7);
    let ok = infer_fast_approx(&ModelInput::Opaque(gaussian(3)), &hardware(), &c).unwrap();
    assert!(
        ok.var_log_w().is_finite() && ok.var_log_w() < 1e-2,
        "var_log_w {}",
        ok.var_log_w()
    );
    assert!(
        matches!(ok.report.verdict, DiscrepancyVerdict::Verified),
        "{:?}",
        ok.report
    );
    // Heavy tails: S = 10 n_req = 4000 draws so the Pareto tail fit sees the weight tail.
    let c_heavy = UserContract {
        epsilon: 0.05,
        ..contract(7)
    };
    let bad = infer_fast_approx(&ModelInput::Opaque(heavy(3)), &hardware(), &c_heavy).unwrap();
    assert!(bad.var_log_w() > 0.0);
    let k = bad.report.k_hat;
    assert!(
        k.is_some_and(|k| k >= bad.report.k_threshold),
        "k_hat {k:?} below {}",
        bad.report.k_threshold
    );
    assert!(
        matches!(bad.report.verdict, DiscrepancyVerdict::Unverifiable { .. }),
        "k_hat {k:?}: {:?}",
        bad.report.verdict
    );
}

#[test]
fn simulator_requires_sbi() {
    let sim = SimulatorModel {
        simulate: Arc::new(|th: &[f64], rng: &mut numenomics_core::rng::Substream| {
            vec![th[0] + rng.normal_f64()]
        }),
        prior: Arc::new(GaussianProposal::isotropic(vec![0.0], 1.0)),
        y_obs: vec![0.3],
        n_simulations: 64,
    };
    let input = ModelInput::Simulator(sim);
    assert_eq!(
        dispatch(&input, &hardware(), &contract(1)).route,
        Route::Sbi
    );
    assert!(matches!(
        infer(&input, &hardware(), &contract(1)),
        Err(VNextError::SimulatorRequiresSbi)
    ));
}
