//! Feynman-PoE-Bridge (N5) and `MegaKernel` Surrogate-SMC (N3): unbiased `Z`, higher CESS /
//! fewer exact evaluations than plain IS / SMC.

#![allow(clippy::cast_precision_loss)]

mod common;

use common::RELEASE;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_vnext::num::{HALF_LN_2PI, lgamma};
use numenomics_vnext::target::{Counted, EvalCounter, FnTarget, Target};
use numenomics_vnext::tce::pathfinder::{PathfinderConfig, pathfinder};
use numenomics_vnext::tce::poe::{fit_poe, fitting_locations, poe_bridge_is};
use numenomics_vnext::tce::proposal::{GaussianProposal, StudentTProposal};
use numenomics_vnext::tce::smc::{SmcSettings, depth1_is, smc_pass};
use numenomics_vnext::tce::surrogate::surrogate_smc;

/// Correlated multivariate t (d = 3, nu = 4) scaled by `e^{0.7}`: `ln Z = 0.7`.
fn mvt() -> impl Target {
    const LZ: f64 = 0.7;
    const NU: f64 = 4.0;
    // Precision P = [[2, .6, 0], [.6, 1, .3], [0, .3, .5]], location m.
    const P: [f64; 9] = [2.0, 0.6, 0.0, 0.6, 1.0, 0.3, 0.0, 0.3, 0.5];
    const M: [f64; 3] = [1.0, -0.5, 2.0];
    let det: f64 = 2.0 * (1.0 * 0.5 - 0.09) - 0.6 * (0.6 * 0.5);
    let d = 3.0;
    let lnorm =
        lgamma(0.5 * NU + 0.5 * d) - lgamma(NU / 2.0) - 0.5 * d * (NU * std::f64::consts::PI).ln()
            + 0.5 * det.ln();
    let q = |x: &[f64]| {
        let dx = [x[0] - M[0], x[1] - M[1], x[2] - M[2]];
        let mut s = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                s += dx[i] * P[i * 3 + j] * dx[j];
            }
        }
        (s, dx)
    };
    let lp = move |x: &[f64]| {
        let (s, _) = q(x);
        LZ + lnorm - (0.5 * NU + 0.5 * d) * (1.0 + s / NU).ln()
    };
    let g = move |x: &[f64], gr: &mut [f64]| {
        let (s, dx) = q(x);
        let f = (NU + d) / (NU + s);
        for i in 0..3 {
            gr[i] = -f * (0..3).map(|j| P[i * 3 + j] * dx[j]).sum::<f64>();
        }
        LZ + lnorm - (0.5 * NU + 0.5 * d) * (1.0 + s / NU).ln()
    };
    FnTarget::new(3, lp, g).with_normalization(NormalizationProvenance::Exact)
}

#[test]
fn poe_bridge_is_unbiased_and_beats_gaussian_is() {
    let t = mvt();
    let pf = pathfinder(
        &t,
        None,
        &PathfinderConfig {
            max_evals: 20_000,
            seed: 1,
            alpha: 0.05,
        },
    )
    .unwrap();
    // Fitting locations from a heavy-tailed inflation of the Laplace approximation.
    let wide = StudentTProposal::new(pf.q.clone(), 3.0);
    let xs = fitting_locations(&wide, 400, 2);
    let model = fit_poe(&t, &xs).unwrap();
    assert!(
        model.experts[0].n > 2.0 && model.experts[0].n < 8.0,
        "fitted dof {}",
        model.experts[0].n
    );
    let n = if RELEASE { 20_000 } else { 4_000 };
    let poe = poe_bridge_is(&t, &model, n, 3);
    let gauss = depth1_is(&t, &pf.q, n, 3);
    assert!(
        (poe.log_z - 0.7).abs() < 4.0 * poe.log_z_se.max(1e-4) + 1e-3,
        "PoE ln Z {} +- {}",
        poe.log_z,
        poe.log_z_se
    );
    let cess_poe = poe.ess / n as f64;
    let cess_gauss = gauss.ess / n as f64;
    assert!(cess_poe > 0.9, "PoE ESS fraction {cess_poe}");
    assert!(
        cess_poe > cess_gauss,
        "PoE {cess_poe} vs Gaussian IS {cess_gauss}"
    );
}

/// Banana: `x1 ~ N(0, 2^2)`, `x2 | x1 ~ N(b (x1^2 - 4), 1)`, scaled by `e^{-1.2}`.
fn banana() -> impl Target {
    const LZ: f64 = -1.2;
    const B: f64 = 0.3;
    let lp = |x: &[f64]| {
        let m = B * (x[0] * x[0] - 4.0);
        LZ - 0.5 * (x[0] / 2.0).powi(2) - 2f64.ln() - 0.5 * (x[1] - m).powi(2) - 2.0 * HALF_LN_2PI
    };
    let g = |x: &[f64], gr: &mut [f64]| {
        let m = B * (x[0] * x[0] - 4.0);
        let r = x[1] - m;
        gr[0] = -x[0] / 4.0 + r * 2.0 * B * x[0];
        gr[1] = -r;
        LZ - 0.5 * (x[0] / 2.0).powi(2) - 2f64.ln() - 0.5 * r * r - 2.0 * HALF_LN_2PI
    };
    FnTarget::new(2, lp, g).with_normalization(NormalizationProvenance::Exact)
}

#[test]
fn surrogate_smc_unbiased_with_fewer_exact_evaluations() {
    let t = banana();
    let q0 = GaussianProposal::isotropic(vec![0.0, 0.0], 3.0);
    let settings = SmcSettings {
        lanes: 16,
        steps_per_lane: if RELEASE { 64 } else { 16 },
        cess_fraction: 0.5,
        seed: 9,
        max_evals: 50_000_000,
    };
    let islands = if RELEASE { 8 } else { 4 };
    let (lz_sur, runs) = surrogate_smc(&t, &q0, &settings, 5, islands);
    let exact_sur: u64 = runs.iter().map(|r| r.exact_evals).sum();
    // Plain SMC with the same ladder law and particle budget.
    let counter = EvalCounter::new();
    let ct = Counted::new(&t, &counter);
    let (frozen, _) = smc_pass(&ct, &q0, &settings, None, 0);
    let before = counter.total();
    let lzs: Vec<f64> = (0..islands)
        .map(|i| {
            smc_pass(&ct, &q0, &settings, Some(&frozen), i as u64 + 1)
                .1
                .log_z
        })
        .collect();
    let exact_plain = counter.total() - before;
    let lz_plain = numenomics_vnext::num::logsumexp(&lzs) - (islands as f64).ln();
    assert!((lz_sur - -1.2).abs() < 0.15, "surrogate ln Z {lz_sur}");
    assert!((lz_plain - -1.2).abs() < 0.15, "plain ln Z {lz_plain}");
    // Delayed acceptance needs one exact evaluation per mutation instead of one per leapfrog
    // step: at least a 1.5x saving at this trajectory length.
    assert!(
        3 * exact_sur < 2 * exact_plain,
        "exact evaluations: surrogate {exact_sur} vs plain {exact_plain}"
    );
    assert!(runs.iter().all(|r| r.completed));
    let acc =
        runs[0].stages.iter().map(|s| s.accept_rate).sum::<f64>() / runs[0].stages.len() as f64;
    assert!(acc > 0.2, "second-stage acceptance {acc}");
}
