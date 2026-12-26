//! Feynman-PoE-Bridge (N5) and `MegaKernel` Surrogate-SMC (N3): unbiased `Z`, higher CESS /
//! fewer exact evaluations than plain IS / SMC.

#![allow(clippy::cast_precision_loss)]

mod common;

use common::RELEASE;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;
use numenomics_core::special::{HALF_LN_2PI, lgamma};
use numenomics_vnext::VNextError;
use numenomics_vnext::sampling::{self, StreamTag};
use numenomics_vnext::target::{Counted, EvalCounter, FnTarget, Target};
use numenomics_vnext::tce::pathfinder::{PathfinderConfig, pathfinder};
use numenomics_vnext::tce::poe::{
    PoeError, PoeModel, TExpert, feynman_log_norm, fit_poe, fitting_locations, poe_bridge_is,
};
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
    let poe = poe_bridge_is(&t, &model, n, 3).unwrap();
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

/// `int_0^1 f(alpha) d alpha` by the midpoint rule after `alpha = (1 - cos(pi u)) / 2`,
/// which smooths the `alpha^{nu - 1}` endpoint behaviour of Feynman integrands.
fn integrate_unit(f: impl Fn(f64) -> f64) -> f64 {
    const CELLS: usize = 20_000;
    let pi = std::f64::consts::PI;
    (0..CELLS)
        .map(|i| {
            let u = (i as f64 + 0.5) / CELLS as f64;
            let alpha = 0.5 * (1.0 - (pi * u).cos());
            f(alpha) * 0.5 * pi * (pi * u).sin()
        })
        .sum::<f64>()
        / CELLS as f64
}

/// Two experts in `d = 2` with `nu = (2.5, 1.5)`.
fn two_experts() -> PoeModel {
    PoeModel {
        experts: vec![
            TExpert {
                mu: vec![0.0, 0.0],
                p: vec![1.0, 0.3, 0.3, 2.0],
                n: 3.0,
            },
            TExpert {
                mu: vec![1.0, -1.0],
                p: vec![0.5, 0.0, 0.0, 0.5],
                n: 1.0,
            },
        ],
    }
}

/// `A_k(theta) = 1 + (theta - mu)^T P (theta - mu) / n`, computed independently of `poe.rs`.
fn expert_scale(e: &TExpert, theta: &[f64]) -> f64 {
    let dx = [theta[0] - e.mu[0], theta[1] - e.mu[1]];
    let q: f64 = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| dx[i] * e.p[i * 2 + j] * dx[j])
        .sum();
    1.0 + q / e.n
}

/// pudding `Phase3Pilot.feynman_poe_dirichlet_norm_two`:
/// `Gamma(nu1 + nu2) / (Gamma(nu1) Gamma(nu2)) int_0^1 alpha^{nu1-1} (1-alpha)^{nu2-1}
/// A1^nu1 A2^nu2 / (alpha A1 + (1-alpha) A2)^{nu1+nu2} d alpha = 1`.
#[test]
fn feynman_two_expert_normalization_identity() {
    for &(nu1, nu2, a1, a2) in &[
        (1.0, 1.0, 1.0, 1.0),
        (2.5, 1.5, 1.3, 7.0),
        (1.5, 4.0, 40.0, 1.1),
        (3.0, 3.0, 1.0, 250.0),
        (0.75, 2.0, 2.0, 5.0),
    ] {
        let log_norm = feynman_log_norm(&[nu1, nu2]);
        let z = integrate_unit(|al: f64| {
            (log_norm
                + (nu1 - 1.0) * al.ln()
                + (nu2 - 1.0) * (1.0 - al).ln()
                + nu1 * f64::ln(a1)
                + nu2 * f64::ln(a2)
                - (nu1 + nu2) * (al * a1 + (1.0 - al) * a2).ln())
            .exp()
        });
        assert!(
            (z - 1.0).abs() < 1e-7,
            "nu = ({nu1}, {nu2}), A = ({a1}, {a2}): {z}"
        );
    }
    // The model's own conditional density integrates to one at near and far theta.
    let model = two_experts();
    for theta in [[0.3, 0.2], [4.0, -3.0], [-25.0, 40.0]] {
        let z = integrate_unit(|al| model.log_alpha_conditional(&theta, &[al, 1.0 - al]).exp());
        assert!((z - 1.0).abs() < 1e-7, "theta = {theta:?}: {z}");
    }
}

#[test]
fn two_expert_mobius_beta_sampler_matches_exact_moments() {
    let model = two_experts();
    let (nu1, nu2) = (2.5, 1.5);
    let s = nu1 + nu2;
    let n = if RELEASE { 200_000 } else { 40_000 };
    for (lane, theta) in [[0.3, 0.2], [4.0, -3.0]].iter().enumerate() {
        let (a1, a2) = (
            expert_scale(&model.experts[0], theta),
            expert_scale(&model.experts[1], theta),
        );
        let mut rng = sampling::stream(13, PhaseDomain::Production, lane as u64, StreamTag::Fit, 0);
        let mut alphas = Vec::with_capacity(n);
        let mut ts = Vec::with_capacity(n);
        for _ in 0..n {
            let alpha = model.sample_alpha_given_theta(&mut rng, theta).unwrap();
            assert_eq!(alpha.len(), 2);
            assert!((alpha[0] + alpha[1] - 1.0).abs() <= 4.0 * f64::EPSILON);
            ts.push(alpha[0] * a1 / (alpha[0] * a1 + alpha[1] * a2));
            alphas.push(alpha[0]);
        }
        // Möbius image is exactly Beta(nu1, nu2).
        let (mean_t, var_t) = (
            numenomics_vnext::num::mean(&ts),
            numenomics_vnext::num::variance(&ts),
        );
        let exact_mean = nu1 / s;
        let exact_var = nu1 * nu2 / (s * s * (s + 1.0));
        let se = (exact_var / n as f64).sqrt();
        assert!(
            (mean_t - exact_mean).abs() < 4.0 * se,
            "E[t] {mean_t} vs {exact_mean}"
        );
        // Beta kurtosis is below 3, so Var(sample variance) <= 2 var^2 / n.
        let se_var = exact_var * (2.0 / n as f64).sqrt();
        assert!(
            (var_t - exact_var).abs() < 4.0 * se_var,
            "Var[t] {var_t} vs {exact_var}"
        );
        // alpha itself matches the closed-form conditional density by quadrature.
        let exact_alpha =
            integrate_unit(|al| al * model.log_alpha_conditional(theta, &[al, 1.0 - al]).exp());
        let mean_alpha = numenomics_vnext::num::mean(&alphas);
        let se_alpha = (numenomics_vnext::num::variance(&alphas) / n as f64).sqrt();
        assert!(
            (mean_alpha - exact_alpha).abs() < 4.0 * se_alpha,
            "E[alpha] {mean_alpha} vs {exact_alpha}"
        );
    }
}

#[test]
fn poe_failures_are_explicit_and_distinct_from_zero_weight() {
    let model = two_experts();
    let theta = [0.3, 0.2];
    let alpha = [0.4, 0.6];
    // Zero-weight region: a legitimate `-inf`, not an error.
    assert_eq!(
        model.log_weight(f64::NEG_INFINITY, &theta, &alpha),
        Ok(f64::NEG_INFINITY)
    );
    assert!(model.log_weight(-1.0, &theta, &alpha).unwrap().is_finite());
    // Singular sum_k alpha_k P_k / n_k: Cholesky failure.
    let singular = PoeModel {
        experts: vec![TExpert {
            mu: vec![0.0, 0.0],
            p: vec![0.0; 4],
            n: 3.0,
        }],
    };
    assert_eq!(
        singular.conditional(&[1.0]).unwrap_err(),
        PoeError::SingularPrecision
    );
    assert_eq!(
        singular.log_weight(0.0, &theta, &[1.0]),
        Err(PoeError::SingularPrecision)
    );
    // Improper Feynman mixture: 2S - d = n = -0.5 <= 0.
    let improper = PoeModel {
        experts: vec![TExpert {
            mu: vec![0.0, 0.0],
            p: vec![1.0, 0.0, 0.0, 1.0],
            n: -0.5,
        }],
    };
    assert!(matches!(
        improper.conditional(&[1.0]),
        Err(PoeError::NonPositiveDof { nu_t }) if (nu_t + 0.5).abs() < 1e-12
    ));
    assert_eq!(
        PoeModel { experts: vec![] }.conditional(&[]).unwrap_err(),
        PoeError::NoExperts
    );
    // A_k(theta) undefined: the alpha | theta sampler refuses instead of returning NaN weights.
    let mut rng = sampling::stream(5, PhaseDomain::Production, 0, StreamTag::Fit, 0);
    assert!(matches!(
        model.sample_alpha_given_theta(&mut rng, &[f64::NAN, 0.0]),
        Err(PoeError::NonFiniteScale { .. })
    ));
    // The bridge IS run surfaces structural failures as a typed error.
    let t = mvt();
    let flat = PoeModel {
        experts: vec![TExpert {
            mu: vec![0.0; 3],
            p: vec![0.0; 9],
            n: 3.0,
        }],
    };
    assert_eq!(
        poe_bridge_is(&t, &flat, 8, 1).unwrap_err(),
        VNextError::Poe(PoeError::SingularPrecision)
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
    let lz_plain = numenomics_core::special::log_sum_exp(&lzs) - (islands as f64).ln();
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
