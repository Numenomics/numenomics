//! Finite-difference gradient verification for EVERY target in all 5 suites.

use paper_evals::Suite;
use paper_evals::suites::build_targets;

#[test]
fn verify_suite_counts_and_locked_ood_tags() {
    let all = build_targets(None);
    assert_eq!(all.len(), 24, "Expected 24 total targets across 5 suites");
    assert_eq!(build_targets(Some(Suite::NutsHmc)).len(), 4);
    assert_eq!(build_targets(Some(Suite::ChallengingGeometries)).len(), 3);
    assert_eq!(build_targets(Some(Suite::Pathfinder)).len(), 4);
    assert_eq!(build_targets(Some(Suite::BayesflowSbi)).len(), 5);
    assert_eq!(build_targets(Some(Suite::OodHeldout)).len(), 8);

    for t in &all {
        if t.suite() == Suite::OodHeldout {
            assert!(
                t.locked_ood(),
                "OOD target {} must have locked_ood=true",
                t.name()
            );
        } else {
            assert!(
                !t.locked_ood(),
                "Non-OOD target {} must have locked_ood=false",
                t.name()
            );
        }
    }
}

#[test]
fn suite_rename_keeps_nutpie_alias_and_honest_method_labels() {
    use paper_evals::runners::methods_for_suite;

    assert_eq!(Suite::parse("nutpie"), Some(Suite::ChallengingGeometries));
    assert_eq!(
        Suite::parse("challenging_geometries"),
        Some(Suite::ChallengingGeometries)
    );
    assert_eq!(
        Suite::ChallengingGeometries.as_str(),
        "challenging_geometries"
    );
    let legacy: Suite = serde_json::from_str("\"nutpie\"").expect("legacy suite alias");
    assert_eq!(legacy, Suite::ChallengingGeometries);
    assert_eq!(
        serde_json::to_string(&Suite::ChallengingGeometries).expect("serialize"),
        "\"challenging_geometries\""
    );
    for suite in Suite::all() {
        for method in methods_for_suite(suite) {
            assert!(
                !matches!(*method, "Nutpie" | "Plain_NUTS" | "MultiPathfinder"),
                "suite {} still uses misleading baseline label {method}",
                suite.as_str()
            );
        }
    }
}

#[test]
fn verify_exact_gradients_against_finite_differences() {
    let targets = build_targets(None);
    let eps = 1e-6_f64;

    for target in &targets {
        let d = target.dim();
        let base = target.test_point();
        assert_eq!(base.len(), d);

        let perturbed: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(j, &v)| v + 0.13 * (((j % 5) as f64) - 2.0))
            .collect();

        for (pt_idx, x0) in [&base, &perturbed].into_iter().enumerate() {
            let mut grad = vec![0.0; d];
            let lp = target.log_density_grad(x0, &mut grad);
            assert!(
                lp.is_finite(),
                "target={} pt={pt_idx}: log_density not finite ({lp})",
                target.name()
            );

            let mut x_plus = x0.clone();
            let mut x_minus = x0.clone();
            for j in 0..d {
                x_plus[j] = x0[j] + eps;
                x_minus[j] = x0[j] - eps;
                let lp_p = target.log_density(&x_plus);
                let lp_m = target.log_density(&x_minus);
                x_plus[j] = x0[j];
                x_minus[j] = x0[j];

                let fd = (lp_p - lp_m) / (2.0 * eps);
                let err = (grad[j] - fd).abs();
                let tol = 1e-4 * (1.0 + grad[j].abs().max(fd.abs()));
                assert!(
                    err <= tol,
                    "target={} pt={pt_idx} coord={j}: analytic={} fd={} err={} tol={}",
                    target.name(),
                    grad[j],
                    fd,
                    err,
                    tol
                );
            }
        }
    }
}

fn check_fd_coords(target: &dyn paper_evals::EvalTarget, x0: &[f64], coords: &[usize], eps: f64) {
    let d = target.dim();
    let mut grad = vec![0.0; d];
    let lp = target.log_density_grad(x0, &mut grad);
    assert!(lp.is_finite(), "{}: lp not finite ({lp})", target.name());

    let mut x_plus = x0.to_vec();
    let mut x_minus = x0.to_vec();
    for &j in coords {
        x_plus[j] = x0[j] + eps;
        x_minus[j] = x0[j] - eps;
        let lp_p = target.log_density(&x_plus);
        let lp_m = target.log_density(&x_minus);
        x_plus[j] = x0[j];
        x_minus[j] = x0[j];
        let fd = (lp_p - lp_m) / (2.0 * eps);
        let err = (grad[j] - fd).abs();
        let tol = 1e-4 * (1.0 + grad[j].abs().max(fd.abs()));
        assert!(
            err <= tol,
            "{} extreme coord={j}: analytic={} fd={} err={} tol={}",
            target.name(),
            grad[j],
            fd,
            err,
            tol
        );
    }
}

#[test]
fn s1_extreme_coordinate_gradients() {
    let all = build_targets(None);
    let poisson = all
        .iter()
        .find(|t| t.name() == "ood_crossed_re_poisson")
        .unwrap();
    let mut x_p = poisson.test_point();
    x_p[0] = -25.0;
    check_fd_coords(poisson.as_ref(), &x_p, &[0, 1, 2, 3, 4], 1e-5);

    let sv = all
        .iter()
        .find(|t| t.name() == "hg14_stochastic_vol")
        .unwrap();
    let mut x_sv = sv.test_point();
    x_sv[1] = 15.0;
    check_fd_coords(sv.as_ref(), &x_sv, &[0, 1, 2, 3], 1e-5);

    let gp = all
        .iter()
        .find(|t| t.name() == "ood_periodic_gp_timeseries")
        .unwrap();
    let mut x_gp = gp.test_point();
    x_gp[1] = -10.0;
    x_gp[2] = -8.0;
    check_fd_coords(gp.as_ref(), &x_gp, &[0, 1, 2, 3], 1e-5);
}

#[test]
fn s2_sbi_simulator_priors_match_target_coordinates() {
    use numenomics_core::rng::{PhaseDomain, Substream};
    let sbi_targets = build_targets(Some(Suite::BayesflowSbi));
    for t in &sbi_targets {
        let sim = t.simulator().expect("SBI target must have simulator");
        assert_eq!(sim.prior.dim(), t.dim());
        let mut rng = Substream::new(0x1234, PhaseDomain::Pilot, 0, 1);
        for _ in 0..16 {
            let u = sim.prior.sample(&mut rng);
            assert_eq!(u.len(), t.dim());
            assert!(u.iter().all(|v| v.is_finite()));
            let lp_prior = sim.prior.log_prob(&u);
            assert!(lp_prior.is_finite());
            let mut g_prior = vec![0.0; t.dim()];
            let lp_prior_g = sim.prior.log_prob_grad(&u, &mut g_prior);
            assert!((lp_prior - lp_prior_g).abs() < 1e-12);
            // Target log_density must be finite at prior draws
            assert!(t.log_density(&u).is_finite());
            let y = (sim.simulate)(&u, &mut rng);
            assert_eq!(y.len(), sim.y_obs.len());
            assert!(y.iter().all(|v| v.is_finite()));
        }
    }

    // Specifically verify Bernoulli GLM AR(1) prior correlation
    let glm = sbi_targets
        .iter()
        .find(|t| t.name() == "sbibm_bernoulli_glm")
        .unwrap();
    let sim = glm.simulator().unwrap();
    let mut rng = Substream::new(0x5678, PhaseDomain::Pilot, 0, 2);
    let mut sum_prod = 0.0;
    let n = 500;
    for _ in 0..n {
        let th = sim.prior.sample(&mut rng);
        sum_prod += th[0] * th[1];
    }
    let cov01 = sum_prod / (n as f64);
    // Theoretical Cov(th[0], th[1]) = rho * Var(th[0]) = 0.9 * 4.0 = 3.6
    assert!(
        cov01 > 2.5,
        "Bernoulli GLM prior must be AR(1) correlated, got cov01={cov01}"
    );
}

#[test]
fn s3_two_moons_exact_likelihood_at_reflection_point() {
    let sbi_targets = build_targets(Some(Suite::BayesflowSbi));
    let moons = sbi_targets
        .iter()
        .find(|t| t.name() == "sbibm_two_moons")
        .unwrap();
    let theta = 0.106066_f64;
    let u = 2.0 * theta.atanh();
    let lp = moons.log_density(&[u, u]);
    // At theta=(0.106066, 0.106066), y0 = -0.10, y1 = 0.0 -> r_signed = -0.10.
    // Exact normalized simulator log-likelihood is -ln(pi) - ln(0.01) - 0.5*ln(2*pi) - 0.5*((-0.2)/0.01)^2 - ln(0.1)
    // plus logistic box Jacobian 2 * ln((1 - theta^2)/2? no: 2 * ln(2 * 0.25 * (1 - theta^2))).
    let sigma_r = 0.01_f64;
    let y0 = 2.0 * theta / std::f64::consts::SQRT_2 - 0.25;
    let r_abs = y0.abs();
    let r_signed = -r_abs;
    let diff = (r_signed - 0.1) / sigma_r;
    let expected_lik = -std::f64::consts::PI.ln()
        - sigma_r.ln()
        - 0.5 * (2.0 * std::f64::consts::PI).ln()
        - 0.5 * diff * diff
        - r_abs.ln();
    let s = 0.5 * (1.0 + theta);
    let log_jac = 2.0 * (2.0_f64.ln() + s.ln() + (1.0 - s).ln());
    let expected = expected_lik + log_jac;
    assert!(
        (lp - expected).abs() < 1e-10,
        "got lp={lp}, expected={expected}"
    );
}

#[test]
fn s4_sir_simulator_uncensored_gaussian() {
    use numenomics_core::rng::{PhaseDomain, Substream};
    let sbi_targets = build_targets(Some(Suite::BayesflowSbi));
    let sir = sbi_targets
        .iter()
        .find(|t| t.name() == "sbibm_sir_epidemic")
        .unwrap();
    let sim = sir.simulator().unwrap();
    // At very small beta = exp(-10), I(t) ~ 1, so with sigma=25 Gaussian noise MUST produce negative values
    let mut rng = Substream::new(0x9999, PhaseDomain::Pilot, 0, 3);
    let mut saw_negative = false;
    for _ in 0..20 {
        let y = (sim.simulate)(&[-10.0, 0.125_f64.ln()], &mut rng);
        if y.iter().any(|&v| v < 0.0) {
            saw_negative = true;
            break;
        }
    }
    assert!(
        saw_negative,
        "SIR simulator must use uncensored Gaussian noise (matching exact likelihood)"
    );
}

#[test]
fn s5_gaussian_mixture_reference_sd_2d_quadrature() {
    // Verify reference SD of SbibmGaussianMixture in u-space via 2D midpoint quadrature
    let sbi_targets = build_targets(Some(Suite::BayesflowSbi));
    let gm = sbi_targets
        .iter()
        .find(|t| t.name() == "sbibm_gaussian_mixture")
        .unwrap();
    let (_, ref_sd) = gm.ref_moments().unwrap();

    let n = 1000usize;
    let lo = -4.0_f64;
    let hi = 4.0_f64;
    let h = (hi - lo) / (n as f64);
    let mut z = 0.0_f64;
    let mut m2 = 0.0_f64;
    for i in 0..n {
        let u0 = lo + (i as f64 + 0.5) * h;
        for j in 0..n {
            let u1 = lo + (j as f64 + 0.5) * h;
            let w = gm.log_density(&[u0, u1]).exp();
            z += w;
            m2 += u0 * u0 * w;
        }
    }
    let quad_sd = (m2 / z).sqrt();
    assert!(
        (ref_sd[0] - quad_sd).abs() < 1e-6,
        "ref_sd={} quad_sd={quad_sd}",
        ref_sd[0]
    );
}

#[test]
fn s6_nan_moments_and_infinite_rhat_propagate() {
    use paper_evals::{compute_moment_errors, compute_rhat_ess};

    let nan_draws = vec![vec![f64::NAN, 1.0], vec![f64::NAN, 2.0]];
    let (me, se) = compute_moment_errors(&nan_draws, &[0.0, 0.0], &[1.0, 1.0]);
    assert!(me.unwrap().is_nan(), "NaN draws must produce NaN mean_err");
    assert!(se.unwrap().is_nan(), "NaN draws must produce NaN sd_err");

    // Chain 0 vs Chain 1 with constant coordinate 0 -> infinite R-hat
    let c0: Vec<Vec<f64>> = (0..16).map(|i| vec![0.0, (i as f64) * 0.1]).collect();
    let c1: Vec<Vec<f64>> = (0..16).map(|i| vec![1.0, (i as f64) * 0.1]).collect();
    let (max_rhat, _) = compute_rhat_ess(&[c0, c1], 2);
    assert!(
        max_rhat.unwrap().is_infinite(),
        "Constant divergent coordinate must propagate infinite R-hat, got {:?}",
        max_rhat
    );
}

#[test]
fn s7_invalid_importance_weights_rejected() {
    use paper_evals::runners::importance_resample;

    let draws = vec![vec![0.0]; 4];
    assert!(importance_resample(&draws, &[f64::NEG_INFINITY; 4], 1).is_err());
    assert!(importance_resample(&draws, &[0.0, f64::NAN, 0.0, 0.0], 1).is_err());
    assert!(importance_resample(&draws, &[0.0, f64::INFINITY, 0.0, 0.0], 1).is_err());
    let ok = importance_resample(&draws, &[0.0; 4], 1).unwrap();
    assert!((ok.1 - 4.0).abs() < 1e-12);
}

#[test]
fn s8_gaussian_marginals_flag_only_on_gaussian_targets() {
    let all = build_targets(None);
    for t in &all {
        if t.name() == "hg14_mvn_250d" || t.name() == "nutpie_low_rank_aniso_50d" {
            assert!(
                t.has_gaussian_marginals(),
                "{} should be Gaussian",
                t.name()
            );
        } else {
            assert!(
                !t.has_gaussian_marginals(),
                "{} should not use Gaussian-proxy W1",
                t.name()
            );
        }
    }
}

#[test]
fn s10_periodic_gp_extreme_hyperparam_gradients() {
    let ood = build_targets(Some(Suite::OodHeldout));
    let gp = ood
        .iter()
        .find(|t| t.name() == "ood_periodic_gp_timeseries")
        .unwrap();
    let h = 1e-5;
    for coord in [1usize, 2] {
        let mut x = vec![0.1; gp.dim()];
        x[coord] = 5.0;
        let mut grad = vec![0.0; gp.dim()];
        let _ = gp.log_density_grad(&x, &mut grad);
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[coord] += h;
        xm[coord] -= h;
        let fd = (gp.log_density(&xp) - gp.log_density(&xm)) / (2.0 * h);
        let rel = (grad[coord] - fd).abs() / (1.0 + fd.abs());
        assert!(
            rel < 1e-5,
            "ood_periodic_gp_timeseries coord {coord}: analytic={} vs fd={} (rel={rel})",
            grad[coord],
            fd
        );
    }
}
