//! Finite-difference gradient verification for EVERY target in all 5 suites.

use paper_evals::Suite;
use paper_evals::suites::build_targets;

#[test]
fn verify_suite_counts_and_locked_ood_tags() {
    let all = build_targets(None);
    assert_eq!(all.len(), 24, "Expected 24 total targets across 5 suites");
    assert_eq!(build_targets(Some(Suite::NutsHmc)).len(), 4);
    assert_eq!(build_targets(Some(Suite::Nutpie)).len(), 3);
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
