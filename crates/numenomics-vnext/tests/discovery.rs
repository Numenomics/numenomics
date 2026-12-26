//! Theory-driven discovery in the TCE reference: Hessian-certified Pathfinder with saddle
//! escape, symmetric-Jeffreys basin identity, Good–Turing adaptive mode discovery,
//! pilot-tail restarts, and the certified readout rule.

#![allow(clippy::cast_precision_loss)]

mod common;

use std::sync::Arc;

use common::hardware;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::{HALF_LN_2PI, log_sum_exp};
use numenomics_vnext::UserContract;
use numenomics_vnext::laws::RequestedTier;
use numenomics_vnext::target::{FnTarget, Target};
use numenomics_vnext::tce::pathfinder::{
    MultipathReference, PathfinderConfig, basin_identity_threshold, discovery_launch_cap,
    jeffreys_divergence, multipath_basins, pathfinder, pathfinder_excluding, same_basin,
};
use numenomics_vnext::tce::proposal::GaussianProposal;
use numenomics_vnext::tce::{Readout, TceConfig, run_tce};

/// Isotropic Gaussian mixture `sum_k w_k N(m_k, s_k^2 I)` with exact gradient.
fn gauss_mixture(comps: Vec<(f64, Vec<f64>, f64)>) -> impl Target {
    let d = comps[0].1.len();
    let parts = move |x: &[f64]| -> Vec<(f64, Vec<f64>)> {
        comps
            .iter()
            .map(|(w, m, s)| {
                let r2: f64 = x.iter().zip(m).map(|(a, b)| (a - b).powi(2)).sum();
                let lp = w.ln() - 0.5 * r2 / (s * s) - d as f64 * (s.ln() + HALF_LN_2PI);
                let g = x.iter().zip(m).map(|(a, b)| -(a - b) / (s * s)).collect();
                (lp, g)
            })
            .collect()
    };
    let parts_v = parts.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| log_sum_exp(&parts_v(x).iter().map(|p| p.0).collect::<Vec<_>>()),
        move |x: &[f64], gr: &mut [f64]| {
            let ps = parts(x);
            let l = log_sum_exp(&ps.iter().map(|p| p.0).collect::<Vec<_>>());
            gr.fill(0.0);
            for (lp, g) in &ps {
                let r = (lp - l).exp();
                for (o, gi) in gr.iter_mut().zip(g) {
                    *o += r * gi;
                }
            }
            l
        },
    )
    .with_normalization(NormalizationProvenance::Exact)
}

/// Label-switching posterior of a two-component unit-variance mixture `0.5 N(mu_1, 1) +
/// 0.5 N(mu_2, 1)` (20 points around 1 and 6.2) with `N(0, 10^2)` priors: symmetric under
/// `mu_1 <-> mu_2`, so a path started on the diagonal stays on it and L-BFGS converges to
/// the saddle there.
fn label_switching() -> impl Target {
    let ys: Vec<f64> = (0..10)
        .flat_map(|i| {
            let o = 0.4 * (f64::from(i) - 4.5) / 4.5;
            [1.0 + o, 6.2 - o]
        })
        .collect();
    let lp_grad = move |x: &[f64]| -> (f64, [f64; 2]) {
        let mut lp = -(x[0] * x[0] + x[1] * x[1]) / 200.0;
        let mut g = [-x[0] / 100.0, -x[1] / 100.0];
        for y in &ys {
            let a = -0.5 * (y - x[0]).powi(2);
            let b = -0.5 * (y - x[1]).powi(2);
            let l = log_sum_exp(&[a, b]);
            lp += l + 0.5_f64.ln() - HALF_LN_2PI;
            g[0] += (a - l).exp() * (y - x[0]);
            g[1] += (b - l).exp() * (y - x[1]);
        }
        (lp, g)
    };
    let lpg = lp_grad.clone();
    FnTarget::new(
        2,
        move |x: &[f64]| lpg(x).0,
        move |x: &[f64], gr: &mut [f64]| {
            let (lp, g) = lp_grad(x);
            gr.copy_from_slice(&g);
            lp
        },
    )
}

/// Saddle escape: from the origin the symmetric path climbs the diagonal to the saddle
/// `mu_1 = mu_2 ~ 3.6`; the Hessian certificate finds the negative-curvature direction,
/// steps off and L-BFGS reaches a genuine, Hessian-certified local maximum.
#[test]
fn saddle_escape_leaves_the_label_switching_saddle() {
    let t = label_switching();
    let cfg = PathfinderConfig::new(20_000, 7, 0.05);
    let pf = pathfinder(&t, Some(&[0.0, 0.0]), &cfg).unwrap();
    assert!(pf.saddle_escapes >= 1, "no escape: {pf:?}");
    assert!(pf.laplace.is_some(), "endpoint is not a certified maximum");
    let (lo, hi) = (pf.mode[0].min(pf.mode[1]), pf.mode[0].max(pf.mode[1]));
    assert!(
        (lo - 1.0).abs() < 0.3 && (hi - 6.2).abs() < 0.3,
        "settled at {:?}, not a label-switched mode",
        pf.mode
    );
    // The reported Gaussian sits on that mode too, not on the saddle.
    assert!(
        (pf.q.mean[0] - pf.q.mean[1]).abs() > 4.0,
        "q on the saddle: {:?}",
        pf.q.mean
    );
    // Multi-path discovery reports both label-switched maxima as distinct basins, and no
    // basin sits on the saddle (degenerate one-cluster maxima, where one mean is held only
    // by the prior, are genuine local maxima of this posterior and may also appear).
    let r = multipath_basins(&t, None, &PathfinderConfig::new(100_000, 7, 0.05), 0.05).unwrap();
    let modes: Vec<&Vec<f64>> = r.basins.iter().map(|b| &b.mode).collect();
    for (a, b) in [(1.0, 6.2), (6.2, 1.0)] {
        assert!(
            modes
                .iter()
                .any(|m| (m[0] - a).abs() < 0.3 && (m[1] - b).abs() < 0.3),
            "label-switched mode ({a}, {b}) missing: {modes:?}"
        );
    }
    for m in &modes {
        assert!((m[0] - m[1]).abs() > 4.0, "saddle basin {m:?}");
    }
}

/// `0.8 N(0, I) + 0.2 N(0, 0.1^2 I)`: a sharp spike nested in a slab, one local maximum.
fn spike_and_slab() -> impl Target {
    gauss_mixture(vec![(0.8, vec![0.0, 0.0], 1.0), (0.2, vec![0.0, 0.0], 0.1)])
}

/// Scale-aware identity: the slab and the spike climb to the same certified maximum but
/// are nested scale components carrying comparable mass, so the Jeffreys identity keeps
/// them apart (the former chord-barrier rule merges them: same centre, no dip), and the
/// pilot-tail restart of the TCE discovers the missed one.
#[test]
fn jeffreys_identity_keeps_spike_and_slab_separate() {
    let t = spike_and_slab();
    let cfg = PathfinderConfig::new(20_000, 3, 0.05);
    let slab = pathfinder(&t, Some(&[2.0, 1.0]), &cfg).unwrap();
    let spike = pathfinder_excluding(
        &t,
        Some(&[0.05, -0.03]),
        &cfg,
        std::slice::from_ref(&slab.q),
    )
    .unwrap();
    let var = |q: &GaussianProposal| q.cov()[0];
    assert!(
        var(&slab.q) > 0.5 && var(&spike.q) < 0.05,
        "{:?} / {:?}",
        slab.q,
        spike.q
    );
    let (ls, lk) = (
        slab.laplace.as_ref().unwrap(),
        spike.laplace.as_ref().unwrap(),
    );
    // One certified maximum ...
    assert!(jeffreys_divergence(ls, lk) <= basin_identity_threshold(2, 0.05));
    // ... but two basins, in both argument orders.
    assert!(jeffreys_divergence(&slab.q, &spike.q) > basin_identity_threshold(2, 0.05));
    assert!(!same_basin(&slab, &spike, 0.05) && !same_basin(&spike, &slab, 0.05));
    // The scale-blind chord-barrier rule (`ln p(chord) >= min(ln p(a), ln p(b)) - 0.5`)
    // sees no barrier between the coincident centres and would have merged them.
    let lp_a = t.log_density(&slab.q.mean);
    let lp_b = t.log_density(&spike.q.mean);
    let no_barrier = [0.25, 0.5, 0.75].iter().all(|&s: &f64| {
        let m: Vec<f64> = slab
            .q
            .mean
            .iter()
            .zip(&spike.q.mean)
            .map(|(a, b)| (1.0 - s) * a + s * b)
            .collect();
        t.log_density(&m) >= lp_a.min(lp_b) - 0.5
    });
    assert!(no_barrier);
    // A reference holding only the slab gains the spike from a restart at a spike draw.
    let mut r =
        MultipathReference::from_basins(vec![slab], PathfinderConfig::new(20_000, 3, 0.05), 0.05)
            .unwrap();
    assert!(r.restart_from(&t, &[0.05, -0.03]));
    assert_eq!(r.basins.len(), 2);
    // End to end: the TCE's Good–Turing launches plus pilot-tail restarts locate both, and
    // the readout recovers the mixture variance `0.8 + 0.2 * 0.01`.
    for seed in 1..=3 {
        let contract = UserContract {
            seed,
            ..UserContract::default()
        };
        let out = run_tce(&t, &TceConfig::new(contract, hardware())).unwrap();
        assert!(
            out.n_basins.is_some_and(|k| k >= 2),
            "seed {seed}: basins {:?}",
            out.n_basins
        );
        for v in &out.var {
            assert!((v - 0.802).abs() < 0.2, "seed {seed}: var {:?}", out.var);
        }
    }
}

/// Ring of eight unit-mass modes (radius 5, sd 0.5): Good–Turing discovery keeps launching
/// antithetic pairs until the singletons are re-seen, and finds at least 7 of the 8 modes
/// well before the `alpha`-level launch cap.
#[test]
fn good_turing_discovery_finds_the_ring_of_eight() {
    let modes: Vec<[f64; 2]> = (0..8)
        .map(|k| {
            let a = std::f64::consts::TAU * f64::from(k) / 8.0;
            [5.0 * a.cos(), 5.0 * a.sin()]
        })
        .collect();
    let t = gauss_mixture(modes.iter().map(|m| (0.125, m.to_vec(), 0.5)).collect());
    for seed in [5_u64, 17, 29] {
        let r =
            multipath_basins(&t, None, &PathfinderConfig::new(250_000, seed, 0.05), 0.05).unwrap();
        let found = modes
            .iter()
            .filter(|m| {
                r.basins
                    .iter()
                    .any(|b| (b.q.mean[0] - m[0]).hypot(b.q.mean[1] - m[1]) < 0.5)
            })
            .count();
        assert!(
            found >= 7,
            "seed {seed}: {found} of 8 modes, hits {:?}",
            r.hits
        );
        assert_eq!(r.basins.len(), found, "seed {seed}: spurious basins");
        assert!(
            r.unseen_mass_upper() <= 0.05,
            "seed {seed}: stopped early, hits {:?}",
            r.hits
        );
        assert!(
            r.launches < discovery_launch_cap(0.05),
            "seed {seed}: hit the cap"
        );
    }
}

/// Banana `x1 ~ N(0, 1)`, `x2 | x1 ~ N(b (x1^2 - 1), 0.5^2)`: `E = (0, 0)`,
/// `Var = (1, 2 b^2 + 0.25)`.
fn banana(b: f64) -> impl Target {
    let s2 = 0.25;
    let lp = move |x: &[f64]| {
        let u = x[1] - b * (x[0] * x[0] - 1.0);
        -0.5 * x[0] * x[0] - 0.5 * u * u / s2 - 2.0 * HALF_LN_2PI - 0.5_f64.ln()
    };
    FnTarget::new(2, lp, move |x: &[f64], g: &mut [f64]| {
        let u = x[1] - b * (x[0] * x[0] - 1.0);
        g[0] = -x[0] + u / s2 * 2.0 * b * x[0];
        g[1] = -u / s2;
        lp(x)
    })
    .with_normalization(NormalizationProvenance::Exact)
}

/// Certified readout: with a reference that never covered the curved banana (pilot
/// `k_hat >= 0.7`), the SMC ensemble is uncertified and cannot veto the converged
/// stationary chains, which report; and the curved ridge is one basin, not fragments.
#[test]
fn uncertified_ensemble_cannot_veto_converged_chains_on_a_banana() {
    let t = banana(1.0);
    let r = multipath_basins(&t, None, &PathfinderConfig::new(100_000, 5, 0.05), 0.05).unwrap();
    assert_eq!(
        r.basins.len(),
        1,
        "curved ridge fragmented: hits {:?}",
        r.hits
    );
    let contract = UserContract {
        seed: 9,
        target_tier: RequestedTier::T2,
        ..UserContract::default()
    };
    let mut cfg = TceConfig::new(contract, hardware());
    cfg.q0 = Some(Arc::new(GaussianProposal::isotropic(vec![0.0, -1.0], 0.3)));
    cfg.force_depth = Some(1);
    let out = run_tce(&t, &cfg).unwrap();
    assert!(
        out.pilot_k_hat.is_none_or(|k| k >= 0.7),
        "k_hat {:?}",
        out.pilot_k_hat
    );
    assert!(!out.ensemble_certified);
    let s = out.stationary.as_ref().expect("stationary continuation");
    assert!(s.converged);
    assert_eq!(
        out.readout,
        Readout::Stationary,
        "consistent {:?}",
        out.stationary_consistent
    );
    let sd = [1.0, 2.25_f64.sqrt()];
    for (m, s) in out.mean.iter().zip(sd) {
        assert!(m.abs() < 0.5 * s, "mean {:?}", out.mean);
    }
}
