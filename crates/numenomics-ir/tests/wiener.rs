//! Wiener first-passage parity: exact series vs mpmath and `CmdStan` 2.40, Girsanov drift
//! collapse vs mpmath and direct quadrature, cached log-drift integration.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    clippy::float_cmp
)]

mod common;

use common::{assert_rel, fixture, ln_normal};
use numenomics_core::special;
use numenomics_ir::quadrature;
use numenomics_ir::wiener::{
    Boundary, DriftPrior, GaussianLink, WienerSeriesCache, WienerTrial,
    collapse_wiener_drift_person, eval_wiener_log_drift_cached, wiener_lpdf, wiener_lpdf_boundary,
    wiener_lpdf_cmdstan_compat, wiener_zero_drift_lpdf,
};
use serde_json::Value;

fn points() -> Vec<Value> {
    serde_json::from_str(&fixture("wiener_cmdstan_2_40.json")).expect("fixture")
}

fn f(p: &Value, k: &str) -> f64 {
    p[k].as_f64().unwrap_or_else(|| panic!("field {k}"))
}

#[test]
fn exact_series_matches_mpmath_to_1e12() {
    for (i, p) in points().iter().enumerate() {
        let lp = wiener_lpdf(f(p, "rt"), f(p, "a"), f(p, "ndt"), f(p, "w"), f(p, "v"));
        assert_rel(lp, f(p, "exact"), 1e-12, &format!("point {i}"));
    }
}

#[test]
fn cmdstan_compat_port_matches_cmdstan_2_40_to_1e12() {
    for (i, p) in points().iter().enumerate() {
        let lp =
            wiener_lpdf_cmdstan_compat(f(p, "rt"), f(p, "a"), f(p, "ndt"), f(p, "w"), f(p, "v"));
        match p["cmdstan"].as_f64() {
            Some(c) => assert_rel(lp, c, 1e-12, &format!("point {i}")),
            None => assert!(
                lp == f64::NEG_INFINITY,
                "point {i}: CmdStan underflows to -inf, port gave {lp}"
            ),
        }
    }
}

#[test]
fn exact_series_matches_cmdstan_up_to_cmdstan_truncation() {
    // CmdStan 2.40's 4-parameter wiener_lpdf truncates its series at WIENER_ERR = 1e-6
    // (density scale); wherever its own truncation is below 1e-12 the exact series agrees
    // to 1e-12, elsewhere the disagreement is CmdStan's documented truncation error.
    let mut agree = 0;
    let mut truncated = Vec::new();
    for (i, p) in points().iter().enumerate() {
        let Some(c) = p["cmdstan"].as_f64() else {
            continue;
        };
        let exact = f(p, "exact");
        let lp = wiener_lpdf(f(p, "rt"), f(p, "a"), f(p, "ndt"), f(p, "w"), f(p, "v"));
        let err = (lp - c).abs() / c.abs().max(1.0);
        let cmdstan_err = (c - exact).abs() / exact.abs().max(1.0);
        if err <= 1e-12 {
            agree += 1;
        } else {
            assert!(
                (err - cmdstan_err).abs() <= 1e-12 && cmdstan_err < 1e-6,
                "point {i}: deviation {err:.3e} not explained by CmdStan truncation {cmdstan_err:.3e}"
            );
            truncated.push((i, cmdstan_err));
        }
    }
    eprintln!(
        "exact vs CmdStan 2.40: {agree} points agree to 1e-12, CmdStan truncation dominates at {truncated:?}"
    );
    assert!(agree >= 20);
}

#[test]
fn zero_drift_entry_point_is_consistent() {
    for &(dt, a, w) in &[(0.01, 1.0, 0.5), (0.3, 1.7, 0.2), (2.5, 0.8, 0.9)] {
        let z = wiener_zero_drift_lpdf(dt, a, w);
        assert_rel(z, wiener_lpdf(dt, a, 0.0, w, 0.0), 1e-15, "zero drift");
    }
}

struct Case {
    name: String,
    a: f64,
    ndt: f64,
    w: f64,
    prior: DriftPrior,
    trials: Vec<WienerTrial>,
    link: Option<GaussianLink>,
    log_marginal: f64,
    cond_mean: f64,
    cond_var: f64,
}

fn cases() -> Vec<Case> {
    let v: Vec<Value> = serde_json::from_str(&fixture("wiener_collapse.json")).expect("fixture");
    v.iter()
        .map(|c| Case {
            name: c["name"].as_str().unwrap_or("?").to_string(),
            a: f(c, "a"),
            ndt: f(c, "ndt"),
            w: f(c, "w"),
            prior: DriftPrior {
                alpha1: f(c, "alpha1"),
                tau1: f(c, "tau1"),
            },
            trials: c["trials"]
                .as_array()
                .expect("trials")
                .iter()
                .map(|t| WienerTrial {
                    rt: t[0].as_f64().expect("rt"),
                    boundary: if t[1].as_i64() == Some(1) {
                        Boundary::Upper
                    } else {
                        Boundary::Lower
                    },
                })
                .collect(),
            link: c["y"].as_f64().map(|y| GaussianLink {
                y,
                m: f(c, "m"),
                beta1: f(c, "beta1"),
                sigma: f(c, "sigma"),
            }),
            log_marginal: f(c, "log_marginal"),
            cond_mean: f(c, "cond_mean"),
            cond_var: f(c, "cond_var"),
        })
        .collect()
}

fn joint(c: &Case, u: f64, drift: &dyn Fn(f64) -> f64) -> f64 {
    let v = drift(c.prior.alpha1 + u);
    let mut s: f64 = c
        .trials
        .iter()
        .map(|t| wiener_lpdf_boundary(t.rt, c.a, c.ndt, c.w, v, t.boundary))
        .sum();
    s += ln_normal(u, 0.0, c.prior.tau1);
    if let Some(l) = c.link {
        s += ln_normal(l.y, l.m + l.beta1 * u, l.sigma);
    }
    s
}

#[test]
fn girsanov_collapse_matches_mpmath_to_1e12() {
    for c in cases() {
        let r = collapse_wiener_drift_person(&c.trials, c.a, c.ndt, c.w, c.prior, c.link);
        assert_rel(
            r.log_marginal,
            c.log_marginal,
            1e-12,
            &format!("{} log marginal", c.name),
        );
        assert_rel(
            r.cond_mean(),
            c.cond_mean,
            1e-12,
            &format!("{} conditional mean", c.name),
        );
        assert_rel(
            r.cond_var(),
            c.cond_var,
            1e-12,
            &format!("{} conditional variance", c.name),
        );
    }
}

#[test]
fn girsanov_collapse_matches_direct_quadrature_both_signs_and_near_wall() {
    let cs = cases();
    assert!(
        cs.iter()
            .any(|c| c.trials.iter().all(|t| t.boundary == Boundary::Upper))
    );
    assert!(
        cs.iter()
            .any(|c| c.trials.iter().all(|t| t.boundary == Boundary::Lower))
    );
    assert!(
        cs.iter()
            .any(|c| c.trials.iter().any(|t| t.rt - c.ndt < 1e-2)),
        "near-wall case present"
    );
    for c in cs {
        let r = collapse_wiener_drift_person(&c.trials, c.a, c.ndt, c.w, c.prior, c.link);
        let mode = r.cond_mean();
        let peak = joint(&c, mode, &|v| v);
        let integral = quadrature::integrate_peak(
            |u| (joint(&c, u, &|v| v) - peak).exp(),
            mode,
            r.cond_var().sqrt(),
            1e-15,
        );
        assert_rel(
            r.log_marginal,
            peak + integral.ln(),
            1e-12,
            &format!("{} quadrature", c.name),
        );
        // Exact restoration: z ~ N(0,1) maps to the conditional N(h/Q, 1/Q).
        assert_rel(r.restore(0.0), mode, 1e-15, "restore mean");
        assert_rel(
            r.restore(1.0) - r.restore(0.0),
            r.cond_var().sqrt(),
            1e-14,
            "restore scale",
        );
    }
}

#[test]
fn cached_series_reproduces_direct_likelihood() {
    for c in cases() {
        let cache = WienerSeriesCache::new(&c.trials, c.a, c.ndt, c.w);
        assert_eq!(cache.series_evaluations, c.trials.len());
        for &v in &[-2.0, -0.3, 0.0, 0.8, 3.0] {
            let direct: f64 = c
                .trials
                .iter()
                .map(|t| wiener_lpdf_boundary(t.rt, c.a, c.ndt, c.w, v, t.boundary))
                .sum();
            assert_rel(
                cache.log_lik(v),
                direct,
                1e-12,
                &format!("{} v={v}", c.name),
            );
        }
    }
}

#[test]
fn cached_log_drift_integration_matches_brute_force() {
    for c in cases() {
        let cache = WienerSeriesCache::new(&c.trials, c.a, c.ndt, c.w);
        let fast = eval_wiener_log_drift_cached(&cache, c.prior, c.link);
        // Brute force: direct series at every node.
        let g = |u: f64| joint(&c, u, &f64::exp);
        let tau = c.prior.tau1;
        let (mut best, mut arg) = (f64::NEG_INFINITY, 0.0);
        for k in -4000..=4000 {
            let u = f64::from(k) * 12.0 * tau / 4000.0;
            let val = g(u);
            if val > best {
                best = val;
                arg = u;
            }
        }
        let integral =
            quadrature::integrate_peak(|u| (g(u) - best).exp(), arg, tau.min(0.5), 1e-14);
        assert_rel(
            fast,
            best + integral.ln(),
            1e-10,
            &format!("{} log-drift", c.name),
        );
    }
}

#[test]
fn trial_varying_wiener_collapse_and_multiple_links_match_quadrature() {
    use numenomics_ir::wiener::{TrialVaryingWienerTrial, collapse_wiener_drift_general};

    let trials = vec![
        TrialVaryingWienerTrial {
            rt: 0.72,
            boundary: Boundary::Upper,
            a: 1.4,
            ndt: 0.20,
            w: 0.48,
            drift_scale: 1.0,
        },
        TrialVaryingWienerTrial {
            rt: 0.95,
            boundary: Boundary::Lower,
            a: 1.8,
            ndt: 0.25,
            w: 0.55,
            drift_scale: -0.75,
        },
        TrialVaryingWienerTrial {
            rt: 0.61,
            boundary: Boundary::Upper,
            a: 1.2,
            ndt: 0.18,
            w: 0.42,
            drift_scale: 1.5,
        },
    ];
    let prior = DriftPrior {
        alpha1: 0.4,
        tau1: 0.7,
    };
    let links = vec![
        GaussianLink {
            y: 1.2,
            m: 0.1,
            beta1: 0.8,
            sigma: 0.5,
        },
        GaussianLink {
            y: -0.4,
            m: 0.2,
            beta1: -0.6,
            sigma: 0.9,
        },
    ];

    let cache = WienerSeriesCache::new_trial_varying(&trials);
    assert_eq!(cache.series_evaluations, trials.len());
    let col = collapse_wiener_drift_general(cache, prior, &links);

    // Direct numerical integration over u1 calling wiener_lpdf_boundary per trial
    let half_ln_2pi = special::HALF_LN_2PI;
    let joint_tv = |u: f64| -> f64 {
        let mut s = -0.5 * (u / prior.tau1).powi(2) - prior.tau1.ln() - half_ln_2pi;
        for tr in &trials {
            let v = tr.drift_scale * (prior.alpha1 + u);
            s += numenomics_ir::wiener::wiener_lpdf_boundary(
                tr.rt,
                tr.a,
                tr.ndt,
                tr.w,
                v,
                tr.boundary,
            );
        }
        for l in &links {
            let r = l.y - l.m - l.beta1 * u;
            s += -0.5 * (r / l.sigma).powi(2) - l.sigma.ln() - half_ln_2pi;
        }
        s
    };
    let mean = col.cond_mean();
    let sd = col.cond_var().sqrt();
    let peak = joint_tv(mean);
    let integral = quadrature::integrate_peak(|u| (joint_tv(u) - peak).exp(), mean, sd, 1e-14);
    assert_rel(
        col.log_marginal,
        peak + integral.ln(),
        1e-10,
        "trial-varying multi-link collapse",
    );
}
