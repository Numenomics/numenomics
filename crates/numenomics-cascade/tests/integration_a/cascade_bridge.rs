//! Suite 4 — `MultiChartResidualBridge` with `RadialF2` charts and DEO tempering on a separated,
//! unequal-width Student-`t_{1.5}` bimodal mixture (weights `[0.75, 0.25]`): exact stationarity
//! of the fixed-`z` chart jump and within-chart moves, and recovery from a cold start trapped in
//! the minor mode.

#![allow(
    unknown_lints,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names
)]

use numenomics_cascade::cascade::{
    BridgeBuildConfig, BridgeChart, BridgeRunConfig, BridgeState, MultiChartResidualBridge,
    RadialF2, RowMhmcConfig, WindowOrigin,
};
use numenomics_cascade::sampling;
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_cascade::tce::pathfinder::{MultipathReference, PathfinderConfig, PathfinderResult};
use numenomics_cascade::tce::proposal::GaussianProposal;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::special::{lgamma, log_sum_exp};
use numenomics_ir::quadrature::integrate_adaptive;

const NU: f64 = 1.5;
const W_MAJOR: f64 = 0.75;
const MU: [[f64; 2]; 2] = [[-4.0, 0.0], [4.0, 0.0]];
const SCALE: [f64; 2] = [1.0, 0.4];

fn log_t2(x: &[f64], mu: &[f64; 2], s: f64) -> (f64, [f64; 2]) {
    let d = 2.0;
    let dx = [x[0] - mu[0], x[1] - mu[1]];
    let delta2 = (dx[0] * dx[0] + dx[1] * dx[1]) / (s * s);
    let lp = lgamma(f64::midpoint(NU, d))
        - lgamma(NU / 2.0)
        - 0.5 * d * (NU * core::f64::consts::PI).ln()
        - d * s.ln()
        - f64::midpoint(NU, d) * (delta2 / NU).ln_1p();
    let c = -(NU + d) / (NU + delta2) / (s * s);
    (lp, [c * dx[0], c * dx[1]])
}

fn mixture_lp_grad(x: &[f64], g: &mut [f64]) -> f64 {
    let (l0, g0) = log_t2(x, &MU[0], SCALE[0]);
    let (l1, g1) = log_t2(x, &MU[1], SCALE[1]);
    let a = W_MAJOR.ln() + l0;
    let b = (1.0 - W_MAJOR).ln() + l1;
    let lp = log_sum_exp(&[a, b]);
    let (r0, r1) = ((a - lp).exp(), (b - lp).exp());
    g[0] = r0 * g0[0] + r1 * g1[0];
    g[1] = r0 * g0[1] + r1 * g1[1];
    lp
}

/// Posterior responsibility of the major component; `E_pi[r_0(x)] = W_MAJOR` exactly
/// (a sign split of `x[0]` would be biased by the heavy tails leaking across zero).
fn major_responsibility(x: &[f64]) -> f64 {
    let a = W_MAJOR.ln() + log_t2(x, &MU[0], SCALE[0]).0;
    let b = (1.0 - W_MAJOR).ln() + log_t2(x, &MU[1], SCALE[1]).0;
    (a - log_sum_exp(&[a, b])).exp()
}

fn target() -> impl Target {
    FnTarget::new(
        2,
        |x: &[f64]| {
            let mut g = [0.0; 2];
            mixture_lp_grad(x, &mut g)
        },
        mixture_lp_grad,
    )
}

/// Exact draw from the mixture.
fn exact_draw(r: &mut Substream) -> Vec<f64> {
    let k = usize::from(r.uniform_f64() >= W_MAJOR);
    let w = sampling::chi2_over_nu(r, NU);
    let s = SCALE[k] / w.sqrt();
    vec![MU[k][0] + s * r.normal_f64(), MU[k][1] + s * r.normal_f64()]
}

/// CDF of the univariate `t_nu` (marginal of the bivariate `t` with scale `s^2 I`).
fn t_cdf(t: f64) -> f64 {
    let c =
        lgamma(f64::midpoint(NU, 1.0)) - lgamma(NU / 2.0) - 0.5 * (NU * core::f64::consts::PI).ln();
    let pdf = |u: f64| (c - f64::midpoint(NU, 1.0) * (u * u / NU).ln_1p()).exp();
    let half = integrate_adaptive(pdf, 0.0, t.abs(), 1e-10);
    if t >= 0.0 { 0.5 + half } else { 0.5 - half }
}

fn marginal_cdf(x0: f64) -> f64 {
    W_MAJOR * t_cdf((x0 - MU[0][0]) / SCALE[0])
        + (1.0 - W_MAJOR) * t_cdf((x0 - MU[1][0]) / SCALE[1])
}

fn ks_pvalue(mut xs: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
    xs.sort_by(f64::total_cmp);
    let n = xs.len() as f64;
    let mut dmax = 0.0_f64;
    for (i, &x) in xs.iter().enumerate() {
        let f = cdf(x);
        dmax = dmax.max((i as f64 + 1.0) / n - f).max(f - i as f64 / n);
    }
    let t = (n.sqrt() + 0.12 + 0.11 / n.sqrt()) * dmax;
    let mut p = 0.0;
    for k in 1..=100 {
        let k = f64::from(k);
        p += 2.0 * (-1.0_f64).powf(k - 1.0) * (-2.0 * k * k * t * t).exp();
    }
    p.clamp(0.0, 1.0)
}

/// Deliberately imperfect charts: wrong widths, offset centers, wrong mode weights.
fn bridge(t: &dyn Target) -> MultiChartResidualBridge<'_> {
    let tail = Some(RadialF2::new(2.0_f64.sqrt(), 0.4));
    let charts = vec![
        BridgeChart::diagonal(
            vec![0.0, 0.0],
            &[6.0, 6.0],
            Some(RadialF2::new(2.0_f64.sqrt(), 0.5)),
        )
        .unwrap(),
        BridgeChart::diagonal(vec![-3.6, 0.3], &[1.4, 1.2], tail).unwrap(),
        BridgeChart::diagonal(vec![4.2, -0.1], &[0.55, 0.5], tail).unwrap(),
    ];
    MultiChartResidualBridge::new(t, charts, &[0.2, 0.4, 0.4]).expect("bridge")
}

fn row() -> RowMhmcConfig {
    RowMhmcConfig {
        window_len: 6,
        step_size: 0.35,
        step_jitter: 0.3,
        eta: 0.5,
        origin: WindowOrigin::Uniform,
    }
}

#[test]
fn defensive_floor_and_zero_weight_guard() {
    let t = target();
    let charts = || {
        vec![
            BridgeChart::diagonal(vec![0.0, 0.0], &[5.0, 5.0], None).unwrap(),
            BridgeChart::diagonal(vec![-4.0, 0.0], &[1.0, 1.0], None).unwrap(),
            BridgeChart::diagonal(vec![4.0, 0.0], &[0.4, 0.4], None).unwrap(),
        ]
    };
    let b = MultiChartResidualBridge::new(&t, charts(), &[0.01, 0.5, 0.49]).unwrap();
    let w = b.weights();
    let floor = MultiChartResidualBridge::defensive_floor(2);
    assert!((floor - 1.0 / 6.0).abs() < 1e-15);
    assert!((w[0] - floor).abs() < 1e-12);
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!((w[1] / w[2] - 0.5 / 0.49).abs() < 1e-12);
    assert!(MultiChartResidualBridge::new(&t, charts(), &[0.2, 0.8, 0.0]).is_err());
    let tiny = f64::from_bits(1);
    for weights in [
        [tiny, f64::MAX, f64::MAX],
        [f64::MAX, tiny, tiny],
        [tiny; 3],
    ] {
        let bridge = MultiChartResidualBridge::new(&t, charts(), &weights).unwrap();
        let w = bridge.weights();
        assert!(w.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(w[0] >= floor - 1e-14);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(bridge.log_q(&[0.0, 0.0]).is_finite());
    }
}

#[test]
fn chart_log_density_and_gradient_match_finite_differences() {
    let t = target();
    let b = bridge(&t);
    let mut r = Substream::new(4, PhaseDomain::Production, 0, 0);
    for _ in 0..10 {
        let x = [6.0 * r.normal_f64(), 3.0 * r.normal_f64()];
        let (lq, g) = b.log_q_grad(&x);
        assert!((lq - b.log_q(&x)).abs() < 1e-12);
        for i in 0..2 {
            let mut xp = x;
            let mut xm = x;
            xp[i] += 1e-6;
            xm[i] -= 1e-6;
            let fd = (b.log_q(&xp) - b.log_q(&xm)) / 2e-6;
            assert!(
                (fd - g[i]).abs() < 1e-6 * (1.0 + fd.abs()),
                "grad log q[{i}] {} vs fd {fd}",
                g[i]
            );
        }
        for c in b.charts() {
            let z = c.inverse(&x);
            let back = c.forward(&z);
            assert!((back[0] - x[0]).abs() < 1e-11 && (back[1] - x[1]).abs() < 1e-11);
        }
    }
    // The chart densities integrate to one (polar check through the RadialF2 tail).
    let c = &b.charts()[2];
    let mut r = Substream::new(9, PhaseDomain::Production, 0, 0);
    let n = 20_000;
    // E_{x ~ chart 0}[q_2(x) / q_0(x)] = 1.
    let c0 = &b.charts()[0];
    let mut acc = 0.0;
    for _ in 0..n {
        let z = [r.normal_f64(), r.normal_f64()];
        let x = c0.forward(&z);
        acc += (c.log_q(&x) - c0.log_q(&x)).exp();
    }
    let est = acc / f64::from(n);
    assert!(
        (est - 1.0).abs() < 0.1,
        "chart normalization estimate {est}"
    );
}

#[test]
fn chart_jump_matches_metropolis_rates() {
    let t = target();
    let b = bridge(&t);
    let z = vec![0.3, -0.8];
    let beta = 0.7;
    let n_charts = b.charts().len();
    for start in 0..n_charts {
        let mut counts = vec![0_usize; n_charts];
        let trials: u32 = 30_000;
        for k in 0..trials {
            let mut r = Substream::new(31, PhaseDomain::Production, start as u32, u64::from(k));
            let mut st = BridgeState {
                chart: start,
                z: z.clone(),
            };
            b.chart_jump_fixed_z(&mut st, beta, &mut r);
            counts[st.chart] += 1;
        }
        let lj = |j: usize| {
            b.log_joint(
                &BridgeState {
                    chart: j,
                    z: z.clone(),
                },
                beta,
            )
        };
        for k in 0..n_charts {
            if k == start {
                continue;
            }
            let p = (1.0 / (n_charts - 1) as f64) * (lj(k) - lj(start)).exp().min(1.0);
            let freq = counts[k] as f64 / f64::from(trials);
            let se = (p * (1.0 - p) / f64::from(trials)).sqrt();
            assert!(
                (freq - p).abs() < 5.0 * se + 1e-9,
                "jump {start}->{k}: {freq} vs {p}"
            );
            // Detailed balance of the formula itself.
            let p_back = (1.0 / (n_charts - 1) as f64) * (lj(start) - lj(k)).exp().min(1.0);
            assert!(
                (lj(start).exp() * p - lj(k).exp() * p_back).abs()
                    < 1e-12 * lj(start).exp().max(lj(k).exp())
            );
        }
    }
}

#[test]
fn bridge_moves_preserve_the_target_exactly() {
    let t = target();
    let b = bridge(&t);
    let n = 1200;
    let mut finals = Vec::with_capacity(n);
    let mut major = 0_usize;
    for c in 0..n {
        let mut r = Substream::new(55, PhaseDomain::Production, c as u32, 0);
        // Exact draw from Pi_1(j, z): x ~ pi, j | x ∝ w_j q_j(x), z = T_j^{-1}(x).
        let x = exact_draw(&mut r);
        let lw: Vec<f64> = b
            .charts()
            .iter()
            .zip(b.weights())
            .map(|(ch, w)| w.ln() + ch.log_q(&x))
            .collect();
        let probs = numenomics_cascade::num::normalize_log_weights(&lw);
        let j = sampling::categorical(&mut r, &probs);
        let mut st = BridgeState {
            chart: j,
            z: b.charts()[j].inverse(&x),
        };
        for _ in 0..4 {
            b.chart_jump_fixed_z(&mut st, 1.0, &mut r);
            b.within_chart(&mut st, 1.0, &row(), 2, &mut r).unwrap();
        }
        let x1 = b.position(&st);
        major += usize::from(x1[0] < 0.0);
        finals.push(x1[0]);
    }
    let p = ks_pvalue(finals, marginal_cdf);
    assert!(
        p > 1e-3,
        "bridge moves moved the x[0] marginal off pi: KS p = {p}"
    );
    // P(x[0] < 0) under pi: the t_{1.5} tails leak across zero, so it is not W_MAJOR.
    let p_neg = marginal_cdf(0.0);
    let frac = major as f64 / n as f64;
    let se = (p_neg * (1.0 - p_neg) / n as f64).sqrt();
    assert!(
        (frac - p_neg).abs() < 4.5 * se,
        "x[0] < 0 fraction {frac} vs {p_neg}"
    );
}

#[test]
fn deo_bridge_recovers_from_minor_mode_cold_start() {
    let t = target();
    let b = bridge(&t);
    let cfg = BridgeRunConfig {
        betas: vec![0.0, 0.15, 0.35, 0.6, 0.8, 1.0],
        row: row(),
        n_within: 2,
        n_jumps: 2,
    };
    // Every replica starts at the minor-mode chart center.
    let init: Vec<BridgeState> = cfg
        .betas
        .iter()
        .map(|_| BridgeState {
            chart: 2,
            z: vec![0.0, 0.0],
        })
        .collect();
    let rounds = 2500;
    let run = b.run_deo(&init, &cfg, rounds, 2026).expect("deo");
    let burn = 250;
    let kept = &run.draws[burn..];
    let major = kept.iter().map(|x| major_responsibility(x)).sum::<f64>() / kept.len() as f64;
    assert!(
        (major - W_MAJOR).abs() < 0.08,
        "major-mode fraction {major} (swap {:?})",
        run.swap_accept
    );
    assert!(
        run.swap_accept.iter().all(|a| *a > 0.05),
        "swap acceptance {:?}",
        run.swap_accept
    );
    assert!(run.jump_accept > 0.0);
}

#[test]
fn builder_from_basins_runs_hz_psis_and_floors_defensive_weight() {
    let t = target();
    let basin = |m: [f64; 2], s: f64, elbo: f64| PathfinderResult {
        q: GaussianProposal::isotropic(m.to_vec(), s),
        elbo,
        mode: m.to_vec(),
        iterations: 1,
        n_evals: 1,
        laplace: None,
        saddle_escapes: 0,
    };
    let reference = MultipathReference::from_basins(
        vec![basin(MU[0], 1.0, -1.0), basin(MU[1], 0.4, -2.1)],
        PathfinderConfig::new(1000, 1, 0.05),
        0.1,
    )
    .expect("reference");
    let b = MultiChartResidualBridge::from_basins(&t, &reference, &BridgeBuildConfig::default())
        .expect("builder");
    assert_eq!(b.charts().len(), 3);
    let w = b.weights();
    assert!((w[0] - MultiChartResidualBridge::defensive_floor(2)).abs() < 1e-12);
    assert!(w[1] > w[2]);
    // Student-t_{1.5} tails are heavier than any Gaussian chart: HZ-PSIS must switch on the
    // RadialF2 tail map for the mode charts.
    assert!(b.charts()[1].radial().is_some() && b.charts()[2].radial().is_some());
}

#[test]
fn bridge_run_deo_until_retains_completed_rounds_on_cancel() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    let t = target();
    let charts = vec![
        BridgeChart::diagonal(vec![0.0; 2], &[4.0; 2], None).expect("broad"),
        BridgeChart::diagonal(vec![-4.0, 0.0], &[1.0; 2], None).expect("left"),
        BridgeChart::diagonal(vec![4.0, 0.0], &[1.0; 2], None).expect("right"),
    ];
    let b = MultiChartResidualBridge::new(&t, charts, &[0.2, 0.4, 0.4]).expect("bridge");
    let bcfg = BridgeRunConfig {
        betas: vec![0.0, 0.5, 1.0],
        row: RowMhmcConfig {
            window_len: 4,
            step_size: 0.4,
            step_jitter: 0.3,
            eta: 0.5,
            origin: WindowOrigin::Uniform,
        },
        n_within: 1,
        n_jumps: 1,
    };
    let mut rng = Substream::new(55, PhaseDomain::Pilot, 0, 0);
    let init: Vec<_> = bcfg
        .betas
        .iter()
        .map(|_| b.exact_reference_draw(&mut rng))
        .collect();
    let polls = AtomicUsize::new(0);
    // Round 0 has 1 pre-round poll + 2 non-zero replicas * 2 polls + 1 swap poll = 6 polls.
    // Triggering stop during round 2 (poll >= 14) must retain rounds 0 and 1.
    let run = b
        .run_deo_until(&init, &bcfg, 5, 1, 777, || {
            polls.fetch_add(1, Ordering::Relaxed) >= 14
        })
        .expect("deo_until");
    assert_eq!(run.draws.len(), 2, "expected 2 retained rounds before stop");
}
