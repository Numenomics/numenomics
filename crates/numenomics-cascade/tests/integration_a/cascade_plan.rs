//! Integration suite for the Cascade v0.5 engine (`run_cascade` / `CascadePlan`):
//!
//! * anisotropic 20D Gaussian — CGTT declines at Stage 0 (`r = 0`, `<= 32` gradients),
//!   routes to `ROW-MHMC`, respects the evaluation budget, recovers mean/variances;
//! * rotated 10D Neal's funnel — discovery finds the rank-1 driver subspace, sampling
//!   recovers the rotated driver marginal (`Var(v) = 9`) under 25,000 evaluations;
//! * separated 4D heavy-tailed bimodal Student-`t_2` — finds `>= 2` basins, routes to
//!   the multi-chart bridge with its defensive floor weight, recovers both modes and
//!   the first-coordinate mean;
//! * tiny-budget abstention, empirical meeting counts, and the distinction between
//!   standalone burn-in certificates and guarantees for production chains.

#![allow(
    unknown_lints,
    clippy::assert_is_empty,
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::unnested_or_patterns
)]

use numenomics_cascade::cascade::{
    CascadeKernel, CascadeRunConfig, CoupledBurnInCertification, DiscoveryConfig,
    MultiChartResidualBridge, certify_uncensored_coupled_burnin, discover_conditional_subspace,
    discover_conditional_subspace_with_cancel, run_cascade, run_cascade_with_plan,
};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_cascade::tce::proposal::{GaussianProposal, MixtureProposal};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_core::special::{lgamma, log_sum_exp};

fn pooled_stats(chains: &[Vec<Vec<f64>>], coord: usize) -> (f64, f64, usize) {
    let mut n = 0_usize;
    let mut mean = 0.0;
    for ch in chains {
        for row in ch {
            n += 1;
            mean += row[coord];
        }
    }
    let mean = mean / n as f64;
    let mut var = 0.0;
    for ch in chains {
        for row in ch {
            var += (row[coord] - mean).powi(2);
        }
    }
    let var = if n > 1 { var / (n - 1) as f64 } else { 0.0 };
    (mean, var, n)
}

/// Random orthogonal `d x d` (row-major) by twice-orthogonalized Gram–Schmidt.
fn random_orthogonal(d: usize, seed: u64) -> Vec<f64> {
    let mut r = Substream::new(seed, PhaseDomain::Production, 0, 0);
    let mut cols: Vec<Vec<f64>> = Vec::new();
    while cols.len() < d {
        let mut v: Vec<f64> = (0..d).map(|_| r.normal_f64()).collect();
        for _ in 0..2 {
            for c in &cols {
                let p: f64 = v.iter().zip(c).map(|(a, b)| a * b).sum();
                for i in 0..d {
                    v[i] -= p * c[i];
                }
            }
        }
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        cols.push(v.iter().map(|x| x / n).collect());
    }
    let mut m = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            m[i * d + j] = cols[j][i];
        }
    }
    m
}

// -------------------------------------------------------------------------------------------
// Anisotropic Gaussian (diagonal, variances log-spaced over >2 decades)
// -------------------------------------------------------------------------------------------

fn aniso_gaussian(d: usize) -> (impl Target, Vec<f64>, Vec<f64>) {
    let lo = 0.04_f64.ln();
    let hi = 6.25_f64.ln();
    let var: Vec<f64> = (0..d)
        .map(|j| (lo + (hi - lo) * j as f64 / (d - 1) as f64).exp())
        .collect();
    let mean: Vec<f64> = (0..d).map(|j| 0.3 * (j % 5) as f64 - 0.6).collect();
    let (mc, vc) = (mean.clone(), var.clone());
    let (mg, vg) = (mean.clone(), var.clone());
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            -0.5 * x
                .iter()
                .zip(&mc)
                .zip(&vc)
                .map(|((xi, mi), vi)| (xi - mi).powi(2) / vi)
                .sum::<f64>()
        },
        move |x: &[f64], g: &mut [f64]| {
            for i in 0..d {
                g[i] = -(x[i] - mg[i]) / vg[i];
            }
            -0.5 * x
                .iter()
                .zip(&mg)
                .zip(&vg)
                .map(|((xi, mi), vi)| (xi - mi).powi(2) / vi)
                .sum::<f64>()
        },
    );
    (target, mean, var)
}

#[test]
fn anisotropic_20d_gaussian_declines_cgtt_and_routes_to_row_mhmc() {
    let (target, mean, var) = aniso_gaussian(20);
    let cfg = CascadeRunConfig {
        max_evals: 40_000,
        n_chains: 4,
        draws_per_chain: 500,
        seed: 42,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    eprintln!(
        "aniso20: abstained={} kernel={:?} declined={} stage0={} rank={} basins={} total_evals={} max={} notes={:?}",
        out.abstained,
        diag.kernel,
        diag.cgtt_declined_at_stage0,
        diag.cgtt_stage0_grad_evals,
        diag.cgtt_rank,
        diag.n_basins,
        diag.total_evals,
        cfg.max_evals,
        diag.notes
    );
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(diag.coupled.is_none());
    assert!(
        diag.cgtt_declined_at_stage0,
        "constant Hessian must decline at Stage 0: {diag:?}"
    );
    assert!(
        diag.cgtt_stage0_grad_evals <= 32,
        "stage0 grad evals {} > 32",
        diag.cgtt_stage0_grad_evals
    );
    assert_eq!(diag.cgtt_rank, 0);
    assert_eq!(
        diag.kernel,
        Some(CascadeKernel::RowMhmc),
        "diagnostics: {diag:?}"
    );
    assert!(
        diag.total_evals <= cfg.max_evals as u64,
        "total {} > max {}",
        diag.total_evals,
        cfg.max_evals
    );
    assert_eq!(out.n_chains(), 4);
    assert!(out.draws_per_chain() >= 2);
    for coord in 0..20 {
        let (m, v, _n) = pooled_stats(&out.chains, coord);
        let sd = var[coord].sqrt();
        assert!(
            (m - mean[coord]).abs() < 0.12 * sd + 0.08,
            "coord {coord}: mean {m} vs {} (sd {sd})",
            mean[coord]
        );
        assert!(
            ((v - var[coord]) / var[coord]).abs() < 0.25,
            "coord {coord}: var {v} vs {}",
            var[coord]
        );
    }
}

// -------------------------------------------------------------------------------------------
// Rotated 10D Neal's funnel: theta = Q z, z = (v, x_1..x_9), v ~ N(0, 9), x_i | v ~ N(0, e^v)
// -------------------------------------------------------------------------------------------

fn funnel_lp_grad_z(z: &[f64], g: &mut [f64]) -> f64 {
    let v = z[0];
    let e = (-v).exp();
    let mut lp = -v * v / 18.0 - 9.0 * 0.5 * v;
    let mut sum_sq = 0.0;
    for i in 1..z.len() {
        sum_sq += z[i] * z[i];
        lp += -0.5 * z[i] * z[i] * e;
    }
    if !g.is_empty() {
        g[0] = -v / 9.0 - 4.5 + 0.5 * e * sum_sq;
        for i in 1..z.len() {
            g[i] = -z[i] * e;
        }
    }
    lp
}

/// `Q^T theta` for row-major `Q`.
fn transpose_mul(q: &[f64], d: usize, theta: &[f64]) -> Vec<f64> {
    (0..d)
        .map(|j| (0..d).map(|i| q[i * d + j] * theta[i]).sum())
        .collect()
}

fn rotated_funnel(qmat: Vec<f64>) -> impl Target {
    let d = 10_usize;
    let qv = qmat.clone();
    let qg = qmat;
    FnTarget::new(
        d,
        move |theta: &[f64]| {
            let z = transpose_mul(&qv, d, theta);
            let mut g = vec![0.0; d];
            funnel_lp_grad_z(&z, &mut g)
        },
        move |theta: &[f64], g_theta: &mut [f64]| {
            let z = transpose_mul(&qg, d, theta);
            let mut gz = vec![0.0; d];
            let lp = funnel_lp_grad_z(&z, &mut gz);
            for i in 0..d {
                g_theta[i] = (0..d).map(|j| qg[i * d + j] * gz[j]).sum();
            }
            lp
        },
    )
}

#[test]
fn rotated_funnel_log_det_stays_affine_beyond_the_discovery_anchors() {
    let q = random_orthogonal(10, 77);
    let target = rotated_funnel(q.clone());
    let report = discover_conditional_subspace(&target, &[0.0; 10], &DiscoveryConfig::default())
        .expect("discover rotated funnel");
    assert_eq!(report.rank, 1);

    // Orient the discovered driver along the first column of Q. Each of the nine
    // transverse coordinates contributes v / 2 to the log Jacobian.
    let alignment = transpose_mul(&q, 10, report.map.w_a())[0];
    assert!(alignment.abs() > 0.999, "driver alignment = {alignment}");
    for v in [-8.0, 8.0] {
        let log_det = report.map.log_abs_det(&[v * alignment.signum()]);
        assert!(
            (log_det - 4.5 * v).abs() < 0.1,
            "v = {v}, log_det = {log_det}"
        );
    }
}

#[test]
fn rotated_funnel_discovers_rank_one_driver_and_recovers_driver_marginal() {
    let d = 10_usize;
    let qmat = random_orthogonal(d, 77);
    let target = rotated_funnel(qmat.clone());
    let cfg = CascadeRunConfig {
        max_evals: 25_000,
        n_chains: 4,
        draws_per_chain: 400,
        seed: 123,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    eprintln!(
        "rotfunnel: abstained={} kernel={:?} rank={} declined={} stage0={} basins={} total_evals={} cgtt_grads={} certified={} round_trip={:.3e} notes={:?}",
        out.abstained,
        diag.kernel,
        diag.cgtt_rank,
        diag.cgtt_declined_at_stage0,
        diag.cgtt_stage0_grad_evals,
        diag.n_basins,
        diag.total_evals,
        diag.cgtt_grad_evals,
        diag.cgtt_certified,
        diag.cgtt_round_trip_err,
        diag.notes
    );
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert_eq!(diag.cgtt_rank, 1, "diagnostics: {diag:?}");
    assert!(
        matches!(
            diag.kernel,
            Some(CascadeKernel::WalnutsNuts) | Some(CascadeKernel::RowMhmc)
        ),
        "flattened pullback must route to WalnutsNuts/RowMhmc, got {:?}",
        diag.kernel
    );
    assert!(diag.total_evals <= cfg.max_evals as u64);

    // The rotated driver is v = (Q e_0)^T theta = w^T theta with w the first column of Q.
    let w: Vec<f64> = (0..d).map(|i| qmat[i * d]).collect();
    let drivers: Vec<f64> = out
        .pooled()
        .iter()
        .map(|theta| theta.iter().zip(&w).map(|(a, b)| a * b).sum())
        .collect();
    let n = drivers.len() as f64;
    let m: f64 = drivers.iter().sum::<f64>() / n;
    let v: f64 = drivers.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    eprintln!(
        "rotfunnel driver: n={} mean={m:.3} var={v:.3} (truth 0 / 9)",
        drivers.len()
    );
    assert!(m.abs() < 0.9, "driver mean {m} vs 0");
    assert!((v - 9.0).abs() < 3.5, "driver var {v} vs 9");
}

// -------------------------------------------------------------------------------------------
// Separated 4D bimodal Student-t_2 (70/30 at (-5,0,0,0) / (+5,0,0,0)), isotropic scale 1
// -------------------------------------------------------------------------------------------

const NU_T: f64 = 2.0;
const W_LEFT: f64 = 0.7;
const MU_LEFT: [f64; 4] = [-5.0, 0.0, 0.0, 0.0];
const MU_RIGHT: [f64; 4] = [5.0, 0.0, 0.0, 0.0];

fn t2_component(x: &[f64], mu: &[f64; 4]) -> (f64, AllocVec) {
    let d = 4.0;
    let delta2: f64 = x.iter().zip(mu).map(|(a, b)| (a - b).powi(2)).sum();
    let lp = lgamma(f64::midpoint(NU_T, d))
        - lgamma(NU_T / 2.0)
        - 0.5 * d * (NU_T * core::f64::consts::PI).ln()
        - f64::midpoint(NU_T, d) * (delta2 / NU_T).ln_1p();
    let c = -(NU_T + d) / (NU_T + delta2);
    let grad = x.iter().zip(mu).map(|(a, b)| c * (a - b)).collect();
    (lp, grad)
}

type AllocVec = Vec<f64>;

fn bimodal_lp_grad(x: &[f64], g: &mut [f64]) -> f64 {
    let (l0, g0) = t2_component(x, &MU_LEFT);
    let (l1, g1) = t2_component(x, &MU_RIGHT);
    let a = W_LEFT.ln() + l0;
    let b = (1.0 - W_LEFT).ln() + l1;
    let lp = log_sum_exp(&[a, b]);
    let (r0, r1) = ((a - lp).exp(), (b - lp).exp());
    if g.len() == x.len() {
        for i in 0..x.len() {
            g[i] = r0 * g0[i] + r1 * g1[i];
        }
    }
    lp
}

/// Responsibility of the left (70%) component under the true mixture.
fn left_responsibility(x: &[f64]) -> f64 {
    let (l0, _) = t2_component(x, &MU_LEFT);
    let (l1, _) = t2_component(x, &MU_RIGHT);
    let a = W_LEFT.ln() + l0;
    let b = (1.0 - W_LEFT).ln() + l1;
    (a - log_sum_exp(&[a, b])).exp()
}

fn bimodal_t2() -> impl Target {
    FnTarget::new(
        4,
        |x: &[f64]| {
            let mut g = vec![0.0; 4];
            bimodal_lp_grad(x, &mut g)
        },
        bimodal_lp_grad,
    )
}

#[test]
fn separated_bimodal_t2_routes_to_bridge_and_recovers_both_modes() {
    let target = bimodal_t2();
    let cfg = CascadeRunConfig {
        max_evals: 60_000,
        n_chains: 4,
        draws_per_chain: 400,
        seed: 99,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    eprintln!(
        "bimodal: abstained={} kernel={:?} basins={} effective={} weights={:?} bridge_weights={:?} betas={:?} total_evals={} notes={:?}",
        out.abstained,
        diag.kernel,
        diag.n_basins,
        diag.n_basins_effective,
        diag.basin_weights,
        diag.bridge_weights,
        diag.bridge_betas,
        diag.total_evals,
        diag.notes
    );
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(diag.n_basins >= 2, "expected >= 2 basins: {diag:?}");
    assert_eq!(diag.kernel, Some(CascadeKernel::MultiChartBridge));
    assert!(diag.total_evals <= cfg.max_evals as u64);

    // Defensive broad chart carries at least the floor 1 / (2 (B + 1)), B = n_basins.
    let b = diag.n_basins as f64;
    let floor = 1.0 / (2.0 * (b + 1.0));
    assert!(!diag.bridge_weights.is_empty(), "diagnostics: {diag:?}");
    assert!(
        diag.bridge_weights[0] + 1e-12 >= floor,
        "defensive weight {} < floor {floor} (B={b})",
        diag.bridge_weights[0]
    );
    assert!(
        (diag.bridge_weights[0] - MultiChartResidualBridge::defensive_floor(diag.n_basins)).abs()
            < 1e-9,
        "defensive weight {} != defensive_floor({})",
        diag.bridge_weights[0],
        diag.n_basins
    );

    let pooled = out.pooled();
    let n = pooled.len() as f64;
    // Both modes carry substantial mass.
    let frac_left_tail = pooled.iter().filter(|x| x[0] < -2.5).count() as f64 / n;
    let frac_right_tail = pooled.iter().filter(|x| x[0] > 2.5).count() as f64 / n;
    // Responsibility-weighted moments are exact component moments under the truth:
    // E[r_0] = 0.7, E[r_0 x_0] / E[r_0] = -5, E[r_1 x_0] / E[r_1] = +5.
    let mut r0_sum = 0.0;
    let mut r0_x0 = 0.0;
    let mut r1_x0 = 0.0;
    let mut x0_sum = 0.0;
    for x in &pooled {
        let r0 = left_responsibility(x);
        r0_sum += r0;
        r0_x0 += r0 * x[0];
        r1_x0 += (1.0 - r0) * x[0];
        x0_sum += x[0];
    }
    let mean_r0 = r0_sum / n;
    let cond_left = r0_x0 / r0_sum;
    let cond_right = r1_x0 / (n - r0_sum);
    let mean_x0 = x0_sum / n;
    eprintln!(
        "bimodal draws: n={} frac(x0<-2.5)={frac_left_tail:.3} frac(x0>2.5)={frac_right_tail:.3} E[r0]={mean_r0:.3} cond_left={cond_left:.3} cond_right={cond_right:.3} mean_x0={mean_x0:.3} (truth -2)",
        pooled.len()
    );
    assert!(frac_left_tail > 0.10, "left mode mass {frac_left_tail}");
    assert!(frac_right_tail > 0.10, "right mode mass {frac_right_tail}");
    assert!(
        (mean_r0 - W_LEFT).abs() < 0.08,
        "E[r0] {mean_r0} vs {W_LEFT}"
    );
    assert!(
        (cond_left + 5.0).abs() < 0.7,
        "left conditional mean {cond_left} vs -5"
    );
    assert!(
        (cond_right - 5.0).abs() < 0.9,
        "right conditional mean {cond_right} vs +5"
    );
    assert!((mean_x0 + 2.0).abs() < 1.0, "mean x0 {mean_x0} vs -2");
}

// -------------------------------------------------------------------------------------------
// Tiny-budget abstention & coupled burn-in censoring guard
// -------------------------------------------------------------------------------------------

#[test]
fn tiny_budget_abstains_honestly_without_exceeding_it() {
    let (target, _, _) = aniso_gaussian(4);
    let cfg = CascadeRunConfig {
        max_evals: 12,
        n_chains: 4,
        draws_per_chain: 100,
        seed: 1,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    eprintln!(
        "tiny: abstained={} reason={:?} total={} max={}",
        out.abstained, out.abstain_reason, out.diagnostics.total_evals, out.diagnostics.max_evals
    );
    assert!(out.abstained);
    assert!(out.abstain_reason.is_some());
    assert!(out.chains.is_empty());
    assert_eq!(out.diagnostics.max_evals, 12);
    assert!(
        out.diagnostics.total_evals <= 12,
        "total {} exceeds 12",
        out.diagnostics.total_evals
    );
}

/// Equal mixture of N(0,1) and N(shift,1), using stable log odds for the remote mode.
fn shifted_mixture(shift: f64) -> impl Target {
    let value_score = move |x: f64| {
        let a = shift * (x - 0.5 * shift);
        let b = (-a.abs()).exp();
        let w = if a >= 0.0 {
            1.0 / (1.0 + b)
        } else {
            b / (1.0 + b)
        };
        (-0.5 * x * x + a.max(0.0) + b.ln_1p(), -x + shift * w)
    };
    FnTarget::new(
        1,
        move |x: &[f64]| value_score(x[0]).0,
        move |x: &[f64], g: &mut [f64]| {
            let (lp, score) = value_score(x[0]);
            g[0] = score;
            lp
        },
    )
}

#[test]
fn coupled_burnin_completed_pairs_cannot_detect_the_missing_half_of_the_target() {
    let q = GaussianProposal::isotropic(vec![0.0], 1.0);
    for seed in 0..10 {
        let check = |shift, require| {
            let report = certify_uncensored_coupled_burnin(
                &shifted_mixture(shift),
                &q,
                1.0,
                1,
                vec![1.0],
                1,
                4,
                1_000,
                seed,
                require,
            );
            assert!(report.pairs_complete);
            assert_eq!(report.meeting_times.len(), 4);
            assert_eq!(report.n_censored, 0);
            // With four pairs the smallest positive sample mean is 1/4 > 0.05.
            assert_eq!(
                report.empirical_burn_in,
                report.meeting_times.iter().max().map(|t| t - 1)
            );
            assert_eq!(report.empirical_mean_count, Some(0.0));
            assert_eq!(report.imh_minorization, None);
            assert!(!report.certified);
            assert_eq!(report.tv_upper, 1.0);
            assert_eq!(report.burn_in, None);
            assert_eq!(report.abstain, require);
            report.meeting_times
        };
        // Same diagnostics as a matched Gaussian despite half the mass beyond x = 50.
        assert_eq!(check(0.0, false), check(100.0, true));
    }
}

#[test]
fn coupled_burnin_uses_the_proved_mixture_minorization_and_respects_the_cap() {
    let target = shifted_mixture(0.0);
    let q = MixtureProposal::defensive(GaussianProposal::isotropic(vec![0.0], 1.0), 0.5)
        .unwrap()
        .with_domination(1.0)
        .unwrap();
    // The target equals the Gaussian core. M = 2, the IMH step runs with probability
    // 1/2, and (1 - 1/4)^t first falls below 0.05 at t = 11.
    let check = |cap, pairs| {
        certify_uncensored_coupled_burnin(&target, &q, 1.0, 1, vec![1.0], 1, pairs, cap, 0, true)
    };
    let report = check(11, 1);
    assert!(
        report.pairs_complete && report.certified && !report.abstain,
        "{report:?}"
    );
    assert_eq!(report.burn_in, Some(11));
    assert!(report.imh_minorization.unwrap() <= 0.25);
    assert!((0.75_f64.powi(11)..=0.05).contains(&report.tv_upper));
    let json = serde_json::to_string(&report).unwrap();
    let saved: CoupledBurnInCertification = serde_json::from_str(&json).unwrap();
    assert_eq!(saved, report);

    let too_short = check(10, 1);
    assert!(too_short.pairs_complete && too_short.abstain);
    assert_eq!(too_short.burn_in, None);
    assert_eq!(too_short.tv_upper, 1.0);
    for incomplete in [check(1, 1), check(100, 0)] {
        assert!(!incomplete.pairs_complete && !incomplete.certified && incomplete.abstain);
        assert_eq!(incomplete.empirical_mean_count, None);
        assert_eq!(incomplete.tv_upper, 1.0);
    }
}

#[test]
fn coupled_burnin_invalid_starts_are_incomplete() {
    let target = FnTarget::new(
        1,
        |_: &[f64]| f64::NEG_INFINITY,
        |_: &[f64], _: &mut [f64]| f64::NEG_INFINITY,
    );
    let q = GaussianProposal::isotropic(vec![0.0], 1.0);
    let report =
        certify_uncensored_coupled_burnin(&target, &q, 1.0, 1, vec![1.0], 1, 4, 100, 0, true);
    assert_eq!(report.n_censored, 4);
    assert!(report.abstain && !report.pairs_complete && !report.certified);
    assert_eq!(report.empirical_burn_in, None);
}

#[test]
fn coupled_burnin_legacy_zero_is_only_empirical() {
    let old = r#"{"certified":true,"lag":1,"n_pairs":4,"n_censored":0,
        "meeting_times":[3,7,9,10],"tv_upper":0.0,"burn_in":9,"abstain":false}"#;
    let report: CoupledBurnInCertification = serde_json::from_str(old).unwrap();
    assert!(report.pairs_complete && !report.certified && report.abstain);
    assert_eq!(report.empirical_burn_in, Some(9));
    assert_eq!(report.empirical_mean_count, Some(0.0));
    assert_eq!(report.tv_upper, 1.0);
    assert_eq!(report.burn_in, None);
}

#[test]
fn coupled_burnin_rejects_impossible_saved_evidence() {
    let restore = |lag, time, beta, required| {
        serde_json::from_value::<CoupledBurnInCertification>(serde_json::json!({
            "lag":lag, "n_pairs":1, "n_censored":0, "meeting_times":[time],
            "max_iters":100, "imh_minorization":beta, "certified":required, "abstain":false
        }))
        .unwrap()
    };
    for (lag, time) in [(0, 2), (10, 10), (10, 101)] {
        let report = restore(lag, time, 0.05, true);
        assert!(report.abstain && !report.pairs_complete && !report.certified);
        assert_eq!(report.empirical_mean_count, None);
    }
    for beta in [0.99, -0.5, 0.0] {
        let report = restore(10, 11, beta, false);
        assert!(report.pairs_complete && !report.certified && !report.abstain);
        assert_eq!(report.imh_minorization, None);
        assert_eq!(report.tv_upper, 1.0);
    }
}

#[test]
fn coupled_burnin_invalid_kernel_parameters_withhold_both_results() {
    let target = shifted_mixture(0.0);
    for (eps, metric, dim) in [
        (0.0, vec![1.0], 1),
        (f64::NAN, vec![1.0], 1),
        (1.0, vec![], 1),
        (1.0, vec![-1.0], 1),
        (1.0, vec![f64::INFINITY], 1),
        (1.0, vec![1.0], 2),
    ] {
        let q = GaussianProposal::isotropic(vec![0.0; dim], 1.0);
        let report =
            certify_uncensored_coupled_burnin(&target, &q, eps, 1, metric, 1, 4, 100, 0, true);
        assert!(report.abstain && !report.pairs_complete && !report.certified);
        assert_eq!(report.empirical_mean_count, None);
    }
}

#[test]
fn required_coupled_burnin_abstains_before_fitting_any_production_kernel() {
    let target = FnTarget::new(
        1,
        |_: &[f64]| panic!("unnecessary target evaluation"),
        |_: &[f64], _: &mut [f64]| panic!("unnecessary gradient evaluation"),
    );
    for kernel in [
        CascadeKernel::WalnutsNuts,
        CascadeKernel::RowMhmc,
        CascadeKernel::MultiChartBridge,
    ] {
        let cfg = CascadeRunConfig {
            require_coupled_burnin: true,
            force_kernel: Some(kernel),
            ..CascadeRunConfig::default()
        };
        let (out, plan) = run_cascade_with_plan(&target, &cfg);
        assert!(out.abstained && out.chains.is_empty() && plan.is_none());
        assert!(
            out.abstain_reason
                .unwrap()
                .contains("not certified for production")
        );
        assert!(out.diagnostics.coupled.is_none());
        assert_eq!(out.diagnostics.total_evals, 0);
    }
}

#[test]
fn coupled_burnin_guard_censors_instead_of_conditioning() {
    let target = bimodal_t2();
    let pi0 = GaussianProposal::isotropic(vec![0.0; 4], 1.0);
    // A cap of 2 lag iterations on a target separated by 10 units: the coupled pairs
    // cannot have met, so the certificate must fail outright (tv_upper = 1) and — with
    // `require = true` — demand abstention rather than conditioning on tau <= cap.
    let cert =
        certify_uncensored_coupled_burnin(&target, &pi0, 0.25, 8, vec![1.0; 4], 1, 4, 2, 123, true);
    eprintln!("coupled guard: {cert:?}");
    assert!(!cert.certified);
    assert_eq!(cert.tv_upper, 1.0);
    assert!(cert.abstain);
    assert_eq!(cert.burn_in, None);
    assert!(cert.n_censored > 0, "expected censored pairs: {cert:?}");
    assert!(!cert.pairs_complete);
    assert_eq!(cert.empirical_burn_in, None);
    assert_eq!(cert.empirical_mean_count, None);

    // Without the requirement there is still no certificate (and no abstention flag).
    let cert2 = certify_uncensored_coupled_burnin(
        &target,
        &pi0,
        0.25,
        8,
        vec![1.0; 4],
        1,
        4,
        2,
        123,
        false,
    );
    assert!(!cert2.certified);
    assert_eq!(cert2.tv_upper, 1.0);
    assert!(!cert2.abstain);
}

#[test]
fn ill_cond_100d_gaussian_declines_stage0_in_32_grads_and_routes_to_row() {
    let dim = 100usize;
    let lo = 1e-2_f64.ln();
    let hi = 1e2_f64.ln();
    let var: Vec<f64> = (0..dim)
        .map(|j| (lo + (hi - lo) * j as f64 / (dim - 1) as f64).exp())
        .collect();
    let mean: Vec<f64> = (0..dim).map(|j| 0.01 * (j as f64) - 0.5).collect();
    let (mc, vc) = (mean.clone(), var.clone());
    let (mg, vg) = (mean.clone(), var.clone());
    let target = FnTarget::new(
        dim,
        move |x: &[f64]| {
            -0.5 * x
                .iter()
                .zip(&mc)
                .zip(&vc)
                .map(|((xi, mi), vi)| (xi - mi).powi(2) / vi)
                .sum::<f64>()
        },
        move |x: &[f64], g: &mut [f64]| {
            for i in 0..dim {
                g[i] = -(x[i] - mg[i]) / vg[i];
            }
            -0.5 * x
                .iter()
                .zip(&mg)
                .zip(&vg)
                .map(|((xi, mi), vi)| (xi - mi).powi(2) / vi)
                .sum::<f64>()
        },
    );

    let cfg = CascadeRunConfig {
        max_evals: 20_000,
        n_chains: 4,
        draws_per_chain: 100,
        seed: 100,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    assert!(
        diag.cgtt_declined_at_stage0,
        "expected Stage 0 decline: {diag:?}"
    );
    assert!(
        diag.cgtt_grad_evals <= 32,
        "too many cgtt grad evals: {}",
        diag.cgtt_grad_evals
    );
    assert_eq!(diag.kernel, Some(CascadeKernel::RowMhmc));
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);

    let stiff = 0usize;
    let slack = dim - 1;
    let (m_stiff, v_stiff, n) = pooled_stats(&out.chains, stiff);
    let (m_slack, v_slack, _) = pooled_stats(&out.chains, slack);
    assert!(n >= 200, "too few draws: {n}");
    assert!(
        (m_stiff - mean[stiff]).abs() < 0.3,
        "stiff mean err {} (got {m_stiff}, true {})",
        (m_stiff - mean[stiff]).abs(),
        mean[stiff]
    );
    assert!(
        (m_slack - mean[slack]).abs() < 35.0,
        "slack mean err {} (got {m_slack}, true {})",
        (m_slack - mean[slack]).abs(),
        mean[slack]
    );
    assert!(
        v_stiff > 0.001 && v_stiff < 0.1,
        "stiff var {v_stiff} out of tolerance (true {})",
        var[stiff]
    );
    assert!(
        v_slack > 10.0 && v_slack < 1000.0,
        "slack var {v_slack} out of tolerance (true {})",
        var[slack]
    );
}

#[test]
fn high_d_64d_non_gaussian_skips_so_d_lm_fast() {
    let d = 64usize;
    let nu = 5.0_f64;
    let target = FnTarget::new(
        d,
        move |x: &[f64]| {
            let q: f64 = x.iter().map(|v| v * v).sum();
            -0.5 * (nu + d as f64) * (1.0 + q / nu).ln()
        },
        move |x: &[f64], g: &mut [f64]| {
            let q: f64 = x.iter().map(|v| v * v).sum();
            let scale = (nu + d as f64) / (nu + q);
            for i in 0..d {
                g[i] = -scale * x[i];
            }
            -0.5 * (nu + d as f64) * (1.0 + q / nu).ln()
        },
    );
    let cfg = CascadeRunConfig {
        max_evals: 25_000,
        n_chains: 4,
        draws_per_chain: 100,
        seed: 64,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    assert!(
        !diag.cgtt_declined_at_stage0,
        "should not decline at stage 0: {diag:?}"
    );
    assert_eq!(
        diag.cgtt_rank, 0,
        "expected rank 0 (SO(d) LM skipped): {diag:?}"
    );
    assert!(
        diag.cgtt_grad_evals <= 40,
        "cgtt grad evals {} > 40 (LM likely ran)",
        diag.cgtt_grad_evals
    );
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
}

/// Elliptical densities in the principal frame z = Q^T theta.
fn rotated_elliptical<'a>(
    q: &'a [f64],
    mean: &'a [f64],
    var: &'a [f64],
    nu: Option<f64>,
) -> impl Target + 'a {
    let d = mean.len();
    let evaluate = move |theta: &[f64], grad: &mut [f64]| {
        let mut z = transpose_mul(q, d, theta);
        let mut radius2 = 0.0;
        for i in 0..d {
            let delta = z[i] - mean[i];
            z[i] = delta / var[i];
            radius2 += z[i] * delta;
        }
        let (lp, factor) = match nu {
            Some(nu) => (
                -0.5 * (nu + d as f64) * (radius2 / nu).ln_1p(),
                -(nu + d as f64) / (nu + radius2),
            ),
            None => (-0.5 * radius2, -1.0),
        };
        for (g, row) in grad.iter_mut().zip(q.chunks_exact(d)) {
            *g = factor * simd::dot(row, &z);
        }
        lp
    };
    FnTarget::new(d, move |theta: &[f64]| evaluate(theta, &mut []), evaluate)
}

#[test]
fn rotated_unimodal_student_t_4d_nu1p5_rejects_cgtt_and_routes_to_bridge() {
    let q = random_orthogonal(4, 77);
    let var = [0.5_f64, 1.0, 1.5, 2.0].map(|s| s * s);
    let target = rotated_elliptical(&q, &[0.0; 4], &var, Some(1.5));
    let cfg = CascadeRunConfig {
        max_evals: 60_000,
        n_chains: 4,
        draws_per_chain: 200,
        seed: 42,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert_eq!(diag.cgtt_rank, 0, "{diag:?}");
    assert!(!diag.cgtt_certified, "{diag:?}");
    assert!(diag.heavy_tailed, "{diag:?}");
    assert_eq!(diag.kernel, Some(CascadeKernel::MultiChartBridge));
    assert_eq!(diag.bridge_betas.first(), Some(&0.0));
    assert_eq!(diag.bridge_betas.last(), Some(&1.0));
    assert!(
        (2..=6).contains(&diag.bridge_betas.len())
            && diag.bridge_betas.windows(2).all(|w| w[0] < w[1]),
        "invalid adaptive bridge ladder: {:?}",
        diag.bridge_betas
    );
    assert!(diag.bridge_within_move > 0.0 && diag.bridge_within_move <= 1.0);
    assert!(diag.total_evals <= cfg.max_evals as u64);
}

#[test]
fn rotated_ill_cond_100d_gaussian_recovers_tight_moments() {
    let d = 100;
    let q = random_orthogonal(d, 314);
    let mean: Vec<f64> = (0..d).map(|i| 0.1 * i as f64 - 4.5).collect();
    let var: Vec<f64> = (0..d)
        .map(|i| 10_f64.powf(-2.0 + 4.0 * i as f64 / (d - 1) as f64))
        .collect();
    let target = rotated_elliptical(&q, &mean, &var, None);
    let cfg = CascadeRunConfig {
        max_evals: 20_000,
        n_chains: 4,
        draws_per_chain: 200,
        seed: 100,
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(diag.cgtt_declined_at_stage0, "{diag:?}");
    assert_eq!(diag.kernel, Some(CascadeKernel::RowMhmc));
    assert_eq!(diag.harmonic_rank, 0);
    assert!(diag.total_evals <= cfg.max_evals as u64);
    let projected: Vec<Vec<Vec<f64>>> = out
        .chains
        .iter()
        .map(|chain| chain.iter().map(|x| transpose_mul(&q, d, x)).collect())
        .collect();
    for (j, mean_tol, var_tol) in [(0, 0.03, 0.20), (d - 1, 3.0, 0.25)] {
        let (m, v, n) = pooled_stats(&projected, j);
        assert_eq!(n, 800);
        assert!(
            (m - mean[j]).abs() < mean_tol,
            "direction {j}: mean {m} vs {}",
            mean[j]
        );
        assert!(
            (v / var[j] - 1.0).abs() < var_tol,
            "direction {j}: variance {v} vs {}",
            var[j]
        );
    }
}

fn planar_config() -> CascadeRunConfig {
    CascadeRunConfig {
        max_evals: 240_000,
        draws_per_chain: 1_000,
        seed: 42,
        ..CascadeRunConfig::default()
    }
}

#[test]
fn symmetry_axis_and_rotated_2d_funnel_discovers_cgtt_rank_one() {
    let variance = 1.35_f64.powi(2);
    for angle in [0.0_f64, 0.73] {
        let (s, c) = angle.sin_cos();
        let rotate = move |t: &[f64]| [c * t[0] + s * t[1], c * t[1] - s * t[0]];
        let evaluate = move |t: &[f64], g: &mut [f64]| {
            let [x, y] = rotate(t);
            let precision = (-y).exp();
            let gx = -precision * x;
            let gy = -y / variance + 0.5 * (x * x * precision - 1.0);
            g[0] = c * gx - s * gy;
            g[1] = s * gx + c * gy;
            -0.5 * (y * y / variance + y + x * x * precision)
        };
        let target = FnTarget::new(2, move |t: &[f64]| evaluate(t, &mut [0.0; 2]), evaluate);
        // Include an off-axis anchor where neither Hessian eigenvector is the driver.
        for anchor in [[0.0; 2], [0.7, -0.2]] {
            // One Lanczos direction at the origin puts every anchor on the symmetry axis.
            let cfg = DiscoveryConfig {
                n_lanczos: if anchor == [0.0; 2] { 1 } else { 2 },
                ..DiscoveryConfig::default()
            };
            let rep = discover_conditional_subspace(&target, &anchor, &cfg).unwrap();
            assert!(rep.certified && rep.rank == 1, "{rep:?}");
            assert!(rotate(rep.map.w_a())[0].abs() < 1e-6);
        }
        let (out, plan) =
            numenomics_cascade::cascade::run_cascade_with_plan(&target, &planar_config());
        let geo = plan.unwrap().geometry;
        assert_eq!((geo.center().len(), geo.chol().len()), (2, 4));
        assert_eq!(geo.chol()[3], 1.0);
        let diag = &out.diagnostics;
        assert_eq!(diag.cgtt_rank, 1, "{diag:?}");
        assert!(diag.cgtt_certified);
        assert_eq!(diag.n_divergent, 0, "{diag:?}");
        let draws: Vec<Vec<Vec<f64>>> = out
            .chains
            .iter()
            .map(|ch| ch.iter().map(|t| rotate(t).to_vec()).collect())
            .collect();
        let (_, vx, _) = pooled_stats(&draws, 0);
        let (_, vy, _) = pooled_stats(&draws, 1);
        assert!((vy / variance - 1.0).abs() < 0.15, "driver variance {vy}");
        assert!(
            (vx / (0.5 * variance).exp() - 1.0).abs() < 0.25,
            "fiber variance {vx}"
        );
    }
}

fn fd_target(lp: impl Fn(&[f64]) -> f64 + Copy + Send + Sync) -> impl Target {
    FnTarget::new(2, lp, move |x: &[f64], g: &mut [f64]| {
        let mut p = [x[0], x[1]];
        for j in 0..2 {
            p[j] = x[j] + 1e-5;
            let plus = lp(&p);
            p[j] = x[j] - 1e-5;
            g[j] = (plus - lp(&p)) / 2e-5;
            p[j] = x[j];
        }
        lp(x)
    })
}

#[test]
fn curved_2d_banana_and_squiggle_with_fd_grad_reject_cgtt_and_sample_cleanly() {
    // Y = X^2 - 1 + N(0, 0.5^2) has kurtosis ~12.5, so 1,000 draws/chain has ~21% relative SE
    // on Var(Y) (failing ~9/20 seeds against the 25% bound); 4,000 draws/chain keeps the exact
    // same tolerance while pinning both moments reliably across libm/platform differences.
    let cfg = CascadeRunConfig {
        draws_per_chain: 4_000,
        max_evals: 960_000,
        ..planar_config()
    };
    for banana in [true, false] {
        // X ~ N(0,1), Y = f(X) + N(0, 0.5²). Both bends have zero mean.
        let target = fd_target(move |x| {
            let bend = if banana {
                x[0].powi(2) - 1.0
            } else {
                (2.0 * x[0]).sin()
            };
            -0.5 * x[0].powi(2) - 2.0 * (x[1] - bend).powi(2)
        });
        let out = run_cascade(&target, &cfg);
        let diag = &out.diagnostics;
        assert_eq!(diag.cgtt_rank, 0, "{diag:?}");
        assert_eq!(diag.kernel, Some(CascadeKernel::WalnutsNuts), "{diag:?}");
        assert!(diag.step_size > 0.02, "{diag:?}");
        assert_eq!(diag.draws_per_chain, cfg.draws_per_chain, "{diag:?}");
        let vy = if banana {
            2.25
        } else {
            0.25 + 0.5 * (1.0 - (-8.0_f64).exp())
        };
        for (j, truth) in [1.0, vy].into_iter().enumerate() {
            let (m, v, _) = pooled_stats(&out.chains, j);
            assert!(
                m.abs() < 0.12 && (v / truth - 1.0).abs() < 0.25,
                "banana={banana} coordinate {j}, mean={m}, variance={v} expected {truth}"
            );
        }
    }
}

#[test]
fn squiggle_rejects_cgtt_across_50_seeds() {
    use numenomics_cascade::cascade::{
        EvalBudget, Stopwatch, fit_cascade_plan, run_cascade_with_plan,
    };

    // Atlas passes the first xorshift64 output to CascadeRunConfig.
    fn atlas_seed(seed: u64) -> u64 {
        let mut x = seed * 0x9E37_79B9 + 1;
        x ^= x << 13;
        x ^= x >> 7;
        x ^ (x << 17)
    }

    // Test both a fast oscillation and the wider sine ridge used by Atlas.
    for (sd, amplitude, omega, noise) in [(1.5, -1.0, 5.0, 0.25), (2.2, 1.4, 1.5, 0.32)] {
        let lp = move |x: &[f64]| {
            let u = x[1] - amplitude * (omega * x[0]).sin();
            -0.5 * (x[0] / sd).powi(2) - 0.5 * (u / noise).powi(2)
        };
        let exact = FnTarget::new(2, lp, move |x: &[f64], g: &mut [f64]| {
            let u = x[1] - amplitude * (omega * x[0]).sin();
            let iu = u / (noise * noise);
            g[0] = -x[0] / (sd * sd) + iu * amplitude * omega * (omega * x[0]).cos();
            g[1] = -iu;
            lp(x)
        });
        let fd = fd_target(lp);
        for (kind, target) in [("exact", &exact as &dyn Target), ("fd", &fd)] {
            let mut moments = Vec::new();
            for seed in 0..50 {
                let cfg = CascadeRunConfig {
                    max_evals: 120_000,
                    n_chains: 2,
                    parallel_chains: false,
                    seed: if omega == 1.5 { atlas_seed(seed) } else { seed },
                    ..CascadeRunConfig::default()
                };
                let budget = EvalBudget::new(cfg.max_evals as u64);
                let plan = fit_cascade_plan(target, &cfg, &budget, &Stopwatch::start());
                let case = format!("omega={omega}, {kind}, seed={seed}");
                assert_eq!(plan.geometry.map().rank(), 0, "{case}");

                // On the Atlas ridge the local Laplace metric used to collapse
                // the step size even with a correctly rejected transport.
                if omega == 1.5 && kind == "exact" && matches!(seed, 12 | 22 | 47) {
                    assert!(plan.diagnostics.step_size > 0.02, "{case}");
                }
                if omega == 5.0 && matches!(seed, 7 | 8 | 12 | 42) {
                    // The tighter ridge needs more integration steps per draw.
                    let cfg = CascadeRunConfig {
                        max_evals: 1_000_000,
                        ..cfg
                    };
                    let (out, plan) = run_cascade_with_plan(target, &cfg);
                    assert_eq!(plan.unwrap().geometry.map().rank(), 0, "{case}");
                    assert_eq!(out.n_chains(), cfg.n_chains, "{case}");
                    assert_eq!(out.draws_per_chain(), cfg.draws_per_chain, "{case}");
                    let (mean, var, _) = pooled_stats(&out.chains, 0);
                    moments.push((mean, var / sd.powi(2) - 1.0));
                }
            }
            // Trajectories differ between platforms, so any seed may be an unlucky one. Over 200
            // seeds the runs are unbiased, with standard deviations of 0.12 (mean) and 0.08
            // (relative variance). All bounds are at least five of those, or of the average's.
            let within = |&(mean, var): &(f64, f64), bounds: (f64, f64)| {
                mean.abs() < bounds.0 && var.abs() < bounds.1
            };
            assert!(
                moments.iter().all(|m| within(m, (0.6, 0.4))),
                "omega={omega}, {kind}: {moments:?}"
            );
            let n = moments.len().max(1) as f64;
            let sum = moments
                .iter()
                .fold((0.0, 0.0), |s, m| (s.0 + m.0, s.1 + m.1));
            assert!(
                within(&(sum.0 / n, sum.1 / n), (0.3, 0.25)),
                "omega={omega}, {kind}: {moments:?}"
            );
        }
    }
}

#[test]
fn planar_routing_distinguishes_repeated_folds_from_a_single_bend() {
    use numenomics_cascade::cascade::{EvalBudget, PlanKernel, Stopwatch, fit_cascade_plan};

    let folded = fd_target(|x| {
        -0.5 * (x[0] / 2.2).powi(2) - 0.5 * ((x[1] - 1.4 * (1.5 * x[0]).sin()) / 0.32).powi(2)
    });
    let bend = fd_target(|x| {
        -0.5 * (x[0] / 1.6).powi(2) - 0.5 * ((x[1] - 0.45 * (x[0].powi(2) - 1.0)) / 0.35).powi(2)
    });
    for seed in [42, 1, 7, 123, 2026] {
        let cfg = CascadeRunConfig {
            max_evals: 120_000,
            n_chains: 2,
            seed,
            ..CascadeRunConfig::default()
        };
        for (target, expected) in [
            (&folded as &dyn Target, CascadeKernel::MultiChartBridge),
            (&bend as &dyn Target, CascadeKernel::WalnutsNuts),
        ] {
            let budget = EvalBudget::new(cfg.max_evals as u64);
            let plan = fit_cascade_plan(target, &cfg, &budget, &Stopwatch::start());
            assert_eq!(
                plan.diagnostics.kernel,
                Some(expected),
                "seed {seed}: {:?}",
                plan.diagnostics
            );
            assert!(budget.used() as f64 <= cfg.max_evals as f64 * cfg.warmup_frac);
            if let PlanKernel::Nuts { config, .. } = plan.kernel {
                assert!(config.enable_walnuts_microstep && config.walnuts_randomized);
            }
        }
    }
}

#[test]
fn connected_2d_donut_ring_is_not_fragmented_into_bridge() {
    let target = fd_target(|x| -0.5 * ((x[0].hypot(x[1]) - 2.5) / 0.30).powi(2));
    let out = run_cascade(&target, &planar_config());
    assert_eq!(
        out.diagnostics.kernel,
        Some(CascadeKernel::WalnutsNuts),
        "{:?}",
        out.diagnostics
    );
    let mut counts = [0; 4];
    for x in out.chains.iter().flatten() {
        counts[usize::from(x[0] > 0.0) + 2 * usize::from(x[1] > 0.0)] += 1;
    }
    let n: usize = counts.iter().sum();
    assert!(
        counts.iter().all(|&k| k as f64 > 0.18 * n as f64),
        "{counts:?}"
    );
}

#[test]
fn nested_2d_spike_and_slab_discovers_spike_and_routes_to_bridge() {
    let target = fd_target(|x| {
        let component =
            |dx: f64, dy: f64, sd: f64| -0.5 * (dx * dx + dy * dy) / sd.powi(2) - 2.0 * sd.ln();
        log_sum_exp(&[
            component(x[0], x[1], 1.6),
            component(x[0] - 1.0, x[1] + 0.8, 0.07),
        ])
    });
    let out = run_cascade(&target, &planar_config());
    let diag = &out.diagnostics;
    assert!(diag.n_basins_effective >= 2, "{diag:?}");
    assert_eq!(
        diag.kernel,
        Some(CascadeKernel::MultiChartBridge),
        "{diag:?}"
    );
    let draws = out.pooled();
    let spike = draws
        .iter()
        .filter(|x| (x[0] - 1.0).hypot(x[1] + 0.8) < 0.35)
        .count();
    let mass = spike as f64 / draws.len() as f64;
    assert!((0.38..=0.62).contains(&mass), "spike mass={mass}, {diag:?}");
}

#[test]
fn heavy_tailed_2d_student_t_rejects_cgtt_and_routes_to_bridge() {
    let a = core::f64::consts::FRAC_1_SQRT_2;
    let q = [a, -a, a, a];
    let target = rotated_elliptical(&q, &[0.0; 2], &[1.72, 0.28], Some(1.8));
    let out = run_cascade(&target, &planar_config());
    let diag = &out.diagnostics;
    assert_eq!(diag.cgtt_rank, 0, "{diag:?}");
    assert!(diag.heavy_tailed, "{diag:?}");
    assert_eq!(diag.kernel, Some(CascadeKernel::MultiChartBridge));
}

// -------------------------------------------------------------------------------------------
// Regression tests: GL(d) pre-whitened CGTT, budget-exhaustion step size, cancel, thinning
// -------------------------------------------------------------------------------------------

/// Two-driver 10D funnel under a general invertible affine map `u = Q diag(s) R z + b`
/// (`Q, R in O(10)`, `s_i` spanning `[0.4, 2.5]`). Because `R` mixes drivers and fibers before
/// anisotropic scaling, the fiber subspace is oblique in `u`-space so raw `O(d)` discovery
/// cannot orthogonalize it, whereas local-Hessian pre-whitening restores exact orthogonality.
fn gl_two_driver_funnel() -> impl Target {
    let d = 10_usize;
    let q = random_orthogonal(d, 2027);
    let r = random_orthogonal(d, 4099);
    let s = [0.4, 2.5, 0.5, 1.8, 0.7, 2.2, 0.6, 1.5, 0.9, 2.1];
    let b = [0.3, -0.5, 0.2, 0.4, -0.3, 0.1, -0.2, 0.6, -0.4, 0.5];
    let eval = move |u: &[f64], g_u: &mut [f64]| {
        let delta: Vec<f64> = u.iter().zip(&b).map(|(ui, bi)| ui - bi).collect();
        let qt_delta = transpose_mul(&q, d, &delta);
        let scaled: Vec<f64> = qt_delta.iter().zip(&s).map(|(x, si)| x / si).collect();
        let z = transpose_mul(&r, d, &scaled);

        let e0 = (-z[0]).exp();
        let e1 = (-z[1]).exp();
        let s0: f64 = z[2..6].iter().map(|v| v * v).sum();
        let s1: f64 = z[6..10].iter().map(|v| v * v).sum();
        let lp = -0.5 * (z[0] * z[0] / 4.0 + z[1] * z[1] / 4.0)
            - 2.0 * z[0]
            - 2.0 * z[1]
            - 0.5 * e0 * s0
            - 0.5 * e1 * s1;
        if g_u.len() == d {
            let mut gz = vec![0.0; d];
            gz[0] = -z[0] / 4.0 - 2.0 + 0.5 * e0 * s0;
            gz[1] = -z[1] / 4.0 - 2.0 + 0.5 * e1 * s1;
            for i in 2..6 {
                gz[i] = -z[i] * e0;
            }
            for i in 6..10 {
                gz[i] = -z[i] * e1;
            }
            // g_u = (A^{-1})^T g_z = Q diag(1/s) R g_z.
            let mut r_gz = vec![0.0; d];
            for i in 0..d {
                r_gz[i] = (0..d).map(|j| r[i * d + j] * gz[j]).sum::<f64>() / s[i];
            }
            for i in 0..d {
                g_u[i] = (0..d).map(|j| q[i * d + j] * r_gz[j]).sum();
            }
        }
        lp
    };
    let eval_val = eval.clone();
    FnTarget::new(d, move |u: &[f64]| eval_val(u, &mut []), eval)
}

#[test]
fn gl_anisotropically_scaled_2driver_funnel_discovers_rank_two_via_prewhitening() {
    let target = gl_two_driver_funnel();
    let cfg = CascadeRunConfig {
        max_evals: 35_000,
        n_chains: 4,
        draws_per_chain: 200,
        seed: 707,
        ..CascadeRunConfig::default()
    };
    let (out, plan) = run_cascade_with_plan(&target, &cfg);
    let plan = plan.expect("fitted plan");
    let diag = &out.diagnostics;
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert_eq!(
        diag.cgtt_rank, 2,
        "expected rank 2 via GL(d) prewhitening: {diag:?}"
    );
    assert!(diag.cgtt_certified, "expected certified CGTT: {diag:?}");
    assert!(
        plan.geometry.pre().is_some(),
        "expected outer affine pre-whitener"
    );
    assert!(diag.total_evals <= cfg.max_evals as u64);

    // Verify composite LatentGeometry round-trip and exact LatentTarget gradient chain rule.
    let geo = &plan.geometry;
    let lt = geo.pullback(&target);
    let d = target.dim();
    let mut rng = Substream::new(909, PhaseDomain::Pilot, 0, 0);
    for _ in 0..8 {
        let y: Vec<f64> = (0..d).map(|_| 0.5 * rng.normal_f64()).collect();
        let theta = geo.to_theta(&y);
        let y_back = geo.from_theta(&theta);
        let rt_err: f64 = y
            .iter()
            .zip(&y_back)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(rt_err < 1e-8, "round-trip error {rt_err}");

        let mut g = vec![0.0; d];
        let lp = lt.log_density_grad(&y, &mut g);
        assert!(lp.is_finite());
        // Verify exact normalized change-of-variables density:
        // log p_Y(y) = log p_Theta(to_theta(y)) + log|det J_CGTT(xi)| + log|det L| + log|det pre_L|.
        let mut expected_lad = plan.geometry.map().log_abs_det(
            &plan.geometry.map().inverse_latent(&{
                let mut w = theta.clone();
                if let Some((pc, pl)) = plan.geometry.pre() {
                    for (wi, ci) in w.iter_mut().zip(pc) {
                        *wi -= ci;
                    }
                    numenomics_cascade::linalg::solve_lower(pl, d, &mut w);
                }
                w
            })[..diag.cgtt_rank],
        );
        let chol = plan.geometry.chol();
        for i in 0..d {
            expected_lad += chol[i * d + i].abs().ln();
        }
        if let Some((_, pl)) = plan.geometry.pre() {
            for i in 0..d {
                expected_lad += pl[i * d + i].abs().ln();
            }
        }
        let lp_expected = target.log_density(&theta) + expected_lad;
        assert!(
            (lp - lp_expected).abs() < 1e-9,
            "pullback log_density {lp} != exact change-of-variables {lp_expected}"
        );
        let h = 1e-6;
        let mut yp = y.clone();
        for j in 0..d {
            yp[j] = y[j] + h;
            let lp_p = lt.log_density(&yp);
            yp[j] = y[j] - h;
            let lp_m = lt.log_density(&yp);
            yp[j] = y[j];
            let fd = (lp_p - lp_m) / (2.0 * h);
            let tol = 1e-4 * (1.0 + fd.abs());
            assert!(
                (g[j] - fd).abs() <= tol,
                "coord {j}: analytic grad {} vs fd {fd}",
                g[j]
            );
        }
    }
}

#[test]
fn tight_warmup_budget_does_not_collapse_nuts_step_size() {
    // Curved 4D banana-like ridge where a very tight warmup budget forces Stage A/B guards
    // to exhaust mid-retune; dual averaging must break cleanly instead of collapsing to 1e-7.
    let target = FnTarget::new(
        4,
        |x: &[f64]| {
            let r1 = x[1] - (x[0] * x[0] - 1.0);
            let r2 = x[2] - 0.5 * x[1];
            let r3 = x[3] + 0.5 * x[0];
            -0.5 * x[0] * x[0] - 2.0 * r1 * r1 - 2.0 * r2 * r2 - 2.0 * r3 * r3
        },
        |x: &[f64], g: &mut [f64]| {
            let r1 = x[1] - (x[0] * x[0] - 1.0);
            let r2 = x[2] - 0.5 * x[1];
            let r3 = x[3] + 0.5 * x[0];
            g[0] = -x[0] + 8.0 * r1 * x[0] - 2.0 * r3;
            g[1] = -4.0 * r1 + 2.0 * r2;
            g[2] = -4.0 * r2;
            g[3] = -4.0 * r3;
            -0.5 * x[0] * x[0] - 2.0 * r1 * r1 - 2.0 * r2 * r2 - 2.0 * r3 * r3
        },
    );
    let cfg = CascadeRunConfig {
        max_evals: 4_000,
        warmup_frac: 0.10,
        n_chains: 4,
        draws_per_chain: 80,
        seed: 314,
        force_kernel: Some(CascadeKernel::WalnutsNuts),
        ..CascadeRunConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    let diag = &out.diagnostics;
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(
        diag.step_size > 1e-4,
        "NUTS step size collapsed on budget exhaustion: {diag:?}"
    );
    assert!(
        out.draws_per_chain() >= 20,
        "production draws starved ({} draws): {diag:?}",
        out.draws_per_chain()
    );
    assert!(diag.total_evals <= cfg.max_evals as u64);
    let (_, v0, _) = pooled_stats(&out.chains, 0);
    assert!(v0 > 0.05, "chains failed to move (var={v0}): {diag:?}");
}

#[test]
fn discover_conditional_subspace_with_cancel_stops_cleanly() {
    use core::sync::atomic::{AtomicUsize, Ordering};

    let q = random_orthogonal(10, 77);
    let target = rotated_funnel(q);
    let cfg = DiscoveryConfig::default();

    // Immediate cancellation before Stage 0.
    let rep_imm = discover_conditional_subspace_with_cancel(&target, &[0.0; 10], &cfg, || true)
        .expect("immediate cancel must return Ok");
    assert_eq!(rep_imm.rank, 0);
    assert!(!rep_imm.certified);
    assert!(rep_imm.map.is_identity());
    assert_eq!(rep_imm.grad_evals, 0);

    // Mid-run cancellation after a few cancel polls.
    let polls = AtomicUsize::new(0);
    let rep_mid = discover_conditional_subspace_with_cancel(&target, &[0.0; 10], &cfg, || {
        polls.fetch_add(1, Ordering::Relaxed) >= 3
    })
    .expect("mid-run cancel must return Ok");
    assert_eq!(rep_mid.rank, 0);
    assert!(!rep_mid.certified);
    assert!(rep_mid.map.is_identity());
    assert!(
        rep_mid.grad_evals < 400,
        "expected early stop before full anchor sweep, got {} grads",
        rep_mid.grad_evals
    );
}

#[test]
fn pretrained_nuts_until_latches_one_shot_stop_and_bridge_retains_partial_chunk_rounds() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use numenomics_algo::nuts::{
        LowRankDiagMetric, NutsConfig, run_nuts_chain_with_pretrained_metric_until,
    };
    use numenomics_cascade::cascade::{BridgeChart, BridgeRunConfig, RowMhmcConfig, WindowOrigin};
    use numenomics_core::golden::StandardNormal;
    use numenomics_core::oracle::DensityOracle;

    // One-shot `should_stop` returning true only once during retune must latch and prevent
    // production draws from resuming on the aborted transition's state.
    let calls = AtomicUsize::new(0);
    let oracle = StandardNormal::new(2);
    let mut ev = oracle.acquire_evaluator().expect("evaluator");
    let out = run_nuts_chain_with_pretrained_metric_until(
        &mut ev,
        &[0.2, -0.3],
        LowRankDiagMetric::diagonal(&[1.0, 1.0]),
        0.2,
        10,
        15,
        &NutsConfig::default(),
        42,
        0,
        || calls.fetch_add(1, Ordering::Relaxed) == 3,
        |_, _| {},
    )
    .expect("latched stop must succeed");
    assert!(
        out.draws.is_empty(),
        "latched stop during retune must produce 0 production draws, got {}",
        out.draws.len() / 2
    );

    // Bridge `run_deo_until` retains completed rounds when a later round triggers cancellation.
    let target = bimodal_t2();
    let charts = vec![
        BridgeChart::diagonal(vec![0.0; 4], &[4.0; 4], None).expect("broad"),
        BridgeChart::diagonal(vec![-3.0, 0.0, 0.0, 0.0], &[1.0; 4], None).expect("left"),
        BridgeChart::diagonal(vec![3.0, 0.0, 0.0, 0.0], &[1.0; 4], None).expect("right"),
    ];
    let bridge = MultiChartResidualBridge::new(&target, charts, &[0.2, 0.4, 0.4]).expect("bridge");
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
        .map(|_| bridge.exact_reference_draw(&mut rng))
        .collect();
    let polls = AtomicUsize::new(0);
    // Round 0 has 1 pre-round poll + 2 non-zero replicas * 2 polls + 1 swap poll = 6 polls.
    // Triggering stop during round 2 (poll >= 14) must retain rounds 0 and 1.
    let run = bridge
        .run_deo_until(&init, &bcfg, 5, 1, 777, || {
            polls.fetch_add(1, Ordering::Relaxed) >= 14
        })
        .expect("deo_until");
    assert_eq!(run.draws.len(), 2, "expected 2 retained rounds before stop");
}
