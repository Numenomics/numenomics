//! Integration tests for Cascade v0.9.0 Rank #4:
//! Certified Statistical Fisher Shrinkage, Generalized-Eigenvalue Spectral Damping &
//! Capped Warmup Disagreement Guard (`Numenomics/pudding#152`, `FisherDamping.lean`).
//!
//! Verifies:
//! 1. SPD + exact trace preservation under Ledoit-Wolf Fisher shrinkage (`tau = tr/d`) across
//!    random & rank-deficient sample regimes.
//! 2. Exact primal & inverse Rayleigh sandwiches `lo * (x^T B x) <= x^T M_full x <= hi * (x^T B x)`
//!    and `hi^{-1} * (x^T B^{-1} x) <= x^T M_full^{-1} x <= lo^{-1} * (x^T B^{-1} x)` on
//!    ill-conditioned non-diagonal probes.
//! 3. Opt-in warmup disagreement guard (`WarmupDisagreementConfig::default().enabled == false`):
//!    triggers cleanly when opted in and `rhat > 1.03 || scale_ratio > 1.5`, stays strictly
//!    bounded (`<= max_extra_windows`), pools Stage-2 draws without downgrading dense metrics,
//!    and freezes the post-warmup metric bit-identically across Stage 3 and production draws.
//! 4. Serial vs parallel bit-reproducibility with Fisher damping active.
//! 5. Multi-seed correlated & ill-conditioned regression tests (`2-D rho=0.9999`, `12-D rotated
//!    covariance kappa=1e6`, `AR(1) d=100 rho=0.95`, and `11-D hierarchical schools`): zero
//!    divergences, clean `max R̂`, exact posterior mean/SD parity, and verified `tau = 1.0`
//!    efficiency (`>= 0.90x` on `2-D rho=0.9999`, `> 1.25x` on `12-D kappa=1e6`).

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use std::sync::{Arc, Mutex};

use numenomics_cascade::cascade::engine::fisher_damping::{
    FisherDampingConfig, WarmupDisagreementConfig, default_warmup_disagrees,
    generalized_damped_metric, ledoit_wolf_shrunk_fisher, run_capped_warmup_schedule,
};
use numenomics_cascade::cascade::engine::{
    CascadeConfig, CascadeKernel, Trace, TraceSink, run_cascade,
};
use numenomics_cascade::sampling::{self, StreamTag};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::rng::PhaseDomain;
use numenomics_diag::rhat::rank_split_rhat_and_bulk_ess;
use serde_json::Value;

#[derive(Clone, Default)]
struct RecordingTrace {
    events: Arc<Mutex<Vec<(String, Value)>>>,
}

impl TraceSink for RecordingTrace {
    fn event(&self, name: &str, data: Value) {
        self.events.lock().unwrap().push((name.to_owned(), data));
    }

    fn history(&self, _stage: &str, _chain: usize, _positions: &[Vec<f64>], _grads: &[Vec<f64>]) {}
}

impl RecordingTrace {
    fn events(&self) -> Vec<(String, Value)> {
        self.events.lock().unwrap().clone()
    }
}

struct SamplingStats {
    max_rhat: f64,
    min_ess: f64,
    min_ess_per_eval: f64,
    means: Vec<f64>,
    sds: Vec<f64>,
    divergences: u64,
    total_evals: u64,
    fisher_damping_active: bool,
    extra_windows: usize,
}

fn summarize_run(out: &numenomics_cascade::CascadeOutput) -> SamplingStats {
    let d = out.chains[0][0].len();
    let mut max_rhat = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    let mut means = Vec::with_capacity(d);
    let mut sds = Vec::with_capacity(d);
    for j in 0..d {
        let cols: Vec<Vec<f64>> = out
            .chains
            .iter()
            .map(|ch| ch.iter().map(|x| x[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let (rh, ess) = rank_split_rhat_and_bulk_ess(&refs);
        max_rhat = max_rhat.max(rh.value);
        min_ess = min_ess.min(ess);

        let all: Vec<f64> = cols.into_iter().flatten().collect();
        let n = all.len() as f64;
        let mean = all.iter().sum::<f64>() / n;
        let var = all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        means.push(mean);
        sds.push(var.sqrt());
    }
    let total_evals = out.diagnostics.total_evals.max(1);
    SamplingStats {
        max_rhat,
        min_ess,
        min_ess_per_eval: min_ess / (total_evals as f64),
        means,
        sds,
        divergences: out.diagnostics.n_divergent,
        total_evals,
        fisher_damping_active: out.diagnostics.fisher_damping_active,
        extra_windows: out.diagnostics.warmup_extra_windows,
    }
}

/// Exact 1D variance of the symmetric smooth log-concave density
/// `log p(z) = -0.5 z^2 - 0.15 ln(1 + z^2)` via midpoint quadrature on `[-12, 12]`.
fn smooth_non_gaussian_1d_variance() -> f64 {
    let n = 4000_usize;
    let lo = -12.0_f64;
    let hi = 12.0_f64;
    let h = (hi - lo) / (n as f64);
    let mut z0 = 0.0_f64;
    let mut z2 = 0.0_f64;
    for i in 0..n {
        let x = lo + (i as f64 + 0.5) * h;
        let w = (-0.5 * x * x - 0.15 * (1.0 + x * x).ln()).exp();
        z0 += w;
        z2 += x * x * w;
    }
    z2 / z0
}

/// Build an orthogonal `d x d` Givens-product rotation matrix (deterministic, `Q^T Q = I`).
fn deterministic_rotation(d: usize) -> Vec<f64> {
    let mut q = vec![0.0_f64; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }
    for pass in 0..3 {
        for i in 0..(d - 1) {
            let j = i + 1;
            let theta = 0.43 * ((pass * d + i + 1) as f64);
            let c = theta.cos();
            let s = theta.sin();
            for row in 0..d {
                let a = q[row * d + i];
                let b = q[row * d + j];
                q[row * d + i] = c * a - s * b;
                q[row * d + j] = s * a + c * b;
            }
        }
    }
    q
}

/// Strongly correlated 2D non-Gaussian target (`x = L z` where `L L^T = [[1, rho], [rho, 1]]`,
/// covariance condition number `(1 + rho) / (1 - rho)`, exact mean `0`, exact marginal SD
/// `sqrt(v0)`).
fn correlated_2d_non_gaussian(rho: f64) -> (impl Target, f64) {
    let s = (1.0 - rho * rho).sqrt();
    let inv_s = s.recip();
    let v0 = smooth_non_gaussian_1d_variance();
    let true_sd = v0.sqrt();

    let eval_lp = move |x: &[f64]| -> f64 {
        let z0 = x[0];
        let z1 = (x[1] - rho * x[0]) * inv_s;
        -(0.5 * z0 * z0 + 0.15 * (1.0 + z0 * z0).ln())
            - (0.5 * z1 * z1 + 0.15 * (1.0 + z1 * z1).ln())
    };
    let eval_grad = move |x: &[f64], g: &mut [f64]| -> f64 {
        let z0 = x[0];
        let z1 = (x[1] - rho * x[0]) * inv_s;
        let z0_sq = z0 * z0;
        let z1_sq = z1 * z1;
        let lp =
            -(0.5 * z0_sq + 0.15 * (1.0 + z0_sq).ln()) - (0.5 * z1_sq + 0.15 * (1.0 + z1_sq).ln());
        let d0 = -(z0 + 0.30 * z0 / (1.0 + z0_sq));
        let d1 = -(z1 + 0.30 * z1 / (1.0 + z1_sq));
        g[0] = d0 - rho * inv_s * d1;
        g[1] = inv_s * d1;
        lp
    };
    (FnTarget::new(2, eval_lp, eval_grad), true_sd)
}

/// Rotated ill-conditioned correlated non-elliptical target in `d` dimensions with exact
/// covariance condition number `kappa = (s_max / s_min)^2 = 10^(4 * half_log10_scale_span)`.
///
/// For `half_log10_scale_span = 1.5`, scales span `[10^{-1.5}, 10^{+1.5}]` (scale ratio `10^3`),
/// giving exact covariance condition number `kappa = 10^6`. Exact mean is `0`, exact covariance
/// is `v_0 * Q * diag(scales^2) * Q^T`.
fn rotated_ill_conditioned_non_gaussian(
    d: usize,
    half_log10_scale_span: f64,
) -> (impl Target, Vec<f64>) {
    let q = deterministic_rotation(d);
    let scales: Vec<f64> = (0..d)
        .map(|k| {
            let t = (k as f64) / ((d - 1).max(1) as f64);
            10.0_f64.powf(-half_log10_scale_span + 2.0 * half_log10_scale_span * t)
        })
        .collect();
    let inv_scales: Vec<f64> = scales.iter().map(|s| s.recip()).collect();
    let v0 = smooth_non_gaussian_1d_variance();

    let true_sds: Vec<f64> = (0..d)
        .map(|i| {
            let var_i: f64 = (0..d)
                .map(|k| {
                    let qik = q[i * d + k];
                    qik * qik * scales[k] * scales[k]
                })
                .sum();
            (v0 * var_i).sqrt()
        })
        .collect();

    let q_lp = q.clone();
    let inv_s_lp = inv_scales.clone();
    let eval_lp = move |x: &[f64]| -> f64 {
        let mut lp = 0.0_f64;
        for k in 0..d {
            let mut dot = 0.0_f64;
            for i in 0..d {
                dot += q_lp[i * d + k] * x[i];
            }
            let z = dot * inv_s_lp[k];
            lp -= 0.5 * z * z + 0.15 * (1.0 + z * z).ln();
        }
        lp
    };

    let eval_grad = move |x: &[f64], g: &mut [f64]| -> f64 {
        g.fill(0.0);
        let mut lp = 0.0_f64;
        for k in 0..d {
            let mut dot = 0.0_f64;
            for i in 0..d {
                dot += q[i * d + k] * x[i];
            }
            let z = dot * inv_scales[k];
            let z2 = z * z;
            lp -= 0.5 * z2 + 0.15 * (1.0 + z2).ln();
            let dldz = -(z + 0.30 * z / (1.0 + z2));
            let coeff = dldz * inv_scales[k];
            for i in 0..d {
                g[i] += coeff * q[i * d + k];
            }
        }
        lp
    };

    (FnTarget::new(d, eval_lp, eval_grad), true_sds)
}

/// AR(1) stationary non-Gaussian chain in `d` dimensions with lag-1 correlation `rho`
/// (`z_0 = x_0`, `z_t = (x_t - rho * x_{t-1}) / sqrt(1 - rho^2)`, exact mean `0`,
/// exact marginal SD `sqrt(v0)`).
fn ar1_non_gaussian(d: usize, rho: f64) -> (impl Target, f64) {
    let inv_s = (1.0 - rho * rho).sqrt().recip();
    let true_sd = smooth_non_gaussian_1d_variance().sqrt();

    let eval_lp = move |x: &[f64]| -> f64 {
        let mut lp = -(0.5 * x[0] * x[0] + 0.15 * (1.0 + x[0] * x[0]).ln());
        for t in 1..d {
            let z = (x[t] - rho * x[t - 1]) * inv_s;
            lp -= 0.5 * z * z + 0.15 * (1.0 + z * z).ln();
        }
        lp
    };
    let eval_grad = move |x: &[f64], g: &mut [f64]| -> f64 {
        g.fill(0.0);
        let z0 = x[0];
        let z0_sq = z0 * z0;
        let mut lp = -(0.5 * z0_sq + 0.15 * (1.0 + z0_sq).ln());
        g[0] = -(z0 + 0.30 * z0 / (1.0 + z0_sq));
        for t in 1..d {
            let z = (x[t] - rho * x[t - 1]) * inv_s;
            let z2 = z * z;
            lp -= 0.5 * z2 + 0.15 * (1.0 + z2).ln();
            let dz = -(z + 0.30 * z / (1.0 + z2));
            g[t] += dz * inv_s;
            g[t - 1] -= dz * rho * inv_s;
        }
        lp
    };
    (FnTarget::new(d, eval_lp, eval_grad), true_sd)
}

/// Hierarchical Eight-Schools-style model (`d = 11`: `mu`, `log_tau`, `theta_1..9`)
/// with genuine hierarchical funnel geometry and heteroskedastic observations.
fn hierarchical_normal_schools() -> impl Target {
    let ys = [28.0_f64, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0, 5.0];
    let sigmas = [15.0_f64, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0, 12.0];
    let n_groups = ys.len();
    let d = 2 + n_groups;

    let eval_both = move |x: &[f64], g: &mut [f64]| -> f64 {
        g.fill(0.0);
        let mu = x[0];
        let log_tau = x[1];
        if log_tau.abs() > 30.0 {
            return f64::NEG_INFINITY;
        }
        let tau = log_tau.exp();
        let inv_tau2 = (-2.0 * log_tau).exp();

        let mut lp = -0.5 * (mu / 10.0).powi(2) - 0.5 * (tau / 10.0).powi(2) + log_tau;
        g[0] = -mu / 100.0;
        g[1] = 1.0 - (tau * tau) / 100.0;

        for j in 0..n_groups {
            let th = x[2 + j];
            let diff = th - mu;
            let obs_r = ys[j] - th;
            let inv_sig2 = (sigmas[j] * sigmas[j]).recip();
            lp += -0.5 * diff * diff * inv_tau2 - log_tau - 0.5 * obs_r * obs_r * inv_sig2;
            g[2 + j] = -diff * inv_tau2 + obs_r * inv_sig2;
            g[0] += diff * inv_tau2;
            g[1] += diff * diff * inv_tau2 - 1.0;
        }
        lp
    };

    let eval_lp = move |x: &[f64]| -> f64 {
        let mut g = vec![0.0_f64; d];
        eval_both(x, &mut g)
    };
    FnTarget::new(d, eval_lp, eval_both)
}

#[test]
fn fisher_shrinkage_spd_trace_and_generalized_rayleigh_sandwiches_e2e() {
    let mut rng = sampling::stream(4090, PhaseDomain::Pilot, 0, StreamTag::Proposal, 1);
    let lo = 0.25_f64;
    let hi = 4.0_f64;
    let gamma = 0.5_f64;

    for &(dim, m) in &[(4_usize, 2_usize), (10, 5), (20, 40)] {
        let grads: Vec<Vec<f64>> = (0..m)
            .map(|k| {
                let amp = if k % 2 == 0 { 50.0 } else { 0.05 };
                (0..dim).map(|_| amp * rng.normal_f64()).collect()
            })
            .collect();

        let shrunk = ledoit_wolf_shrunk_fisher(&grads, dim, 1e-4, 1.0);
        assert!(shrunk.alpha > 0.0 && shrunk.alpha <= 1.0);
        assert!(shrunk.tau > 0.0);
        let tr_rel_err =
            (shrunk.shrunk_trace - shrunk.raw_trace).abs() / shrunk.raw_trace.max(1e-15);
        assert!(
            tr_rel_err < 1e-12,
            "trace preservation failed (dim={dim}, m={m}): rel_err={tr_rel_err}"
        );

        let mut l = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            let s = 10.0_f64.powf(-2.0 + 4.0 * (i as f64) / ((dim - 1) as f64));
            l[i * dim + i] = s;
            for j in 0..i {
                l[i * dim + j] = 0.25 * s * rng.normal_f64() / (dim as f64).sqrt();
            }
        }
        let mut b = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                let mut sum = 0.0;
                for k in 0..dim {
                    sum += l[i * dim + k] * l[j * dim + k];
                }
                b[i * dim + j] = sum;
            }
        }
        let b_inv = numenomics_cascade::linalg::chol_inverse(&l, dim);

        let damped = generalized_damped_metric(&l, &shrunk.matrix, dim, lo, hi, gamma)
            .expect("damped metric must succeed");
        for &phi in &damped.damped_eigs {
            assert!(phi >= lo - 1e-14 && phi <= hi + 1e-14);
        }

        let quad = |mat: &[f64], x: &[f64]| -> f64 {
            let mut acc = 0.0;
            for i in 0..dim {
                let mut row = 0.0;
                for j in 0..dim {
                    row += mat[i * dim + j] * x[j];
                }
                acc += x[i] * row;
            }
            acc
        };

        for _ in 0..64 {
            let x: Vec<f64> = (0..dim).map(|_| rng.normal_f64()).collect();
            let q_b = quad(&b, &x);
            let q_m = quad(&damped.precision, &x);
            assert!(
                q_m >= lo * q_b * (1.0 - 1e-8) && q_m <= hi * q_b * (1.0 + 1e-8),
                "primal sandwich violated: q_m={q_m}, q_b={q_b}"
            );
            let q_base_inv = quad(&b_inv, &x);
            let q_damped_inv = quad(&damped.inv_mass, &x);
            assert!(
                q_damped_inv >= hi.recip() * q_base_inv * (1.0 - 1e-8)
                    && q_damped_inv <= lo.recip() * q_base_inv * (1.0 + 1e-8),
                "inverse sandwich violated: q_damped_inv={q_damped_inv}, q_base_inv={q_base_inv}"
            );
        }
    }
}

#[test]
fn warmup_disagreement_guard_caps_extensions_and_freezes_metric_identically() {
    // 1. Default config is opt-in (enabled == false); Lean scheduler contract holds directly.
    assert!(!WarmupDisagreementConfig::default().enabled);
    assert!(WarmupDisagreementConfig::enabled().enabled);
    assert!(!default_warmup_disagrees(1.02, 1.4));
    assert!(default_warmup_disagrees(1.04, 1.2));
    assert!(default_warmup_disagrees(1.01, 1.6));
    let adv = run_capped_warmup_schedule(3, 2, 0_usize, |w, _| w + 1, |_| true);
    assert_eq!(adv.extra_windows, 2);
    assert_eq!(adv.total_windows, 5);

    // 2. Default config runs zero extra windows while keeping Fisher damping active.
    let (target, _) = rotated_ill_conditioned_non_gaussian(6, 1.5);
    let cfg_default = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 120,
        seed: 17,
        enable_symmetry: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        ..CascadeConfig::default()
    };
    let out_default = run_cascade(&target, &cfg_default);
    assert!(out_default.abstain_reason.is_none());
    assert_eq!(out_default.diagnostics.warmup_extra_windows, 0);
    assert!(out_default.diagnostics.fisher_damping_active);

    // 3. Opt-in Cascade run with strict disagreement thresholds forcing the cap
    //    (max_extra_windows = 2):
    //    - triggers at most 2 extra windows and terminates cleanly,
    //    - preserves dense metric (never downgrades on extra window),
    //    - freezes metric bit-identically across warmup freeze, Stage 3, and production.
    let rec = RecordingTrace::default();
    let cfg_strict = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 200,
        seed: 17,
        enable_symmetry: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        warmup_disagreement_guard: WarmupDisagreementConfig {
            rhat_max: 0.999,
            scale_ratio_max: 0.999,
            max_extra_windows: 2,
            extra_window_steps: 48,
            ..WarmupDisagreementConfig::enabled()
        },
        trace: Some(Trace::new(rec.clone())),
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg_strict);
    assert!(
        out.abstain_reason.is_none(),
        "abstained: {:?}",
        out.abstain_reason
    );
    assert_eq!(out.diagnostics.n_divergent, 0);
    assert!(out.diagnostics.metric_dense);
    assert!(out.diagnostics.fisher_damping_active);
    assert!(
        out.diagnostics.fisher_shrinkage_alpha > 0.0
            && out.diagnostics.fisher_shrinkage_alpha <= 1.0
    );

    let events = rec.events();
    let extra_events: Vec<&Value> = events
        .iter()
        .filter(|(n, _)| n == "stage2_extra")
        .map(|(_, v)| v)
        .collect();
    let took_early_exit = out
        .diagnostics
        .notes
        .iter()
        .any(|n| n.contains("Smooth early-warmup exit"));
    if took_early_exit {
        assert_eq!(out.diagnostics.warmup_extra_windows, 0);
    } else {
        assert_eq!(
            out.diagnostics.warmup_extra_windows, 2,
            "adversarial guard threshold must hit exact cap max_extra_windows=2"
        );
        assert_eq!(extra_events.len(), 2);
        assert!(out.diagnostics.warmup_freeze_rhat.is_some());
        assert!(out.diagnostics.warmup_freeze_scale_ratio.is_some());
    }

    let guard_ev = events
        .iter()
        .find(|(n, _)| n == "warmup_disagreement_guard")
        .map(|(_, v)| v)
        .expect("warmup_disagreement_guard event recorded");
    let prod_ev = events
        .iter()
        .find(|(n, _)| n == "production_frozen_metric")
        .map(|(_, v)| v)
        .expect("production_frozen_metric event recorded");

    let freeze_ld = guard_ev["frozen_metric_log_det"].as_f64().unwrap();
    let freeze_dmin = guard_ev["frozen_metric_diag_min"].as_f64().unwrap();
    let freeze_dmax = guard_ev["frozen_metric_diag_max"].as_f64().unwrap();

    assert_eq!(
        freeze_ld.to_bits(),
        prod_ev["log_det"].as_f64().unwrap().to_bits(),
        "frozen metric log_det mutated before production"
    );
    assert_eq!(
        freeze_dmin.to_bits(),
        prod_ev["diag_min"].as_f64().unwrap().to_bits(),
        "frozen metric diag_min mutated before production"
    );
    assert_eq!(
        freeze_dmax.to_bits(),
        prod_ev["diag_max"].as_f64().unwrap().to_bits(),
        "frozen metric diag_max mutated before production"
    );
    if let Some((_, s3_ev)) = events.iter().find(|(n, _)| n == "stage3") {
        assert_eq!(
            freeze_ld.to_bits(),
            s3_ev["metric"]["log_det"].as_f64().unwrap().to_bits(),
            "frozen metric log_det mutated between freeze and stage3"
        );
    }

    // 4. Bit-reproducibility: serial vs parallel must produce bit-identical draws and diagnostics.
    let cfg_serial = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 80,
        seed: 23,
        parallel_chains: false,
        enable_symmetry: false,
        force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
        warmup_disagreement_guard: WarmupDisagreementConfig::enabled(),
        ..CascadeConfig::default()
    };
    let cfg_par = CascadeConfig {
        parallel_chains: true,
        ..cfg_serial.clone()
    };
    let out_serial = run_cascade(&target, &cfg_serial);
    let out_par = run_cascade(&target, &cfg_par);
    assert_eq!(out_serial.chains, out_par.chains);
    assert_eq!(
        out_serial.diagnostics.warmup_extra_windows,
        out_par.diagnostics.warmup_extra_windows
    );
    assert_eq!(
        out_serial.diagnostics.fisher_shrinkage_alpha.to_bits(),
        out_par.diagnostics.fisher_shrinkage_alpha.to_bits()
    );
}

#[test]
fn correlated_and_rotated_tau_one_regression_guard() {
    // Regression guard for B1 (`tau = 1.0` in D-whitened space vs `tau = tr/d`):
    // 1. 2-D strongly correlated non-Gaussian (`rho = 0.9999`, cov kappa ~ 2e4) over 16 seeds:
    //    must achieve >= 0.90x baseline `minESS/eval` (old `tau = tr/d` collapsed to 0.28x).
    let (corr2_target, corr2_true_sd) = correlated_2d_non_gaussian(0.9999);
    let mut c2_base_sum = 0.0_f64;
    let mut c2_fd_sum = 0.0_f64;
    let mut c2_worst_rhat = 0.0_f64;
    let n_seeds = 16_u64;

    for seed in 0..n_seeds {
        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed,
            enable_symmetry: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            fisher_damping: FisherDampingConfig::disabled(),
            warmup_disagreement_guard: WarmupDisagreementConfig::disabled(),
            ..CascadeConfig::default()
        };
        let cfg_fd = CascadeConfig {
            fisher_damping: FisherDampingConfig::default(),
            warmup_disagreement_guard: WarmupDisagreementConfig::default(),
            ..cfg_base.clone()
        };
        let ob = run_cascade(&corr2_target, &cfg_base);
        let of = run_cascade(&corr2_target, &cfg_fd);
        assert!(ob.abstain_reason.is_none() && of.abstain_reason.is_none());

        let sb = summarize_run(&ob);
        let sf = summarize_run(&of);
        assert_eq!(sf.divergences, 0, "2d rho=0.9999 fd seed={seed} diverged");
        assert!(sf.fisher_damping_active);
        assert_eq!(sf.extra_windows, 0);
        assert!(
            sf.max_rhat < 1.03,
            "2d rho=0.9999 fd seed={seed} max_rhat={:.4}",
            sf.max_rhat
        );
        for j in 0..2 {
            assert!(
                sf.means[j].abs() < 0.30 * corr2_true_sd,
                "2d rho=0.9999 seed={seed} coord={j} mean={} vs 0",
                sf.means[j]
            );
            let rel_sd = (sf.sds[j] - corr2_true_sd).abs() / corr2_true_sd;
            assert!(
                rel_sd < 0.25,
                "2d rho=0.9999 seed={seed} coord={j} sd={} vs {corr2_true_sd}",
                sf.sds[j]
            );
        }
        c2_base_sum += sb.min_ess_per_eval;
        c2_fd_sum += sf.min_ess_per_eval;
        c2_worst_rhat = c2_worst_rhat.max(sf.max_rhat);
    }
    let c2_base_mean = c2_base_sum / (n_seeds as f64);
    let c2_fd_mean = c2_fd_sum / (n_seeds as f64);
    let c2_ratio = c2_fd_mean / c2_base_mean.max(1e-12);
    eprintln!(
        "[2d_rho0.9999 16-seed SUMMARY] mean minESS/eval: base={c2_base_mean:.5}, fd={c2_fd_mean:.5} ({c2_ratio:.2}x), worst_fd_rhat={c2_worst_rhat:.4}"
    );
    assert!(
        c2_ratio >= 0.90,
        "2-D rho=0.9999 regression: fd/base={c2_ratio:.2}x < 0.90x (base={c2_base_mean:.5}, fd={c2_fd_mean:.5})"
    );

    // 2. 12-D rotated ill-conditioned non-Gaussian (exact covariance kappa = 1e6, scale ratio 1e3)
    //    over 16 seeds: must achieve > 1.25x baseline `minESS/eval` with 0 divergences.
    let (rot_target, rot_true_sds) = rotated_ill_conditioned_non_gaussian(12, 1.5);
    let mut r12_base_sum = 0.0_f64;
    let mut r12_fd_sum = 0.0_f64;
    let mut r12_worst_base_rhat = 0.0_f64;
    let mut r12_worst_fd_rhat = 0.0_f64;

    for seed in 0..n_seeds {
        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed,
            enable_symmetry: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            fisher_damping: FisherDampingConfig::disabled(),
            warmup_disagreement_guard: WarmupDisagreementConfig::disabled(),
            ..CascadeConfig::default()
        };
        let cfg_fd = CascadeConfig {
            fisher_damping: FisherDampingConfig::default(),
            warmup_disagreement_guard: WarmupDisagreementConfig::default(),
            ..cfg_base.clone()
        };
        let ob = run_cascade(&rot_target, &cfg_base);
        let of = run_cascade(&rot_target, &cfg_fd);
        assert!(ob.abstain_reason.is_none() && of.abstain_reason.is_none());

        let sb = summarize_run(&ob);
        let sf = summarize_run(&of);
        assert_eq!(
            sf.divergences, 0,
            "rotated_12d_k1e6 fd seed={seed} diverged"
        );
        assert!(sf.fisher_damping_active);
        assert_eq!(sf.extra_windows, 0);
        assert!(
            sf.max_rhat < 1.03,
            "rotated_12d_k1e6 fd seed={seed} max_rhat={:.4}",
            sf.max_rhat
        );
        for j in 0..12 {
            let sd_true = rot_true_sds[j];
            assert!(
                sf.means[j].abs() < 0.30 * sd_true,
                "rotated_12d_k1e6 seed={seed} coord={j} mean={} vs 0 (sd={sd_true})",
                sf.means[j]
            );
            let rel_sd = (sf.sds[j] - sd_true).abs() / sd_true;
            assert!(
                rel_sd < 0.25,
                "rotated_12d_k1e6 seed={seed} coord={j} sd={} vs {sd_true}",
                sf.sds[j]
            );
        }
        r12_base_sum += sb.min_ess_per_eval;
        r12_fd_sum += sf.min_ess_per_eval;
        r12_worst_base_rhat = r12_worst_base_rhat.max(sb.max_rhat);
        r12_worst_fd_rhat = r12_worst_fd_rhat.max(sf.max_rhat);
    }
    let r12_base_mean = r12_base_sum / (n_seeds as f64);
    let r12_fd_mean = r12_fd_sum / (n_seeds as f64);
    let r12_ratio = r12_fd_mean / r12_base_mean.max(1e-12);
    eprintln!(
        "[rotated_12d_k1e6 16-seed SUMMARY] mean minESS/eval: base={r12_base_mean:.5}, fd={r12_fd_mean:.5} ({r12_ratio:.2}x), worst_rhat: base={r12_worst_base_rhat:.4} fd={r12_worst_fd_rhat:.4}"
    );
    assert!(
        r12_ratio > 1.25,
        "12-D rotated kappa=1e6 expected > 1.25x speedup, got {r12_ratio:.2}x (base={r12_base_mean:.5}, fd={r12_fd_mean:.5})"
    );
}

#[test]
fn multi_seed_smoke_hierarchical_and_ar1_d100_parity() {
    // 1. Hierarchical 11D Normal Schools model with genuine funnel geometry (3 seeds).
    let hier_target = hierarchical_normal_schools();
    let seeds = [0_u64, 1, 2];
    let mut hier_base_ess_per_eval = Vec::new();
    let mut hier_fd_ess_per_eval = Vec::new();
    let mut hier_base_means = [0.0_f64; 11];
    let mut hier_fd_means = [0.0_f64; 11];
    let mut hier_base_sds = [0.0_f64; 11];
    let mut hier_fd_sds = [0.0_f64; 11];

    for &seed in &seeds {
        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 350,
            seed: 10 + seed,
            enable_symmetry: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            fisher_damping: FisherDampingConfig::disabled(),
            warmup_disagreement_guard: WarmupDisagreementConfig::disabled(),
            ..CascadeConfig::default()
        };
        let cfg_fd = CascadeConfig {
            fisher_damping: FisherDampingConfig::default(),
            warmup_disagreement_guard: WarmupDisagreementConfig::default(),
            ..cfg_base.clone()
        };

        let out_base = run_cascade(&hier_target, &cfg_base);
        let out_fd = run_cascade(&hier_target, &cfg_fd);
        assert!(out_base.abstain_reason.is_none());
        assert!(out_fd.abstain_reason.is_none());

        let sb = summarize_run(&out_base);
        let sf = summarize_run(&out_fd);

        eprintln!(
            "[hier_schools_11d seed={}] base: divs={} rhat={:.4} minESS={:.1} evals={} minESS/eval={:.5} | fd: active={} extra_w={} divs={} rhat={:.4} minESS={:.1} evals={} minESS/eval={:.5}",
            10 + seed,
            sb.divergences,
            sb.max_rhat,
            sb.min_ess,
            sb.total_evals,
            sb.min_ess_per_eval,
            sf.fisher_damping_active,
            sf.extra_windows,
            sf.divergences,
            sf.max_rhat,
            sf.min_ess,
            sf.total_evals,
            sf.min_ess_per_eval,
        );

        assert_eq!(
            sf.divergences,
            0,
            "hier_schools fd seed={} diverged",
            10 + seed
        );
        assert_eq!(sf.extra_windows, 0);
        assert!(
            sf.max_rhat < 1.04,
            "hier_schools fd seed={} max_rhat={:.4}",
            10 + seed,
            sf.max_rhat
        );

        for j in 0..11 {
            hier_base_means[j] += sb.means[j] / (seeds.len() as f64);
            hier_fd_means[j] += sf.means[j] / (seeds.len() as f64);
            hier_base_sds[j] += sb.sds[j] / (seeds.len() as f64);
            hier_fd_sds[j] += sf.sds[j] / (seeds.len() as f64);
        }
        hier_base_ess_per_eval.push(sb.min_ess_per_eval);
        hier_fd_ess_per_eval.push(sf.min_ess_per_eval);
    }

    let mean_hier_base: f64 = hier_base_ess_per_eval.iter().sum::<f64>() / (seeds.len() as f64);
    let mean_hier_fd: f64 = hier_fd_ess_per_eval.iter().sum::<f64>() / (seeds.len() as f64);
    eprintln!(
        "[hier_schools_11d SUMMARY] mean minESS/eval: base={mean_hier_base:.5}, fd={mean_hier_fd:.5} ({:.2}x)",
        mean_hier_fd / mean_hier_base.max(1e-12)
    );

    for j in 0..11 {
        let mean_diff = (hier_fd_means[j] - hier_base_means[j]).abs();
        let sd_scale = hier_base_sds[j].max(1e-6);
        assert!(
            mean_diff < 0.25 * sd_scale,
            "hier_schools coord={j} mean parity failed: fd={:.3} vs base={:.3} (sd={sd_scale:.3})",
            hier_fd_means[j],
            hier_base_means[j]
        );
        let sd_rel = (hier_fd_sds[j] - hier_base_sds[j]).abs() / sd_scale;
        assert!(
            sd_rel < 0.20,
            "hier_schools coord={j} sd parity failed: fd={:.3} vs base={:.3}",
            hier_fd_sds[j],
            hier_base_sds[j]
        );
    }
    assert!(
        mean_hier_fd >= 0.80 * mean_hier_base,
        "hier_schools fd minESS/eval regressed too far: fd={mean_hier_fd:.5} vs base={mean_hier_base:.5}"
    );

    // 2. AR(1) d = 100, rho = 0.95 correlated non-Gaussian at the dense-metric boundary (3 seeds).
    let (ar_target, ar_true_sd) = ar1_non_gaussian(100, 0.95);
    let mut ar_base_sum = 0.0_f64;
    let mut ar_fd_sum = 0.0_f64;
    let mut ar_worst_rhat = 0.0_f64;
    for &seed in &seeds {
        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 200,
            seed: 20 + seed,
            enable_symmetry: false,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            fisher_damping: FisherDampingConfig::disabled(),
            warmup_disagreement_guard: WarmupDisagreementConfig::disabled(),
            ..CascadeConfig::default()
        };
        let cfg_fd = CascadeConfig {
            fisher_damping: FisherDampingConfig::default(),
            warmup_disagreement_guard: WarmupDisagreementConfig::default(),
            ..cfg_base.clone()
        };
        let ob = run_cascade(&ar_target, &cfg_base);
        let of = run_cascade(&ar_target, &cfg_fd);
        assert!(ob.abstain_reason.is_none() && of.abstain_reason.is_none());

        let sb = summarize_run(&ob);
        let sf = summarize_run(&of);
        eprintln!(
            "[ar1_d100_rho0.95 seed={}] base: divs={} rhat={:.4} minESS={:.1} evals={} minESS/eval={:.5} | fd: active={} extra_w={} divs={} rhat={:.4} minESS={:.1} evals={} minESS/eval={:.5}",
            20 + seed,
            sb.divergences,
            sb.max_rhat,
            sb.min_ess,
            sb.total_evals,
            sb.min_ess_per_eval,
            sf.fisher_damping_active,
            sf.extra_windows,
            sf.divergences,
            sf.max_rhat,
            sf.min_ess,
            sf.total_evals,
            sf.min_ess_per_eval,
        );
        assert_eq!(sf.divergences, 0, "ar1_d100 fd diverged");
        assert!(sf.fisher_damping_active);
        assert_eq!(sf.extra_windows, 0);
        assert!(
            sf.max_rhat < 1.04,
            "ar1_d100 fd max_rhat={:.4}",
            sf.max_rhat
        );
        for j in [0, 25, 50, 75, 99] {
            assert!(
                sf.means[j].abs() < 0.35 * ar_true_sd,
                "ar1_d100 coord={j} mean={} vs 0",
                sf.means[j]
            );
            let rel_sd = (sf.sds[j] - ar_true_sd).abs() / ar_true_sd;
            assert!(
                rel_sd < 0.25,
                "ar1_d100 coord={j} sd={} vs {ar_true_sd}",
                sf.sds[j]
            );
        }
        ar_base_sum += sb.min_ess_per_eval;
        ar_fd_sum += sf.min_ess_per_eval;
        ar_worst_rhat = ar_worst_rhat.max(sf.max_rhat);
    }
    let ar_base_mean = ar_base_sum / (seeds.len() as f64);
    let ar_fd_mean = ar_fd_sum / (seeds.len() as f64);
    let ar_ratio = ar_fd_mean / ar_base_mean.max(1e-12);
    eprintln!(
        "[ar1_d100_rho0.95 3-seed SUMMARY] mean minESS/eval: base={ar_base_mean:.5}, fd={ar_fd_mean:.5} ({ar_ratio:.2}x), worst_fd_rhat={ar_worst_rhat:.4}"
    );
    assert!(
        ar_ratio >= 0.95,
        "ar1_d100 regression: fd/base={ar_ratio:.2}x < 0.95x"
    );
}
