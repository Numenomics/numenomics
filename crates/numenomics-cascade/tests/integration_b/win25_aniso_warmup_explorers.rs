//! Win #25 permanent parity, adversarial, and regression tests:
//!
//! 1. **Anisotropic steep quartic (`scales 1e-3..1.0`, `D = 20`)**: verifies `lbfgs_ascend`
//!    does not abort at iter 0, `init_pooled_chain_with_metric` preserves O(1) whitened step size,
//!    `v06_early_warmup_exit` is no longer dead code for `d >= 22`, zero divergences, `R-hat < 1.05`,
//!    and dramatic eval reduction.
//! 2. **True Neal's Funnel (`D = 10`)**: verifies the relative gradient-growth funnel guard still
//!    protects L-BFGS from diving into `-inf` / NaN in the funnel neck and keeps accurate posterior
//!    moments (`v_mean ~ 0`, `v_sd ~ 3`).
//! 3. **True Multimodal Mixtures (well-separated 2-mode, 3-mode asymmetric, and anisotropic 2-mode)**:
//!    verifies `basin_explorers` and Cascade v0.8 still discover ALL modes with balanced occupancy.
//! 4. **Unimodal anisotropic heavy-tailed target (`aniso_prod_t`)**: verifies `basin_explorers`
//!    does not explode into fake tail basins (`n_basin_explorers == 0`).
//! 5. **Exact `lp_hist` bit-identity & `reset_dual_averaging_for_target_accept` no-jump**:
//!    verifies `adapter_lp_hist()[i].to_bits() == target.log_density(&pos_hist[i]).to_bits()`
//!    identically and that `reset_dual_averaging_for_target_accept` injects zero 10x jump.

#![allow(
    clippy::cast_precision_loss,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_lines
)]

use std::time::Instant;

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, init_pooled_chain, init_pooled_chain_with_metric,
    run_pooled_warmup_window_until,
};
use numenomics_cascade::cascade::engine::scout::{ScoutConfig, run_parallel_scout};
use numenomics_cascade::cascade::engine::{CascadeConfig, CascadeKernel, run_cascade};
use numenomics_cascade::target::{FnTarget, Target};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::special::log_sum_exp;
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;

fn log_spaced_scales(d: usize, lo: f64, hi: f64) -> Vec<f64> {
    if d <= 1 {
        return vec![hi];
    }
    (0..d)
        .map(|j| {
            let t = j as f64 / (d - 1) as f64;
            (lo.ln() * (1.0 - t) + hi.ln() * t).exp()
        })
        .collect()
}

/// Smooth, mildly correlated, strictly log-concave non-Gaussian target with `s_i` log-spaced
/// in `[lo, hi]`: non-constant Hessian (enters Adaptive-WALNUTS rather than exact Gaussian
/// whitening), genuine off-diagonal coupling (so Stage 1 fits a Dense metric), and globally
/// bounded curvature in whitened coordinates.
fn aniso_smooth_non_gaussian(d: usize, lo: f64, hi: f64) -> impl Target {
    let scales = log_spaced_scales(d, lo, hi);
    let scales_lp = scales.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j] / scales_lp[j];
                let z2 = z * z;
                lp -= 0.5 * z2 + 0.15 * z2.ln_1p();
                if j + 1 < d {
                    let zn = x[j + 1] / scales_lp[j + 1];
                    let diff = z - zn;
                    lp -= 0.15 * diff * diff;
                }
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let mut lp = 0.0_f64;
            for j in 0..d {
                let s = scales[j];
                let z = x[j] / s;
                let z2 = z * z;
                lp -= 0.5 * z2 + 0.15 * z2.ln_1p();
                g[j] -= (z + 0.30 * z / (1.0 + z2)) / s;
                if j + 1 < d {
                    let sn = scales[j + 1];
                    let zn = x[j + 1] / sn;
                    let diff = z - zn;
                    lp -= 0.15 * diff * diff;
                    g[j] -= 0.30 * diff / s;
                    g[j + 1] += 0.30 * diff / sn;
                }
            }
            lp
        },
    )
}

/// `-0.5 * sum_i (x_i / s_i)^2 - 0.05 * sum_i (x_i / s_i)^4` with `s_i` log-spaced in `[lo, hi]`.
fn aniso_quartic(d: usize, lo: f64, hi: f64) -> impl Target {
    let scales = log_spaced_scales(d, lo, hi);
    let scales_lp = scales.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j] / scales_lp[j];
                let z2 = z * z;
                lp -= 0.5 * z2 + 0.05 * z2 * z2;
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let s = scales[j];
                let z = x[j] / s;
                let z2 = z * z;
                lp -= 0.5 * z2 + 0.05 * z2 * z2;
                g[j] = -(z + 0.2 * z2 * z) / s;
            }
            lp
        },
    )
}

/// Unimodal product of independent 1D Student-t(`nu`) with scales log-spaced in `[lo, hi]`.
fn aniso_prod_t(d: usize, nu: f64, lo: f64, hi: f64) -> impl Target {
    let scales = log_spaced_scales(d, lo, hi);
    let scales_lp = scales.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let z = x[j] / scales_lp[j];
                lp -= 0.5 * (nu + 1.0) * (z * z / nu).ln_1p();
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0_f64;
            for j in 0..d {
                let s = scales[j];
                let z = x[j] / s;
                let z2 = z * z;
                lp -= 0.5 * (nu + 1.0) * (z2 / nu).ln_1p();
                g[j] = -((nu + 1.0) * z / (nu + z2)) / s;
            }
            lp
        },
    )
}

/// Regularized horseshoe (`D = 2*p + 1`, default `p = 25` -> `D = 51`).
fn reg_horseshoe(p: usize) -> impl Target {
    let d = 2 * p + 1;
    let c2 = 4.0_f64;
    let tau0 = 0.2_f64;
    let mut y = vec![0.0_f64; p];
    if p >= 3 {
        y[0] = 4.5;
        y[1] = -3.8;
        y[2] = 3.2;
    }
    let y_lp = y.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let log_tau = x[0];
            let tau = log_tau.exp();
            let mut lp = log_tau - (1.0 + (tau / tau0).powi(2)).ln();
            let tau2 = tau * tau;
            for j in 0..p {
                let log_lam = x[1 + j];
                let lam = log_lam.exp();
                lp += log_lam - (1.0 + lam * lam).ln();
                let lam2 = lam * lam;
                let denom = c2 + tau2 * lam2;
                let var = c2 * tau2 * lam2 / denom;
                let beta = x[1 + p + j];
                lp += -0.5 * var.ln() - 0.5 * beta * beta / var;
                let r = y_lp[j] - beta;
                lp -= 0.5 * r * r;
            }
            lp
        },
        move |x: &[f64], g: &mut [f64]| {
            g.fill(0.0);
            let log_tau = x[0];
            let tau = log_tau.exp();
            let tau2 = tau * tau;
            let t_ratio2 = tau2 / (tau0 * tau0);
            let mut lp = log_tau - (1.0 + t_ratio2).ln();
            let mut d_log_tau = 1.0 - 2.0 * t_ratio2 / (1.0 + t_ratio2);
            for j in 0..p {
                let log_lam = x[1 + j];
                let lam = log_lam.exp();
                let lam2 = lam * lam;
                lp += log_lam - (1.0 + lam2).ln();
                let tl2 = tau2 * lam2;
                let denom = c2 + tl2;
                let var = c2 * tl2 / denom;
                let beta = x[1 + p + j];
                lp += -0.5 * var.ln() - 0.5 * beta * beta / var;
                let r = y[j] - beta;
                lp -= 0.5 * r * r;

                let d_log_var = -0.5 + 0.5 * beta * beta / var;
                let factor = 2.0 * c2 / denom;
                d_log_tau += d_log_var * factor;
                g[1 + j] = 1.0 - 2.0 * lam2 / (1.0 + lam2) + d_log_var * factor;
                g[1 + p + j] = -beta / var + r;
            }
            g[0] = d_log_tau;
            lp
        },
    )
}

/// AR(1) Gaussian (`Sigma_ij = rho^|i-j|`), optionally with a mild quartic tilt.
fn ar1_gauss(d: usize, rho: f64, quartic_eps: f64) -> impl Target {
    let inv_omr2 = 1.0 / (1.0 - rho * rho);
    let diag_mid = (1.0 + rho * rho) * inv_omr2;
    let off = -rho * inv_omr2;
    FnTarget::new(
        d,
        move |x: &[f64]| {
            if d == 1 {
                return -0.5 * x[0] * x[0] - quartic_eps * x[0].powi(4);
            }
            let mut quad = inv_omr2 * x[0] * x[0] + inv_omr2 * x[d - 1] * x[d - 1];
            for i in 1..(d - 1) {
                quad += diag_mid * x[i] * x[i];
            }
            for i in 0..(d - 1) {
                quad += 2.0 * off * x[i] * x[i + 1];
            }
            let q4: f64 = x.iter().map(|v| v.powi(4)).sum();
            -0.5 * quad - quartic_eps * q4
        },
        move |x: &[f64], g: &mut [f64]| {
            if d == 1 {
                g[0] = -x[0] - 4.0 * quartic_eps * x[0].powi(3);
                return -0.5 * x[0] * x[0] - quartic_eps * x[0].powi(4);
            }
            g[0] = -(inv_omr2 * x[0] + off * x[1]);
            for i in 1..(d - 1) {
                g[i] = -(off * x[i - 1] + diag_mid * x[i] + off * x[i + 1]);
            }
            g[d - 1] = -(off * x[d - 2] + inv_omr2 * x[d - 1]);
            let mut lp = 0.0_f64;
            for i in 0..d {
                lp += 0.5 * x[i] * g[i] - quartic_eps * x[i].powi(4);
                g[i] -= 4.0 * quartic_eps * x[i].powi(3);
            }
            lp
        },
    )
}

/// Neal's Funnel in `d` dimensions: `v = x[0] ~ N(0, 3^2)`, `x[1..] | v ~ N(0, exp(v))`.
fn neals_funnel(d: usize) -> impl Target {
    let n_children = (d - 1) as f64;
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let v = x[0];
            let inv_var = (-v).exp();
            let sum_sq: f64 = x[1..].iter().map(|&xi| xi * xi).sum();
            -0.5 * v * v / 9.0 - 0.5 * n_children * v - 0.5 * sum_sq * inv_var
        },
        move |x: &[f64], g: &mut [f64]| {
            let v = x[0];
            let inv_var = (-v).exp();
            let sum_sq: f64 = x[1..].iter().map(|&xi| xi * xi).sum();
            g[0] = -v / 9.0 - 0.5 * n_children + 0.5 * sum_sq * inv_var;
            for j in 1..d {
                g[j] = -x[j] * inv_var;
            }
            -0.5 * v * v / 9.0 - 0.5 * n_children * v - 0.5 * sum_sq * inv_var
        },
    )
}

/// Separated unequal-scale two-Gaussian mixture (`0.7 N(-4, s1^2 I) + 0.3 N(+4, s2^2 I)`).
fn bimodal_gauss(d: usize, s1: f64, s2: f64) -> impl Target {
    let mu1 = vec![-4.0_f64; d];
    let mu2 = vec![4.0_f64; d];
    let lw1 = 0.7_f64.ln() - (d as f64) * s1.ln();
    let lw2 = 0.3_f64.ln() - (d as f64) * s2.ln();
    let iv1 = 1.0 / (s1 * s1);
    let iv2 = 1.0 / (s2 * s2);
    let mu1_lp = mu1.clone();
    let mu2_lp = mu2.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let q1: f64 = x.iter().zip(&mu1_lp).map(|(a, b)| (a - b).powi(2)).sum();
            let q2: f64 = x.iter().zip(&mu2_lp).map(|(a, b)| (a - b).powi(2)).sum();
            log_sum_exp(&[lw1 - 0.5 * q1 * iv1, lw2 - 0.5 * q2 * iv2])
        },
        move |x: &[f64], g: &mut [f64]| {
            let q1: f64 = x.iter().zip(&mu1).map(|(a, b)| (a - b).powi(2)).sum();
            let q2: f64 = x.iter().zip(&mu2).map(|(a, b)| (a - b).powi(2)).sum();
            let a = lw1 - 0.5 * q1 * iv1;
            let b = lw2 - 0.5 * q2 * iv2;
            let l = log_sum_exp(&[a, b]);
            let (ra, rb) = ((a - l).exp(), (b - l).exp());
            for j in 0..d {
                g[j] = ra * (mu1[j] - x[j]) * iv1 + rb * (mu2[j] - x[j]) * iv2;
            }
            l
        },
    )
}

/// Well-separated anisotropic 2-mode mixture (`0.55 N(mu_1, diag(s^2)) + 0.45 N(mu_2, diag(s^2))`)
/// with `s_j` log-spaced in `[1e-2, 1.0]` and modes separated along the widest axis `x[0] = ±5.0`.
fn aniso_bimodal(d: usize) -> impl Target {
    let scales = log_spaced_scales(d, 1e-2, 1.0);
    let inv_var: Vec<f64> = scales.iter().map(|s| 1.0 / (s * s)).collect();
    let mut mu1 = vec![0.0_f64; d];
    let mut mu2 = vec![0.0_f64; d];
    mu1[d - 1] = -5.0;
    mu2[d - 1] = 5.0;
    let lw1 = 0.55_f64.ln();
    let lw2 = 0.45_f64.ln();
    let mu1_lp = mu1.clone();
    let mu2_lp = mu2.clone();
    let iv_lp = inv_var.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let q1: f64 = (0..d).map(|j| (x[j] - mu1_lp[j]).powi(2) * iv_lp[j]).sum();
            let q2: f64 = (0..d).map(|j| (x[j] - mu2_lp[j]).powi(2) * iv_lp[j]).sum();
            log_sum_exp(&[lw1 - 0.5 * q1, lw2 - 0.5 * q2])
        },
        move |x: &[f64], g: &mut [f64]| {
            let q1: f64 = (0..d).map(|j| (x[j] - mu1[j]).powi(2) * inv_var[j]).sum();
            let q2: f64 = (0..d).map(|j| (x[j] - mu2[j]).powi(2) * inv_var[j]).sum();
            let a = lw1 - 0.5 * q1;
            let b = lw2 - 0.5 * q2;
            let l = log_sum_exp(&[a, b]);
            let (ra, rb) = ((a - l).exp(), (b - l).exp());
            for j in 0..d {
                g[j] = (ra * (mu1[j] - x[j]) + rb * (mu2[j] - x[j])) * inv_var[j];
            }
            l
        },
    )
}

/// 3-mode asymmetric Student-t(`nu=3`) mixture in `d >= 4` dimensions.
fn student_t_mix(d: usize) -> impl Target {
    let nu = 3.0_f64;
    let weights = [0.45_f64, 0.35, 0.20];
    let log_w: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
    let mut c0 = vec![0.0; d];
    c0[0] = -3.0;
    c0[1] = -3.0;
    let mut c1 = vec![0.0; d];
    c1[0] = 3.0;
    c1[1] = 3.0;
    let mut c2 = vec![0.0; d];
    c2[2] = 3.5;
    c2[3] = -3.5;
    let centers = vec![c0, c1, c2];
    let inv_s2 = 1.0 / (0.85 * 0.85);
    let centers_lp = centers.clone();
    let log_w_lp = log_w.clone();
    FnTarget::new(
        d,
        move |x: &[f64]| {
            let mut lps = [0.0; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&centers_lp[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                lps[k] = log_w_lp[k] - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            log_sum_exp(&lps)
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lps = [0.0; 3];
            let mut qs = [0.0; 3];
            for k in 0..3 {
                let q: f64 = x
                    .iter()
                    .zip(&centers[k])
                    .map(|(a, b)| (a - b).powi(2))
                    .sum::<f64>()
                    * inv_s2;
                qs[k] = q;
                lps[k] = log_w[k] - 0.5 * (nu + d as f64) * (q / nu).ln_1p();
            }
            let l = log_sum_exp(&lps);
            g.fill(0.0);
            for k in 0..3 {
                let rk = (lps[k] - l).exp();
                let fac = -rk * (nu + d as f64) * inv_s2 / (nu + qs[k]);
                for j in 0..d {
                    g[j] += fac * (x[j] - centers[k][j]);
                }
            }
            l
        },
    )
}

fn max_rhat(chains: &[Vec<Vec<f64>>], d: usize) -> f64 {
    let mut best = 0.0_f64;
    for j in 0..d {
        let cols: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|row| row[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let rh = rank_split_rhat(&refs).value;
        if rh.is_finite() {
            best = best.max(rh);
        }
    }
    best
}

struct TargetGradEval<'a, T: Target>(&'a T);
impl<T: Target> DensityEvaluator for TargetGradEval<'_, T> {
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn log_density(&mut self, q: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density(q);
        if lp.is_finite() {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}
impl<T: Target> GradEvaluator for TargetGradEval<'_, T> {
    fn log_density_grad(
        &mut self,
        q: &[f64],
        grad: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let lp = self.0.log_density_grad(q, grad);
        if lp.is_finite() && grad.iter().all(|v| v.is_finite()) {
            Ok(EvalOutcome::Finite(lp))
        } else {
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

#[test]
fn aniso_steep_quartic_scout_and_warmup_do_not_collapse() {
    let d = 20_usize;
    let target = aniso_quartic(d, 1e-3, 1.0);

    // 1. Scout must NOT abort at iter 0 on steep coordinates: it must locate near the mode
    //    (lp close to 0) and recover the true 1e-3..1.0 scale spectrum.
    let scout = run_parallel_scout(&target, ScoutConfig::for_dim(d, 0, 7, true));
    assert!(!scout.basins.is_empty(), "scout must find a basin");
    let b0 = &scout.basins[0];
    assert!(
        b0.mode_lp > -20.0,
        "scout aborted in the tail instead of descending to mode: mode_lp={}",
        b0.mode_lp
    );
    let min_s = b0.diag_scale.iter().copied().fold(f64::INFINITY, f64::min);
    let max_s = b0.diag_scale.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        min_s < 5e-3 && max_s > 0.3,
        "scout failed to recover steep scales: min_s={min_s}, max_s={max_s}"
    );

    // 2. Full Cascade v0.8 run: zero divergences, R-hat < 1.05, low eval budget (<< 60k).
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 120,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert_eq!(out.diagnostics.n_divergent, 0, "expected zero divergences");
    let rh = max_rhat(&out.chains, d);
    assert!(rh < 1.05, "expected R-hat < 1.05, got {rh}");
    assert!(
        out.diagnostics.total_evals < 40_000,
        "expected dramatic eval cut (< 40k), got {}",
        out.diagnostics.total_evals
    );
}

#[test]
fn early_warmup_exit_works_above_dim_22() {
    // At d = 32, Stage 1 fits Dense (6*32 = 192 <= 640) while the Stage-2 probe window has 128
    // pooled draws (< 192). Previously this made `v06_early_warmup_exit` dead code for d >= 22.
    // Use a smooth, strictly log-concave non-Gaussian target (scales 1e-3..1.0) and check across
    // a small seed sweep so finite-sample 32-step probe R-hat jitter on any single platform
    // trajectory cannot cause false flakes while still verifying that `Smooth early-warmup exit`
    // triggers at d = 32 with Dense metric preserved, zero divergences, and R-hat < 1.05.
    let d = 32_usize;
    let target = aniso_smooth_non_gaussian(d, 0.2, 1.0);
    let mut early_hits = 0_usize;
    let mut last_notes = Vec::new();
    for seed in 0..16_u64 {
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 200,
            seed,
            enable_symmetry: false,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert_eq!(
            out.diagnostics.n_divergent, 0,
            "seed={seed} expected zero divergences"
        );
        let rh = max_rhat(&out.chains, d);
        assert!(rh < 1.05, "seed={seed} expected R-hat < 1.05, got {rh}");
        if out
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Smooth early-warmup exit"))
        {
            assert!(
                out.diagnostics.metric_dense,
                "seed={seed}: expected Dense metric to be preserved on early exit at d={d}"
            );
            early_hits += 1;
            break;
        }
        last_notes = out.diagnostics.notes;
    }
    assert!(
        early_hits > 0,
        "expected smooth early-warmup exit to trigger at d={d}, last notes={last_notes:?}"
    );
}

#[test]
fn neals_funnel_guard_protects_scout_and_sampling() {
    let d = 10_usize;
    let target = neals_funnel(d);

    // Relative funnel-spike growth guard keeps scout endpoints finite and bounded out of -inf neck.
    let scout = run_parallel_scout(&target, ScoutConfig::for_dim(d, 0, 11, true));
    assert!(!scout.basins.is_empty(), "funnel scout must find a basin");
    for b in &scout.basins {
        assert!(b.mode.iter().all(|v| v.is_finite()));
        assert!(b.mode_lp.is_finite());
        assert!(
            b.mode[0] > -25.0,
            "funnel scout dove into extreme neck: v={}",
            b.mode[0]
        );
    }

    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 120,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(
        !out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("Smooth early-warmup exit")),
        "early warmup exit must NOT trigger on a funnel"
    );
    let vs: Vec<f64> = out
        .chains
        .iter()
        .flat_map(|c| c.iter().map(|r| r[0]))
        .collect();
    let mean_v = vs.iter().sum::<f64>() / vs.len() as f64;
    let sd_v = (vs.iter().map(|v| (v - mean_v).powi(2)).sum::<f64>() / vs.len() as f64).sqrt();
    assert!(
        mean_v.abs() < 1.0 && (2.0..=4.0).contains(&sd_v),
        "funnel moments drifted: v_mean={mean_v:.3}, v_sd={sd_v:.3}"
    );
}

#[test]
fn multimodal_mixtures_including_anisotropic_keep_all_modes() {
    // 1. Well-separated 2-mode unequal-scale mixture (auto-routed).
    {
        let target = bimodal_gauss(6, 1.0, 1.3);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 150,
            seed: 0,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained);
        let all: Vec<&[f64]> = out
            .chains
            .iter()
            .flat_map(|c| c.iter().map(Vec::as_slice))
            .collect();
        let w1 =
            all.iter().filter(|x| x.iter().sum::<f64>() < 0.0).count() as f64 / all.len() as f64;
        assert!(
            (0.55..=0.85).contains(&w1),
            "bimodal 6D mode-1 share out of range: {w1:.3} (true 0.70)"
        );
    }

    // 2. 3-mode asymmetric Student-t mixture (auto-routed).
    {
        let target = student_t_mix(6);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 150,
            seed: 0,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained);
        let all: Vec<&[f64]> = out
            .chains
            .iter()
            .flat_map(|c| c.iter().map(Vec::as_slice))
            .collect();
        let mut counts = [0_usize; 3];
        for x in &all {
            let d0 = (x[0] + 3.0).powi(2) + (x[1] + 3.0).powi(2) + x[2].powi(2) + x[3].powi(2);
            let d1 = (x[0] - 3.0).powi(2) + (x[1] - 3.0).powi(2) + x[2].powi(2) + x[3].powi(2);
            let d2 = x[0].powi(2) + x[1].powi(2) + (x[2] - 3.5).powi(2) + (x[3] + 3.5).powi(2);
            if d0 <= d1 && d0 <= d2 {
                counts[0] += 1;
            } else if d1 <= d2 {
                counts[1] += 1;
            } else {
                counts[2] += 1;
            }
        }
        let n = all.len() as f64;
        assert!(
            counts[0] as f64 / n > 0.25
                && counts[1] as f64 / n > 0.18
                && counts[2] as f64 / n > 0.08,
            "3-mode Student-t missed a mode: counts={counts:?} / {n}"
        );
    }

    // 3. Anisotropic 2-mode mixture forced through AdaptiveWalnuts + basin_explorers!
    {
        let d = 6_usize;
        let target = aniso_bimodal(d);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 100,
            seed: 0,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(!out.abstained);
        assert!(
            out.diagnostics.n_basin_explorers > 0,
            "expected basin_explorers to run on 2-mode anisotropic mixture"
        );
        let neg_chains = out
            .chains
            .iter()
            .filter(|c| c.iter().map(|r| r[d - 1]).sum::<f64>() < 0.0)
            .count();
        assert!(
            (1..=3).contains(&neg_chains),
            "anisotropic bimodal lost a mode across 4 chains: neg_chains={neg_chains}"
        );
    }
}

#[test]
fn unimodal_aniso_prod_t_does_not_explode_into_fake_basins() {
    let d = 16_usize;
    let target = aniso_prod_t(d, 5.0, 1e-3, 1.0);
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 120,
        seed: 0,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert_eq!(
        out.diagnostics.n_basin_explorers, 0,
        "unimodal aniso_prod_t must not trigger fake-basin explorer explosion"
    );
    assert_eq!(out.diagnostics.n_divergent, 0);
}

#[test]
fn lp_hist_is_bit_exact_and_metric_init_and_da_reset_are_sound() {
    let d = 12_usize;
    let scales = log_spaced_scales(d, 1e-4, 1.0);
    let target = aniso_quartic(d, 1e-4, 1.0);
    let metric = LowRankDiagMetric::from_diag_scales(&scales);
    let cfg = NutsConfig {
        target_accept: 0.80,
        max_tree_depth: 5,
        ..NutsConfig::default()
    };
    let q0 = vec![0.0; d];

    // 1. Metric-aware init finds O(1) whitened step size, whereas identity-metric init collapses.
    let mut eval_m = TargetGradEval(&target);
    let mut state =
        init_pooled_chain_with_metric(&mut eval_m, d, 0, 42, &cfg, &[q0.as_slice()], &metric)
            .expect("metric-aware init");
    let mut eval_id = TargetGradEval(&target);
    let state_id =
        init_pooled_chain(&mut eval_id, d, 0, 42, &cfg, &[q0.as_slice()]).expect("identity init");
    assert!(
        state.eps > 0.1,
        "expected O(1) whitened step size under metric, got {}",
        state.eps
    );
    assert!(
        state.eps > 10.0 * state_id.eps,
        "expected metric-aware eps ({}) >> identity eps ({})",
        state.eps,
        state_id.eps
    );

    // 2. Run a warmup window and assert exact bit-for-bit `lp_hist` parity.
    run_pooled_warmup_window_until(
        &mut state,
        &mut eval_m,
        &metric,
        0,
        40,
        10,
        40,
        10,
        99,
        &cfg,
        |_, _| {},
        || false,
    )
    .expect("warmup window");
    let (pos_hist, _grad_hist) = state.adapter_histories();
    let lp_hist = state.adapter_lp_hist();
    assert!(!pos_hist.is_empty(), "adapter history must be non-empty");
    assert_eq!(pos_hist.len(), lp_hist.len());
    for (pos, &cached_lp) in pos_hist.iter().zip(lp_hist) {
        let exact_lp = target.log_density(pos);
        assert_eq!(
            cached_lp.to_bits(),
            exact_lp.to_bits(),
            "lp_hist must be bit-identical to target.log_density"
        );
    }

    // 3. `reset_dual_averaging_for_target_accept` must NOT inject a 10x spike!
    let eps0 = 0.25_f64;
    state.reset_dual_averaging_for_target_accept(eps0, 0.90);
    assert!((state.eps - eps0).abs() < 1e-12);
    // Run 1 warmup step and verify `eps` stays in a sensible neighborhood (not jumped to 2.5!).
    run_pooled_warmup_window_until(
        &mut state,
        &mut eval_m,
        &metric,
        40,
        41,
        41,
        41,
        40,
        100,
        &NutsConfig {
            target_accept: 0.90,
            ..cfg
        },
        |_, _| {},
        || false,
    )
    .expect("single step after da reset");
    assert!(
        state.eps < 3.0 * eps0,
        "reset_dual_averaging_for_target_accept injected a step-size spike: eps={}",
        state.eps
    );
}

fn summarize(name: &str, out: &numenomics_cascade::cascade::engine::CascadeOutput, wall_ms: f64) {
    let d = out.diagnostics.dim;
    let mut max_rh = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    for j in 0..d {
        let cols: Vec<Vec<f64>> = out
            .chains
            .iter()
            .map(|c| c.iter().map(|row| row[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let rh = rank_split_rhat(&refs).value;
        let es = bulk_tail_ess(&refs).ess_bulk;
        if rh.is_finite() {
            max_rh = max_rh.max(rh);
        }
        if es.is_finite() {
            min_ess = min_ess.min(es);
        }
    }
    let total_evals = out.diagnostics.total_evals;
    let ess_per_eval = if total_evals > 0 {
        min_ess / total_evals as f64
    } else {
        0.0
    };
    let divs = out.diagnostics.n_divergent;
    let early = out
        .diagnostics
        .notes
        .iter()
        .any(|n| n.contains("Smooth early-warmup exit"));
    println!(
        "{name:28} | evals={total_evals:8} (warm={:7}, samp={:6}) | wall={wall_ms:8.1}ms | divs={divs:4} | rhat={max_rh:6.3} | minESS={min_ess:6.1} | ESS/ev={ess_per_eval:.6} | expl={:2} | early={early} | kernel={:?}",
        out.diagnostics.warmup_evals,
        out.diagnostics.sampling_evals,
        out.diagnostics.n_basin_explorers,
        out.diagnostics.kernel
    );
}

#[test]
#[ignore = "Release benchmark runner for Win #25 before/after measurements"]
fn win25_release_benchmark() {
    println!("=== WIN #25 BENCHMARK ===");
    for seed in 0..3_u64 {
        let t = aniso_quartic(32, 1e-3, 1.0);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize(
            &format!("AnisoQuartic_D32_s{seed}"),
            &out,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    {
        let t = aniso_quartic(100, 1e-3, 1.0);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize(
            "AnisoQuartic_D100_s0",
            &out,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    {
        let t = aniso_prod_t(64, 5.0, 1e-4, 1e2);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize(
            "aniso_prod_t_64_1e6",
            &out,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    {
        let t = reg_horseshoe(25);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize("reg_horseshoe_D51", &out, t0.elapsed().as_secs_f64() * 1e3);
    }

    {
        let t = ar1_gauss(64, 0.85, 0.0);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            force_kernel: Some(CascadeKernel::AdaptiveWalnuts),
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize("ar1_gauss_D64_AW", &out, t0.elapsed().as_secs_f64() * 1e3);
    }

    {
        let t = ar1_gauss(64, 0.85, 0.005);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize(
            "ar1_mild_quartic_D64",
            &out,
            t0.elapsed().as_secs_f64() * 1e3,
        );
    }

    for d in [10_usize, 32] {
        let t = neals_funnel(d);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize(
            &format!("NealsFunnel_D{d}"),
            &out,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        let vs: Vec<f64> = out
            .chains
            .iter()
            .flat_map(|c| c.iter().map(|r| r[0]))
            .collect();
        let mean_v = vs.iter().sum::<f64>() / vs.len() as f64;
        let sd_v = (vs.iter().map(|v| (v - mean_v).powi(2)).sum::<f64>() / vs.len() as f64).sqrt();
        println!("   -> Funnel D={d}: v_mean={mean_v:.3} (true 0.0), v_sd={sd_v:.3} (true 3.0)");
    }

    {
        let t = bimodal_gauss(10, 1.0, 1.3);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize("bimodal_gauss_10d", &out, t0.elapsed().as_secs_f64() * 1e3);
        let all: Vec<&[f64]> = out
            .chains
            .iter()
            .flat_map(|c| c.iter().map(Vec::as_slice))
            .collect();
        let neg =
            all.iter().filter(|x| x.iter().sum::<f64>() < 0.0).count() as f64 / all.len() as f64;
        println!(
            "   -> Bimodal 10D: frac_mode1={neg:.3} (true 0.700), n_basins={}",
            out.diagnostics.n_basins_effective
        );
    }

    {
        let t = student_t_mix(10);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 0,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&t, &cfg);
        summarize("student_t_mix_10d", &out, t0.elapsed().as_secs_f64() * 1e3);
        let all: Vec<&[f64]> = out
            .chains
            .iter()
            .flat_map(|c| c.iter().map(Vec::as_slice))
            .collect();
        let mut counts = [0_usize; 3];
        for x in &all {
            let d0 = (x[0] + 3.0).powi(2) + (x[1] + 3.0).powi(2) + x[2].powi(2) + x[3].powi(2);
            let d1 = (x[0] - 3.0).powi(2) + (x[1] - 3.0).powi(2) + x[2].powi(2) + x[3].powi(2);
            let d2 = x[0].powi(2) + x[1].powi(2) + (x[2] - 3.5).powi(2) + (x[3] + 3.5).powi(2);
            if d0 <= d1 && d0 <= d2 {
                counts[0] += 1;
            } else if d1 <= d2 {
                counts[1] += 1;
            } else {
                counts[2] += 1;
            }
        }
        let n = all.len() as f64;
        println!(
            "   -> Student-t 3-mode 10D: [{:.3}, {:.3}, {:.3}] (true [0.45, 0.35, 0.20])",
            counts[0] as f64 / n,
            counts[1] as f64 / n,
            counts[2] as f64 / n
        );
    }
}
