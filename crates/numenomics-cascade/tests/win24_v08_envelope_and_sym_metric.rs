//! Win #24 — Cascade v0.8 Envelope (`RowMhmc` d<=1024 + direct handoff, `CondGaussianTransport`
//! d<=256) and Symmetry-Derived `PlateShared` Block-Diagonal Metric (`d > 200`).
//!
//! Includes fast debug-friendly adversarial and parity tests (`< 5s` in debug mode) plus an
//! ignored `--release` benchmark harness (`bench_win24_suite`).
#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]

use std::time::Instant;

use numenomics_cascade::cascade::engine::{
    CascadeConfig, CascadeKernel as EngineKernel, DiscoveredBasin, ScoutConfig, run_cascade,
    scout::run_parallel_scout,
};
use numenomics_cascade::cascade::plan::{
    CascadeKernel, CascadeRunConfig, run_cascade_with_seeded_basins_and_plan,
};
use numenomics_cascade::target::Target;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_diag::ess::bulk_tail_ess;
use numenomics_diag::rhat::rank_split_rhat;
use numenomics_kernels::v08_envelope::{
    v06_cond_gauss_affordable, v06_row_exact_hessian_affordable,
};

const RELEASE: bool = !cfg!(debug_assertions);

struct GradTarget<F> {
    dim: usize,
    eval: F,
}

impl<F> GradTarget<F>
where
    F: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
{
    fn new(dim: usize, eval: F) -> Self {
        Self { dim, eval }
    }
}

impl<F> Target for GradTarget<F>
where
    F: Fn(&[f64], &mut [f64]) -> f64 + Send + Sync,
{
    fn dim(&self) -> usize {
        self.dim
    }
    fn log_density(&self, x: &[f64]) -> f64 {
        let mut g = vec![0.0_f64; self.dim];
        (self.eval)(x, &mut g)
    }
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        (self.eval)(x, grad)
    }
}

/// Exact O(d) AR(1) Gaussian target with covariance `Sigma_{ij} = rho^{|i - j|}` and mean `shift`.
fn make_ar1_gaussian(d: usize, rho: f64, shift: f64) -> impl Target {
    let inv_omr2 = 1.0 / (1.0 - rho * rho);
    let diag_mid = (1.0 + rho * rho) * inv_omr2;
    let off = -rho * inv_omr2;
    GradTarget::new(d, move |x: &[f64], g: &mut [f64]| {
        let mut lp = 0.0_f64;
        for i in 0..d {
            let xi = x[i] - shift;
            let diag = if i == 0 || i + 1 == d {
                inv_omr2
            } else {
                diag_mid
            };
            let mut pxi = diag * xi;
            if i > 0 {
                pxi += off * (x[i - 1] - shift);
            }
            if i + 1 < d {
                pxi += off * (x[i + 1] - shift);
            }
            lp -= 0.5 * xi * pxi;
            g[i] = -pxi;
        }
        lp
    })
}

/// Standard Neal's funnel: `v ~ N(0, 3^2)`, `x_i | v ~ N(0, exp(v))` for `i = 1..d-1`.
fn make_neals_funnel(d: usize) -> impl Target {
    GradTarget::new(d, move |x: &[f64], g: &mut [f64]| {
        let v = x[0];
        if !v.is_finite() || v.abs() > 40.0 {
            g.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let inv_var = (-v).exp();
        let mut sum_sq = 0.0_f64;
        for j in 1..d {
            sum_sq += x[j] * x[j];
            g[j] = -x[j] * inv_var;
        }
        let m = (d - 1) as f64;
        let lp = -0.5 * (v * v) / 9.0 - 0.5 * m * v - 0.5 * sum_sq * inv_var;
        g[0] = -v / 9.0 - 0.5 * m + 0.5 * sum_sq * inv_var;
        lp
    })
}

/// Ill-conditioned 1-hidden-layer `tanh` binary classification BNN with `S_H ⋉ (Z/2)^H` symmetry.
/// Layout: `W1` (`H * d_in`), `b1` (`H`), `w2` (`H`), `b2` (`1`), `lt1` (`1`), `lt2` (`1`).
/// Total dim `d = H * (d_in + 2) + 3`.
fn make_illcond_tanh_bnn(
    h: usize,
    d_in: usize,
    n_obs: usize,
    seed: u64,
    asymmetric_unit0: bool,
) -> impl Target {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 777);
    let mut x_data: Vec<Vec<f64>> = Vec::with_capacity(n_obs);
    let mut y_data: Vec<f64> = Vec::with_capacity(n_obs);
    let col_scales: Vec<f64> = (0..d_in)
        .map(|j| 10.0_f64.powf(-1.0 + 2.0 * (j as f64) / ((d_in.max(2) - 1) as f64)))
        .collect();
    let true_w: Vec<f64> = (0..d_in)
        .map(|j| if j % 3 == 0 { 0.3 } else { -0.15 })
        .collect();
    for _ in 0..n_obs {
        let mut row = vec![0.0_f64; d_in];
        let mut z = rng.normal_f64();
        for j in 0..d_in {
            z = 0.94 * z + (1.0_f64 - 0.94 * 0.94).sqrt() * rng.normal_f64();
            row[j] = z * col_scales[j];
        }
        let lin: f64 = row.iter().zip(&true_w).map(|(a, b)| a * b).sum();
        let p = 1.0 / (1.0 + (-lin).exp());
        let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
        x_data.push(row);
        y_data.push(y);
    }

    let n_w1 = h * d_in;
    let dim = n_w1 + 2 * h + 3;
    GradTarget::new(dim, move |u: &[f64], g: &mut [f64]| {
        let b2 = u[n_w1 + 2 * h];
        let lt1 = u[n_w1 + 2 * h + 1];
        let lt2 = u[n_w1 + 2 * h + 2];
        if !lt1.is_finite() || !lt2.is_finite() || lt1.abs() > 15.0 || lt2.abs() > 15.0 {
            g.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let inv_v1 = (-2.0 * lt1).exp();
        let inv_v2 = (-2.0 * lt2).exp();
        g.fill(0.0);

        let mut lp = -0.5 * (lt1 * lt1 + lt2 * lt2) - 0.125 * b2 * b2;
        g[n_w1 + 2 * h] = -0.25 * b2;

        let mut w1_sq = 0.0_f64;
        for i in 0..n_w1 {
            w1_sq += u[i] * u[i];
            g[i] = -u[i] * inv_v1;
        }
        lp -= 0.5 * w1_sq * inv_v1 + (n_w1 as f64) * lt1;
        g[n_w1 + 2 * h + 1] = -lt1 + w1_sq * inv_v1 - (n_w1 as f64);

        let mut w2_sq = 0.0_f64;
        for k in 0..h {
            let b1k = u[n_w1 + k];
            let w2k = u[n_w1 + h + k];
            // Optional broken symmetry: distinct non-zero bias prior center per unit.
            let bias_shift = if asymmetric_unit0 {
                0.7 * ((k + 1) as f64)
            } else {
                0.0
            };
            let db = b1k - bias_shift;
            lp -= 0.125 * db * db;
            g[n_w1 + k] = -0.25 * db;
            w2_sq += w2k * w2k;
            g[n_w1 + h + k] = -w2k * inv_v2;
        }
        lp -= 0.5 * w2_sq * inv_v2 + (h as f64) * lt2;
        g[n_w1 + 2 * h + 2] = -lt2 + w2_sq * inv_v2 - (h as f64);

        let mut act = vec![0.0_f64; h];
        for (row, &y) in x_data.iter().zip(&y_data) {
            let mut logit = b2;
            for k in 0..h {
                let mut pre = u[n_w1 + k];
                let base = k * d_in;
                for j in 0..d_in {
                    pre += row[j] * u[base + j];
                }
                let a = pre.tanh();
                act[k] = a;
                logit += a * u[n_w1 + h + k];
            }
            let softplus = if logit > 0.0 {
                logit + (-logit).exp().ln_1p()
            } else {
                logit.exp().ln_1p()
            };
            lp += y * logit - softplus;
            let p = 1.0 / (1.0 + (-logit).exp());
            let resid = y - p;
            g[n_w1 + 2 * h] += resid;
            for k in 0..h {
                let a = act[k];
                g[n_w1 + h + k] += resid * a;
                let back = resid * u[n_w1 + h + k] * (1.0 - a * a);
                g[n_w1 + k] += back;
                let base = k * d_in;
                for j in 0..d_in {
                    g[base + j] += back * row[j];
                }
            }
        }
        lp
    })
}

fn summarize_chains(chains: &[Vec<Vec<f64>>]) -> (f64, f64) {
    if chains.is_empty() || chains[0].is_empty() {
        return (0.0, f64::NAN);
    }
    let d = chains[0][0].len();
    let mut min_ess = f64::INFINITY;
    let mut max_rhat = 0.0_f64;
    for j in 0..d {
        let per_chain: Vec<Vec<f64>> = chains
            .iter()
            .map(|c| c.iter().map(|draw| draw[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = per_chain.iter().map(Vec::as_slice).collect();
        let e = bulk_tail_ess(&refs).ess_bulk;
        let r = rank_split_rhat(&refs).value;
        if e.is_finite() {
            min_ess = min_ess.min(e);
        }
        if r.is_finite() {
            max_rhat = max_rhat.max(r);
        }
    }
    (min_ess, max_rhat)
}

/// Non-Gaussian / curved target at `D = 300` must NEVER falsely trigger `constant_hessian`
/// or route into `RowMhmc`.
#[test]
fn non_gaussian_curved_300d_rejected_by_constant_hessian_probe() {
    let d = 300;
    // Coupled banana + quartic tail target in 300D.
    let curved = GradTarget::new(d, move |x: &[f64], g: &mut [f64]| {
        let mut lp = 0.0_f64;
        for i in (0..d).step_by(2) {
            let a = x[i];
            let b = x[i + 1];
            let r = b - 0.4 * (a * a - 1.0);
            lp += -0.5 * a * a - 0.1 * a.powi(4) - 2.0 * r * r;
            g[i] = -a - 0.4 * a.powi(3) + 3.2 * r * a;
            g[i + 1] = -4.0 * r;
        }
        lp
    });
    let scout_cfg = ScoutConfig::for_dim(d, 0, 7, true);
    let report = run_parallel_scout(&curved, scout_cfg);
    assert!(
        !report.constant_hessian,
        "curved 300D target must NOT pass constant_hessian probe"
    );

    // Tight capped run confirms non-RowMhmc routing end-to-end.
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 4,
        max_evals: 2_500,
        seed: 7,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&curved, &cfg);
    assert_ne!(
        out.diagnostics.kernel,
        Some(EngineKernel::RowMhmc),
        "curved 300D target must never route to RowMhmc"
    );
}

/// Tight warmup budget (`warm_left < 2*d + 128`) must reject `RowMhmc` via the Anneal gate
/// and never overspend the evaluation cap.
#[test]
fn tight_warmup_budget_gates_row_mhmc_and_respects_cap() {
    let d = 300_u64;
    assert_eq!(v06_row_exact_hessian_affordable(d, 2 * d + 127, 1024), 0);
    assert_eq!(v06_row_exact_hessian_affordable(d, 2 * d + 128, 1024), 1);
    assert_eq!(v06_row_exact_hessian_affordable(1025, u64::MAX, 1024), 0);
    assert_eq!(v06_row_exact_hessian_affordable(0, u64::MAX, 1024), 0);
    assert_eq!(v06_cond_gauss_affordable(65, 4 * (80 + 6 * 65) - 1), 0);
    assert_eq!(v06_cond_gauss_affordable(65, 4 * (80 + 6 * 65)), 1);
    assert_eq!(v06_cond_gauss_affordable(257, u64::MAX), 0);

    // Gaussian at D = 300 with max_evals = 2_000 (warmup_frac = 0.20 => warm_stop = 400 < 728).
    let target = make_ar1_gaussian(300, 0.5, 0.5);
    let cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 4,
        max_evals: 2_000,
        warmup_frac: 0.20,
        seed: 11,
        parallel_chains: false,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert_ne!(
        out.diagnostics.kernel,
        Some(EngineKernel::RowMhmc),
        "tight warmup budget (< 2d + 128) must not route to RowMhmc"
    );
    assert!(
        out.diagnostics.total_evals <= cfg.max_evals as u64,
        "must not overspend max_evals: got {} > {}",
        out.diagnostics.total_evals,
        cfg.max_evals
    );
}

/// AR(1) Gaussian above the old `d = 256` cliff routes cleanly into `RowMhmc` with direct
/// `scout.basins[0]` handoff (skipping duplicate Pathfinder/`discover`) and accurate posterior.
#[test]
fn ar1_gaussian_above_256_direct_row_handoff_parity() {
    let d = if RELEASE { 512 } else { 260 };
    let draws = if RELEASE { 100 } else { 20 };
    let n_chains = if RELEASE { 4 } else { 2 };
    let target = make_ar1_gaussian(d, 0.7, 1.5);
    let cfg = CascadeConfig {
        n_chains,
        draws_per_chain: draws,
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(out.diagnostics.constant_hessian);
    assert_eq!(out.diagnostics.kernel, Some(EngineKernel::RowMhmc));
    assert!(
        out.diagnostics.warmup_evals < (2 * d + 2_000) as u64,
        "direct RowMhmc handoff should skip duplicate Pathfinder/discover: warmup_evals={}",
        out.diagnostics.warmup_evals
    );
    // Posterior mean sanity check across all coordinates (true mean = 1.5, sd = 1.0).
    let n_total = (out.n_chains() * out.draws_per_chain()) as f64;
    let avg_coord_mean: f64 = (0..d)
        .map(|j| out.chains.iter().flatten().map(|x| x[j]).sum::<f64>() / n_total)
        .sum::<f64>()
        / (d as f64);
    assert!(
        (avg_coord_mean - 1.5).abs() < 0.35,
        "posterior mean drift: got {avg_coord_mean:.3}, expected ~1.5"
    );
}

/// Indefinite / near-singular Hessian in `try_exact_hessian_whitening` must cleanly trigger
/// the `sym_eig` fallback without NaN or panic.
#[test]
fn indefinite_near_singular_hessian_falls_back_cleanly() {
    let d = 12;
    // Coordinate 0 has near-singular / locally inverted curvature around 0 (exact -1e-4 at 0,
    // strongly confining quartic `-0.25 * x[0]^4` globally); coordinates 1..d are standard normal.
    let target = GradTarget::new(d, move |x: &[f64], g: &mut [f64]| {
        let mut lp = 0.0_f64;
        // Locally indefinite at x[0] = 0: d^2/dx0^2 (0.25 x0^2 - 0.25 x0^4) = +0.5 > 0
        // so negative Hessian has eigenvalue -0.5 (Cholesky MUST fail and fall back to sym_eig!).
        lp += 0.25 * x[0] * x[0] - 0.25 * x[0].powi(4);
        g[0] = 0.5 * x[0] - x[0].powi(3);
        for j in 1..d {
            lp -= 0.5 * x[j] * x[j];
            g[j] = -x[j];
        }
        lp
    });
    let seeded = vec![DiscoveredBasin {
        mode: vec![0.0; d],
        diag_scale: vec![1.0; d],
        mode_lp: 0.0,
        elbo: 0.0,
        weight: 1.0,
        hit_count: 1,
        converged: true,
        local_chol: None,
    }];
    let cfg = CascadeRunConfig {
        n_chains: 2,
        draws_per_chain: 8,
        seed: 19,
        parallel_chains: false,
        force_kernel: Some(CascadeKernel::RowMhmc),
        ..CascadeRunConfig::default()
    };
    let (out, _plan) = run_cascade_with_seeded_basins_and_plan(&target, &cfg, &seeded);
    assert!(
        !out.abstained,
        "indefinite Hessian fallback should still produce finite draws: {:?}",
        out.abstain_reason
    );
    assert!(
        out.chains.iter().flatten().flatten().all(|v| v.is_finite()),
        "all draws must be finite after sym_eig fallback"
    );
}

/// `NealsFunnel` above the old `d = 64` cap (`D = 70` in debug / `D = 150` in release)
/// activates `CondGaussianTransport` cleanly with zero divergences and accurate `v` distribution.
#[test]
fn neals_funnel_above_64_activates_cond_gaussian_transport() {
    let d = if RELEASE { 150 } else { 70 };
    let n_chains = if RELEASE { 4 } else { 2 };
    let draws = if RELEASE { 200 } else { 25 };
    let max_evals = if RELEASE { 0 } else { 18_000 };
    let target = make_neals_funnel(d);
    let cfg = CascadeConfig {
        n_chains,
        draws_per_chain: draws,
        max_evals,
        warmup_frac: 0.45,
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(
        out.diagnostics.cond_gaussian_active,
        "CondGaussianTransport must activate for Neal's Funnel D={d} (> 64); notes={:?}",
        out.diagnostics.notes
    );
    assert_eq!(
        out.diagnostics.n_divergent, 0,
        "expected 0 divergences on flattened Neal's Funnel D={d}"
    );
    // Check marginal v ~ N(0, 3^2) is well-sampled without neck bias.
    let v_draws: Vec<f64> = out.chains.iter().flatten().map(|x| x[0]).collect();
    let v_mean = v_draws.iter().sum::<f64>() / (v_draws.len() as f64);
    let v_sd =
        (v_draws.iter().map(|v| (v - v_mean).powi(2)).sum::<f64>() / (v_draws.len() as f64)).sqrt();
    assert!(
        v_mean.abs() < 1.2 && (1.5..=4.5).contains(&v_sd),
        "Neal's Funnel D={d} v marginal out of range: mean={v_mean:.2}, sd={v_sd:.2}"
    );
    if RELEASE {
        let (min_ess, max_rhat) = summarize_chains(&out.chains);
        assert!(
            min_ess > 50.0 && max_rhat < 1.08,
            "release D={d} funnel quality: ess={min_ess:.1}, rhat={max_rhat:.3}"
        );
    }
}

/// BNN `tanh` symmetry with `d > 200` (`H = 8`, `d_in = 26`, `d = 225`) activates the
/// symmetry-derived `PlateShared` block-diagonal metric (and preserves it through
/// `symmetrize_metric`), while a broken-symmetry BNN is NOT falsely grouped.
#[test]
fn bnn_symmetry_gt_200d_activates_plate_shared_and_rejects_broken_symmetry() {
    let h = 8_usize;
    let d_in = 26_usize;
    let n_w1 = h * d_in;
    let d = n_w1 + 2 * h + 1; // 8 * 28 + 1 = 225 > MAX_DENSE_SPD_DIM (200)
    let n_obs = if RELEASE { 30 } else { 4 };
    let draws = if RELEASE { 100 } else { 8 };
    let n_chains = if RELEASE { 4 } else { 2 };

    let make_bnn = |break_sym: bool| {
        let mut rng = Substream::new(99, PhaseDomain::Pilot, 0, 555);
        let data: Vec<(Vec<f64>, f64)> = (0..n_obs)
            .map(|_| {
                let mut x = vec![0.0_f64; d_in];
                let mut z = rng.normal_f64();
                for (j, xj) in x.iter_mut().enumerate() {
                    z = 0.85 * z + (1.0_f64 - 0.85 * 0.85).sqrt() * rng.normal_f64();
                    *xj = z * (0.2 + 0.05 * (j as f64));
                }
                let y = if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 };
                (x, y)
            })
            .collect();
        GradTarget::new(d, move |u: &[f64], g: &mut [f64]| {
            let mut lp = -0.5 * u.iter().map(|v| v * v).sum::<f64>();
            for (gi, &ui) in g.iter_mut().zip(u) {
                *gi = -ui;
            }
            if break_sym {
                for k in 0..h {
                    let shift = 0.6 * ((k + 1) as f64);
                    lp += shift * u[n_w1 + k];
                    g[n_w1 + k] += shift;
                }
            }
            let mut acts = [0.0_f64; 8];
            for (row, y) in &data {
                let mut logit = u[n_w1 + 2 * h];
                for k in 0..h {
                    let mut pre = u[n_w1 + k];
                    let base = k * d_in;
                    for j in 0..d_in {
                        pre += row[j] * u[base + j];
                    }
                    let a = pre.tanh();
                    acts[k] = a;
                    logit += a * u[n_w1 + h + k];
                }
                let softplus = if logit > 0.0 {
                    logit + (-logit).exp().ln_1p()
                } else {
                    logit.exp().ln_1p()
                };
                lp += y * logit - softplus;
                let resid = y - 1.0 / (1.0 + (-logit).exp());
                g[n_w1 + 2 * h] += resid;
                for k in 0..h {
                    let a = acts[k];
                    g[n_w1 + h + k] += resid * a;
                    let back = resid * u[n_w1 + h + k] * (1.0 - a * a);
                    g[n_w1 + k] += back;
                    let base = k * d_in;
                    for j in 0..d_in {
                        g[base + j] += back * row[j];
                    }
                }
            }
            lp
        })
    };

    let sym_bnn = make_bnn(false);
    let cfg = CascadeConfig {
        n_chains,
        draws_per_chain: draws,
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&sym_bnn, &cfg);
    assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
    assert!(
        out.diagnostics.symmetry_ln_order > 15.0,
        "expected S_8 ⋉ (Z/2)^8 symmetry (ln_order ~ 16.15), got {:.2}",
        out.diagnostics.symmetry_ln_order
    );
    assert!(
        !out.diagnostics.metric_dense,
        "d=225 > 200 must use PlateShared, not dense d x d"
    );
    assert!(
        out.diagnostics
            .notes
            .iter()
            .any(|n| n.contains("plate=true")),
        "expected PlateShared metric to remain active on d=225 BNN; notes={:?}",
        out.diagnostics.notes
    );

    // Broken-symmetry BNN (every unit has a distinct bias shift): must NOT be grouped.
    let asym_bnn = make_bnn(true);
    let asym_cfg = CascadeConfig {
        n_chains: 2,
        draws_per_chain: 4,
        seed: 42,
        parallel_chains: true,
        ..CascadeConfig::default()
    };
    let asym_out = run_cascade(&asym_bnn, &asym_cfg);
    assert!(
        asym_out.diagnostics.symmetry_ln_order == 0.0,
        "asymmetric BNN must have 0 detected symmetry, got {:.2}",
        asym_out.diagnostics.symmetry_ln_order
    );
    assert!(
        !asym_out
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("plate=true")),
        "broken-symmetry BNN must NOT activate PlateShared; notes={:?}",
        asym_out.diagnostics.notes
    );
}

#[test]
#[ignore = "timing benchmark run explicitly under ~/.cache/10wh/timing.lock"]
fn bench_win24_suite() {
    println!("=== AR(1) Gaussian (rho=0.7) ===");
    for d in [64_usize, 128, 256, 257, 384, 512] {
        let target = make_ar1_gaussian(d, 0.7, 1.5);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&target, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (min_ess, max_rhat) = summarize_chains(&out.chains);
        println!(
            "ar1_gauss D={d:<3} kernel={:?} total={} warm={} samp={} wall_ms={wall_ms:.1} ess={min_ess:.1} rhat={max_rhat:.3} abst={}",
            out.diagnostics.kernel,
            out.diagnostics.total_evals,
            out.diagnostics.warmup_evals,
            out.diagnostics.sampling_evals,
            out.abstained,
        );
    }

    println!("=== Neal's Funnel ===");
    for d in [64_usize, 65, 150] {
        let target = make_neals_funnel(d);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&target, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (min_ess, max_rhat) = summarize_chains(&out.chains);
        let cg_active = out
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("CondGaussianTransport active"));
        println!(
            "neals_funnel D={d:<3} kernel={:?} cg={cg_active} total={} warm={} samp={} wall_ms={wall_ms:.1} ess={min_ess:.1} rhat={max_rhat:.3} divs={}",
            out.diagnostics.kernel,
            out.diagnostics.total_evals,
            out.diagnostics.warmup_evals,
            out.diagnostics.sampling_evals,
            out.diagnostics.n_divergent,
        );
    }

    println!("=== Ill-conditioned tanh BNN (H=8, d_in=30, d=259) ===");
    {
        let target = make_illcond_tanh_bnn(8, 30, 80, 123, false);
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 250,
            seed: 42,
            parallel_chains: true,
            ..CascadeConfig::default()
        };
        let t0 = Instant::now();
        let out = run_cascade(&target, &cfg);
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let evals_per_draw = (out.diagnostics.sampling_evals as f64)
            / ((out.diagnostics.n_chains * out.diagnostics.draws_per_chain).max(1) as f64);
        let (min_ess, max_rhat) = summarize_chains(&out.chains);
        println!(
            "illcond_bnn259 kernel={:?} step={:.4} evals/draw={evals_per_draw:.1} total={} warm={} samp={} wall_ms={wall_ms:.1} dense={} sym_ln={:.2} sym_rhat={:.3} ess={min_ess:.1} rhat={max_rhat:.3}",
            out.diagnostics.kernel,
            out.diagnostics.step_size,
            out.diagnostics.total_evals,
            out.diagnostics.warmup_evals,
            out.diagnostics.sampling_evals,
            out.diagnostics.metric_dense,
            out.diagnostics.symmetry_ln_order,
            out.diagnostics.symmetry_rhat,
        );
    }
}
