//! Integration & empirical benchmark tests for `v0.9.0` `QuadraticShearTransport`
//! (`ConditionalTransport::QuadraticShear` + `FrozenTransport` typestate, backed by
//! `Numenomics/pudding#183` `ShearTransport.lean`).
//!
//! Verifies:
//! 1. 10D Rosenbrock (`b = 50.0`, exact `log Z = 0.0`): automatic activation, major ESS/s &
//!    ESS/eval speedup, and accurate frozen-transport `BridgeLogZ` (`MCSE < 0.3`).
//! 2. Rotated 10D curved ridge / Banana (exact `log Z = 0.0`): rotation-invariant antithetic-parity
//!    discovery, ESS speedup, and accurate frozen-transport `BridgeLogZ`.
//! 3. Zero-overhead no-op on correlated rotated 10D Gaussian (exact zero extra target evals!).
//! 4. Zero regressions on 10D Neal's funnel (`quadratic_shear_active == false`, funnel transport
//!    retains control and exact `log Z` accuracy).

#![allow(clippy::cast_precision_loss)]

use numenomics_cascade::cascade::engine::integral_estimate::{
    LOG_Z_MCSE_RELIABILITY_THRESHOLD, LogZReliability,
};
use numenomics_cascade::cascade::engine::{CascadeConfig, OutputContract, run_cascade};
use numenomics_cascade::target::Target;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::{self, dot};
use numenomics_core::special::HALF_LN_2PI;

/// Exact-normalized `D`-dimensional paired Rosenbrock (`D` even, `exact log Z = 0.0`):
/// `x_{2k} ~ N(1, 0.5)` and `x_{2k+1} | x_{2k} ~ N(x_{2k}^2, 1/(2b))`.
struct ExactPairedRosenbrock {
    dim: usize,
    b: f64,
}

impl Target for ExactPairedRosenbrock {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let norm_pair = -core::f64::consts::PI.ln() + 0.5 * self.b.ln();
        let mut lp = 0.0;
        for k in 0..(self.dim / 2) {
            let a = x[2 * k];
            let c = x[2 * k + 1];
            let r1 = 1.0 - a;
            let r2 = c - a * a;
            lp += norm_pair - r1 * r1 - self.b * r2 * r2;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let norm_pair = -core::f64::consts::PI.ln() + 0.5 * self.b.ln();
        let mut lp = 0.0;
        for k in 0..(self.dim / 2) {
            let a = x[2 * k];
            let c = x[2 * k + 1];
            let r1 = 1.0 - a;
            let r2 = c - a * a;
            lp += norm_pair - r1 * r1 - self.b * r2 * r2;
            grad[2 * k] = 2.0 * r1 + 4.0 * self.b * a * r2;
            grad[2 * k + 1] = -2.0 * self.b * r2;
        }
        lp
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

/// Deterministic Haar-like orthogonal matrix `R ∈ O(d)`.
fn orthogonal_cols(d: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, 13, 0);
    let mut cols: Vec<Vec<f64>> = (0..d)
        .map(|j| {
            let mut e = vec![0.0_f64; d];
            e[j] = 1.0;
            e
        })
        .collect();
    for _ in 0..d {
        let mut u: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let nrm = dot(&u, &u).sqrt();
        for v in &mut u {
            *v /= nrm;
        }
        for col in &mut cols {
            let proj = 2.0 * dot(&u, col);
            for (c, &ui) in col.iter_mut().zip(u.iter()) {
                *c -= proj * ui;
            }
        }
    }
    cols
}

/// Exact-normalized rotated 10D curved ridge / Banana (`exact log Z = 0.0`):
/// In latent coordinates `y = R^T x`:
///   `y_0 ~ N(0, s_0^2)`, `y_1 ~ N(0, s_0^2)`,
///   `y_j | y_0, y_1 ~ N(b * (y_0^2 - s_0^2) + c * y_0 * y_1, s_c^2)` for `j = 2..5`,
///   `y_j ~ N(0, 1)` for `j = 6..10`.
struct ExactRotatedCurvedRidge {
    dim: usize,
    rot: Vec<Vec<f64>>,
    s0: f64,
    sc: f64,
    b: f64,
    c_cross: f64,
}

impl ExactRotatedCurvedRidge {
    fn new(dim: usize, seed: u64) -> Self {
        Self {
            dim,
            rot: orthogonal_cols(dim, seed),
            s0: 2.0,
            sc: 0.2,
            b: 0.5,
            c_cross: 0.35,
        }
    }
}

impl Target for ExactRotatedCurvedRidge {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let mut y = vec![0.0_f64; self.dim];
        for k in 0..self.dim {
            y[k] = dot(&self.rot[k], x);
        }
        let inv_var_pred = 1.0 / (self.s0 * self.s0);
        let inv_var_child = 1.0 / (self.sc * self.sc);
        let mut lp = -2.0 * (HALF_LN_2PI + self.s0.ln())
            - 0.5 * y[0] * y[0] * inv_var_pred
            - 0.5 * y[1] * y[1] * inv_var_pred;
        let shift = self.b * (y[0] * y[0] - self.s0 * self.s0) + self.c_cross * y[0] * y[1];
        for &yj in &y[2..6] {
            let r = yj - shift;
            lp += -HALF_LN_2PI - self.sc.ln() - 0.5 * r * r * inv_var_child;
        }
        for &yj in &y[6..self.dim] {
            lp += -HALF_LN_2PI - 0.5 * yj * yj;
        }
        lp
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let mut y = vec![0.0_f64; self.dim];
        for k in 0..self.dim {
            y[k] = dot(&self.rot[k], x);
        }
        let inv_var_pred = 1.0 / (self.s0 * self.s0);
        let inv_var_child = 1.0 / (self.sc * self.sc);
        let mut lp = -2.0 * (HALF_LN_2PI + self.s0.ln())
            - 0.5 * y[0] * y[0] * inv_var_pred
            - 0.5 * y[1] * y[1] * inv_var_pred;
        let shift = self.b * (y[0] * y[0] - self.s0 * self.s0) + self.c_cross * y[0] * y[1];
        let dshift_dy0 = 2.0 * self.b * y[0] + self.c_cross * y[1];
        let dshift_dy1 = self.c_cross * y[0];

        let mut gy = vec![0.0_f64; self.dim];
        gy[0] = -y[0] * inv_var_pred;
        gy[1] = -y[1] * inv_var_pred;
        for j in 2..6 {
            let r = y[j] - shift;
            lp += -HALF_LN_2PI - self.sc.ln() - 0.5 * r * r * inv_var_child;
            let gr = r * inv_var_child;
            gy[j] = -gr;
            gy[0] += gr * dshift_dy0;
            gy[1] += gr * dshift_dy1;
        }
        for j in 6..self.dim {
            lp += -HALF_LN_2PI - 0.5 * y[j] * y[j];
            gy[j] = -y[j];
        }
        grad.fill(0.0);
        for k in 0..self.dim {
            simd::axpy(grad, gy[k], &self.rot[k]);
        }
        lp
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

/// Exact-normalized `D`-dimensional Neal's funnel (`exact log Z = 0.0`).
struct ExactNealFunnel {
    dim: usize,
    sigma_v: f64,
}

impl Target for ExactNealFunnel {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let v = x[0];
        let lp_v = -HALF_LN_2PI - self.sigma_v.ln() - 0.5 * (v / self.sigma_v).powi(2);
        let n_ch = (self.dim - 1) as f64;
        let inv_var = (-v).exp();
        let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
        let lp_x = -n_ch * HALF_LN_2PI - 0.5 * n_ch * v - 0.5 * sq * inv_var;
        lp_v + lp_x
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let v = x[0];
        let n_ch = (self.dim - 1) as f64;
        let inv_var = (-v).exp();
        let sq: f64 = x[1..].iter().map(|xi| xi * xi).sum();
        grad[0] = -v / (self.sigma_v * self.sigma_v) - 0.5 * n_ch + 0.5 * sq * inv_var;
        for j in 1..self.dim {
            grad[j] = -x[j] * inv_var;
        }
        self.log_density(x)
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Exact
    }
}

fn min_bulk_ess(chains: &[Vec<Vec<f64>>]) -> f64 {
    let d = chains[0][0].len();
    let mut min_ess = f64::INFINITY;
    for j in 0..d {
        let col_chains: Vec<Vec<f64>> = chains
            .iter()
            .map(|ch| ch.iter().map(|row| row[j]).collect())
            .collect();
        let refs: Vec<&[f64]> = col_chains.iter().map(Vec::as_slice).collect();
        let (_rh, ess) = numenomics_diag::rhat::rank_split_rhat_and_bulk_ess(&refs);
        min_ess = min_ess.min(ess);
    }
    min_ess
}

#[test]
#[allow(clippy::too_many_lines)]
fn curved_10d_rosenbrock_quadratic_shear_improves_ess_and_exact_log_z() {
    let target = ExactPairedRosenbrock { dim: 10, b: 50.0 };
    let seeds = [11_u64, 29, 47];

    let mut base_ess_per_k_eval = 0.0;
    let mut shear_ess_per_k_eval = 0.0;
    let mut base_ess_per_s = 0.0;
    let mut shear_ess_per_s = 0.0;
    let mut base_lz_sq = 0.0;
    let mut shear_lz_sq = 0.0;

    for &seed in &seeds {
        let cfg_off = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 400,
            seed,
            parallel_chains: true,
            enable_quadratic_shear: false,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out_off = run_cascade(&target, &cfg_off);
        assert!(
            !out_off.abstained,
            "baseline Rosenbrock seed={seed} abstained: {:?}",
            out_off.abstain_reason
        );
        assert!(!out_off.diagnostics.quadratic_shear_active);
        let ess_off = min_bulk_ess(&out_off.chains);
        let ess_per_keval_off = ess_off * 1000.0 / (out_off.diagnostics.total_evals.max(1) as f64);
        let ess_per_s_off = ess_off / out_off.diagnostics.total_seconds.max(1e-6);
        let ie_off = out_off
            .integral_estimate
            .as_ref()
            .expect("baseline IntegralEstimate populated");

        let cfg_on = CascadeConfig {
            enable_quadratic_shear: true,
            ..cfg_off
        };
        let out_on = run_cascade(&target, &cfg_on);
        assert!(
            !out_on.abstained,
            "shear Rosenbrock seed={seed} abstained: {:?}",
            out_on.abstain_reason
        );
        assert!(
            out_on.diagnostics.quadratic_shear_active,
            "QuadraticShearTransport must activate on 10D Rosenbrock seed={seed}; notes={:?}",
            out_on.diagnostics.notes
        );
        assert!(
            !out_on.diagnostics.cond_gaussian_active,
            "cond_gaussian_active must remain false when QuadraticShearTransport activates"
        );
        assert!(
            out_on
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("(frozen-transport)")),
            "BridgeLogZ must run in frozen-transport coordinates on 10D Rosenbrock"
        );

        let ess_on = min_bulk_ess(&out_on.chains);
        let ess_per_keval_on = ess_on * 1000.0 / (out_on.diagnostics.total_evals.max(1) as f64);
        let ess_per_s_on = ess_on / out_on.diagnostics.total_seconds.max(1e-6);
        let ie_on = out_on
            .integral_estimate
            .as_ref()
            .expect("shear IntegralEstimate populated");

        assert!(ie_on.is_absolute_evidence);
        assert!(
            ie_on.log_z_mcse < LOG_Z_MCSE_RELIABILITY_THRESHOLD,
            "10D Rosenbrock frozen-shear MCSE must be < 0.3, got {:.4}",
            ie_on.log_z_mcse
        );
        assert_eq!(ie_on.log_z_reliability, LogZReliability::Reliable);
        assert!(
            ie_on.log_z_hat.abs() < 0.10,
            "10D Rosenbrock seed={seed} frozen-shear log_z_hat={:.4} too far from 0.0",
            ie_on.log_z_hat
        );

        eprintln!(
            "[10D Rosenbrock b=50 seed={seed}] baseline: min_ess={ess_off:.0} evals={} ess/1k={ess_per_keval_off:.2} ess/s={ess_per_s_off:.0} logZ={:+.4} (mcse={:.4}) | shear: min_ess={ess_on:.0} evals={} ess/1k={ess_per_keval_on:.2} ess/s={ess_per_s_on:.0} logZ={:+.4} (mcse={:.4})",
            out_off.diagnostics.total_evals,
            ie_off.log_z_hat,
            ie_off.log_z_mcse,
            out_on.diagnostics.total_evals,
            ie_on.log_z_hat,
            ie_on.log_z_mcse,
        );

        base_ess_per_k_eval += ess_per_keval_off;
        shear_ess_per_k_eval += ess_per_keval_on;
        base_ess_per_s += ess_per_s_off;
        shear_ess_per_s += ess_per_s_on;
        base_lz_sq += ie_off.log_z_hat * ie_off.log_z_hat;
        shear_lz_sq += ie_on.log_z_hat * ie_on.log_z_hat;
    }

    let n = seeds.len() as f64;
    let base_ke = base_ess_per_k_eval / n;
    let shear_ke = shear_ess_per_k_eval / n;
    let base_es = base_ess_per_s / n;
    let shear_es = shear_ess_per_s / n;
    let base_rmse = (base_lz_sq / n).sqrt();
    let shear_rmse = (shear_lz_sq / n).sqrt();
    eprintln!(
        "[10D Rosenbrock b=50 SUMMARY] ess/1k-eval: {base_ke:.2} -> {shear_ke:.2} ({:.2}x) | ess/s: {base_es:.0} -> {shear_es:.0} ({:.2}x) | logZ RMSE: {base_rmse:.4} -> {shear_rmse:.4}",
        shear_ke / base_ke.max(1e-9),
        shear_es / base_es.max(1e-9),
    );
    assert!(
        shear_ke > 2.0 * base_ke,
        "expected >=2x ESS/eval improvement on 10D Rosenbrock: base={base_ke:.2}, shear={shear_ke:.2}"
    );
    assert!(
        shear_rmse < 0.08 && shear_rmse < base_rmse,
        "expected tighter logZ RMSE with shear: base={base_rmse:.4}, shear={shear_rmse:.4}"
    );
}

#[test]
fn rotated_10d_curved_ridge_quadratic_shear_improves_ess_and_exact_log_z() {
    let target = ExactRotatedCurvedRidge::new(10, 2026);
    let seeds = [17_u64, 41];

    let mut base_ke_sum = 0.0;
    let mut shear_ke_sum = 0.0;
    let mut base_lz_sq = 0.0;
    let mut shear_lz_sq = 0.0;

    for &seed in &seeds {
        let cfg_off = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 400,
            seed,
            parallel_chains: true,
            enable_quadratic_shear: false,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out_off = run_cascade(&target, &cfg_off);
        assert!(!out_off.abstained);
        let ess_off = min_bulk_ess(&out_off.chains);
        let ke_off = ess_off * 1000.0 / (out_off.diagnostics.total_evals.max(1) as f64);
        let ie_off = out_off.integral_estimate.as_ref().expect("baseline IE");

        let cfg_on = CascadeConfig {
            enable_quadratic_shear: true,
            ..cfg_off
        };
        let out_on = run_cascade(&target, &cfg_on);
        assert!(!out_on.abstained);
        assert!(
            out_on.diagnostics.quadratic_shear_active,
            "QuadraticShearTransport must activate on rotated 10D curved ridge seed={seed}; notes={:?}",
            out_on.diagnostics.notes
        );
        let ess_on = min_bulk_ess(&out_on.chains);
        let ke_on = ess_on * 1000.0 / (out_on.diagnostics.total_evals.max(1) as f64);
        let ie_on = out_on.integral_estimate.as_ref().expect("shear IE");

        assert!(ie_on.log_z_mcse < LOG_Z_MCSE_RELIABILITY_THRESHOLD);
        assert_eq!(ie_on.log_z_reliability, LogZReliability::Reliable);
        assert!(
            ie_on.log_z_hat.abs() < 0.10,
            "rotated 10D curved ridge seed={seed} log_z_hat={:.4} far from 0.0",
            ie_on.log_z_hat
        );

        eprintln!(
            "[Rotated 10D Curved Ridge seed={seed}] baseline: min_ess={ess_off:.0} evals={} ess/1k={ke_off:.2} logZ={:+.4} | shear: min_ess={ess_on:.0} evals={} ess/1k={ke_on:.2} logZ={:+.4} (mcse={:.4})",
            out_off.diagnostics.total_evals,
            ie_off.log_z_hat,
            out_on.diagnostics.total_evals,
            ie_on.log_z_hat,
            ie_on.log_z_mcse,
        );

        base_ke_sum += ke_off;
        shear_ke_sum += ke_on;
        base_lz_sq += ie_off.log_z_hat * ie_off.log_z_hat;
        shear_lz_sq += ie_on.log_z_hat * ie_on.log_z_hat;
    }

    let n = seeds.len() as f64;
    let base_ke = base_ke_sum / n;
    let shear_ke = shear_ke_sum / n;
    let base_rmse = (base_lz_sq / n).sqrt();
    let shear_rmse = (shear_lz_sq / n).sqrt();
    eprintln!(
        "[Rotated 10D Curved Ridge SUMMARY] ess/1k-eval: {base_ke:.2} -> {shear_ke:.2} ({:.2}x) | logZ RMSE: {base_rmse:.4} -> {shear_rmse:.4}",
        shear_ke / base_ke.max(1e-9),
    );
    assert!(
        shear_ke > 2.0 * base_ke,
        "expected >=2x ESS/eval improvement on rotated curved ridge: base={base_ke:.2}, shear={shear_ke:.2}"
    );
    assert!(
        shear_rmse < 0.08 && shear_rmse < base_rmse,
        "expected tighter logZ RMSE on rotated curved ridge: base={base_rmse:.4}, shear={shear_rmse:.4}"
    );
}

#[test]
fn gaussian_target_is_zero_overhead_noop_with_quadratic_shear_enabled() {
    let d = 10;
    let rot = orthogonal_cols(d, 999);
    let scales: Vec<f64> = (0..d)
        .map(|i| 0.3 * (1.4_f64).powi(i32::try_from(i).unwrap_or(0)))
        .collect();
    let target = numenomics_cascade::target::FnTarget::new(
        d,
        {
            let rot = rot.clone();
            let scales = scales.clone();
            move |x: &[f64]| {
                let mut lp = 0.0;
                for k in 0..d {
                    let u = dot(&rot[k], x);
                    lp -= HALF_LN_2PI + scales[k].ln() + 0.5 * (u / scales[k]).powi(2);
                }
                lp
            }
        },
        move |x: &[f64], g: &mut [f64]| {
            let mut lp = 0.0;
            g.fill(0.0);
            for k in 0..d {
                let u = dot(&rot[k], x);
                let inv_v = 1.0 / (scales[k] * scales[k]);
                lp -= HALF_LN_2PI + scales[k].ln() + 0.5 * u * u * inv_v;
                simd::axpy(g, -u * inv_v, &rot[k]);
            }
            lp
        },
    )
    .with_normalization(NormalizationProvenance::Exact);

    let cfg_off = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 200,
        seed: 55,
        parallel_chains: true,
        enable_quadratic_shear: false,
        ..CascadeConfig::default()
    };
    let cfg_on = CascadeConfig {
        enable_quadratic_shear: true,
        ..cfg_off.clone()
    };

    let out_off = run_cascade(&target, &cfg_off);
    let out_on = run_cascade(&target, &cfg_on);
    assert!(!out_on.abstained);
    assert!(!out_on.diagnostics.quadratic_shear_active);
    assert_eq!(
        out_on.diagnostics.total_evals, out_off.diagnostics.total_evals,
        "zero-eval pre-screen must incur literally 0 extra target evaluations on Gaussian"
    );
    assert_eq!(
        out_on.chains, out_off.chains,
        "Gaussian chains must be bit-identical when quadratic shear is enabled"
    );
}

#[test]
fn neals_funnel_10d_has_zero_regression_and_never_activates_quadratic_shear() {
    let target = ExactNealFunnel {
        dim: 10,
        sigma_v: 3.0,
    };
    let cfg = CascadeConfig {
        n_chains: 4,
        draws_per_chain: 400,
        seed: 23,
        parallel_chains: true,
        enable_quadratic_shear: true,
        output_contract: OutputContract::IntegralEstimate,
        ..CascadeConfig::default()
    };
    let out = run_cascade(&target, &cfg);
    assert!(
        !out.abstained,
        "10D Neal's funnel abstained: {:?}",
        out.abstain_reason
    );
    assert!(
        !out.diagnostics.quadratic_shear_active,
        "Neal's funnel must NEVER activate QuadraticShearTransport"
    );
    let ie = out
        .integral_estimate
        .as_ref()
        .expect("IntegralEstimate populated on Neal's funnel");
    assert_eq!(ie.log_z_reliability, LogZReliability::Reliable);
    assert!(ie.log_z_mcse < LOG_Z_MCSE_RELIABILITY_THRESHOLD);
    assert!(
        ie.log_z_hat.abs() < 0.12,
        "10D Neal's funnel log_z_hat={:.4} drifted from 0.0",
        ie.log_z_hat
    );
}
