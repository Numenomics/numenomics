//! Integration tests for `v0.9.0` frozen-transport `BridgeLogZ` + `FrozenTransport -> Pullback`
//! typestate + `#317` `MCSE < 0.3` reliability gate on warped black-box funnels (`exact log Z = 0`).

#![allow(clippy::cast_precision_loss)]

use numenomics_cascade::cascade::engine::integral_estimate::{
    LOG_Z_MCSE_RELIABILITY_THRESHOLD, LogZReliability, run_cross_fit_bridge_integral_estimate,
};
use numenomics_cascade::cascade::engine::{CascadeConfig, OutputContract, run_cascade};
use numenomics_cascade::target::Target;
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::special::HALF_LN_2PI;

/// Exact-normalized `D`-dimensional Neal's funnel (`exact log Z = 0.0`):
/// `v ~ N(0, sigma_v^2)`, `x_i | v ~ N(0, exp(v))` for `i = 1..D-1`.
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

fn rmse(vals: &[f64]) -> f64 {
    let mse = vals.iter().map(|v| v * v).sum::<f64>() / (vals.len() as f64);
    mse.sqrt()
}

fn run_funnel_comparison(dim: usize, sigma_v: f64, seeds: &[u64]) -> (f64, f64, f64, f64) {
    let target = ExactNealFunnel { dim, sigma_v };
    let mut frozen_lzs = Vec::with_capacity(seeds.len());
    let mut raw_lzs = Vec::with_capacity(seeds.len());
    let mut frozen_mcses = Vec::with_capacity(seeds.len());
    let mut raw_mcses = Vec::with_capacity(seeds.len());
    let mut frozen_active_count = 0_usize;

    for &seed in seeds {
        let cfg = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 400,
            seed,
            parallel_chains: true,
            output_contract: OutputContract::IntegralEstimate,
            ..CascadeConfig::default()
        };
        let out = run_cascade(&target, &cfg);
        assert!(
            !out.abstained,
            "dim={dim} seed={seed} abstained: {:?}",
            out.abstain_reason
        );
        let ie = out
            .integral_estimate
            .as_ref()
            .expect("IntegralEstimateSummary populated under IntegralEstimate contract");
        if out
            .diagnostics
            .notes
            .iter()
            .any(|n| n.contains("(frozen-transport)"))
        {
            frozen_active_count += 1;
        }
        assert!(ie.is_absolute_evidence);
        assert!(
            ie.log_z_mcse < LOG_Z_MCSE_RELIABILITY_THRESHOLD,
            "dim={dim} seed={seed}: frozen-transport bridge MCSE should be < 0.3, got {:.4}",
            ie.log_z_mcse
        );
        assert_eq!(ie.log_z_reliability, LogZReliability::Reliable);
        assert_eq!(ie.absolute_log_z_hat, Some(ie.log_z_hat));
        frozen_lzs.push(ie.log_z_hat);
        frozen_mcses.push(ie.log_z_mcse);

        // Compare directly against raw-coordinate bridge sampling on the exact same draws.
        let raw_ie = run_cross_fit_bridge_integral_estimate(
            &target,
            &out.chains,
            OutputContract::IntegralEstimate,
            seed,
            8_192,
        )
        .expect("raw-coordinate bridge completes");
        raw_lzs.push(raw_ie.log_z_hat);
        raw_mcses.push(raw_ie.log_z_mcse);
    }

    assert_eq!(
        frozen_active_count,
        seeds.len(),
        "expected frozen-transport bridge on every {dim}D funnel run, got {frozen_active_count}/{}",
        seeds.len()
    );

    let frozen_rmse = rmse(&frozen_lzs);
    let raw_rmse = rmse(&raw_lzs);
    let frozen_mean = frozen_lzs.iter().sum::<f64>() / (frozen_lzs.len() as f64);
    let frozen_mcse_mean = frozen_mcses.iter().sum::<f64>() / (frozen_mcses.len() as f64);
    let raw_mcse_mean = raw_mcses.iter().sum::<f64>() / (raw_mcses.len() as f64);

    eprintln!(
        "[funnel {dim}D sigma_v={sigma_v}] raw_rmse={raw_rmse:.4} (mean_mcse={raw_mcse_mean:.4}) -> frozen_rmse={frozen_rmse:.4} (mean_mcse={frozen_mcse_mean:.4}, mean_lz={frozen_mean:+.4}, ratio={:.2}x)",
        raw_rmse / frozen_rmse.max(1e-12)
    );

    (raw_rmse, frozen_rmse, frozen_mean, frozen_mcse_mean)
}

#[test]
fn blackbox_10d_neal_funnel_frozen_transport_bridge_cuts_rmse_and_is_unbiased() {
    let seeds = [11_u64, 23, 37, 53, 71];
    let (raw_rmse, frozen_rmse, frozen_mean, _frozen_mcse) = run_funnel_comparison(10, 3.0, &seeds);

    assert!(
        frozen_mean.abs() < 0.08,
        "10D funnel frozen-transport bridge biased: mean_lz={frozen_mean:.4}"
    );
    assert!(
        frozen_rmse < 0.12,
        "10D funnel frozen-transport bridge RMSE too high: {frozen_rmse:.4}"
    );
    assert!(
        raw_rmse > 2.0 * frozen_rmse,
        "expected >=2x RMSE reduction on 10D funnel: raw={raw_rmse:.4}, frozen={frozen_rmse:.4}"
    );
}

#[test]
fn blackbox_16d_neal_funnel_frozen_transport_bridge_cuts_rmse_and_is_unbiased() {
    let seeds = [17_u64, 29, 41, 61, 83];
    let (raw_rmse, frozen_rmse, frozen_mean, _frozen_mcse) = run_funnel_comparison(16, 3.0, &seeds);

    assert!(
        frozen_mean.abs() < 0.10,
        "16D funnel frozen-transport bridge biased: mean_lz={frozen_mean:.4}"
    );
    assert!(
        frozen_rmse < 0.15,
        "16D funnel frozen-transport bridge RMSE too high: {frozen_rmse:.4}"
    );
    assert!(
        raw_rmse > 2.0 * frozen_rmse,
        "expected >=2x RMSE reduction on 16D funnel: raw={raw_rmse:.4}, frozen={frozen_rmse:.4}"
    );
}
