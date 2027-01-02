//! Multinomial No-U-Turn Sampler (NUTS) with dual-averaging step-size adaptation,
//! Welford/Fisher/low-rank/BDLR/dense mass-matrix adaptation, WALNUTS micro-stepping,
//! synchronized multi-chain pooled warmup, and `Philox-4x32-10` substreams.
//!
//! Native Rust core (SIMD + Rayon parallel by default; optional `default-features = false`
//! for `wasm32-unknown-unknown` with zero OS threads, I/O, or `std::time`).

mod integrator;
mod metric;
mod metric_fit;
mod pooled;
mod runner;
#[cfg(test)]
mod tests;
mod tree;
mod warmup;

pub use integrator::{
    WalnutsDeterministicVerdict, WalnutsProbeOutcome, check_omelyan_mn2_production_gate,
    walnuts_deterministic_step, walnuts_energy_guard_f64, walnuts_energy_guard_int,
    walnuts_energy_within_bound, walnuts_reverse_trial_rejects, walnuts_should_continue_finer,
    walnuts_step_probe,
};
#[allow(unused_imports)]
pub(crate) use integrator::{walnuts_cap_halvings, walnuts_dyadic_steps};
pub use metric::{
    DenseSpdFactor, LowRankDiagMetric, MAX_DENSE_SPD_DIM, PlateSharedBlockMetric, SpdBlock,
    metric_scale_ratio,
};
pub use pooled::{
    PooledChainState, PooledWarmupStats, adjust_step_size_after_metric_update,
    adjust_step_size_after_metric_update_until, apply_chain_rescue, build_pooled_warmup_windows,
    chain_local_fisher_scales, clamp_pooled_step_sizes_after_refresh,
    fit_fisher_diagonal_from_history, healthy_geometric_mean_eps, init_pooled_chain,
    init_pooled_chain_with_metric, pool_metric_across_chains, pooled_fisher_diag,
    pooled_fisher_diag_with_incumbent, pooled_warmup_bounds, rescue_plan_for_barrier,
    run_pooled_production, run_pooled_production_until, run_pooled_warmup_window,
    run_pooled_warmup_window_stats_until, run_pooled_warmup_window_until,
};
pub use runner::{
    NutsSegment, assemble_nuts_result, run_nuts_chain, run_nuts_chain_with_pretrained_metric,
    run_nuts_chain_with_pretrained_metric_until, run_nuts_local, run_nuts_local_with_config,
    run_nuts_parallel, run_nuts_plan_local, run_nuts_plan_parallel, run_nuts_segment_until,
};
#[allow(unused_imports)]
pub(crate) use runner::{
    run_nuts_chain_core, run_nuts_chain_with_hook, run_nuts_chain_with_progress_and_hook,
};
pub(crate) use warmup::PairedMetricAdapter;
pub use warmup::SlowWindowAction;
#[allow(unused_imports)]
pub(crate) use warmup::{robust_winsorize_bounds, robust_winsorize_bounds_with_leverage};

use numenomics_core::oracle::OracleError;
use numenomics_core::simd;
use serde::{Deserialize, Serialize};

/// Blanes–Casas–Sanz-Serna / Omelyan–Mryglod–Folk minimum-norm 2-stage coefficient.
pub(super) const LAMBDA_MN2: f64 = 0.193_183_327_503_783_6;

/// Returns `+0.0` for every finite IEEE-754 `f64` and `NaN` for `±inf` or `NaN`,
/// enabling branchless SIMD finiteness checks without integer-domain crossings.
#[inline]
#[allow(clippy::eq_op)]
pub(crate) fn finite_zero(x: f64) -> f64 {
    x - x
}

/// Branchless SIMD finiteness check over a slice.
#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    simd::all_finite(xs)
}

/// Squared Euclidean norm `sum_i v_i^2`.
#[inline]
pub(crate) fn norm_sq_slice(v: &[f64]) -> f64 {
    simd::norm_sq(v)
}

/// Diagonal or diagonal-plus-low-rank mass-matrix adaptation estimator used during NUTS warmup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricAdaptation {
    /// Classic Stan Welford position-variance estimator.
    #[default]
    WelfordPosition,
    /// Expanding-window geometric mean of position variance and inverse score variance
    /// (`nutpie` / Fisher adaptation), regularized in log-space.
    FisherGeometricMean,
    /// Expanding-window Fisher diagonal adaptation augmented with an `O(k d)` (`k <= 16`)
    /// low-rank whitened subspace metric ([`LowRankDiagMetric`]).
    LowRankFisher,
    /// Expanding-window Fisher diagonal adaptation augmented with disjoint Fisher-coherent
    /// small SPD blocks (`b <= 12`) plus up to `k <= 8` global low-rank whitened directions
    /// (`BdLr` metric inside [`LowRankDiagMetric`]).
    BlockDiagLowRankFisher,
}

/// Symplectic integrator splitting used per NUTS macro-step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymplecticIntegrator {
    /// Classic 1-stage velocity-Verlet / leapfrog splitting (1 gradient eval per macro-step).
    #[default]
    Leapfrog,
    /// 2-stage Blanes–Casas–Sanz-Serna / Omelyan–Mryglod–Folk minimum-norm symmetric
    /// splitting (`lambda = 0.1931833275037836`, 2 gradient evals per macro-step).
    OmelyanMn2,
}

fn default_walnuts_randomized() -> bool {
    true
}

fn default_walnuts_delta_h() -> f64 {
    0.5
}

fn default_walnuts_max_halvings() -> u8 {
    4
}

/// Configuration parameters for Multinomial NUTS.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)] // Preserve the independent serialized adaptation and WALNUTS switches.
pub struct NutsConfig {
    /// Target Metropolis acceptance statistic for dual averaging (default `0.8`).
    pub target_accept: f64,
    /// Maximum binary tree depth `D` (at most `2^D - 1` leapfrog steps; default `10`).
    pub max_tree_depth: usize,
    /// Energy error threshold above which a transition is flagged divergent (default `1000.0`).
    pub max_delta_h: f64,
    /// Optional fixed initial step size; if `None`, found via Hoffman–Gelman Algorithm 4.
    pub initial_step_size: Option<f64>,
    /// Whether to adapt a diagonal inverse mass matrix during warmup (default `true`).
    pub adapt_mass_matrix: bool,
    /// Diagonal metric adaptation estimator (default `WelfordPosition` for backward compatibility;
    /// Cascade uses `FisherGeometricMean`).
    #[serde(default)]
    pub metric_adaptation: MetricAdaptation,
    /// Enable WALNUTS within-orbit dyadic micro-stepping (default `false`).
    #[serde(default)]
    pub enable_walnuts_microstep: bool,
    /// Sample dyadic levels and correct their path probabilities. Set to false for
    /// the hard threshold and deterministic backward coarsening check.
    #[serde(default = "default_walnuts_randomized")]
    pub walnuts_randomized: bool,
    /// Local Hamiltonian energy-error tolerance for WALNUTS micro-stepping (default `0.5`).
    #[serde(default = "default_walnuts_delta_h")]
    pub walnuts_delta_h: f64,
    /// Maximum dyadic halvings `k_max` (`2^k` micro-steps) for WALNUTS (default `4`).
    #[serde(default = "default_walnuts_max_halvings")]
    pub walnuts_max_halvings: u8,
    /// Symplectic integrator splitting used per NUTS macro-step (default `Leapfrog`).
    #[serde(default)]
    pub integrator: SymplecticIntegrator,
    /// Keep WALNUTS micro-stepping active in production even when late warmup observed zero
    /// divergences (default `false`).
    ///
    /// With the default `false`, production auto-disables WALNUTS after a divergence-free late
    /// warmup window. That heuristic is unsafe on funnels: a chain that adapted in the wide
    /// mouth sees no divergences, switches WALNUTS off, and then enters the neck in production
    /// with a step size the neck cannot support. Set `true` to keep the micro-stepper on.
    #[serde(default)]
    pub walnuts_always_in_production: bool,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            target_accept: 0.8,
            max_tree_depth: 10,
            max_delta_h: 1000.0,
            initial_step_size: None,
            adapt_mass_matrix: true,
            metric_adaptation: MetricAdaptation::WelfordPosition,
            enable_walnuts_microstep: false,
            walnuts_randomized: default_walnuts_randomized(),
            walnuts_delta_h: default_walnuts_delta_h(),
            walnuts_max_halvings: default_walnuts_max_halvings(),
            integrator: SymplecticIntegrator::Leapfrog,
            walnuts_always_in_production: false,
        }
    }
}

impl NutsConfig {
    /// Configuration used for production draws after `n_warmup` warmup steps that observed
    /// `late_warmup_divergences` late-window divergences.
    ///
    /// WALNUTS stays enabled iff `enable_walnuts_microstep && (walnuts_always_in_production
    /// || late_warmup_divergences > 0 || n_warmup == 0)`. When WALNUTS micro-stepping is active
    /// (`enable_walnuts_microstep && walnuts_max_halvings > 0`), the micro-stepper executes
    /// 1-stage Leapfrog steps, so `integrator` reverts cleanly to [`SymplecticIntegrator::Leapfrog`]
    /// (and callers rescale step size by `0.5x` if warmup ran [`SymplecticIntegrator::OmelyanMn2`]).
    #[must_use]
    pub fn production_config(&self, n_warmup: usize, late_warmup_divergences: u64) -> Self {
        let keep_walnuts = self.enable_walnuts_microstep
            && (self.walnuts_always_in_production || late_warmup_divergences > 0 || n_warmup == 0);
        let integrator = if keep_walnuts && self.walnuts_max_halvings > 0 {
            SymplecticIntegrator::Leapfrog
        } else {
            self.integrator
        };
        Self {
            enable_walnuts_microstep: keep_walnuts,
            integrator,
            ..self.clone()
        }
    }
}

/// Output of a single NUTS chain execution.
///
/// Designed so `numenomics-engine` (Layer 3) can invoke [`run_nuts_chain`] concurrently
/// over a `PreparedParallelRun` and then assemble the final [`InferenceResult`] via
/// [`assemble_nuts_result`].
#[derive(Clone, Debug, PartialEq)]
pub struct NutsChainOutput {
    /// Post-warmup draws in row-major `[n_draws, dim]` order.
    pub draws: Vec<f64>,
    /// Hamiltonian energies `H(q, p)` recorded at each post-warmup draw (for E-BFMI).
    pub energies: Vec<f64>,
    /// Count of divergent transitions during post-warmup sampling.
    pub n_divergent: u64,
    /// Count of post-warmup transitions that hit `max_tree_depth` without U-turning.
    pub n_max_treedepth: u64,
    /// Post-warmup transitions stopped by deterministic backward coarsening.
    pub n_walnuts_reversibility_rejects: u64,
    /// Adapted step size used during production sampling.
    pub final_step_size: f64,
    /// Adapted diagonal inverse mass matrix `M^{-1}`.
    pub inv_mass_diag: Vec<f64>,
}

/// Validate [`NutsConfig`] invariants shared across single-chain and pooled-chain entry points.
pub(super) fn validate_nuts_config(config: &NutsConfig) -> Result<(), OracleError> {
    if config.max_tree_depth == 0 {
        return Err(OracleError::DomainError {
            message: "NutsConfig::max_tree_depth must be >= 1".to_owned(),
        });
    }
    if !config.target_accept.is_finite()
        || config.target_accept <= 0.0
        || config.target_accept >= 1.0
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::target_accept must lie in (0, 1), got {}",
                config.target_accept
            ),
        });
    }
    if !config.max_delta_h.is_finite() || config.max_delta_h <= 0.0 {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::max_delta_h must be finite and > 0, got {}",
                config.max_delta_h
            ),
        });
    }
    if config.enable_walnuts_microstep
        && (!config.walnuts_delta_h.is_finite() || config.walnuts_delta_h <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!(
                "NutsConfig::walnuts_delta_h must be finite and > 0, got {}",
                config.walnuts_delta_h
            ),
        });
    }
    if let Some(eps) = config.initial_step_size
        && (!eps.is_finite() || eps <= 0.0)
    {
        return Err(OracleError::DomainError {
            message: format!("NutsConfig::initial_step_size must be finite and > 0, got {eps}"),
        });
    }
    // `validate_nuts_config` checks static config-level invariants (positive `max_delta_h`,
    // `max_tree_depth >= 1`, unit stage weights); callers such as `adaptive_walnuts.rs` supply
    // the empirical warmup-only `smooth_target` verdict via `check_omelyan_mn2_production_gate`.
    if config.integrator == SymplecticIntegrator::OmelyanMn2 {
        let stage_weights_sum_unity =
            ((LAMBDA_MN2 + (1.0 - 2.0 * LAMBDA_MN2) + LAMBDA_MN2) - 1.0).abs() <= 1e-12;
        if !check_omelyan_mn2_production_gate(
            true,
            true,
            config.max_delta_h.is_finite() && config.max_delta_h > 0.0,
            config.max_tree_depth,
            stage_weights_sum_unity,
            true,
        ) {
            return Err(OracleError::DomainError {
                message: "NutsConfig failed OmelyanMn2 production gate".to_owned(),
            });
        }
    }
    Ok(())
}
