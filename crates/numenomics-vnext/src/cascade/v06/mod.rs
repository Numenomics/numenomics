//! **Cascade v0.6** — Layer-1 Black-Box SOTA (`Adaptive-WALNUTS` + `MultiParentFunnel` +
//! parallel ELBO scout) with [`OutputContract`] scaffold ready for Layer-2 white-box IR (M3).
//!
//! Keeps [`crate::cascade`] (`v05`) 100% untouched.
//!
//! ### Routing (strictly black-box in M2)
//! 1. **Phase-0 parallel scout** ([`scout::run_parallel_scout`]): runs `8–16` fast parallel
//!    L-BFGS scouts, computes scale-invariant entropy-adjusted Laplace ELBOs, prunes spurious
//!    dead local traps (`> 15` nats below the dominant basin via `v06_basin_elbo_dominates`),
//!    and checks for constant Hessian (exact Gaussian).
//! 2. **Exact Gaussian fast path** (`constant_hessian && !multimodal`): delegates cleanly to
//!    v0.5's exact Newton–Cholesky / `ROW-MHMC` engine (zero regression on `ill_cond_gaussian_100d`).
//! 3. **Genuine multimodal path** (`multimodal && d <= 96`): delegates cleanly to v0.5's
//!    `MultiChartResidualBridge` with DEO tempering (zero regression on `student_t_mix_10d`).
//! 4. **Layer-1 Adaptive-WALNUTS** (all other targets): continuous expanding-window Fisher +
//!    Dense/BdLr metric adaptation (no `d > 64` diagonal cliff), warmup-only entropy-adjusted
//!    ELBO dead-trap chain rescue, black-box multi-parent bounded-log-scale triangular funnel
//!    non-centering, and formally bounded WALNUTS (`k_max <= 5`) with zero-alloc hot paths.

pub mod adaptive_walnuts;
pub mod funnel;
pub mod scout;
pub mod subspace_funnel;

use serde::{Deserialize, Serialize};

use crate::cascade::plan::{
    BudgetedTarget, CascadeKernel, CascadeRunConfig, EvalBudget, Stopwatch, run_cascade,
};
use crate::cascade::v06::adaptive_walnuts::run_adaptive_walnuts;
use crate::cascade::v06::scout::{ScoutConfig, run_parallel_scout};
use crate::target::Target;

pub use funnel::{FunnelNode, FunnelPulledTarget, FunnelTargetEvaluator, MultiParentFunnel};
pub use scout::{
    DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin, ScoutConfig as V06ScoutConfig, ScoutReport,
};
pub use subspace_funnel::{SubspaceFunnel, SubspaceFunnelEvaluator};

/// Caller-facing statistical output contract (Astra soundness guardrail, M3 Layer-2 scaffold).
///
/// - [`OutputContract::IndependentBatch`] (default): exact MCMC / independent batch draws.
///   Never mixes antithetic pairs or scrambled-QMC columns into an independent batch.
/// - [`OutputContract::IntegralEstimate`]: unlocks Owen-scrambled RQMC + antithetic variance
///   reduction for expectations and log-evidence estimates (activated in M3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputContract {
    /// Fresh MCMC / i.i.d. batch draws (default; strictly forbids antithetic/RQMC mixing).
    #[default]
    IndependentBatch,
    /// Expectation / log-evidence integral estimate contract (M3 Layer-2 scaffold).
    IntegralEstimate,
}

/// Active production kernel chosen by Cascade v0.6.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V06Kernel {
    /// Layer-1 continuous expanding-window Adaptive-WALNUTS (Dense Fisher SPD / BdLr + Funnel).
    AdaptiveWalnuts,
    /// Exact Gaussian `ROW-MHMC` / Newton–Cholesky fast path (delegated to v0.5).
    RowMhmc,
    /// Multi-chart residual bridge with DEO tempering for genuine equal-mass multimodality.
    MultiChartBridge,
}

/// Inputs of [`run_cascade_v06`].
#[derive(Clone, Debug, PartialEq)]
pub struct V06RunConfig {
    /// Hard cap on target evaluations (`0` = uncapped default schedule).
    pub max_evals: usize,
    /// Optional wall-clock budget in seconds.
    pub max_seconds: Option<f64>,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Requested draws per chain `N`.
    pub draws_per_chain: usize,
    /// Share of finite budgets allocated to warmup (clamped to `[0.10, 0.50]`).
    pub warmup_frac: f64,
    /// Root RNG seed.
    pub seed: u64,
    /// Run chains and scouts on Rayon workers (bit-identical to serial order).
    pub parallel_chains: bool,
    /// Output contract (`IndependentBatch` default).
    pub output_contract: OutputContract,
    /// Enable black-box multi-parent funnel non-centering during warmup.
    pub enable_funnel: bool,
    /// Enable regularized dense Fisher SPD metric for `d <= max_dense_dim` when `n >= 8 * d`.
    pub allow_dense_metric: bool,
    /// Maximum dimension for regularized dense Fisher SPD metric (`0` forces `BdLr`).
    pub max_dense_dim: usize,
    /// Symplectic integrator (`Leapfrog` or `OmelyanMn2`).
    pub use_omelyan_mn2: bool,
    /// Force a specific kernel instead of black-box routing.
    pub force_kernel: Option<V06Kernel>,
}

impl Default for V06RunConfig {
    fn default() -> Self {
        Self {
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 1000,
            warmup_frac: 0.30,
            seed: 0,
            parallel_chains: true,
            output_contract: OutputContract::IndependentBatch,
            enable_funnel: false,
            allow_dense_metric: true,
            max_dense_dim: 100,
            use_omelyan_mn2: false,
            force_kernel: None,
        }
    }
}

/// Run diagnostics serialized into `numenomics-worker`'s JSON sidecar (backward-compatible
/// field names with `apin`'s `numenomics_adapter.py`, plus rich v0.6 observability).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V06Diagnostics {
    /// Engine version tag.
    pub cascade_version: String,
    /// Output contract enforced.
    pub output_contract: OutputContract,
    /// Target dimension.
    pub dim: usize,
    /// Production kernel selected.
    pub kernel: Option<V06Kernel>,
    /// Distinct raw clusters found by Phase-0 scout.
    pub n_basins: usize,
    /// Surviving basins after dead-trap ELBO pruning.
    pub n_basins_effective: usize,
    /// Dead local traps pruned during Phase-0 scout.
    pub n_pruned_traps: usize,
    /// Warmup-only chain rescues performed.
    pub n_warmup_rescues: usize,
    /// Constant-Hessian fast path triggered.
    pub constant_hessian: bool,
    /// Black-box funnel transformed child count (axis-aligned or rotation-equivariant subspace rank).
    pub funnel_children: usize,
    /// Funnel children with 2 active scale parents (axis-aligned mode).
    pub funnel_two_parent_children: usize,
    /// True if rotation-equivariant subspace funnel is active.
    pub subspace_funnel_active: bool,
    /// Number of warmup-only typical-set basin explorers run (0 when smooth/unimodal).
    pub n_basin_explorers: usize,
    /// Whether dense Fisher SPD metric is active.
    pub metric_dense: bool,
    /// Active low-rank directions `k`.
    pub metric_rank: usize,
    /// Active disjoint SPD blocks.
    pub metric_num_blocks: usize,
    /// Whether WALNUTS micro-stepping is enabled in production.
    pub walnuts_active: bool,
    /// Bounded WALNUTS halving cap `k_max` (`<= 5`).
    pub walnuts_max_halvings: usize,
    /// Mean frozen production step size.
    pub step_size: f64,
    /// Production thinning stride (`1` when uncapped).
    pub thin: usize,
    /// Production divergences.
    pub n_divergent: u64,
    /// Production WALNUTS reversibility rejects.
    pub n_walnuts_reversibility_rejects: u64,
    /// Evaluations spent in Phase-0 scout.
    pub scout_evals: u64,
    /// Evaluations spent in warmup (scout + kernel warmup).
    pub warmup_evals: u64,
    /// Evaluations spent in kernel warmup only.
    pub kernel_warmup_evals: u64,
    /// Evaluations spent in production sampling.
    pub sampling_evals: u64,
    /// Total target evaluations.
    pub total_evals: u64,
    /// Configured evaluation cap (`0` = uncapped).
    pub max_evals: u64,
    /// Warmup wall-clock seconds.
    pub warmup_seconds: f64,
    /// Kernel-warmup wall-clock seconds.
    pub kernel_warmup_seconds: f64,
    /// Sampling wall-clock seconds.
    pub sampling_seconds: f64,
    /// Total wall-clock seconds.
    pub total_seconds: f64,
    /// Chains returned.
    pub n_chains: usize,
    /// Draws per chain returned.
    pub draws_per_chain: usize,
    /// Draws per chain requested.
    pub requested_draws_per_chain: usize,
    /// Free-form diagnostic notes.
    pub notes: Vec<String>,
}

/// Output of [`run_cascade_v06`].
#[derive(Clone, Debug, PartialEq)]
pub struct V06RunOutput {
    /// Draws `[C][N][D]` in original target coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (`None` for exact MCMC under `IndependentBatch`).
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Reason for abstention if `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Detailed run diagnostics.
    pub diagnostics: V06Diagnostics,
}

impl V06RunOutput {
    /// Chains `C`.
    #[must_use]
    pub fn n_chains(&self) -> usize {
        self.chains.len()
    }

    /// Draws per chain `N`.
    #[must_use]
    pub fn draws_per_chain(&self) -> usize {
        self.chains.first().map_or(0, Vec::len)
    }

    /// Chain-major flat draws (`C * N * D`).
    #[must_use]
    pub fn flat_draws(&self) -> Vec<f64> {
        self.chains.iter().flatten().flatten().copied().collect()
    }
}

/// Run Cascade v0.6 Layer-1 Black-Box inference on `target`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_cascade_v06<T: Target + Sync>(target: &T, cfg: &V06RunConfig) -> V06RunOutput {
    let clock = Stopwatch::start();
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let warmup_frac = cfg.warmup_frac.clamp(0.10, 0.50);

    let mut diag = V06Diagnostics {
        cascade_version: "0.6.0-m2".to_owned(),
        output_contract: cfg.output_contract,
        dim: d,
        max_evals: cfg.max_evals as u64,
        requested_draws_per_chain: n,
        ..V06Diagnostics::default()
    };

    if d == 0 {
        return V06RunOutput {
            chains: Vec::new(),
            log_weights: None,
            abstained: true,
            abstain_reason: Some("zero-dimensional target".to_owned()),
            diagnostics: diag,
        };
    }

    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let budget = EvalBudget::new(cap);
    let deadline = clock.deadline(cfg.max_seconds);
    let warm_deadline = clock.deadline(cfg.max_seconds.map(|s| s * warmup_frac));
    let warm_stop = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        ((cfg.max_evals as f64) * warmup_frac).round().max(64.0) as u64
    };

    // Phase 0: Fast parallel multi-start basin scout + entropy-adjusted ELBO dead-trap pruning.
    let scout_budget_cap = if cfg.max_evals == 0 {
        0
    } else {
        warm_stop as usize
    };
    let scout_cfg = ScoutConfig::for_dim(d, scout_budget_cap, cfg.seed, cfg.parallel_chains);
    let scout_guard = BudgetedTarget::new(target, &budget, warm_stop, u64::MAX, warm_deadline);
    let scout = run_parallel_scout(&scout_guard, scout_cfg);

    diag.scout_evals = budget.used();
    diag.n_basins = scout.n_raw_clusters;
    diag.n_basins_effective = scout.basins.len();
    diag.n_pruned_traps = scout.n_pruned_traps;
    diag.constant_hessian = scout.constant_hessian;
    if scout.n_pruned_traps > 0 {
        diag.notes.push(format!(
            "Phase-0 scout pruned {} dead local trap(s) (> {:.1} nats below dominant ELBO)",
            scout.n_pruned_traps, DEAD_TRAP_ELBO_GAP_NATS
        ));
    }

    // Route selection (respecting optional `force_kernel`).
    // Note: when L-BFGS found a rough landscape with many clusters and dead traps
    // (`n_raw_clusters >= 3 && n_pruned_traps > 0`), do NOT trust L-BFGS Laplace ELBOs to bypass
    // Adaptive-WALNUTS's warmup-only typical-set + tempered multi-explorer basin discovery.
    let clean_equal_mass_multimodal =
        scout.multimodal && d <= 96 && !(scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0);
    let selected = match cfg.force_kernel {
        Some(k) => k,
        None if scout.constant_hessian && !scout.multimodal && d <= 256 => V06Kernel::RowMhmc,
        None if clean_equal_mass_multimodal => V06Kernel::MultiChartBridge,
        None => V06Kernel::AdaptiveWalnuts,
    };

    // Delegate exact Gaussian (`RowMhmc`) or genuine equal-mass multimodal (`MultiChartBridge`)
    // cleanly to v0.5's machine-checked kernels on the remaining budget (zero regression!).
    if matches!(selected, V06Kernel::RowMhmc | V06Kernel::MultiChartBridge) {
        let rem_evals = if cfg.max_evals == 0 {
            0
        } else {
            budget.remaining() as usize
        };
        let rem_secs = deadline.map(|dl| dl.remaining().max(0.05));
        let v05_cfg = CascadeRunConfig {
            max_evals: rem_evals,
            max_seconds: rem_secs,
            n_chains: c,
            draws_per_chain: n,
            warmup_frac,
            seed: cfg.seed,
            require_coupled_burnin: false,
            parallel_chains: cfg.parallel_chains,
            enable_cgtt: true,
            force_kernel: Some(match selected {
                V06Kernel::RowMhmc => CascadeKernel::RowMhmc,
                V06Kernel::MultiChartBridge => CascadeKernel::MultiChartBridge,
                V06Kernel::AdaptiveWalnuts => unreachable!(),
            }),
        };
        let out = run_cascade(target, &v05_cfg);
        diag.kernel = Some(selected);
        diag.step_size = out.diagnostics.step_size;
        diag.thin = out.diagnostics.thin;
        diag.n_divergent = out.diagnostics.n_divergent;
        diag.warmup_evals = diag.scout_evals + out.diagnostics.warmup_evals;
        diag.kernel_warmup_evals = out.diagnostics.kernel_warmup_evals;
        diag.sampling_evals = out.diagnostics.sampling_evals;
        diag.total_evals = diag.scout_evals + out.diagnostics.total_evals;
        diag.total_seconds = clock.elapsed();
        diag.warmup_seconds = out.diagnostics.warmup_seconds;
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        diag.n_chains = out.diagnostics.n_chains;
        diag.draws_per_chain = out.diagnostics.draws_per_chain;
        diag.notes.extend(out.diagnostics.notes);
        return V06RunOutput {
            chains: out.chains,
            log_weights: out.log_weights,
            abstained: out.abstained,
            abstain_reason: out.abstain_reason,
            diagnostics: diag,
        };
    }

    // Layer-1 Black-Box Adaptive-WALNUTS.
    let aw = run_adaptive_walnuts(
        target,
        cfg,
        &scout.basins,
        &budget,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        diag,
    );
    let abstained = aw.abstain_reason.is_some() || aw.chains.is_empty();
    V06RunOutput {
        chains: aw.chains,
        log_weights: None,
        abstained,
        abstain_reason: aw.abstain_reason,
        diagnostics: aw.diagnostics,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::oracle::NormalizationProvenance;

    struct CorrelatedGaussian {
        dim: usize,
    }

    impl Target for CorrelatedGaussian {
        fn dim(&self) -> usize {
            self.dim
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let mut lp = 0.0;
            for j in 0..self.dim {
                let s = if j == 0 { 0.25 } else { 1.0 + 0.2 * (j as f64) };
                let inv_v = 1.0 / (s * s);
                lp -= 0.5 * x[j] * x[j] * inv_v;
                grad[j] = -x[j] * inv_v;
            }
            lp
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    struct SymmetricBimodal {
        dim: usize,
        shift: f64,
    }

    impl Target for SymmetricBimodal {
        fn dim(&self) -> usize {
            self.dim
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let d0_p = x[0] - self.shift;
            let d0_m = x[0] + self.shift;
            let mut rest = 0.0;
            for j in 1..self.dim {
                rest -= 0.5 * x[j] * x[j];
                grad[j] = -x[j];
            }
            let lp_p = -0.5 * d0_p * d0_p;
            let lp_m = -0.5 * d0_m * d0_m;
            let m = lp_p.max(lp_m);
            let wp = (lp_p - m).exp();
            let wm = (lp_m - m).exp();
            let denom = wp + wm;
            grad[0] = (-d0_p * wp - d0_m * wm) / denom;
            m + denom.ln() + rest
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    struct RosenbrockBanana;

    impl Target for RosenbrockBanana {
        fn dim(&self) -> usize {
            4
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = [0.0; 4];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let a = x[0];
            let b = x[1] - 0.5 * (a * a - 1.0);
            let lp = -0.5 * a * a - 2.0 * b * b - 0.5 * x[2] * x[2] - 0.5 * x[3] * x[3];
            grad[0] = -a + 4.0 * b * a;
            grad[1] = -4.0 * b;
            grad[2] = -x[2];
            grad[3] = -x[3];
            lp
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    #[test]
    fn v06_routes_gaussian_to_row_mhmc_cleanly() {
        let target = CorrelatedGaussian { dim: 6 };
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 42,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::RowMhmc));
        assert!(out.diagnostics.constant_hessian);
        assert_eq!(out.n_chains(), 2);
        assert_eq!(out.draws_per_chain(), 80);
        assert!(out.log_weights.is_none());
    }

    #[test]
    fn v06_routes_symmetric_bimodal_to_multichart_bridge() {
        let target = SymmetricBimodal { dim: 4, shift: 5.0 };
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 7,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::MultiChartBridge));
        assert!(out.diagnostics.n_basins_effective >= 2);
        assert_eq!(out.n_chains(), 2);
        assert!(out.draws_per_chain() >= 2);
    }

    #[test]
    fn v06_runs_adaptive_walnuts_on_curved_banana_with_zero_divergences() {
        let target = RosenbrockBanana;
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 120,
            seed: 19,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::AdaptiveWalnuts));
        assert_eq!(
            out.diagnostics.output_contract,
            OutputContract::IndependentBatch
        );
        assert!(out.log_weights.is_none());
        assert_eq!(out.diagnostics.n_divergent, 0);
        assert_eq!(out.n_chains(), 2);
        assert_eq!(out.draws_per_chain(), 120);
        assert!(out.flat_draws().iter().all(|v| v.is_finite()));
    }
}
