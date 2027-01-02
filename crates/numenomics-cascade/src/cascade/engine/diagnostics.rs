//! Diagnostics and output containers returned by the Cascade engine.

use serde::{Deserialize, Serialize};

use super::config::{CascadeKernel, OutputContract};
use super::integral_estimate::IntegralEstimateSummary;
use super::target_ess::TargetEssReceipt;

/// Run diagnostics serialized into `numenomics-worker`'s JSON sidecar (backward-compatible
/// field names with `apin`'s `numenomics_adapter.py`, plus Layer-2 observability).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CascadeDiagnostics {
    /// Engine version tag.
    pub cascade_version: String,
    /// Output contract enforced.
    pub output_contract: OutputContract,
    /// Target dimension.
    pub dim: usize,
    /// Production kernel selected.
    pub kernel: Option<CascadeKernel>,
    /// True if a [`ModelGraph`] was supplied and at least one Layer-2 pass activated.
    pub whitebox_active: bool,
    /// Origin PPL of the [`ModelGraph`], if supplied.
    pub whitebox_source_ppl: Option<String>,
    /// MIR lifting level (`L0`, `L1`, `L2`), if supplied.
    pub whitebox_lift_level: Option<String>,
    /// True if Pass 0 leading affine peeling activated.
    pub whitebox_affine_peeled: bool,
    /// Number of Pass 1 structural non-centering funnel edges active.
    pub whitebox_funnel_edges: usize,
    /// Number of funnel children whitened by Stage-1 smooth partial centering (`0` if inactive).
    #[serde(default)]
    pub whitebox_group_whitened: usize,
    /// True if Layer-2 tridiagonal sparse-Gaussian SV transport (`transport.sparse_gaussian`)
    /// activated.
    #[serde(default)]
    pub whitebox_sv_transport_active: bool,
    /// True if Layer-2 Lean-backed `guarded` semi-BYM2 spatial transport
    /// (`transport.guarded_bym2`) activated.
    #[serde(default)]
    pub whitebox_bym2_transport_active: bool,
    /// Pilot estimate of `sd(log sigma)` observed during `guarded` semi-BYM2 calibration
    /// (whether active or declined by the `> 0.25` fallback gate).
    #[serde(default)]
    pub whitebox_bym2_pilot_log_sigma_sd: Option<f64>,
    /// True if Layer-2 `ESS + ASIS` (`C3-A3`) passed the warmup-only sharpness gate and
    /// produced the production draws.
    #[serde(default)]
    pub ess_asis_active: bool,
    /// Warmup-only sharpness probe `mean_f_lik_evals` observed during `ESS + ASIS` warmup
    /// (populated whether `EssAsis` was frozen for production or declined by `> 7.5`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ess_asis_warmup_mean_f_lik_evals: Option<f64>,
    /// True if Lean-backed 1D collapsed-core exact `TV = 0` squeeze rejection activated.
    #[serde(default)]
    pub squeeze_rejection_active: bool,
    /// Number of disjoint bins used by 1D squeeze rejection (`0` when inactive).
    #[serde(default)]
    pub squeeze_bins: usize,
    /// Fast squeeze acceptance rate (`n_squeeze_accepts / n_trials`) when active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub squeeze_accept_rate: Option<f64>,
    /// Certified zero-slack lower bound `log Z_lb <= log Z_full` (populated when exact
    /// normalization provenance holds and 1D squeeze rejection certified the evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_lb: Option<f64>,
    /// Certified zero-slack upper bound `log Z_full <= log Z_ub` (populated when exact
    /// normalization provenance holds and 1D squeeze rejection certified the evidence).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub log_z_ub: Option<f64>,
    /// Number of coordinates eliminated by Pass 2 certified Schur collapse.
    pub whitebox_schur_eliminated: usize,
    /// Number of CPR HVP colors used by active Schur collapse (`0` if inactive).
    pub whitebox_schur_hvp_colors: usize,
    /// True if `log_sum_exp` / `log_mix` structure was detected from the IR.
    pub whitebox_has_log_sum_exp: bool,
    /// Number of hoistable linear predictors detected in the IR.
    pub whitebox_hoisted_linear_predictors: usize,
    /// True if the draws were sampled on the compiled density of the lifted model.
    #[serde(default)]
    pub compiled_density_active: bool,
    /// Evaluations of `total_evals` that called the caller's target.
    #[serde(default)]
    pub oracle_evals: u64,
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
    /// Number of child directions that the black-box [`SubspaceFunnel`] rescales.
    pub funnel_children: usize,
    /// Legacy field kept always-zero for JSON wire compatibility with `apin`.
    pub funnel_two_parent_children: usize,
    /// True if a black-box [`SubspaceFunnel`] is active.
    pub subspace_funnel_active: bool,
    /// True if a black-box [`cond_gaussian::CondGaussianTransport`] activated.
    #[serde(default)]
    pub cond_gaussian_active: bool,
    /// True if a black-box [`quadratic_shear::QuadraticShearTransport`] activated.
    #[serde(default)]
    pub quadratic_shear_active: bool,
    /// Number of children that a black-box [`child_funnels::ChildFunnels`] rescales, each by a
    /// scale of its own (`0` if inactive).
    #[serde(default)]
    pub child_funnels: usize,
    /// Number of warmup-only typical-set basin explorers run (0 when smooth/unimodal).
    pub n_basin_explorers: usize,
    /// Log of the number of signed permutations of the coordinates found to preserve the density.
    #[serde(default)]
    pub symmetry_ln_order: f64,
    /// Evaluations spent on finding them.
    #[serde(default)]
    pub symmetry_evals: u64,
    /// True if the draws were spread over the copies of the posterior that they imply.
    #[serde(default)]
    pub symmetry_spread: bool,
    /// Largest R-hat of functions that no symmetry changes. After the draws are spread, R-hat and
    /// ESS of a coordinate say little about whether the chains mixed.
    #[serde(default)]
    pub symmetry_rhat: f64,
    /// Whether dense Fisher SPD metric is active.
    pub metric_dense: bool,
    /// Active low-rank directions `k`.
    pub metric_rank: usize,
    /// Active disjoint SPD blocks.
    pub metric_num_blocks: usize,
    /// True if certified statistical Fisher shrinkage + generalized-eigenvalue spectral
    /// damping promoted the frozen metric (`Cascade.Metrics.FisherDamping`).
    #[serde(default)]
    pub fisher_damping_active: bool,
    /// Final Ledoit-Wolf shrinkage intensity `alpha in (0, 1]` applied to the empirical
    /// Fisher matrix (`0.0` when Fisher damping did not activate).
    #[serde(default)]
    pub fisher_shrinkage_alpha: f64,
    /// Number of extra capped warmup adaptation windows executed by the disagreement guard
    /// (`0` when chains agreed cleanly after base warmup).
    #[serde(default)]
    pub warmup_extra_windows: usize,
    /// Final cross-chain worst split-`R̂` observed at metric freeze (`None` when unavailable;
    /// `Some(f64::INFINITY)` if a chain had non-finite diagnostics).
    #[serde(default)]
    pub warmup_freeze_rhat: Option<f64>,
    /// Final cross-chain scale ratio observed at metric freeze (`None` when unavailable;
    /// `Some(f64::INFINITY)` if a chain had non-finite diagnostics).
    #[serde(default)]
    pub warmup_freeze_scale_ratio: Option<f64>,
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
    /// Production transitions that hit `max_tree_depth` without U-turning.
    #[serde(default)]
    pub n_max_treedepth: u64,
    /// Production WALNUTS reversibility rejects.
    pub n_walnuts_reversibility_rejects: u64,
    /// Evaluations spent in Phase 0: the scout and the search for symmetries.
    pub scout_evals: u64,
    /// Evaluations spent in warmup (scout + kernel warmup).
    pub warmup_evals: u64,
    /// Actual warmup / adaptation transitions executed per chain (`0` for direct non-MCMC /
    /// frozen-IMH / constant-Hessian routes that run no warmup chain steps).
    #[serde(default)]
    pub warmup_draws_per_chain: usize,
    /// Evaluations spent in kernel warmup only.
    pub kernel_warmup_evals: u64,
    /// Evaluations spent in production sampling.
    pub sampling_evals: u64,
    /// Total target evaluations (gradient-equivalent units; `1 HVP = 2`).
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
    /// Requested draws per chain.
    pub requested_draws_per_chain: usize,
    /// Optional `v0.11.0` `target_ess` adaptive-horizon soundness & convergence receipt
    /// (populated when `CascadeConfig::target_ess` was enabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_ess_receipt: Option<TargetEssReceipt>,
    /// Free-form diagnostic notes.
    pub notes: Vec<String>,
}

/// Output of [`run_cascade`] and [`run_cascade_with_model`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeOutput {
    /// Draws `[C][N][D]` in original target coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (`None` for exact MCMC under `IndependentBatch`).
    pub log_weights: Option<Vec<f64>>,
    /// Frozen two-round RQMC + antithetic integral summary (populated ONLY under
    /// [`OutputContract::IntegralEstimate`], strictly `None` under `IndependentBatch`).
    pub integral_estimate: Option<IntegralEstimateSummary>,
    /// Honest abstention flag.
    pub abstained: bool,
    /// Reason for abstention if `abstained == true`.
    pub abstain_reason: Option<String>,
    /// Detailed run diagnostics.
    pub diagnostics: CascadeDiagnostics,
}

impl CascadeOutput {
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
