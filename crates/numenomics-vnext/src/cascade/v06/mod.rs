//! **Cascade v0.6** — Two-Layer SOTA Engine (`Layer-1 Black-Box Adaptive-WALNUTS` +
//! `Layer-2 Always-On White-Box Connector` + explicit [`OutputContract`] soundness split).
//!
//! Keeps [`crate::cascade::plan`] (`v05`) addressable for side-by-side comparison.
//!
//! ### Routing
//! - **Layer 2 (optional [`numenomics_ir::ModelGraph`] handle):**
//!   - **Pass 0 — Affine peeling:** peels leading invertible `u = A * z + b` maps before
//!     sampling so dense coordinate salts never obscure structural sparsity.
//!   - **Pass 1 — Structural hierarchical non-centering / funnel bijection:** compiles
//!     acyclic smooth `LocalTape` scale-location maps (single-parent hierarchies, Regularized
//!     Horseshoe, chained bivariate Cholesky LKJ) into a zero-alloc exact global diffeomorphism.
//!   - **Pass 2 — Certified conditional-Gaussian Schur collapse (Astra §2.1):** eliminates
//!     structurally certified log-quadratic blocks over metered HVPs (`1 HVP = 2` grad-equivs)
//!     verified by `numenomics-kernels::v06_checkers`, lifting core draws back via exact
//!     conditional Gaussian draws.
//!   - **Pass 3 — Normalized `F_β = LSE(β a)/β` intra-`logsumexp` scouting:** detects
//!     `log_sum_exp` / `log_mix` structures from the IR and logs scouting provenance.
//!   - Falls back 100% seamlessly to Layer-1 black-box whenever `model_graph` is `None`.
//! - **Layer 1 (Black-Box SOTA):**
//!   1. Phase-0 parallel multi-start scout + entropy-adjusted Laplace ELBO dead-trap pruning.
//!   2. Exact Gaussian fast path (`RowMhmc`), genuine equal-mass multimodal path
//!      (`MultiChartBridge`), or continuous expanding-window `Adaptive-WALNUTS`.
//! - **Explicit [`OutputContract`]:**
//!   - [`OutputContract::IndependentBatch`] (default): fresh MCMC / exact conditional draws;
//!     strictly forbids antithetic or RQMC mixing (`v06_output_contract_allows_rqmc(0) == 0`).
//!   - [`OutputContract::IntegralEstimate`]: frozen two-round digital-shift RQMC + antithetic
//!     estimation with replicate MCSE (`v06_output_contract_allows_rqmc(1) == 1`).

pub mod adaptive_walnuts;
pub mod funnel;
pub mod integral_estimate;
pub mod schur;
pub mod scout;
pub mod subspace_funnel;
pub mod whitebox;

use numenomics_core::rng::PhaseDomain;
use numenomics_ir::{CertifiedSchurBlock, ModelGraph};
use numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc;
use serde::{Deserialize, Serialize};

use crate::cascade::plan::{
    BudgetedTarget, CascadeKernel, CascadeRunConfig, EvalBudget, Stopwatch, run_cascade,
};
use crate::cascade::v06::adaptive_walnuts::run_adaptive_walnuts_with_counter;
use crate::cascade::v06::integral_estimate::{
    IntegralEstimateSummary, output_contract_tag, run_integral_estimate,
    run_integral_estimate_mapped,
};
use crate::cascade::v06::schur::{SchurCollapseSpec, SchurCollapsedTarget};
use crate::cascade::v06::scout::{ScoutConfig, run_parallel_scout};
use crate::cascade::v06::whitebox::StructuralPulledTarget;
use crate::error::VNextError;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target};

pub use funnel::{FunnelNode, FunnelPulledTarget, FunnelTargetEvaluator, MultiParentFunnel};
pub use integral_estimate::{
    FactorizedLeafLift, IntegralEstimateSummary as V06IntegralEstimateSummary, LeafBlockCandidates,
    eval_factorized_leaf_lift,
};
pub use schur::{
    SchurCollapseSpec as V06SchurCollapseSpec, SchurCollapsedTarget as V06SchurTarget,
};
pub use scout::{
    DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin, ScoutConfig as V06ScoutConfig, ScoutReport,
};
pub use subspace_funnel::{SubspaceFunnel, SubspaceFunnelEvaluator};
pub use whitebox::StructuralPulledTarget as V06StructuralPulledTarget;

/// Caller-facing statistical output contract (Astra soundness guardrail).
///
/// - [`OutputContract::IndependentBatch`] (default): exact MCMC / independent batch draws.
///   Never mixes antithetic pairs or scrambled-QMC columns into an independent batch.
/// - [`OutputContract::IntegralEstimate`]: unlocks frozen two-round Owen/digital-shift RQMC +
///   antithetic variance reduction for expectations and log-evidence with replicate MCSE.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutputContract {
    /// Fresh MCMC / i.i.d. batch draws (default; strictly forbids antithetic/RQMC mixing).
    #[default]
    IndependentBatch,
    /// Expectation / log-evidence integral estimate contract (digital-shift RQMC + antithetics).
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

/// Inputs of [`run_cascade_v06`] and [`run_cascade_v06_with_model`].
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
    /// Force a specific kernel instead of automatic routing.
    pub force_kernel: Option<V06Kernel>,
    /// Enable Layer-2 Pass 0 leading affine peeling when `ModelGraph` supplies one.
    pub enable_whitebox_peel: bool,
    /// Enable Layer-2 Pass 1 structural hierarchical non-centering when `ModelGraph` supplies edges.
    pub enable_whitebox_funnel: bool,
    /// Enable Layer-2 Pass 2 certified conditional-Gaussian Schur collapse over metered HVPs.
    pub enable_whitebox_schur: bool,
    /// Maximum CPR HVP colors admitted for metered BridgeStan Schur collapse (`1` = diagonal only).
    pub max_schur_hvp_colors: usize,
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
            enable_whitebox_peel: true,
            enable_whitebox_funnel: true,
            enable_whitebox_schur: true,
            max_schur_hvp_colors: 1,
        }
    }
}

/// Run diagnostics serialized into `numenomics-worker`'s JSON sidecar (backward-compatible
/// field names with `apin`'s `numenomics_adapter.py`, plus rich v0.6 Layer-2 observability).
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
    /// Number of coordinates eliminated by Pass 2 certified Schur collapse.
    pub whitebox_schur_eliminated: usize,
    /// Number of CPR HVP colors used by active Schur collapse (`0` if inactive).
    pub whitebox_schur_hvp_colors: usize,
    /// True if `log_sum_exp` / `log_mix` structure was detected from the IR.
    pub whitebox_has_log_sum_exp: bool,
    /// Number of hoistable linear predictors detected in the IR.
    pub whitebox_hoisted_linear_predictors: usize,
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
    /// Draws per chain requested.
    pub requested_draws_per_chain: usize,
    /// Free-form diagnostic notes.
    pub notes: Vec<String>,
}

/// Output of [`run_cascade_v06`] and [`run_cascade_v06_with_model`].
#[derive(Clone, Debug, PartialEq)]
pub struct V06RunOutput {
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

/// Select the highest-value certified Schur block within `max_colors` (must leave at least
/// 1 core coordinate, eliminate at least 4 coordinates, and eliminate at least half the model
/// dimension so the 2-grad-per-step Schur marginal strictly beats 1-grad non-centering).
fn select_schur_block(mg: &ModelGraph, max_colors: usize) -> Option<&CertifiedSchurBlock> {
    if max_colors == 0 {
        return None;
    }
    mg.schur_blocks
        .iter()
        .filter(|b| {
            b.n_colors >= 1
                && b.n_colors <= max_colors
                && b.elim_coords.len() >= 4
                && b.elim_coords.len() * 2 >= mg.dim
                && !b.core_coords.is_empty()
                && b.prec_parent_core_indices.len() <= 4
        })
        .max_by_key(|b| b.elim_coords.len())
}

/// Core Layer-1 execution on an already-prepared (possibly peeled / non-centered / Schur-collapsed)
/// target `work_target`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_v06_core<T: Target + Sync>(
    work_target: &T,
    cfg: &V06RunConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    mut diag: V06Diagnostics,
) -> (
    Vec<Vec<Vec<f64>>>,
    Option<Vec<f64>>,
    Option<String>,
    V06Diagnostics,
) {
    let d = work_target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let warmup_frac = cfg.warmup_frac.clamp(0.10, 0.50);

    let deadline = clock.deadline(cfg.max_seconds);
    let warm_deadline = clock.deadline(cfg.max_seconds.map(|s| s * warmup_frac));
    let budget_cap = budget.cap();
    let warm_stop = if budget_cap == u64::MAX {
        u64::MAX
    } else {
        ((budget_cap as f64) * warmup_frac)
            .round()
            .max(1.0)
            .min(budget_cap as f64) as u64
    };

    // Phase 0: Fast parallel multi-start basin scout + entropy-adjusted ELBO dead-trap pruning.
    let scout_budget_cap = if budget_cap == u64::MAX {
        0
    } else {
        warm_stop as usize
    };
    let scout_cfg = ScoutConfig::for_dim(d, scout_budget_cap, cfg.seed, cfg.parallel_chains);
    let scout_guard = BudgetedTarget::new(work_target, budget, warm_stop, u64::MAX, warm_deadline);
    let scout = run_parallel_scout(&scout_guard, scout_cfg);

    diag.scout_evals = budget.used();
    diag.n_basins = scout.n_raw_clusters;
    diag.n_basins_effective = scout.basins.len();
    diag.n_pruned_traps = scout.n_pruned_traps;
    diag.constant_hessian = scout.constant_hessian;
    if scout.n_pruned_traps > 0 {
        let scout_thresh = DEAD_TRAP_ELBO_GAP_NATS.max(0.35 * (d as f64));
        diag.notes.push(format!(
            "Phase-0 scout pruned {} dead local trap(s) (> {:.1} nats below dominant ELBO)",
            scout.n_pruned_traps, scout_thresh
        ));
    }

    // Route selection (respecting optional `force_kernel`).
    let clean_equal_mass_multimodal =
        scout.multimodal && d <= 96 && !(scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0);
    let selected = match cfg.force_kernel {
        Some(k) => k,
        None if scout.constant_hessian && !scout.multimodal && d <= 256 => V06Kernel::RowMhmc,
        None if clean_equal_mass_multimodal => V06Kernel::MultiChartBridge,
        None => V06Kernel::AdaptiveWalnuts,
    };

    if matches!(selected, V06Kernel::RowMhmc | V06Kernel::MultiChartBridge) {
        let rem_evals = if budget_cap == u64::MAX {
            0
        } else {
            let rem = budget.remaining();
            if rem == 0 {
                // Helium #1 P1-3: NEVER forward `0` to v0.5 when capped (v0.5 treats `0` as uncapped!).
                diag.kernel = Some(selected);
                diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_seconds = clock.elapsed();
                return (
                    Vec::new(),
                    None,
                    Some("evaluation budget exhausted during Phase-0 scout".to_owned()),
                    diag,
                );
            }
            rem as usize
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
        let out = run_cascade(work_target, &v05_cfg);
        diag.kernel = Some(selected);
        diag.step_size = out.diagnostics.step_size;
        diag.thin = out.diagnostics.thin;
        diag.n_divergent = out.diagnostics.n_divergent;
        diag.warmup_evals = inner_counter.map_or_else(
            || diag.scout_evals + out.diagnostics.warmup_evals,
            |ic| {
                let total = ic.total();
                let frac = if out.diagnostics.total_evals > 0 {
                    (out.diagnostics.warmup_evals as f64) / (out.diagnostics.total_evals as f64)
                } else {
                    warmup_frac
                };
                ((total as f64) * frac).round().min(total as f64) as u64
            },
        );
        diag.kernel_warmup_evals = out.diagnostics.kernel_warmup_evals;
        diag.sampling_evals = out.diagnostics.sampling_evals;
        diag.total_evals = inner_counter.map_or_else(
            || diag.scout_evals + out.diagnostics.total_evals,
            EvalCounter::total,
        );
        diag.total_seconds = clock.elapsed();
        diag.warmup_seconds = out.diagnostics.warmup_seconds;
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        diag.n_chains = out.diagnostics.n_chains;
        diag.draws_per_chain = out.diagnostics.draws_per_chain;
        diag.notes.extend(out.diagnostics.notes);
        return (out.chains, out.log_weights, out.abstain_reason, diag);
    }

    let aw = run_adaptive_walnuts_with_counter(
        work_target,
        cfg,
        &scout.basins,
        budget,
        inner_counter,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        diag,
    );
    (aw.chains, None, aw.abstain_reason, aw.diagnostics)
}

/// Run Cascade v0.6 Layer-1 Black-Box inference on `target` (equivalent to
/// [`run_cascade_v06_with_model`] with `model_graph = None`).
pub fn run_cascade_v06<T: Target + Sync>(target: &T, cfg: &V06RunConfig) -> V06RunOutput {
    run_cascade_v06_with_model(target, None, cfg)
}

/// Run Cascade v0.6 Two-Layer inference on `target` with an optional PPL-agnostic
/// [`ModelGraph`] handle.
///
/// Whenever `model_graph` is `Some`, strictly certified Layer-2 structural passes activate
/// automatically (Pass 0 affine peeling, Pass 1 structural non-centering, Pass 2 certified
/// conditional-Gaussian Schur collapse over metered HVPs when enabled, Pass 3 `log_sum_exp`
/// scouting metadata) while keeping 100% of evaluations metered through `target`. When
/// `model_graph` is `None`, falls back seamlessly to Layer-1 black-box `Adaptive-WALNUTS`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_cascade_v06_with_model<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &V06RunConfig,
) -> V06RunOutput {
    let clock = Stopwatch::start();
    let d = target.dim();
    let n = cfg.draws_per_chain.max(2);

    let mut diag = V06Diagnostics {
        cascade_version: "0.6.0".to_owned(),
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
            integral_estimate: None,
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

    // Inspect optional ModelGraph for Layer-2 white-box structural passes.
    if let Some(mg) = model_graph
        && mg.dim == d
    {
        diag.whitebox_source_ppl = Some(mg.source_ppl.clone());
        diag.whitebox_lift_level = Some(format!("{:?}", mg.lift_level));
        diag.whitebox_has_log_sum_exp = mg.has_log_sum_exp;
        diag.whitebox_hoisted_linear_predictors = mg.hoisted_linear_predictors;

        // Pass 2 candidate: certified conditional-Gaussian Schur collapse using exact unit-step
        // gradient secant + setup-verified symbolic diagonal precision (2 metered grads/step,
        // zero BridgeStan FD-HVP overhead!).
        let inner_counter = EvalCounter::new();
        let peeled_for_schur =
            StructuralPulledTarget::from_model_graph(target, mg, cfg.enable_whitebox_peel, false);
        let schur_cert_valid = |block: &CertifiedSchurBlock| -> bool {
            // Astra P0.2: bind certificate to its coordinate frame. If the certificate
            // requires affine peeling (or the ModelGraph carried one) and peeling was
            // disabled or rejected at runtime, invalidate the post-peel certificate.
            peeled_for_schur.has_affine_peel()
                || !(block.requires_affine_peel
                    || mg.requires_affine_peel
                    || mg.affine_peel.is_some())
        };
        if cfg.enable_whitebox_schur
            && let Some(block) = select_schur_block(mg, cfg.max_schur_hvp_colors)
        {
            if !schur_cert_valid(block) {
                diag.notes.push(
                    "Layer-2 Schur certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else if let Some(spec) = SchurCollapseSpec::new(
                d,
                block.elim_coords.clone(),
                block.core_coords.clone(),
                block.support_pairs.clone(),
                block.cpr_colors.clone(),
                block.n_colors,
                block.prec_parent_core_indices.clone(),
                1,
                0,
            ) {
                // Count EVERY inner call against `inner_counter` so `diag.total_evals` matches
                // `libapin_meter.so` 1:1 with zero undercounting!
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                let mut schur = SchurCollapsedTarget::new_exact_secant(&counted_peeled, spec);
                let mut sym_active = false;
                if let Some(exprs) = block.diag_prec_exprs.clone() {
                    let (verified, _probe_evals) = schur.try_enable_symbolic_diag_prec(exprs);
                    sym_active = verified;
                }
                // Only commit to Schur when symbolic diagonal precision verified (2 grads/step) OR
                // there are 0 precision parents (constant H_WW, 2 grads/step).
                let probe_evals_used = inner_counter.total();
                if sym_active || block.prec_parent_core_indices.is_empty() {
                    let evals_per_core: u64 = if sym_active {
                        2
                    } else {
                        2 + (block.n_colors as u64)
                    };
                    let lift_cost = schur.lift_draw_eval_cost();
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let schur_cap = if cfg.max_evals == 0 {
                        u64::MAX
                    } else {
                        let avail = (cfg.max_evals as u64)
                            .saturating_sub(probe_evals_used)
                            .saturating_sub(lift_reserve);
                        let ie_reserve = if cfg.output_contract == OutputContract::IntegralEstimate
                        {
                            (avail / 5).min(4_096)
                        } else {
                            0
                        };
                        avail.saturating_sub(ie_reserve) / evals_per_core
                    };
                    if schur_cap >= 1 {
                        let schur_budget = EvalBudget::new(schur_cap);
                        let mut schur_diag = diag.clone();
                        schur_diag.whitebox_active = true;
                        schur_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                        schur_diag.whitebox_schur_eliminated = block.elim_coords.len();
                        schur_diag.whitebox_schur_hvp_colors = block.n_colors;
                        schur_diag.notes.push(format!(
                            "Layer-2 Schur collapse active: elim={} core={} colors={} sym_diag={} peeled={}",
                            block.elim_coords.len(),
                            block.core_coords.len(),
                            block.n_colors,
                            sym_active,
                            peeled_for_schur.has_affine_peel()
                        ));

                        let (core_chains, log_weights, abstain_reason, mut schur_diag) =
                            run_v06_core(
                                &schur,
                                cfg,
                                &schur_budget,
                                Some(&inner_counter),
                                clock,
                                schur_diag,
                            );
                        if schur.stationarity_failures() > 0 {
                            diag.notes.push(format!(
                                "Layer-2 Schur aborted after {} stationarity guard failure(s); falling back",
                                schur.stationarity_failures()
                            ));
                        } else {
                            let mut chains = Vec::with_capacity(core_chains.len());
                            if abstain_reason.is_none() && !core_chains.is_empty() {
                                let lift_one_chain = |chain_idx: usize, ch: &Vec<Vec<f64>>| {
                                    let mut rng = sampling::stream(
                                        cfg.seed,
                                        PhaseDomain::Production,
                                        chain_idx as u64,
                                        StreamTag::BackSample,
                                        0x5343_4855,
                                    );
                                    let mut out_ch = Vec::with_capacity(ch.len());
                                    for u_core in ch {
                                        if cfg.max_evals > 0
                                            && inner_counter.total().saturating_add(lift_cost)
                                                > cfg.max_evals as u64
                                        {
                                            break;
                                        }
                                        if let Some(full_u) = schur.lift_draw(u_core, &mut rng) {
                                            out_ch
                                                .push(peeled_for_schur.push_forward_draw(&full_u));
                                        }
                                    }
                                    out_ch
                                };
                                let lifted: Vec<Vec<Vec<f64>>> = if cfg.parallel_chains {
                                    par_map(core_chains.len(), |idx| {
                                        lift_one_chain(idx, &core_chains[idx])
                                    })
                                } else {
                                    core_chains
                                        .iter()
                                        .enumerate()
                                        .map(|(idx, ch)| lift_one_chain(idx, ch))
                                        .collect()
                                };
                                chains = lifted;
                            }
                            let ie_rem_inner = if cfg.max_evals == 0 {
                                u64::MAX
                            } else {
                                (cfg.max_evals as u64).saturating_sub(inner_counter.total())
                            };
                            let integral_estimate = maybe_run_schur_integral_estimate(
                                &schur,
                                &peeled_for_schur,
                                &core_chains,
                                cfg,
                                ie_rem_inner,
                                evals_per_core.saturating_add(lift_cost),
                                &mut schur_diag,
                            );
                            let true_total_evals = inner_counter.total();
                            schur_diag.warmup_evals = schur_diag.warmup_evals.min(true_total_evals);
                            schur_diag.total_evals = true_total_evals;
                            schur_diag.sampling_evals =
                                true_total_evals.saturating_sub(schur_diag.warmup_evals);
                            schur_diag.total_seconds = clock.elapsed();
                            schur_diag.sampling_seconds =
                                (schur_diag.total_seconds - schur_diag.warmup_seconds).max(0.0);
                            let abstained = abstain_reason.is_some()
                                || chains.is_empty()
                                || chains.iter().any(|ch| ch.len() < 2);
                            return V06RunOutput {
                                chains,
                                log_weights,
                                integral_estimate,
                                abstained,
                                abstain_reason,
                                diagnostics: schur_diag,
                            };
                        }
                    } else {
                        diag.notes.push(
                            "Layer-2 Schur skipped: insufficient remaining budget after probe & lift reserve"
                                .to_owned(),
                        );
                    }
                }
            }
        }

        // Charge any probe/aborted-Schur inner evals against the shared outer budget.
        let spent_in_schur = inner_counter.total();
        if spent_in_schur > 0 {
            budget.add(spent_in_schur);
        }

        // Pass 0 (Affine Peel) + Pass 1 (Structural Hierarchical Non-Centering / Funnel Bijection).
        let pulled = StructuralPulledTarget::from_model_graph(
            target,
            mg,
            cfg.enable_whitebox_peel,
            cfg.enable_whitebox_funnel,
        );
        if !pulled.is_identity() {
            diag.whitebox_active = true;
            diag.whitebox_affine_peeled = pulled.has_affine_peel();
            diag.whitebox_funnel_edges = pulled.n_funnel_edges();
            diag.notes.push(format!(
                "Layer-2 white-box active: ppl={} level={:?} peeled={} funnel_edges={} lse={}",
                mg.source_ppl,
                mg.lift_level,
                pulled.has_affine_peel(),
                pulled.n_funnel_edges(),
                mg.has_log_sum_exp
            ));
            let (v_chains, log_weights, abstain_reason, mut diag) =
                run_v06_core(&pulled, cfg, &budget, None, clock, diag);
            let ie_rem = if cfg.max_evals == 0 {
                4_096
            } else {
                budget.remaining()
            };
            let integral_estimate =
                maybe_run_mapped_integral_estimate(&pulled, &v_chains, cfg, ie_rem, &mut diag);
            let chains = pulled.push_forward_chains(v_chains);
            let abstained = abstain_reason.is_some() || chains.is_empty();
            return V06RunOutput {
                chains,
                log_weights,
                integral_estimate,
                abstained,
                abstain_reason,
                diagnostics: diag,
            };
        }
    }

    // Layer-1 Black-Box fallback (no ModelGraph or no certified white-box passes).
    let (chains, log_weights, abstain_reason, mut diag) =
        run_v06_core(target, cfg, &budget, None, clock, diag);
    let ie_rem = if cfg.max_evals == 0 {
        4_096
    } else {
        budget.remaining()
    };
    let integral_estimate = maybe_run_integral_estimate(target, &chains, cfg, ie_rem, &mut diag);
    let abstained = abstain_reason.is_some() || chains.is_empty();
    V06RunOutput {
        chains,
        log_weights,
        integral_estimate,
        abstained,
        abstain_reason,
        diagnostics: diag,
    }
}

/// Run frozen two-round digital-shift RQMC + antithetic integral estimation strictly when
/// `OutputContract::IntegralEstimate` is requested (gated by Anneal-verified
/// `v06_output_contract_allows_rqmc`).
fn maybe_run_integral_estimate<T: Target + Sync>(
    target: &T,
    chains: &[Vec<Vec<f64>>],
    cfg: &V06RunConfig,
    rem_budget: u64,
    diag: &mut V06Diagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let pilot: Vec<Vec<f64>> = chains.iter().flatten().cloned().collect();
    if pilot.len() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        4_096
    } else {
        rem_budget.min(4_096)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    match run_integral_estimate(target, &pilot, cfg.output_contract, cfg.seed, ie_budget) {
        Ok(summary) => {
            diag.total_evals = diag.total_evals.saturating_add(summary.total_evals);
            diag.notes.push(format!(
                "IntegralEstimate RQMC+antithetic: logZ={:.3}±{:.3} abs={} kish={:.1} khat={:.3} alpha={:.3}",
                summary.log_z_hat,
                summary.log_z_mcse,
                summary.is_absolute_evidence,
                summary.kish_ess,
                summary.psis_khat,
                summary.defensive_alpha
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` on a non-collapsed `StructuralPulledTarget`, mapping moments back
/// into original `z` coordinates.
fn maybe_run_mapped_integral_estimate<T: Target + Sync>(
    pulled: &StructuralPulledTarget<'_, T>,
    v_chains: &[Vec<Vec<f64>>],
    cfg: &V06RunConfig,
    rem_budget: u64,
    diag: &mut V06Diagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let pilot: Vec<Vec<f64>> = v_chains.iter().flatten().cloned().collect();
    if pilot.len() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        4_096
    } else {
        rem_budget.min(4_096)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let orig_dim = pulled.dim();
    match run_integral_estimate_mapped(
        pulled,
        &pilot,
        cfg.output_contract,
        cfg.seed,
        ie_budget,
        orig_dim,
        |v| {
            let z = pulled.push_forward_draw(v);
            let m2 = z.iter().map(|x| x * x).collect();
            Ok((z, m2))
        },
    ) {
        Ok(summary) => {
            diag.total_evals = diag.total_evals.saturating_add(summary.total_evals);
            diag.notes.push(format!(
                "IntegralEstimate (orig-coord) RQMC+antithetic: logZ={:.3}±{:.3} abs={} kish={:.1} khat={:.3} alpha={:.3}",
                summary.log_z_hat,
                summary.log_z_mcse,
                summary.is_absolute_evidence,
                summary.kish_ess,
                summary.psis_khat,
                summary.defensive_alpha
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

/// Run `IntegralEstimate` under Schur collapse using exact Rao-Blackwellized conditional
/// moments `E[z | u_core]` and `E[z_j^2 | u_core]` in full original `D`-dimensional coordinates.
fn maybe_run_schur_integral_estimate<T: Target + Sync>(
    schur: &SchurCollapsedTarget<'_, T>,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &V06RunConfig,
    rem_inner_budget: u64,
    inner_per_eval: u64,
    diag: &mut V06Diagnostics,
) -> Option<IntegralEstimateSummary> {
    if v06_output_contract_allows_rqmc(output_contract_tag(cfg.output_contract)) != 1 {
        return None;
    }
    let pilot: Vec<Vec<f64>> = core_chains.iter().flatten().cloned().collect();
    if pilot.len() < 8 {
        return None;
    }
    let ie_budget = if cfg.max_evals == 0 {
        4_096
    } else {
        (rem_inner_budget / inner_per_eval.max(1)).min(4_096)
    };
    if ie_budget < 32 {
        diag.notes
            .push("IntegralEstimate skipped: insufficient remaining budget".to_owned());
        return None;
    }
    let spec = schur.spec();
    let d = spec.total_dim;
    let b = spec.elim_dim();
    match run_integral_estimate_mapped(
        schur,
        &pilot,
        cfg.output_contract,
        cfg.seed,
        ie_budget,
        d,
        |u_core| {
            let (mean_u, cov_w) = schur
                .conditional_full_moments(u_core)
                .ok_or_else(|| VNextError::Numerical("schur conditional moments failed".into()))?;
            if let Some(peel) = peeled.affine_peel() {
                let mut mean_z = vec![0.0_f64; d];
                let mut m2_z = vec![0.0_f64; d];
                for r in 0..d {
                    let row_off = r * d;
                    let mut m = 0.0_f64;
                    for col in 0..d {
                        m += peel.matrix_a_inv[row_off + col] * (mean_u[col] - peel.shift_b[col]);
                    }
                    let mut var_r = 0.0_f64;
                    for i in 0..b {
                        let ai = peel.matrix_a_inv[row_off + spec.elim_coords[i]];
                        if ai == 0.0 {
                            continue;
                        }
                        for j in 0..b {
                            let aj = peel.matrix_a_inv[row_off + spec.elim_coords[j]];
                            var_r += ai * cov_w[i * b + j] * aj;
                        }
                    }
                    mean_z[r] = m;
                    m2_z[r] = m * m + var_r;
                }
                Ok((mean_z, m2_z))
            } else {
                let mut m2_u: Vec<f64> = mean_u.iter().map(|m| m * m).collect();
                for i in 0..b {
                    m2_u[spec.elim_coords[i]] += cov_w[i * b + i];
                }
                Ok((mean_u, m2_u))
            }
        },
    ) {
        Ok(summary) => {
            diag.notes.push(format!(
                "IntegralEstimate (Schur orig-coord {}D) RQMC+antithetic: logZ={:.3}±{:.3} abs={} kish={:.1} khat={:.3} alpha={:.3}",
                d,
                summary.log_z_hat,
                summary.log_z_mcse,
                summary.is_absolute_evidence,
                summary.kish_ess,
                summary.psis_khat,
                summary.defensive_alpha
            ));
            Some(summary)
        }
        Err(err) => {
            diag.notes.push(format!("IntegralEstimate skipped: {err}"));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::oracle::NormalizationProvenance;
    use numenomics_ir::graph::{Expr, FactorGraph, FactorKind};
    use numenomics_ir::schema::VarType;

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

    struct CenteredFunnel {
        k: usize,
    }

    impl Target for CenteredFunnel {
        fn dim(&self) -> usize {
            1 + self.k
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; self.dim()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let log_tau = x[0];
            let inv_s2 = (-2.0 * log_tau).exp();
            let mut lp = -0.5 * log_tau * log_tau;
            let mut sum_sq = 0.0;
            for j in 1..=self.k {
                sum_sq += x[j] * x[j];
                lp -= 0.5 * x[j] * x[j] * inv_s2 + log_tau;
                grad[j] = -x[j] * inv_s2;
            }
            grad[0] = -log_tau + sum_sq * inv_s2 - (self.k as f64);
            lp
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
        assert!(out.integral_estimate.is_none());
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
        assert!(out.integral_estimate.is_none());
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
        assert!(out.integral_estimate.is_none());
        assert_eq!(out.diagnostics.n_divergent, 0);
        assert_eq!(out.n_chains(), 2);
        assert_eq!(out.draws_per_chain(), 120);
        assert!(out.flat_draws().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn v06_whitebox_flattens_centered_funnel_and_supports_integral_estimate_contract() {
        let target = CenteredFunnel { k: 4 };
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let lt = g.var(blk, 0);
        g.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt),
        )
        .unwrap();
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), lt.clone().exp()],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(mg.funnel_edges.len(), 4);

        let cfg_schur = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 80,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IntegralEstimate,
            ..V06RunConfig::default()
        };
        let out_schur = run_cascade_v06_with_model(&target, Some(&mg), &cfg_schur);
        assert!(!out_schur.abstained);
        assert!(out_schur.diagnostics.whitebox_active);
        assert_eq!(out_schur.diagnostics.whitebox_schur_eliminated, 4);
        assert_eq!(out_schur.diagnostics.n_divergent, 0);
        let ie_schur = out_schur
            .integral_estimate
            .as_ref()
            .expect("IntegralEstimate summary must be populated under Schur");
        assert!(ie_schur.log_z_hat.is_finite());
        assert!(ie_schur.log_z_mcse.is_finite() && ie_schur.log_z_mcse >= 0.0);
        assert!(ie_schur.kish_ess > 50.0);
        // Astra P1.5: 5D Schur IntegralEstimate MUST return 5D original-coordinate moments!
        assert_eq!(ie_schur.mean_estimate.len(), 5);
        assert_eq!(ie_schur.second_moment_estimate.len(), 5);
        // Astra P1.6: CenteredFunnel has Unknown normalization provenance.
        assert_eq!(
            ie_schur.normalization_provenance,
            NormalizationProvenance::Unknown
        );
        assert!(!ie_schur.is_absolute_evidence);
        assert!(ie_schur.absolute_log_z_hat.is_none());

        let cfg = V06RunConfig {
            enable_whitebox_schur: false,
            ..cfg_schur
        };
        let out = run_cascade_v06_with_model(&target, Some(&mg), &cfg);
        assert!(!out.abstained);
        assert!(out.diagnostics.whitebox_active);
        assert_eq!(out.diagnostics.whitebox_funnel_edges, 4);
        assert_eq!(out.diagnostics.n_divergent, 0);
        let ie = out
            .integral_estimate
            .as_ref()
            .expect("IntegralEstimate summary must be populated");
        assert!(ie.log_z_hat.is_finite());
        assert!(ie.log_z_mcse.is_finite() && ie.log_z_mcse >= 0.0);
        assert!(ie.kish_ess > 50.0);
        assert_eq!(ie.mean_estimate.len(), 5);
    }

    #[test]
    fn adversarial_disabled_affine_peel_invalidates_post_peel_schur_certificate() {
        // Astra P0.2: With `enable_whitebox_peel = false`, a ModelGraph whose Schur block
        // requires affine peeling MUST NOT apply that post-peel certificate to raw `z` coords.
        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let u0 = g.var(blk, 0);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        for j in 1..5 {
            g.add_factor(
                format!("p{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), Expr::c(0.0), u0.clone().exp()],
            )
            .unwrap();
        }
        let mut mg = ModelGraph::from_factor_graph("test", g);
        // Construct a swapped-coordinate affine peel (`u = P z`, swapping 0 and 4).
        let mut mat = vec![0.0; 25];
        let perm = [4, 1, 2, 3, 0];
        for (r, &c) in perm.iter().enumerate() {
            mat[r * 5 + c] = 1.0;
        }
        mg.affine_peel = Some(numenomics_ir::AffinePeel {
            dim: 5,
            matrix_a: mat.clone(),
            matrix_a_inv: mat,
            shift_b: vec![0.0; 5],
            log_abs_det_a: 0.0,
            peeled_var: "u".to_owned(),
        });
        mg.requires_affine_peel = true;
        for b in &mut mg.schur_blocks {
            b.requires_affine_peel = true;
        }
        for e in &mut mg.funnel_edges {
            e.requires_affine_peel = true;
        }

        // Swapped-coordinate funnel target: z[4] is the scale parent in raw z coordinates.
        struct SwappedFunnel;
        impl Target for SwappedFunnel {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, z: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(z, &mut g)
            }
            fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
                let lt = z[4];
                let inv_s2 = (-2.0 * lt).exp();
                let mut lp = -0.5 * lt * lt;
                let mut glt = -lt;
                for &j in &[1, 2, 3, 0] {
                    lp -= 0.5 * z[j] * z[j] * inv_s2 + lt;
                    glt += z[j] * z[j] * inv_s2 - 1.0;
                    grad[j] = -z[j] * inv_s2;
                }
                grad[4] = glt;
                lp
            }
        }

        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 5,
            parallel_chains: false,
            enable_whitebox_peel: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06_with_model(&SwappedFunnel, Some(&mg), &cfg);
        assert!(
            !out.diagnostics.whitebox_active,
            "post-peel Schur/funnel must be invalidated when affine peel is disabled"
        );
        assert_eq!(out.diagnostics.whitebox_schur_eliminated, 0);
        assert_eq!(out.diagnostics.whitebox_funnel_edges, 0);
    }

    #[test]
    fn adversarial_dplr_low_dim_no_panic_with_dense_disabled() {
        // Astra P1.8: DPLR must never panic for d = 2..=8 with `allow_dense_metric = false`.
        for dim in 2..=8 {
            let target = CorrelatedGaussian { dim };
            let cfg = V06RunConfig {
                n_chains: 2,
                draws_per_chain: 60,
                seed: 100 + dim as u64,
                parallel_chains: false,
                allow_dense_metric: false,
                force_kernel: Some(V06Kernel::AdaptiveWalnuts),
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(&target, &cfg);
            assert!(!out.abstained, "d={dim} unexpectedly abstained");
            assert_eq!(out.diagnostics.kernel, Some(V06Kernel::AdaptiveWalnuts));
        }
    }

    #[test]
    fn adversarial_forced_row_mhmc_respects_hard_max_evals() {
        // Helium #1 P1-3: forced ROW-MHMC with small max_evals must NEVER forward 0 to v0.5.
        for cap in [32usize, 512, 1000] {
            let target = CorrelatedGaussian { dim: 6 };
            let cfg = V06RunConfig {
                max_evals: cap,
                n_chains: 2,
                draws_per_chain: 80,
                seed: 23,
                parallel_chains: false,
                force_kernel: Some(V06Kernel::RowMhmc),
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(&target, &cfg);
            assert!(
                out.diagnostics.total_evals <= cap as u64,
                "cap={cap}: total_evals={} exceeded hard cap",
                out.diagnostics.total_evals
            );
        }
    }
}
