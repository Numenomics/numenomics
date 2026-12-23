//! **Cascade v0.7** — Two-Layer SOTA Engine (`Layer-1 Black-Box Adaptive-WALNUTS` +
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
//!     Horseshoe, chained bivariate Cholesky LKJ) into a zero-alloc exact global diffeomorphism,
//!     with optional Stage-1 partial non-centering (`alpha_c`).
//!   - **Pass 2 — Certified conditional-Gaussian Schur & Woodbury collapse (Astra §2.1):**
//!     eliminates structurally certified log-quadratic blocks (diagonal/CPR Schur or `N < P <= 256`
//!     Woodbury regression) verified by `numenomics-kernels::v06_checkers` and metered probes,
//!     lifting core draws back via exact conditional Gaussian draws.
//!   - **Pass 3 — Normalized `F_β = LSE(β a)/β` intra-`logsumexp` scouting:** detects
//!     `log_sum_exp` / `log_mix` structures from the IR and logs scouting provenance.
//!   - Falls back 100% seamlessly to Layer-1 black-box whenever `model_graph` is `None`.
//! - **Layer 1 (Black-Box SOTA):**
//!   1. Phase-0 parallel multi-start scout + entropy-adjusted Laplace ELBO dead-trap pruning.
//!      Basins that are copies of each other under a signed permutation of the coordinates count
//!      as one; the draws are spread over the copies afterwards (`coordinate_symmetry`).
//!   2. Exact Gaussian fast path (`RowMhmc`), genuine equal-mass multimodal path
//!      (`MultiChartBridge` seeded directly with `scout.basins`), or continuous expanding-window
//!      `Adaptive-WALNUTS` with black-box `CondGaussianTransport` and `SubspaceFunnel`.
//! - **Layer 1 (Black-Box SOTA):**
//!   1. Phase-0 parallel multi-start scout + entropy-adjusted Laplace ELBO dead-trap pruning.
//!      Basins that are copies of each other under a signed permutation of the coordinates count
//!      as one; the draws are spread over the copies afterwards (`coordinate_symmetry`).
//!   2. Exact Gaussian fast path (`RowMhmc`), genuine equal-mass multimodal path
//!      (`MultiChartBridge`), or continuous expanding-window `Adaptive-WALNUTS`.
//! - **Explicit [`OutputContract`]:**
//!   - [`OutputContract::IndependentBatch`] (default): fresh MCMC / exact conditional draws;
//!     strictly forbids antithetic or RQMC mixing (`v06_output_contract_allows_rqmc(0) == 0`).
//!   - [`OutputContract::IntegralEstimate`]: frozen two-round digital-shift RQMC + antithetic
//!     estimation with replicate MCSE (`v06_output_contract_allows_rqmc(1) == 1`).

pub mod adaptive_walnuts;
mod basin_evidence;
mod basin_explorers;
mod compiled_target;
pub mod cond_gaussian;
mod coordinate_symmetry;
pub mod integral_estimate;
pub mod schur;
pub mod scout;
pub mod subspace_funnel;
pub mod trace;
pub mod whitebox;

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::{MAX_DENSE_SPD_DIM, PooledChainState};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_ir::{CertifiedSchurBlock, ModelGraph, WoodburyLinearBlock};
use numenomics_kernels::v06_checkers::v06_output_contract_allows_rqmc;
use numenomics_kernels::v06_density_gate::{v06_gate_affordable, v06_remaining_evals};
use serde::{Deserialize, Serialize};

use crate::cascade::plan::{
    BudgetedTarget, CascadeKernel, CascadeRunConfig, Deadline, EvalBudget, Stopwatch,
    run_cascade_with_seeded_basins_and_plan,
};
use crate::cascade::v06::adaptive_walnuts::{
    Stage1RecenterFn, collect_pooled_histories, run_adaptive_walnuts_mut,
};
use crate::cascade::v06::compiled_target::CompiledTarget;
use crate::cascade::v06::coordinate_symmetry::CoordinateSymmetry;
use crate::cascade::v06::integral_estimate::{
    IntegralEstimateSummary, output_contract_tag, run_integral_estimate,
    run_integral_estimate_mapped,
};
use crate::cascade::v06::schur::{
    MAX_WOODBURY_P_DIM, SchurCollapseSpec, SchurCollapsedTarget, WoodburyCollapsedTarget,
};
use crate::cascade::v06::scout::{ScoutConfig, run_parallel_scout, with_all_copies};
use crate::cascade::v06::whitebox::StructuralPulledTarget;
use crate::error::VNextError;
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::{Counted, EvalCounter, Target};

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
pub use subspace_funnel::{FunnelBlock, SubspaceFunnel};
pub use trace::{Trace, TraceSink};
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
    /// Look for funnels in the warmup draws and sample in coordinates that flatten them
    /// ([`SubspaceFunnel`]).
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
    /// Sample on the compiled density of a fully lifted [`ModelGraph`] when it reproduces
    /// `target` at probe points before the run and at released draws after it. The evaluation
    /// cap then limits compiled evaluations as well.
    pub enable_compiled_density: bool,
    /// Look for signed permutations of the coordinates that preserve the density, such as those of
    /// the hidden units of a neural network. If there are any, warm up in one copy of the posterior
    /// and spread the draws over all of them.
    pub enable_symmetry: bool,
    /// Report scouting, routing and warmup internals to a sink (see [`trace`]).
    pub trace: Option<Trace>,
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
            enable_funnel: true,
            allow_dense_metric: true,
            max_dense_dim: 100,
            use_omelyan_mn2: false,
            force_kernel: None,
            enable_whitebox_peel: true,
            enable_whitebox_funnel: true,
            enable_whitebox_schur: true,
            max_schur_hvp_colors: 1,
            enable_compiled_density: true,
            enable_symmetry: true,
            trace: None,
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
    /// Evaluations spent in Phase 0: the scout and the search for symmetries.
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

/// Select the highest-value certified Woodbury low-rank regression block (`N < P <= 256`).
fn select_woodbury_block(mg: &ModelGraph) -> Option<&WoodburyLinearBlock> {
    mg.woodbury_blocks
        .iter()
        .filter(|b| {
            b.n_obs >= 1
                && b.n_obs < b.p_dim
                && b.p_dim >= 4
                && b.p_dim <= MAX_WOODBURY_P_DIM
                && b.elim_coords.len() == b.p_dim
                && !b.core_coords.is_empty()
        })
        .max_by_key(|b| b.p_dim)
}

/// Detect the largest uniform exchangeable plate (`K >= 2`, `4 <= m <= MAX_DENSE_SPD_DIM`)
/// from `ModelGraph` for plate-shared block metric adaptation (`I_K ⊗ B`).
fn select_uniform_plate_blocks(mg: &ModelGraph, dim: usize) -> Option<Vec<Vec<usize>>> {
    let mut best: Option<(usize, Vec<Vec<usize>>)> = None;
    for plate in mg.graph.plates() {
        let k = plate.local_vars.len();
        if k < 2 {
            continue;
        }
        let m = plate.local_vars[0].len();
        if !(4..=MAX_DENSE_SPD_DIM).contains(&m) {
            continue;
        }
        if plate.local_vars.iter().any(|inst| inst.len() != m) {
            continue;
        }
        let mut seen = vec![false; dim];
        let mut disjoint_and_valid = true;
        for inst in &plate.local_vars {
            for &idx in inst {
                if idx >= dim || seen[idx] {
                    disjoint_and_valid = false;
                    break;
                }
                seen[idx] = true;
            }
            if !disjoint_and_valid {
                break;
            }
        }
        if !disjoint_and_valid {
            continue;
        }
        let coverage = k * m;
        if best.as_ref().is_none_or(|(c, _)| coverage > *c) {
            best = Some((coverage, plate.local_vars.clone()));
        }
    }
    best.map(|(_, blocks)| blocks)
}

/// Lift all core draws back into original coordinates using `lift_one`, reserving `lift_cost`
/// atomically against `max_lift_evals` before each lift. Refuses to return any partial batch
/// on reservation shortage, lift failure, or non-finite mapped draw.
fn lift_collapsed_chains<F>(
    label: &str,
    lift_one: F,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &V06RunConfig,
    max_lift_evals: u64,
    lift_cost: u64,
) -> Result<Vec<Vec<Vec<f64>>>, String>
where
    F: Fn(&[f64], &mut Substream) -> Option<Vec<f64>> + Sync,
{
    if core_chains.is_empty() {
        return Err(format!("Layer-2 {label} produced no core chains to lift"));
    }
    let lift_budget_left = AtomicU64::new(max_lift_evals);
    let lift_one_chain = |chain_idx: usize, ch: &Vec<Vec<f64>>| {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Production,
            chain_idx as u64,
            StreamTag::BackSample,
            0x5343_4855,
        );
        let mut out_ch = Vec::with_capacity(ch.len());
        let mut failed = 0_usize;
        let mut truncated = 0_usize;
        for u_core in ch {
            let reserved = if max_lift_evals == u64::MAX {
                true
            } else {
                loop {
                    let rem = lift_budget_left.load(Ordering::Relaxed);
                    let Some(next) = rem.checked_sub(lift_cost) else {
                        break false;
                    };
                    if lift_budget_left
                        .compare_exchange_weak(rem, next, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok()
                    {
                        break true;
                    }
                }
            };
            if !reserved {
                truncated += 1;
                continue;
            }
            if let Some(full_u) = lift_one(u_core, &mut rng) {
                let draw = peeled.push_forward_draw(&full_u);
                if draw.iter().all(|v| v.is_finite()) {
                    out_ch.push(draw);
                } else {
                    failed += 1;
                }
            } else {
                failed += 1;
            }
        }
        (out_ch, ch.len(), failed, truncated)
    };
    let lifted: Vec<(Vec<Vec<f64>>, usize, usize, usize)> = if cfg.parallel_chains {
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
    let mut chains = Vec::with_capacity(lifted.len());
    let mut total_core_draws = 0_usize;
    let mut total_lift_failures = 0_usize;
    let mut total_budget_truncated = 0_usize;
    for (out_ch, n_core, failed, truncated) in lifted {
        total_core_draws += n_core;
        total_lift_failures += failed;
        total_budget_truncated += truncated;
        chains.push(out_ch);
    }
    if total_lift_failures > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift failed on {total_lift_failures} of {total_core_draws} draw(s); refusing to return biased truncated chains"
        ));
    }
    if total_budget_truncated > 0 {
        return Err(format!(
            "Layer-2 {label} conditional lift exhausted evaluation budget ({total_budget_truncated} of {total_core_draws} draw(s) unlifted); refusing to return truncated chains"
        ));
    }
    if chains.is_empty() || chains.iter().any(|ch| ch.len() < 2) {
        return Err(format!(
            "Layer-2 {label} produced fewer than 2 draws per chain"
        ));
    }
    Ok(chains)
}

/// Lift all core draws back into original coordinates using exact conditional Gaussian draws.
fn lift_schur_chains<T: Target + Sync>(
    schur: &SchurCollapsedTarget<'_, T>,
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    core_chains: &[Vec<Vec<f64>>],
    cfg: &V06RunConfig,
    max_lift_evals: u64,
    lift_cost: u64,
) -> Result<Vec<Vec<Vec<f64>>>, String> {
    lift_collapsed_chains(
        "Schur",
        |u_core, rng| schur.lift_draw(u_core, rng),
        peeled,
        core_chains,
        cfg,
        max_lift_evals,
        lift_cost,
    )
}

/// Zero-overhead wrapper allowing immutable `&T` to flow through `run_v06_core_mut`.
struct RefTarget<'a, T: ?Sized>(&'a T);

impl<T: Target + ?Sized> Target for RefTarget<'_, T> {
    #[inline]
    fn dim(&self) -> usize {
        self.0.dim()
    }
    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        self.0.log_density(x)
    }
    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        self.0.log_density_grad(x, grad)
    }
    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        self.0.normalization()
    }
    #[inline]
    fn param_names(&self) -> Vec<String> {
        self.0.param_names()
    }
}

/// Optional Stage-1 partial non-centering callback for white-box `StructuralPulledTarget`.
/// Keeps `all_alpha_one` untouched when all empirical contraction exponents remain at `1.0`.
#[allow(dead_code)]
fn stage1_partial_recenter<T: Target + Sync>(
    pulled: &mut StructuralPulledTarget<'_, T>,
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> bool {
    if pulled.n_funnel_edges() == 0 {
        return false;
    }
    let (pos, grad) = collect_pooled_histories(states, 1024);
    if pos.len() < 32 {
        return false;
    }
    let old_alpha = pulled.alpha();
    let new_alpha = pulled.fit_partial_centering_alpha(&pos, &grad, &old_alpha);
    let changed = old_alpha
        .iter()
        .zip(new_alpha.iter())
        .any(|(&a, &b)| (a - b).abs() > 0.05);
    if !changed {
        return false;
    }
    let new_thetas: Vec<Vec<f64>> = states
        .iter()
        .map(|st| pulled.remap_alpha(&st.theta, &old_alpha, &new_alpha))
        .collect();
    if new_thetas.iter().any(|v| v.iter().any(|x| !x.is_finite())) {
        return false;
    }
    pulled.set_alpha(&new_alpha);
    let eval_one = |k: usize| -> Option<(f64, Vec<f64>)> {
        let guard = BudgetedTarget::new(&*pulled, budget, stop, u64::MAX, deadline);
        let v = &new_thetas[k];
        let mut g = vec![0.0_f64; v.len()];
        let lp = guard.log_density_grad(v, &mut g);
        if lp.is_finite() && g.iter().all(|x| x.is_finite()) {
            Some((lp, g))
        } else {
            None
        }
    };
    let mapped: Option<Vec<_>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };
    let Some(mapped) = mapped else {
        pulled.set_alpha(&old_alpha);
        return false;
    };
    for ((st, v_new), (lp, g)) in states.iter_mut().zip(new_thetas).zip(mapped) {
        st.set_state_after_reparam(v_new, lp, g);
    }
    true
}

/// Largest R-hat of the functions of the draws that no symmetry changes, zero without draws.
fn invariant_rhat(symmetry: &CoordinateSymmetry, chains: &[Vec<Vec<f64>>]) -> f64 {
    let invariants = symmetry.invariants();
    let rhat = |f: &dyn Fn(&[f64]) -> f64| {
        let values: Vec<Vec<f64>> = (chains.iter())
            .map(|c| c.iter().map(|x| f(x)).collect())
            .collect();
        let values: Vec<&[f64]> = values.iter().map(Vec::as_slice).collect();
        numenomics_diag::rhat::rank_split_rhat(&values).value
    };
    invariants.iter().map(|f| rhat(&**f)).fold(0.0, f64::max)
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
    diag: V06Diagnostics,
) -> (
    Vec<Vec<Vec<f64>>>,
    Option<Vec<f64>>,
    Option<String>,
    V06Diagnostics,
) {
    let mut wrapped = RefTarget(work_target);
    run_v06_core_mut(
        &mut wrapped,
        cfg,
        budget,
        inner_counter,
        clock,
        None,
        None,
        diag,
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn run_v06_core_mut<T: Target + Sync>(
    work_target: &mut T,
    cfg: &V06RunConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    mut diag: V06Diagnostics,
) -> (
    Vec<Vec<Vec<f64>>>,
    Option<Vec<f64>>,
    Option<String>,
    V06Diagnostics,
) {
    // For a run that starts over.
    let blank = diag.clone();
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
    let scout_guard =
        BudgetedTarget::new(&*work_target, budget, warm_stop, u64::MAX, warm_deadline);
    let mut scout = run_parallel_scout(&scout_guard, scout_cfg);
    // `MultiChartBridge` jumps between basins, and needs a chart for each copy that is known:
    // basins with more copies hold more mass, which no spread of the draws makes up for
    // (`spread_restores_iff`).
    let mut charts = scout.basins.clone();

    // Basins that are copies of each other under a symmetry of the density are one basin. Sampling
    // it and spreading the draws covers them all with equal weight, so nothing has to cross between
    // them.
    let symmetry = if cfg.enable_symmetry && cfg.max_evals == 0 && !scout.constant_hessian {
        let before = budget.used();
        let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Coupled, 50_000);
        let basins: Vec<(&[f64], &[f64])> = (scout.basins.iter().chain(&scout.pruned))
            .map(|b| (&b.mode[..], &b.diag_scale[..]))
            .collect();
        let grad = |x: &[f64], g: &mut [f64]| scout_guard.log_density_grad(x, g);
        let found = CoordinateSymmetry::find(d, &basins, grad, &mut rng);
        if let Some(symmetry) = &found {
            let log_density = |x: &[f64]| scout_guard.log_density(x);
            scout.fold_copies(symmetry, log_density);
            if scout.multimodal
                && let Some(all) = with_all_copies(&scout.basins, symmetry, log_density)
            {
                charts = all;
            }
            diag.symmetry_ln_order = symmetry.ln_order();
        }
        diag.symmetry_evals = budget.used() - before;
        found
    } else {
        None
    };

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
    // Never trust multimodal or constant-Hessian probes if the scout guard exhausted its budget
    // or deadline (a refused midpoint call returns `-inf`, which would otherwise look like a
    // deep valley barrier).
    let scout_exhausted = scout_guard.exhausted();
    let clean_equal_mass_multimodal = !scout_exhausted
        && scout.multimodal
        && d <= 96
        && !(scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0);
    let selected = match cfg.force_kernel {
        Some(k) => k,
        None if !scout_exhausted && scout.constant_hessian && !scout.multimodal && d <= 256 => {
            V06Kernel::RowMhmc
        }
        None if clean_equal_mass_multimodal => V06Kernel::MultiChartBridge,
        None => V06Kernel::AdaptiveWalnuts,
    };

    trace::event(cfg.trace.as_ref(), "scout", || {
        serde_json::json!({
            "evals": scout.evals_used,
            "raw_clusters": scout.n_raw_clusters,
            "pruned_traps": scout.n_pruned_traps,
            "multimodal": scout.multimodal,
            "barrier_nats": scout.barrier_nats,
            "constant_hessian": scout.constant_hessian,
            "exhausted": scout_exhausted,
            "kernel": selected,
            "basins": scout.basins.iter().chain(&scout.pruned).map(|b| serde_json::json!({
                "mode": b.mode,
                "mode_lp": b.mode_lp,
                "elbo": b.elbo,
                "weight": b.weight,
                "hits": b.hit_count,
                "converged": b.converged,
                "scale_min": b.diag_scale.iter().copied().fold(f64::INFINITY, f64::min),
                "scale_max": b.diag_scale.iter().copied().fold(0.0, f64::max),
            })).collect::<Vec<_>>(),
        })
    });

    let (mut chains, log_weights, abstain_reason, refuted, mut diag) =
        if matches!(selected, V06Kernel::RowMhmc | V06Kernel::MultiChartBridge) {
            let rem_evals = if budget_cap == u64::MAX {
                0
            } else {
                let rem = budget.remaining();
                if rem == 0 {
                    // Helium #1 P1-3: NEVER forward `0` to v0.5 when capped (v0.5 treats `0` as uncapped!).
                    diag.kernel = Some(selected);
                    diag.warmup_evals =
                        inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                    diag.total_evals =
                        inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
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
            // Direct scout.basins -> MultiChartBridge handoff (bypasses redundant `find_basins()`).
            let seeded = if selected == V06Kernel::MultiChartBridge {
                charts.as_slice()
            } else {
                &[]
            };
            let (out, _plan) =
                run_cascade_with_seeded_basins_and_plan(&*work_target, &v05_cfg, seeded);
            // The kernel kept its own count; what follows must see what is left.
            budget.add(out.diagnostics.total_evals);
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
            (out.chains, out.log_weights, out.abstain_reason, false, diag)
        } else {
            let aw = run_adaptive_walnuts_mut(
                work_target,
                cfg,
                &scout.basins,
                &scout.pruned,
                budget,
                inner_counter,
                clock,
                deadline,
                warm_deadline,
                warm_stop,
                plate_blocks,
                stage1_recenter,
                symmetry.as_ref(),
                diag,
            );
            let refuted = aw.symmetry_refuted;
            (aw.chains, None, aw.abstain_reason, refuted, aw.diagnostics)
        };

    // Copies hold equal mass, whichever of them the chains visited.
    if let Some(symmetry) = symmetry.filter(|_| refuted || !chains.is_empty()) {
        let total = || inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        let before = total();
        // No deadline: a run that stopped at it still has to check its draws.
        let guard = BudgetedTarget::new(&*work_target, budget, u64::MAX, u64::MAX, None);
        let seed = adaptive_walnuts::mix(cfg.seed, 300, 0);
        diag.symmetry_rhat = invariant_rhat(&symmetry, &chains);
        diag.symmetry_spread =
            !refuted && symmetry.spread(&mut chains, seed, |x| guard.log_density(x));
        let note = format!(
            "Symmetry: e^{:.1} signed permutations of the coordinates preserve the density, found \
             with {} evaluations; {}. Largest R-hat of what they leave unchanged: {:.3}",
            diag.symmetry_ln_order,
            diag.symmetry_evals,
            if diag.symmetry_spread {
                "the draws are spread over all copies"
            } else {
                "not confirmed by the draws, so the run is repeated without it"
            },
            diag.symmetry_rhat
        );
        if !diag.symmetry_spread {
            // Nothing of the first run may shape the second, not even its seed: it was refuted
            // for what it drew. Its evaluations are counted, as part of the scout's.
            let cfg = V06RunConfig {
                enable_symmetry: false,
                seed: adaptive_walnuts::mix(cfg.seed, 301, 0),
                ..cfg.clone()
            };
            let mut diag = blank;
            diag.notes.push(note);
            return run_v06_core_mut(
                work_target,
                &cfg,
                budget,
                inner_counter,
                clock,
                plate_blocks,
                stage1_recenter,
                diag,
            );
        }
        diag.notes.push(note);
        let evals = total() - before;
        diag.total_evals += evals;
        diag.sampling_evals += evals;
        let seconds = clock.elapsed() - diag.total_seconds;
        diag.total_seconds += seconds;
        diag.sampling_seconds += seconds;
    }
    (chains, log_weights, abstain_reason, diag)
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
///
/// A fully lifted model is sampled on its compiled density
/// ([`V06RunConfig::enable_compiled_density`]); `target` then only certifies and audits it.
pub fn run_cascade_v06_with_model<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &V06RunConfig,
) -> V06RunOutput {
    let clock = Stopwatch::start();
    let target: &dyn Target = target;
    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    // Each check evaluates both densities.
    let reserve = (CompiledTarget::max_checks(cfg.n_chains.max(1)) as u64).saturating_mul(2);
    let affordable = v06_gate_affordable(cap, reserve) == 1;
    let density = model_graph
        .filter(|mg| cfg.enable_compiled_density && affordable && mg.dim == target.dim())
        .map(ModelGraph::compile_density);
    let density = match density {
        Some(Ok(density)) => density,
        not_compiled => {
            let mut out = run_on_target(&target, model_graph, cfg, clock);
            let diag = &mut out.diagnostics;
            diag.oracle_evals = diag.total_evals;
            if let Some(Err(e)) = not_compiled {
                diag.notes.push(format!("Compiled density not used: {e}"));
            }
            return out;
        }
    };

    // The configuration for a run after `spent` evaluations; `None` if nothing is left.
    let remaining_cfg = |spent: u64| -> Option<V06RunConfig> {
        let max_evals = match (cfg.max_evals, v06_remaining_evals(cap, spent)) {
            (0, _) => 0,
            (_, 0) => return None,
            (_, left) => usize::try_from(left).unwrap_or(usize::MAX),
        };
        Some(V06RunConfig {
            max_evals,
            ..cfg.clone()
        })
    };
    let mut compiled = CompiledTarget::new(target, density);
    let mut discarded = None;
    let rejected = match (compiled.certify(cfg.seed), remaining_cfg(reserve)) {
        (Ok(()), Some(checked_cfg)) => {
            let mut out = run_on_target(&compiled, model_graph, &checked_cfg, clock);
            // Without draws there is nothing to audit or release.
            let audit = if out.chains.iter().all(Vec::is_empty) {
                Ok(())
            } else {
                compiled.audit(&out.chains, out.diagnostics.whitebox_schur_eliminated > 0)
            };
            match audit {
                Ok(()) => {
                    let diag = &mut out.diagnostics;
                    diag.compiled_density_active = true;
                    diag.oracle_evals = compiled.checks() + compiled.hvp_evals();
                    diag.total_evals += compiled.check_evals();
                    diag.max_evals = cfg.max_evals as u64;
                    diag.total_seconds = clock.elapsed();
                    if compiled.overruled() > 0 {
                        diag.notes.push(format!(
                            "The target's gradient contradicts finite differences of its own \
                             log-density at {} compared points; the compiled gradient agrees \
                             with them",
                            compiled.overruled()
                        ));
                    }
                    return out;
                }
                Err(e) => {
                    discarded = Some(out);
                    format!("Compiled density discarded after sampling: {e}")
                }
            }
        }
        (Ok(()), None) => "Compiled density not used: no evaluations left".to_owned(),
        (Err(e), _) => format!("Compiled density not used: {e}"),
    };
    // The lift is wrong somewhere, so the certificates of the graph are not to be trusted either.
    let sampled = discarded.as_ref().map_or(0, |o| o.diagnostics.total_evals);
    let spent = sampled + compiled.check_evals();
    let mut out = match (remaining_cfg(spent), discarded) {
        (None, Some(mut out)) => {
            out.chains.clear();
            out.log_weights = None;
            out.integral_estimate = None;
            out.abstained = true;
            out.abstain_reason = Some(format!("{rejected}; no evaluations left to repeat the run"));
            out.diagnostics.total_evals = 0;
            out
        }
        // An affordable budget is never used up by certification alone.
        (left, _) => run_on_target(&target, None, left.as_ref().unwrap_or(cfg), clock),
    };
    let diag = &mut out.diagnostics;
    diag.oracle_evals = diag.total_evals + compiled.checks() + compiled.hvp_evals();
    diag.total_evals += spent;
    diag.max_evals = cfg.max_evals as u64;
    diag.notes.push(rejected);
    out
}

/// Run every layer on `target`, timed from `clock`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_on_target<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &V06RunConfig,
    clock: Stopwatch,
) -> V06RunOutput {
    let d = target.dim();
    let n = cfg.draws_per_chain.max(2);

    let mut diag = V06Diagnostics {
        cascade_version: "0.7.2".to_owned(),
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
                // Check budget affordability BEFORE spending all metered setup probe evaluations
                // so tiny caps (`max_evals = 1..7`) are never exceeded during Schur setup.
                let probe_cost: u64 = if block.diag_prec_exprs.is_some() {
                    SchurCollapsedTarget::<T>::symbolic_diag_probe_cost(block.elim_coords.len())
                } else {
                    0
                };
                let min_lift_cost: u64 = if block.diag_prec_exprs.is_some() {
                    1
                } else {
                    1 + (block.n_colors as u64)
                };
                let min_lift_reserve = (cfg.n_chains.max(1) as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(min_lift_cost);
                let can_afford_setup = cfg.max_evals == 0
                    || (cfg.max_evals as u64)
                        >= probe_cost
                            .saturating_add(min_lift_reserve)
                            .saturating_add(2);
                let mut sym_active = false;
                let mut sym_probe_failed = false;
                if can_afford_setup && let Some(exprs) = block.diag_prec_exprs.clone() {
                    let pre_probe_faults = inner_counter.n_faults();
                    let (verified, _probe_evals) = schur.try_enable_symbolic_diag_prec(exprs);
                    let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                    sym_active = verified && !probe_faulted;
                    sym_probe_failed = !sym_active;
                }
                if !can_afford_setup {
                    diag.notes.push(
                        "Layer-2 Schur skipped before setup probes: insufficient evaluation budget"
                            .to_owned(),
                    );
                } else if sym_probe_failed {
                    diag.notes.push(
                        "Layer-2 Schur skipped: symbolic diagonal precision probe failed; refusing unreliable secant route"
                            .to_owned(),
                    );
                }
                // Only commit to Schur when setup was affordable, symbolic diagonal precision
                // verified (2 grads/step), OR no symbolic probe failed and there are 0 precision
                // parents (constant H_WW).
                let probe_evals_used = inner_counter.total();
                if can_afford_setup
                    && (sym_active
                        || (!sym_probe_failed && block.prec_parent_core_indices.is_empty()))
                {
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

                        let pre_schur_faults = inner_counter.n_faults();
                        let (core_chains, log_weights, abstain_reason, mut schur_diag) =
                            run_v06_core(
                                &schur,
                                cfg,
                                &schur_budget,
                                Some(&inner_counter),
                                clock,
                                schur_diag,
                            );
                        let core_faults = inner_counter.n_faults().saturating_sub(pre_schur_faults);
                        if schur.stationarity_failures() > 0
                            || schur.recovery_failures() > 0
                            || core_faults > 0
                        {
                            diag.notes.push(format!(
                                "Layer-2 Schur aborted after {} stationarity, {} recovery, and {} oracle fault(s); falling back",
                                schur.stationarity_failures(),
                                schur.recovery_failures(),
                                core_faults
                            ));
                        } else {
                            let mut chains = Vec::new();
                            let mut effective_abstain_reason = abstain_reason;
                            if effective_abstain_reason.is_none() {
                                let max_lift_evals = if cfg.max_evals == 0 {
                                    u64::MAX
                                } else {
                                    (cfg.max_evals as u64).saturating_sub(inner_counter.total())
                                };
                                match lift_schur_chains(
                                    &schur,
                                    &peeled_for_schur,
                                    &core_chains,
                                    cfg,
                                    max_lift_evals,
                                    lift_cost,
                                ) {
                                    Ok(lifted) => chains = lifted,
                                    Err(msg) => {
                                        schur_diag.notes.push(msg.clone());
                                        effective_abstain_reason = Some(msg);
                                    }
                                }
                            }
                            let mut abstained = effective_abstain_reason.is_some()
                                || chains.is_empty()
                                || chains.iter().any(|ch| ch.len() < 2);
                            let mut integral_estimate = if abstained {
                                None
                            } else {
                                let ie_rem_inner = if cfg.max_evals == 0 {
                                    u64::MAX
                                } else {
                                    (cfg.max_evals as u64).saturating_sub(inner_counter.total())
                                };
                                maybe_run_schur_integral_estimate(
                                    &schur,
                                    &peeled_for_schur,
                                    &core_chains,
                                    cfg,
                                    ie_rem_inner,
                                    evals_per_core.saturating_add(lift_cost),
                                    &mut schur_diag,
                                )
                            };
                            // Also guard against silent zero-weighting if a secant/recovery,
                            // stationarity, or Counted oracle fault occurred during lifting or
                            // RQMC integral estimation.
                            let post_faults =
                                inner_counter.n_faults().saturating_sub(pre_schur_faults);
                            if !abstained
                                && (schur.stationarity_failures() > 0
                                    || schur.recovery_failures() > 0
                                    || post_faults > 0)
                            {
                                let msg = format!(
                                    "Layer-2 Schur aborted after {} stationarity, {} recovery, and {} oracle fault(s) during post-sampling stage",
                                    schur.stationarity_failures(),
                                    schur.recovery_failures(),
                                    post_faults
                                );
                                schur_diag.notes.push(msg.clone());
                                effective_abstain_reason = Some(msg);
                                chains.clear();
                                integral_estimate = None;
                                abstained = true;
                            } else if let Some(ref summary) = integral_estimate {
                                schur_diag.notes.push(format!(
                                    "IntegralEstimate (Schur orig-coord {}D) RQMC+antithetic: logZ={:.3}±{:.3} abs={} kish={:.1} khat={:.3} alpha={:.3}",
                                    d,
                                    summary.log_z_hat,
                                    summary.log_z_mcse,
                                    summary.is_absolute_evidence,
                                    summary.kish_ess,
                                    summary.psis_khat,
                                    summary.defensive_alpha
                                ));
                            }
                            let true_total_evals = inner_counter.total();
                            schur_diag.warmup_evals = schur_diag.warmup_evals.min(true_total_evals);
                            schur_diag.total_evals = true_total_evals;
                            schur_diag.sampling_evals =
                                true_total_evals.saturating_sub(schur_diag.warmup_evals);
                            schur_diag.total_seconds = clock.elapsed();
                            schur_diag.sampling_seconds =
                                (schur_diag.total_seconds - schur_diag.warmup_seconds).max(0.0);
                            schur_diag.n_chains = chains.len();
                            schur_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                            return V06RunOutput {
                                chains,
                                log_weights: if abstained { None } else { log_weights },
                                integral_estimate,
                                abstained,
                                abstain_reason: effective_abstain_reason,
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

        // Pass 2b candidate: certified Woodbury low-rank regression collapse (`N < P <= 256`)
        // when no 1-color diagonal Schur block already activated.
        if cfg.enable_whitebox_schur
            && let Some(wb) = select_woodbury_block(mg)
        {
            let wb_cert_valid = peeled_for_schur.has_affine_peel()
                || !(wb.requires_affine_peel
                    || mg.requires_affine_peel
                    || mg.affine_peel.is_some());
            if !wb_cert_valid {
                diag.notes.push(
                    "Layer-2 Woodbury certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else {
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                if let Some(wb_target) =
                    WoodburyCollapsedTarget::from_model_block(&counted_peeled, d, wb)
                {
                    let probe_cost = SchurCollapsedTarget::<T>::symbolic_diag_probe_cost(wb.p_dim);
                    let lift_cost: u64 = 1;
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let spent_before = inner_counter.total();
                    let can_afford_setup = cfg.max_evals == 0
                        || (cfg.max_evals as u64)
                            >= spent_before
                                .saturating_add(probe_cost)
                                .saturating_add(lift_reserve)
                                .saturating_add(2);
                    if !can_afford_setup {
                        diag.notes.push(
                            "Layer-2 Woodbury skipped before setup probes: insufficient evaluation budget"
                                .to_owned(),
                        );
                    } else {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = wb_target.try_verify_probes();
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        if !verified || probe_faulted {
                            diag.notes.push(
                                "Layer-2 Woodbury skipped: precision probe verification failed; falling back"
                                    .to_owned(),
                            );
                        } else {
                            let evals_per_core: u64 = 2;
                            let probe_evals_used = inner_counter.total();
                            let wb_cap = if cfg.max_evals == 0 {
                                u64::MAX
                            } else {
                                let avail = (cfg.max_evals as u64)
                                    .saturating_sub(probe_evals_used)
                                    .saturating_sub(lift_reserve);
                                let ie_reserve =
                                    if cfg.output_contract == OutputContract::IntegralEstimate {
                                        (avail / 5).min(4_096)
                                    } else {
                                        0
                                    };
                                avail.saturating_sub(ie_reserve) / evals_per_core
                            };
                            if wb_cap >= 1 {
                                let wb_budget = EvalBudget::new(wb_cap);
                                let mut wb_diag = diag.clone();
                                wb_diag.whitebox_active = true;
                                wb_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                                wb_diag.whitebox_schur_eliminated = wb.p_dim;
                                wb_diag.whitebox_schur_hvp_colors = 0;
                                wb_diag.notes.push(format!(
                                    "Layer-2 Woodbury collapse active: n={} p={} core={} peeled={}",
                                    wb.n_obs,
                                    wb.p_dim,
                                    wb.core_coords.len(),
                                    peeled_for_schur.has_affine_peel()
                                ));

                                let pre_wb_faults = inner_counter.n_faults();
                                let (core_chains, log_weights, abstain_reason, mut wb_diag) =
                                    run_v06_core(
                                        &wb_target,
                                        cfg,
                                        &wb_budget,
                                        Some(&inner_counter),
                                        clock,
                                        wb_diag,
                                    );
                                let core_faults =
                                    inner_counter.n_faults().saturating_sub(pre_wb_faults);
                                if wb_target.stationarity_failures() > 0
                                    || wb_target.recovery_failures() > 0
                                    || core_faults > 0
                                {
                                    diag.notes.push(format!(
                                        "Layer-2 Woodbury aborted after {} stationarity, {} recovery, and {} oracle fault(s); falling back",
                                        wb_target.stationarity_failures(),
                                        wb_target.recovery_failures(),
                                        core_faults
                                    ));
                                } else {
                                    let mut chains = Vec::new();
                                    let mut effective_abstain_reason = abstain_reason;
                                    if effective_abstain_reason.is_none() {
                                        let max_lift_evals = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(inner_counter.total())
                                        };
                                        match lift_collapsed_chains(
                                            "Woodbury",
                                            |u_core, rng| wb_target.lift_draw(u_core, rng),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            max_lift_evals,
                                            lift_cost,
                                        ) {
                                            Ok(lifted) => chains = lifted,
                                            Err(msg) => {
                                                wb_diag.notes.push(msg.clone());
                                                effective_abstain_reason = Some(msg);
                                            }
                                        }
                                    }
                                    let mut abstained = effective_abstain_reason.is_some()
                                        || chains.is_empty()
                                        || chains.iter().any(|ch| ch.len() < 2);
                                    let mut integral_estimate = if abstained {
                                        None
                                    } else {
                                        let ie_rem_inner = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(inner_counter.total())
                                        };
                                        maybe_run_woodbury_integral_estimate(
                                            &wb_target,
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            ie_rem_inner,
                                            evals_per_core.saturating_add(lift_cost),
                                            &mut wb_diag,
                                        )
                                    };
                                    let post_faults =
                                        inner_counter.n_faults().saturating_sub(pre_wb_faults);
                                    if !abstained
                                        && (wb_target.stationarity_failures() > 0
                                            || wb_target.recovery_failures() > 0
                                            || post_faults > 0)
                                    {
                                        let msg = format!(
                                            "Layer-2 Woodbury aborted after {} stationarity, {} recovery, and {} oracle fault(s) during post-sampling stage",
                                            wb_target.stationarity_failures(),
                                            wb_target.recovery_failures(),
                                            post_faults
                                        );
                                        wb_diag.notes.push(msg.clone());
                                        effective_abstain_reason = Some(msg);
                                        chains.clear();
                                        integral_estimate = None;
                                        abstained = true;
                                    } else if let Some(ref summary) = integral_estimate {
                                        wb_diag.notes.push(format!(
                                            "IntegralEstimate (Woodbury orig-coord {}D) RQMC+antithetic: logZ={:.3}±{:.3} abs={} kish={:.1} khat={:.3} alpha={:.3}",
                                            d,
                                            summary.log_z_hat,
                                            summary.log_z_mcse,
                                            summary.is_absolute_evidence,
                                            summary.kish_ess,
                                            summary.psis_khat,
                                            summary.defensive_alpha
                                        ));
                                    }
                                    let true_total_evals = inner_counter.total();
                                    wb_diag.warmup_evals =
                                        wb_diag.warmup_evals.min(true_total_evals);
                                    wb_diag.total_evals = true_total_evals;
                                    wb_diag.sampling_evals =
                                        true_total_evals.saturating_sub(wb_diag.warmup_evals);
                                    wb_diag.total_seconds = clock.elapsed();
                                    wb_diag.sampling_seconds =
                                        (wb_diag.total_seconds - wb_diag.warmup_seconds).max(0.0);
                                    wb_diag.n_chains = chains.len();
                                    wb_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                                    return V06RunOutput {
                                        chains,
                                        log_weights: if abstained { None } else { log_weights },
                                        integral_estimate,
                                        abstained,
                                        abstain_reason: effective_abstain_reason,
                                        diagnostics: wb_diag,
                                    };
                                }
                            } else {
                                diag.notes.push(
                                    "Layer-2 Woodbury skipped: insufficient remaining budget after probe & lift reserve"
                                        .to_owned(),
                                );
                            }
                        }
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
        let mut pulled = StructuralPulledTarget::from_model_graph(
            target,
            mg,
            cfg.enable_whitebox_peel,
            cfg.enable_whitebox_funnel,
        );
        let uniform_plates = if pulled.has_affine_peel() || !mg.requires_affine_peel {
            select_uniform_plate_blocks(mg, d)
        } else {
            None
        };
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
            // Automatic Stage-1 partial recentering is disabled pending a held-out deployment gate:
            // sqrt(var_v / var_g) spuriously re-centered collinear/heavy-tailed coordinates on
            // Horseshoe and BNN targets. `StructuralPulledTarget::set_alpha` / `remap_alpha` /
            // `fit_partial_centering_alpha` remain intact for explicit callers and tests.
            let recenter: Option<Stage1RecenterFn<StructuralPulledTarget<'_, T>>> = None;
            let (v_chains, log_weights, abstain_reason, mut diag) = run_v06_core_mut(
                &mut pulled,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                recenter,
                diag,
            );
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
        if uniform_plates.is_some() {
            let mut wrapped = RefTarget(target);
            let (chains, log_weights, abstain_reason, mut diag) = run_v06_core_mut(
                &mut wrapped,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                None,
                diag,
            );
            let ie_rem = if cfg.max_evals == 0 {
                4_096
            } else {
                budget.remaining()
            };
            let integral_estimate =
                maybe_run_integral_estimate(target, &chains, cfg, ie_rem, &mut diag);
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
    let counter = EvalCounter::new();
    let counted = Counted::new(target, &counter);
    let result = run_integral_estimate(&counted, &pilot, cfg.output_contract, cfg.seed, ie_budget);
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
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
    let counter = EvalCounter::new();
    let result = run_integral_estimate_mapped(
        &Counted::new(pulled, &counter),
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
    );
    // A failed estimate has used evaluations as well.
    diag.total_evals = diag.total_evals.saturating_add(counter.total());
    match result {
        Ok(summary) => {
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

/// Run `IntegralEstimate` under Woodbury collapse using exact Rao-Blackwellized conditional
/// moments `E[z | u_core]` and `E[z_j^2 | u_core]` in full original `D`-dimensional coordinates.
fn maybe_run_woodbury_integral_estimate<T: Target + Sync>(
    wb: &WoodburyCollapsedTarget<'_, T>,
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
    let spec = wb.spec();
    let d = spec.total_dim;
    let b = spec.elim_dim();
    match run_integral_estimate_mapped(
        wb,
        &pilot,
        cfg.output_contract,
        cfg.seed,
        ie_budget,
        d,
        |u_core| {
            let (mean_u, cov_w) = wb.conditional_full_moments(u_core).ok_or_else(|| {
                VNextError::Numerical("woodbury conditional moments failed".into())
            })?;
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
        Ok(summary) => Some(summary),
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
        Ok(summary) => Some(summary),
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

    /// Equal mixture of Gaussians `N(m_k, diag s_k^2)`.
    struct GaussianMixture(Vec<(Vec<f64>, Vec<f64>)>);

    impl Target for GaussianMixture {
        fn dim(&self) -> usize {
            self.0[0].0.len()
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            let mut g = vec![0.0; x.len()];
            self.log_density_grad(x, &mut g)
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let logs: Vec<f64> = self
                .0
                .iter()
                .map(|(m, s)| {
                    let z = x.iter().zip(m).zip(s).map(|((x, m), s)| (x - m) / s);
                    -0.5 * z.map(|z| z * z).sum::<f64>() - s.iter().map(|s| s.ln()).sum::<f64>()
                })
                .collect();
            let top = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = logs.iter().map(|l| (l - top).exp()).sum();
            grad.fill(0.0);
            for ((m, s), l) in self.0.iter().zip(&logs) {
                let share = (l - top).exp() / total;
                for i in 0..x.len() {
                    grad[i] -= share * (x[i] - m[i]) / (s[i] * s[i]);
                }
            }
            top + total.ln()
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    fn run_mixture(parts: &[(&[f64], &[f64])], enable_symmetry: bool) -> V06RunOutput {
        let parts = parts.iter().map(|(m, s)| (m.to_vec(), s.to_vec()));
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            enable_symmetry,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&GaussianMixture(parts.collect()), &cfg);
        assert!(!out.abstained);
        out
    }

    /// Share of each chain where `hit` holds.
    fn shares(out: &V06RunOutput, hit: impl Fn(&[f64]) -> bool) -> Vec<f64> {
        let share = |c: &Vec<Vec<f64>>| c.iter().filter(|x| hit(x)).count() as f64 / c.len() as f64;
        out.chains.iter().map(share).collect()
    }

    #[test]
    fn v06_samples_one_of_two_mirrored_basins_and_spreads_the_draws() {
        let target = SymmetricBimodal { dim: 4, shift: 5.0 };
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&target, &cfg);
        assert!(!out.abstained);
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::AdaptiveWalnuts));
        assert_eq!(out.diagnostics.n_basins_effective, 1);
        assert!(out.diagnostics.symmetry_spread);
        for share in shares(&out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        // Without it, the basins are two.
        let cfg = V06RunConfig {
            enable_symmetry: false,
            ..cfg
        };
        let out = run_cascade_v06(&target, &cfg);
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::MultiChartBridge));
        assert!(out.diagnostics.n_basins_effective >= 2);
    }

    /// Two components with a location and a scale each, as in a mixture model: exchanging the
    /// labels exchanges the coordinates in pairs.
    #[test]
    fn v06_covers_both_labellings_of_a_mixture() {
        let out = run_mixture(
            &[
                (&[-4.0, 4.0, 1.0, 2.5], &[0.4, 0.6, 0.2, 0.3]),
                (&[4.0, -4.0, 2.5, 1.0], &[0.6, 0.4, 0.3, 0.2]),
            ],
            true,
        );
        assert_eq!(out.diagnostics.kernel, Some(V06Kernel::AdaptiveWalnuts));
        for share in shares(&out, |x| x[0] > 0.0) {
            assert!((share - 0.5).abs() < 0.1, "{share}");
        }
        // A labelling is exchanged as a whole.
        let whole = |x: &[f64]| (x[0] > 0.0) == (x[1] < 0.0) && (x[0] > 0.0) == (x[2] > x[3]);
        assert!(shares(&out, whole).iter().all(|&s| s > 0.99));
    }

    #[test]
    fn v06_keeps_basins_that_no_symmetry_relates() {
        let parts: [(&[f64], &[f64]); 2] = [
            (&[5.0, 1.0, 0.0], &[1.0, 0.8, 1.2]),
            (&[-5.0, -1.0, 2.0], &[0.8, 1.2, 1.0]),
        ];
        let with = run_mixture(&parts, true);
        assert_eq!(with.diagnostics.kernel, Some(V06Kernel::MultiChartBridge));
        assert_eq!(with.diagnostics.n_basins_effective, 2);
        assert!(!with.diagnostics.symmetry_spread);
        assert_eq!(with.chains, run_mixture(&parts, false).chains);
    }

    /// A basin of its own mirror image, and one that has another. Two thirds of the mass lie in
    /// the pair, although the draws may come from one of its copies only.
    #[test]
    fn v06_weighs_basins_with_all_their_copies() {
        for seed in [1, 2, 7] {
            let parts = [[0.0, -7.0], [6.0, 4.0], [-6.0, 4.0]];
            let parts = parts.iter().map(|m| (m.to_vec(), vec![0.7; 2])).collect();
            let cfg = V06RunConfig {
                n_chains: 2,
                draws_per_chain: 500,
                seed,
                parallel_chains: false,
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(&GaussianMixture(parts), &cfg);
            assert!(out.diagnostics.symmetry_spread);
            let (up, right) = (shares(&out, |x| x[1] > 0.0), shares(&out, |x| x[0] > 3.0));
            for (up, right) in up.iter().zip(&right) {
                assert!((up - 2.0 / 3.0).abs() < 0.07, "{seed}: {up}");
                assert!((right - 1.0 / 3.0).abs() < 0.07, "{seed}: {right}");
            }
        }
    }

    /// A tilt that hides near the mirror axis, and a constant of a size that would hide it anywhere.
    #[test]
    fn v06_ignores_the_additive_constant() {
        struct Tilted(f64);
        impl Target for Tilted {
            fn dim(&self) -> usize {
                1
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.log_density_grad(x, &mut [0.0])
            }
            fn log_density_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
                let (a, t) = (x[0], (1e6 * x[0].powi(3)).tanh());
                g[0] = -a.powi(3) + 4.0 * a + 3e6 * a * a * (1.0 - t * t);
                -0.25 * (a * a - 4.0).powi(2) + t + self.0
            }
            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }
        for constant in [0.0, -1e9] {
            let cfg = V06RunConfig {
                n_chains: 2,
                draws_per_chain: 400,
                seed: 7,
                parallel_chains: false,
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(&Tilted(constant), &cfg);
            assert!(!out.diagnostics.symmetry_spread);
            // e / (e + 1/e)
            for share in shares(&out, |x| x[0] > 0.0) {
                assert!((share - 0.88).abs() < 0.06, "{constant}: {share}");
            }
        }
    }

    /// Even in the first coordinate up to 2.5, but not beyond, which a few points miss.
    struct AlmostEven;

    impl Target for AlmostEven {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            self.log_density_grad(x, &mut [0.0; 2])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let past = (x[0] - 2.5).max(0.0);
            let r = (1.0 + x[0] * x[0]).sqrt();
            grad[0] = -x[0] / r - 6.0 * past * past;
            grad[1] = 1.0 - x[1];
            -r - 0.5 * (x[1] - 1.0).powi(2) - 2.0 * past.powi(3)
        }
        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    #[test]
    fn v06_repeats_the_run_if_the_draws_refute_a_symmetry() {
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 400,
            seed: 7,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&AlmostEven, &cfg);
        let note = |s: &str| out.diagnostics.notes.iter().any(|n| n.contains(s));
        assert!(note("repeated without it"), "{:?}", out.diagnostics.notes);
        assert!(!out.abstained && !out.diagnostics.symmetry_spread);
        assert!(out.diagnostics.symmetry_ln_order == 0.0 && out.diagnostics.symmetry_evals == 0);
        assert_eq!(out.draws_per_chain(), 400);
        let (low, high) = (|x: &[f64]| x[0] < -3.0, |x: &[f64]| x[0] > 3.0);
        let total = |v: Vec<f64>| v.iter().sum::<f64>();
        assert!(total(shares(&out, low)) > total(shares(&out, high)));
    }

    /// Two kinds of basin, each with a mirror image: neither kind may be lost.
    #[test]
    fn v06_folds_only_the_copies() {
        let out = run_mixture(
            &[
                (&[6.0, 0.0], &[1.0, 1.0]),
                (&[-6.0, 0.0], &[1.0, 1.0]),
                (&[6.0, 9.0], &[1.0, 1.0]),
                (&[-6.0, 9.0], &[1.0, 1.0]),
            ],
            true,
        );
        assert_eq!(out.diagnostics.n_basins_effective, 2);
        let chain_mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
        for hit in [|x: &[f64]| x[0] > 0.0, |x: &[f64]| x[1] > 4.5] {
            let share = chain_mean(shares(&out, hit));
            assert!((share - 0.5).abs() < 0.12, "{share}");
        }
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

    #[test]
    fn adversarial_schur_lift_failure_abstains_instead_of_dropping_draws() {
        use core::sync::atomic::AtomicUsize;

        let base = CenteredFunnel { k: 4 };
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
        // Baseline run establishes the exact total evaluation count (including the 40 final lifts).
        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IndependentBatch,
            // The fault is injected by call number on the target itself, so the sampler has to
            // run on it; a compiled density would replace nearly all of those calls.
            enable_compiled_density: false,
            ..V06RunConfig::default()
        };
        let ib_ok = run_cascade_v06_with_model(&base, Some(&mg), &cfg);
        assert!(!ib_ok.abstained);
        assert_eq!(ib_ok.diagnostics.whitebox_schur_eliminated, 4);
        assert_eq!(ib_ok.n_chains(), 2);
        assert_eq!(ib_ok.draws_per_chain(), 20);
        let ib_total = ib_ok.diagnostics.total_evals as usize;
        assert!(ib_total > 40);

        // Wrapper that fails strictly during the production Schur lift phase (leaving >= 2 draws
        // per chain if failed lifts were silently dropped).
        struct FailLiftAt {
            inner: CenteredFunnel,
            calls: AtomicUsize,
            fail_call: usize,
        }
        impl Target for FailLiftAt {
            fn dim(&self) -> usize {
                self.inner.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.log_density(x)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let idx = self.calls.fetch_add(1, Ordering::Relaxed);
                if idx == self.fail_call {
                    grad.fill(f64::NAN);
                    return f64::NEG_INFINITY;
                }
                self.inner.log_density_grad(x, grad)
            }
        }

        // Fail 10th-from-last call (strictly inside the 40-draw lift loop).
        let failing = FailLiftAt {
            inner: CenteredFunnel { k: 4 },
            calls: AtomicUsize::new(0),
            fail_call: ib_total - 10,
        };
        let fail_out = run_cascade_v06_with_model(&failing, Some(&mg), &cfg);
        assert!(
            fail_out.abstained,
            "lift failure must abstain rather than silently dropping a draw"
        );
        assert!(
            fail_out
                .abstain_reason
                .as_deref()
                .is_some_and(|r| r.contains("conditional lift failed")),
            "unexpected abstain_reason: {:?}",
            fail_out.abstain_reason
        );
        assert_eq!(fail_out.chains.len(), 0);
        assert_eq!(fail_out.diagnostics.n_chains, 0);
        assert_eq!(fail_out.diagnostics.draws_per_chain, 0);
        assert!(fail_out.integral_estimate.is_none());
    }

    #[test]
    fn adversarial_huge_mean_shift_never_silently_truncates_core_marginal() {
        // Astra follow-up finding #1: u ~ N(0, 1), w_i | u ~ N(2^33 * u^2, 1), i = 1..=4.
        // The true marginal on u is standard normal. Previously, failed symbolic verification
        // still admitted ExactSecant (0 precision parents), and the secant guard returned -inf
        // without incrementing stationarity_failures, silently truncating |u| <= 0.22897.
        struct HugeQuadraticMeanShift;
        impl HugeQuadraticMeanShift {
            const SCALE: f64 = (1_u64 << 33) as f64;
        }
        impl Target for HugeQuadraticMeanShift {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let mu = Self::SCALE * u * u;
                let dmu = 2.0 * Self::SCALE * u;
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 1..5 {
                    let r = x[i] - mu;
                    lp -= 0.5 * r * r;
                    gu += r * dmu;
                    grad[i] = -r;
                }
                grad[0] = gu;
                lp
            }
        }

        let mut g = FactorGraph::new();
        let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
        let u0 = g.var(blk, 0);
        g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
            .unwrap();
        let mu = Expr::c(HugeQuadraticMeanShift::SCALE) * u0.clone() * u0;
        for j in 1..=4 {
            g.add_factor(
                format!("child_{j}"),
                FactorKind::Normal,
                &[g.var(blk, j), mu.clone(), Expr::c(1.0)],
            )
            .unwrap();
        }
        let mg = ModelGraph::from_factor_graph("test", g);
        assert_eq!(mg.schur_blocks.len(), 1);
        assert_eq!(mg.schur_blocks[0].prec_parent_core_indices.len(), 0);

        let cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 100,
            seed: 11,
            parallel_chains: false,
            // Keep Schur on the target; its values are too large to certify a lift.
            enable_compiled_density: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06_with_model(&HugeQuadraticMeanShift, Some(&mg), &cfg);
        assert_eq!(
            out.diagnostics.whitebox_schur_eliminated, 0,
            "failed symbolic probe must refuse to admit the unreliable secant route"
        );
        assert!(
            out.diagnostics
                .notes
                .iter()
                .any(|n| n.contains("refusing unreliable secant route")),
            "expected refusal note, got: {:?}",
            out.diagnostics.notes
        );

        // Even when `diag_prec_exprs` is absent (no setup probe), a runtime secant rejection
        // MUST record recovery_failures and abort Schur rather than silently truncating |u|.
        let mut mg_no_sym = mg;
        mg_no_sym.schur_blocks[0].diag_prec_exprs = None;
        let out_no_sym =
            run_cascade_v06_with_model(&HugeQuadraticMeanShift, Some(&mg_no_sym), &cfg);
        assert_eq!(
            out_no_sym.diagnostics.whitebox_schur_eliminated, 0,
            "runtime secant recovery failure must abort Schur rather than silently truncating"
        );
        assert!(
            out_no_sym
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("Layer-2 Schur aborted after")),
            "expected recovery-failure fallback note, got: {:?}",
            out_no_sym.diagnostics.notes
        );
    }

    #[test]
    fn adversarial_symbolic_precision_overflow_never_silently_truncates() {
        // Astra re-audit blocker: u ~ N(0, 1), w_i | u ~ N(0, exp(s(u))^2), i = 1..=4 with
        // s(u) = -400 / (1 + exp(10 * (u + shift))). Tests both:
        //   - `raw_nan_grad = true`: `grad[i] = -w * inv_var` gives `0.0 * inf = NaN`, caught by
        //     `Counted::log_density_grad` via `inner_counter.n_faults()`.
        //   - `raw_nan_grad = false`: zero-guarded `grad[i] = 0.0` at `w = 0`, caught directly
        //     by `eval_symbolic_diag_fast` via `schur.recovery_failures()`.
        struct SymbolicOverflowTarget {
            shift: f64,
            slope: f64,
            raw_nan_grad: bool,
        }
        impl SymbolicOverflowTarget {
            fn log_std_and_deriv(&self, u: f64) -> (f64, f64) {
                let z = self.slope * (u + self.shift);
                let ez = z.exp();
                let denom = 1.0 + ez;
                let s = -400.0 / denom;
                let ds = if ez.is_finite() {
                    400.0 * self.slope * ez / (denom * denom)
                } else {
                    0.0
                };
                (s, ds)
            }
        }
        impl Target for SymbolicOverflowTarget {
            fn dim(&self) -> usize {
                5
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = [0.0; 5];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let u = x[0];
                let (s, ds) = self.log_std_and_deriv(u);
                let inv_var = (-2.0 * s).exp();
                let mut lp = -0.5 * u * u;
                let mut gu = -u;
                for i in 1..5 {
                    let w = x[i];
                    let q = if w == 0.0 { 0.0 } else { w * w * inv_var };
                    lp += -0.5 * q - s;
                    gu += (q - 1.0) * ds;
                    grad[i] = if !self.raw_nan_grad && w == 0.0 {
                        0.0
                    } else {
                        -w * inv_var
                    };
                }
                grad[0] = gu;
                lp
            }
        }

        let build_mg = |shift: f64, slope: f64| {
            let mut g = FactorGraph::new();
            let blk = g.add_block("u", VarType::Continuous, &[5], false).unwrap();
            let u0 = g.var(blk, 0);
            g.add_factor("p0", FactorKind::StdNormal, core::slice::from_ref(&u0))
                .unwrap();
            let z = Expr::c(slope) * (u0 + Expr::c(shift));
            let s = Expr::c(-400.0) / (Expr::c(1.0) + Expr::exp(z));
            let sigma = Expr::exp(s);
            for j in 1..=4 {
                g.add_factor(
                    format!("child_{j}"),
                    FactorKind::Normal,
                    &[g.var(blk, j), Expr::c(0.0), sigma.clone()],
                )
                .unwrap();
            }
            let mg = ModelGraph::from_factor_graph("sym_overflow", g);
            assert_eq!(mg.schur_blocks.len(), 1);
            assert!(mg.schur_blocks[0].diag_prec_exprs.is_some());
            mg
        };

        // Case 1 (shift = 1.0, slope = 10.0, exact Astra reproducer): overflow occurs around
        // u < -1.20627. Must abort Schur for BOTH raw `0*inf=NaN` gradients (Counted fault)
        // and zero-guarded gradients (symbolic recovery failure) under both output contracts.
        let mg_core = build_mg(1.0, 10.0);
        for raw_nan_grad in [true, false] {
            let target_core = SymbolicOverflowTarget {
                shift: 1.0,
                slope: 10.0,
                raw_nan_grad,
            };
            for contract in [
                OutputContract::IndependentBatch,
                OutputContract::IntegralEstimate,
            ] {
                let cfg = V06RunConfig {
                    n_chains: 2,
                    draws_per_chain: 100,
                    seed: 11,
                    parallel_chains: false,
                    output_contract: contract,
                    // Keep Schur on the target; its values are too large to certify a lift.
                    enable_compiled_density: false,
                    ..V06RunConfig::default()
                };
                let out = run_cascade_v06_with_model(&target_core, Some(&mg_core), &cfg);
                assert_eq!(
                    out.diagnostics.whitebox_schur_eliminated, 0,
                    "symbolic precision overflow (raw_nan_grad={raw_nan_grad}, {contract:?}) must abort Schur"
                );
                assert!(
                    out.diagnostics
                        .notes
                        .iter()
                        .any(|n| n.contains("Layer-2 Schur aborted after")),
                    "expected Schur abort note (raw_nan_grad={raw_nan_grad}, {contract:?}), got: {:?}",
                    out.diagnostics.notes
                );
            }
        }

        // Case 2: Deterministically inject a Counted oracle NaN-gradient fault strictly during
        // the post-sampling IntegralEstimate stage (after core sampling and conditional lifts
        // have succeeded with Schur active). Verify that the post-estimation guard abstains,
        // clears chains and integral_estimate, and omits the misleading logZ success note.
        struct DelayedFaultTarget {
            inner: CenteredFunnel,
            calls: AtomicU64,
            fault_at: u64,
        }
        impl Target for DelayedFaultTarget {
            fn dim(&self) -> usize {
                self.inner.dim()
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.inner.log_density(x)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                let lp = self.inner.log_density_grad(x, grad);
                if n == self.fault_at {
                    grad[1] = f64::NAN;
                }
                lp
            }
        }
        let mut g_ie = FactorGraph::new();
        let blk_ie = g_ie
            .add_block("u", VarType::Continuous, &[5], false)
            .unwrap();
        let lt_ie = g_ie.var(blk_ie, 0);
        g_ie.add_factor(
            "prior_lt",
            FactorKind::StdNormal,
            core::slice::from_ref(&lt_ie),
        )
        .unwrap();
        for j in 1..=4 {
            g_ie.add_factor(
                format!("x_{j}"),
                FactorKind::Normal,
                &[g_ie.var(blk_ie, j), Expr::c(0.0), Expr::exp(lt_ie.clone())],
            )
            .unwrap();
        }
        let mg_ie = ModelGraph::from_factor_graph("delayed_fault_funnel", g_ie);
        let baseline_cfg = V06RunConfig {
            n_chains: 2,
            draws_per_chain: 20,
            seed: 11,
            parallel_chains: false,
            output_contract: OutputContract::IndependentBatch,
            // The fault is injected by call number on the target itself, so the sampler has to
            // run on it; a compiled density would replace nearly all of those calls.
            enable_compiled_density: false,
            ..V06RunConfig::default()
        };
        let baseline_out = run_cascade_v06_with_model(
            &DelayedFaultTarget {
                inner: CenteredFunnel { k: 4 },
                calls: AtomicU64::new(0),
                fault_at: u64::MAX,
            },
            Some(&mg_ie),
            &baseline_cfg,
        );
        assert_eq!(baseline_out.diagnostics.whitebox_schur_eliminated, 4);
        assert!(!baseline_out.abstained);

        let ie_cfg = V06RunConfig {
            output_contract: OutputContract::IntegralEstimate,
            ..baseline_cfg
        };
        let out_ie = run_cascade_v06_with_model(
            &DelayedFaultTarget {
                inner: CenteredFunnel { k: 4 },
                calls: AtomicU64::new(0),
                fault_at: baseline_out.diagnostics.total_evals + 5,
            },
            Some(&mg_ie),
            &ie_cfg,
        );
        assert_eq!(
            out_ie.diagnostics.whitebox_schur_eliminated, 4,
            "delayed fault must trigger during integral-estimation stage with Schur active (notes={:?})",
            out_ie.diagnostics.notes
        );
        assert!(
            out_ie.abstained,
            "integral-stage symbolic overflow must abstain rather than return biased logZ"
        );
        assert!(out_ie.integral_estimate.is_none());
        assert_eq!(out_ie.chains.len(), 0);
        assert!(
            !out_ie
                .diagnostics
                .notes
                .iter()
                .any(|n| n.starts_with("IntegralEstimate (Schur orig-coord")),
            "discarded integral estimate must not leave a misleading success note: {:?}",
            out_ie.diagnostics.notes
        );
        assert!(
            out_ie
                .diagnostics
                .notes
                .iter()
                .any(|n| n.contains("during post-sampling stage")),
            "expected post-sampling abort note, got: {:?}",
            out_ie.diagnostics.notes
        );
    }

    #[test]
    fn adversarial_exhausted_scout_never_fabricates_multimodal_valley() {
        // Astra regression probe #3: 32D isotropic Gaussian with variance 1e6, seed 42,
        // max_evals = 7. Refused midpoint evaluations from an exhausted BudgetedTarget
        // must never be interpreted as deep multimodal valleys.
        struct WideGaussian32D;
        impl Target for WideGaussian32D {
            fn dim(&self) -> usize {
                32
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * 1e-6 * x.iter().map(|v| v * v).sum::<f64>()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let mut sum_sq = 0.0;
                for (g, &v) in grad.iter_mut().zip(x.iter()) {
                    sum_sq += v * v;
                    *g = -1e-6 * v;
                }
                -0.5 * 1e-6 * sum_sq
            }
        }
        let cfg = V06RunConfig {
            max_evals: 7,
            n_chains: 2,
            draws_per_chain: 4,
            seed: 42,
            parallel_chains: false,
            ..V06RunConfig::default()
        };
        let out = run_cascade_v06(&WideGaussian32D, &cfg);
        assert_ne!(
            out.diagnostics.kernel,
            Some(V06Kernel::MultiChartBridge),
            "exhausted scout budget must never fabricate a multimodal barrier"
        );
        assert!(
            out.diagnostics.total_evals <= 7,
            "total_evals={} exceeded cap 7",
            out.diagnostics.total_evals
        );
    }

    #[test]
    fn adversarial_schur_tiny_max_evals_never_exceeds_cap() {
        // Astra follow-up finding #3: setup probes must check affordability before calling target.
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
        for cap in [1_usize, 2, 3] {
            let counter = EvalCounter::new();
            let counted = Counted::new(&target, &counter);
            let cfg = V06RunConfig {
                max_evals: cap,
                n_chains: 2,
                draws_per_chain: 20,
                seed: 11,
                parallel_chains: false,
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06_with_model(&counted, Some(&mg), &cfg);
            assert!(
                counter.total() <= cap as u64,
                "cap={cap}: independent counter saw {} evals",
                counter.total()
            );
            assert!(
                out.diagnostics.total_evals <= cap as u64,
                "cap={cap}: diagnostics reported {} evals",
                out.diagnostics.total_evals
            );
        }
    }

    /// The integral estimate gets only what the scout and the v0.5 kernel left over.
    #[test]
    fn integral_estimate_after_a_v05_kernel_stays_within_the_budget() {
        let value = |x: &[f64]| -0.5 * x.iter().map(|x| x * x).sum::<f64>();
        let target = crate::target::FnTarget::new(4, value, move |x: &[f64], grad: &mut [f64]| {
            grad.iter_mut().zip(x).for_each(|(g, x)| *g = -x);
            value(x)
        });
        for kernel in [V06Kernel::RowMhmc, V06Kernel::MultiChartBridge] {
            let counter = EvalCounter::new();
            let cfg = V06RunConfig {
                max_evals: 10_000,
                n_chains: 2,
                draws_per_chain: 100_000,
                seed: 5,
                force_kernel: Some(kernel),
                output_contract: OutputContract::IntegralEstimate,
                ..V06RunConfig::default()
            };
            let out = run_cascade_v06(&Counted::new(&target, &counter), &cfg);
            assert!(counter.total() <= 10_000, "{kernel:?}: {}", counter.total());
            assert_eq!(out.diagnostics.total_evals, counter.total(), "{kernel:?}");
        }
    }

    #[test]
    fn adversarial_parallel_schur_lift_one_reservation_short_abstains_whole_batch() {
        let base = CenteredFunnel { k: 4 };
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
        let peeled = StructuralPulledTarget::from_model_graph(&base, &mg, false, false);
        let spec = SchurCollapseSpec::new(
            5,
            vec![1, 2, 3, 4],
            vec![0],
            (0..4).map(|i| (i, i)).collect(),
            vec![0; 4],
            1,
            vec![0],
            1,
            0,
        )
        .expect("valid spec");
        let mut schur = SchurCollapsedTarget::new_exact_secant(&base, spec);
        let exprs = (0..4)
            .map(|_| {
                numenomics_ir::CompiledScalarExpr::from_expr(&(Expr::c(-2.0) * Expr::Slot(0)).exp())
            })
            .collect();
        let (ok, _) = schur.try_enable_symbolic_diag_prec(exprs);
        assert!(ok);
        assert_eq!(schur.lift_draw_eval_cost(), 1);

        let core_chains: Vec<Vec<Vec<f64>>> = (0..4)
            .map(|c| {
                (0..20)
                    .map(|i| vec![0.05 * ((c + i) as f64 - 10.0)])
                    .collect()
            })
            .collect();
        let cfg = V06RunConfig {
            n_chains: 4,
            draws_per_chain: 20,
            seed: 42,
            parallel_chains: true,
            ..V06RunConfig::default()
        };
        // 80 draws at cost 1 each, with only 79 reservations available across 4 threads.
        let res = lift_schur_chains(&schur, &peeled, &core_chains, &cfg, 79, 1);
        let err = res.expect_err("one-reservation-short parallel lift must abstain whole batch");
        assert!(
            err.contains("exhausted evaluation budget"),
            "unexpected error: {err}"
        );
    }
}
