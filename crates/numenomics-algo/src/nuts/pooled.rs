//! Synchronized multi-chain pooled warmup, warmup-only outlier-chain rescue, cross-chain
//! Fisher/low-rank/BDLR/dense metric pooling, and pooled production sampling.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_core::stats;

use super::integrator::{NutsWorkspace, find_reasonable_step_size};
use super::metric::{LowRankDiagMetric, metric_scale_ratio};
use super::tree::{initialize_chain, nuts_transition, nuts_transition_with_walnuts_da};
use super::warmup::{
    DualAveraging, INV_MASS_MAX, INV_MASS_MIN, PairedMetricAdapter, SlowWindowAction, WelfordDiag,
    build_warmup_schedule, write_fisher_inv_mass_from_parts,
};
use super::{
    MetricAdaptation, NutsChainOutput, NutsConfig, SymplecticIntegrator, all_finite,
    validate_nuts_config,
};

// ============================================================================
// Synchronized Multi-Chain Pooled Warmup + Warmup-Only Outlier-Chain Rescue API
// ============================================================================

/// Per-chain mutable state for synchronized multi-chain pooled warmup and strictly
/// independent pi-invariant production sampling.
///
/// Designed so callers (such as `cascade.rs`) can execute evaluator-bound phases
/// (`init_pooled_chain`, `run_pooled_warmup_window`, `apply_chain_rescue`,
/// `adjust_step_size_after_metric_update`, `run_pooled_production`) either concurrently
/// via Rayon or sequentially in WASM with **100% bit-identical** deterministic results.
#[derive(Debug)]
pub struct PooledChainState {
    /// Zero-based deterministic chain identifier (used to key `Philox-4x32-10` substreams).
    pub chain_id: u32,
    /// Current parameter vector `theta`.
    pub theta: Vec<f64>,
    /// Current target log-density `log p(theta)`.
    pub lp: f64,
    /// Current target gradient `grad log p(theta)`.
    pub grad: Vec<f64>,
    /// Dual-averaging step-size adapter.
    pub(super) da: DualAveraging,
    /// Current step size `eps`.
    pub eps: f64,
    /// Reusable zero-allocation NUTS scratch workspace.
    pub(super) ws: NutsWorkspace,
    /// Per-chain paired `(theta, grad)` metric accumulator for the current warmup window.
    adapter: PairedMetricAdapter,
    /// Count of divergent transitions observed during late warmup.
    pub late_warmup_divergences: u64,
    /// Finite log-density values visited in the most recent warmup window (for barrier rescue).
    pub window_lps: Vec<f64>,
    /// Sum of squared per-step displacements in the most recent warmup window.
    pub window_disp_sq: f64,
    /// Count of transitions with strictly positive displacement in the most recent window.
    pub window_moves: usize,
    /// Total warmup steps executed so far on this chain.
    n_warmup_steps: usize,
    /// Effective symplectic integrator under which `eps` / `da` were most recently tuned.
    ///
    /// Updated on each completed warmup transition and metric step-size refresh so
    /// [`run_pooled_production_until`] rescales `final_eps` by `0.5x` iff warmup actually tuned
    /// under `OmelyanMn2` and production reverts to `Leapfrog` (WALNUTS micro-stepping).
    effective_integrator: SymplecticIntegrator,
}

impl PooledChainState {
    /// Frozen step size to use during production sampling (`da.final_step_size()` if any
    /// warmup steps ran, otherwise the initial `eps`).
    #[must_use]
    pub fn final_step_size(&self) -> f64 {
        if self.n_warmup_steps > 0 {
            self.da.final_step_size()
        } else {
            self.eps
        }
    }

    /// Effective symplectic integrator under which this chain's step size was most recently tuned.
    #[must_use]
    pub const fn effective_integrator(&self) -> SymplecticIntegrator {
        self.effective_integrator
    }

    /// Record the effective symplectic integrator after an explicit caller-side step-size
    /// rescaling between warmup stages (e.g., `OmelyanMn2` <-> `Leapfrog` promotion/reversion).
    pub fn set_effective_integrator(&mut self, integrator: SymplecticIntegrator) {
        self.effective_integrator = integrator;
    }

    /// Number of paired `(theta, grad)` samples currently buffered in this chain's metric adapter.
    #[must_use]
    pub fn adapter_sample_count(&self) -> usize {
        self.adapter.len()
    }

    /// Number of distinct positions observed in this chain's current metric adapter window.
    #[must_use]
    pub fn adapter_distinct_count(&self) -> usize {
        self.adapter.n_distinct
    }

    /// Clear accumulated late-warmup divergence count.
    pub fn clear_late_divergences(&mut self) {
        self.late_warmup_divergences = 0;
    }

    /// Replace `(theta, lp, grad)` after a warmup-only coordinate reparameterization and clear
    /// adapter and window diagnostics.
    pub fn set_state_after_reparam(&mut self, theta: Vec<f64>, lp: f64, grad: Vec<f64>) {
        self.theta = theta;
        self.lp = lp;
        self.grad = grad;
        self.reset_adapter_after_reparam();
    }

    /// Reset dual averaging with a fresh `target_accept` and initial step size `new_eps`,
    /// centering `mu = ln(eps)` smoothly so the next step does not suffer a 10x spike.
    pub fn reset_dual_averaging_for_target_accept(&mut self, new_eps: f64, target_accept: f64) {
        let clamped = new_eps.clamp(1e-7, 10.0);
        self.da = DualAveraging::new(clamped, target_accept);
        self.da.soft_recenter(clamped);
        self.eps = clamped;
    }

    /// Borrow this chain's buffered `(position, gradient)` histories from the current warmup window.
    #[must_use]
    pub fn adapter_histories(&self) -> (&[Vec<f64>], &[Vec<f64>]) {
        (self.adapter.pos_hist(), self.adapter.grad_hist())
    }

    /// Borrow this chain's buffered log-density history corresponding 1-to-1 with
    /// [`Self::adapter_histories`].
    #[must_use]
    pub fn adapter_lp_hist(&self) -> &[f64] {
        self.adapter.lp_hist()
    }

    /// Clear this chain's metric adapter and window diagnostics after a warmup-only coordinate
    /// reparameterization (e.g., Stage-1 warmup funnel refitting).
    pub fn reset_adapter_after_reparam(&mut self) {
        self.adapter.reset();
        self.window_lps.clear();
        self.window_disp_sq = 0.0;
        self.window_moves = 0;
    }

    /// Move the chain and what its adapter has seen by `map`, a signed permutation of the
    /// coordinates that preserves the target. Positions and gradients transform alike under such a map, and
    /// `lp` does not change. For use during warmup.
    pub fn map_coordinates(&mut self, map: impl Fn(&[f64]) -> Vec<f64>) {
        self.theta = map(&self.theta);
        self.grad = map(&self.grad);
        self.adapter.map_coordinates(map);
    }

    /// Softly recenter step size and dual-averaging state around `new_eps` with zero oracle
    /// evaluations (e.g., after a warmup-only coordinate reparameterization).
    pub fn soft_recenter_step_size(&mut self, new_eps: f64) {
        let clamped = new_eps.clamp(1e-7, 10.0);
        self.eps = clamped;
        self.da.soft_recenter(clamped);
    }

    /// Smoothly rescale both `eps` and the dual-averaging state by `scale_ratio` with zero
    /// oracle evaluations, preserving `h_bar` and `m` momentum.
    ///
    /// Leaves the state unchanged when `scale_ratio` is non-finite or non-positive.
    pub fn shift_step_size_scale(&mut self, scale_ratio: f64) {
        if !scale_ratio.is_finite() || scale_ratio <= 0.0 {
            return;
        }
        self.eps = (self.eps * scale_ratio).clamp(1e-7, 10.0);
        self.da.shift_scale(scale_ratio);
    }
}

/// Return `(slow_start, slow_end, early_depth_end)` warmup bounds matching
/// [`build_pooled_warmup_windows`].
#[must_use]
pub fn pooled_warmup_bounds(n_warmup: usize, adapt_mass_matrix: bool) -> (usize, usize, usize) {
    let (slow_start, slow_end, early_depth_end, _) =
        build_warmup_schedule(n_warmup, adapt_mass_matrix);
    (slow_start, slow_end, early_depth_end)
}

/// Build synchronized multi-chain pooled warmup windows returning
/// `(start_step, end_step, action_at_end, allow_rescue)`.
///
/// The returned windows contiguously partition `0..n_warmup`:
/// - An initial fast buffer (`allow_rescue = false`, `SlowWindowAction::None`),
/// - Expanding slow windows with pooled metric barriers (`DiagInstallAndReset`, `RefreshKeep`,
///   `InstallAndReset`) and up to 2 early/mid warmup-only outlier-chain rescue barriers strictly
///   before the final slow window ends,
/// - A terminal step-size retune buffer (`SlowWindowAction::None`, `allow_rescue = false`)
///   during which the pooled metric is 100% frozen before production sampling starts.
#[must_use]
pub fn build_pooled_warmup_windows(
    n_warmup: usize,
    adapt_mass_matrix: bool,
) -> Vec<(usize, usize, SlowWindowAction, bool)> {
    if n_warmup == 0 {
        return Vec::new();
    }
    let (slow_start, slow_end, _early_depth_end, actions) =
        build_warmup_schedule(n_warmup, adapt_mass_matrix);
    if slow_end <= slow_start {
        if n_warmup >= 20 {
            let mid = n_warmup / 2;
            return vec![
                (0, mid, SlowWindowAction::None, true),
                (mid, n_warmup, SlowWindowAction::None, false),
            ];
        }
        return vec![(0, n_warmup, SlowWindowAction::None, false)];
    }

    let mut windows: Vec<(usize, usize, SlowWindowAction, bool)> = Vec::new();
    if slow_start > 0 {
        windows.push((0, slow_start, SlowWindowAction::None, false));
    }

    let mut cursor = slow_start;
    let mut rescue_barriers = 0_usize;
    for (step, &action) in actions.iter().enumerate().take(slow_end).skip(slow_start) {
        if action != SlowWindowAction::None {
            let end = step + 1;
            // Allow warmup-only outlier-chain rescue on up to 2 early/mid barriers strictly
            // before the final slow-window boundary (or at a mid barrier when enough terminal
            // retune steps remain so rescued chains always settle before production).
            let allow_rescue =
                rescue_barriers < 2 && end < slow_end && (end <= (n_warmup * 65) / 100);
            if allow_rescue {
                rescue_barriers += 1;
            }
            windows.push((cursor, end, action, allow_rescue));
            cursor = end;
        }
    }
    if cursor < slow_end {
        windows.push((cursor, slow_end, SlowWindowAction::InstallAndReset, false));
    }
    if slow_end < n_warmup {
        windows.push((slow_end, n_warmup, SlowWindowAction::None, false));
    }
    windows
}

/// Initialize a single chain state for synchronized multi-chain pooled warmup.
///
/// Evaluates `init_candidates` in order (falling back to `PhaseDomain::Pilot` random draws),
/// finds an initial reasonable step size via Hoffman–Gelman Algorithm 4 against the identity
/// metric, and returns a ready [`PooledChainState`].
///
/// # Errors
/// Returns [`OracleError`] on invalid `config`, `dim == 0`, fatal evaluator error, or if no
/// finite initial point can be found.
pub fn init_pooled_chain<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
) -> Result<PooledChainState, OracleError> {
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    let identity_metric = LowRankDiagMetric::diagonal(&vec![1.0; dim]);
    init_pooled_chain_with_metric(
        eval,
        dim,
        chain_id,
        seed,
        config,
        init_candidates,
        &identity_metric,
    )
}

/// Initialize a single chain state for synchronized multi-chain pooled warmup using an
/// explicit `initial_metric` during Hoffman–Gelman Algorithm 4 step-size search.
///
/// Evaluating `find_reasonable_step_size` directly under `initial_metric` prevents step-size
/// collapse on steep/anisotropic targets where the identity metric mismatches coordinate scales.
///
/// # Errors
/// Returns [`OracleError`] on invalid `config`, `dim == 0`, metric dimension mismatch, fatal
/// evaluator error, or if no finite initial point can be found.
pub fn init_pooled_chain_with_metric<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    initial_metric: &LowRankDiagMetric,
) -> Result<PooledChainState, OracleError> {
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    if initial_metric.dim() != dim {
        return Err(OracleError::DomainError {
            message: format!(
                "initial_metric dim ({}) does not match target dim ({dim})",
                initial_metric.dim()
            ),
        });
    }
    validate_nuts_config(config)?;

    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let mut found_init: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for &q0 in init_candidates {
        if q0.len() != dim || !all_finite(q0) {
            continue;
        }
        let mut g0 = vec![0.0; dim];
        match eval.log_density_grad(q0, &mut g0) {
            Ok(EvalOutcome::Finite(lp0)) if lp0.is_finite() && all_finite(&g0) => {
                found_init = Some((q0.to_vec(), lp0, g0));
                break;
            }
            Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    let (theta, lp, grad) = match found_init {
        Some(init) => init,
        None => initialize_chain(eval, dim, &mut init_rng)?,
    };

    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps.clamp(1e-7, 10.0),
        None => find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            initial_metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?,
    };
    let da = DualAveraging::new(initial_eps, config.target_accept);

    Ok(PooledChainState {
        chain_id,
        theta,
        lp,
        grad,
        da,
        eps: initial_eps,
        ws,
        adapter: PairedMetricAdapter::new(dim),
        late_warmup_divergences: 0,
        window_lps: Vec::new(),
        window_disp_sq: 0.0,
        window_moves: 0,
        n_warmup_steps: 0,
        effective_integrator: config.integrator,
    })
}

/// Run warmup steps `start_step..end_step` on one chain against a shared frozen `metric`,
/// accumulating paired `(theta, grad)` samples inside `slow_start..slow_end` and recording
/// per-window movement and log-density diagnostics for synchronized barrier rescue.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_warmup_window<E: GradEvaluator, F: FnMut(bool, bool)>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    on_step: F,
) -> Result<(), OracleError> {
    let _ = run_pooled_warmup_window_until(
        state,
        eval,
        metric,
        start_step,
        end_step,
        slow_start,
        slow_end,
        early_depth_end,
        seed,
        config,
        on_step,
        || false,
    )?;
    Ok(())
}

/// Exact transition and divergence accounting returned by [`run_pooled_warmup_window_stats_until`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PooledWarmupStats {
    /// Total warmup transitions completed during this window call.
    pub completed: usize,
    /// Exact count of completed transitions in the counted post-midpoint window
    /// (`step >= late_warmup_start`).
    pub eligible_transitions: u64,
    /// Exact count of divergent transitions in the counted post-midpoint window
    /// (`step >= late_warmup_start`).
    pub divergences: u64,
}

/// Budget-aware variant of [`run_pooled_warmup_window`] returning exact post-midpoint
/// divergence-window counts alongside the number of completed warmup steps.
///
/// Enables WALNUTS micro-stepping during Stage 3 (`config.enable_walnuts_microstep && step >= slow_end`)
/// so dual averaging tunes `eps` to the production kernel's bulk scale rather than collapsing
/// to plain leapfrog's worst-case neck scale.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_pooled_warmup_window_stats_until<
    E: GradEvaluator,
    F: FnMut(bool, bool),
    S: FnMut() -> bool,
>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    mut on_step: F,
    mut should_stop: S,
) -> Result<PooledWarmupStats, OracleError> {
    state.window_lps.clear();
    state.window_disp_sq = 0.0;
    state.window_moves = 0;

    if start_step >= end_step {
        return Ok(PooledWarmupStats::default());
    }

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let plain_warmup_config = NutsConfig {
        enable_walnuts_microstep: false,
        ..config.clone()
    };
    let walnuts_warmup_config =
        if config.enable_walnuts_microstep && config.walnuts_max_halvings > 0 {
            NutsConfig {
                integrator: SymplecticIntegrator::Leapfrog,
                ..config.clone()
            }
        } else {
            config.clone()
        };
    let early_warmup_config = NutsConfig {
        max_tree_depth: config.max_tree_depth.min(5),
        ..plain_warmup_config.clone()
    };
    let late_warmup_start = if slow_end > slow_start {
        usize::midpoint(slow_start, slow_end)
    } else {
        slow_start / 2
    };

    let mut prev_theta = state.theta.clone();
    let mut prev_grad = state.grad.clone();
    let mut completed = 0_usize;
    let mut eligible_transitions = 0_u64;
    let mut divergences = 0_u64;
    for step in start_step..end_step {
        if should_stop() {
            break;
        }
        let mut step_rng = Substream::from_phase_key(pilot_key, state.chain_id, (step + 1) as u64);
        let stage3_walnuts =
            config.enable_walnuts_microstep && step >= slow_end && step >= early_depth_end;
        let step_cfg = if step < early_depth_end {
            &early_warmup_config
        } else if stage3_walnuts {
            &walnuts_warmup_config
        } else {
            &plain_warmup_config
        };
        prev_theta.copy_from_slice(&state.theta);
        prev_grad.copy_from_slice(&state.grad);
        let prev_lp = state.lp;
        let (accept_stat, divergent, _energy) = nuts_transition_with_walnuts_da(
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            metric,
            state.eps,
            step_cfg,
            stage3_walnuts,
            &mut step_rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.theta.copy_from_slice(&prev_theta);
            state.lp = prev_lp;
            state.grad.copy_from_slice(&prev_grad);
            break;
        }

        let mut disp_sq = 0.0_f64;
        for (&a, &b) in state.theta.iter().zip(prev_theta.iter()) {
            let d = a - b;
            disp_sq += d * d;
        }
        if disp_sq > 0.0 && disp_sq.is_finite() {
            state.window_disp_sq += disp_sq;
            state.window_moves += 1;
        }
        if state.lp.is_finite() {
            state.window_lps.push(state.lp);
        }

        if step >= slow_start && step < slow_end {
            state
                .adapter
                .push_with_lp(&state.theta, &state.grad, state.lp, divergent);
        }
        if step >= late_warmup_start {
            eligible_transitions += 1;
            if divergent {
                divergences += 1;
                state.late_warmup_divergences += 1;
            }
        }

        state.eps = state.da.update(accept_stat);
        state.effective_integrator =
            if step_cfg.enable_walnuts_microstep && step_cfg.walnuts_max_halvings > 0 {
                SymplecticIntegrator::Leapfrog
            } else {
                step_cfg.integrator
            };
        state.n_warmup_steps += 1;
        completed += 1;
        on_step(false, divergent);
    }

    Ok(PooledWarmupStats {
        completed,
        eligible_transitions,
        divergences,
    })
}

/// Budget-aware variant of [`run_pooled_warmup_window`].
///
/// Checks `should_stop()` before and after each transition. If `should_stop()` fires after a
/// transition completes, that transition is cleanly discarded (rolling back `(theta, lp, grad)`
/// without updating adapter, window stats, dual averaging, or `n_warmup_steps`). Returns the
/// number of completed warmup steps.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_warmup_window_until<
    E: GradEvaluator,
    F: FnMut(bool, bool),
    S: FnMut() -> bool,
>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    on_step: F,
    should_stop: S,
) -> Result<usize, OracleError> {
    run_pooled_warmup_window_stats_until(
        state,
        eval,
        metric,
        start_step,
        end_step,
        slow_start,
        slow_end,
        early_depth_end,
        seed,
        config,
        on_step,
        should_stop,
    )
    .map(|stats| stats.completed)
}

/// Compute the median of finite values in `xs`, returning `None` if empty.
pub(super) fn median_finite(xs: &[f64]) -> Option<f64> {
    let finite = xs.iter().copied().filter(|v| v.is_finite());
    stats::median(&mut finite.collect::<Vec<f64>>())
}

/// Compute warmup-only outlier-chain rescue proposals at a synchronized warmup barrier.
///
/// Identifies chains that are either:
/// - completely stalled (`window_moves == 0` or `window_disp_sq <= 1e-12` or non-finite median `lp`), or
/// - stuck in a low-density tail (`median_lp < best_median_lp - max(25.0, 1.0 * dim)`) **with**
///   evidence of stalled/sluggish exploration (`window_moves <= max(window_len / 5, 2)` or
///   `window_disp_sq < 1e-4 * dim`),
///
/// ONLY when at least one healthy donor chain has `window_moves >= 3` and a finite median
/// log-density. Actively moving chains exploring a legitimate broad equal-mass mode (which can
/// naturally have lower `lp` in high dimensions by `d * ln(sigma_broad / sigma_narrow)`) are
/// never rescued.
///
/// Returns a `Vec` aligned with `states`: `None` for healthy chains and `Some((donor_idx, proposed_theta))`
/// for each rescued chain (never rescuing all chains). Pure CPU with zero evaluator calls so
/// callers can execute [`apply_chain_rescue`] in parallel across Rayon workers or sequentially in WASM.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn rescue_plan_for_barrier(
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    seed: u64,
    barrier_idx: u64,
) -> Vec<Option<(usize, Vec<f64>)>> {
    let n_chains = states.len();
    let mut plan: Vec<Option<(usize, Vec<f64>)>> = vec![None; n_chains];
    if n_chains <= 1 {
        return plan;
    }

    let medians: Vec<Option<f64>> = states
        .iter()
        .map(|s| {
            median_finite(&s.window_lps)
                .or_else(|| if s.lp.is_finite() { Some(s.lp) } else { None })
        })
        .collect();

    let dim = metric.dim();
    let min_disp_sq = 1e-4 * (dim as f64);

    // Apply the stall/sluggish predicate BEFORE computing `best_median_lp` so a high-density
    // stalled chain (e.g. trapped after 3 tiny moves) can never set the density cutoff and
    // exclude genuinely moving donor chains.
    let mut completely_stalled_flags = Vec::with_capacity(n_chains);
    let mut sluggish_flags = Vec::with_capacity(n_chains);
    let mut best_median_lp = f64::NEG_INFINITY;
    for (s, med) in states.iter().zip(&medians) {
        let win_len = s.window_lps.len();
        let min_active_moves = (win_len / 5).max(2);
        let completely_stalled =
            s.window_moves == 0 || !s.window_disp_sq.is_finite() || s.window_disp_sq <= 1e-12;
        let sluggish = s.window_moves <= min_active_moves || s.window_disp_sq < min_disp_sq;
        completely_stalled_flags.push(completely_stalled);
        sluggish_flags.push(sluggish);
        if !completely_stalled
            && !sluggish
            && s.window_moves >= 3
            && let Some(m) = *med
            && m > best_median_lp
        {
            best_median_lp = m;
        }
    }
    if !best_median_lp.is_finite() {
        return plan;
    }

    let lp_gap_thresh = 25.0_f64.max(dim as f64);
    let min_healthy_lp = best_median_lp - lp_gap_thresh;

    let mut donors: Vec<usize> = Vec::with_capacity(n_chains);
    let mut need_rescue: Vec<usize> = Vec::new();
    for i in 0..n_chains {
        let s = &states[i];
        let med = medians[i];
        let completely_stalled = completely_stalled_flags[i];
        let sluggish = sluggish_flags[i];
        let is_outlier = completely_stalled
            || med.is_none()
            || (med.is_some_and(|m| m < min_healthy_lp) && sluggish);
        if is_outlier {
            need_rescue.push(i);
        } else if !sluggish && s.window_moves >= 3 && med.is_some_and(|m| m >= min_healthy_lp) {
            donors.push(i);
        }
    }
    if donors.is_empty() || need_rescue.is_empty() || need_rescue.len() >= n_chains {
        return plan;
    }

    let mut z = vec![0.0_f64; dim];
    let mut jitter = vec![0.0_f64; dim];
    for idx in need_rescue {
        let donor_idx = donors[(idx + (barrier_idx as usize)) % donors.len()];
        let donor_theta = &states[donor_idx].theta;
        let mut rng = Substream::new(
            seed ^ 0x5245_5343_5545_0001_u64,
            PhaseDomain::Pilot,
            states[idx].chain_id,
            barrier_idx,
        );
        rng.fill_normal_f64(&mut z);
        metric.apply_whiten_forward(&z, &mut jitter);
        let mut proposed = Vec::with_capacity(dim);
        for j in 0..dim {
            proposed.push(donor_theta[j] + 0.15 * jitter[j]);
        }
        if !all_finite(&proposed) {
            proposed.copy_from_slice(donor_theta);
        }
        plan[idx] = Some((donor_idx, proposed));
    }

    plan
}

/// Compute the geometric-mean step size across all healthy (non-rescued) chains in `states`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn healthy_geometric_mean_eps(
    states: &[PooledChainState],
    rescue_plan: &[Option<(usize, Vec<f64>)>],
) -> f64 {
    let mut log_sum = 0.0_f64;
    let mut count = 0_usize;
    for (s, plan) in states.iter().zip(rescue_plan.iter()) {
        if plan.is_none() && s.eps.is_finite() && s.eps > 0.0 {
            log_sum += s.eps.ln();
            count += 1;
        }
    }
    if count == 0 {
        0.1
    } else {
        (log_sum / (count as f64)).exp().clamp(1e-7, 10.0)
    }
}

/// Apply a warmup-only outlier-chain rescue proposal to one chain.
///
/// Evaluates `proposed_theta`; if outside support, non-finite, or worse than `donor_lp - 10.0`,
/// falls back directly to `(donor_theta, donor_lp, donor_grad)`. Resets dual averaging via
/// `soft_recenter(healthy_geo_eps)` and clears `state.adapter` so pre-rescue outlier draws do
/// not pollute the pooled metric.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
pub fn apply_chain_rescue<E: GradEvaluator>(
    state: &mut PooledChainState,
    donor_theta: &[f64],
    donor_lp: f64,
    donor_grad: &[f64],
    proposed_theta: &[f64],
    healthy_geo_eps: f64,
    eval: &mut E,
) -> Result<(), OracleError> {
    let accepted_prop = match eval.log_density_grad(proposed_theta, &mut state.grad) {
        Ok(EvalOutcome::Finite(lp_prop))
            if lp_prop.is_finite() && all_finite(&state.grad) && lp_prop >= donor_lp - 10.0 =>
        {
            state.theta.copy_from_slice(proposed_theta);
            state.lp = lp_prop;
            true
        }
        Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => false,
        Err(fatal) => return Err(fatal),
    };
    if !accepted_prop {
        state.theta.copy_from_slice(donor_theta);
        state.lp = donor_lp;
        state.grad.copy_from_slice(donor_grad);
    }

    let target_eps = if healthy_geo_eps.is_finite() && healthy_geo_eps > 0.0 {
        healthy_geo_eps.clamp(1e-7, 10.0)
    } else {
        state.eps.clamp(1e-7, 10.0)
    };
    state.da.soft_recenter(target_eps);
    state.eps = target_eps;
    state.adapter.reset();
    state.window_lps.clear();
    state.window_disp_sq = 0.0;
    state.window_moves = 0;
    Ok(())
}

/// Compute the Fisher geometric-mean diagonal inverse mass matrix directly from paired
/// `(positions, grads)` slices using [`WelfordDiag`] and [`write_fisher_inv_mass_from_parts`],
/// shrinking toward the `incumbent` inverse mass (`5` pseudo-observations).
#[must_use]
pub fn fit_fisher_diagonal_from_history(
    positions: &[Vec<f64>],
    grads: &[Vec<f64>],
    incumbent: &[f64],
) -> Vec<f64> {
    let mut inv_mass = incumbent.to_vec();
    let dim = inv_mass.len();
    if dim == 0 {
        return inv_mass;
    }
    let n = positions.len().min(grads.len());
    if n < 2 {
        return inv_mass;
    }
    let mut pos = WelfordDiag::new(dim);
    let mut score = WelfordDiag::new(dim);
    let mut any_invalid = false;
    for t in 0..n {
        let q = &positions[t];
        let g = &grads[t];
        if q.len() == dim && g.len() == dim && all_finite(q) && all_finite(g) {
            pos.push(q);
            score.push(g);
        } else {
            any_invalid = true;
        }
    }
    if pos.n < 2 {
        return inv_mass;
    }
    if any_invalid {
        let mut clean_pos = Vec::with_capacity(pos.n);
        let mut clean_grad = Vec::with_capacity(pos.n);
        for t in 0..n {
            let q = &positions[t];
            let g = &grads[t];
            if q.len() == dim && g.len() == dim && all_finite(q) && all_finite(g) {
                clean_pos.push(q.clone());
                clean_grad.push(g.clone());
            }
        }
        write_fisher_inv_mass_from_parts(&pos, &score, &clean_pos, &clean_grad, &mut inv_mass);
    } else {
        write_fisher_inv_mass_from_parts(&pos, &score, &positions[..n], &grads[..n], &mut inv_mass);
    }
    inv_mass
}

/// Pool paired `(pos, grad)` histories deterministically across `states` in `0..states.len()`
/// order, striding evenly per active chain when `total_hist > max_hist`.
fn collect_pooled_histories(
    states: &[PooledChainState],
    total_hist: usize,
    max_hist: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut pooled_pos_hist: Vec<Vec<f64>> = Vec::with_capacity(total_hist.min(max_hist));
    let mut pooled_grad_hist: Vec<Vec<f64>> = Vec::with_capacity(total_hist.min(max_hist));
    if total_hist <= max_hist {
        for state in states {
            if state.adapter.len() > 0 {
                pooled_pos_hist.extend(state.adapter.pos_hist().iter().cloned());
                pooled_grad_hist.extend(state.adapter.grad_hist().iter().cloned());
            }
        }
    } else {
        let active_chains = states
            .iter()
            .filter(|s| !s.adapter.pos_hist().is_empty())
            .count()
            .max(1);
        let per_chain_cap = (max_hist / active_chains).max(16);
        for state in states {
            let ph = state.adapter.pos_hist();
            let gh = state.adapter.grad_hist();
            if ph.is_empty() {
                continue;
            }
            if ph.len() <= per_chain_cap {
                pooled_pos_hist.extend(ph.iter().cloned());
                pooled_grad_hist.extend(gh.iter().cloned());
            } else {
                for k in 0..per_chain_cap {
                    let idx = (k * ph.len()) / per_chain_cap;
                    pooled_pos_hist.push(ph[idx].clone());
                    pooled_grad_hist.push(gh[idx].clone());
                }
            }
        }
    }
    (pooled_pos_hist, pooled_grad_hist)
}

/// Compute the pooled Fisher geometric-mean diagonal inverse mass matrix across `states`.
#[must_use]
pub fn pooled_fisher_diag(states: &[PooledChainState], dim: usize) -> Vec<f64> {
    pooled_fisher_diag_with_incumbent(states, dim, None)
}

/// Compute the pooled Fisher geometric-mean diagonal inverse mass matrix across `states`,
/// retaining `incumbent` (clamped to `[INV_MASS_MIN, INV_MASS_MAX]`) when fewer than 8
/// valid samples are available instead of reverting to `1.0`.
#[must_use]
pub fn pooled_fisher_diag_with_incumbent(
    states: &[PooledChainState],
    dim: usize,
    incumbent: Option<&[f64]>,
) -> Vec<f64> {
    const POOLED_MAX_HISTORY: usize = 1024;

    let mut inv_mass = match incumbent {
        Some(inc) if inc.len() == dim => inc
            .iter()
            .map(|&v| {
                if v.is_finite() && v > 0.0 {
                    v.clamp(INV_MASS_MIN, INV_MASS_MAX)
                } else {
                    1.0
                }
            })
            .collect(),
        _ => vec![1.0_f64; dim],
    };
    if dim == 0 || states.is_empty() {
        return inv_mass;
    }
    let mut pooled_pos = WelfordDiag::new(dim);
    let mut pooled_score = WelfordDiag::new(dim);
    let mut total_hist = 0_usize;
    for state in states {
        if state.adapter.len() > 0 && state.adapter.pos.mean.len() == dim {
            pooled_pos.merge_from(&state.adapter.pos);
            pooled_score.merge_from(&state.adapter.score);
            total_hist += state.adapter.pos_hist().len();
        }
    }
    let min_samples = if incumbent.is_some() { 8 } else { 2 };
    if pooled_pos.n < min_samples {
        return inv_mass;
    }
    let (pooled_pos_hist, pooled_grad_hist) =
        collect_pooled_histories(states, total_hist, POOLED_MAX_HISTORY);
    write_fisher_inv_mass_from_parts(
        &pooled_pos,
        &pooled_score,
        &pooled_pos_hist,
        &pooled_grad_hist,
        &mut inv_mass,
    );
    inv_mass
}

/// Compute a single chain's local Fisher scale vector `sqrt(inv_mass_diag)` from its current
/// adapter window (for entropy-adjusted basin ELBO `median_lp + sum_j log(hat_s_j)`).
///
/// Returns `None` if `dim == 0` or `state.adapter.len() < 4`.
#[must_use]
pub fn chain_local_fisher_scales(state: &PooledChainState, dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || state.adapter.len() < 4 || state.adapter.pos.mean.len() != dim {
        return None;
    }
    let mut inv_mass = vec![1.0_f64; dim];
    write_fisher_inv_mass_from_parts(
        &state.adapter.pos,
        &state.adapter.score,
        state.adapter.pos_hist(),
        state.adapter.grad_hist(),
        &mut inv_mass,
    );
    let scales = inv_mass
        .into_iter()
        .map(|v| {
            if v.is_finite() && v > 0.0 {
                v.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    Some(scales)
}

/// Pool paired `(theta, grad)` warmup histories deterministically in `0..states.len()` order
/// across all chains with `adapter_sample_count() > 0`, update `metric` according to `(action, config)`,
/// and reset chain adapters when `action` is a reset boundary.
///
/// Returns `(scale_ratio, structure_changed)` so each chain can independently invoke
/// [`adjust_step_size_after_metric_update`] (in parallel on Rayon workers or sequentially in WASM).
#[allow(clippy::too_many_lines)]
pub fn pool_metric_across_chains(
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    action: SlowWindowAction,
    config: &NutsConfig,
) -> (f64, bool) {
    const POOLED_MAX_HISTORY: usize = 1024;

    if action == SlowWindowAction::None || !config.adapt_mass_matrix || states.is_empty() {
        return (1.0, false);
    }
    let dim = metric.dim();

    let mut pooled_pos = WelfordDiag::new(dim);
    let mut pooled_score = WelfordDiag::new(dim);
    let mut total_distinct = 0_usize;
    let mut total_hist = 0_usize;
    for state in states.iter() {
        if state.adapter.len() > 0 {
            pooled_pos.merge_from(&state.adapter.pos);
            pooled_score.merge_from(&state.adapter.score);
            total_distinct += state.adapter.n_distinct;
            total_hist += state.adapter.pos_hist().len();
        }
    }

    let has_enough = total_distinct >= 10 && pooled_pos.n >= 10;
    if !has_enough {
        if action == SlowWindowAction::InstallAndReset {
            for state in states.iter_mut() {
                state.adapter.reset();
            }
        }
        return (1.0, false);
    }

    // Pool paired histories in deterministic 0..states.len() order, striding evenly if total > 1024.
    let (pooled_pos_hist, pooled_grad_hist) =
        collect_pooled_histories(states, total_hist, POOLED_MAX_HISTORY);

    let mut inv_mass = metric.inv_mass_diag().to_vec();
    match config.metric_adaptation {
        MetricAdaptation::WelfordPosition => {
            pooled_pos.write_regularized_variance(&mut inv_mass);
        }
        MetricAdaptation::FisherGeometricMean
        | MetricAdaptation::LowRankFisher
        | MetricAdaptation::BlockDiagLowRankFisher => {
            write_fisher_inv_mass_from_parts(
                &pooled_pos,
                &pooled_score,
                &pooled_pos_hist,
                &pooled_grad_hist,
                &mut inv_mass,
            );
        }
    }

    let old_log_det = metric.log_det_inv_mass();
    let old_has_dense = metric.has_dense();
    let old_rank = metric.rank();
    let old_block_indices: Vec<Vec<usize>> =
        metric.blocks().iter().map(|b| b.indices.clone()).collect();

    match action {
        SlowWindowAction::None => return (1.0, false),
        SlowWindowAction::DiagInstallAndReset => {
            *metric = LowRankDiagMetric::diagonal(&inv_mass);
            for state in states.iter_mut() {
                state.adapter.reset();
            }
        }
        SlowWindowAction::RefreshKeep | SlowWindowAction::InstallAndReset => {
            match config.metric_adaptation {
                MetricAdaptation::WelfordPosition | MetricAdaptation::FisherGeometricMean => {
                    metric.update_diagonal(&inv_mass);
                }
                MetricAdaptation::LowRankFisher => {
                    *metric = LowRankDiagMetric::fit_from_history(
                        &pooled_pos_hist,
                        &pooled_grad_hist,
                        &inv_mass,
                    );
                }
                MetricAdaptation::BlockDiagLowRankFisher => {
                    *metric = LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                        &pooled_pos_hist,
                        &pooled_grad_hist,
                        &inv_mass,
                    );
                }
            }
            if action == SlowWindowAction::InstallAndReset {
                for state in states.iter_mut() {
                    state.adapter.reset();
                }
            }
        }
    }

    let scale_ratio = metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
    let blocks_changed = old_block_indices.len() != metric.blocks().len()
        || old_block_indices
            .iter()
            .zip(metric.blocks().iter())
            .any(|(a, b)| a.as_slice() != b.indices.as_slice());
    let rank_toggled = (old_rank == 0) != (metric.rank() == 0);
    let structure_changed = old_has_dense != metric.has_dense()
        || blocks_changed
        || rank_toggled
        || !(0.35..=3.0).contains(&scale_ratio);
    (scale_ratio, structure_changed)
}

/// Adjust a single chain's step size and dual-averaging state after [`pool_metric_across_chains`].
///
/// Applies smooth `shift_scale(scale_ratio)` whenever `!structure_changed && scale_ratio in [0.35, 3.0]`,
/// and otherwise re-runs Hoffman–Gelman Algorithm 4 (`find_reasonable_step_size`) against the
/// updated `metric` and softly recenters dual averaging.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_step_size_after_metric_update<E: GradEvaluator>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
) -> Result<(), OracleError> {
    adjust_step_size_after_metric_update_until(
        state,
        eval,
        metric,
        scale_ratio,
        structure_changed,
        seed,
        barrier_idx,
        config,
        || false,
    )
}

/// Budget-aware variant of [`adjust_step_size_after_metric_update`].
///
/// Checks `should_stop()` before and after `find_reasonable_step_size`. If `should_stop()` is
/// already `true` beforehand, skips the search and applies smooth [`PooledChainState::shift_step_size_scale`].
/// If `should_stop()` trips during the search (e.g. a budget/deadline guard refused an evaluation
/// with `-inf`, biasing Algorithm 4 toward the `1e-5` floor), discards the aborted search result
/// and applies [`PooledChainState::shift_step_size_scale`] to the unmutated pre-search `(eps, da)`
/// state instead (`StepSizeRefreshGuard.lean`).
///
/// When `should_stop()` stays `false`, this is bit-identical to
/// [`adjust_step_size_after_metric_update`].
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval`.
#[allow(clippy::too_many_arguments)]
pub fn adjust_step_size_after_metric_update_until<E: GradEvaluator, S: FnMut() -> bool>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
    mut should_stop: S,
) -> Result<(), OracleError> {
    if (!structure_changed && (0.35..=3.0).contains(&scale_ratio)) || should_stop() {
        state.shift_step_size_scale(scale_ratio);
    } else {
        let mut rng = Substream::new(
            seed ^ 0x4D45_5452_4943_0001_u64,
            PhaseDomain::Pilot,
            state.chain_id,
            barrier_idx,
        );
        let refreshed_eps = find_reasonable_step_size(
            eval,
            &state.theta,
            state.lp,
            &state.grad,
            metric,
            config.integrator,
            &mut rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.shift_step_size_scale(scale_ratio);
        } else {
            state.da.soft_recenter(refreshed_eps);
            state.eps = refreshed_eps;
            state.effective_integrator = config.integrator;
        }
    }
    Ok(())
}

/// Clamp outlier refreshed per-chain step sizes into `[0.35 * median_eps, 3.0 * median_eps]`
/// around the cross-chain geometric median after a structural metric refresh during warmup.
///
/// Strictly warmup-only (before parameter freeze), deterministic across local and parallel
/// execution, and prevents a single chain from getting trapped at a 10x tiny `eps` after
/// `find_reasonable_step_size`.
pub fn clamp_pooled_step_sizes_after_refresh(states: &mut [PooledChainState]) {
    if states.len() < 2 {
        return;
    }
    let effective_eps = |s: &PooledChainState| {
        if s.da.m > 0 {
            s.da.final_step_size()
        } else {
            s.eps
        }
    };
    let mut log_eps: Vec<f64> = states
        .iter()
        .filter_map(|s| {
            let e = effective_eps(s);
            if e.is_finite() && e > 0.0 {
                Some(e.ln())
            } else {
                None
            }
        })
        .collect();
    if log_eps.len() < 2 {
        return;
    }
    let median_eps = stats::median(&mut log_eps).map_or(f64::NAN, f64::exp);
    if !median_eps.is_finite() || median_eps <= 0.0 {
        return;
    }
    let lo = (0.35 * median_eps).clamp(1e-7, 10.0);
    let hi = (3.0 * median_eps).clamp(1e-7, 10.0);
    for state in states.iter_mut() {
        let eps_i = effective_eps(state);
        if !eps_i.is_finite() || eps_i < lo || eps_i > hi {
            let clamped = if eps_i.is_finite() {
                eps_i.clamp(lo, hi)
            } else {
                median_eps.clamp(1e-7, 10.0)
            };
            state.eps = clamped;
            state.da.soft_recenter(clamped);
        }
    }
}

/// Execute `n_draws` strictly independent, pi-invariant NUTS production transitions for one
/// chain using its frozen `final_eps = state.final_step_size()` and the frozen pooled `metric`.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval` or `hook`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_production<E, H, F>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    hook: H,
    on_step: F,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    H: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    F: FnMut(bool, bool),
{
    run_pooled_production_until(
        state,
        eval,
        metric,
        n_draws,
        1,
        seed,
        config,
        hook,
        on_step,
        || false,
    )
}

/// Budget-aware, thinned variant of [`run_pooled_production`].
///
/// Executes up to `n_draws * thin.max(1)` NUTS transitions straight through with zero lockstep
/// barriers, retaining every `thin`-th transition (`(step + 1) % thin == 0`). Checks
/// `should_stop()` before and after each transition; if `should_stop()` fires, rolls back the
/// aborted transition cleanly and returns the draws collected so far.
///
/// # Errors
/// Propagates any fatal [`OracleError`] from `eval` or `hook`.
#[allow(clippy::too_many_arguments)]
pub fn run_pooled_production_until<E, H, F, S>(
    state: &mut PooledChainState,
    eval: &mut E,
    metric: &LowRankDiagMetric,
    n_draws: usize,
    thin: usize,
    seed: u64,
    config: &NutsConfig,
    mut hook: H,
    mut on_step: F,
    mut should_stop: S,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    H: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    F: FnMut(bool, bool),
    S: FnMut() -> bool,
{
    let dim = state.theta.len();
    let thin = thin.max(1);
    let total_steps = n_draws.saturating_mul(thin);
    let mut final_eps = state.final_step_size();
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);
    let prod_config = config.production_config(state.n_warmup_steps, state.late_warmup_divergences);
    if state.effective_integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    state.ws.n_walnuts_reversibility_rejects = 0;

    let mut prev_theta = state.theta.clone();
    let mut prev_grad = state.grad.clone();
    for step in 0..total_steps {
        if should_stop() {
            break;
        }
        prev_theta.copy_from_slice(&state.theta);
        prev_grad.copy_from_slice(&state.grad);
        let prev_lp = state.lp;
        let mut step_rng = Substream::from_phase_key(prod_key, state.chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            metric,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut state.ws,
        )?;
        if should_stop() {
            state.theta.copy_from_slice(&prev_theta);
            state.lp = prev_lp;
            state.grad.copy_from_slice(&prev_grad);
            break;
        }
        if divergent {
            n_divergent += 1;
        }
        if state.ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
        }
        let mut hook_rng = Substream::from_phase_key(
            prod_key,
            state.chain_id,
            (total_steps as u64).saturating_add(step as u64),
        );
        hook(
            step,
            eval,
            &mut state.theta,
            &mut state.lp,
            &mut state.grad,
            &mut hook_rng,
        )?;
        if (step + 1) % thin == 0 {
            draws.extend_from_slice(&state.theta);
            energies.push(energy);
        }
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        n_max_treedepth,
        n_walnuts_reversibility_rejects: state.ws.n_walnuts_reversibility_rejects,
        final_step_size: final_eps,
        inv_mass_diag: metric.inv_mass_diag.clone(),
    })
}
