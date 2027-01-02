//! Synchronized multi-chain warmup window execution, rescue dispatch, and schedule guards.

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, PooledChainState, PooledWarmupStats,
    adjust_step_size_after_metric_update_until, apply_chain_rescue,
    clamp_pooled_step_sizes_after_refresh, healthy_geometric_mean_eps,
    run_pooled_warmup_window_stats_until,
};
use numenomics_kernels::v06_schedule::v06_divergences_escalate;

use super::UNCAPPED_WARMUP_STEPS;
use super::eval::{CascadeTargetEval, ConditionalTransport};
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::cascade::plan::{Deadline, EvalBudget, LocalBudgetGuard};
use crate::par::par_for_each_mut;
use crate::target::Target;

pub(super) fn execute_rescue_plan<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    plan: &[Option<(usize, Vec<f64>)>],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> usize {
    if plan.iter().all(Option::is_none) {
        return 0;
    }
    let healthy_eps = healthy_geometric_mean_eps(states, plan);
    let donor_snapshots: Vec<(Vec<f64>, f64, Vec<f64>)> = states
        .iter()
        .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
        .collect();
    let rescued_count = AtomicU64::new(0);

    let run_one = |k: usize, st: &mut PooledChainState| {
        if let Some((donor_idx, proposed)) = &plan[k] {
            let (d_theta, d_lp, d_grad) = &donor_snapshots[*donor_idx];
            let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
            if apply_chain_rescue(st, d_theta, *d_lp, d_grad, proposed, healthy_eps, &mut eval)
                .is_ok()
            {
                rescued_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    rescued_count.load(Ordering::Relaxed) as usize
}

/// Per-chain exact warmup transition/divergence/eval accounting for one window call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WindowChainStat {
    pub(super) stats: PooledWarmupStats,
    pub(super) evals: u64,
}

/// Total completed warmup transitions summed across all chains in a warmup window.
pub(super) fn window_completed_transitions(ws: &[WindowChainStat]) -> usize {
    ws.iter().map(|w| w.stats.completed).sum()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_window_across_chains<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    let c = states.len();
    let per_chain_stats: Vec<(AtomicU64, AtomicU64, AtomicU64, AtomicU64)> = (0..c)
        .map(|_| {
            (
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            )
        })
        .collect();

    let run_one = |k: usize, st: &mut PooledChainState| {
        let guard = LocalBudgetGuard::new(target, budget, stop, per_chain_allowance, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
        let ws = run_pooled_warmup_window_stats_until(
            st,
            &mut eval,
            metric,
            start_step,
            end_step,
            slow_start,
            slow_end,
            early_depth_end,
            seed,
            config,
            |_, _| {},
            || guard.exhausted(),
        )
        .unwrap_or_default();
        per_chain_stats[k]
            .0
            .store(ws.completed as u64, Ordering::Relaxed);
        per_chain_stats[k]
            .1
            .store(ws.eligible_transitions, Ordering::Relaxed);
        per_chain_stats[k]
            .2
            .store(ws.divergences, Ordering::Relaxed);
        per_chain_stats[k].3.store(guard.used(), Ordering::Relaxed);
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    per_chain_stats
        .into_iter()
        .map(|(s, el, dv, ev)| WindowChainStat {
            stats: PooledWarmupStats {
                completed: s.load(Ordering::Relaxed) as usize,
                eligible_transitions: el.load(Ordering::Relaxed),
                divergences: dv.load(Ordering::Relaxed),
            },
            evals: ev.load(Ordering::Relaxed),
        })
        .collect()
}

pub(super) fn window_cost_pairs(ws: &[WindowChainStat]) -> Vec<(usize, u64)> {
    ws.iter().map(|w| (w.stats.completed, w.evals)).collect()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn refresh_steps_across_chains<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) {
    let effective_stop = stop.min(budget.cap());
    let run_one = |_k: usize, st: &mut PooledChainState| {
        // Guard against warmup deadline / budget exhaustion before running Algorithm 4:
        // a refused evaluation returns `-inf`, which would otherwise halve `eps` 20x straight
        // down to the `1e-5` clamp floor and wipe adapted dual-averaging state
        // (`StepSizeRefreshGuard.lean`).
        if deadline.is_some_and(|dl| dl.passed()) || budget.used() >= effective_stop {
            st.shift_step_size_scale(scale_ratio);
            return;
        }
        let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
        let _ = adjust_step_size_after_metric_update_until(
            st,
            &mut eval,
            metric,
            scale_ratio,
            structure_changed,
            seed,
            barrier_idx,
            config,
            || guard.exhausted(),
        );
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    clamp_pooled_step_sizes_after_refresh(states);
}

/// Evaluations per transition.
#[allow(clippy::cast_precision_loss)]
pub(super) fn mean_cost(windows: &[WindowChainStat]) -> f64 {
    let steps: usize = windows.iter().map(|w| w.stats.completed).sum();
    let evals: u64 = windows.iter().map(|w| w.evals).sum();
    if steps > 0 {
        evals as f64 / steps as f64
    } else {
        0.0
    }
}

/// Stage-1 smooth probe gate: defer expensive black-box `ChildFunnels::fit` and `NeckPencil`
/// probes when Stage 1 completed transitions cleanly with zero divergences and low tree cost.
#[inline]
pub(super) fn stage1_defers_heavy_funnel_probes(
    s1_steps: usize,
    s1_divs: u64,
    s1_mean_cost: f64,
) -> bool {
    s1_steps > 0 && s1_divs == 0 && s1_mean_cost <= 48.0
}

/// Stage-2 child-funnel search gate.
///
/// Mandatory guardrail: if Stage 1 deferred `ChildFunnels` because Stage 1 stayed smooth (e.g.
/// chains stayed in a wide funnel mouth), Stage 2 skips `ChildFunnels` while Stage 2 remains
/// smooth (`s2_divs_pre == 0 && s2_cost_pre <= 32.0`) and MUST retry it whenever
/// `s2_divs_pre > 0 || s2_cost_pre > 32.0`.
#[inline]
pub(super) fn stage2_should_search_children(
    whitebox_funnel_edges: usize,
    stage1_child_funnels_tried: bool,
    stage1_child_funnels_deferred: bool,
    s2_divs_pre: u64,
    s2_cost_pre: f64,
) -> bool {
    whitebox_funnel_edges == 0
        && ((!stage1_child_funnels_tried && !stage1_child_funnels_deferred)
            || s2_divs_pre > 0
            || s2_cost_pre > 32.0)
}

/// Uncapped warmup transition budget per chain: allocate `768` only when basin exploration
/// left >= 2 surviving basins (or could not decide); otherwise keep `UNCAPPED_WARMUP_STEPS`
/// (`640`) so Stage 1/2/3 stay `160/240/160` even when Stage 0 is skipped after a unimodal
/// basin screen.
pub(super) const fn uncapped_warmup_steps(multi_basin_warmup: bool) -> usize {
    if multi_basin_warmup {
        768
    } else {
        UNCAPPED_WARMUP_STEPS
    }
}

/// Combined divergence count gated by `v06_early_warmup_exit`: a target that diverged in
/// late Stage 1 (already settled for 80 transitions/chain) or in the Stage-2 probe window
/// is not verified smooth and must complete Stage 2 + Stage 3 rather than exiting early with
/// WALNUTS disabled.
pub(super) const fn early_exit_divergence_count(
    stage1_late_divs: u64,
    stage2_probe_divs: u64,
) -> u32 {
    let total = stage1_late_divs.saturating_add(stage2_probe_divs);
    if total > u32::MAX as u64 {
        u32::MAX
    } else {
        total as u32
    }
}

/// Combined late-warmup divergence count gated by `v06_walnuts_smooth_disable`: 1–2 stray
/// post-midpoint Stage-2 divergences stay below `v06_divergences_escalate` (avoiding heavy
/// `delta_h = base_dh, cap = 5` escalation), but still forbid disabling the light `cap = 3`
/// WALNUTS safety net when Stage 3 happens to see zero divergences.
pub(super) const fn smooth_disable_divergence_count(
    stage2_post_divs: u64,
    stage3_late_divs: u64,
) -> u32 {
    let total = stage2_post_divs.saturating_add(stage3_late_divs);
    if total > u32::MAX as u64 {
        u32::MAX
    } else {
        total as u32
    }
}

/// Whether exact post-midpoint divergences across `stats` are frequent enough to call the
/// target rough (`v06_divergences_escalate`). A single stray one is not.
pub(super) fn divergences_escalate_exact(divergences: u64, eligible_transitions: u64) -> bool {
    let clip = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    v06_divergences_escalate(clip(divergences), clip(eligible_transitions)) == 1
}

#[cfg(test)]
pub(super) fn divergences_escalate(divergences: u64, stats: &[(usize, u64)]) -> bool {
    let transitions: u64 = stats.iter().map(|&(steps, _)| steps as u64).sum();
    divergences_escalate_exact(divergences, transitions)
}
