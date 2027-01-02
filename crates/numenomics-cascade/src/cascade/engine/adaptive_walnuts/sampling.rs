//! Main Adaptive-WALNUTS orchestrator: warmup stages 0..3, transport freeze, and production sampling.

use numenomics_algo::nuts::{
    LowRankDiagMetric, MAX_DENSE_SPD_DIM, MetricAdaptation, NutsConfig, PooledChainState,
    SymplecticIntegrator, adjust_step_size_after_metric_update_until,
    check_omelyan_mn2_production_gate, fit_fisher_diagonal_from_history,
    init_pooled_chain_with_metric, metric_scale_ratio, run_pooled_production_until,
    run_pooled_warmup_window_stats_until,
};
use numenomics_core::rng::PhaseDomain;
use numenomics_kernels::v06_schedule::{
    v06_early_warmup_exit, v06_effective_halving_cap, v06_production_max_tree_depth,
    v06_walnuts_smooth_disable, v06_warmup_stage_end,
};
use numenomics_kernels::v08_envelope::v06_cond_gauss_affordable;

use super::eval::{CascadeTargetEval, ConditionalTransport, mix};
use super::metric::{
    Stage2MixingStats, align_states, cascade_hist_cap, check_energy_tail_ok,
    clamp_post_stage3_step_sizes_upper, clamp_relative_scales, collect_pooled_histories,
    eps_is_aligned, fit_cascade_metric, fit_cascade_metric_with_damping,
    fit_metric_from_pooled_histories, has_collapsed_warmup_step, is_strictly_unimodal_scout,
    measure_stage2_mixing, measure_window_lp_mixing, metric_from_local_chol, metric_is_stable,
    refit_extra_window_pooled_metric, symmetrize_metric, whitened_stage0_matches_gaussian,
    window_lp_rhat_clean,
};
use super::transforms::{
    try_install_cond_gaussian, try_install_neck_pencil, try_install_quadratic_shear,
    try_refine_neck_pencil_complement, undo_funnels,
};
use super::windows::{
    WindowChainStat, divergences_escalate_exact, early_exit_divergence_count, execute_rescue_plan,
    mean_cost, refresh_steps_across_chains, run_window_across_chains,
    smooth_disable_divergence_count, stage1_defers_heavy_funnel_probes,
    stage2_should_search_children, uncapped_warmup_steps, window_completed_transitions,
    window_cost_pairs,
};
use super::{AdaptiveWalnutsOutput, FUNNEL_REEQUIL_STEPS, Stage1RecenterFn, UNCAPPED_WARMUP_STEPS};
use crate::cascade::engine::basin_explorers::{explore_basins, rescue_plan};
use crate::cascade::engine::coordinate_symmetry::CoordinateSymmetry;
use crate::cascade::engine::fisher_damping::{measure_warmup_disagreement, warmup_disagrees};
use crate::cascade::engine::frozen_transport::{
    AdaptingTransport, FrozenDiffeomorphism, unflatten_funnels,
};
use crate::cascade::engine::quadratic_shear::MAX_QUADRATIC_SHEAR_DIM;
use crate::cascade::engine::scout::{DiscoveredBasin, ascends_into_basin, reaches_a_mode};
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::cascade::engine::trace;
use crate::cascade::engine::warmup_split::{RunLeft, WarmupWindow};
use crate::cascade::engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, OutputContract, RefTarget,
};
use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget, LocalBudgetGuard, Stopwatch};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::{EvalCounter, Target};

/// Execute Layer-1 Black-Box Adaptive-WALNUTS given surviving Phase-0 basins.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_adaptive_walnuts<T: Target + Sync>(
    target: &T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    run_adaptive_walnuts_with_counter(
        target,
        cfg,
        basins,
        budget,
        None,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        diag,
    )
}

/// Execute Layer-1 Black-Box Adaptive-WALNUTS, optionally snapshotting `inner_counter`
/// directly at the warmup/sampling boundary for exact inner-eval accounting (e.g. under
/// Schur collapse).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_adaptive_walnuts_with_counter<T: Target + Sync>(
    target: &T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    let mut wrapped = RefTarget(target);
    run_adaptive_walnuts_mut(
        &mut wrapped,
        cfg,
        basins,
        &[],
        false,
        budget,
        inner_counter,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        None,
        None,
        None,
        diag,
    )
}

/// Decision of [`basins_to_weigh`] on whether Phase-0 scout candidates require multi-basin
/// exploration or collapse to a single confirmed mode.
pub(super) enum BasinWeighPlan<'a> {
    /// No scouted basins available.
    None,
    /// All scout candidates belong to one converged mode `anchor`; skip `explore_basins` and
    /// seed Stage-0 starts/metric from `anchor`.
    SingleMode(&'a DiscoveredBasin),
    /// Multiple distinct (or unconfirmed unconverged) candidates require [`explore_basins`].
    Explore(Vec<&'a DiscoveredBasin>),
}

impl BasinWeighPlan<'_> {
    #[cfg(test)]
    pub(super) fn explore_len(&self) -> usize {
        match self {
            Self::Explore(v) => v.len(),
            Self::None | Self::SingleMode(_) => 0,
        }
    }
}

/// The scouted basins to weigh before the chains commit to any, or [`BasinWeighPlan::SingleMode`]
/// if the scout (plus finite-chord uphill deduplication of unconverged stalls) leaves a single
/// converged mode.
///
/// Pruned ones take part if they converged. The others are stalls in the tail, which every
/// heavy-tailed target has. A start that found no mode does not show which basin it is in, so it
/// counts as one of its own when the chance of an unseen basin is bounded (`BasinReport`). If none
/// found one, that bound is one, and a single candidate is no sign of a single basin.
/// `reaches_a_mode` tells whether such a candidate only ran out of evaluations.
///
/// Distinct **converged** scout basins are NEVER merged or dropped here. Only **unconverged**
/// stalls are tested via `same_basin_as_anchor` against existing converged anchors (ordered
/// internally by `mode_lp` descending for testing only). Surviving candidates are always returned
/// in the original survivor-first, mass-ranked order (`kept` followed by converged `pruned`) so
/// downstream `MAX_SCOUTED` truncation never evicts a broad high-mass mode behind narrow
/// high-density traps.
pub(super) fn basins_to_weigh<'a>(
    kept: &'a [DiscoveredBasin],
    pruned: &'a [DiscoveredBasin],
    reaches_a_mode: impl FnOnce(&DiscoveredBasin) -> bool,
    mut same_basin_as_anchor: impl FnMut(&DiscoveredBasin, &DiscoveredBasin) -> bool,
) -> BasinWeighPlan<'a> {
    let scouted: Vec<&DiscoveredBasin> = kept
        .iter()
        .chain(pruned.iter().filter(|b| b.converged))
        .collect();
    if scouted.is_empty() {
        return BasinWeighPlan::None;
    }
    if scouted.len() == 1 {
        let only = scouted[0];
        return if only.converged || reaches_a_mode(only) {
            BasinWeighPlan::SingleMode(only)
        } else {
            BasinWeighPlan::Explore(scouted)
        };
    }
    // Collect converged anchors (sorted internally by `mode_lp` descending for testing order only).
    // Distinct converged scout basins are never merged here; only unconverged stalls are tested.
    let mut anchors: Vec<&'a DiscoveredBasin> =
        scouted.iter().copied().filter(|b| b.converged).collect();
    if anchors.is_empty() {
        return BasinWeighPlan::Explore(scouted);
    }
    anchors.sort_by(|a, b| b.mode_lp.total_cmp(&a.mode_lp));

    // Preserve the original survivor-first, mass-ranked order of `scouted` so `MAX_SCOUTED`
    // truncation in `explore_basins` never evicts a broad high-mass mode behind narrow traps.
    let mut surviving: Vec<&'a DiscoveredBasin> = Vec::with_capacity(scouted.len());
    for &cand in &scouted {
        if !cand.converged && anchors.iter().any(|&a| same_basin_as_anchor(cand, a)) {
            continue;
        }
        surviving.push(cand);
    }
    match surviving[..] {
        [only] if only.converged => BasinWeighPlan::SingleMode(only),
        _ => BasinWeighPlan::Explore(surviving),
    }
}

/// Full internal entry point supporting exchangeable `plate_blocks` and an optional Stage-1
/// white-box partial non-centering hook invoked with exclusive `&mut T`.
///
/// Given a symmetry, the chains warm up in one copy of the posterior and mostly stay there: the
/// caller has to spread the draws ([`CoordinateSymmetry::spread`]).
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
pub(crate) fn run_adaptive_walnuts_mut<T: Target + Sync>(
    target: &mut T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    pruned_basins: &[DiscoveredBasin],
    scout_multimodal: bool,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    symmetry: Option<&CoordinateSymmetry>,
    mut diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let uncapped = cfg.max_evals == 0;
    let parallel = cfg.parallel_chains && c > 1;
    let kernel_warm_start = clock.elapsed();
    let kernel_warm_evals_start = budget.used();

    diag.kernel = Some(CascadeKernel::AdaptiveWalnuts);

    let aborted_output = |mut d_out: CascadeDiagnostics| {
        d_out.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        d_out.sampling_evals = d_out.total_evals.saturating_sub(d_out.warmup_evals);
        d_out.total_seconds = clock.elapsed();
        d_out.sampling_seconds = (d_out.total_seconds - d_out.warmup_seconds).max(0.0);
        AdaptiveWalnutsOutput {
            chains: Vec::new(),
            diagnostics: d_out,
            abstain_reason: Some("aborted by fail-closed target guard".to_owned()),
            symmetry_refuted: false,
            frozen_transport: None,
            frozen_z_chains: None,
        }
    };
    if budget.is_aborted() {
        return aborted_output(diag);
    }

    let n_converged_unpruned = basins.iter().filter(|b| b.converged).count();
    let ln_copies = symmetry.map_or(0.0, CoordinateSymmetry::ln_order);
    let window = WarmupWindow {
        stop: warm_stop,
        deadline: warm_deadline,
    };
    let left = RunLeft {
        budget,
        clock,
        deadline,
    };
    let (single_anchor, scouted) = if uncapped
        && CascadeConfig::basin_exploration_eligible_with_scout(
            d,
            scout_multimodal,
            basins,
            pruned_basins,
        )
        && !window.over(budget)
    {
        let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
        match basins_to_weigh(
            basins,
            pruned_basins,
            |b| reaches_a_mode(&guard, b),
            |cand, anchor| !guard.exhausted() && ascends_into_basin(&guard, cand, anchor),
        ) {
            BasinWeighPlan::None => (None, Vec::new()),
            BasinWeighPlan::SingleMode(anchor) => (Some(anchor), Vec::new()),
            BasinWeighPlan::Explore(v) => (None, v),
        }
    } else {
        (None, Vec::new())
    };
    let searches = !scouted.is_empty();
    let (starts, multi_basin_warmup) = if searches {
        let (starts, report) = explore_basins(
            &*target,
            cfg.seed,
            &scouted,
            n_converged_unpruned,
            c,
            budget,
            window.for_search(left),
            parallel,
            symmetry,
        );
        trace::event(cfg.trace.as_ref(), "explorers", || {
            serde_json::json!({
                "explorers": report.n_explorers,
                "basins": report.n_basins,
                "negligible": report.n_negligible,
                "runner_up_gap": report.runner_up_gap,
                "undiscovered": report.undiscovered,
                "screened": report.screened,
                "rounds": report.rounds.iter().map(|r| serde_json::json!({
                    "explore_evals": r.explore_evals,
                    "weigh_evals": r.weigh_evals,
                    "basins": r.basins.iter().map(|(n, m)| serde_json::json!({
                        "explorers": n,
                        "log_mass": m.map(|m| [m.lower, m.value, m.upper]),
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
                "evals": budget.used().saturating_sub(kernel_warm_evals_start),
                "seconds": clock.elapsed() - kernel_warm_start,
                "decided": starts.is_some() && !report.cut_short,
                "cut_short": report.cut_short,
            })
        });
        diag.n_basin_explorers = report.n_explorers;
        diag.notes.push(report.to_string());
        let multi_basin = starts.is_none() || report.cut_short || report.n_surviving_basins() >= 2;
        (starts, multi_basin)
    } else {
        (None, false)
    };
    let WarmupWindow {
        stop: warm_stop,
        deadline: warm_deadline,
    } = window.for_kernel(left, searches);

    // Determine warmup transition budget per chain: allocate extra multimodal warmup (768) only
    // when basin exploration left >= 2 surviving basins (or could not decide). When exploration
    // confirmed a single surviving basin and supplied warm typical-set starts, fitted metric, and
    // adapted step size, skip Stage-0 burn-in and keep smooth early-warmup exit eligibility while
    // retaining full Stage 1/2/3 lengths (160/240/160) so rough/funnel targets do not under-warm.
    let explored_unimodal = starts.is_some() && !multi_basin_warmup;
    let n_warmup: usize = if let Some(req) = cfg.warmup_steps {
        let base = req.max(200);
        if uncapped {
            base
        } else {
            let warm_left = warm_stop.saturating_sub(budget.used());
            let est_per_chain = (warm_left / (c as u64 * 12)).clamp(80, base as u64);
            est_per_chain as usize
        }
    } else if uncapped {
        uncapped_warmup_steps(multi_basin_warmup)
    } else {
        let warm_left = warm_stop.saturating_sub(budget.used());
        let est_per_chain = (warm_left / (c as u64 * 12)).clamp(80, UNCAPPED_WARMUP_STEPS as u64);
        est_per_chain as usize
    };
    let s0 = v06_warmup_stage_end(n_warmup as u32, 0) as usize;
    let s1 = v06_warmup_stage_end(n_warmup as u32, 1) as usize;
    let s2 = v06_warmup_stage_end(n_warmup as u32, 2) as usize;
    let s3 = v06_warmup_stage_end(n_warmup as u32, 3) as usize;

    let (init_starts, explored_metric, explored_step_size) = match starts {
        Some(s) => (s.positions, Some(s.metric), s.step_size),
        None => (Vec::new(), None, None),
    };
    let explored = explored_metric.is_some();
    // Reuse Phase-0 `local_chol` for medium-D single-basin targets (`8 <= d <= max_dense_dim`).
    // At low dimension (`d < 8`), Stage-0/1 diagonal equilibration is negligible cost while a
    // single skewed/boundary-hugging scale parameter (e.g. `sigma > 0`) can dominate the MAP
    // Hessian relative to the bulk posterior.
    let mut metric_seeded_from_chol = false;
    let seed_single = single_anchor.filter(|a| a.local_chol.is_some());
    let mut metric = if let Some(m) = explored_metric {
        m
    } else if let Some(anchor) = seed_single {
        if cfg.allow_dense_metric
            && d >= 8
            && d <= cfg.max_dense_dim.min(MAX_DENSE_SPD_DIM)
            && let Some(ref chol) = anchor.local_chol
            && let Some(m_chol) = metric_from_local_chol(chol, &anchor.diag_scale, d)
        {
            metric_seeded_from_chol = true;
            m_chol
        } else {
            let clamped = clamp_relative_scales(&anchor.diag_scale);
            LowRankDiagMetric::from_diag_scales(&clamped)
        }
    } else if let Some(b0) = basins.first() {
        if basins.len() == 1
            && cfg.allow_dense_metric
            && d >= 8
            && d <= cfg.max_dense_dim.min(MAX_DENSE_SPD_DIM)
            && let Some(ref chol) = b0.local_chol
            && let Some(m_chol) = metric_from_local_chol(chol, &b0.diag_scale, d)
        {
            metric_seeded_from_chol = true;
            m_chol
        } else {
            let clamped = clamp_relative_scales(&b0.diag_scale);
            LowRankDiagMetric::from_diag_scales(&clamped)
        }
    } else {
        LowRankDiagMetric::diagonal(&vec![1.0; d])
    };

    let init_starts: Vec<Vec<f64>> = if init_starts.len() == c {
        init_starts
    } else {
        (0..c)
            .map(|k| {
                let mut rng = sampling::stream(
                    cfg.seed,
                    PhaseDomain::Pilot,
                    k as u64,
                    StreamTag::Proposal,
                    10,
                );
                if let Some(b) = seed_single {
                    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                    if metric_seeded_from_chol
                        && let Some(ref chol) = b.local_chol
                        && chol.len() == d * d
                        && chol.iter().all(|v| v.is_finite())
                    {
                        let step = crate::linalg::mul_lower(chol, d, &z);
                        if step.iter().all(|v| v.is_finite()) {
                            (0..d).map(|j| b.mode[j] + 0.25 * step[j]).collect()
                        } else {
                            (0..d)
                                .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                                .collect()
                        }
                    } else {
                        (0..d)
                            .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                            .collect()
                    }
                } else if basins.is_empty() {
                    (0..d).map(|_| 0.5 * rng.normal_f64()).collect()
                } else {
                    let b = &basins[k % basins.len()];
                    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                    if metric_seeded_from_chol
                        && let Some(ref chol) = b.local_chol
                        && chol.len() == d * d
                        && chol.iter().all(|v| v.is_finite())
                    {
                        let step = crate::linalg::mul_lower(chol, d, &z);
                        if step.iter().all(|v| v.is_finite()) {
                            (0..d).map(|j| b.mode[j] + 0.25 * step[j]).collect()
                        } else {
                            (0..d)
                                .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                                .collect()
                        }
                    } else {
                        (0..d)
                            .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                            .collect()
                    }
                }
            })
            .collect()
    };

    let mut base_cfg = NutsConfig {
        target_accept: 0.80,
        max_tree_depth: 10,
        adapt_mass_matrix: true,
        metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
        enable_walnuts_microstep: false,
        walnuts_always_in_production: false,
        walnuts_randomized: true,
        walnuts_delta_h: 0.5,
        walnuts_max_halvings: 4,
        integrator: if cfg.use_omelyan_mn2 {
            SymplecticIntegrator::OmelyanMn2
        } else {
            SymplecticIntegrator::Leapfrog
        },
        ..NutsConfig::default()
    };

    let mut cond_gaussian: Option<ConditionalTransport> = None;
    let mut cg_note: Option<String> = None;
    let mut funnels: Vec<SubspaceFunnel> = Vec::new();
    let mut stage1_quadratic_shear_tried = false;

    let init_results: Vec<Result<PooledChainState, String>> = {
        let t_ref = &*target;
        let m_ref = &metric;
        let init_one = |k: usize| -> Result<PooledChainState, String> {
            let guard = LocalBudgetGuard::new(t_ref, budget, warm_stop, u64::MAX, warm_deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, None, &[]);
            let cand: &[f64] = &init_starts[k];
            let fallback_zero = vec![0.0; d];
            let cands: [&[f64]; 2] = [cand, &fallback_zero];
            let mut st = init_pooled_chain_with_metric(
                &mut eval,
                d,
                k as u32,
                mix(cfg.seed, 100, k as u64),
                &base_cfg,
                &cands,
                m_ref,
            )
            .map_err(|e| e.to_string())?;
            if guard.exhausted() {
                if deadline.is_some_and(|dl| dl.passed()) || budget.used() >= budget.cap() {
                    return Err("the budget ended before it had a step size".to_owned());
                }
                // `find_reasonable_step_size` inside `init_pooled_chain_with_metric` was aborted
                // by warmup deadline / budget exhaustion while overall run budget remains, falling
                // back to the `1e-5` floor. Replace the poisoned floor with a metric-preconditioned
                // default step size (`0.25 * d^{-1/4}`).
                let fallback_eps = (0.25 / (d.max(1) as f64).powf(0.25)).clamp(1e-4, 1.0);
                st.soft_recenter_step_size(fallback_eps);
            } else if let Some(eps) = explored_step_size {
                st.soft_recenter_step_size(eps.clamp(1e-7, 5.0));
            }
            Ok(st)
        };
        if parallel {
            par_map(c, init_one)
        } else {
            (0..c).map(init_one).collect()
        }
    };

    let mut states: Vec<PooledChainState> = Vec::with_capacity(c);
    for r in init_results {
        match r {
            Ok(st) => states.push(st),
            Err(reason) => {
                diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_seconds = clock.elapsed();
                return AdaptiveWalnutsOutput {
                    chains: Vec::new(),
                    diagnostics: diag,
                    abstain_reason: Some(format!("Adaptive-WALNUTS chain init failed: {reason}")),
                    symmetry_refuted: false,
                    frozen_transport: None,
                    frozen_z_chains: None,
                };
            }
        }
    }

    let warm_seed = mix(cfg.seed, 200, 0);
    let mut step_cursor = 0_usize;
    let mut total_warmup_chain_transitions = 0_usize;
    let mut n_rescues = 0_usize;
    let mut symmetry_connected = false;
    let mut stage1_metric_symmetrized = false;
    let mut stage1_late_divs = 0_u64;
    let mut stage1_smooth = false;
    let mut stage1_child_funnels_tried = false;
    let mut stage1_child_funnels_deferred = false;
    let mut fisher_damping_active = false;
    let mut fisher_shrinkage_alpha = 0.0_f64;
    let mut warmup_extra_windows = 0_usize;
    let mut warmup_freeze_rhat: Option<f64> = None;
    let mut warmup_freeze_scale_ratio: Option<f64> = None;

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    // ------------------------------------------------------------------------
    // Stage 0: Fast equilibration (`0..s0`, max_tree_depth = 5) -> Diagonal Fisher metric.
    // Skipped when basin exploration already confirmed a single surviving basin and supplied
    // warm typical-set starts, fitted metric, and adapted step size.
    // ------------------------------------------------------------------------
    let mut metric_is_map_chol = metric_seeded_from_chol;
    if explored_unimodal && explored_step_size.is_some() {
        step_cursor = s0;
    } else if s0 > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) {
        let mut cfg0 = base_cfg.clone();
        cfg0.max_tree_depth = 5;
        let slow0 = (s0 / 3).min(s0);
        let allow0 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 4).max(1)
        };
        let ws0 = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            0,
            s0,
            slow0,
            s0,
            s0,
            warm_seed,
            &cfg0,
            budget,
            warm_stop,
            allow0,
            warm_deadline,
            parallel,
        );
        step_cursor = s0;
        total_warmup_chain_transitions += window_completed_transitions(&ws0);
        if budget.is_aborted() {
            return aborted_output(diag);
        }
        let cost = window_cost_pairs(&ws0);
        trace::stage(cfg.trace.as_ref(), "stage0", &states, &metric, &cost);

        let old_ld = metric.log_det_inv_mass();
        // The search has fitted a metric to more draws than this stage has. When Stage 0 was
        // seeded with Phase-0 `local_chol` (`8 <= d <= 96`) and equilibrated cleanly with zero
        // divergences and `>= 64` draws whose whitened `(u, h)` coordinates individually satisfy
        // `Var(u_j) ≈ 1` and `Var(h_j) ≈ 1`, preserve the dense correlation structure into Stage 1
        // instead of discarding it back to diagonal.
        let s0_divs: u64 = ws0.iter().map(|w| w.stats.divergences).sum();
        let keep_chol_metric = metric_seeded_from_chol && s0_divs == 0 && {
            let (s0_pos, s0_grad) = collect_pooled_histories(&states, 512);
            if s0_pos.len() >= 64 {
                let mut u_list = Vec::with_capacity(s0_pos.len());
                let mut h_list = Vec::with_capacity(s0_pos.len());
                for (x, g) in s0_pos.iter().zip(&s0_grad) {
                    let mut u = vec![0.0_f64; d];
                    let mut h = vec![0.0_f64; d];
                    metric.apply_sqrt_mass_transpose(x, &mut u);
                    metric.apply_whiten_force(g, &mut h);
                    u_list.push(u);
                    h_list.push(h);
                }
                whitened_stage0_matches_gaussian(&u_list, &h_list, d)
            } else {
                false
            }
        };
        metric_is_map_chol = !explored && keep_chol_metric;
        let s0_samples: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
        let new_metric = if explored || keep_chol_metric {
            metric.clone()
        } else if d <= 64 && s0_divs <= 4 && s0_samples >= 96 {
            fit_cascade_metric(
                &states,
                &metric,
                cfg.allow_dense_metric,
                cfg.max_dense_dim.min(64),
                false,
                Some(0.35),
                Some(16),
                None,
            )
        } else {
            fit_cascade_metric(&states, &metric, false, 0, true, None, None, None)
        };
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
        }
        refresh_steps_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            scale,
            !(0.35..=3.0).contains(&scale),
            warm_seed,
            1,
            &base_cfg,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );
    }

    // ------------------------------------------------------------------------
    // Stage 1 (`s0..s1`, max_tree_depth = 7):
    //   - Rescue of chains that stalled or sit in a basin of negligible mass
    //   - Optional white-box partial non-centering (`alpha_c` adaptation)
    //   - Black-box CondGaussianTransport (`35 + 4d` metered probes), falling back
    //     to SubspaceFunnel when declined
    //   - First Dense / plate-shared / high-rank BdLr Fisher metric install
    // ------------------------------------------------------------------------
    if s1 > step_cursor && !warm_deadline.is_some_and(|dl| dl.passed()) && !budget.is_aborted() {
        let mut cfg1 = base_cfg.clone();
        cfg1.max_tree_depth = 7;
        let allow1 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 3).max(1)
        };
        let ws1 = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            step_cursor,
            s1,
            step_cursor,
            s1,
            step_cursor,
            warm_seed,
            &cfg1,
            budget,
            warm_stop,
            allow1,
            warm_deadline,
            parallel,
        );
        step_cursor = s1;
        total_warmup_chain_transitions += window_completed_transitions(&ws1);
        if budget.is_aborted() {
            return aborted_output(diag);
        }
        let cost = window_cost_pairs(&ws1);
        trace::stage(cfg.trace.as_ref(), "stage1", &states, &metric, &cost);

        if let Some(symmetry) = symmetry {
            let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            let draws: Vec<&Vec<f64>> = (states.iter())
                .flat_map(|s| s.adapter_histories().0)
                .collect();
            let holds = symmetry.holds_at(&draws, warm_seed, |x| guard.log_density(x));
            // Without evaluations there is no telling.
            if !holds && !guard.exhausted() {
                return AdaptiveWalnutsOutput {
                    chains: Vec::new(),
                    diagnostics: diag,
                    abstain_reason: None,
                    symmetry_refuted: true,
                    frozen_transport: None,
                    frozen_z_chains: None,
                };
            }
            if cond_gaussian.is_none() && funnels.is_empty() {
                symmetry_connected |= symmetry.has_copy_crossing(&states);
            }
        }
        if !symmetry_connected {
            let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            align_states(&mut states, symmetry, |x| guard.log_density(x));
        }

        let rplan = {
            let guard = LocalBudgetGuard::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
            rescue_plan(
                &states,
                &metric,
                warm_seed,
                1,
                ln_copies,
                |w| eval.log_density_or_neg_inf(w),
                || guard.exhausted(),
            )
        };
        n_rescues += execute_rescue_plan(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &rplan,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );

        // Optional Stage-1 white-box partial non-centering (exclusive `&mut T` barrier).
        // Kept gated to `symmetry.is_none()`: on sign-flipping hierarchical BNNs, forcing
        // `center = 0` under orbit-equivariant partial centering regressed mixing and wall time
        // relative to pure NCP + PlateShared metric (`friends_digits_bnn` and
        // `friends_breast_cancer_bnn`).
        if let Some(recenter) = stage1_recenter
            && symmetry.is_none()
        {
            let whitened_coords = recenter(
                target,
                &mut states,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );
            if !whitened_coords.is_empty() {
                let rq_t0 = clock.elapsed();
                let rq_e0 = budget.used();
                // Preserve the Stage-1 diagonal Fisher scales of all untouched coordinates
                // (global parameters, hyperparameters, and non-whitened children) and reset only
                // the newly whitened child coordinates to unit scale (1.0), avoiding an
                // unpreconditioned 120-step re-equilibration window on anisotropic models.
                if budget.is_aborted() {
                    return aborted_output(diag);
                }

                let old_ld = metric.log_det_inv_mass();
                let s1_diag =
                    fit_cascade_metric(&states, &metric, false, 0, true, None, None, None);
                let mut diag_scales = s1_diag.diag_scales().to_vec();
                for &c_idx in &whitened_coords {
                    if c_idx < diag_scales.len() {
                        diag_scales[c_idx] = 1.0;
                    }
                }
                metric = LowRankDiagMetric::from_diag_scales(&diag_scales);
                let scale = metric_scale_ratio(old_ld, metric.log_det_inv_mass(), d);
                for st in &mut states {
                    st.reset_adapter_after_reparam();
                    st.clear_late_divergences();
                }
                refresh_steps_across_chains(
                    &*target,
                    cond_gaussian.as_ref(),
                    &funnels,
                    &mut states,
                    &metric,
                    scale,
                    true,
                    warm_seed,
                    2,
                    &base_cfg,
                    budget,
                    warm_stop,
                    warm_deadline,
                    parallel,
                );
                let mut cfg_rq = base_cfg.clone();
                cfg_rq.max_tree_depth = 7;
                let end = step_cursor + FUNNEL_REEQUIL_STEPS;
                let ws_rq = run_window_across_chains(
                    &*target,
                    cond_gaussian.as_ref(),
                    &funnels,
                    &mut states,
                    &metric,
                    step_cursor,
                    end,
                    step_cursor + 30,
                    end,
                    step_cursor + 20,
                    mix(warm_seed, 203, 1),
                    &cfg_rq,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                );
                step_cursor = end;
                total_warmup_chain_transitions += window_completed_transitions(&ws_rq);
                trace::event(cfg.trace.as_ref(), "stage1_recenter", || {
                    serde_json::json!({
                        "whitened": whitened_coords.len(),
                        "evals": budget.used().saturating_sub(rq_e0),
                        "seconds": clock.elapsed() - rq_t0,
                    })
                });
            }
        }

        if cfg.enable_funnel && !budget.is_aborted() {
            let s1_steps: usize = ws1.iter().map(|w| w.stats.completed).sum();
            let s1_divs_pre: u64 = ws1
                .iter()
                .map(|w| w.stats.divergences)
                .sum::<u64>()
                .max(states.iter().map(|s| s.late_warmup_divergences).sum());
            let s1_cost_pre = mean_cost(&ws1);
            stage1_smooth = stage1_defers_heavy_funnel_probes(s1_steps, s1_divs_pre, s1_cost_pre);
            let mut transform_installed = false;
            let cg_warm_left = if uncapped {
                u64::MAX
            } else {
                warm_stop.saturating_sub(budget.used())
            };
            let s1_has_funnel_signal = if stage1_smooth {
                let s1_histories: Vec<_> = states
                    .iter()
                    .map(PooledChainState::adapter_histories)
                    .collect();
                SubspaceFunnel::has_funnel_signal_histories(&s1_histories)
            } else {
                true
            };
            if diag.whitebox_funnel_edges == 0
                && s1_has_funnel_signal
                && v06_cond_gauss_affordable(d as u64, cg_warm_left) != 0
                && cond_gaussian.is_none()
                && funnels.is_empty()
            {
                let cg_t0 = clock.elapsed();
                let cg_e0 = budget.used();
                let cg_res = try_install_cond_gaussian(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    step_cursor,
                    warm_seed,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_cond_gaussian", || {
                    serde_json::json!({
                        "installed": cg_res.is_some(),
                        "evals": budget.used().saturating_sub(cg_e0),
                        "seconds": clock.elapsed() - cg_t0,
                    })
                });
                if let Some((ws_cg, note)) = cg_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_cg);
                    transform_installed = true;
                }
            }
            // On high-dimensional unpeeled rough targets (`d > 64`), run `NeckPencil` BEFORE
            // `SubspaceFunnel` so multi-driver hierarchical funnels recover all drivers jointly
            // with seed-stable Hessians instead of a partial single-driver `SubspaceFunnel`
            // blocking `NeckPencil`. Non-funnels reject in the cheap ~32-48 eval prescreen and
            // fall straight through to `undo_funnels`.
            if !transform_installed
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && diag.whitebox_schur_eliminated == 0
                && !stage1_smooth
                && !budget.is_aborted()
                && d > 64
            {
                let np_t0 = clock.elapsed();
                let np_e0 = budget.used();
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_precision_loss,
                    clippy::cast_sign_loss
                )]
                let np_work = (mean_cost(&ws1).max(16.0)
                    * (states.len() * (n + s3.saturating_sub(step_cursor))) as f64)
                    as u64;
                #[allow(clippy::cast_precision_loss)]
                let sec_per_eval = clock.elapsed() / budget.used().max(1) as f64;
                let (np_res, np_diag) = try_install_neck_pencil(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    np_work,
                    sec_per_eval,
                    step_cursor,
                    warm_seed,
                    0,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_neck_pencil", || {
                    serde_json::json!({
                        "installed": np_res.is_some(),
                        "evals": budget.used().saturating_sub(np_e0),
                        "seconds": clock.elapsed() - np_t0,
                        "n_drivers": np_diag.n_drivers,
                        "child_ranks": np_diag.child_ranks,
                        "complement_dim": np_diag.complement_dim,
                        "reject_reason": np_diag.reject_reason,
                        "min_prior_frac": np_diag.min_prior_frac_observed,
                        "max_neck_mass_rate": np_diag.max_neck_mass_rate_observed,
                        "candidate_neck_mass_rates": np_diag.candidate_neck_mass_rates,
                        "max_roundtrip_err": np_diag.max_roundtrip_err,
                        "max_vjp_err": np_diag.max_vjp_err,
                    })
                });
                if let Some((ws_np, note)) = np_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_np);
                    transform_installed = true;
                }
            }
            if !transform_installed && !budget.is_aborted() {
                if diag.whitebox_funnel_edges == 0 && stage1_smooth {
                    stage1_child_funnels_deferred = true;
                }
                let uf_t0 = clock.elapsed();
                let uf_e0 = budget.used();
                let uf_res = undo_funnels(
                    &*target,
                    &mut cond_gaussian,
                    &mut funnels,
                    &mut states,
                    &mut metric,
                    diag.whitebox_funnel_edges == 0 && !stage1_smooth,
                    s1_cost_pre,
                    n + s3.saturating_sub(step_cursor),
                    step_cursor,
                    warm_seed,
                    0,
                    &clock,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    &mut stage1_child_funnels_tried,
                );
                trace::event(cfg.trace.as_ref(), "stage1_undo_funnels", || {
                    serde_json::json!({
                        "installed": uf_res.is_some(),
                        "deferred_smooth": stage1_smooth,
                        "evals": budget.used().saturating_sub(uf_e0),
                        "seconds": clock.elapsed() - uf_t0,
                    })
                });
                if let Some(undone) = uf_res {
                    step_cursor += undone.steps;
                    total_warmup_chain_transitions += undone.completed_chain_transitions;
                    cg_note = undone.note;
                }
            }
            if cfg.enable_funnel
                && cfg.enable_quadratic_shear
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && !budget.is_aborted()
                && (2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d)
            {
                let qs_t0 = clock.elapsed();
                let qs_e0 = budget.used();
                stage1_quadratic_shear_tried = true;
                let (qs_res, qs_diag) = try_install_quadratic_shear(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    step_cursor,
                    warm_seed,
                    0,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_quadratic_shear", || {
                    serde_json::json!({
                        "installed": qs_res.is_some(),
                        "evals": budget.used().saturating_sub(qs_e0),
                        "seconds": clock.elapsed() - qs_t0,
                        "n_predictors": qs_diag.n_predictors,
                        "n_curved_children": qs_diag.n_curved_children,
                        "rho_frob_before": qs_diag.rho_frob_before,
                        "rho_frob_after": qs_diag.rho_frob_after,
                        "reject_reason": qs_diag.reject_reason,
                    })
                });
                if let Some((ws_qs, note)) = qs_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_qs);
                }
            }
        }

        if budget.is_aborted() {
            return aborted_output(diag);
        }

        let old_ld = metric.log_det_inv_mass();
        let old_dense = metric.has_dense();
        let old_plate = metric.has_plate();
        let old_rank = metric.rank();
        let s1_divs: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
        stage1_late_divs = s1_divs;
        let (mut new_metric, s1_alpha) = fit_cascade_metric_with_damping(
            &states,
            &metric,
            cfg.allow_dense_metric,
            cfg.max_dense_dim,
            false,
            if s1_divs >= 6 { Some(0.45) } else { None },
            None,
            plate_blocks,
            &cfg.fisher_damping,
        );
        if let Some(alpha) = s1_alpha {
            fisher_damping_active = true;
            fisher_shrinkage_alpha = alpha;
        } else {
            fisher_damping_active = false;
            fisher_shrinkage_alpha = 0.0;
        }
        if symmetry_connected
            && cond_gaussian.is_none()
            && funnels.is_empty()
            && let Some(sym) = symmetry
        {
            new_metric = symmetrize_metric(new_metric, sym, cfg.allow_dense_metric, plate_blocks);
            stage1_metric_symmetrized = true;
        }
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        let struct_changed = old_dense != new_metric.has_dense()
            || old_plate != new_metric.has_plate()
            || (old_rank == 0) != (new_metric.rank() == 0)
            || !(0.35..=3.0).contains(&scale)
            || (metric_is_map_chol && !metric_is_stable(&metric, &new_metric));
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
            st.clear_late_divergences();
        }
        refresh_steps_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            scale,
            struct_changed,
            warm_seed,
            3,
            &base_cfg,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );
    }

    // ------------------------------------------------------------------------
    // Stage 2 (`s1..s2`, max_tree_depth = 9 for d <= 100, 8 for d > 100 or capped):
    //   - Optional strict smooth early-warmup exit checkpoint (~step 256..272) via
    //     Anneal-verified `v06_early_warmup_exit`
    //   - Main pooled metric-estimation window under the Stage-1 metric
    //   - Second rescue
    //   - Fit & FREEZE final metric permanently!
    // ------------------------------------------------------------------------
    let stage2_len = s2.saturating_sub(s1);
    let stage2_end = step_cursor + stage2_len;
    let mut stage2_rough = false;
    let mut stage2_post_divs = 0_u64;
    let mut stage2_energy_ok = false;
    let mut early_exit_taken = false;
    let mut high_d_stiff_funnel = false;
    let mut stage2_probe_clean = false;
    let mut s2_saturated_high_d = false;
    let mut s2_mix_clean = false;
    let mut s2_mix_stats: Option<Stage2MixingStats> = None;
    if stage2_len > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) && !budget.is_aborted() {
        let mut cfg2 = base_cfg.clone();
        cfg2.max_tree_depth = if uncapped && d <= 100 { 9 } else { 8 };
        let allow2 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 2).max(1)
        };

        let can_check_early_exit = uncapped
            && !multi_basin_warmup
            && funnels.is_empty()
            && cond_gaussian.is_none()
            && step_cursor >= 200
            && stage2_len >= 64
            && d <= 160;

        let stage2_start = step_cursor;
        let stage2_div_start = stage2_start + (stage2_end - stage2_start) / 2;
        debug_assert_eq!(usize::midpoint(stage2_start, stage2_end), stage2_div_start);

        let mut s2_ws: Vec<WindowChainStat> = Vec::new();
        if can_check_early_exit {
            let probe_len = 256_usize
                .saturating_sub(step_cursor)
                .max(32)
                .min(stage2_len);
            let probe_end = step_cursor + probe_len;
            let ws2a = run_window_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                step_cursor,
                probe_end,
                stage2_start,
                probe_end,
                stage2_start,
                warm_seed,
                &cfg2,
                budget,
                warm_stop,
                allow2,
                warm_deadline,
                parallel,
            );
            step_cursor = probe_end;
            total_warmup_chain_transitions += window_completed_transitions(&ws2a);
            if budget.is_aborted() {
                return aborted_output(diag);
            }

            let s2a_elig: u64 = ws2a.iter().map(|w| w.stats.eligible_transitions).sum();
            let s2a_divs: u64 = ws2a.iter().map(|w| w.stats.divergences).sum();
            let early_exit_divs = early_exit_divergence_count(stage1_late_divs, s2a_divs);
            if let Some(sym) = symmetry
                && cond_gaussian.is_none()
                && funnels.is_empty()
            {
                symmetry_connected |= sym.has_copy_crossing(&states);
            }
            // On short probe windows (`probe_samples < (6 * d).max(256)`), refitting a fresh
            // Dense/BdLr metric on ~128 draws suffers sample-size rank/block mismatch against the
            // 640-draw Stage-1 metric. Test out-of-sample stability directly in `metric`-whitened
            // coordinates (`u = S^{-1} x`, `h = S^T g`), where any converged metric (Dense, Plate,
            // BdLr, or Diagonal) satisfies `Cov(u) = Cov(h) = I_d` along all coordinates, adjacent
            // pairs, and Rademacher directions with finite-sample-calibrated bounds.
            let probe_samples: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
            let use_whitened_probe = probe_samples < (6 * d).max(256);
            let geom_stable = if use_whitened_probe {
                let (probe_pos, probe_grad) = collect_pooled_histories(&states, 1024);
                let n_p = probe_pos.len();
                if n_p < 16 {
                    false
                } else {
                    let mut u_list: Vec<Vec<f64>> = Vec::with_capacity(n_p);
                    let mut h_list: Vec<Vec<f64>> = Vec::with_capacity(n_p);
                    for (x, g) in probe_pos.iter().zip(&probe_grad) {
                        let mut u = vec![0.0_f64; d];
                        let mut h = vec![0.0_f64; d];
                        metric.apply_sqrt_mass_transpose(x, &mut u);
                        metric.apply_whiten_force(g, &mut h);
                        u_list.push(u);
                        h_list.push(h);
                    }
                    let ones = vec![1.0_f64; d];
                    let w_diag = fit_fisher_diagonal_from_history(&u_list, &h_list, &ones);
                    let log_det_w: f64 = w_diag
                        .iter()
                        .map(|&v| {
                            if v > 0.0 && v.is_finite() {
                                v.ln()
                            } else {
                                f64::NAN
                            }
                        })
                        .sum();
                    let scale = metric_scale_ratio(0.0, log_det_w, d);
                    let max_diag_tol = if d >= 16 { 0.55 } else { 0.45 };
                    let mut abs_logs: Vec<f64> = Vec::with_capacity(d);
                    let mut diag_all_finite = true;
                    for &v in &w_diag {
                        if v.is_finite() && v > 0.0 {
                            abs_logs.push(v.ln().abs());
                        } else {
                            diag_all_finite = false;
                            break;
                        }
                    }
                    let diag_ok =
                        diag_all_finite && scale.is_finite() && (0.80..=1.25).contains(&scale) && {
                            abs_logs.sort_by(f64::total_cmp);
                            let med = abs_logs[abs_logs.len() / 2];
                            let max_v = abs_logs[abs_logs.len() - 1];
                            med <= 0.22 && max_v <= max_diag_tol
                        };
                    if !diag_ok {
                        false
                    } else if d < 2 {
                        true
                    } else {
                        let n_f = n_p as f64;
                        let shrink_w = n_f / (n_f + 5.0);
                        let dir_tol = if d >= 16 { 0.50 } else { 0.42 };
                        let check_whitened_dir = |v: &[f64]| -> bool {
                            let mut sum_u = 0.0_f64;
                            let mut sum_h = 0.0_f64;
                            for (u, h) in u_list.iter().zip(&h_list) {
                                let pu: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                                let ph: f64 = v.iter().zip(h).map(|(a, b)| a * b).sum();
                                sum_u += pu;
                                sum_h += ph;
                            }
                            let mean_u = sum_u / n_f;
                            let mean_h = sum_h / n_f;
                            let mut var_u = 0.0_f64;
                            let mut var_h = 0.0_f64;
                            for (u, h) in u_list.iter().zip(&h_list) {
                                let du = v.iter().zip(u).map(|(a, b)| a * b).sum::<f64>() - mean_u;
                                let dh = v.iter().zip(h).map(|(a, b)| a * b).sum::<f64>() - mean_h;
                                var_u += du * du;
                                var_h += dh * dh;
                            }
                            var_u /= (n_p - 1) as f64;
                            var_h /= (n_p - 1) as f64;
                            if !var_u.is_finite()
                                || !var_h.is_finite()
                                || var_u <= 1e-30
                                || var_h <= 1e-30
                            {
                                return false;
                            }
                            let log_ratio = 0.5 * (var_u.ln() - var_h.ln()) * shrink_w;
                            log_ratio.is_finite() && log_ratio.abs() <= dir_tol
                        };
                        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
                        let mut v = vec![0.0_f64; d];
                        let mut dirs_ok = true;
                        let step = (d / 16).max(1);
                        'pairs: for i in (0..d - 1).step_by(step) {
                            for sign in [1.0_f64, -1.0_f64] {
                                v[i] = inv_sqrt2;
                                v[i + 1] = sign * inv_sqrt2;
                                let ok = check_whitened_dir(&v);
                                v[i] = 0.0;
                                v[i + 1] = 0.0;
                                if !ok {
                                    dirs_ok = false;
                                    break 'pairs;
                                }
                            }
                        }
                        if dirs_ok {
                            let inv_sqrt_d = (d as f64).sqrt().recip();
                            for pat in 0..4_u64 {
                                for (i, vi) in v.iter_mut().enumerate() {
                                    let bit = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                        ^ pat.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                        >> 63;
                                    *vi = if bit == 0 { inv_sqrt_d } else { -inv_sqrt_d };
                                }
                                if !check_whitened_dir(&v) {
                                    dirs_ok = false;
                                    break;
                                }
                            }
                        }
                        dirs_ok
                    }
                }
            } else {
                let (mut cand_metric, _) = fit_cascade_metric_with_damping(
                    &states,
                    &metric,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    false,
                    None,
                    None,
                    plate_blocks,
                    &cfg.fisher_damping,
                );
                if symmetry_connected
                    && cond_gaussian.is_none()
                    && funnels.is_empty()
                    && let Some(sym) = symmetry
                {
                    cand_metric =
                        symmetrize_metric(cand_metric, sym, cfg.allow_dense_metric, plate_blocks);
                }
                metric_is_stable(&metric, &cand_metric)
            };
            let metric_stable =
                u32::from((!symmetry_connected || stage1_metric_symmetrized) && geom_stable);
            // At a short probe checkpoint (`m = 32`), dual averaging's instantaneous `st.eps`
            // oscillates around `st.final_step_size()` (`f_eps`) even when `f_eps` has converged
            // tightly across chains. Accept when either strict `eps_is_aligned` passes or all
            // chains' `f_eps` agree (`<= 1.8x`), each chain's `st.eps` is within `e^1` of `f_eps`,
            // and the pooled geometric mean `geo(st.eps) / geo(f_eps)` shows no drift (`<= 0.35`).
            let probe_eps_ok = eps_is_aligned(&states) || {
                let mut min_f = f64::INFINITY;
                let mut max_f = 0.0_f64;
                let mut log_ratio_sum = 0.0_f64;
                let mut ok = !states.is_empty();
                for st in &states {
                    let f_eps = st.final_step_size();
                    if !f_eps.is_finite() || f_eps <= 0.0 || !st.eps.is_finite() || st.eps <= 0.0 {
                        ok = false;
                        break;
                    }
                    let lr = (st.eps / f_eps).ln();
                    if lr.abs() > 1.0 {
                        ok = false;
                        break;
                    }
                    log_ratio_sum += lr;
                    min_f = min_f.min(f_eps);
                    max_f = max_f.max(f_eps);
                }
                ok && min_f.is_finite()
                    && min_f > 0.0
                    && (max_f / min_f) <= 1.8
                    && (log_ratio_sum / (states.len() as f64)).abs() <= 0.35
            };
            let eps_aligned = u32::from(probe_eps_ok);
            let no_energy_spikes = u32::from(check_energy_tail_ok(&states, d));
            let no_funnel_accepted = u32::from(funnels.is_empty() && cond_gaussian.is_none());
            let probe_histories: Vec<_> = states
                .iter()
                .map(PooledChainState::adapter_histories)
                .collect();
            let probe_has_funnel_signal =
                SubspaceFunnel::has_funnel_signal_histories(&probe_histories);
            let rhat_clean = u32::from(window_lp_rhat_clean(&states));
            trace::event(cfg.trace.as_ref(), "stage2_probe", || {
                serde_json::json!({
                    "step_cursor": step_cursor,
                    "probe_samples": probe_samples,
                    "metric_stable": metric_stable,
                    "eps_aligned": eps_aligned,
                    "no_energy_spikes": no_energy_spikes,
                    "no_funnel_accepted": no_funnel_accepted,
                    "rhat_clean": rhat_clean,
                    "s1_divs": stage1_late_divs,
                    "s2a_divs": s2a_divs,
                    "s2a_elig": s2a_elig,
                })
            });
            if s2a_elig >= 32
                && !probe_has_funnel_signal
                && (!stage1_child_funnels_deferred || mean_cost(&ws2a) <= 32.0)
                && v06_early_warmup_exit(
                    metric_stable,
                    eps_aligned,
                    no_energy_spikes,
                    no_funnel_accepted,
                    rhat_clean,
                    early_exit_divs,
                ) == 1
            {
                early_exit_taken = true;
                stage2_probe_clean = true;
                stage2_energy_ok = true;
                let cost = window_cost_pairs(&ws2a);
                trace::stage(
                    cfg.trace.as_ref(),
                    "stage2_early_exit",
                    &states,
                    &metric,
                    &cost,
                );
                diag.notes.push(format!(
                    "Smooth early-warmup exit at step {step_cursor} (all 5 strict gates passed)"
                ));
            }
            s2_ws = ws2a;
        }

        if !early_exit_taken && stage2_end > step_cursor {
            let ws2b = run_window_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                step_cursor,
                stage2_end,
                stage2_start,
                stage2_end,
                stage2_start,
                warm_seed,
                &cfg2,
                budget,
                warm_stop,
                allow2,
                warm_deadline,
                parallel,
            );
            step_cursor = stage2_end;
            total_warmup_chain_transitions += window_completed_transitions(&ws2b);
            if budget.is_aborted() {
                return aborted_output(diag);
            }
            if s2_ws.is_empty() {
                s2_ws = ws2b;
            } else {
                for (a, b) in s2_ws.iter_mut().zip(ws2b.iter()) {
                    a.stats.completed += b.stats.completed;
                    a.stats.eligible_transitions += b.stats.eligible_transitions;
                    a.stats.divergences += b.stats.divergences;
                    a.evals += b.evals;
                }
            }
        }

        if !early_exit_taken {
            let cost = window_cost_pairs(&s2_ws);
            trace::stage(cfg.trace.as_ref(), "stage2", &states, &metric, &cost);

            // The transforms have coordinates of their own, in which the symmetry is another map.
            if cond_gaussian.is_none() && funnels.is_empty() {
                if let Some(sym) = symmetry {
                    symmetry_connected |= sym.has_copy_crossing(&states);
                }
                if !symmetry_connected {
                    let guard =
                        BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
                    align_states(&mut states, symmetry, |x| guard.log_density(x));
                }
            }

            let rplan2 = {
                let guard =
                    LocalBudgetGuard::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
                let mut eval =
                    CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
                rescue_plan(
                    &states,
                    &metric,
                    warm_seed,
                    2,
                    ln_copies,
                    |w| eval.log_density_or_neg_inf(w),
                    || guard.exhausted(),
                )
            };
            n_rescues += execute_rescue_plan(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &rplan2,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );

            // Stage 1 can be too short to resolve a funnel that Stage 2 shows. If so, what matters
            // is how rough the target still is in the new coordinates. Skip a redundant second
            // from-scratch ChildFunnels search when Stage 1 already searched (or deferred because
            // Stage 1 was smooth) and Stage 2 remains smooth and cheap; otherwise retry BOTH
            // `undo_funnels` and `try_install_neck_pencil` whenever
            // `s2_divs_pre > 0 || s2_cost_pre > 32.0`.
            let undone = if cfg.enable_funnel && !budget.is_aborted() {
                let uf2_t0 = clock.elapsed();
                let uf2_e0 = budget.used();
                let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                let s2_cost_pre = mean_cost(&s2_ws);
                let search_children_s2 = stage2_should_search_children(
                    diag.whitebox_funnel_edges,
                    stage1_child_funnels_tried,
                    stage1_child_funnels_deferred,
                    s2_divs_pre,
                    s2_cost_pre,
                );
                let skip_stage2_subspace_probe = stage1_smooth
                    && cond_gaussian.is_none()
                    && funnels.is_empty()
                    && !search_children_s2
                    && s2_divs_pre == 0
                    && s2_cost_pre <= 32.0;
                let mut stage2_tried = false;
                let res = if skip_stage2_subspace_probe {
                    None
                } else {
                    undo_funnels(
                        &*target,
                        &mut cond_gaussian,
                        &mut funnels,
                        &mut states,
                        &mut metric,
                        search_children_s2,
                        s2_cost_pre,
                        n + s3.saturating_sub(s2),
                        step_cursor,
                        warm_seed,
                        2,
                        &clock,
                        &base_cfg,
                        budget,
                        warm_stop,
                        allow2,
                        warm_deadline,
                        parallel,
                        &mut stage2_tried,
                    )
                };
                trace::event(cfg.trace.as_ref(), "stage2_undo_funnels", || {
                    serde_json::json!({
                        "installed": res.is_some(),
                        "evals": budget.used().saturating_sub(uf2_e0),
                        "seconds": clock.elapsed() - uf2_t0,
                    })
                });
                res
            } else {
                None
            };
            if let Some(undone) = &undone {
                step_cursor += undone.steps;
                total_warmup_chain_transitions += undone.completed_chain_transitions;
                cg_note = undone.note.clone().or(cg_note);
            }
            if budget.is_aborted() {
                return aborted_output(diag);
            }
            let mut np_s2_ws: Option<Vec<WindowChainStat>> = None;
            let mut np_refined_histories: Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = None;
            let mut np_pre_refine_mix: Option<Stage2MixingStats> = None;
            if cfg.enable_funnel {
                if matches!(cond_gaussian, Some(ConditionalTransport::NeckPencil(_))) {
                    let pre_mix = if d > 200 {
                        measure_stage2_mixing(&states, None)
                    } else {
                        None
                    };
                    if let Some((note, r_pos, r_grad)) = try_refine_neck_pencil_complement(
                        &*target,
                        &mut cond_gaussian,
                        &funnels,
                        &mut states,
                        budget,
                        warm_stop,
                        warm_deadline,
                        parallel,
                    ) {
                        cg_note = Some(note);
                        np_refined_histories = Some((r_pos, r_grad));
                        np_pre_refine_mix = pre_mix;
                    }
                } else if cond_gaussian.is_none()
                    && funnels.is_empty()
                    && diag.whitebox_funnel_edges == 0
                    && diag.whitebox_schur_eliminated == 0
                    && d > 64
                {
                    let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                    let s2_cost_pre = mean_cost(&s2_ws);
                    if s2_divs_pre > 0 || s2_cost_pre > 32.0 {
                        let np2_t0 = clock.elapsed();
                        let np2_e0 = budget.used();
                        #[allow(
                            clippy::cast_possible_truncation,
                            clippy::cast_precision_loss,
                            clippy::cast_sign_loss
                        )]
                        let np_work = (s2_cost_pre.max(16.0)
                            * (states.len() * (n + s3.saturating_sub(s2))) as f64)
                            as u64;
                        #[allow(clippy::cast_precision_loss)]
                        let sec_per_eval = clock.elapsed() / budget.used().max(1) as f64;
                        let (np_res, np_diag) = try_install_neck_pencil(
                            &*target,
                            &mut cond_gaussian,
                            &funnels,
                            &mut states,
                            &mut metric,
                            np_work,
                            sec_per_eval,
                            step_cursor,
                            warm_seed,
                            1,
                            &base_cfg,
                            budget,
                            warm_stop,
                            allow2,
                            warm_deadline,
                            parallel,
                            uncapped,
                        );
                        trace::event(cfg.trace.as_ref(), "stage2_neck_pencil", || {
                            serde_json::json!({
                                "installed": np_res.is_some(),
                                "evals": budget.used().saturating_sub(np2_e0),
                                "seconds": clock.elapsed() - np2_t0,
                                "n_drivers": np_diag.n_drivers,
                                "child_ranks": np_diag.child_ranks,
                                "complement_dim": np_diag.complement_dim,
                                "reject_reason": np_diag.reject_reason,
                                "min_prior_frac": np_diag.min_prior_frac_observed,
                                "max_neck_mass_rate": np_diag.max_neck_mass_rate_observed,
                                "candidate_neck_mass_rates": np_diag.candidate_neck_mass_rates,
                                "max_roundtrip_err": np_diag.max_roundtrip_err,
                                "max_vjp_err": np_diag.max_vjp_err,
                            })
                        });
                        if let Some((ws_np, note)) = np_res {
                            cg_note = Some(note);
                            step_cursor += FUNNEL_REEQUIL_STEPS;
                            total_warmup_chain_transitions += window_completed_transitions(&ws_np);
                            np_s2_ws = Some(ws_np);
                        }
                    }
                }
            }
            if cfg.enable_funnel
                && cfg.enable_quadratic_shear
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && !budget.is_aborted()
                && (2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d)
            {
                let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                let s2_cost_pre = mean_cost(&s2_ws);
                if !stage1_quadratic_shear_tried || s2_divs_pre > 0 || s2_cost_pre > 32.0 {
                    let qs2_t0 = clock.elapsed();
                    let qs2_e0 = budget.used();
                    let (qs_res, qs_diag) = try_install_quadratic_shear(
                        &*target,
                        &mut cond_gaussian,
                        &funnels,
                        &mut states,
                        &mut metric,
                        step_cursor,
                        warm_seed,
                        1,
                        &base_cfg,
                        budget,
                        warm_stop,
                        allow2,
                        warm_deadline,
                        parallel,
                        uncapped,
                    );
                    trace::event(cfg.trace.as_ref(), "stage2_quadratic_shear", || {
                        serde_json::json!({
                            "installed": qs_res.is_some(),
                            "evals": budget.used().saturating_sub(qs2_e0),
                            "seconds": clock.elapsed() - qs2_t0,
                            "n_predictors": qs_diag.n_predictors,
                            "n_curved_children": qs_diag.n_curved_children,
                            "rho_frob_before": qs_diag.rho_frob_before,
                            "rho_frob_after": qs_diag.rho_frob_after,
                            "reject_reason": qs_diag.reject_reason,
                        })
                    });
                    if let Some((ws_qs, note)) = qs_res {
                        cg_note = Some(note);
                        step_cursor += FUNNEL_REEQUIL_STEPS;
                        total_warmup_chain_transitions += window_completed_transitions(&ws_qs);
                        np_s2_ws = Some(ws_qs);
                    }
                }
            }
            let eff_s2 = np_s2_ws
                .as_ref()
                .or_else(|| undone.as_ref().map(|u| &u.windows))
                .unwrap_or(&s2_ws);
            // Children on their own scales are cheap in the new coordinates, whatever they were.
            let many = matches!(
                cond_gaussian,
                Some(ConditionalTransport::ManyChildren(_) | ConditionalTransport::NeckPencil(_))
            );
            let avg_s2_cost = mean_cost(if many { eff_s2 } else { &s2_ws });
            // Normalize tree cost by gradient evals per macro-step (`2.0` for `OmelyanMn2`, `1.0`
            // for `Leapfrog`) so 2-stage symplectic integration never falsely trips
            // `high_d_stiff_funnel` or `s2_saturated_high_d` on smooth `d > 100` targets.
            let evals_per_macro = match base_cfg.integrator {
                SymplecticIntegrator::Leapfrog => 1.0,
                SymplecticIntegrator::OmelyanMn2 => 2.0,
            };
            let avg_s2_macro_cost = avg_s2_cost / evals_per_macro;
            let s2_divs_exact: u64 = eff_s2.iter().map(|w| w.stats.divergences).sum();
            let s2_elig_exact: u64 = eff_s2.iter().map(|w| w.stats.eligible_transitions).sum();
            let stage2_divs_total: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
            stage2_post_divs = s2_divs_exact;
            stage2_rough = divergences_escalate_exact(s2_divs_exact, s2_elig_exact);
            high_d_stiff_funnel = d > 100 && (avg_s2_macro_cost > 120.0 || stage2_divs_total >= 6);
            s2_saturated_high_d = d > 200 && avg_s2_macro_cost > 120.0;
            if s2_saturated_high_d {
                let s2_sym = if cond_gaussian.is_none() && funnels.is_empty() {
                    symmetry
                } else {
                    None
                };
                s2_mix_stats = np_pre_refine_mix.or_else(|| measure_stage2_mixing(&states, s2_sym));
                // Require Stage 2 to have zero post-midpoint roughness, tight log-density R-hat
                // (`<= 1.025`), genuine log-density bulk ESS surplus (`>= 20%` of Stage-2 draws),
                // and well-mixed median coordinate/invariant statistics (`med_rhat <= 1.02`,
                // `med_ess >= 25%` of Stage-2 tail draws) before testing depth-7 Stage 3 and
                // production. Struggling/borderline seeds or slow high-D targets stay at depth 10.
                s2_mix_clean = !stage2_rough
                    && s2_mix_stats.is_some_and(|m| {
                        let n_lp = m.n_lp_total as f64;
                        let n_tail = m.n_draws_total as f64;
                        m.lp_rhat <= 1.025
                            && m.lp_ess >= 0.20 * n_lp
                            && m.med_rhat <= 1.02
                            && m.med_ess >= 0.25 * n_tail
                    });
            }
            if d <= 64 && stage2_rough {
                base_cfg.target_accept = 0.88;
            } else if d <= 100 && stage2_rough {
                base_cfg.target_accept = if stage2_divs_total >= 8 { 0.88 } else { 0.85 };
            } else if stage2_rough && !high_d_stiff_funnel {
                base_cfg.target_accept = 0.85;
            }

            if budget.is_aborted() {
                return aborted_output(diag);
            }

            let old_ld = metric.log_det_inv_mass();
            let old_dense = metric.has_dense();
            let old_plate = metric.has_plate();
            let old_rank = metric.rank();
            let corr_override = if high_d_stiff_funnel || stage2_divs_total >= 6 {
                Some(0.45)
            } else {
                None
            };
            let max_rank_override = high_d_stiff_funnel.then_some(36);
            let hist_cap = cascade_hist_cap(d);
            let (mut final_metric, s2_alpha) = if let Some((ref r_pos, ref r_grad)) =
                np_refined_histories
                && r_pos.len() >= 8
            {
                let neutral = vec![1.0_f64; d];
                let diag_new = fit_fisher_diagonal_from_history(r_pos, r_grad, &neutral);
                fit_metric_from_pooled_histories(
                    r_pos,
                    r_grad,
                    &diag_new,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    corr_override,
                    max_rank_override,
                    plate_blocks,
                    &cfg.fisher_damping,
                )
            } else {
                fit_cascade_metric_with_damping(
                    &states,
                    &metric,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    false,
                    corr_override,
                    max_rank_override,
                    plate_blocks,
                    &cfg.fisher_damping,
                )
            };
            if let Some(alpha) = s2_alpha {
                fisher_damping_active = true;
                fisher_shrinkage_alpha = alpha;
            } else {
                fisher_damping_active = false;
                fisher_shrinkage_alpha = 0.0;
            }
            if symmetry_connected
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && let Some(sym) = symmetry
            {
                final_metric =
                    symmetrize_metric(final_metric, sym, cfg.allow_dense_metric, plate_blocks);
            }
            let scale = metric_scale_ratio(old_ld, final_metric.log_det_inv_mass(), d);
            let s2_dis_sym = if cond_gaussian.is_none() && funnels.is_empty() {
                symmetry
            } else {
                None
            };
            let mut stage2_collapsed_step = has_collapsed_warmup_step(&states);
            let mut dis_metrics =
                measure_warmup_disagreement(&states, s2_dis_sym, scale.max(scale.recip()));
            let guard_cfg = &cfg.warmup_disagreement_guard;
            let opt_in_guard_active =
                guard_cfg.enabled && guard_cfg.max_extra_windows > 0 && c >= 2;
            let neck_continuation_eligible = is_strictly_unimodal_scout(basins, pruned_basins)
                && c >= 2
                && dis_metrics.is_some_and(|dm| dm.max_rhat > 1.20)
                && stage2_collapsed_step;
            // Snapshot Stage-2 histories whenever either the opt-in disagreement guard or the
            // collapsed-neck continuation loop can run, so extra windows pool Stage-2 + extra
            // draws rather than discarding Stage-2 data.
            let (mut guard_pooled_pos, mut guard_pooled_grad) =
                if opt_in_guard_active || neck_continuation_eligible {
                    if let Some((ref r_pos, ref r_grad)) = np_refined_histories
                        && r_pos.len() >= 8
                    {
                        (r_pos.clone(), r_grad.clone())
                    } else {
                        collect_pooled_histories(&states, hist_cap)
                    }
                } else {
                    (Vec::new(), Vec::new())
                };
            let mut best_metric_samples = guard_pooled_pos.len();
            let struct_changed = np_refined_histories.is_some()
                || old_dense != final_metric.has_dense()
                || old_plate != final_metric.has_plate()
                || (old_rank == 0) != (final_metric.rank() == 0)
                || !(0.35..=3.0).contains(&scale);
            // Capture Stage-2 energy tail health BEFORE `reset_adapter_after_reparam()` clears
            // `window_lps` and adapter histories.
            stage2_energy_ok = check_energy_tail_ok(&states, d);
            metric = final_metric;
            for st in &mut states {
                st.reset_adapter_after_reparam();
                st.clear_late_divergences();
            }
            refresh_steps_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                scale,
                struct_changed,
                warm_seed,
                4,
                &base_cfg,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );
            if high_d_stiff_funnel {
                base_cfg.target_accept = 0.80;
                base_cfg.enable_walnuts_microstep = true;
                base_cfg.walnuts_always_in_production = true;
                base_cfg.walnuts_randomized = true;
                base_cfg.walnuts_max_halvings = if d > 200 { 2 } else { 3 };
                base_cfg.walnuts_delta_h = if d > 200 { 1.60 } else { 1.25 };
                if base_cfg.integrator == SymplecticIntegrator::OmelyanMn2 {
                    base_cfg.integrator = SymplecticIntegrator::Leapfrog;
                    for st in &mut states {
                        if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                            st.shift_step_size_scale(0.5);
                            st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                        }
                    }
                }
                for st in &mut states {
                    st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
                }
            } else if stage2_rough {
                for st in &mut states {
                    st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
                }
            }

            // Capped opt-in warmup disagreement guard (`Cascade.Metrics.FisherDamping.runWarmup`):
            // when `rhat > rhat_max || scale_ratio > scale_ratio_max`, run at most
            // `max_extra_windows` bounded adaptation windows, pooling Stage 2 + extra draws
            // and never downgrading an incumbent dense/plate metric before permanent freeze.
            if opt_in_guard_active {
                let extra_steps = guard_cfg.extra_window_steps.max(32);
                let min_extra_evals = (c as u64) * 32;
                while warmup_extra_windows < guard_cfg.max_extra_windows
                    && !warm_deadline.is_some_and(|dl| dl.passed())
                    && !budget.is_aborted()
                    && (uncapped || warm_stop.saturating_sub(budget.used()) >= min_extra_evals)
                {
                    let Some(dm) = dis_metrics else { break };
                    if !warmup_disagrees(
                        dm.max_rhat,
                        guard_cfg.rhat_max,
                        dm.scale_ratio,
                        guard_cfg.scale_ratio_max,
                    ) {
                        break;
                    }
                    let extra_start = step_cursor;
                    let extra_end = extra_start + extra_steps;
                    let allow_extra = if uncapped {
                        u64::MAX
                    } else {
                        warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
                    };
                    let extra_seed = mix(warm_seed, 240, warmup_extra_windows as u64);
                    let ws_extra = run_window_across_chains(
                        &*target,
                        cond_gaussian.as_ref(),
                        &funnels,
                        &mut states,
                        &metric,
                        extra_start,
                        extra_end,
                        extra_start,
                        extra_end,
                        extra_start,
                        extra_seed,
                        &cfg2,
                        budget,
                        warm_stop,
                        allow_extra,
                        warm_deadline,
                        parallel,
                    );
                    step_cursor = extra_end;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_extra);
                    warmup_extra_windows += 1;
                    if budget.is_aborted() {
                        return aborted_output(diag);
                    }
                    // Refresh `stage2_collapsed_step` before any step-size clamp so the
                    // downstream neck continuation loop never sees stale Stage-2 step sizes.
                    stage2_collapsed_step = has_collapsed_warmup_step(&states);
                    let extra_divs: u64 = ws_extra.iter().map(|w| w.stats.divergences).sum();
                    let extra_elig: u64 =
                        ws_extra.iter().map(|w| w.stats.eligible_transitions).sum();
                    stage2_post_divs = stage2_post_divs.saturating_add(extra_divs);
                    if divergences_escalate_exact(extra_divs, extra_elig) {
                        stage2_rough = true;
                    }
                    trace::event(cfg.trace.as_ref(), "stage2_extra", || {
                        serde_json::json!({
                            "extra_window": warmup_extra_windows,
                            "prev_rhat": dm.max_rhat,
                            "prev_scale_ratio": dm.scale_ratio,
                            "transitions": ws_extra.iter().map(|w| w.stats.completed).collect::<Vec<_>>(),
                            "divergences": extra_divs,
                            "evals": ws_extra.iter().map(|w| w.evals).sum::<u64>(),
                        })
                    });

                    let outcome = refit_extra_window_pooled_metric(
                        &states,
                        &metric,
                        &mut guard_pooled_pos,
                        &mut guard_pooled_grad,
                        hist_cap,
                        best_metric_samples,
                        cfg.allow_dense_metric,
                        cfg.max_dense_dim,
                        corr_override,
                        max_rank_override,
                        plate_blocks,
                        &cfg.fisher_damping,
                        symmetry_connected,
                        s2_dis_sym,
                    );
                    dis_metrics = outcome.dis_metrics;
                    for st in &mut states {
                        st.reset_adapter_after_reparam();
                        st.clear_late_divergences();
                    }
                    if let Some((ex_scale, ex_struct_changed)) = outcome.refresh {
                        metric = outcome.metric;
                        best_metric_samples = outcome.best_metric_samples;
                        if let Some(alpha) = outcome.fisher_alpha {
                            fisher_damping_active = true;
                            fisher_shrinkage_alpha = alpha;
                        } else {
                            fisher_damping_active = false;
                            fisher_shrinkage_alpha = 0.0;
                        }
                        refresh_steps_across_chains(
                            &*target,
                            cond_gaussian.as_ref(),
                            &funnels,
                            &mut states,
                            &metric,
                            ex_scale,
                            ex_struct_changed,
                            warm_seed,
                            40 + warmup_extra_windows as u64,
                            &base_cfg,
                            budget,
                            warm_stop,
                            warm_deadline,
                            parallel,
                        );
                    }
                }
            }
            // Pure-MCMC collapsed-neck warmup continuation (zero teleports, strictly warmup-only
            // before metric freeze): when a strictly unimodal scout has both strong chain
            // disagreement (`rhat > 1.20`) AND a collapsed-step chain (`min_eps < 0.25 * med_eps`),
            // run up to 3 bounded WALNUTS adaptation windows (128 steps each) so a chain slowly
            // climbing out of a high-curvature neck (e.g. Heywood `sigma -> 0` in hierarchical
            // SEM) can escape naturally while dual averaging grows its step size, then pool
            // histories and refit without downgrading any dense/plate incumbent metric before
            // permanent freeze.
            if is_strictly_unimodal_scout(basins, pruned_basins)
                && c >= 2
                && !warm_deadline.is_some_and(|dl| dl.passed())
                && !budget.is_aborted()
            {
                const MAX_NECK_WINDOWS: usize = 3;
                const NECK_WINDOW_STEPS: usize = 128;
                let mut neck_wins = 0_usize;
                let mut cfg_neck = cfg2.clone();
                cfg_neck.enable_walnuts_microstep = true;
                cfg_neck.walnuts_always_in_production = true;
                cfg_neck.walnuts_max_halvings = if d > 200 { 2 } else { 3 };
                cfg_neck.walnuts_delta_h = if d > 200 { 1.60 } else { 1.25 };
                while neck_wins < MAX_NECK_WINDOWS
                    && !warm_deadline.is_some_and(|dl| dl.passed())
                    && !budget.is_aborted()
                    && (uncapped || warm_stop.saturating_sub(budget.used()) >= (c as u64) * 64)
                    && dis_metrics.is_some_and(|dm| dm.max_rhat > 1.20)
                    && stage2_collapsed_step
                {
                    let prev_rhat = dis_metrics.map_or(f64::NAN, |dm| dm.max_rhat);
                    let n_start = step_cursor;
                    let n_end = n_start + NECK_WINDOW_STEPS;
                    let allow_neck = if uncapped {
                        u64::MAX
                    } else {
                        warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
                    };
                    let neck_seed = mix(warm_seed, 250, neck_wins as u64);
                    let ws_neck = run_window_across_chains(
                        &*target,
                        cond_gaussian.as_ref(),
                        &funnels,
                        &mut states,
                        &metric,
                        n_start,
                        n_end,
                        n_start,
                        n_end,
                        n_start,
                        neck_seed,
                        &cfg_neck,
                        budget,
                        warm_stop,
                        allow_neck,
                        warm_deadline,
                        parallel,
                    );
                    step_cursor = n_end;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_neck);
                    neck_wins += 1;
                    warmup_extra_windows += 1;
                    if budget.is_aborted() {
                        return aborted_output(diag);
                    }
                    stage2_collapsed_step = has_collapsed_warmup_step(&states);
                    let neck_divs: u64 = ws_neck.iter().map(|w| w.stats.divergences).sum();
                    let neck_elig: u64 = ws_neck.iter().map(|w| w.stats.eligible_transitions).sum();
                    stage2_post_divs = stage2_post_divs.saturating_add(neck_divs);
                    if divergences_escalate_exact(neck_divs, neck_elig) {
                        stage2_rough = true;
                    }
                    trace::event(cfg.trace.as_ref(), "stage2_neck_continuation", || {
                        serde_json::json!({
                            "neck_window": neck_wins,
                            "extra_window": warmup_extra_windows,
                            "prev_rhat": prev_rhat,
                            "transitions": ws_neck.iter().map(|w| w.stats.completed).collect::<Vec<_>>(),
                            "divergences": neck_divs,
                            "evals": ws_neck.iter().map(|w| w.evals).sum::<u64>(),
                        })
                    });

                    let outcome = refit_extra_window_pooled_metric(
                        &states,
                        &metric,
                        &mut guard_pooled_pos,
                        &mut guard_pooled_grad,
                        hist_cap,
                        best_metric_samples,
                        cfg.allow_dense_metric,
                        cfg.max_dense_dim,
                        corr_override,
                        max_rank_override,
                        plate_blocks,
                        &cfg.fisher_damping,
                        symmetry_connected,
                        s2_dis_sym,
                    );
                    dis_metrics = outcome.dis_metrics;
                    for st in &mut states {
                        st.reset_adapter_after_reparam();
                        st.clear_late_divergences();
                    }
                    if let Some((neck_scale, neck_struct_changed)) = outcome.refresh {
                        metric = outcome.metric;
                        best_metric_samples = outcome.best_metric_samples;
                        if let Some(alpha) = outcome.fisher_alpha {
                            fisher_damping_active = true;
                            fisher_shrinkage_alpha = alpha;
                        } else {
                            fisher_damping_active = false;
                            fisher_shrinkage_alpha = 0.0;
                        }
                        refresh_steps_across_chains(
                            &*target,
                            cond_gaussian.as_ref(),
                            &funnels,
                            &mut states,
                            &metric,
                            neck_scale,
                            neck_struct_changed,
                            warm_seed,
                            60 + neck_wins as u64,
                            &base_cfg,
                            budget,
                            warm_stop,
                            warm_deadline,
                            parallel,
                        );
                    }
                }
            }
            if let Some(dm) = dis_metrics {
                warmup_freeze_rhat = Some(dm.max_rhat);
                warmup_freeze_scale_ratio = Some(dm.scale_ratio);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Metric Freeze Point (compile-time immutable binding: `frozen_metric` MUST
    // NEVER mutate during Stage 3 step-size tuning or Production sampling, matching
    // `Cascade.Metrics.FisherDamping.frozen_metric_sampling_invariant`).
    // ------------------------------------------------------------------------
    let frozen_metric = metric;
    trace::event(cfg.trace.as_ref(), "warmup_disagreement_guard", || {
        let fdiag = frozen_metric.inv_mass_diag();
        serde_json::json!({
            "enabled": cfg.warmup_disagreement_guard.enabled,
            "extra_windows": warmup_extra_windows,
            "max_extra_windows": cfg.warmup_disagreement_guard.max_extra_windows,
            "freeze_rhat": warmup_freeze_rhat,
            "freeze_rhat_finite": warmup_freeze_rhat.map(f64::is_finite),
            "freeze_scale_ratio": warmup_freeze_scale_ratio,
            "freeze_scale_ratio_finite": warmup_freeze_scale_ratio.map(f64::is_finite),
            "fisher_damping_active": fisher_damping_active,
            "fisher_shrinkage_alpha": fisher_shrinkage_alpha,
            "frozen_metric_log_det": frozen_metric.log_det_inv_mass(),
            "frozen_metric_diag_min": fdiag.iter().copied().fold(f64::INFINITY, f64::min),
            "frozen_metric_diag_max": fdiag.iter().copied().fold(0.0, f64::max),
        })
    });

    // ------------------------------------------------------------------------
    // Stage 3 (`s2..s3`, metric 100% FROZEN, max_tree_depth = 10):
    //   - Skipped when `v06_early_warmup_exit` triggered cleanly at checkpoint.
    //   - Pure step-size dual-averaging convergence under the frozen metric.
    //   - Runs WALNUTS micro-stepping matching the production decision (`stage2_rough`
    //     or `high_d_stiff_funnel`), so `eps` tunes to the actual production kernel.
    //   - Measures per-chain cost, exact post-midpoint divergences, and energy tail
    //     to freeze the bounded WALNUTS policy or disable it via `v06_walnuts_smooth_disable`.
    // ------------------------------------------------------------------------
    let base_dh: f64 = if d <= 64 {
        0.35
    } else if d <= 200 {
        0.35 + 0.90 * ((d - 64) as f64 / 136.0)
    } else {
        1.60
    };
    let mut stage3_rough = false;
    let mut uneven_depth = false;
    let mut late_divs = 0_u64;
    let mut max_energy_tail_ok = u32::from(stage2_probe_clean);
    let mut s3_rhat_clean = stage2_probe_clean;
    let mut s3_ess_ok = stage2_probe_clean;
    let mut s3_lp_stats: Option<(f64, f64, usize)> = None;
    let mut auto_mn2_tried = false;
    let single_origin_basin = basins.len() == 1
        && basins[0].converged
        && crate::cascade::engine::mode_fixed_at_origin(&basins[0]);
    let multi_copy_symmetry_connected = symmetry_connected && !single_origin_basin;

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    if !early_exit_taken {
        let stage3_len = s3.saturating_sub(s2).max(20);
        let stage3_end = step_cursor + stage3_len;
        let mut cfg3 = base_cfg.clone();
        cfg3.max_tree_depth = if s2_saturated_high_d && s2_mix_clean {
            7
        } else {
            10
        };
        let stage3_use_walnuts = base_cfg.enable_walnuts_microstep || stage2_rough;
        cfg3.enable_walnuts_microstep = stage3_use_walnuts;
        cfg3.walnuts_always_in_production = stage3_use_walnuts;
        if stage3_use_walnuts && !high_d_stiff_funnel {
            cfg3.walnuts_delta_h = base_dh;
            cfg3.walnuts_max_halvings = if d <= 100 {
                5
            } else if d <= 200 {
                3
            } else {
                2
            };
        }
        // WALNUTS micro-stepping runs 1-stage Leapfrog steps; if caller requested `use_omelyan_mn2`
        // and Stage 3 activates WALNUTS, revert cleanly to Leapfrog with a 0.5x step-size rescale.
        if cfg3.enable_walnuts_microstep
            && cfg3.walnuts_max_halvings > 0
            && cfg3.integrator == SymplecticIntegrator::OmelyanMn2
        {
            cfg3.integrator = SymplecticIntegrator::Leapfrog;
            base_cfg.integrator = SymplecticIntegrator::Leapfrog;
            for st in &mut states {
                if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                    st.shift_step_size_scale(0.5);
                    st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                }
            }
        }
        // Warmup-only kernel selection (`pudding@8c71b251` `V010OmelyanSymplectic`):
        // on verified-smooth, dense-whitened `d >= 64` targets with zero Stage-1/2 roughness or
        // divergences, promote Stage 3 to 2-stage `OmelyanMn2` (`lambda_c = 0.1931833275037836`)
        // and rescale each chain's step size by `1.25x` via `shift_step_size_scale(1.25)` while
        // preserving dual-averaging momentum so Stage 3 adapts smoothly to `OmelyanMn2`'s larger
        // stability step without overshooting (reverting via `shift_step_size_scale(0.5)` to
        // `Leapfrog` + WALNUTS if Stage 3 fails the production gate).
        if d >= 64
            && frozen_metric.has_dense()
            && !cfg.use_omelyan_mn2
            && !stage3_use_walnuts
            && !high_d_stiff_funnel
            && !stage2_rough
            && stage1_late_divs == 0
            && stage2_post_divs == 0
            && funnels.is_empty()
            && cond_gaussian.is_none()
            && !multi_copy_symmetry_connected
            && stage2_energy_ok
        {
            cfg3.integrator = SymplecticIntegrator::OmelyanMn2;
            for st in &mut states {
                st.shift_step_size_scale(1.25);
                st.set_effective_integrator(SymplecticIntegrator::OmelyanMn2);
            }
            auto_mn2_tried = true;
        }
        let allow3 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
        };
        let s3_ws = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &frozen_metric,
            step_cursor,
            stage3_end,
            step_cursor,
            step_cursor,
            step_cursor,
            warm_seed,
            &cfg3,
            budget,
            warm_stop,
            allow3,
            warm_deadline,
            parallel,
        );
        step_cursor = stage3_end;

        if budget.is_aborted() {
            return aborted_output(diag);
        }

        let cost3 = window_cost_pairs(&s3_ws);
        trace::stage(
            cfg.trace.as_ref(),
            "stage3",
            &states,
            &frozen_metric,
            &cost3,
        );

        let mut fastest_cost = f64::INFINITY;
        let mut slowest_cost = 0.0_f64;
        for w in &s3_ws {
            if w.stats.completed > 0 {
                let cost = w.evals as f64 / w.stats.completed as f64;
                fastest_cost = fastest_cost.min(cost);
                slowest_cost = slowest_cost.max(cost);
            }
        }
        let full_tree = ((1_usize << cfg3.max_tree_depth) - 1) as f64;
        uneven_depth = slowest_cost > 0.35 * full_tree && fastest_cost < 0.5 * slowest_cost;
        let s3_divs_exact: u64 = s3_ws.iter().map(|w| w.stats.divergences).sum();
        let s3_elig_exact: u64 = s3_ws.iter().map(|w| w.stats.eligible_transitions).sum();
        late_divs = states.iter().map(|s| s.late_warmup_divergences).sum();
        stage3_rough = divergences_escalate_exact(s3_divs_exact, s3_elig_exact);
        max_energy_tail_ok = u32::from(check_energy_tail_ok(&states, d));
        total_warmup_chain_transitions += window_completed_transitions(&s3_ws);
        if s2_saturated_high_d {
            s3_lp_stats = measure_window_lp_mixing(&states);
            if s2_mix_clean && let Some((rh, ess, n_lp)) = s3_lp_stats {
                s3_rhat_clean = rh <= 1.05;
                s3_ess_ok = rh <= 1.03 && ess >= 0.12 * (n_lp as f64);
            }
        }
    }

    let collapsed_s3 = clamp_post_stage3_step_sizes_upper(&mut states);
    if !collapsed_s3.is_empty() {
        for &(idx, eps_i, med_eps) in &collapsed_s3 {
            diag.notes.push(format!(
                "post-Stage-3 collapsed step size on chain {idx}: eps={eps_i:.3e} vs median={med_eps:.3e}"
            ));
        }
        // If any chain collapsed below `1e-4` in Stage 3 without triggering Barrier 1/2 rescue,
        // run a short warmup-only re-adaptation on just those collapsed chain(s) under
        // `frozen_metric` (at their own current positions, never forcing eps up to `0.35 * median`),
        // and explicitly warn/abstain if a chain still remains numerically frozen (`eps < 1e-6`).
        let tiny_indices: Vec<usize> = collapsed_s3
            .iter()
            .filter_map(|&(idx, eps_i, _)| (eps_i < 1e-4).then_some(idx))
            .collect();
        if !tiny_indices.is_empty()
            && !budget.is_aborted()
            && !warm_deadline.is_some_and(|dl| dl.passed())
        {
            let re_start = step_cursor;
            let re_end = re_start + 40;
            let re_cfg = base_cfg.clone();
            let allow_re = if uncapped {
                u64::MAX
            } else {
                warm_stop.saturating_sub(budget.used()) / (tiny_indices.len() as u64).max(1)
            };
            for &idx in &tiny_indices {
                let guard =
                    LocalBudgetGuard::new(&*target, budget, warm_stop, allow_re, warm_deadline);
                let mut eval =
                    CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
                let _ = adjust_step_size_after_metric_update_until(
                    &mut states[idx],
                    &mut eval,
                    &frozen_metric,
                    1.0,
                    true,
                    warm_seed,
                    31,
                    &re_cfg,
                    || guard.exhausted(),
                );
                if let Ok(stats) = run_pooled_warmup_window_stats_until(
                    &mut states[idx],
                    &mut eval,
                    &frozen_metric,
                    re_start,
                    re_end,
                    re_start,
                    re_start,
                    re_start,
                    warm_seed,
                    &re_cfg,
                    |_, _| {},
                    || guard.exhausted(),
                ) {
                    total_warmup_chain_transitions += stats.completed;
                }
            }
            let _ = clamp_post_stage3_step_sizes_upper(&mut states);
            for &idx in &tiny_indices {
                let post_eps = states[idx].final_step_size();
                if !post_eps.is_finite() || post_eps < 1e-6 {
                    diag.notes.push(format!(
                        "chain {idx} remained numerically frozen after Stage-3 step-size re-adaptation (eps={post_eps:.3e})"
                    ));
                }
            }
        }
    }

    // Bounded WALNUTS production policy (formally verified caps via `v06_effective_halving_cap`
    // and smooth disable via `v06_walnuts_smooth_disable`!).
    // - Verified smooth (`stage2_rough == 0`, `stage3_rough == 0`, `late_divs == 0`,
    //   `uneven_depth == 0`, `max_energy_tail_ok == 1`, and `!high_d_stiff_funnel`):
    //   disable WALNUTS micro-stepping completely (`cap = 0`) for zero-overhead NUTS!
    // - `d <= 64`: tight `delta_h = 0.35` + `cap = 5` on rough/funnel targets -> 0 divergences;
    //   `delta_h = 0.90` + `cap = 3` light safety net when `stage2_rough` only or tail check failed.
    // - `64 < d <= 100`: `delta_h = 0.65` + `cap = 5` when rough, `1.20` + `cap = 3` otherwise.
    // - `100 < d <= 200`: `delta_h = 1.25` when rough, `1.75` otherwise (`cap = 3`).
    // - `d > 200`: `delta_h = 1.60` + `cap = 2` so full `max_tree_depth = 10` trajectories stay
    //   fast while suppressing funnel divergences by 20x-50x.
    let smooth_disable = !high_d_stiff_funnel
        && !multi_copy_symmetry_connected
        && funnels.is_empty()
        && cond_gaussian.is_none()
        && v06_walnuts_smooth_disable(
            u32::from(stage2_rough),
            u32::from(stage3_rough),
            smooth_disable_divergence_count(stage2_post_divs, late_divs),
            u32::from(uneven_depth),
            max_energy_tail_ok,
        ) == 1;
    let production_rough = stage3_rough || uneven_depth || base_cfg.enable_walnuts_microstep;
    let need_strong_walnuts = production_rough || stage2_rough;
    let requested_cap: u32 = if smooth_disable {
        0
    } else if !need_strong_walnuts {
        3
    } else if d <= 100 {
        5
    } else if d <= 200 {
        3
    } else {
        2
    };
    let effective_divs = if need_strong_walnuts && !smooth_disable {
        late_divs.max(1)
    } else {
        late_divs
    };
    let halving_cap = if smooth_disable {
        0
    } else {
        v06_effective_halving_cap(
            requested_cap,
            effective_divs.min(u32::MAX as u64) as u32,
            u32::from(uneven_depth),
        ) as usize
    };
    let prod_max_tree_depth = v06_production_max_tree_depth(
        u32::try_from(d).unwrap_or(u32::MAX),
        u32::from(s2_saturated_high_d),
        u32::from(s2_mix_clean),
        u32::from(s3_rhat_clean),
        u32::from(s3_ess_ok),
        u32::from(stage3_rough),
        u32::from(uneven_depth),
    ) as usize;
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.max_tree_depth = prod_max_tree_depth;
    prod_cfg.enable_walnuts_microstep = halving_cap > 0;
    prod_cfg.walnuts_always_in_production = halving_cap > 0;
    prod_cfg.walnuts_randomized = true;
    prod_cfg.walnuts_max_halvings = halving_cap as u8;
    prod_cfg.walnuts_delta_h = if !production_rough {
        (base_dh + 0.55).min(1.75)
    } else {
        base_dh
    };
    if auto_mn2_tried {
        // Wire the shared Lean<->Rust production gate (`check_omelyan_mn2_production_gate`,
        // `V010OmelyanSymplectic.lean`): `validate_nuts_config` checks config-level invariants,
        // while here `adaptive_walnuts` supplies the empirical warmup-only `smooth_disable`
        // verdict so any Stage-3 roughness/divergence reverts cleanly to `Leapfrog` + WALNUTS.
        let mn2_production_admitted = check_omelyan_mn2_production_gate(
            true,
            true,
            prod_cfg.max_delta_h.is_finite() && prod_cfg.max_delta_h > 0.0,
            prod_max_tree_depth,
            true,
            smooth_disable && halving_cap == 0,
        );
        prod_cfg.integrator = if mn2_production_admitted {
            SymplecticIntegrator::OmelyanMn2
        } else {
            SymplecticIntegrator::Leapfrog
        };
    } else if prod_cfg.enable_walnuts_microstep && prod_cfg.walnuts_max_halvings > 0 {
        // Explicit `cfg.use_omelyan_mn2 = true` / `NUMENOMICS_CASCADE_FLAG_MN2`: WALNUTS
        // micro-stepping runs 1-stage Leapfrog, so revert `prod_cfg.integrator` cleanly to
        // `Leapfrog` so both production stepping and `mn2` telemetry stay accurate.
        prod_cfg.integrator = SymplecticIntegrator::Leapfrog;
    }
    if prod_cfg.integrator == SymplecticIntegrator::Leapfrog {
        let mut any_rescaled = false;
        for st in &mut states {
            if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                st.shift_step_size_scale(0.5);
                st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                any_rescaled = true;
            }
        }
        if any_rescaled {
            let _ = clamp_post_stage3_step_sizes_upper(&mut states);
        }
    }

    let warmup_end = clock.elapsed();
    let warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let warmup_core_evals = budget.used();
    diag.warmup_evals = warmup_evals;
    diag.warmup_draws_per_chain = total_warmup_chain_transitions.checked_div(c).unwrap_or(0);
    diag.warmup_seconds = warmup_end;
    diag.kernel_warmup_evals = warmup_core_evals.saturating_sub(kernel_warm_evals_start);
    diag.kernel_warmup_seconds = (warmup_end - kernel_warm_start).max(0.0);
    diag.metric_dense = frozen_metric.has_dense();
    diag.metric_rank = frozen_metric.rank();
    diag.metric_num_blocks = frozen_metric.num_blocks();
    diag.fisher_damping_active = fisher_damping_active;
    diag.fisher_shrinkage_alpha = fisher_shrinkage_alpha;
    diag.warmup_extra_windows = warmup_extra_windows;
    diag.warmup_freeze_rhat = warmup_freeze_rhat;
    diag.warmup_freeze_scale_ratio = warmup_freeze_scale_ratio;
    diag.walnuts_active = prod_cfg.enable_walnuts_microstep;
    diag.walnuts_max_halvings = usize::from(prod_cfg.walnuts_max_halvings);
    diag.n_warmup_rescues = n_rescues;
    diag.step_size = states
        .iter()
        .map(PooledChainState::final_step_size)
        .sum::<f64>()
        / (c as f64);

    diag.child_funnels = cond_gaussian
        .as_ref()
        .map_or(0, ConditionalTransport::n_children);
    diag.cond_gaussian_active = matches!(cond_gaussian, Some(ConditionalTransport::OneDriver(_)));
    diag.quadratic_shear_active =
        matches!(cond_gaussian, Some(ConditionalTransport::QuadraticShear(_)));
    diag.subspace_funnel_active = !funnels.is_empty();
    if let Some(note) = cg_note {
        diag.notes.push(note);
    }
    if !funnels.is_empty() {
        let ranks: Vec<usize> = funnels.iter().map(SubspaceFunnel::n_children).collect();
        diag.funnel_children = ranks.iter().sum();
        diag.notes.push(format!(
            "Black-box SubspaceFunnel active: child ranks {ranks:?}"
        ));
    }

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    // ------------------------------------------------------------------------
    // Freeze Warmup Transport (`Adapting -> Frozen`) Before Production Sampling
    // ------------------------------------------------------------------------
    // Consumes `cond_gaussian` and `funnels` into a permanently immutable `FrozenTransport`,
    // making any post-warmup mutation impossible at compile time and keeping the transport
    // alive for frozen-coordinate `BridgeLogZ` estimation.
    let frozen_transport = AdaptingTransport::from_parts(d, cond_gaussian, funnels).freeze();

    // ------------------------------------------------------------------------
    // Frozen Production Sampling (strictly pi-invariant, zero adaptation!)
    // ------------------------------------------------------------------------
    trace::event(cfg.trace.as_ref(), "production_frozen_metric", || {
        let fdiag = frozen_metric.inv_mass_diag();
        serde_json::json!({
            "dense": frozen_metric.has_dense(),
            "rank": frozen_metric.rank(),
            "blocks": frozen_metric.num_blocks(),
            "log_det": frozen_metric.log_det_inv_mass(),
            "diag_min": fdiag.iter().copied().fold(f64::INFINITY, f64::min),
            "diag_max": fdiag.iter().copied().fold(0.0, f64::max),
        })
    });
    let thin = 1_usize;
    diag.thin = thin;

    let per_chain_prod_allowance = if uncapped {
        u64::MAX
    } else {
        (budget.remaining() / (c as u64)).max(1)
    };
    let prod_seed = mix(cfg.seed, 300, 0);

    let prod_outputs: Vec<Result<numenomics_algo::nuts::NutsChainOutput, String>> = {
        let t_ref = &*target;
        let cg_ref = frozen_transport.cond_gaussian();
        let funnels_ref = frozen_transport.funnels();
        let mut results: Vec<Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>> =
            (0..c).map(|_| None).collect();
        let mut items: Vec<(
            &mut PooledChainState,
            &mut Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>,
        )> = states.iter_mut().zip(results.iter_mut()).collect();

        let run_chain = |_k: usize,
                         pair: &mut (
            &mut PooledChainState,
            &mut Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>,
        )| {
            let guard =
                LocalBudgetGuard::new(t_ref, budget, u64::MAX, per_chain_prod_allowance, deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cg_ref, funnels_ref);
            let res = run_pooled_production_until(
                pair.0,
                &mut eval,
                &frozen_metric,
                n,
                thin,
                prod_seed,
                &prod_cfg,
                |_, _, _, _, _, _| Ok(()),
                |_, _| {},
                || guard.exhausted(),
            )
            .map_err(|e| e.to_string());
            *pair.1 = Some(res);
        };

        if parallel {
            par_for_each_mut(&mut items, run_chain);
        } else {
            for (k, pair) in items.iter_mut().enumerate() {
                run_chain(k, pair);
            }
        }
        results
            .into_iter()
            .map(|opt| opt.unwrap_or_else(|| Err("missing chain output".to_owned())))
            .collect()
    };

    let capture_z_chains =
        !frozen_transport.is_identity() && cfg.output_contract == OutputContract::IntegralEstimate;
    let mut chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(c);
    let mut z_chains: Vec<Vec<Vec<f64>>> = if capture_z_chains {
        Vec::with_capacity(c)
    } else {
        Vec::new()
    };
    let mut min_len = usize::MAX;
    let mut total_divs = 0_u64;
    let mut total_max_treedepth = 0_u64;
    let mut total_rev_rejects = 0_u64;

    for res in prod_outputs {
        let Ok(ch) = res else {
            diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
            diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
            diag.total_seconds = clock.elapsed();
            diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
            return AdaptiveWalnutsOutput {
                chains: Vec::new(),
                diagnostics: diag,
                abstain_reason: Some("Adaptive-WALNUTS production chain error".to_owned()),
                symmetry_refuted: false,
                frozen_transport: None,
                frozen_z_chains: None,
            };
        };
        total_divs += ch.n_divergent;
        total_max_treedepth = total_max_treedepth.saturating_add(ch.n_max_treedepth);
        total_rev_rejects += ch.n_walnuts_reversibility_rejects;
        let got = ch.draws.len() / d;
        min_len = min_len.min(got);
        let mut chain_draws = Vec::with_capacity(got);
        let mut chain_z_draws = if capture_z_chains {
            Vec::with_capacity(got)
        } else {
            Vec::new()
        };
        let funnels_ref = frozen_transport.funnels();
        let mut points = vec![vec![0.0_f64; d]; funnels_ref.len()];
        let mut cg_out = vec![0.0_f64; d];
        for w in ch.draws.chunks_exact(d) {
            if capture_z_chains {
                chain_z_draws.push(w.to_vec());
            }
            let y = if funnels_ref.is_empty() {
                w
            } else {
                let _ = unflatten_funnels(funnels_ref, w, &mut points);
                points[0].as_slice()
            };
            if let Some(cg) = frozen_transport.cond_gaussian() {
                let _ = cg.forward_into(y, &mut cg_out);
                chain_draws.push(cg_out.clone());
            } else {
                chain_draws.push(y.to_vec());
            }
        }
        chains.push(chain_draws);
        if capture_z_chains {
            z_chains.push(chain_z_draws);
        }
    }

    if min_len < 2 || min_len == usize::MAX {
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
        diag.total_seconds = clock.elapsed();
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        return AdaptiveWalnutsOutput {
            chains: Vec::new(),
            diagnostics: diag,
            abstain_reason: Some("fewer than 2 completed draws per chain".to_owned()),
            symmetry_refuted: false,
            frozen_transport: None,
            frozen_z_chains: None,
        };
    }
    for ch in &mut chains {
        ch.truncate(min_len);
    }
    for ch in &mut z_chains {
        ch.truncate(min_len);
    }

    diag.n_chains = c;
    diag.draws_per_chain = min_len;
    diag.requested_draws_per_chain = n;
    diag.n_divergent = total_divs;
    diag.n_max_treedepth = total_max_treedepth;
    diag.n_walnuts_reversibility_rejects = total_rev_rejects;
    diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
    diag.total_seconds = clock.elapsed();
    diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
    if let Some(m) = s2_mix_stats {
        let (s3_rh, s3_es, _) = s3_lp_stats.unwrap_or((f64::NAN, f64::NAN, 0));
        diag.notes.push(format!(
            "High-D depth={}: s2(lp={:.3}/{:.0},med={:.3}/{:.0}) s3(lp={:.3}/{:.0})",
            prod_cfg.max_tree_depth, m.lp_rhat, m.lp_ess, m.med_rhat, m.med_ess, s3_rh, s3_es
        ));
    }
    diag.notes.push(format!(
        "Adaptive-WALNUTS: dense={} plate={} blocks={} rank={} funnel={} sub={} cg={} qshear={} exp={} halvings={} max_depth={} rescues={} early_exit={} smooth_disable={} mn2={} sym_connected={} fisher_damping={} extra_win={}",
        diag.metric_dense,
        frozen_metric.has_plate(),
        diag.metric_num_blocks,
        diag.metric_rank,
        diag.funnel_children,
        diag.subspace_funnel_active,
        diag.cond_gaussian_active,
        diag.quadratic_shear_active,
        diag.n_basin_explorers,
        diag.walnuts_max_halvings,
        prod_cfg.max_tree_depth,
        diag.n_warmup_rescues,
        early_exit_taken,
        smooth_disable,
        matches!(prod_cfg.integrator, SymplecticIntegrator::OmelyanMn2),
        symmetry_connected,
        diag.fisher_damping_active,
        diag.warmup_extra_windows,
    ));

    let (frozen_transport_out, frozen_z_chains_out) = if frozen_transport.is_identity() {
        (None, None)
    } else {
        let tagged = if capture_z_chains {
            frozen_transport.tag_z_chains(z_chains)
        } else {
            None
        };
        (Some(frozen_transport), tagged)
    };

    AdaptiveWalnutsOutput {
        chains,
        diagnostics: diag,
        abstain_reason: None,
        symmetry_refuted: false,
        frozen_transport: frozen_transport_out,
        frozen_z_chains: frozen_z_chains_out,
    }
}
