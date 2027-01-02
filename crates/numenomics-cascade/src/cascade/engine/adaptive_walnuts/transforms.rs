//! Warmup-only black-box transport discovery, installation, settlement, and chain remapping.

use numenomics_algo::nuts::{LowRankDiagMetric, NutsConfig, PooledChainState};
use numenomics_core::oracle::{EvalOutcome, GradEvaluator};
use numenomics_kernels::child_funnels::v06_child_fit_affordable;

use super::FUNNEL_REEQUIL_STEPS;
use super::eval::{CascadeTargetEval, ConditionalTransport, mix};
use super::metric::{cascade_hist_cap, collect_pooled_histories};
use super::windows::{
    WindowChainStat, refresh_steps_across_chains, run_window_across_chains,
    window_completed_transitions,
};
use crate::cascade::engine::MAX_DENSE_TRANSPORT_DIM;
use crate::cascade::engine::child_funnels::{self, ChildFunnels};
use crate::cascade::engine::cond_gaussian::CondGaussianTransport;
use crate::cascade::engine::neck_pencil::{self, NeckPencilTransport};
use crate::cascade::engine::quadratic_shear::{
    self, MAX_QUADRATIC_SHEAR_DIM, QuadraticShearTransport,
};
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget, LocalBudgetGuard, Stopwatch};
use crate::par::par_map;
use crate::target::Target;

/// Try to discover and install a black-box [`CondGaussianTransport`] using strictly metered
/// gradient probes (`80 + 6d`). On acceptance, remaps all chains all-or-nothing into `(t, z)`
/// coordinates and runs [`FUNNEL_REEQUIL_STEPS`] re-equilibration steps.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_install_cond_gaussian<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> Option<(Vec<WindowChainStat>, String)> {
    let d = target.dim();
    let c = states.len();
    if !uncapped && stop.saturating_sub(budget.used()) < (80 + 6 * d + c) as u64 {
        return None;
    }
    let (warmup_positions, _) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 5 {
        return None;
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let (found, cg_diag) = CondGaussianTransport::discover_and_fit(&warmup_positions, &mut |x| {
        if guard.exhausted() {
            return None;
        }
        let mut g = vec![0.0_f64; d];
        let lp = guard.log_density_grad(x, &mut g);
        if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
            Some((lp, g))
        } else {
            None
        }
    });
    let cg = ConditionalTransport::OneDriver(Box::new(found?));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        return None;
    }
    let note = format!(
        "Black-box CondGaussianTransport active: k={:.4} probes={} lines={} spread_red={:.2}x",
        cg_diag.recovered_k, cg_diag.probes_used, cg_diag.lines_accepted, cg_diag.spread_reduction
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        9,
        mix(seed, 204, 1),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    Some((ws, note))
}

/// Try to discover and install a volume-preserving black-box [`QuadraticShearTransport`]
/// (`log|det DT| == 0`, `Numenomics/pudding#183` `ShearTransport.lean`) on curved-ridge targets.
///
/// Uses a zero-eval warmup OLS pre-screen so affine-score (Gaussian) targets pay zero target
/// evaluations, then antithetic degree-3 parity separation + Hessian-normalized coefficients +
/// held-out warmup score-linearity validation (`>= 35%` drop). On acceptance, remaps all chains
/// all-or-nothing into `z = T^{-1}(x)` coordinates and re-equilibrates.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_install_quadratic_shear<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    round: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> (
    Option<(Vec<WindowChainStat>, String)>,
    quadratic_shear::QuadraticShearDiagnostics,
) {
    let d = target.dim();
    let c = states.len();
    let mut empty_diag = quadratic_shear::QuadraticShearDiagnostics {
        dim: d,
        ..Default::default()
    };
    if !(2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d) || cond_gaussian.is_some() || !funnels.is_empty()
    {
        empty_diag.reject_reason = Some("pre-gate skipped".to_owned());
        return (None, empty_diag);
    }
    let est_cost = quadratic_shear::estimated_probe_evals(d) + c as u64;
    if !uncapped && stop.saturating_sub(budget.used()) < est_cost.saturating_mul(2) {
        empty_diag.reject_reason = Some("insufficient warmup budget".to_owned());
        return (None, empty_diag);
    }
    let (warmup_positions, warmup_grads) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 16 {
        empty_diag.reject_reason = Some("fewer than 16 warmup draws".to_owned());
        return (None, empty_diag);
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let qs_cfg = quadratic_shear::QuadraticShearConfig {
        seed: mix(seed, 208, round),
        ..quadratic_shear::QuadraticShearConfig::default()
    };
    let (found, qs_diag) = QuadraticShearTransport::discover_and_fit_with_config(
        &warmup_positions,
        &warmup_grads,
        &qs_cfg,
        &mut |x| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            let lp = guard.log_density_grad(x, &mut g);
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        },
    );
    let Some(qs_t) = found else {
        return (None, qs_diag);
    };
    let cg = ConditionalTransport::QuadraticShear(Box::new(qs_t));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        let mut d_fail = qs_diag;
        d_fail.active = false;
        d_fail.reject_reason = Some("chain remap failed".to_owned());
        return (None, d_fail);
    }
    let note = format!(
        "Black-box QuadraticShearTransport active: preds={} children={} terms={}+{} rho={:.3}->{:.3} probes={}",
        qs_diag.n_predictors,
        qs_diag.n_curved_children,
        qs_diag.n_quad_lin_terms,
        qs_diag.n_cross_terms,
        qs_diag.rho_frob_before,
        qs_diag.rho_frob_after,
        qs_diag.probes_used,
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        35 + round,
        mix(seed, 209, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    (Some((ws, note)), qs_diag)
}

/// Try to discover and install a black-box [`NeckPencilTransport`] on high-dimensional unpeeled
/// targets (`d > 64`) where `CondGaussianTransport`, `SubspaceFunnel`, and `ChildFunnels` did not
/// activate. Uses a cheap ~32-48 gradient pre-screen to reject non-funnel targets before taking
/// any Hessians.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub(super) fn try_install_neck_pencil<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    work: u64,
    seconds_per_eval: f64,
    start_step: usize,
    seed: u64,
    round: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> (
    Option<(Vec<WindowChainStat>, String)>,
    neck_pencil::NeckPencilDiagnostics,
) {
    let d = target.dim();
    let c = states.len();
    let mut empty_diag = neck_pencil::NeckPencilDiagnostics {
        dim: d,
        ..Default::default()
    };
    if d <= 64 || d > MAX_DENSE_TRANSPORT_DIM || cond_gaussian.is_some() || !funnels.is_empty() {
        empty_diag.reject_reason = Some("pre-gate skipped".to_owned());
        return (None, empty_diag);
    }
    let left = if uncapped {
        work
    } else {
        stop.saturating_sub(budget.used()).min(work)
    };
    let est_cost = neck_pencil::estimated_fit_evals(d);
    let micros = |seconds: f64| (1e6 * seconds) as u64;
    let time_left = deadline.map_or(f64::INFINITY, |dl| dl.remaining());
    if !uncapped && stop.saturating_sub(budget.used()) < neck_pencil::prescreen_evals() + c as u64 {
        empty_diag.reject_reason = Some("insufficient prescreen budget".to_owned());
        return (None, empty_diag);
    }
    if v06_child_fit_affordable(left, est_cost) == 0
        || v06_child_fit_affordable(
            micros(time_left),
            micros(est_cost as f64 * seconds_per_eval),
        ) == 0
    {
        empty_diag.reject_reason = Some("unaffordable fit cost".to_owned());
        return (None, empty_diag);
    }
    let (warmup_positions, warmup_grads) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 4 {
        empty_diag.reject_reason = Some("fewer than 4 warmup positions".to_owned());
        return (None, empty_diag);
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let (found, np_diag) =
        NeckPencilTransport::discover_and_fit(&warmup_positions, &warmup_grads, &|x| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            let lp = guard.log_density_grad(x, &mut g);
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        });
    let Some(np_t) = found else {
        return (None, np_diag);
    };
    let init_diag = np_t.initial_inv_mass_diag().to_vec();
    let cg = ConditionalTransport::NeckPencil(Box::new(np_t));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        let mut d_fail = np_diag;
        d_fail.active = false;
        d_fail.reject_reason = Some("chain remap failed".to_owned());
        return (None, d_fail);
    }
    let note = format!(
        "Black-box NeckPencilTransport active: drivers={} ranks={:?} comp={} shear={} probes={}",
        np_diag.n_drivers,
        np_diag.child_ranks,
        np_diag.complement_dim,
        np_diag.complement_shear_applied,
        np_diag.probes_used,
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform_with_diag(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        Some(&init_diag),
        start_step,
        seed,
        30 + round,
        mix(seed, 207, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    (Some((ws, note)), np_diag)
}

/// Refine the leftover complement shear and within-block orthogonal Fisher alignment of an
/// already-active [`NeckPencilTransport`] from well-mixed Stage-2 histories (zero extra target
/// evaluations beyond remapping the `c` chain tips).
///
/// Returns `(note, remapped_pos_u, remapped_grad_u)` so the caller fits the Stage-2 metric on the
/// freshly aligned histories instead of losing them when chain states are remapped.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_refine_neck_pencil_complement<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Option<(String, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let Some(ConditionalTransport::NeckPencil(active)) = cond_gaussian.as_ref() else {
        return None;
    };
    let d = target.dim();
    let hist_cap = cascade_hist_cap(d);
    let (pos_u, grad_u) = collect_pooled_histories(states, hist_cap);
    let (refined, remapped_pos, remapped_grad) =
        active.refine_from_transport_histories(&pos_u, &grad_u)?;
    let here: Vec<Vec<f64>> = states
        .iter()
        .map(|s| {
            let mut x = vec![0.0_f64; d];
            active.forward_into(&s.theta, &mut x);
            x
        })
        .collect();
    let next = ConditionalTransport::NeckPencil(Box::new(refined));
    if !map_chains_into_cond_gaussian(
        target, &next, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        return None;
    }
    let note = if let ConditionalTransport::NeckPencil(ref t) = next {
        let dg = t.diagnostics();
        format!(
            "Black-box NeckPencilTransport active (Stage-2 refined & aligned): drivers={} ranks={:?} comp={}",
            dg.n_drivers, dg.child_ranks, dg.complement_dim
        )
    } else {
        return None;
    };
    *cond_gaussian = Some(next);
    Some((note, remapped_pos, remapped_grad))
}

/// Look for children with a scale each around the draws of the last window and install the
/// transport that undoes them, in place of the one that is active. Remaps all chains or none.
/// Afterwards as in [`flatten_funnel`]. `round` tells repeated calls apart.
///
/// Costs four Hessians if the precisions hardly vary between draws. The whole fit has to cost at
/// most a quarter of the evaluations left, of the time left at `seconds_per_eval`, and of the
/// `work` in evaluations that a better transport could save.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_arguments)]
pub(super) fn install_child_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    round: u64,
    work: u64,
    seconds_per_eval: f64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    tried_initial_fit: &mut bool,
) -> Option<(Vec<WindowChainStat>, String)> {
    let d = target.dim();
    if d > MAX_DENSE_TRANSPORT_DIM {
        return None;
    }
    let left = stop.saturating_sub(budget.used()).min(work);
    let cost = child_funnels::fit_evals(d);
    let micros = |seconds: f64| (1e6 * seconds) as u64;
    let time_left = deadline.map_or(f64::INFINITY, |dl| dl.remaining());
    if v06_child_fit_affordable(left, cost) == 0
        || v06_child_fit_affordable(micros(time_left), micros(cost as f64 * seconds_per_eval)) == 0
    {
        return None;
    }
    if cond_gaussian.is_none() {
        *tried_initial_fit = true;
    }
    let to_target = |transport: Option<&ConditionalTransport>, u: &[f64]| match transport {
        Some(t) => {
            let mut x = vec![0.0_f64; d];
            t.forward_into(u, &mut x);
            x
        }
        None => u.to_vec(),
    };
    // Draws far into the window have forgotten where their chain started.
    let points: Vec<Vec<f64>> = states
        .iter()
        .flat_map(|s| {
            let draws = s.adapter_histories().0;
            &draws[draws.len() / 3..]
        })
        .map(|u| to_target(cond_gaussian.as_ref(), u))
        .collect();
    let found = {
        let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
        let grad = |x: &[f64]| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            guard.log_density_grad(x, &mut g).is_finite().then_some(g)
        };
        match cond_gaussian {
            Some(ConditionalTransport::ManyChildren(active)) => active.refit(&points, &grad),
            _ => ChildFunnels::fit(&points, &grad),
        }?
    };
    let (before, after) = found.spread();
    let note = format!(
        "Black-box ChildFunnels active: {} children, spread of log-scales {before:.2} -> {after:.2}",
        found.n_children()
    );
    let next = ConditionalTransport::ManyChildren(Box::new(found));
    let here: Vec<Vec<f64>> = states
        .iter()
        .map(|s| to_target(cond_gaussian.as_ref(), &s.theta))
        .collect();
    if !map_chains_into_cond_gaussian(
        target,
        &next,
        &here,
        &[],
        states,
        budget,
        stop,
        deadline,
        parallel,
    ) {
        return None;
    }
    *cond_gaussian = Some(next);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        &[],
        states,
        metric,
        start_step,
        seed,
        20 + round,
        mix(seed, 206, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    Some((ws, note))
}

/// Re-equilibrate chains that have just moved to new coordinates, for [`FUNNEL_REEQUIL_STEPS`]
/// transitions under a unit metric, which is the scale of those coordinates.
#[allow(clippy::too_many_arguments)]
pub(super) fn settle_after_transform<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    barrier_idx: u64,
    window_seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    settle_after_transform_with_diag(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        None,
        start_step,
        seed,
        barrier_idx,
        window_seed,
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn settle_after_transform_with_diag<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    init_diag: Option<&[f64]>,
    start_step: usize,
    seed: u64,
    barrier_idx: u64,
    window_seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    let default_diag;
    let diag_slice = if let Some(d_in) = init_diag
        && d_in.len() == metric.dim()
        && d_in.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        d_in
    } else {
        default_diag = vec![1.0; metric.dim()];
        &default_diag
    };
    *metric = LowRankDiagMetric::diagonal(diag_slice);
    for st in states.iter_mut() {
        st.clear_late_divergences();
    }
    refresh_steps_across_chains(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        1.0,
        true,
        seed,
        barrier_idx,
        config,
        budget,
        stop,
        deadline,
        parallel,
    );
    let mut config = config.clone();
    config.max_tree_depth = 7;
    let end = start_step + FUNNEL_REEQUIL_STEPS;
    run_window_across_chains(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        start_step,
        end,
        start_step + 30,
        end,
        start_step + 20,
        window_seed,
        &config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )
}

/// Move all chains, which stand at `here` in target coordinates, into those of `cg`,
/// all-or-nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn map_chains_into_cond_gaussian<T: Target + Sync>(
    target: &T,
    cg: &ConditionalTransport,
    here: &[Vec<f64>],
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> bool {
    let eval_one = |k: usize| -> Option<(Vec<f64>, f64, Vec<f64>)> {
        let u = cg.inverse(&here[k]);
        if !u.iter().all(|v| v.is_finite()) {
            return None;
        }
        let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, Some(cg), funnels);
        let mut gu = vec![0.0_f64; u.len()];
        match eval.log_density_grad(&u, &mut gu) {
            Ok(EvalOutcome::Finite(lp_u)) => Some((u, lp_u, gu)),
            _ => None,
        }
    };
    let mapped: Option<Vec<_>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };
    let Some(mapped) = mapped else { return false };
    for (st, (u, lp_u, gu)) in states.iter_mut().zip(mapped) {
        st.set_state_after_reparam(u, lp_u, gu);
    }
    true
}

/// Outcome of [`undo_funnels`].
pub(super) struct FunnelsUndone {
    /// Windows after the last change of coordinates.
    pub(super) windows: Vec<WindowChainStat>,
    /// Scheduled transitions per chain that the changes advanced `step_cursor` by.
    pub(super) steps: usize,
    /// Actual completed warmup transitions summed across all chains and re-equilibration rounds.
    pub(super) completed_chain_transitions: usize,
    pub(super) note: Option<String>,
}

/// Look for funnels in the draws of the last window, in which a transition took `evals_per_step`,
/// and undo them. `None` if nothing changed.
///
/// Children that share a driver are cheapest to undo together, and finding them costs no
/// evaluations. Only if there are none, `search_children` allows to look for children with a scale
/// each. Once those are active, this refits them.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_arguments)]
pub(super) fn undo_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &mut Vec<SubspaceFunnel>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    search_children: bool,
    evals_per_step: f64,
    steps_left: usize,
    start_step: usize,
    seed: u64,
    first_round: u64,
    clock: &Stopwatch,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    tried_initial_fit: &mut bool,
) -> Option<FunnelsUndone> {
    let many =
        |t: &Option<ConditionalTransport>| matches!(t, Some(ConditionalTransport::ManyChildren(_)));
    let refit = many(cond_gaussian);
    if cond_gaussian.is_some() && !refit {
        return None;
    }
    let found = if refit {
        Vec::new()
    } else {
        let histories: Vec<_> = states
            .iter()
            .map(PooledChainState::adapter_histories)
            .collect();
        SubspaceFunnel::fit_with_deadline(&histories, deadline)
    };
    let shared = found.iter().any(|f| f.n_children() > 1);
    let mut undone: Option<FunnelsUndone> = None;
    let mut completed_chain_transitions = 0_usize;
    if refit || (search_children && funnels.is_empty() && !shared) {
        // The first fit sees only what the chains reached in the original coordinates, so it is
        // followed by another.
        let rounds = if refit { 1 } else { 2 };
        for round in 0..rounds {
            let steps = round * FUNNEL_REEQUIL_STEPS;
            let work = if many(cond_gaussian) {
                u64::MAX
            } else {
                (evals_per_step * (states.len() * steps_left) as f64) as u64
            };
            let Some((windows, note)) = install_child_funnels(
                target,
                cond_gaussian,
                states,
                metric,
                start_step + steps,
                seed,
                first_round + round as u64,
                work,
                clock.elapsed() / budget.used().max(1) as f64,
                config,
                budget,
                stop,
                per_chain_allowance,
                deadline,
                parallel,
                tried_initial_fit,
            ) else {
                break;
            };
            completed_chain_transitions += window_completed_transitions(&windows);
            undone = Some(FunnelsUndone {
                windows,
                steps: steps + FUNNEL_REEQUIL_STEPS,
                completed_chain_transitions,
                note: Some(note),
            });
        }
    }
    if undone.is_some() || many(cond_gaussian) {
        return undone;
    }
    let windows = flatten_funnel(
        target,
        found,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )?;
    let flat_completed = window_completed_transitions(&windows);
    Some(FunnelsUndone {
        windows,
        steps: FUNNEL_REEQUIL_STEPS,
        completed_chain_transitions: flat_completed,
        note: None,
    })
}

/// Append the changes of coordinates in `found` to `funnels`, move the chains there and
/// re-equilibrate them for [`FUNNEL_REEQUIL_STEPS`] transitions under a unit metric, which is the
/// scale of the new coordinates. Returns the per-chain [`WindowChainStat`], or `None` if nothing
/// changed.
#[allow(clippy::too_many_arguments)]
pub(super) fn flatten_funnel<T: Target + Sync>(
    target: &T,
    found: Vec<SubspaceFunnel>,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &mut Vec<SubspaceFunnel>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Option<Vec<WindowChainStat>> {
    if found.is_empty() {
        return None;
    }
    let known = funnels.len();
    funnels.extend(found);
    if !map_chains_into_funnels(
        target,
        cond_gaussian,
        funnels,
        known,
        states,
        budget,
        stop,
        deadline,
        parallel,
    ) {
        funnels.truncate(known);
        return None;
    }
    Some(settle_after_transform(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        start_step,
        seed,
        10 + funnels.len() as u64,
        mix(seed, 205, funnels.len() as u64),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    ))
}

/// Move all chains from the coordinates of the first `known` of `funnels` to those of all of
/// them. Either every chain moves or none does (then `false`).
#[allow(clippy::too_many_arguments)]
pub(super) fn map_chains_into_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    known: usize,
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> bool {
    let eval_one = |k: usize| -> Option<(Vec<f64>, f64, Vec<f64>)> {
        let w = funnels[known..]
            .iter()
            .fold(states[k].theta.clone(), |z, f| f.inverse(&z));
        let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::new(&guard, cond_gaussian, funnels);
        let mut gw = vec![0.0_f64; w.len()];
        match eval.log_density_grad(&w, &mut gw) {
            Ok(EvalOutcome::Finite(lp_w)) => Some((w, lp_w, gw)),
            _ => None,
        }
    };
    let mapped: Option<Vec<_>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };
    let Some(mapped) = mapped else { return false };
    for (st, (w, lp_w, gw)) in states.iter_mut().zip(mapped) {
        st.set_state_after_reparam(w, lp_w, gw);
    }
    true
}
