//! Core Layer-1 Phase-0 scouting, symmetry folding, and kernel dispatch across
//! `FrozenStudentImh`, `RowMhmc`, `MultiChartBridge`, and `AdaptiveWalnuts`.

use numenomics_core::rng::PhaseDomain;
use numenomics_kernels::v08_envelope::v06_row_exact_hessian_affordable;

use super::adaptive_walnuts::{self, Stage1RecenterFn, run_adaptive_walnuts_mut};
use super::config::{CascadeConfig, CascadeKernel, OutputContract};
use super::coordinate_symmetry::CoordinateSymmetry;
use super::diagnostics::CascadeDiagnostics;
use super::frozen_imh::{FrozenImhPlan, run_frozen_student_imh, try_admit_frozen_student_imh};
use super::frozen_transport::{FrozenTransport, FrozenTransportCoords};
use super::routing::{
    RefTarget, invariant_rhat, mode_fixed_at_origin, select_symmetry_plate_blocks,
};
use super::scout::{
    DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin, ScoutConfig, run_parallel_scout, with_all_copies,
};
use super::trace;
use crate::cascade::plan::{
    BudgetedTarget, CascadeKernel as PlanCascadeKernel, CascadeRunConfig as PlanRunConfig,
    Deadline, EvalBudget, Stopwatch, run_cascade_with_seeded_basins_and_plan,
};
use crate::sampling::{self, StreamTag};
use crate::target::{EvalCounter, Target};

/// Internal result returned by [`run_cascade_core`] / [`run_cascade_core_mut`], preserving any
/// permanently frozen warmup transport and its `z`-space production chains for frozen-coordinate
/// `BridgeLogZ` estimation.
pub(super) struct CascadeCoreOutput {
    pub(super) chains: Vec<Vec<Vec<f64>>>,
    pub(super) log_weights: Option<Vec<f64>>,
    pub(super) abstain_reason: Option<String>,
    pub(super) diagnostics: CascadeDiagnostics,
    pub(super) frozen_transport: Option<FrozenTransport>,
    pub(super) frozen_z_chains: Option<FrozenTransportCoords>,
}

impl CascadeCoreOutput {
    fn aborted(abstain_reason: Option<String>, diagnostics: CascadeDiagnostics) -> Self {
        Self {
            chains: Vec::new(),
            log_weights: None,
            abstain_reason,
            diagnostics,
            frozen_transport: None,
            frozen_z_chains: None,
        }
    }

    pub(super) fn into_tuple(
        self,
    ) -> (
        Vec<Vec<Vec<f64>>>,
        Option<Vec<f64>>,
        Option<String>,
        CascadeDiagnostics,
    ) {
        (
            self.chains,
            self.log_weights,
            self.abstain_reason,
            self.diagnostics,
        )
    }
}

/// Core Layer-1 execution on an already-prepared (possibly peeled / non-centered / Schur-collapsed)
/// target `work_target`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn run_cascade_core<T: Target + Sync>(
    work_target: &T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
    let mut wrapped = RefTarget(work_target);
    run_cascade_core_mut(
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
pub(super) fn run_cascade_core_mut<T: Target + Sync>(
    work_target: &mut T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
    if !cfg.parallel_chains {
        return crate::par::with_serial_execution(|| {
            run_cascade_core_mut_impl(
                work_target,
                cfg,
                budget,
                inner_counter,
                clock,
                plate_blocks,
                stage1_recenter,
                diag,
            )
        });
    }
    run_cascade_core_mut_impl(
        work_target,
        cfg,
        budget,
        inner_counter,
        clock,
        plate_blocks,
        stage1_recenter,
        diag,
    )
}

#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn run_cascade_core_mut_impl<T: Target + Sync>(
    work_target: &mut T,
    cfg: &CascadeConfig,
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    mut diag: CascadeDiagnostics,
) -> CascadeCoreOutput {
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

    // Check whether the single discovered basin is fixed at the origin under EVERY signed
    // permutation (`4 * ||m||^2 <= 1e-4 * min_k(s_k)^2`, certified by
    // `signedPerm_displacement_sq_le` in `CoordinateSymmetry.lean`). When so, no subgroup of
    // signed permutations can unfold any second basin copy, so trying `FrozenStudentImh` BEFORE
    // `CoordinateSymmetry::find` avoids seconds of Schreier-Sims work on high-D radially
    // symmetric heavy-tail targets while NEVER bypassing symmetry for off-origin modes.
    scout_guard.flush();
    if budget.is_aborted() {
        diag.scout_evals = budget.used();
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
    let scout_exhausted_pre_sym = scout_guard.exhausted();
    let has_pruned_traps = scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0;
    let imh_eligible_pre_sym = d <= 96
        && !scout.basins.is_empty()
        && match cfg.force_kernel {
            None => {
                !scout.constant_hessian
                    && (scout.basins[0].local_chol.is_some() || scout.basins[0].converged)
            }
            Some(CascadeKernel::FrozenStudentImh) => true,
            Some(_) => false,
        };
    let origin_fixed = scout.basins.first().is_some_and(mode_fixed_at_origin);
    let try_imh_first = numenomics_kernels::coordinate_symmetry::imh_before_symmetry_gate(
        u32::from(scout_exhausted_pre_sym),
        u32::from(scout.multimodal),
        u32::try_from(scout.basins.len()).unwrap_or(u32::MAX),
        u32::from(has_pruned_traps),
        u32::from(origin_fixed),
        u32::from(imh_eligible_pre_sym),
    ) == 1;

    let mut frozen_imh_plan: Option<FrozenImhPlan> = None;
    let mut imh_already_tried = false;
    if try_imh_first {
        imh_already_tried = true;
        let forced = cfg.force_kernel == Some(CascadeKernel::FrozenStudentImh);
        if let Some(plan) = try_admit_frozen_student_imh(
            &*work_target,
            scout.basins.as_slice(),
            None,
            budget,
            warm_stop,
            warm_deadline,
            cfg.seed,
            forced,
        ) {
            frozen_imh_plan = Some(plan);
        }
    }

    // Basins that are copies of each other under a symmetry of the density are one basin. Sampling
    // it and spreading the draws covers them all with equal weight, so nothing has to cross between
    // them. Skip symmetry discovery when an origin-fixed unimodal `FrozenStudentImh` plan has
    // already been admitted (`imh_skip_symmetry_invariant` in `CoordinateSymmetry.lean`).
    let symmetry = if frozen_imh_plan.is_none()
        && cfg.enable_symmetry
        && cfg.max_evals == 0
        && !scout.constant_hessian
    {
        scout_guard.flush();
        let before = budget.used();
        let mut rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Coupled, 50_000);
        let basins: Vec<(&[f64], &[f64])> = (scout.basins.iter().chain(&scout.pruned))
            .map(|b| (&b.mode[..], &b.diag_scale[..]))
            .collect();
        let sym_deadline = warm_deadline.map(|wdl| {
            let rem = wdl.remaining();
            if rem <= 0.0 {
                wdl
            } else {
                let sym_budget = (rem * 0.25).min(2.0);
                clock.deadline_from_now(Some(sym_budget)).unwrap_or(wdl)
            }
        });
        let grad = |x: &[f64], g: &mut [f64]| scout_guard.log_density_grad(x, g);
        let found =
            CoordinateSymmetry::find_with_deadline(d, &basins, grad, &mut rng, sym_deadline);
        if let Some(symmetry) = &found {
            let log_density = |x: &[f64]| scout_guard.log_density(x);
            scout.fold_copies(symmetry, log_density);
            if scout.multimodal
                && let Some(all) =
                    with_all_copies(&scout.basins, symmetry, |x| scout_guard.log_density(x))
            {
                charts = all;
            }
            diag.symmetry_ln_order = symmetry.ln_order();
        }
        scout_guard.flush();
        diag.symmetry_evals = budget.used() - before;
        found
    } else {
        None
    };

    scout_guard.flush();
    if budget.is_aborted() {
        diag.scout_evals = budget.used();
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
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
    drop(scout_guard);
    let clean_equal_mass_multimodal = !scout_exhausted
        && scout.multimodal
        && d <= 96
        && !(scout.n_raw_clusters >= 3 && scout.n_pruned_traps > 0);
    // When `scout.multimodal` is true, `charts` is already unfolded over all symmetry copies;
    // otherwise pass `symmetry` into `try_admit_frozen_student_imh` so unfolding happens only
    // after the radial probe confirms an elliptical heavy tail (avoiding eager orbit scans on
    // unimodal symmetric non-Student-t targets).
    let imh_basins: &[DiscoveredBasin] = if scout.multimodal {
        charts.as_slice()
    } else {
        scout.basins.as_slice()
    };
    let imh_symmetry = if scout.multimodal {
        None
    } else {
        symmetry.as_ref()
    };
    let try_imh = !imh_already_tried
        && !scout_exhausted
        && d <= 96
        && !imh_basins.is_empty()
        && !has_pruned_traps
        && match cfg.force_kernel {
            None => {
                !scout.constant_hessian
                    && (imh_basins[0].local_chol.is_some() || imh_basins[0].converged)
            }
            Some(CascadeKernel::FrozenStudentImh) => true,
            Some(_) => false,
        };
    if try_imh {
        let forced = cfg.force_kernel == Some(CascadeKernel::FrozenStudentImh);
        if let Some(plan) = try_admit_frozen_student_imh(
            &*work_target,
            imh_basins,
            imh_symmetry,
            budget,
            warm_stop,
            warm_deadline,
            cfg.seed,
            forced,
        ) {
            frozen_imh_plan = Some(plan);
        }
    }
    if budget.is_aborted() {
        diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_evals = diag.warmup_evals;
        diag.total_seconds = clock.elapsed();
        return CascadeCoreOutput::aborted(
            Some("aborted by fail-closed target guard".to_owned()),
            diag,
        );
    }
    let attempted_imh = imh_already_tried || try_imh;
    // If IMH admission was declined (or chain initialization fails later) under a tight
    // evaluation cap and exhausted (or nearly exhausted) the original warmup window, recompute
    // `warm_stop` and `warm_deadline` cleanly from the remaining budget so fallback kernels never
    // abstain at initialization.
    let recompute_warm_window =
        |cur_warm_stop: u64, cur_warm_deadline: Option<Deadline>| -> (u64, Option<Deadline>) {
            if budget_cap != u64::MAX {
                let rem = budget.remaining();
                if rem > 0 && cur_warm_stop.saturating_sub(budget.used()) < 256 {
                    let new_warm_stop = budget.used().saturating_add(
                        ((rem as f64) * warmup_frac)
                            .round()
                            .max(1.0)
                            .min(rem as f64) as u64,
                    );
                    let new_warm_deadline = deadline.map(|dl| {
                        let rem_s = dl.remaining().max(0.05);
                        clock
                            .deadline(Some(clock.elapsed() + rem_s * warmup_frac))
                            .unwrap_or(dl)
                    });
                    return (new_warm_stop, new_warm_deadline);
                }
            }
            (cur_warm_stop, cur_warm_deadline)
        };
    let (mut warm_stop, mut warm_deadline) =
        if (attempted_imh || scout_exhausted) && frozen_imh_plan.is_none() {
            recompute_warm_window(warm_stop, warm_deadline)
        } else {
            (warm_stop, warm_deadline)
        };
    let row_warm_left = if budget_cap == u64::MAX {
        u64::MAX
    } else {
        warm_stop.saturating_sub(budget.used())
    };
    let mut selected = match cfg.force_kernel {
        Some(CascadeKernel::FrozenStudentImh) if frozen_imh_plan.is_some() => {
            CascadeKernel::FrozenStudentImh
        }
        Some(
            CascadeKernel::FrozenStudentImh
            | CascadeKernel::SqueezeRejection1D
            | CascadeKernel::EssAsis
            | CascadeKernel::LockstepW4Mams,
        ) => {
            if clean_equal_mass_multimodal {
                CascadeKernel::MultiChartBridge
            } else {
                CascadeKernel::AdaptiveWalnuts
            }
        }
        Some(k) => k,
        None if frozen_imh_plan.is_some() => CascadeKernel::FrozenStudentImh,
        None if !scout_exhausted
            && scout.constant_hessian
            && !scout.multimodal
            && v06_row_exact_hessian_affordable(d as u64, row_warm_left, 1024) == 1 =>
        {
            CascadeKernel::RowMhmc
        }
        None if clean_equal_mass_multimodal => CascadeKernel::MultiChartBridge,
        None => CascadeKernel::AdaptiveWalnuts,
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

    let imh_out = if selected == CascadeKernel::FrozenStudentImh {
        let plan = frozen_imh_plan.expect("FrozenStudentImh selected only when admitted");
        if let Some(res) = run_frozen_student_imh(
            &*work_target,
            &plan,
            cfg,
            budget,
            inner_counter,
            clock,
            deadline,
            &mut diag,
        ) {
            Some(res)
        } else {
            (warm_stop, warm_deadline) = recompute_warm_window(warm_stop, warm_deadline);
            selected = if clean_equal_mass_multimodal {
                CascadeKernel::MultiChartBridge
            } else {
                CascadeKernel::AdaptiveWalnuts
            };
            None
        }
    } else {
        None
    };

    let (
        mut chains,
        log_weights,
        abstain_reason,
        refuted,
        mut diag,
        frozen_transport,
        mut frozen_z_chains,
    ) = if let Some((chains, lw, abstain)) = imh_out {
        (chains, lw, abstain, false, diag, None, None)
    } else if matches!(
        selected,
        CascadeKernel::RowMhmc | CascadeKernel::MultiChartBridge
    ) {
        let pre_kernel_evals = budget.used();
        let rem_evals = if budget_cap == u64::MAX {
            0
        } else {
            let rem = budget.remaining();
            if rem == 0 {
                // Never forward `0` to `cascade::plan` when capped (`plan` treats `0` as uncapped).
                diag.kernel = Some(selected);
                diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_seconds = clock.elapsed();
                return CascadeCoreOutput::aborted(
                    Some("evaluation budget exhausted during Phase-0 scout".to_owned()),
                    diag,
                );
            }
            rem as usize
        };
        let rem_secs = deadline.map(|dl| dl.remaining().max(0.05));
        let plan_cfg = PlanRunConfig {
            max_evals: rem_evals,
            max_seconds: rem_secs,
            n_chains: c,
            draws_per_chain: n,
            warmup_frac,
            seed: cfg.seed,
            parallel_chains: cfg.parallel_chains,
            enable_cgtt: true,
            force_kernel: Some(match selected {
                CascadeKernel::RowMhmc => PlanCascadeKernel::RowMhmc,
                CascadeKernel::MultiChartBridge => PlanCascadeKernel::MultiChartBridge,
                CascadeKernel::AdaptiveWalnuts
                | CascadeKernel::FrozenStudentImh
                | CascadeKernel::SqueezeRejection1D
                | CascadeKernel::EssAsis
                | CascadeKernel::LockstepW4Mams => {
                    unreachable!()
                }
            }),
        };
        // Direct scout.basins -> MultiChartBridge / RowMhmc handoff (bypasses redundant `find_basins()`).
        // Only hand a single scout mode directly into `RowMhmc`'s exact-Hessian Gaussian fast path
        // when Phase-0 scouting actually certified `scout.constant_hessian`; forcing `RowMhmc` on a
        // non-Gaussian target (such as a narrow-mode + broad-background mixture) must NOT assume
        // exact global Gaussianity from the narrow central mode's local Hessian.
        let seeded = if selected == CascadeKernel::MultiChartBridge {
            charts.as_slice()
        } else if selected == CascadeKernel::RowMhmc
            && scout.constant_hessian
            && !scout.basins.is_empty()
        {
            &scout.basins[..1]
        } else {
            &[]
        };
        let (out, _plan) =
            run_cascade_with_seeded_basins_and_plan(&*work_target, &plan_cfg, seeded);
        // The kernel kept its own count; what follows must see what is left.
        budget.add(out.diagnostics.total_evals);
        diag.kernel = Some(selected);
        diag.step_size = out.diagnostics.step_size;
        diag.thin = out.diagnostics.thin;
        diag.n_divergent = out.diagnostics.n_divergent;
        diag.n_max_treedepth = out.diagnostics.n_max_treedepth;
        diag.n_walnuts_reversibility_rejects = out.diagnostics.n_walnuts_reversibility_rejects;
        diag.warmup_evals = inner_counter.map_or_else(
            || pre_kernel_evals + out.diagnostics.warmup_evals,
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
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.total_seconds = clock.elapsed();
        diag.warmup_seconds = out.diagnostics.warmup_seconds;
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        diag.n_chains = out.diagnostics.n_chains;
        diag.draws_per_chain = out.diagnostics.draws_per_chain;
        diag.notes.extend(out.diagnostics.notes);
        (
            out.chains,
            out.log_weights,
            out.abstain_reason,
            false,
            diag,
            None,
            None,
        )
    } else {
        let sym_plate_blocks = if plate_blocks.is_none() {
            symmetry
                .as_ref()
                .and_then(|sym| select_symmetry_plate_blocks(sym, d))
        } else {
            None
        };
        let effective_plate_blocks = plate_blocks.or(sym_plate_blocks.as_deref());
        let aw = run_adaptive_walnuts_mut(
            work_target,
            cfg,
            &scout.basins,
            &scout.pruned,
            scout.multimodal,
            budget,
            inner_counter,
            clock,
            deadline,
            warm_deadline,
            warm_stop,
            effective_plate_blocks,
            stage1_recenter,
            symmetry.as_ref(),
            diag,
        );
        let refuted = aw.symmetry_refuted;
        (
            aw.chains,
            None,
            aw.abstain_reason,
            refuted,
            aw.diagnostics,
            aw.frozen_transport,
            aw.frozen_z_chains,
        )
    };

    if budget.is_aborted() {
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
        diag.total_seconds = clock.elapsed();
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        return CascadeCoreOutput::aborted(
            abstain_reason.or_else(|| Some("aborted by fail-closed target guard".to_owned())),
            diag,
        );
    }

    // Copies hold equal mass, whichever of them the chains visited.
    // `FrozenStudentImh` already constructs its proposal over the full unfolded orbit, so skip
    // post-production spreading for it.
    if let Some(symmetry) = symmetry
        .filter(|_| selected != CascadeKernel::FrozenStudentImh && (refuted || !chains.is_empty()))
    {
        let total = || inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        let before = total();
        // No deadline: a run that stopped at it still has to check its draws.
        let guard = BudgetedTarget::new(&*work_target, budget, u64::MAX, u64::MAX, None);
        let seed = adaptive_walnuts::mix(cfg.seed, 300, 0);
        diag.symmetry_rhat = invariant_rhat(&symmetry, &chains);
        diag.symmetry_spread =
            !refuted && symmetry.spread(&mut chains, seed, |x| guard.log_density(x));
        drop(guard);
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
            let cfg = CascadeConfig {
                enable_symmetry: false,
                seed: adaptive_walnuts::mix(cfg.seed, 301, 0),
                ..cfg.clone()
            };
            let mut diag = blank;
            diag.notes.push(note);
            return run_cascade_core_mut(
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
        // Symmetry spread modified `chains` in `x`-space, so pull the spread draws back through
        // `T^{-1}` to keep `frozen_z_chains` strictly aligned with the spread `x`-chains.
        if let Some(ref tf) = frozen_transport {
            frozen_z_chains = if cfg.output_contract == OutputContract::IntegralEstimate {
                tf.pull_back_chains(&chains)
            } else {
                None
            };
        }
        diag.notes.push(note);
        let evals = total() - before;
        diag.total_evals += evals;
        diag.sampling_evals += evals;
        let seconds = clock.elapsed() - diag.total_seconds;
        diag.total_seconds += seconds;
        diag.sampling_seconds += seconds;
    }
    CascadeCoreOutput {
        chains,
        log_weights,
        abstain_reason,
        diagnostics: diag,
        frozen_transport,
        frozen_z_chains,
    }
}
