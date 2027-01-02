//! Top-level Cascade entrypoints (`run_cascade`, `run_cascade_with_model`) and Layer-2
//! structural pass orchestration (`run_on_target`).

use numenomics_ir::ModelGraph;
use numenomics_kernels::v06_density_gate::{v06_gate_affordable, v06_remaining_evals};

use super::adaptive_walnuts::Stage1RecenterFn;
use super::bym2_transport::{
    Bym2CalibrationOutcome, Bym2GuardedPulledTarget, MAX_PILOT_LOG_SIGMA_SD,
};
use super::compiled_target::CompiledTarget;
use super::config::{CascadeConfig, CascadeKernel, OutputContract};
use super::diagnostics::{CascadeDiagnostics, CascadeOutput};
use super::dispatch::{run_cascade_core, run_cascade_core_mut};
use super::elliptical_asis::{
    ESS_ASIS_CERT_PROBE_EVALS, EssAsisConfig, EssAsisDeclineReason, EssAsisRunOutcome,
    EssAsisSpecModel, ess_asis_max_audit_evals_per_chain, run_ess_asis,
};
use super::gp_collapse::{GP_CERTIFY_PROBE_EVALS, GpCollapsedTarget};
use super::group_whitening;
use super::integral_bridge::{
    DEFAULT_INTEGRAL_ESTIMATE_BUDGET, format_integral_estimate_note,
    maybe_run_collapsed_integral_estimate, maybe_run_frozen_transport_integral_estimate,
    maybe_run_integral_estimate, maybe_run_mapped_with_frozen_transport,
};
use super::routing::{
    FailClosedTarget, RefTarget, WOODBURY_FUNNEL_PREFER_PASS1_MIN_N, bym2_transport_env_enabled,
    lift_collapsed_chains, select_schur_block, select_uniform_plate_blocks, select_woodbury_block,
    sv_transport_env_enabled, woodbury_elim_covered_by_pass1_funnels,
};
use super::schur::{
    MAX_WOODBURY_P_DIM, SchurCollapseSpec, SchurCollapsedTarget, WoodburyCollapsedTarget,
};
use super::stage0::{Stage0Outcome, try_run_stage0_gaussian_collapse};
use super::sv_transport::SvTridiagPulledTarget;
use super::target_ess;
use super::whitebox::{self, StructuralPulledTarget};
use crate::cascade::plan::{EvalBudget, Stopwatch};
use crate::target::{Counted, EvalCounter, Target};

/// Run Cascade Layer-1 Black-Box inference on `target` (equivalent to
/// [`run_cascade_with_model`] with `model_graph = None`).
pub fn run_cascade<T: Target + Sync>(target: &T, cfg: &CascadeConfig) -> CascadeOutput {
    run_cascade_with_model(target, None, cfg)
}

/// Run Cascade Two-Layer inference on `target` with an optional PPL-agnostic
/// [`ModelGraph`] handle.
///
/// Whenever `model_graph` is `Some`, strictly certified Layer-2 structural passes activate
/// automatically (Pass 0 affine peeling, Pass 1 structural non-centering, Pass 2 certified
/// conditional-Gaussian Schur / Woodbury / uncollapsed-GP collapse when enabled, Pass 3
/// `log_sum_exp` scouting metadata) while keeping 100% of evaluations metered through `target`.
/// When `model_graph` is `None`, falls back seamlessly to Layer-1 black-box `Adaptive-WALNUTS`.
///
/// A fully lifted model is sampled on its compiled density
/// ([`CascadeConfig::enable_compiled_density`]); `target` then only certifies and audits it.
pub fn run_cascade_with_model<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
) -> CascadeOutput {
    if let Some(te_cfg) = cfg.target_ess.as_ref() {
        return target_ess::run_cascade_target_ess(target, model_graph, cfg, te_cfg);
    }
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
    let eligible_mg = model_graph
        .filter(|mg| cfg.enable_compiled_density && affordable && mg.dim == target.dim());

    // The configuration for a run after `spent` evaluations; `None` if nothing is left.
    let remaining_cfg = |spent: u64| -> Option<CascadeConfig> {
        let max_evals = match (cfg.max_evals, v06_remaining_evals(cap, spent)) {
            (0, _) => 0,
            (_, 0) => return None,
            (_, left) => usize::try_from(left).unwrap_or(usize::MAX),
        };
        Some(CascadeConfig {
            max_evals,
            ..cfg.clone()
        })
    };

    let Some(mg) = eligible_mg else {
        let trusted_mg = model_graph.filter(|_| !cfg.require_certified_lift);
        let mut out = run_on_target(&target, trusted_mg, cfg, clock, false);
        out.diagnostics.oracle_evals = out.diagnostics.total_evals;
        if let Some(mg) = model_graph.filter(|_| cfg.require_certified_lift) {
            out.diagnostics.notes.push(if mg.dim == target.dim() {
                "Lifted model not used: the compiled density is disabled, or the evaluation budget cannot pay for its checks".to_owned()
            } else {
                format!(
                    "Lifted model not used: its dimension {} is not {}",
                    mg.dim,
                    target.dim()
                )
            });
        }
        return out;
    };

    // Build candidate compiled targets: when Pass 0 affine peeling is enabled and available,
    // prefer the peeled `u`-space `CompiledDensity` (eliminating all 4 `A` / `A^{-1}` matvecs
    // per evaluation), falling back cleanly to `z`-space `CompiledDensity` or raw oracle if
    // compilation or certification fails.
    let mut prior_checks = 0_u64;
    let mut prior_check_evals = 0_u64;
    let mut prior_hvp_evals = 0_u64;
    let mut prior_notes: Vec<String> = Vec::new();
    let mut certified: Option<(CompiledTarget<'_>, bool)> = None;
    let mut compile_err: Option<String> = None;

    if cfg.enable_whitebox_peel
        && let Some(peel) = mg
            .affine_peel
            .as_ref()
            .filter(|p| p.dim == target.dim() && p.log_abs_det_a.is_finite())
        && let Some(peeled_res) = mg.compile_peeled_density()
    {
        match peeled_res {
            Ok(peeled_density) => {
                let mut compiled = CompiledTarget::new_peeled(target, peeled_density, peel.clone());
                match compiled.certify(cfg.seed) {
                    Ok(()) => certified = Some((compiled, true)),
                    Err(e) => {
                        prior_checks += compiled.checks();
                        prior_check_evals += compiled.check_evals();
                        prior_hvp_evals += compiled.hvp_evals();
                        prior_notes.push(format!("Peeled compiled density not used: {e}"));
                    }
                }
            }
            Err(e) => {
                prior_notes.push(format!("Peeled compiled density not compiled: {e}"));
            }
        }
    }

    if certified.is_none()
        && v06_gate_affordable(v06_remaining_evals(cap, prior_check_evals), reserve) == 1
    {
        match mg.compile_density() {
            Ok(density) => {
                let mut compiled = CompiledTarget::new(target, density);
                match compiled.certify(cfg.seed) {
                    Ok(()) => certified = Some((compiled, false)),
                    Err(e) => {
                        prior_checks += compiled.checks();
                        prior_check_evals += compiled.check_evals();
                        prior_hvp_evals += compiled.hvp_evals();
                        prior_notes.push(format!("Compiled density not used: {e}"));
                    }
                }
            }
            Err(e) => compile_err = Some(e),
        }
    }

    let Some((mut compiled, peeled_compiled)) = certified else {
        // If any certification ran and failed, the lift contradicted the oracle, so do not
        // trust the graph's structural certificates either. If nothing failed certification
        // (only compilation was unsupported, e.g. opaque `scan_all` or `mv_normal`), under
        // `require_certified_lift` retain ONLY:
        // 1. pure global diffeomorphism transports (`global_transport_only_clone`, wrapping the
        //    exact oracle target without replacing its density), or
        // 2. a compiler-verified `ess_asis_gp` spec (`compiler_verified_ess_asis_only_clone`,
        //    strictly requiring `EssAsisProvenance::CompilerVerified` structural provenance).
        let uncompiled_certified_mg = if prior_checks == 0 && cfg.require_certified_lift {
            let transport_mg = if (cfg.enable_sv_transport && sv_transport_env_enabled())
                || (cfg.enable_bym2_transport && bym2_transport_env_enabled())
            {
                model_graph.and_then(ModelGraph::global_transport_only_clone)
            } else {
                None
            };
            transport_mg.or_else(|| {
                if cfg.enable_ess_asis {
                    model_graph.and_then(ModelGraph::compiler_verified_ess_asis_only_clone)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let rerun_mg = if prior_checks > 0 {
            None
        } else if cfg.require_certified_lift {
            uncompiled_certified_mg.as_ref()
        } else {
            model_graph
        };
        let rerun_cfg = remaining_cfg(prior_check_evals);
        let mut out = if let Some(left) = rerun_cfg.as_ref() {
            run_on_target(&target, rerun_mg, left, clock, false)
        } else {
            run_on_target(&target, rerun_mg, cfg, clock, false)
        };
        let diag = &mut out.diagnostics;
        diag.oracle_evals = diag.total_evals + prior_checks + prior_hvp_evals;
        diag.total_evals += prior_check_evals;
        diag.max_evals = cfg.max_evals as u64;
        diag.notes.extend(prior_notes);
        if let Some(e) = compile_err {
            diag.notes.push(format!("Compiled density not used: {e}"));
        }
        return out;
    };

    let mut discarded = None;
    let rejected = match remaining_cfg(prior_check_evals.saturating_add(reserve)) {
        Some(mut checked_cfg) => {
            checked_cfg.parallel_chains = cfg.effective_parallel_chains(true);
            let mut out = match try_run_stage0_gaussian_collapse(
                &compiled,
                mg,
                &checked_cfg,
                clock,
                peeled_compiled,
            ) {
                Stage0Outcome::Completed(stage0_out) => *stage0_out,
                Stage0Outcome::Declined {
                    spent_evals,
                    notes,
                    deadline_expired,
                } => {
                    prior_notes.extend(notes);
                    if deadline_expired {
                        let diag = CascadeDiagnostics {
                            cascade_version: "0.8.0".to_owned(),
                            output_contract: cfg.output_contract,
                            dim: target.dim(),
                            max_evals: cfg.max_evals as u64,
                            total_evals: spent_evals,
                            requested_draws_per_chain: cfg.draws_per_chain.max(2),
                            ..CascadeDiagnostics::default()
                        };
                        CascadeOutput {
                            chains: Vec::new(),
                            log_weights: None,
                            integral_estimate: None,
                            abstained: true,
                            abstain_reason: Some(
                                "wall-clock deadline expired during Stage-0 collapse".to_owned(),
                            ),
                            diagnostics: diag,
                        }
                    } else if let Some(mut fb_cfg) = remaining_cfg(
                        prior_check_evals
                            .saturating_add(reserve)
                            .saturating_add(spent_evals),
                    ) {
                        fb_cfg.parallel_chains = cfg.effective_parallel_chains(true);
                        // Under strict lift certification, never activate `mg.graph`-derived
                        // structural transforms (`funnel_edges`, `schur_blocks`, `woodbury_blocks`,
                        // `uncollapsed_gp`) unless `mg.graph` itself compiles and agrees with the
                        // certified target. When `compiled` came from an independent source lift
                        // (e.g., Stan MIR `lift_density_peeled` chosen over `graph` by the
                        // `MAX_NODES_PER_FACTOR` size heuristic), cross-check
                        // `CompiledDensity::compile(&mg.graph)` against the already-certified
                        // `compiled` target (0 oracle evals) before withholding transforms.
                        let has_graph_transforms = !mg.funnel_edges.is_empty()
                            || !mg.schur_blocks.is_empty()
                            || !mg.woodbury_blocks.is_empty()
                            || mg.uncollapsed_gp.is_some();
                        let graph_certified_against_compiled = cfg.require_certified_lift
                            && !mg.compiled_density_from_graph(peeled_compiled)
                            && has_graph_transforms
                            && peeled_compiled == mg.requires_affine_peel
                            && !mg.graph.factors().is_empty()
                            && !mg.graph.has_opaque()
                            && numenomics_ir::CompiledDensity::compile(&mg.graph).is_ok_and(
                                |graph_density| {
                                    let mut cross = CompiledTarget::new(&compiled, graph_density);
                                    cross.certify(cfg.seed).is_ok()
                                },
                            );
                        let peel_only_mg;
                        let run_mg = if cfg.require_certified_lift
                            && !mg.compiled_density_from_graph(peeled_compiled)
                            && !graph_certified_against_compiled
                        {
                            prior_notes.push(
                                "Graph-derived structural transforms withheld: certified density did not compile directly from ModelGraph::graph"
                                    .to_owned(),
                            );
                            if peeled_compiled {
                                peel_only_mg = mg.peel_only_clone();
                                Some(&peel_only_mg)
                            } else {
                                None
                            }
                        } else {
                            model_graph
                        };
                        let mut fb_out =
                            run_on_target(&compiled, run_mg, &fb_cfg, clock, peeled_compiled);
                        fb_out.diagnostics.total_evals =
                            fb_out.diagnostics.total_evals.saturating_add(spent_evals);
                        fb_out
                    } else {
                        let diag = CascadeDiagnostics {
                            cascade_version: "0.8.0".to_owned(),
                            output_contract: cfg.output_contract,
                            dim: target.dim(),
                            max_evals: cfg.max_evals as u64,
                            total_evals: spent_evals,
                            requested_draws_per_chain: cfg.draws_per_chain.max(2),
                            ..CascadeDiagnostics::default()
                        };
                        CascadeOutput {
                            chains: Vec::new(),
                            log_weights: None,
                            integral_estimate: None,
                            abstained: true,
                            abstain_reason: Some(
                                "evaluation budget exhausted during Stage-0 collapse".to_owned(),
                            ),
                            diagnostics: diag,
                        }
                    }
                }
            };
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
                    diag.oracle_evals =
                        prior_checks + prior_hvp_evals + compiled.checks() + compiled.hvp_evals();
                    diag.total_evals += prior_check_evals + compiled.check_evals();
                    diag.max_evals = cfg.max_evals as u64;
                    diag.total_seconds = clock.elapsed();
                    diag.notes.extend(prior_notes);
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
        None => "Compiled density not used: no evaluations left".to_owned(),
    };
    // The lift is wrong somewhere, so the certificates of the graph are not to be trusted either.
    let sampled = discarded.as_ref().map_or(0, |o| o.diagnostics.total_evals);
    let spent = prior_check_evals + sampled + compiled.check_evals();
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
        (left, _) => run_on_target(&target, None, left.as_ref().unwrap_or(cfg), clock, false),
    };
    let diag = &mut out.diagnostics;
    diag.oracle_evals = diag.total_evals
        + prior_checks
        + prior_hvp_evals
        + compiled.checks()
        + compiled.hvp_evals();
    diag.total_evals += spent;
    diag.max_evals = cfg.max_evals as u64;
    diag.notes.extend(prior_notes);
    diag.notes.push(rejected);
    out
}

/// Bind a Layer-2 collapse certificate to its coordinate frame: if the certificate (or
/// [`ModelGraph`]) requires affine peeling and peeling was disabled or rejected at runtime,
/// invalidate the post-peel certificate.
fn collapsed_cert_valid(
    peeled: &StructuralPulledTarget<'_, impl Target + ?Sized>,
    mg: &ModelGraph,
    block_requires_affine_peel: bool,
) -> bool {
    peeled.has_affine_peel()
        || !(block_requires_affine_peel || mg.requires_affine_peel || mg.affine_peel.is_some())
}

/// Core evaluation cap for a Layer-2 collapsed sampler after reserving setup probes, draw
/// lifting, and (under [`OutputContract::IntegralEstimate`]) integral-estimation evaluations.
fn collapsed_core_cap(
    cfg: &CascadeConfig,
    probe_evals_used: u64,
    lift_reserve: u64,
    evals_per_core: u64,
) -> u64 {
    if cfg.max_evals == 0 {
        u64::MAX
    } else {
        let avail = (cfg.max_evals as u64)
            .saturating_sub(probe_evals_used)
            .saturating_sub(lift_reserve);
        let ie_reserve = if cfg.output_contract == OutputContract::IntegralEstimate {
            (avail / 5).min(DEFAULT_INTEGRAL_ESTIMATE_BUDGET)
        } else {
            0
        };
        avail.saturating_sub(ie_reserve) / evals_per_core.max(1)
    }
}

/// Run every layer on `target`, timed from `clock`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_on_target<T: Target + Sync>(
    target: &T,
    model_graph: Option<&ModelGraph>,
    cfg: &CascadeConfig,
    clock: Stopwatch,
    peel_already_applied: bool,
) -> CascadeOutput {
    let d = target.dim();
    let n = cfg.draws_per_chain.max(2);

    let mut diag = CascadeDiagnostics {
        cascade_version: "0.8.0".to_owned(),
        output_contract: cfg.output_contract,
        dim: d,
        max_evals: cfg.max_evals as u64,
        requested_draws_per_chain: n,
        ..CascadeDiagnostics::default()
    };

    if d == 0 {
        return CascadeOutput {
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
        let peeled_for_schur = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            target,
            mg,
            cfg.enable_whitebox_peel,
            false,
            peel_already_applied,
        );
        if cfg.enable_whitebox_schur
            && let Some(block) = select_schur_block(mg, cfg.max_schur_hvp_colors)
        {
            if !collapsed_cert_valid(&peeled_for_schur, mg, block.requires_affine_peel) {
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
                let has_sym_exprs =
                    block.diag_prec_exprs.is_some() || block.sparse_prec_exprs.is_some();
                let probe_cost: u64 = if has_sym_exprs {
                    SchurCollapsedTarget::<T>::symbolic_diag_probe_cost(block.elim_coords.len())
                } else {
                    0
                };
                let min_lift_cost: u64 = if has_sym_exprs {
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
                if can_afford_setup {
                    if let Some(exprs) = block.diag_prec_exprs.clone() {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = schur.try_enable_symbolic_diag_prec(exprs);
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        sym_active = verified && !probe_faulted;
                        sym_probe_failed = !sym_active;
                    } else if let Some(entries) = block.sparse_prec_exprs.clone() {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) =
                            schur.try_enable_symbolic_sparse_prec(entries);
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        sym_active = verified && !probe_faulted;
                        sym_probe_failed = !sym_active;
                    }
                }
                if !can_afford_setup {
                    diag.notes.push(
                        "Layer-2 Schur skipped before setup probes: insufficient evaluation budget"
                            .to_owned(),
                    );
                } else if sym_probe_failed {
                    diag.notes.push(
                        "Layer-2 Schur skipped: symbolic precision probe failed; refusing unreliable secant route"
                            .to_owned(),
                    );
                }
                // Commit to Schur when setup was affordable and either:
                // 1. Exact symbolic (diagonal or block-arrowhead sparse) precision verified (2 grads/step), OR
                // 2. No symbolic probe failed and either precision is constant (`prec_parents == 0`) or
                //    a low-color block (`n_colors <= max_schur_hvp_colors`) eliminates enough coordinates
                //    to justify exact-secant HVP recovery.
                let probe_evals_used = inner_counter.total();
                let allow_nonsym_hvp = !sym_probe_failed
                    && (block.prec_parent_core_indices.is_empty()
                        || (block.n_colors <= cfg.max_schur_hvp_colors
                            && block.prec_parent_core_indices.len() <= 1
                            && block.elim_coords.len() >= 2 * block.n_colors));
                if can_afford_setup && (sym_active || allow_nonsym_hvp) {
                    let evals_per_core: u64 = if sym_active {
                        2
                    } else {
                        let colors = block.n_colors as u64;
                        let parents = block.prec_parent_core_indices.len() as u64;
                        2 + colors + 2 * parents * (1 + colors)
                    };
                    let lift_cost = schur.lift_draw_eval_cost();
                    let lift_reserve = (cfg.n_chains.max(1) as u64)
                        .saturating_mul(n as u64)
                        .saturating_mul(lift_cost);
                    let schur_cap =
                        collapsed_core_cap(cfg, probe_evals_used, lift_reserve, evals_per_core);
                    if schur_cap >= 1 {
                        let schur_budget = EvalBudget::new(schur_cap);
                        let mut schur_diag = diag.clone();
                        schur_diag.whitebox_active = true;
                        schur_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                        schur_diag.whitebox_schur_eliminated = block.elim_coords.len();
                        schur_diag.whitebox_schur_hvp_colors = block.n_colors;
                        schur_diag.notes.push(format!(
                            "Layer-2 Schur collapse active: elim={} core={} colors={} sym_diag={} sym_sparse={} peeled={}",
                            block.elim_coords.len(),
                            block.core_coords.len(),
                            block.n_colors,
                            schur.has_symbolic_diag_prec(),
                            schur.has_symbolic_sparse_prec(),
                            peeled_for_schur.has_affine_peel()
                        ));

                        let pre_schur_faults = inner_counter.n_faults();
                        let guarded_schur = FailClosedTarget::new(&schur, &schur_budget, || {
                            schur.stationarity_failures() > 0
                                || schur.recovery_failures() > 0
                                || inner_counter.n_faults() > pre_schur_faults
                        });
                        let (core_chains, log_weights, abstain_reason, mut schur_diag) =
                            run_cascade_core(
                                &guarded_schur,
                                cfg,
                                &schur_budget,
                                Some(&inner_counter),
                                clock,
                                schur_diag,
                            )
                            .into_tuple();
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
                                match lift_collapsed_chains(
                                    "Schur",
                                    |u_core, rng| schur.lift_draw(u_core, rng),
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
                                maybe_run_collapsed_integral_estimate(
                                    &schur,
                                    "schur",
                                    &schur.spec().elim_coords,
                                    |u_core| schur.conditional_full_moments(u_core),
                                    &peeled_for_schur,
                                    &core_chains,
                                    cfg,
                                    ie_rem_inner,
                                    evals_per_core.saturating_add(lift_cost),
                                    &mut schur_diag,
                                )
                                .0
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
                                schur_diag.notes.push(format_integral_estimate_note(
                                    Some(&format!("Schur orig-coord {d}D")),
                                    summary,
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
                            return CascadeOutput {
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
        // when no 1-color diagonal Schur block already activated and Pass-1 `funnel_edges` does
        // not already cover an `N >= 32` block statically.
        let woodbury_block = if cfg.enable_whitebox_schur {
            let selected = select_woodbury_block(
                mg,
                cfg.enable_whitebox_funnel,
                peeled_for_schur.has_affine_peel(),
            );
            if selected.is_none()
                && cfg.enable_whitebox_funnel
                && mg.woodbury_blocks.iter().any(|b| {
                    b.n_obs >= WOODBURY_FUNNEL_PREFER_PASS1_MIN_N
                        && b.n_obs < b.p_dim
                        && b.p_dim >= 4
                        && b.p_dim <= MAX_WOODBURY_P_DIM
                        && b.elim_coords.len() == b.p_dim
                        && !b.core_coords.is_empty()
                        && woodbury_elim_covered_by_pass1_funnels(
                            mg,
                            b,
                            true,
                            peeled_for_schur.has_affine_peel(),
                        )
                })
            {
                diag.notes.push(
                    "Layer-2 Woodbury statically deferred to Pass-1 StructuralPulledTarget + group_whitening (N >= 32 with full funnel_edges coverage)"
                        .to_owned(),
                );
            }
            selected
        } else {
            None
        };
        if let Some(wb) = woodbury_block {
            if !collapsed_cert_valid(&peeled_for_schur, mg, wb.requires_affine_peel) {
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
                            let wb_cap = collapsed_core_cap(
                                cfg,
                                probe_evals_used,
                                lift_reserve,
                                evals_per_core,
                            );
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
                                let guarded_wb =
                                    FailClosedTarget::new(&wb_target, &wb_budget, || {
                                        wb_target.stationarity_failures() > 0
                                            || wb_target.recovery_failures() > 0
                                            || inner_counter.n_faults() > pre_wb_faults
                                    });
                                let (core_chains, log_weights, abstain_reason, mut wb_diag) =
                                    run_cascade_core(
                                        &guarded_wb,
                                        cfg,
                                        &wb_budget,
                                        Some(&inner_counter),
                                        clock,
                                        wb_diag,
                                    )
                                    .into_tuple();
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
                                        maybe_run_collapsed_integral_estimate(
                                            &wb_target,
                                            "woodbury",
                                            &wb_target.spec().elim_coords,
                                            |u_core| wb_target.conditional_full_moments(u_core),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            ie_rem_inner,
                                            evals_per_core.saturating_add(lift_cost),
                                            &mut wb_diag,
                                        )
                                        .0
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
                                        wb_diag.notes.push(format_integral_estimate_note(
                                            Some(&format!("Woodbury orig-coord {d}D")),
                                            summary,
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
                                    return CascadeOutput {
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

        // Pass 2c candidate: exact uncollapsed-GP marginal collapse (`z_gp ~ std_normal`,
        // `f = alpha * (chol(R) * z_gp)`, `y | f ~ Normal(mu + f, sigma)`), certified against
        // `inner` via 4 joint-identity & gradient probes before sampling.
        if cfg.enable_whitebox_schur
            && let Some(gp_spec) = mg.uncollapsed_gp.as_ref()
        {
            if !collapsed_cert_valid(&peeled_for_schur, mg, gp_spec.requires_affine_peel) {
                diag.notes.push(
                    "Layer-2 Uncollapsed-GP certificate invalidated: requires_affine_peel but affine peel is disabled/unavailable"
                        .to_owned(),
                );
            } else {
                let counted_peeled = Counted::new(&peeled_for_schur, &inner_counter);
                if let Some(mut gp_target) =
                    GpCollapsedTarget::from_model_spec(&counted_peeled, d, gp_spec)
                {
                    let probe_cost = GP_CERTIFY_PROBE_EVALS;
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
                            "Layer-2 Uncollapsed-GP skipped before setup probes: insufficient evaluation budget"
                                .to_owned(),
                        );
                    } else {
                        let pre_probe_faults = inner_counter.n_faults();
                        let (verified, _probe_evals) = gp_target.certify_against_inner();
                        let probe_faulted = inner_counter.n_faults() > pre_probe_faults;
                        if !verified || probe_faulted {
                            diag.notes.push(
                                "Layer-2 Uncollapsed-GP skipped: joint-identity certification probe failed; falling back"
                                    .to_owned(),
                            );
                        } else {
                            let probe_evals_used = inner_counter.total();
                            let gp_cap = collapsed_core_cap(cfg, probe_evals_used, lift_reserve, 1);
                            if gp_cap >= 1 {
                                let gp_budget = EvalBudget::new(gp_cap);
                                let mut gp_diag = diag.clone();
                                gp_diag.whitebox_active = true;
                                gp_diag.whitebox_affine_peeled = peeled_for_schur.has_affine_peel();
                                gp_diag.whitebox_schur_eliminated = gp_spec.n_obs;
                                gp_diag.whitebox_schur_hvp_colors = 0;
                                gp_diag.notes.push(format!(
                                    "Layer-2 Uncollapsed-GP collapse active: n_obs={} core={} peeled={}",
                                    gp_spec.n_obs,
                                    gp_spec.core_coords.len(),
                                    peeled_for_schur.has_affine_peel()
                                ));

                                let guarded_gp =
                                    FailClosedTarget::new(&gp_target, &gp_budget, || {
                                        gp_target.recovery_failures() > 0
                                    });
                                let (core_chains, log_weights, abstain_reason, mut gp_diag) =
                                    run_cascade_core(
                                        &guarded_gp,
                                        cfg,
                                        &gp_budget,
                                        None,
                                        clock,
                                        gp_diag,
                                    )
                                    .into_tuple();
                                let marginal_evals = gp_budget.used();
                                if gp_target.recovery_failures() > 0 {
                                    diag.notes.push(format!(
                                        "Layer-2 Uncollapsed-GP aborted after {} recovery failure(s); falling back",
                                        gp_target.recovery_failures()
                                    ));
                                } else {
                                    let mut chains = Vec::new();
                                    let mut effective_abstain_reason = abstain_reason;
                                    let mut lift_evals_used = 0_u64;
                                    if effective_abstain_reason.is_none() {
                                        let max_lift_evals = if cfg.max_evals == 0 {
                                            u64::MAX
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(probe_evals_used)
                                                .saturating_sub(marginal_evals)
                                        };
                                        match lift_collapsed_chains(
                                            "Uncollapsed-GP",
                                            |u_core, rng| gp_target.lift_draw(u_core, rng),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            max_lift_evals,
                                            lift_cost,
                                        ) {
                                            Ok(lifted) => {
                                                lift_evals_used = lifted
                                                    .iter()
                                                    .map(|ch| ch.len() as u64)
                                                    .sum::<u64>()
                                                    .saturating_mul(lift_cost);
                                                chains = lifted;
                                            }
                                            Err(msg) => {
                                                gp_diag.notes.push(msg.clone());
                                                effective_abstain_reason = Some(msg);
                                            }
                                        }
                                    }
                                    let abstained = effective_abstain_reason.is_some()
                                        || chains.is_empty()
                                        || chains.iter().any(|ch| ch.len() < 2);
                                    let mut ie_evals_used = 0_u64;
                                    let integral_estimate = if abstained {
                                        None
                                    } else {
                                        let ie_rem = if cfg.max_evals == 0 {
                                            DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                                        } else {
                                            (cfg.max_evals as u64)
                                                .saturating_sub(probe_evals_used)
                                                .saturating_sub(marginal_evals)
                                                .saturating_sub(lift_evals_used)
                                        };
                                        let (ie, used) = maybe_run_collapsed_integral_estimate(
                                            &gp_target,
                                            "uncollapsed-GP",
                                            &gp_target.spec().elim_coords,
                                            |u_core| gp_target.conditional_full_moments(u_core),
                                            &peeled_for_schur,
                                            &core_chains,
                                            cfg,
                                            ie_rem,
                                            1,
                                            &mut gp_diag,
                                        );
                                        ie_evals_used = used;
                                        ie
                                    };
                                    if let Some(ref summary) = integral_estimate {
                                        gp_diag.notes.push(format_integral_estimate_note(
                                            Some(&format!("Uncollapsed-GP orig-coord {d}D")),
                                            summary,
                                        ));
                                    }
                                    let true_total_evals = probe_evals_used
                                        .saturating_add(marginal_evals)
                                        .saturating_add(lift_evals_used)
                                        .saturating_add(ie_evals_used);
                                    gp_diag.warmup_evals = gp_diag
                                        .warmup_evals
                                        .saturating_add(probe_evals_used)
                                        .min(true_total_evals);
                                    gp_diag.total_evals = true_total_evals;
                                    gp_diag.sampling_evals =
                                        true_total_evals.saturating_sub(gp_diag.warmup_evals);
                                    gp_diag.total_seconds = clock.elapsed();
                                    gp_diag.sampling_seconds =
                                        (gp_diag.total_seconds - gp_diag.warmup_seconds).max(0.0);
                                    gp_diag.n_chains = chains.len();
                                    gp_diag.draws_per_chain = chains.first().map_or(0, Vec::len);
                                    return CascadeOutput {
                                        chains,
                                        log_weights: if abstained { None } else { log_weights },
                                        integral_estimate,
                                        abstained,
                                        abstain_reason: effective_abstain_reason,
                                        diagnostics: gp_diag,
                                    };
                                }
                            } else {
                                diag.notes.push(
                                    "Layer-2 Uncollapsed-GP skipped: insufficient remaining budget after probe & lift reserve"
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

        // Pass 2d candidate: Layer-2 `ESS + ASIS` (`C3-A3`) for compiler-verified
        // uncollapsed latent-Gaussian GP / GMRF blocks (standard adaptive ESS + centered/
        // non-centered ASIS + warmup-only Vihola RAM on `φ`, gated strictly in warmup by
        // `mean_f_lik_evals <= 7.5` per `NumenomicsPPL.V010EllipticalAsis` &
        // `V010OmelyanSymplectic`; fails closed cleanly to standard Cascade routing).
        if cfg.enable_ess_asis
            && cfg.force_kernel.is_none_or(|k| k == CascadeKernel::EssAsis)
            && mg.ess_asis_gp().is_some()
        {
            match whitebox::select_ess_asis_gp(mg, peeled_for_schur.has_affine_peel(), false) {
                Ok(ea_spec) => {
                    let probe_cost = ESS_ASIS_CERT_PROBE_EVALS;
                    let n_chains = cfg.n_chains.max(1);
                    let n_warmup = cfg.warmup_steps.unwrap_or(600).max(100);
                    let ea_defaults = EssAsisConfig::default();
                    let dep_lik_phi = ea_spec.likelihood().depends_on_phi();
                    let audit_reserve = (n_chains as u64)
                        .saturating_mul(ess_asis_max_audit_evals_per_chain(d, n) as u64);
                    // Realistic expected cost per sweep per chain:
                    // ~4 ESS contractions per `f | φ` step + centered `φ | f` MH
                    // (1 Cholesky + optional likelihood) + non-centered `φ | ε` MH
                    // (1 Cholesky + 1 likelihood).
                    const EXPECTED_ESS_CONTRACTIONS_PER_STEP: u64 = 4;
                    let phi_c_cost_per_step = 1_u64 + u64::from(dep_lik_phi);
                    let phi_nc_cost_per_step = 2_u64;
                    let expected_evals_per_sweep = (ea_defaults.n_sub_sweeps.max(1) as u64)
                        .saturating_mul(
                            (ea_defaults.n_f_steps.max(1) as u64)
                                .saturating_mul(EXPECTED_ESS_CONTRACTIONS_PER_STEP)
                                .saturating_add(
                                    (ea_defaults.n_phi_centered_steps as u64)
                                        .saturating_mul(phi_c_cost_per_step),
                                )
                                .saturating_add(
                                    (ea_defaults.n_phi_noncentered_steps as u64)
                                        .saturating_mul(phi_nc_cost_per_step),
                                ),
                        );
                    let expected_ess_evals = (n_chains as u64).saturating_mul(
                        2_u64.saturating_add(
                            ((n_warmup.saturating_add(n)) as u64)
                                .saturating_mul(expected_evals_per_sweep),
                        ),
                    );
                    let min_required = probe_cost
                        .saturating_add(audit_reserve)
                        .saturating_add(expected_ess_evals);
                    let can_afford = cfg.max_evals == 0 || budget.remaining() >= min_required;
                    if !can_afford {
                        diag.notes.push(format!(
                            "Layer-2 ESS+ASIS skipped before certification: insufficient evaluation budget (remaining={}, expected_required={min_required})",
                            budget.remaining(),
                        ));
                    } else {
                        let ea_counter = EvalCounter::new();
                        let counted_peeled = Counted::new(&peeled_for_schur, &ea_counter);
                        if let Some(ea_model) =
                            EssAsisSpecModel::from_model_spec(&counted_peeled, d, ea_spec)
                        {
                            let (verified, probe_evals, cert_anchor) =
                                ea_model.certify_against_inner_with_anchor();
                            let cert_spent = ea_counter.total().max(probe_evals);
                            if cert_spent > 0 {
                                budget.add(cert_spent);
                            }
                            if let Some(anchor) =
                                cert_anchor.filter(|_| verified && ea_counter.n_faults() == 0)
                            {
                                let rem_for_ess = (cfg.max_evals > 0)
                                    .then(|| budget.remaining().saturating_sub(audit_reserve));
                                let ea_cfg = EssAsisConfig {
                                    n_chains,
                                    n_warmup,
                                    n_draws: n,
                                    seed: cfg.seed,
                                    parallel_chains: cfg.parallel_chains,
                                    max_evals: rem_for_ess,
                                    deadline: clock.deadline(cfg.max_seconds),
                                    ..ea_defaults
                                };
                                let prior_evals = budget.used();
                                let t_warm_start = clock.elapsed();
                                match run_ess_asis(&ea_model, &ea_cfg) {
                                    EssAsisRunOutcome::Sampled(ea_out) => {
                                        budget.add(ea_out.n_forward_evals);
                                        // Post-sampling oracle audit on released draws (including
                                        // extreme `||f||_inf` tail draws) before releasing chains.
                                        let pre_audit_counter = ea_counter.total();
                                        let pre_audit_faults = ea_counter.n_faults();
                                        let (audit_ok, audit_evals) = ea_model
                                            .audit_chains_against_inner(&ea_out.chains, anchor);
                                        let audit_spent = ea_counter
                                            .total()
                                            .saturating_sub(pre_audit_counter)
                                            .max(audit_evals);
                                        if audit_spent > 0 {
                                            budget.add(audit_spent);
                                        }
                                        if !audit_ok || ea_counter.n_faults() > pre_audit_faults {
                                            let mut ea_diag = diag.clone();
                                            ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                            ea_diag.whitebox_active = true;
                                            ea_diag.whitebox_affine_peeled =
                                                peeled_for_schur.has_affine_peel();
                                            ea_diag.ess_asis_active = true;
                                            ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(ea_out.warmup_probe.warmup_mean_f_lik_evals);
                                            ea_diag.warmup_draws_per_chain =
                                                ea_out.warmup_draws_per_chain;
                                            let warm_evals = prior_evals
                                                .saturating_add(ea_out.warmup_cholesky_evals)
                                                .saturating_add(ea_out.warmup_lik_evals);
                                            let total_evals = budget.used();
                                            ea_diag.warmup_evals = warm_evals;
                                            ea_diag.kernel_warmup_evals = ea_out
                                                .warmup_cholesky_evals
                                                .saturating_add(ea_out.warmup_lik_evals);
                                            ea_diag.sampling_evals =
                                                total_evals.saturating_sub(warm_evals);
                                            ea_diag.total_evals = total_evals;
                                            ea_diag.total_seconds = clock.elapsed();
                                            ea_diag.notes.push(
                                                "Layer-2 ESS+ASIS post-sampling oracle audit failed: sampled chains contradicted target density; discarding draws and abstaining"
                                                    .to_owned(),
                                            );
                                            return CascadeOutput {
                                                chains: Vec::new(),
                                                log_weights: None,
                                                integral_estimate: None,
                                                abstained: true,
                                                abstain_reason: Some(
                                                    "Layer-2 ESS+ASIS post-sampling oracle audit failed"
                                                        .to_owned(),
                                                ),
                                                diagnostics: ea_diag,
                                            };
                                        }

                                        let chains =
                                            peeled_for_schur.push_forward_chains(ea_out.chains);
                                        let mut ea_diag = diag.clone();
                                        ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                        ea_diag.whitebox_active = true;
                                        ea_diag.whitebox_affine_peeled =
                                            peeled_for_schur.has_affine_peel();
                                        ea_diag.ess_asis_active = true;
                                        ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                            Some(ea_out.warmup_probe.warmup_mean_f_lik_evals);
                                        ea_diag.warmup_draws_per_chain =
                                            ea_out.warmup_draws_per_chain;
                                        ea_diag.n_divergent = 0;
                                        ea_diag.n_max_treedepth = 0;
                                        ea_diag.log_z_lb = None;
                                        ea_diag.log_z_ub = None;
                                        let warm_evals = prior_evals
                                            .saturating_add(ea_out.warmup_cholesky_evals)
                                            .saturating_add(ea_out.warmup_lik_evals);
                                        let total_evals = budget.used();
                                        ea_diag.warmup_evals = warm_evals;
                                        ea_diag.kernel_warmup_evals = ea_out
                                            .warmup_cholesky_evals
                                            .saturating_add(ea_out.warmup_lik_evals);
                                        ea_diag.sampling_evals =
                                            total_evals.saturating_sub(warm_evals);
                                        ea_diag.total_evals = total_evals;
                                        let elapsed = clock.elapsed();
                                        let total_steps =
                                            (ea_out.warmup_draws_per_chain + n).max(1) as f64;
                                        let warm_share =
                                            (ea_out.warmup_draws_per_chain as f64) / total_steps;
                                        ea_diag.warmup_seconds =
                                            t_warm_start + (elapsed - t_warm_start) * warm_share;
                                        ea_diag.kernel_warmup_seconds =
                                            (elapsed - t_warm_start) * warm_share;
                                        ea_diag.total_seconds = elapsed;
                                        ea_diag.sampling_seconds =
                                            (elapsed - ea_diag.warmup_seconds).max(0.0);
                                        ea_diag.n_chains = chains.len();
                                        ea_diag.draws_per_chain =
                                            chains.first().map_or(0, Vec::len);
                                        ea_diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS (C3-A3) active: dim_phi={} dim_f={} warmup_mean_f_lik_evals={:.3} (<= {:.1}) prod_mean_f_lik_evals={:.3} acc_c={:.2} acc_nc={:.2} decided_in_warmup={}",
                                            ea_spec.phi_coords().len(),
                                            ea_spec.n_latent(),
                                            ea_out.warmup_probe.warmup_mean_f_lik_evals,
                                            ea_out.warmup_probe.threshold,
                                            ea_out.prod_mean_f_lik_evals,
                                            ea_out.phi_c_accept_rate,
                                            ea_out.phi_nc_accept_rate,
                                            ea_out.warmup_probe.decided_in_warmup,
                                        ));
                                        // Never claim direct closed-form exact `log_z` from
                                        // `EssAsis`; delegate honestly when `IntegralEstimate` is
                                        // requested (which verifies `ExactNorm` on `target`).
                                        let ie_rem = if cfg.max_evals == 0 {
                                            DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                                        } else {
                                            budget.remaining()
                                        };
                                        let integral_estimate = maybe_run_integral_estimate(
                                            target,
                                            &chains,
                                            cfg,
                                            ie_rem,
                                            &mut ea_diag,
                                        );
                                        ea_diag.total_seconds = clock.elapsed();
                                        return CascadeOutput {
                                            chains,
                                            log_weights: None,
                                            integral_estimate,
                                            abstained: false,
                                            abstain_reason: None,
                                            diagnostics: ea_diag,
                                        };
                                    }
                                    EssAsisRunOutcome::DeclinedInWarmup {
                                        reason,
                                        warmup_probe,
                                        warmup_evals,
                                        warmup_draws_per_chain,
                                    } => {
                                        if warmup_probe.warmup_mean_f_lik_evals.is_finite() {
                                            diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(warmup_probe.warmup_mean_f_lik_evals);
                                        }
                                        if warmup_evals > 0 {
                                            budget.add(warmup_evals);
                                        }
                                        let budget_or_deadline_gone = reason
                                            == EssAsisDeclineReason::BudgetOrDeadlineExhausted
                                            && ((cfg.max_evals > 0 && budget.remaining() == 0)
                                                || clock
                                                    .deadline(cfg.max_seconds)
                                                    .is_some_and(|dl| dl.passed()));
                                        if budget_or_deadline_gone {
                                            diag.kernel = Some(CascadeKernel::EssAsis);
                                            diag.warmup_draws_per_chain = warmup_draws_per_chain;
                                            diag.warmup_evals = budget.used();
                                            diag.kernel_warmup_evals = warmup_evals;
                                            diag.total_evals = budget.used();
                                            diag.total_seconds = clock.elapsed();
                                            diag.notes.push(format!(
                                                "Layer-2 ESS+ASIS aborted in warmup (decided_in_warmup={}): {reason}",
                                                warmup_probe.decided_in_warmup
                                            ));
                                            return CascadeOutput {
                                                chains: Vec::new(),
                                                log_weights: None,
                                                integral_estimate: None,
                                                abstained: true,
                                                abstain_reason: Some(format!(
                                                    "Layer-2 ESS+ASIS warmup aborted: {reason}"
                                                )),
                                                diagnostics: diag,
                                            };
                                        }
                                        diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS declined in warmup (decided_in_warmup={}, falling back to standard Cascade routing): {reason}",
                                            warmup_probe.decided_in_warmup
                                        ));
                                    }
                                    EssAsisRunOutcome::ProductionFailed {
                                        reason,
                                        warmup_probe,
                                        warmup_evals,
                                        prod_evals,
                                        warmup_draws_per_chain,
                                    } => {
                                        // Warmup passed and froze the `EssAsis` route; NEVER
                                        // silently discard production chains and re-route to
                                        // another kernel (would introduce trajectory-conditioned
                                        // selection bias). Abstain explicitly with full accounting.
                                        let total_ea_evals =
                                            warmup_evals.saturating_add(prod_evals);
                                        if total_ea_evals > 0 {
                                            budget.add(total_ea_evals);
                                        }
                                        let mut ea_diag = diag.clone();
                                        ea_diag.kernel = Some(CascadeKernel::EssAsis);
                                        ea_diag.whitebox_active = true;
                                        ea_diag.whitebox_affine_peeled =
                                            peeled_for_schur.has_affine_peel();
                                        ea_diag.ess_asis_active = true;
                                        if warmup_probe.warmup_mean_f_lik_evals.is_finite() {
                                            ea_diag.ess_asis_warmup_mean_f_lik_evals =
                                                Some(warmup_probe.warmup_mean_f_lik_evals);
                                        }
                                        ea_diag.warmup_draws_per_chain = warmup_draws_per_chain;
                                        ea_diag.warmup_evals =
                                            prior_evals.saturating_add(warmup_evals);
                                        ea_diag.kernel_warmup_evals = warmup_evals;
                                        ea_diag.sampling_evals = prod_evals;
                                        ea_diag.total_evals = budget.used();
                                        ea_diag.total_seconds = clock.elapsed();
                                        ea_diag.notes.push(format!(
                                            "Layer-2 ESS+ASIS aborted in production (route frozen in warmup, refusing to re-route): {reason}"
                                        ));
                                        return CascadeOutput {
                                            chains: Vec::new(),
                                            log_weights: None,
                                            integral_estimate: None,
                                            abstained: true,
                                            abstain_reason: Some(format!(
                                                "Layer-2 ESS+ASIS production failure: {reason}"
                                            )),
                                            diagnostics: ea_diag,
                                        };
                                    }
                                }
                            } else {
                                diag.notes.push(format!(
                                    "Layer-2 ESS+ASIS declined: {} (falling back to standard Cascade routing)",
                                    EssAsisDeclineReason::CertificationProbeFailed
                                ));
                            }
                        }
                    }
                }
                Err(reason) => {
                    diag.notes
                        .push(format!("Layer-2 ESS+ASIS structurally excluded: {reason}"));
                }
            }
        }

        // Stage-0 / Layer-2 Tridiagonal Sparse-Gaussian Transport (`transport.sparse_gaussian`)
        // for stationary AR(1) stochastic-volatility latents (`map_backSolve_joint` +
        // `svPrecision_posDef`).
        if cfg.enable_sv_transport
            && sv_transport_env_enabled()
            && !peel_already_applied
            && let Some(sv_spec) = mg.sv_tridiag_transport.as_ref()
            && !sv_spec.requires_affine_peel
            && let Some(sv_pulled) = SvTridiagPulledTarget::try_new(target, sv_spec.clone())
        {
            diag.whitebox_active = true;
            diag.whitebox_sv_transport_active = true;
            diag.notes.push(format!(
                "Layer-2 {} active: ppl={} T={} param={:?} cert={}",
                sv_pulled.certificate().rule_id,
                mg.source_ppl,
                sv_pulled.n_steps(),
                sv_spec.parameterization,
                sv_pulled.certificate().theorem,
            ));
            let core = run_cascade_core(&sv_pulled, cfg, &budget, None, clock, diag);
            let mut diag = core.diagnostics;
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = maybe_run_mapped_with_frozen_transport(
                &sv_pulled,
                |u| sv_pulled.push_forward_draw(u),
                &core.chains,
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
                cfg,
                ie_rem,
                &mut diag,
            );
            let chains = sv_pulled.push_forward_chains(core.chains);
            let abstained = core.abstain_reason.is_some() || chains.is_empty();
            return CascadeOutput {
                chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }

        // Stage-0 / Layer-2 Lean-Backed `guarded` Semi-BYM2 Spatial Transport
        // (`transport.guarded_bym2`: `GuardedRoot`, `GuardedTransport`, `PriorWarps`),
        // cleanly gated by pilot `sd(log sigma) <= 0.25`.
        if cfg.enable_bym2_transport
            && bym2_transport_env_enabled()
            && !peel_already_applied
            && let Some(bym2_spec) = mg.bym2_guarded_transport.as_ref()
            && !bym2_spec.requires_affine_peel
            && (cfg.max_evals == 0 || budget.remaining() > 100)
        {
            match Bym2GuardedPulledTarget::try_calibrate_and_new(
                target,
                bym2_spec.clone(),
                MAX_PILOT_LOG_SIGMA_SD,
            ) {
                Bym2CalibrationOutcome::Active {
                    target: bym2_pulled,
                    pilot_evals,
                } => {
                    if pilot_evals > 0 {
                        budget.add(pilot_evals);
                    }
                    diag.whitebox_active = true;
                    diag.whitebox_bym2_transport_active = true;
                    diag.whitebox_bym2_pilot_log_sigma_sd = bym2_pulled.pilot_log_sigma_sd();
                    diag.notes.push(format!(
                        "Layer-2 {} active: ppl={} N={} beta_warp={} pilot_sd={:?} pilot_evals={} theorem={}",
                        bym2_pulled.rule_id(),
                        mg.source_ppl,
                        bym2_pulled.n_nodes(),
                        bym2_pulled.beta_warp_active(),
                        bym2_pulled.pilot_log_sigma_sd(),
                        pilot_evals,
                        bym2_pulled.theorem(),
                    ));
                    let core =
                        run_cascade_core(bym2_pulled.as_ref(), cfg, &budget, None, clock, diag);
                    let mut diag = core.diagnostics;
                    let ie_rem = if cfg.max_evals == 0 {
                        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
                    } else {
                        budget.remaining()
                    };
                    let integral_estimate = maybe_run_mapped_with_frozen_transport(
                        bym2_pulled.as_ref(),
                        |u| bym2_pulled.push_forward_draw(u),
                        &core.chains,
                        core.frozen_transport.as_ref(),
                        core.frozen_z_chains.as_ref(),
                        cfg,
                        ie_rem,
                        &mut diag,
                    );
                    let chains = bym2_pulled.push_forward_chains(core.chains);
                    let abstained = core.abstain_reason.is_some() || chains.is_empty();
                    return CascadeOutput {
                        chains,
                        log_weights: core.log_weights,
                        integral_estimate,
                        abstained,
                        abstain_reason: core.abstain_reason,
                        diagnostics: diag,
                    };
                }
                Bym2CalibrationOutcome::Declined {
                    pilot_evals,
                    reason,
                    pilot_log_sigma_sd,
                } => {
                    if pilot_evals > 0 {
                        budget.add(pilot_evals);
                    }
                    diag.whitebox_bym2_pilot_log_sigma_sd = pilot_log_sigma_sd;
                    diag.notes.push(format!(
                        "Layer-2 transport.guarded_bym2 declined (fallback to baseline, pilot_evals={pilot_evals}): {reason}"
                    ));
                }
            }
        }

        // Pass 0 (Affine Peel) + Pass 1 (Structural Hierarchical Non-Centering / Funnel Bijection).
        let mut pulled = StructuralPulledTarget::from_model_graph_with_peeled_inner(
            target,
            mg,
            cfg.enable_whitebox_peel,
            cfg.enable_whitebox_funnel,
            peel_already_applied,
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
            let recenter: Option<Stage1RecenterFn<StructuralPulledTarget<'_, T>>> =
                if cfg.enable_group_whitening && pulled.n_funnel_edges() > 0 {
                    Some(group_whitening::whiten_groups)
                } else {
                    None
                };
            let core = run_cascade_core_mut(
                &mut pulled,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                recenter,
                diag,
            );
            let mut diag = core.diagnostics;
            diag.whitebox_group_whitened = pulled.n_whitened_children();
            if diag.whitebox_group_whitened > 0 {
                diag.notes.push(format!(
                    "Layer-2 white-box group whitening active: {}/{} children partially centered",
                    diag.whitebox_group_whitened,
                    pulled.n_funnel_edges()
                ));
            }
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = maybe_run_mapped_with_frozen_transport(
                &pulled,
                |v| pulled.push_forward_draw(v),
                &core.chains,
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
                cfg,
                ie_rem,
                &mut diag,
            );
            let chains = pulled.push_forward_chains(core.chains);
            let abstained = core.abstain_reason.is_some() || chains.is_empty();
            return CascadeOutput {
                chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }
        debug_assert!(
            !peel_already_applied,
            "peeled compiled target must always be wrapped by StructuralPulledTarget"
        );
        if uniform_plates.is_some() {
            let mut wrapped = RefTarget(target);
            let core = run_cascade_core_mut(
                &mut wrapped,
                cfg,
                &budget,
                None,
                clock,
                uniform_plates.as_deref(),
                None,
                diag,
            );
            let mut diag = core.diagnostics;
            let ie_rem = if cfg.max_evals == 0 {
                DEFAULT_INTEGRAL_ESTIMATE_BUDGET
            } else {
                budget.remaining()
            };
            let integral_estimate = if let (Some(tf), Some(z_chains)) = (
                core.frozen_transport.as_ref(),
                core.frozen_z_chains.as_ref(),
            ) {
                maybe_run_frozen_transport_integral_estimate(
                    target, tf, z_chains, cfg, ie_rem, &mut diag,
                )
            } else {
                maybe_run_integral_estimate(target, &core.chains, cfg, ie_rem, &mut diag)
            };
            let abstained = core.abstain_reason.is_some() || core.chains.is_empty();
            return CascadeOutput {
                chains: core.chains,
                log_weights: core.log_weights,
                integral_estimate,
                abstained,
                abstain_reason: core.abstain_reason,
                diagnostics: diag,
            };
        }
    }

    // Layer-1 Black-Box fallback (no ModelGraph or no certified white-box passes).
    // When Adaptive-WALNUTS fitted and froze a warmup transport, evaluate `BridgeLogZ` in those
    // frozen `z`-coordinates via `FrozenPullbackTarget` (preserving exact `log Z` via mandatory
    // `+ log|det J_T(z)|` while dramatically cutting bridge variance on warped geometries).
    let core = run_cascade_core(target, cfg, &budget, None, clock, diag);
    let mut diag = core.diagnostics;
    let ie_rem = if cfg.max_evals == 0 {
        DEFAULT_INTEGRAL_ESTIMATE_BUDGET
    } else {
        budget.remaining()
    };
    let integral_estimate = if let (Some(tf), Some(z_chains)) = (
        core.frozen_transport.as_ref(),
        core.frozen_z_chains.as_ref(),
    ) {
        maybe_run_frozen_transport_integral_estimate(target, tf, z_chains, cfg, ie_rem, &mut diag)
    } else {
        maybe_run_integral_estimate(target, &core.chains, cfg, ie_rem, &mut diag)
    };
    let abstained = core.abstain_reason.is_some() || core.chains.is_empty();
    CascadeOutput {
        chains: core.chains,
        log_weights: core.log_weights,
        integral_estimate,
        abstained,
        abstain_reason: core.abstain_reason,
        diagnostics: diag,
    }
}
