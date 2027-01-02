//! Stage-0 exact `GaussianMarginal` collapse, 1D collapsed-core squeeze rejection, and
//! deterministic conditional back-sampling.

use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd;
use numenomics_ir::ModelGraph;
use numenomics_ir::graph::{FactorGraph, FactorKind, SlotSource};
use numenomics_ir::planner::{self, CompiledModelPlan, PlannerConfig, Restorer};

use super::compiled_target::CompiledTarget;
use super::config::{CascadeConfig, CascadeKernel, OutputContract};
use super::diagnostics::{CascadeDiagnostics, CascadeOutput};
use super::dispatch::run_cascade_core;
use super::integral_estimate::{IntegralEstimateSummary, LogZReliability};
use super::squeeze_rejection::{
    self, CertifiedLogZEnclosure, DEFAULT_SQUEEZE_BINS, SqueezeError, SqueezeTelemetry,
};
use crate::cascade::plan::{EvalBudget, Stopwatch};
use crate::par::par_map;
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Opt-out kill switch for Stage-0 exact `GaussianMarginal` collapse in Cascade
/// (`NUMENOMICS_CASCADE_STAGE0_COLLAPSE=0` or legacy `NUMENOMICS_V06_STAGE0_COLLAPSE=0` disables it).
fn stage0_gaussian_collapse_enabled() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        for var in [
            "NUMENOMICS_CASCADE_STAGE0_COLLAPSE",
            "NUMENOMICS_V06_STAGE0_COLLAPSE",
        ] {
            if let Ok(v) = std::env::var(var) {
                let trimmed = v.trim();
                if trimmed == "0"
                    || trimmed.eq_ignore_ascii_case("false")
                    || trimmed.eq_ignore_ascii_case("off")
                {
                    return false;
                }
            }
        }
    }
    true
}

thread_local! {
    static STAGE0_DENSITY_SCRATCH: std::cell::RefCell<numenomics_ir::DensityScratch> =
        std::cell::RefCell::new(numenomics_ir::DensityScratch::default());
}

#[inline]
fn with_stage0_density_scratch<R>(f: impl FnOnce(&mut numenomics_ir::DensityScratch) -> R) -> R {
    STAGE0_DENSITY_SCRATCH.with(|cell| {
        if let Ok(mut sc) = cell.try_borrow_mut() {
            return f(&mut sc);
        }
        let mut fallback = numenomics_ir::DensityScratch::default();
        f(&mut fallback)
    })
}

/// Zero-overhead [`Target`] adapter over the reduced marginal [`FactorGraph`] produced by
/// Stage-0 exact `GaussianMarginal` elimination.
pub(super) struct Stage0ReducedTarget<'a> {
    graph: &'a FactorGraph,
    pub(super) compiled_non_gm: Option<(numenomics_ir::CompiledDensity, Vec<usize>)>,
}

impl<'a> Stage0ReducedTarget<'a> {
    pub(super) fn new(graph: &'a FactorGraph) -> Self {
        let gm_indices: Vec<usize> = graph
            .factors()
            .iter()
            .enumerate()
            .filter_map(|(fi, f)| matches!(f.kind, FactorKind::GaussianMarginal(_)).then_some(fi))
            .collect();
        let compiled_non_gm = numenomics_ir::CompiledDensity::compile_non_gaussian_marginals(graph)
            .ok()
            .map(|cd| (cd, gm_indices));
        Self {
            graph,
            compiled_non_gm,
        }
    }
}

impl Target for Stage0ReducedTarget<'_> {
    #[inline]
    fn dim(&self) -> usize {
        self.graph.dim()
    }

    #[inline]
    fn log_density(&self, x: &[f64]) -> f64 {
        if let Some((cd, gm_indices)) = &self.compiled_non_gm {
            let fast = with_stage0_density_scratch(|sc| {
                cd.eval_log_density_with_gaussian_marginals(self.graph, gm_indices, x, sc)
            });
            if let Some(lp) = fast {
                return lp;
            }
        }
        self.graph.eval_log_density(x).unwrap_or(f64::NEG_INFINITY)
    }

    #[inline]
    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some((cd, gm_indices)) = &self.compiled_non_gm {
            let fast = with_stage0_density_scratch(|sc| {
                cd.eval_log_density_grad_with_gaussian_marginals(
                    self.graph, gm_indices, x, grad, sc,
                )
            });
            if let Some(lp) = fast {
                return lp;
            }
        }
        match self.graph.eval_log_density_grad(x, grad) {
            Ok(lp) if lp.is_finite() => lp,
            _ => {
                grad.fill(0.0);
                f64::NEG_INFINITY
            }
        }
    }

    #[inline]
    fn normalization(&self) -> NormalizationProvenance {
        if self.graph.has_opaque() {
            NormalizationProvenance::Unknown
        } else {
            NormalizationProvenance::Exact
        }
    }

    fn param_names(&self) -> Vec<String> {
        self.graph.coord_names()
    }
}

struct Stage0SlotSource<'a> {
    slots: &'a [f64],
}

impl SlotSource<f64> for Stage0SlotSource<'_> {
    #[inline]
    fn slot(&self, s: usize) -> f64 {
        self.slots[s]
    }
    #[inline]
    fn disc(&self, _s: usize) -> i64 {
        0
    }
}

/// Exact conditional back-sampling through `plan` using the graph's immutable precompiled
/// `GaussianMarginal` fast samplers (`SpectralTwoGroup` `O(d^2)`, `BlockArrowhead`
/// `O(J b^3 + H^3)`, `HoistedMultiGroup`), preserving retained unconstrained coordinates
/// bit-for-bit directly (no `constrain -> unconstrain` round-trip).
pub(super) fn back_sample_stage0_draw(
    plan: &CompiledModelPlan,
    theta: &[f64],
    rng: &mut Substream,
) -> Option<Vec<f64>> {
    let mut th = theta.to_vec();
    for (k, pass) in plan.passes.iter().enumerate().rev() {
        let g_out = &plan.graphs[k + 1];
        let g_in = &plan.graphs[k];
        if g_out.n_discrete() != 0 || g_in.n_discrete() != 0 {
            let (full, _) = plan.back_sampler().sample(theta, &[], rng).ok()?;
            return Some(full);
        }
        let (slots_out, _) = g_out.constrain_generic::<f64>(&th, &[]).ok()?;
        let mut slots_in = vec![0.0; g_in.n_slots()];
        for &(o, i) in &pass.slot_map {
            slots_in[i] = slots_out[o];
        }
        let src = Stage0SlotSource { slots: &slots_out };
        for r in &pass.restorers {
            match r {
                Restorer::Gaussian { factor, in_slots } => {
                    let w = g_out.sample_gaussian_conditional(*factor, &src, rng).ok()?;
                    for (k2, &s) in in_slots.iter().enumerate() {
                        slots_in[s] = w[k2];
                    }
                }
                Restorer::Substitution { in_slot, expr } => {
                    slots_in[*in_slot] = expr.eval_f64(&|s| slots_out[s]);
                }
                Restorer::Discrete { .. } | Restorer::Ordinal { .. } => {
                    let (full, _) = plan.back_sampler().sample(theta, &[], rng).ok()?;
                    return Some(full);
                }
            }
        }
        th = planner::restore_pass_unconstrained(pass, g_out, g_in, &th, &slots_in).ok()?;
    }
    Some(th)
}

/// Verify the exact Bayes-rule Gaussian marginalization identity at reduced point `r`:
/// `log p_full(r, w_mean(r)) == log p_red(r) + log p_cond(w_mean(r) | r)`.
#[allow(clippy::cast_precision_loss)]
fn verify_stage0_bayes_identity(
    plan: &CompiledModelPlan,
    mg_graph: &FactorGraph,
    r: &[f64],
    lp_red: f64,
) -> bool {
    let mut th = r.to_vec();
    let mut cond_log_p = 0.0_f64;
    for (k, pass) in plan.passes.iter().enumerate().rev() {
        let g_out = &plan.graphs[k + 1];
        let g_in = &plan.graphs[k];
        let Ok((slots_out, _)) = g_out.constrain_generic::<f64>(&th, &[]) else {
            return false;
        };
        let mut slots_in = vec![0.0; g_in.n_slots()];
        for &(o, i) in &pass.slot_map {
            slots_in[i] = slots_out[o];
        }
        let src = Stage0SlotSource { slots: &slots_out };
        for restorer in &pass.restorers {
            match restorer {
                Restorer::Gaussian { factor, in_slots } => {
                    let FactorKind::GaussianMarginal(spec) = &g_out.factors()[*factor].kind else {
                        return false;
                    };
                    let Ok((mean, l)) = planner::gaussian::conditional(spec, &src) else {
                        return false;
                    };
                    let d_b = spec.dim;
                    let mut log_det_l = 0.0;
                    for i in 0..d_b {
                        let lii = l[i * d_b + i];
                        if !(lii > 0.0) || !lii.is_finite() {
                            return false;
                        }
                        log_det_l += lii.ln();
                    }
                    cond_log_p += log_det_l - (d_b as f64) * numenomics_core::special::HALF_LN_2PI;
                    for (k2, &s) in in_slots.iter().enumerate() {
                        slots_in[s] = mean[k2];
                    }
                }
                Restorer::Substitution { in_slot, expr } => {
                    slots_in[*in_slot] = expr.eval_f64(&|s| slots_out[s]);
                }
                Restorer::Discrete { .. } | Restorer::Ordinal { .. } => return false,
            }
        }
        let Ok(next_th) = planner::restore_pass_unconstrained(pass, g_out, g_in, &th, &slots_in)
        else {
            return false;
        };
        th = next_th;
    }
    let Ok(lp_full) = mg_graph.eval_log_density(&th) else {
        return false;
    };
    let expected_full = lp_red + cond_log_p;
    lp_full.is_finite()
        && expected_full.is_finite()
        && (lp_full - expected_full).abs() <= 1e-5 * (1.0 + lp_full.abs().max(expected_full.abs()))
}

/// Outcome of a Stage-0 exact `GaussianMarginal` collapse attempt, accounting for every
/// evaluation spent and any deadline expiration on all exit paths.
pub(super) enum Stage0Outcome {
    /// Stage-0 succeeded and returned full-space draws (`out.diagnostics.total_evals` already
    /// includes all Stage-0 setup probes and reduced-core evaluations).
    Completed(Box<CascadeOutput>),
    /// Stage-0 declined or aborted; caller MUST deduct `spent_evals` from the remaining budget
    /// (and abstain immediately if `deadline_expired` is true or the finite budget is exhausted).
    Declined {
        spent_evals: u64,
        notes: Vec<String>,
        deadline_expired: bool,
    },
}

/// Attempt Stage-0 exact `GaussianMarginal` collapse strictly after `CompiledTarget::certify`.
///
/// Enforces direct provenance (`mg.compiled_density_from_graph(peeled_compiled)`), multi-point
/// value + gradient parity with an absolute offset-subtracted error budget, Bayes-rule
/// reduced+conditional verification, strict `EvalBudget` accounting across setup probes and
/// reduced core, deadline enforcement before planning/core and during back-sampling, and
/// bit-exact preservation of retained unconstrained coordinates.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn try_run_stage0_gaussian_collapse(
    compiled: &CompiledTarget<'_>,
    mg: &ModelGraph,
    cfg: &CascadeConfig,
    clock: Stopwatch,
    peeled_compiled: bool,
) -> Stage0Outcome {
    let decline =
        |spent_evals: u64, note: String, deadline_expired: bool| Stage0Outcome::Declined {
            spent_evals,
            notes: vec![note],
            deadline_expired,
        };

    if !stage0_gaussian_collapse_enabled() {
        return decline(
            0,
            "Stage-0 declined: disabled by NUMENOMICS_CASCADE_STAGE0_COLLAPSE / NUMENOMICS_V06_STAGE0_COLLAPSE"
                .to_owned(),
            false,
        );
    }
    if !cfg.enable_whitebox_schur {
        return decline(
            0,
            "Stage-0 declined: enable_whitebox_schur is false".to_owned(),
            false,
        );
    }
    if let Some(kernel) = cfg.force_kernel
        && kernel != CascadeKernel::SqueezeRejection1D
    {
        return decline(
            0,
            format!("Stage-0 declined: force_kernel {kernel:?} is set"),
            false,
        );
    }
    let full_dim = mg.dim;
    if full_dim < 5 {
        return decline(0, format!("Stage-0 declined: dim={full_dim} < 5"), false);
    }
    if mg.graph.dim() != full_dim {
        return decline(
            0,
            format!(
                "Stage-0 declined: graph dim {} != model dim {full_dim}",
                mg.graph.dim()
            ),
            false,
        );
    }
    if mg.graph.has_opaque() {
        let mut n_opaque = 0usize;
        let mut first_opaque = "";
        for f in mg.graph.factors() {
            match &f.kind {
                FactorKind::OpaqueLeaf(spec) => {
                    if n_opaque == 0 {
                        first_opaque = &spec.name;
                    }
                    n_opaque += 1;
                }
                FactorKind::CompiledOpaque(spec) => {
                    if n_opaque == 0 {
                        first_opaque = &spec.name;
                    }
                    n_opaque += 1;
                }
                _ => {}
            }
        }
        return decline(
            0,
            format!(
                "Stage-0 declined: graph has {n_opaque} opaque factor(s) (lift_level={:?}, first={first_opaque:?})",
                mg.lift_level
            ),
            false,
        );
    }
    if mg.graph.factors().is_empty() {
        return decline(
            0,
            "Stage-0 declined: graph has no factors".to_owned(),
            false,
        );
    }
    if mg.graph.n_discrete() != 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: graph has {} discrete coordinate(s)",
                mg.graph.n_discrete()
            ),
            false,
        );
    }
    // Bind graph coordinates to the certified compiled target's coordinate frame.
    let peel_for_unmap = if mg.requires_affine_peel || mg.affine_peel.is_some() {
        if !peeled_compiled {
            return decline(
                0,
                "Stage-0 declined: model requires affine peel but compiled density is unpeeled"
                    .to_owned(),
                false,
            );
        }
        mg.affine_peel.as_ref()
    } else {
        None
    };

    // Provenance gate: Stage-0 collapses `mg.graph`, while the release audit verifies `compiled`
    // against the oracle. Decline unless `compiled` was compiled directly from `mg.graph`
    // (never collapse a structural graph that may diverge from a separately supplied source density).
    if !mg.compiled_density_from_graph(peeled_compiled) {
        return decline(
            0,
            "Stage-0 declined: compiled density was not built directly from ModelGraph::graph"
                .to_owned(),
            false,
        );
    }

    let deadline = clock.deadline(cfg.max_seconds);
    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            0,
            "Stage-0 skipped: wall-clock deadline expired before planning".to_owned(),
            true,
        );
    }

    // Compile Stage-0 Gaussian pass only. Keep `hoist_sufficient_statistics: false` so
    // `hoist_pass` does not split repeated-cell Normal factors into hundreds of leftover `#ss`
    // Expression factors; `gaussian.rs`'s pre-hoisted fast paths already hoist all `Normal`
    // and `LinearGaussian` sufficient statistics directly into O(1) per-group constants.
    let pcfg = PlannerConfig {
        apply_wall_charts: false,
        hoist_sufficient_statistics: false,
        contract_discrete: false,
        integrate_cutpoints: false,
        eliminate_gaussian: true,
        ..PlannerConfig::default()
    };
    let plan = match planner::compile(&mg.graph, &pcfg) {
        Ok(plan) => plan,
        Err(err) => {
            return decline(
                0,
                format!("Stage-0 declined: planner::compile failed: {err}"),
                false,
            );
        }
    };
    let red = plan.reduced();
    let red_dim = red.dim();
    let elim_dim = full_dim.saturating_sub(red_dim);
    if red_dim == 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: reduced dim is 0 (dim={full_dim}->0, elim={elim_dim}; fully Gaussian)"
            ),
            false,
        );
    }
    if elim_dim < 4 {
        return decline(
            0,
            format!("Stage-0 declined: eliminated dim {elim_dim} < 4 (dim={full_dim}->{red_dim})"),
            false,
        );
    }
    if red.n_discrete() != 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: reduced graph has {} discrete coordinate(s) (dim={full_dim}->{red_dim})",
                red.n_discrete()
            ),
            false,
        );
    }

    // Require at least one GaussianMarginal block. Confirm every eliminated GaussianMarginal
    // uses a pre-hoisted fast path BEFORE falling back to iterative Stage-0 WALNUTS (prevents
    // naive-collapse wall-clock regressions); 1D collapsed-core exact squeeze rejection only
    // invokes conditional back-sampling once per accepted draw and does not need a tight-loop
    // NUTS fast path.
    let mut n_gauss_blocks = 0usize;
    let mut fast_path_tags: Vec<&'static str> = Vec::new();
    let mut unhoisted_block: Option<(usize, usize)> = None;
    for f in red.factors() {
        if let FactorKind::GaussianMarginal(spec) = &f.kind {
            n_gauss_blocks += 1;
            if let Some(kind) = planner::gaussian::fast_path_kind(spec) {
                if !fast_path_tags.contains(&kind) {
                    fast_path_tags.push(kind);
                }
            } else if unhoisted_block.is_none() {
                unhoisted_block = Some((n_gauss_blocks, spec.dim));
            }
        }
    }
    if n_gauss_blocks == 0 {
        return decline(
            0,
            format!(
                "Stage-0 declined: planner emitted 0 GaussianMarginal blocks (dim={full_dim}->{red_dim}, elim={elim_dim})"
            ),
            false,
        );
    }
    let stage0_collapsed_core = if red_dim == 1 || red_dim == 2 {
        squeeze_rejection::extract_collapsed_core_from_factor_graph(&mg.graph, red)
    } else {
        None
    };
    if stage0_collapsed_core.is_none()
        && let Some((blk_num, blk_dim)) = unhoisted_block
    {
        return decline(
            0,
            format!(
                "Stage-0 declined: GaussianMarginal block #{blk_num} (dim={full_dim}->{red_dim}, elim={elim_dim}, block_dim={blk_dim}) has no pre-hoisted fast path"
            ),
            false,
        );
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            0,
            "Stage-0 skipped: wall-clock deadline expired after planning".to_owned(),
            true,
        );
    }

    let cap = if cfg.max_evals == 0 {
        u64::MAX
    } else {
        cfg.max_evals as u64
    };
    let budget = EvalBudget::new(cap);

    // Soundness check 1 (metered against `budget`, 0 oracle evals): verify `mg.graph` agrees
    // with the already-certified `compiled` target in BOTH log-density (absolute offset-subtracted
    // error budget, never scaled by `|offset|`) AND gradient at 4 deterministic probe points.
    let mut probe_rng = sampling::stream(cfg.seed, PhaseDomain::Pilot, 0, StreamTag::Fit, 0x5330);
    let probe_scales = [0.0_f64, 0.25, 0.75, 1.25];
    let mut lp_g0 = 0.0_f64;
    let mut lp_c0 = 0.0_f64;
    let mut oracle_diff_min = f64::INFINITY;
    let mut oracle_diff_max = f64::NEG_INFINITY;
    let mut grad_g = vec![0.0; full_dim];
    let mut grad_c = vec![0.0; full_dim];
    for (pi, &scale) in probe_scales.iter().enumerate() {
        if deadline.is_some_and(|dl| dl.passed()) {
            return decline(
                budget.used(),
                "Stage-0 declined: deadline expired during parity probes".to_owned(),
                true,
            );
        }
        // Charge 2 evaluations (one on `mg.graph`, one on `compiled`).
        if budget.remaining() < 2 {
            return decline(
                budget.used(),
                "Stage-0 declined: evaluation budget exhausted during parity probes".to_owned(),
                false,
            );
        }
        budget.add(2);
        let x: Vec<f64> = if scale == 0.0 {
            vec![0.0; full_dim]
        } else {
            (0..full_dim)
                .map(|_| scale * probe_rng.normal_f64())
                .collect()
        };
        let Ok(lp_g) = mg.graph.eval_log_density_grad(&x, &mut grad_g) else {
            return decline(
                budget.used(),
                "Stage-0 declined: ModelGraph::graph evaluation failed".to_owned(),
                false,
            );
        };
        let lp_c = compiled.log_density_grad(&x, &mut grad_c);
        if !lp_g.is_finite()
            || !lp_c.is_finite()
            || !simd::all_finite(&grad_g)
            || !simd::all_finite(&grad_c)
        {
            return decline(
                budget.used(),
                "Stage-0 declined: non-finite density or gradient at parity probe".to_owned(),
                false,
            );
        }
        let mut max_grad_diff = 0.0_f64;
        let mut max_grad_norm = 0.0_f64;
        for (&gg, &gc) in grad_g.iter().zip(&grad_c) {
            max_grad_diff = max_grad_diff.max((gg - gc).abs());
            max_grad_norm = max_grad_norm.max(gc.abs());
        }
        if max_grad_diff > 1e-6 * (1.0 + max_grad_norm) {
            return decline(
                budget.used(),
                format!(
                    "Stage-0 declined: ModelGraph::graph gradient mismatch {max_grad_diff:.3e}"
                ),
                false,
            );
        }
        let probe_diff = lp_c - lp_g;
        oracle_diff_min = oracle_diff_min.min(probe_diff);
        oracle_diff_max = oracle_diff_max.max(probe_diff);
        if pi == 0 {
            lp_g0 = lp_g;
            lp_c0 = lp_c;
        } else {
            // Absolute offset-subtracted discrepancy (never scaled by `|lp_g0 - lp_c0|`).
            let val_diff = ((lp_g - lp_g0) - (lp_c - lp_c0)).abs();
            if val_diff > 1e-5 {
                return decline(
                    budget.used(),
                    format!(
                        "Stage-0 declined: ModelGraph::graph offset-subtracted log-density mismatch {val_diff:.3e}"
                    ),
                    false,
                );
            }
        }
    }

    // Soundness check 2 (also warms the immutable `FactorGraph` fast-path cache once before
    // parallel chains): verify `plan.reduced()` evaluates cleanly AND satisfies the exact
    // Bayes-rule marginal + conditional identity against `mg.graph` at 2 probe points.
    let r0 = vec![0.0; red_dim];
    let r1: Vec<f64> = (0..red_dim)
        .map(|_| 0.25 * probe_rng.normal_f64())
        .collect();
    let mut r_grad = vec![0.0; red_dim];
    for r in [&r0, &r1] {
        if deadline.is_some_and(|dl| dl.passed()) {
            return decline(
                budget.used(),
                "Stage-0 declined: deadline expired during reduced probes".to_owned(),
                true,
            );
        }
        // Charge 2 evaluations (reduced graph grad + full graph Bayes check).
        if budget.remaining() < 2 {
            return decline(
                budget.used(),
                "Stage-0 declined: evaluation budget exhausted during reduced probes".to_owned(),
                false,
            );
        }
        budget.add(2);
        let Ok(lp) = red.eval_log_density_grad(r, &mut r_grad) else {
            return decline(
                budget.used(),
                "Stage-0 declined: reduced graph evaluation failed".to_owned(),
                false,
            );
        };
        if !lp.is_finite() || !simd::all_finite(&r_grad) {
            return decline(
                budget.used(),
                "Stage-0 declined: non-finite reduced density or gradient".to_owned(),
                false,
            );
        }
        if !verify_stage0_bayes_identity(&plan, &mg.graph, r, lp) {
            return decline(
                budget.used(),
                "Stage-0 declined: reduced marginal + conditional density failed Bayes check"
                    .to_owned(),
                false,
            );
        }
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            budget.used(),
            "Stage-0 declined: deadline expired before reduced sampling".to_owned(),
            true,
        );
    }
    if cap != u64::MAX && budget.remaining() == 0 {
        return decline(
            budget.used(),
            "Stage-0 declined: evaluation budget exhausted before reduced sampling".to_owned(),
            false,
        );
    }

    let n_req = cfg.draws_per_chain.max(2);
    let mut diag = CascadeDiagnostics {
        cascade_version: "0.8.0".to_owned(),
        output_contract: cfg.output_contract,
        dim: full_dim,
        whitebox_active: true,
        whitebox_source_ppl: Some(mg.source_ppl.clone()),
        whitebox_lift_level: Some(format!("{:?}", mg.lift_level)),
        whitebox_affine_peeled: peeled_compiled,
        whitebox_schur_eliminated: elim_dim,
        whitebox_has_log_sum_exp: mg.has_log_sum_exp,
        whitebox_hoisted_linear_predictors: mg.hoisted_linear_predictors,
        max_evals: cfg.max_evals as u64,
        requested_draws_per_chain: n_req,
        ..CascadeDiagnostics::default()
    };

    // Lean-backed 1D collapsed-core exact `TV = 0` squeeze rejection (`SqueezeRejection.lean`,
    // `CollapsedCore.lean`, `CollapsedCoreEvidence.lean`): triggers purely structurally when
    // Stage-0 collapses `mg.graph` to `red_dim == 1` (`log_tau`) or `red_dim == 2` (`mu, log_tau`)
    // and the exact 4-point zero-offset marginal/Bayes identity holds against `plan.reduced()`.
    // Stores `(enclosure, shifted_lb, shifted_ub, shifted_hat, exact_norm)` when certified.
    let mut stage0_squeeze_enclosure: Option<(
        CertifiedLogZEnclosure,
        Option<(f64, f64, f64)>,
        bool,
    )> = None;
    let (red_chains, log_weights, abstain_reason, mut diag) = if let Some(core) =
        stage0_collapsed_core.as_ref()
        && budget.remaining() >= 4
    {
        let probes: [(f64, f64); 4] = [(0.0, -1.5), (1.25, 0.0), (-0.75, 1.0), (0.5, 2.0)];
        let mut probe_ok = true;
        let mut q_probe = vec![0.0_f64; red_dim];
        for &(mu_z, lt) in &probes {
            budget.add(1);
            let mu_val = core.mu_red_idx.map(|(mu_idx, m0, s_mu)| {
                let v = m0 + mu_z * s_mu;
                q_probe[mu_idx] = v;
                v
            });
            q_probe[core.tau_red_idx] = lt;
            let Ok(actual) = red.eval_log_density(&q_probe) else {
                probe_ok = false;
                break;
            };
            let expected =
                core.hierarchy.expected_unconstrained_logp(mu_val, lt) + core.graph_log_offset;
            if !actual.is_finite()
                || !expected.is_finite()
                || (actual - expected).abs() > 1e-11 * (1.0 + actual.abs())
            {
                probe_ok = false;
                break;
            }
        }
        if probe_ok {
            let n_chains_req = cfg.n_chains.max(1);
            let remaining_cap = (cap != u64::MAX).then(|| budget.remaining());
            let sample_res: Result<
                (Vec<Vec<Vec<f64>>>, CertifiedLogZEnclosure, SqueezeTelemetry),
                SqueezeError,
            > = if let Some((mu_idx, _, _)) = core.mu_red_idx {
                core.hierarchy
                    .sample_exact_budgeted(
                        DEFAULT_SQUEEZE_BINS,
                        n_chains_req,
                        n_req,
                        cfg.seed,
                        cfg.parallel_chains,
                        remaining_cap,
                    )
                    .map(|so| {
                        let r_chains = so
                            .draws
                            .into_iter()
                            .map(|ch| {
                                ch.into_iter()
                                    .map(|(mu_opt, lt)| {
                                        let mut q = vec![0.0_f64; red_dim];
                                        q[mu_idx] = mu_opt.unwrap_or(0.0);
                                        q[core.tau_red_idx] = lt;
                                        q
                                    })
                                    .collect()
                            })
                            .collect();
                        (r_chains, so.enclosure, so.telemetry)
                    })
            } else {
                let min_setup = (DEFAULT_SQUEEZE_BINS as u64).saturating_add(90);
                if let Some(rem) = remaining_cap
                    && rem < min_setup
                {
                    Err(SqueezeError::BudgetExceeded {
                        max_evals: rem,
                        used_evals: 0,
                    })
                } else {
                    core.hierarchy
                        .build_adaptive_envelope(DEFAULT_SQUEEZE_BINS)
                        .and_then(|env| {
                            let setup_evals = env.setup_evals();
                            let rem_sample = match remaining_cap {
                                Some(rem) if setup_evals > rem => {
                                    return Err(SqueezeError::BudgetExceeded {
                                        max_evals: rem,
                                        used_evals: setup_evals,
                                    });
                                }
                                Some(rem) => Some(rem - setup_evals),
                                None => None,
                            };
                            let (u_chains, tel) = env
                                .sample_chains_budgeted(
                                    &|u| core.hierarchy.ell(u),
                                    n_chains_req,
                                    n_req,
                                    cfg.seed,
                                    cfg.parallel_chains,
                                    rem_sample,
                                )
                                .map_err(|e| match e {
                                    SqueezeError::BudgetExceeded { used_evals, .. } => {
                                        SqueezeError::BudgetExceeded {
                                            max_evals: remaining_cap.unwrap_or(0),
                                            used_evals: setup_evals.saturating_add(used_evals),
                                        }
                                    }
                                    other => other,
                                })?;
                            let s = core.hierarchy.tangent_scale();
                            let mut r_chains = Vec::with_capacity(n_chains_req);
                            for ch in u_chains {
                                let mut r_ch = Vec::with_capacity(ch.len());
                                for u in ch {
                                    let lt = (s * u.tan()).ln();
                                    if !lt.is_finite() {
                                        return Err(SqueezeError::NonFiniteTarget {
                                            x: u,
                                            value: lt,
                                        });
                                    }
                                    r_ch.push(vec![lt]);
                                }
                                r_chains.push(r_ch);
                            }
                            Ok((r_chains, env.enclosure(), tel))
                        })
                }
            };
            match sample_res {
                Ok((r_chains, enc, tel)) => {
                    budget.add(tel.setup_evals.saturating_add(tel.n_full_evals));
                    let exact_norm = compiled.normalization() == NormalizationProvenance::Exact;
                    // Account for both `graph_log_offset` (e.g. untruncated Cauchy on Positive)
                    // and `compiled.offset()` (constant shift `oracle_u - graph_u`). Note that
                    // when affine peeling is active, `CompiledTarget` ALREADY evaluates the
                    // oracle in `u`-space as `lp_z - log|det A|` (`compiled_target.rs:405,433`),
                    // so `compiled.offset()` and the parity-probe differences `lp_c - lp_g`
                    // already carry `-log|det A|`: do NOT subtract `peel.log_abs_det_a` again.
                    let c_off = compiled.offset();
                    let shifted_evidence = if c_off.is_finite()
                        && oracle_diff_min.is_finite()
                        && oracle_diff_max.is_finite()
                    {
                        let raw_dn = oracle_diff_min.min(c_off);
                        let raw_up = oracle_diff_max.max(c_off);
                        let zero_shift =
                            core.graph_log_offset == 0.0 && raw_dn == 0.0 && raw_up == 0.0;
                        let (lb, ub, hat) = if zero_shift {
                            let hat = enc
                                .log_z_point
                                .unwrap_or(0.5 * (enc.log_z_lb + enc.log_z_ub));
                            (enc.log_z_lb, enc.log_z_ub, hat)
                        } else {
                            let off_dn = numenomics_ir::interval::next_down_n(
                                core.graph_log_offset + raw_dn,
                                8,
                            );
                            let off_up = numenomics_ir::interval::next_up_n(
                                core.graph_log_offset + raw_up,
                                8,
                            );
                            let off_mid = core.graph_log_offset + c_off;
                            let lb = (enc.log_z_lb + off_dn).next_down();
                            let ub = (enc.log_z_ub + off_up).next_up();
                            let hat = enc
                                .log_z_point
                                .map_or(0.5 * (lb + ub), |p| (p + off_mid).clamp(lb, ub));
                            (lb, ub, hat)
                        };
                        (lb.is_finite() && ub.is_finite() && hat.is_finite() && lb <= ub)
                            .then_some((lb, ub, hat))
                    } else {
                        None
                    };

                    diag.kernel = Some(CascadeKernel::SqueezeRejection1D);
                    diag.squeeze_rejection_active = true;
                    diag.squeeze_bins = enc.n_bins;
                    diag.squeeze_accept_rate = Some(tel.squeeze_accept_rate);
                    if exact_norm && let Some((lb, ub, _)) = shifted_evidence {
                        diag.log_z_lb = Some(lb);
                        diag.log_z_ub = Some(ub);
                    }
                    diag.n_divergent = 0;
                    diag.warmup_evals = tel.setup_evals;
                    diag.sampling_evals = tel.n_full_evals;
                    diag.total_evals = budget.used();
                    let note = if exact_norm && let Some((lb, ub, _)) = shifted_evidence {
                        format!(
                            "Stage-0 1D collapsed-core exact TV=0 squeeze rejection active: dim={}->{}->1 elim={} bins={} squeeze_acc={:.4} setup_evals={} full_evals={} logZ_enclosure=[{lb:.6}, {ub:.6}]",
                            full_dim,
                            red_dim,
                            elim_dim,
                            enc.n_bins,
                            tel.squeeze_accept_rate,
                            tel.setup_evals,
                            tel.n_full_evals,
                        )
                    } else {
                        format!(
                            "Stage-0 1D collapsed-core exact TV=0 squeeze rejection active: dim={}->{}->1 elim={} bins={} squeeze_acc={:.4} setup_evals={} full_evals={}",
                            full_dim,
                            red_dim,
                            elim_dim,
                            enc.n_bins,
                            tel.squeeze_accept_rate,
                            tel.setup_evals,
                            tel.n_full_evals,
                        )
                    };
                    diag.notes.push(note);
                    stage0_squeeze_enclosure = Some((enc, shifted_evidence, exact_norm));
                    (r_chains, None, None, diag)
                }
                Err(err) => {
                    if let SqueezeError::BudgetExceeded { used_evals, .. } = err {
                        budget.add(used_evals);
                    }
                    if cfg.output_contract != OutputContract::IndependentBatch
                        || cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D)
                        || unhoisted_block.is_some()
                    {
                        return decline(
                            budget.used(),
                            format!("Stage-0 1D squeeze rejection failed closed: {err}"),
                            false,
                        );
                    }
                    diag.notes.push(format!(
                        "Stage-0 1D squeeze rejection declined ({err}); falling back to Stage-0 core"
                    ));
                    diag.notes.push(format!(
                        "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
                        full_dim,
                        red_dim,
                        elim_dim,
                        n_gauss_blocks,
                        fast_path_tags.join(",")
                    ));
                    let reduced_target = Stage0ReducedTarget::new(red);
                    run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
                }
            }
        } else {
            if cfg.output_contract != OutputContract::IndependentBatch
                || cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D)
                || unhoisted_block.is_some()
            {
                return decline(
                    budget.used(),
                    "Stage-0 declined: 1D collapsed-core Bayes-identity probe mismatch".to_owned(),
                    false,
                );
            }
            diag.notes.push(format!(
                "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
                full_dim,
                red_dim,
                elim_dim,
                n_gauss_blocks,
                fast_path_tags.join(",")
            ));
            let reduced_target = Stage0ReducedTarget::new(red);
            run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
        }
    } else {
        if cfg.output_contract != OutputContract::IndependentBatch {
            return decline(
                budget.used(),
                format!(
                    "Stage-0 declined: output_contract {:?} != IndependentBatch",
                    cfg.output_contract
                ),
                false,
            );
        }
        if cfg.force_kernel == Some(CascadeKernel::SqueezeRejection1D) {
            return decline(
                budget.used(),
                "Stage-0 declined: force_kernel SqueezeRejection1D not structurally applicable"
                    .to_owned(),
                false,
            );
        }
        diag.notes.push(format!(
            "Stage-0 exact GaussianMarginal collapse active: dim={}->{} elim={} blocks={} fast_paths={}",
            full_dim,
            red_dim,
            elim_dim,
            n_gauss_blocks,
            fast_path_tags.join(",")
        ));
        let reduced_target = Stage0ReducedTarget::new(red);
        run_cascade_core(&reduced_target, cfg, &budget, None, clock, diag).into_tuple()
    };
    let spent_so_far = budget.used().max(diag.total_evals);
    if abstain_reason.is_some() || red_chains.is_empty() || red_chains.iter().any(|ch| ch.len() < 2)
    {
        let expired = deadline.is_some_and(|dl| dl.passed());
        return decline(
            spent_so_far,
            format!(
                "Stage-0 reduced sampling did not complete: {}",
                abstain_reason.unwrap_or_else(|| "insufficient reduced draws".to_owned())
            ),
            expired,
        );
    }

    if deadline.is_some_and(|dl| dl.passed()) {
        return decline(
            spent_so_far,
            "Stage-0 abstained: wall-clock deadline expired before back-sampling".to_owned(),
            true,
        );
    }

    // Parallel deterministic exact conditional back-sampling (one Rayon task per chain,
    // per-draw Philox substreams -> bit-identical serial vs parallel with minimal scheduling
    // overhead), checking the wall-clock deadline on every draw so restoration cannot overrun.
    let n_chains = red_chains.len();
    let deadline_hit = core::sync::atomic::AtomicBool::new(false);
    let lift_chain = |ci: usize| -> Option<Vec<Vec<f64>>> {
        let ch = &red_chains[ci];
        let mut out_ch = Vec::with_capacity(ch.len());
        let mut u_diff = if peel_for_unmap.is_some() {
            vec![0.0; full_dim]
        } else {
            Vec::new()
        };
        for (di, red_draw) in ch.iter().enumerate() {
            if deadline_hit.load(core::sync::atomic::Ordering::Relaxed)
                || deadline.is_some_and(|dl| dl.passed())
            {
                deadline_hit.store(true, core::sync::atomic::Ordering::Relaxed);
                return None;
            }
            let mut rng = sampling::stream(
                cfg.seed,
                PhaseDomain::Production,
                ci as u64,
                StreamTag::BackSample,
                0x5354_4730_u64.wrapping_add(di as u64),
            );
            let u_full = back_sample_stage0_draw(&plan, red_draw, &mut rng)?;
            let z_full = if let Some(peel) = peel_for_unmap {
                for c in 0..full_dim {
                    u_diff[c] = u_full[c] - peel.shift_b[c];
                }
                let mut z = vec![0.0; full_dim];
                simd::gemv_row_major(&peel.matrix_a_inv, full_dim, full_dim, &u_diff, &mut z);
                z
            } else {
                u_full
            };
            if z_full.len() != full_dim || !simd::all_finite(&z_full) {
                return None;
            }
            out_ch.push(z_full);
        }
        Some(out_ch)
    };

    let lifted_chains: Vec<Option<Vec<Vec<f64>>>> = if cfg.parallel_chains {
        par_map(n_chains, lift_chain)
    } else {
        (0..n_chains).map(lift_chain).collect()
    };

    if deadline_hit.load(core::sync::atomic::Ordering::Relaxed) {
        return decline(
            spent_so_far,
            "Stage-0 abstained: wall-clock deadline expired during conditional back-sampling"
                .to_owned(),
            true,
        );
    }

    let mut full_chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_chains);
    for ch_opt in lifted_chains {
        let Some(ch) = ch_opt else {
            return decline(
                spent_so_far,
                "Stage-0 declined: conditional back-sampling failed".to_owned(),
                false,
            );
        };
        full_chains.push(ch);
    }

    diag.dim = full_dim;
    diag.total_evals = spent_so_far;
    diag.total_seconds = clock.elapsed();
    diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
    diag.n_chains = full_chains.len();
    diag.draws_per_chain = full_chains.first().map_or(0, Vec::len);

    let integral_estimate = if cfg.output_contract == OutputContract::IntegralEstimate
        && let Some((_enc, Some((log_z_lb, log_z_ub, log_z_hat)), exact_norm)) =
            stage0_squeeze_enclosure
    {
        let total_n = full_chains.iter().map(Vec::len).sum::<usize>();
        let nf = total_n.max(1) as f64;
        let mut mean_estimate = vec![0.0_f64; full_dim];
        let mut second_moment_estimate = vec![0.0_f64; full_dim];
        for ch in &full_chains {
            for draw in ch {
                for j in 0..full_dim {
                    mean_estimate[j] += draw[j];
                    second_moment_estimate[j] += draw[j] * draw[j];
                }
            }
        }
        let mut mean_mcse = vec![0.0_f64; full_dim];
        for j in 0..full_dim {
            mean_estimate[j] /= nf;
            second_moment_estimate[j] /= nf;
            let var = (second_moment_estimate[j] - mean_estimate[j] * mean_estimate[j]).max(0.0);
            mean_mcse[j] = (var / nf).sqrt();
        }
        let log_z_mcse = 0.5 * (log_z_ub - log_z_lb).max(0.0);
        let log_z_reliability = LogZReliability::from_mcse(log_z_mcse);
        Some(IntegralEstimateSummary {
            normalization_provenance: compiled.normalization(),
            is_absolute_evidence: exact_norm,
            log_z_reliability,
            absolute_log_z_hat: (exact_norm && log_z_reliability.is_reliable())
                .then_some(log_z_hat),
            log_z_lb: exact_norm.then_some(log_z_lb),
            log_z_ub: exact_norm.then_some(log_z_ub),
            log_z_hat,
            log_z_mcse,
            mean_estimate,
            mean_mcse,
            second_moment_estimate,
            kish_ess: nf,
            psis_khat: 0.0,
            defensive_alpha: 0.0,
            n_replicates: full_chains.len(),
            points_per_replicate: full_chains.first().map_or(0, Vec::len),
            total_evals: spent_so_far,
        })
    } else {
        None
    };

    Stage0Outcome::Completed(Box::new(CascadeOutput {
        chains: full_chains,
        log_weights,
        integral_estimate,
        abstained: false,
        abstain_reason: None,
        diagnostics: diag,
    }))
}
