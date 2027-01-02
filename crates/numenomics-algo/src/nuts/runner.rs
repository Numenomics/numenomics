//! Single-chain NUTS execution (full warmup + production, segmented execution, pretrained-metric
//! retuning) and top-level local/parallel `PreparedRun` entry points.

use std::sync::Arc;

use numenomics_core::cert::GuaranteeLevel;
use numenomics_core::oracle::{
    DensityOracle, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError, SyncOracle,
};
use numenomics_core::plan::{
    ExecutionDevice, InferencePlan, NutsExecutionToken, NutsPlan, PreparedParallelRun, PreparedRun,
};
use numenomics_core::result::{
    ChainDiagnostics, ChainDrawsArchive, InferenceResult, ResultPayload,
};
use numenomics_core::rng::{PhaseDomain, Philox4x32, Substream};
use numenomics_diag::DiagnosticWorkspace;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::math::make_provenance;

use super::integrator::{NutsWorkspace, find_reasonable_step_size};
use super::metric::{LowRankDiagMetric, metric_scale_ratio};
use super::tree::{initialize_chain, nuts_transition};
use super::warmup::{
    DualAveraging, PairedMetricAdapter, SlowWindowAction, WelfordDiag, build_warmup_schedule,
    write_fisher_inv_mass_from_parts,
};
use super::{
    MetricAdaptation, NutsChainOutput, NutsConfig, SymplecticIntegrator, validate_nuts_config,
};

/// Execute a single NUTS chain using `PhaseDomain::Pilot` for warmup and
/// `PhaseDomain::Production` for post-warmup draws.
///
/// Requires a sealed [`NutsExecutionToken`] minted by `PreparedRun` / `PreparedParallelRun`
/// so callers cannot bypass `prepare` validation or forge self-declared measure/capability flags.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig` (e.g. `max_tree_depth == 0`), fatal evaluator
/// failure, or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain<E: GradEvaluator>(
    _token: NutsExecutionToken,
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_core(eval, dim, chain_id, n_warmup, n_draws, seed, config, &[])
}

/// Crate-internal NUTS chain execution used by both [`run_nuts_chain`] and Cascade's
/// `FlattenedNuts` route (which validates its own `PreparedRun` and supports ordered
/// initial-point candidates such as `[overdispersed_z0, chart_center]`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_core<E: GradEvaluator>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        |_step, _eval, _theta, _lp, _grad, _rng| Ok(()),
    )
}

/// Crate-internal NUTS chain execution with an optional per-production-draw Markov hook
/// (used by Cascade's `FlattenedNuts` to interleave exact involutive mode-teleportation
/// MH moves when `K >= 2` charts were discovered).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_hook<E, F>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    post_draw_hook: F,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
{
    run_nuts_chain_with_progress_and_hook(
        eval,
        dim,
        chain_id,
        n_warmup,
        n_draws,
        seed,
        config,
        init_candidates,
        post_draw_hook,
        |_is_draw, _divergent| {},
    )
}

/// Crate-internal NUTS chain execution with both a per-production-draw Markov hook and a
/// per-step progress callback `on_step(is_draw, divergent)` invoked after every warmup and
/// production transition.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn run_nuts_chain_with_progress_and_hook<E, F, P>(
    eval: &mut E,
    dim: usize,
    chain_id: u32,
    n_warmup: usize,
    n_draws: usize,
    seed: u64,
    config: &NutsConfig,
    init_candidates: &[&[f64]],
    mut post_draw_hook: F,
    mut on_step: P,
) -> Result<NutsChainOutput, OracleError>
where
    E: GradEvaluator,
    F: FnMut(
        usize,
        &mut E,
        &mut [f64],
        &mut f64,
        &mut [f64],
        &mut Substream,
    ) -> Result<(), OracleError>,
    P: FnMut(bool, bool),
{
    validate_nuts_config(config)?;
    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    let mut found_init: Option<(Vec<f64>, f64, Vec<f64>)> = None;
    for &q0 in init_candidates {
        let mut g0 = vec![0.0; dim];
        match eval.log_density_grad(q0, &mut g0) {
            Ok(EvalOutcome::Finite(lp0)) if lp0.is_finite() && g0.iter().all(|g| g.is_finite()) => {
                found_init = Some((q0.to_vec(), lp0, g0));
                break;
            }
            Ok(_) | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {}
            Err(fatal) => return Err(fatal),
        }
    }
    let (mut theta, mut lp, mut grad) = match found_init {
        Some(init) => init,
        None => initialize_chain(eval, dim, &mut init_rng)?,
    };

    let mut inv_mass = vec![1.0; dim];
    let mut metric = LowRankDiagMetric::diagonal(&inv_mass);
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let initial_eps = match config.initial_step_size {
        Some(eps) => eps,
        None => find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            &metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?,
    };

    let mut da = DualAveraging::new(initial_eps, config.target_accept);
    let mut eps = initial_eps;

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Disable WALNUTS micro-stepping during warmup so step-size & metric adaptation run
    // standard fast k = 0 leapfrog with zero micro-stepping overhead; during production
    // sampling, activate WALNUTS when `n_warmup == 0` (explicit fixed-step mode) or when
    // late warmup still observed divergences.
    let warmup_config = NutsConfig {
        enable_walnuts_microstep: false,
        ..config.clone()
    };
    let mut late_warmup_divergences = 0_u64;
    let late_warmup_start = n_warmup / 2;

    match config.metric_adaptation {
        MetricAdaptation::WelfordPosition => {
            // Exact legacy schedule: fast initial (15%), slow mass-matrix (70%), fast terminal (15%).
            let mass_start = (n_warmup * 15) / 100;
            let mass_end = (n_warmup * 85) / 100;
            let use_mass_adapt =
                config.adapt_mass_matrix && n_warmup >= 40 && mass_end > mass_start + 5;
            let mut welford = WelfordDiag::new(dim);

            for step in 0..n_warmup {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    &warmup_config,
                    &mut step_rng,
                    &mut ws,
                )?;
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                if use_mass_adapt && step >= mass_start && step < mass_end {
                    welford.push(&theta);
                }

                eps = da.update(accept_stat);

                if use_mass_adapt && step + 1 == mass_end {
                    let old_log_det = metric.log_det_inv_mass();
                    welford.write_regularized_variance(&mut inv_mass);
                    metric.update_diagonal(&inv_mass);
                    let raw_ratio = metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                    if (0.35..=3.0).contains(&raw_ratio) {
                        eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                        da.shift_scale(raw_ratio);
                    } else {
                        let refreshed_eps = find_reasonable_step_size(
                            eval,
                            &theta,
                            lp,
                            &grad,
                            &metric,
                            config.integrator,
                            &mut step_rng,
                            &mut ws,
                        )?;
                        da.soft_recenter(refreshed_eps);
                        eps = refreshed_eps;
                    }
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::FisherGeometricMean => {
            // nutpie-style expanding slow adaptation schedule: early tree-depth cap (<= 5),
            // rapid early diagonal Fisher updates (15-25 draws), and a long final slow window
            // (>= ~45% of n_warmup) ending with a terminal step-size-only freeze window.
            let (slow_start, slow_end, early_depth_end, schedule) =
                build_warmup_schedule(n_warmup, config.adapt_mass_matrix);
            let early_warmup_config = NutsConfig {
                max_tree_depth: config.max_tree_depth.min(5),
                ..warmup_config.clone()
            };
            let mut adapter = PairedMetricAdapter::new(dim);

            for (step, &action) in schedule.iter().enumerate().take(n_warmup) {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let step_cfg = if step < early_depth_end {
                    &early_warmup_config
                } else {
                    &warmup_config
                };
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    step_cfg,
                    &mut step_rng,
                    &mut ws,
                )?;

                if step >= slow_start && step < slow_end {
                    adapter.push_with_lp(&theta, &grad, lp, divergent);
                }
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                eps = da.update(accept_stat);

                match action {
                    SlowWindowAction::None => {}
                    SlowWindowAction::DiagInstallAndReset => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric.update_diagonal(&inv_mass);
                            adapter.reset();
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::RefreshKeep => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric.update_diagonal(&inv_mass);
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
                        let old_log_det = metric.log_det_inv_mass();
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        metric.update_diagonal(&inv_mass);
                        adapter.reset();
                        let raw_ratio =
                            metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                        if (0.25..=4.0).contains(&raw_ratio) {
                            eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                            da.shift_scale(raw_ratio);
                        } else {
                            let refreshed_eps = find_reasonable_step_size(
                                eval,
                                &theta,
                                lp,
                                &grad,
                                &metric,
                                config.integrator,
                                &mut step_rng,
                                &mut ws,
                            )?;
                            da.soft_recenter(refreshed_eps);
                            eps = refreshed_eps;
                        }
                    }
                }
                on_step(false, divergent);
            }
        }
        MetricAdaptation::LowRankFisher | MetricAdaptation::BlockDiagLowRankFisher => {
            // nutpie-style expanding slow adaptation schedule: early tree-depth cap (<= 5),
            // rapid early diagonal-only Fisher updates (15-25 draws, zero SVD cost) with smooth
            // `shift_scale`, then full O(k d) low-rank or block-diagonal + low-rank (`BdLr`)
            // Fisher updates in larger slow windows (>= 50 draws) including a long final slow
            // window (>= ~45% of n_warmup).
            let use_bdlr = config.metric_adaptation == MetricAdaptation::BlockDiagLowRankFisher;
            let (slow_start, slow_end, early_depth_end, schedule) =
                build_warmup_schedule(n_warmup, config.adapt_mass_matrix);
            let early_warmup_config = NutsConfig {
                max_tree_depth: config.max_tree_depth.min(5),
                ..warmup_config.clone()
            };
            let mut adapter = PairedMetricAdapter::new(dim);

            for (step, &action) in schedule.iter().enumerate().take(n_warmup) {
                let mut step_rng =
                    Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
                let step_cfg = if step < early_depth_end {
                    &early_warmup_config
                } else {
                    &warmup_config
                };
                let (accept_stat, divergent, _energy) = nuts_transition(
                    eval,
                    &mut theta,
                    &mut lp,
                    &mut grad,
                    &metric,
                    eps,
                    step_cfg,
                    &mut step_rng,
                    &mut ws,
                )?;

                if step >= slow_start && step < slow_end {
                    adapter.push_with_lp(&theta, &grad, lp, divergent);
                }
                if divergent && step >= late_warmup_start {
                    late_warmup_divergences += 1;
                }

                eps = da.update(accept_stat);

                match action {
                    SlowWindowAction::None => {}
                    SlowWindowAction::DiagInstallAndReset => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric = LowRankDiagMetric::diagonal(&inv_mass);
                            adapter.reset();
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if (0.25..=4.0).contains(&raw_ratio) {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.soft_recenter(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::RefreshKeep => {
                        if adapter.has_enough_samples() {
                            let old_log_det = metric.log_det_inv_mass();
                            let old_rank = metric.rank();
                            let old_blocks = metric.num_blocks();
                            adapter.write_fisher_inv_mass(&mut inv_mass);
                            metric = if use_bdlr {
                                LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                                    adapter.pos_hist(),
                                    adapter.grad_hist(),
                                    &inv_mass,
                                )
                            } else {
                                LowRankDiagMetric::fit_from_history(
                                    adapter.pos_hist(),
                                    adapter.grad_hist(),
                                    &inv_mass,
                                )
                            };
                            let raw_ratio =
                                metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                            if metric.rank() == old_rank
                                && metric.num_blocks() == old_blocks
                                && (0.25..=4.0).contains(&raw_ratio)
                            {
                                eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                                da.shift_scale(raw_ratio);
                            } else {
                                let refreshed_eps = find_reasonable_step_size(
                                    eval,
                                    &theta,
                                    lp,
                                    &grad,
                                    &metric,
                                    config.integrator,
                                    &mut step_rng,
                                    &mut ws,
                                )?;
                                da.reset(refreshed_eps);
                                eps = refreshed_eps;
                            }
                        }
                    }
                    SlowWindowAction::InstallAndReset => {
                        let old_log_det = metric.log_det_inv_mass();
                        let old_rank = metric.rank();
                        let old_blocks = metric.num_blocks();
                        adapter.write_fisher_inv_mass(&mut inv_mass);
                        metric = if use_bdlr {
                            LowRankDiagMetric::fit_block_diag_low_rank_from_history(
                                adapter.pos_hist(),
                                adapter.grad_hist(),
                                &inv_mass,
                            )
                        } else {
                            LowRankDiagMetric::fit_from_history(
                                adapter.pos_hist(),
                                adapter.grad_hist(),
                                &inv_mass,
                            )
                        };
                        adapter.reset();
                        let raw_ratio =
                            metric_scale_ratio(old_log_det, metric.log_det_inv_mass(), dim);
                        let entered_non_diagonal = old_rank == 0
                            && old_blocks == 0
                            && (metric.rank() > 0 || metric.num_blocks() > 0);
                        if !entered_non_diagonal && (0.35..=3.0).contains(&raw_ratio) {
                            eps = (eps * raw_ratio).clamp(1e-7, 10.0);
                            da.shift_scale(raw_ratio);
                        } else {
                            let refreshed_eps = find_reasonable_step_size(
                                eval,
                                &theta,
                                lp,
                                &grad,
                                &metric,
                                config.integrator,
                                &mut step_rng,
                                &mut ws,
                            )?;
                            da.soft_recenter(refreshed_eps);
                            eps = refreshed_eps;
                        }
                    }
                }
                on_step(false, divergent);
            }
        }
    }

    let prod_config = config.production_config(n_warmup, late_warmup_divergences);
    let mut final_eps = if n_warmup > 0 {
        da.final_step_size()
    } else {
        initial_eps
    };
    // Warmup ran with `warmup_config.integrator == config.integrator` (WALNUTS disabled).
    // If WALNUTS activates in production and reverts `OmelyanMn2` -> 1-stage `Leapfrog`,
    // rescale `final_eps` by `0.5x` so production does not launch at ~2x Leapfrog step size.
    if config.integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    ws.n_walnuts_reversibility_rejects = 0;

    for step in 0..n_draws {
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &metric,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut ws,
        )?;
        if divergent {
            n_divergent += 1;
        }
        if ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
        }
        let mut hook_rng = Substream::from_phase_key(
            prod_key,
            chain_id,
            (n_draws as u64).saturating_add(step as u64),
        );
        post_draw_hook(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        on_step(true, divergent);
    }

    Ok(NutsChainOutput {
        draws,
        energies,
        n_divergent,
        n_max_treedepth,
        n_walnuts_reversibility_rejects: ws.n_walnuts_reversibility_rejects,
        final_step_size: final_eps,
        inv_mass_diag: metric.inv_mass_diag,
    })
}

/// Zero-waste pre-trained NUTS chain entry point.
///
/// Starts directly from `(initial_theta, pretrained_metric)` with the metric frozen, runs only
/// `n_retune_warmup` dual-averaging step-size retune steps (no slow mass-matrix adaptation
/// windows), and then runs `n_draws` production steps with WALNUTS enabled whenever
/// `config.enable_walnuts_microstep` is `true`.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig`, dimension mismatch, fatal evaluator failure,
/// or if no finite starting state is found.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain_with_pretrained_metric<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    on_step: impl FnMut(bool, bool),
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_pretrained_metric_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        || false,
        on_step,
    )
}

/// Last committed state and warmup evidence of a budgeted NUTS segment.
/// A segment with no retune is production-only and collects no metric history.
#[derive(Debug)]
pub struct NutsSegment {
    /// Saved draws and frozen step size.
    pub chain: NutsChainOutput,
    /// Position at the last completed transition (initial position if none).
    pub final_theta: Vec<f64>,
    /// Log density at `final_theta`.
    pub final_lp: f64,
    /// Score at `final_theta`.
    pub final_grad: Vec<f64>,
    /// Number of completed dual-averaging updates.
    pub completed_retune_steps: usize,
    /// Last completed transition with a divergence (one-based, zero if none).
    pub last_divergence: usize,
    /// Last completed transition requiring subdivision (one-based, zero if none).
    pub last_subdivision: usize,
    moments: Option<PairedMetricAdapter>,
}

impl NutsSegment {
    /// Completed transitions including fixed-step draws.
    #[must_use]
    pub fn steps(&self) -> usize {
        self.completed_retune_steps + self.chain.energies.len()
    }

    /// Per-coordinate (position, score) sample variances from the
    /// retained non-divergent warmup window. Empty below two observations.
    #[allow(clippy::cast_precision_loss)]
    pub fn warmup_variances(&self) -> impl Iterator<Item = (f64, f64)> + '_ {
        self.moments.iter().filter(|m| m.len() >= 2).flat_map(|m| {
            let denom = (m.len() - 1) as f64;
            m.pos
                .m2
                .iter()
                .zip(&m.score.m2)
                .map(move |(q, g)| (q / denom, g / denom))
        })
    }

    /// Fit a regularized Fisher diagonal and up to twelve residual directions.
    /// Pool in chain order, with bounded histories for the subspace fit. Short
    /// retunes still contribute paired observations even with no saved draws.
    #[must_use]
    pub fn pooled_metric<'a>(
        dim: usize,
        segments: impl IntoIterator<Item = &'a Self>,
    ) -> LowRankDiagMetric {
        let mut pos = WelfordDiag::new(dim);
        let mut score = WelfordDiag::new(dim);
        let mut positions = Vec::new();
        let mut grads = Vec::new();
        let mut distinct = 0;
        for m in segments.into_iter().filter_map(|s| s.moments.as_ref()) {
            if m.pos.mean.len() != dim {
                continue;
            }
            pos.merge_from(&m.pos);
            score.merge_from(&m.score);
            distinct += m.n_distinct;
            positions.extend_from_slice(m.pos_hist());
            grads.extend_from_slice(m.grad_hist());
        }
        let mut diag = vec![1.0; dim];
        // The standard adapter waits for ten distinct states before a window
        // update. At a hard cut there may never be another window.
        if distinct >= 2 {
            write_fisher_inv_mass_from_parts(&pos, &score, &positions, &grads, &mut diag);
        }
        // Require at least two retained states per coordinate before fitting
        // paired Fisher eigenvectors; Marchenko-Pastur scaling inside
        // `fit_low_rank_from_whitened` guards moderate `d / n` ratios against
        // finite-sample noise while remaining reachable under the 4x256
        // pooled history cap for medium-high dimensions (d <= 512).
        if distinct.min(positions.len()) < 24.max(dim.saturating_mul(2)) {
            return LowRankDiagMetric::diagonal(&diag);
        }
        LowRankDiagMetric::fit_ranked(&positions, &grads, &diag, 12)
    }
}

/// Run a budgeted segment, retaining the state and paired warmup moments.
/// Fixed-step draws following a retune also contribute to the metric pilot.
///
/// # Errors
/// As for [`run_nuts_chain_with_pretrained_metric_until`].
#[allow(clippy::too_many_arguments)]
pub fn run_nuts_segment_until<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    should_stop: impl FnMut() -> bool,
) -> Result<NutsSegment, OracleError> {
    run_nuts_chain_with_pretrained_metric_and_hook_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        should_stop,
        |_, _, _, _, _, _| Ok(()),
        |_, _| {},
        true,
    )
}

/// Budget-aware variant of [`run_nuts_chain_with_pretrained_metric`]: checks `should_stop()`
/// before and after every NUTS transition during both step-size retune and production sampling.
///
/// Whenever `should_stop()` returns `true` (e.g., an evaluation budget or wall-clock guard was
/// exhausted mid-trajectory), the aborted transition is discarded cleanly without updating
/// dual averaging, divergence counts, or the output draw buffer.
///
/// # Errors
/// Returns [`OracleError`] on invalid `NutsConfig`, dimension mismatch, fatal evaluator failure,
/// or if `initial_theta` is non-finite / outside support.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn run_nuts_chain_with_pretrained_metric_until<E: GradEvaluator>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    should_stop: impl FnMut() -> bool,
    on_step: impl FnMut(bool, bool),
) -> Result<NutsChainOutput, OracleError> {
    run_nuts_chain_with_pretrained_metric_and_hook_until(
        eval,
        initial_theta,
        pretrained_metric,
        initial_eps,
        n_retune_warmup,
        n_draws,
        config,
        seed,
        chain_id,
        should_stop,
        |_, _, _, _, _, _| Ok(()),
        on_step,
        false,
    )
    .map(|segment| segment.chain)
}

/// Internal unified implementation for pretrained-metric NUTS with both an early-stop predicate
/// and an optional post-draw hook.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_nuts_chain_with_pretrained_metric_and_hook_until<E, S, H, F>(
    eval: &mut E,
    initial_theta: &[f64],
    pretrained_metric: LowRankDiagMetric,
    initial_eps: f64,
    n_retune_warmup: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain_id: u32,
    mut should_stop: S,
    mut on_post_draw: H,
    mut on_step: F,
    collect_moments: bool,
) -> Result<NutsSegment, OracleError>
where
    E: GradEvaluator,
    S: FnMut() -> bool,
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
    let dim = eval.dim();
    if dim == 0 {
        return Err(OracleError::DomainError {
            message: "NUTS requires dim >= 1".to_owned(),
        });
    }
    if initial_theta.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: initial_theta.len(),
        });
    }
    if pretrained_metric.inv_mass_diag.len() != dim {
        return Err(OracleError::DimensionMismatch {
            expected: dim,
            actual: pretrained_metric.inv_mass_diag.len(),
        });
    }
    validate_nuts_config(config)?;

    let mut init_rng = Substream::new(seed, PhaseDomain::Pilot, chain_id, 0);
    if !initial_theta.iter().all(|v| v.is_finite()) {
        return Err(OracleError::DomainError {
            message: "pretrained-metric NUTS handoff received non-finite initial_theta".to_owned(),
        });
    }
    let mut grad = vec![0.0; dim];
    let lp0 = match eval.log_density_grad(initial_theta, &mut grad)? {
        EvalOutcome::Finite(v) if v.is_finite() && grad.iter().all(|g| g.is_finite()) => v,
        _ => {
            return Err(OracleError::DomainError {
                message: "pretrained-metric NUTS handoff initial_theta has non-finite log-density or gradient"
                    .to_owned(),
            });
        }
    };
    let mut theta = initial_theta.to_vec();
    let mut lp = lp0;

    // A trajectory can consume the last evaluation after it has already
    // selected a candidate. Roll back the entire transition in that case.
    let mut saved_theta = vec![0.0; dim];
    let mut saved_grad = vec![0.0; dim];
    let mut moments =
        (collect_moments && n_retune_warmup > 0).then(|| PairedMetricAdapter::new(dim));
    let mut last_divergence = 0;
    let mut last_subdivision = 0;
    let metric = pretrained_metric;
    let mut ws = NutsWorkspace::new(dim, config.max_tree_depth);
    let mut stop_latched = false;
    let mut poll_stop = || {
        stop_latched = numenomics_kernels::cascade::poll_stop_step(
            stop_latched,
            !stop_latched && should_stop(),
        );
        stop_latched
    };

    let start_eps = if initial_eps.is_finite() && initial_eps > 0.0 {
        initial_eps.clamp(1e-7, 10.0)
    } else if let Some(cfg_eps) = config.initial_step_size {
        cfg_eps.clamp(1e-7, 10.0)
    } else if poll_stop() {
        0.1
    } else {
        let found = find_reasonable_step_size(
            eval,
            &theta,
            lp,
            &grad,
            &metric,
            config.integrator,
            &mut init_rng,
            &mut ws,
        )?;
        if poll_stop() { 0.1 } else { found }
    };

    let pilot_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Pilot);
    let prod_key = Philox4x32::derive_phase_key(seed, PhaseDomain::Production);

    // Step-size-only retune warmup with frozen metric (no slow mass-matrix windows).
    // Gate WALNUTS on late retune divergences (`step >= n_retune_warmup / 2`), matching
    // `run_nuts_chain_with_hook` and `PooledChainState`, so a single early-handoff transient
    // (e.g. a larger MAMS step size on step 0) does not force WALNUTS on smooth targets.
    let mut late_retune_divergences = 0_usize;
    let mut completed_retune_steps = 0_usize;
    let late_retune_start = n_retune_warmup / 2;
    let mut record =
        |index: usize, theta: &[f64], grad: &[f64], divergent: bool, subdivided: bool| {
            if divergent {
                last_divergence = index;
            }
            if subdivided {
                last_subdivision = index;
            }
            if let Some(stats) = &mut moments {
                // Keep short interrupted prefixes. Once enough observations exist,
                // retire the initial transient without depending on planned length.
                if index == 33 && stats.len() >= 24 {
                    let mut recent = PairedMetricAdapter::new(dim);
                    for (q, g) in stats
                        .pos_hist()
                        .iter()
                        .zip(stats.grad_hist())
                        .skip(stats.len() / 2)
                    {
                        recent.push(q, g, false);
                    }
                    if recent.has_enough_samples() {
                        *stats = recent;
                    }
                }
                stats.push(theta, grad, divergent);
            }
        };
    let retune_walnuts = config.enable_walnuts_microstep && config.walnuts_always_in_production;
    let retune_integrator = if retune_walnuts && config.walnuts_max_halvings > 0 {
        SymplecticIntegrator::Leapfrog
    } else {
        config.integrator
    };
    let start_eps = if config.integrator == SymplecticIntegrator::OmelyanMn2
        && retune_integrator == SymplecticIntegrator::Leapfrog
    {
        start_eps * 0.5
    } else {
        start_eps
    };
    let mut final_eps = if n_retune_warmup > 0 {
        let warmup_config = NutsConfig {
            enable_walnuts_microstep: retune_walnuts,
            integrator: retune_integrator,
            ..config.clone()
        };
        let mut da = DualAveraging::new(start_eps, config.target_accept);
        da.soft_recenter(start_eps);
        let mut eps = start_eps;

        for step in 0..n_retune_warmup {
            if poll_stop() {
                break;
            }
            let mut step_rng = Substream::from_phase_key(pilot_key, chain_id, (step + 1) as u64);
            saved_theta.copy_from_slice(&theta);
            saved_grad.copy_from_slice(&grad);
            let saved_lp = lp;
            ws.subdivided = false;
            let (accept_stat, divergent, _energy) = nuts_transition(
                eval,
                &mut theta,
                &mut lp,
                &mut grad,
                &metric,
                eps,
                &warmup_config,
                &mut step_rng,
                &mut ws,
            )?;
            if poll_stop() {
                theta.copy_from_slice(&saved_theta);
                grad.copy_from_slice(&saved_grad);
                lp = saved_lp;
                break;
            }
            if divergent && step >= late_retune_start {
                late_retune_divergences += 1;
            }
            eps = da.update(accept_stat);
            completed_retune_steps += 1;
            record(
                completed_retune_steps,
                &theta,
                &grad,
                divergent,
                ws.subdivided,
            );
            on_step(false, divergent);
        }
        if completed_retune_steps == 0 {
            start_eps
        } else {
            da.final_step_size()
        }
    } else {
        start_eps
    };

    let prod_config =
        config.production_config(completed_retune_steps, late_retune_divergences as u64);
    if retune_integrator == SymplecticIntegrator::OmelyanMn2
        && prod_config.integrator == SymplecticIntegrator::Leapfrog
    {
        final_eps *= 0.5;
    }

    // Production draws with WALNUTS enabled whenever retune observed divergences (or no retune ran).
    let mut draws = Vec::with_capacity(n_draws * dim);
    let mut energies = Vec::with_capacity(n_draws);
    let mut n_divergent = 0_u64;
    let mut n_max_treedepth = 0_u64;
    ws.n_walnuts_reversibility_rejects = 0;

    for step in 0..n_draws {
        if poll_stop() {
            break;
        }
        let mut step_rng = Substream::from_phase_key(prod_key, chain_id, step as u64);
        let prev_rejects = ws.n_walnuts_reversibility_rejects;
        saved_theta.copy_from_slice(&theta);
        saved_grad.copy_from_slice(&grad);
        let saved_lp = lp;
        ws.subdivided = false;
        let (_accept_stat, divergent, energy) = nuts_transition(
            eval,
            &mut theta,
            &mut lp,
            &mut grad,
            &metric,
            final_eps,
            &prod_config,
            &mut step_rng,
            &mut ws,
        )?;
        if poll_stop() {
            theta.copy_from_slice(&saved_theta);
            grad.copy_from_slice(&saved_grad);
            lp = saved_lp;
            ws.n_walnuts_reversibility_rejects = prev_rejects;
            break;
        }
        if divergent {
            n_divergent += 1;
        }
        if ws.hit_max_treedepth {
            n_max_treedepth = n_max_treedepth.saturating_add(1);
        }
        let mut hook_rng =
            Substream::from_phase_key(prod_key, chain_id, (step as u64) | (1_u64 << 62));
        on_post_draw(step, eval, &mut theta, &mut lp, &mut grad, &mut hook_rng)?;
        draws.extend_from_slice(&theta);
        energies.push(energy);
        record(
            completed_retune_steps + step + 1,
            &theta,
            &grad,
            divergent,
            ws.subdivided,
        );
        on_step(true, divergent);
    }

    Ok(NutsSegment {
        final_theta: theta,
        final_lp: lp,
        final_grad: grad,
        completed_retune_steps,
        last_divergence,
        last_subdivision,
        moments,
        chain: NutsChainOutput {
            draws,
            energies,
            n_divergent,
            n_max_treedepth,
            n_walnuts_reversibility_rejects: ws.n_walnuts_reversibility_rejects,
            final_step_size: final_eps,
            inv_mass_diag: metric.inv_mass_diag,
        },
    })
}

/// Compute Energy Bayesian Fraction of Missing Information (E-BFMI) for one chain's energies.
#[allow(clippy::cast_precision_loss)]
fn compute_e_bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean) * (e - mean)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies
        .windows(2)
        .map(|w| {
            let d = w[1] - w[0];
            d * d
        })
        .sum();
    numer / denom
}

/// Assemble per-chain [`NutsChainOutput`]s into a canonical [`InferenceResult`]
/// with column-major `[n_draws, n_chains, n_params]` storage and Layer 1 diagnostics.
///
/// # Errors
/// Returns [`OracleError::BackendFailure`] if chain dimensions are inconsistent.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn assemble_nuts_result(
    desc: &OracleDescriptor,
    device: &ExecutionDevice,
    plan: &InferencePlan,
    chains: &[NutsChainOutput],
) -> Result<InferenceResult, OracleError> {
    let n_chains = chains.len();
    let n_draws = plan.n_draws;
    let n_params = desc.dim;

    // Validate chain draw buffers before cache-friendly packing.
    for (c, ch) in chains.iter().enumerate() {
        if ch.draws.len() != n_draws * n_params {
            return Err(OracleError::BackendFailure {
                message: format!(
                    "chain {c} draw buffer mismatch: expected {}, got {}",
                    n_draws * n_params,
                    ch.draws.len()
                ),
            });
        }
    }

    // Pack into canonical column-major [n_draws, n_chains, n_params] with sequential writes:
    // idx = draw + chain * n_draws + param * n_draws * n_chains
    let total = n_draws * n_chains * n_params;
    let mut col_major = vec![0.0; total];
    for p in 0..n_params {
        let param_base = p * n_draws * n_chains;
        for (c, ch) in chains.iter().enumerate() {
            let dst_slice =
                &mut col_major[param_base + c * n_draws..param_base + (c + 1) * n_draws];
            for (d, dst_slot) in dst_slice.iter_mut().enumerate() {
                *dst_slot = ch.draws[d * n_params + p];
            }
        }
    }

    // Compute per-parameter rank-split-Rhat, bulk/tail ESS, and MCSE (parallelized across params,
    // reusing one DiagnosticWorkspace per worker thread for zero steady-state allocations).
    let param_stride = n_draws * n_chains;
    #[cfg(feature = "parallel")]
    let param_diags: Vec<_> = (0..n_params)
        .into_par_iter()
        .map_init(
            || DiagnosticWorkspace::new(n_chains, n_draws),
            |ws, p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            },
        )
        .collect();
    #[cfg(not(feature = "parallel"))]
    let param_diags: Vec<_> = {
        let mut ws = DiagnosticWorkspace::new(n_chains, n_draws);
        (0..n_params)
            .map(|p| {
                let param_base = p * param_stride;
                ws.compute_contiguous(
                    &col_major[param_base..param_base + param_stride],
                    n_chains,
                    n_draws,
                )
            })
            .collect()
    };

    let mut split_rank_rhat = Vec::with_capacity(n_params);
    let mut rhat_status = Vec::with_capacity(n_params);
    let mut ess_bulk = Vec::with_capacity(n_params);
    let mut ess_tail = Vec::with_capacity(n_params);
    let mut mcse = Vec::with_capacity(n_params);

    for diag in param_diags {
        split_rank_rhat.push(diag.rhat.value);
        rhat_status.push(diag.rhat.status);
        ess_bulk.push(diag.ess_bulk);
        ess_tail.push(diag.ess_tail);
        mcse.push(diag.mcse);
    }

    let e_bfmi: Vec<f64> = chains.iter().map(|c| compute_e_bfmi(&c.energies)).collect();
    let n_divergent: u64 = chains.iter().map(|c| c.n_divergent).sum();
    let n_walnuts_reversibility_rejects: u64 = chains
        .iter()
        .map(|c| c.n_walnuts_reversibility_rejects)
        .sum();

    let archive = ChainDrawsArchive::new(
        n_draws,
        n_chains,
        n_params,
        desc.param_names.clone(),
        Arc::from(col_major),
        None,
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })?;

    let diagnostics = ChainDiagnostics {
        split_rank_rhat,
        rhat_status,
        ess_bulk,
        ess_tail,
        mcse,
        e_bfmi,
        n_divergent,
    };

    let notes = vec![
        format!("n_warmup={}", plan.n_warmup),
        format!("n_chains={n_chains}"),
        format!("n_walnuts_reversibility_rejects={n_walnuts_reversibility_rejects}"),
        format!(
            "final_step_sizes={:?}",
            chains.iter().map(|c| c.final_step_size).collect::<Vec<_>>()
        ),
    ];
    let provenance = make_provenance(&plan.method_name, desc, device, plan, notes);

    InferenceResult::new(
        provenance,
        GuaranteeLevel::ExactReplay,
        ResultPayload::ChainDraws {
            data: archive,
            diagnostics,
        },
    )
    .map_err(|e| OracleError::BackendFailure {
        message: e.to_string(),
    })
}

/// Run multinomial NUTS locally on the caller thread with default [`NutsConfig`].
///
/// Uses concrete lifetime bound `O::Evaluator<'o>: GradEvaluator` (zero HRTB `E0521`),
/// so non-`'static` borrowed-slice local oracles compile cleanly.
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
pub fn run_nuts_local<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    run_nuts_local_with_config(run, &NutsConfig::default())
}

/// Run multinomial NUTS locally on the caller thread with explicit [`NutsConfig`].
///
/// # Errors
/// Returns [`OracleError`] if evaluator acquisition or evaluation fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_local_with_config<'o, O>(
    run: PreparedRun<'o, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS locally over a typed [`PreparedRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if configuration is invalid or evaluator execution fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_local<'o, O>(
    run: PreparedRun<'o, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: DensityOracle,
    O::Evaluator<'o>: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let nuts_plan = run.method();
    let plan = nuts_plan.to_inference_plan();
    let mut eval = oracle.acquire_evaluator()?;

    let mut chains = Vec::with_capacity(plan.n_chains);
    for c in 0..plan.n_chains {
        let out = run_nuts_chain(
            token,
            &mut eval,
            desc.dim,
            c as u32,
            plan.n_warmup,
            plan.n_draws,
            plan.seed,
            config,
        )?;
        chains.push(out);
    }

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (when the `parallel` feature is enabled,
/// falling back to deterministic single-threaded execution when disabled) over a validated
/// [`PreparedParallelRun<'_, O, InferencePlan>`].
///
/// Produces **bit-identical** draws and diagnostics compared to [`run_nuts_local_with_config`]
/// regardless of thread count, because each chain uses its own `Philox-4x32-10` substream
/// keyed by `(seed, phase, chain_id, step)` and results are assembled in deterministic
/// chain-index order.
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_parallel<O>(
    run: PreparedParallelRun<'_, O, InferencePlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.try_nuts_token().map_err(|e| OracleError::DomainError {
        message: e.to_string(),
    })?;
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), plan, &chains)
}

/// Run multinomial NUTS chains concurrently via `rayon` (with deterministic single-threaded
/// fallback when `parallel` is disabled) over a typed [`PreparedParallelRun<'_, O, NutsPlan>`].
///
/// # Errors
/// Returns [`OracleError`] if spawning a worker evaluator or running any chain fails.
#[allow(clippy::cast_possible_truncation, clippy::needless_pass_by_value)]
pub fn run_nuts_plan_parallel<O>(
    run: PreparedParallelRun<'_, O, NutsPlan>,
    config: &NutsConfig,
) -> Result<InferenceResult, OracleError>
where
    O: SyncOracle,
    O::WorkerEvaluator: GradEvaluator,
{
    let token = run.nuts_token();
    let oracle = run.oracle();
    let desc = oracle.descriptor();
    let plan = run.method().to_inference_plan();
    let dim = desc.dim;
    let n_chains = plan.n_chains;
    let n_warmup = plan.n_warmup;
    let n_draws = plan.n_draws;
    let seed = plan.seed;

    #[cfg(feature = "parallel")]
    let chains: Vec<NutsChainOutput> = (0..n_chains)
        .into_par_iter()
        .map(|c| {
            let mut eval = oracle.spawn_worker_evaluator()?;
            run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )
        })
        .collect::<Result<Vec<_>, OracleError>>()?;

    #[cfg(not(feature = "parallel"))]
    let chains: Vec<NutsChainOutput> = {
        let mut eval = oracle.spawn_worker_evaluator()?;
        let mut out = Vec::with_capacity(n_chains);
        for c in 0..n_chains {
            out.push(run_nuts_chain(
                token, &mut eval, dim, c as u32, n_warmup, n_draws, seed, config,
            )?);
        }
        out
    };

    assemble_nuts_result(&desc, run.device(), &plan, &chains)
}
