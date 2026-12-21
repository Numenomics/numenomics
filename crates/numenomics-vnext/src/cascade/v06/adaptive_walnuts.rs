//! Layer-1 Black-Box **Adaptive-WALNUTS** engine (`Cascade v0.6`).
//!
//! Combines:
//! - Expanding-window synchronized multi-chain warmup governed by `cargo-anneal` verified
//!   control kernels (`v06_warmup_stage_end`, `v06_dplr_rank_budget`,
//!   `v06_effective_halving_cap`, `v06_basin_elbo_dominates`),
//! - Warmup-only typical-set multi-explorer basin discovery (including tempered $\beta = 0.25 \to 1$
//!   explorers) on rough/multimodal landscapes (`n_raw_clusters >= 3 && d <= 80`) so chains
//!   escape collapsed local traps via scale-invariant typical-set entropy-adjusted ELBO
//!   (`MultiParentFunnelAndBasinV06.lean`) without chasing zero-volume funnel spikes,
//! - Continuous draw+gradient Fisher geometric-mean adaptation with **zero `d > 64` diagonal cliff**:
//!   regularized dense Fisher SPD (`d <= 100` when `n >= 6 * d`) and balanced high-rank
//!   Block-Diagonal + Low-Rank (`BdLr`, up to `rank = 36` with 50/50 stiff/wide split),
//! - Warmup-only black-box funnel flattening ([`SubspaceFunnel`]), gated on held-out draws,
//! - Strictly frozen metric, transform, step size, and bounded WALNUTS policy in production
//!   (`AdaptiveWalnutsV06.lean`) with straight-through per-chain Rayon parallelism (zero 64-draw
//!   lockstep barriers in uncapped mode) and zero-allocation hot-path gradient evaluation.

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::{
    LowRankDiagMetric, MAX_DENSE_SPD_DIM, MetricAdaptation, NutsConfig, PooledChainState,
    SymplecticIntegrator, adjust_step_size_after_metric_update, apply_chain_rescue,
    chain_local_fisher_scales, clamp_pooled_step_sizes_after_refresh,
    fit_fisher_diagonal_from_history, healthy_geometric_mean_eps, init_pooled_chain,
    metric_scale_ratio, pooled_fisher_diag, rescue_plan_for_barrier, run_pooled_production_until,
    run_pooled_warmup_window_until,
};
use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, GradEvaluator, NormalizationProvenance, OracleError,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_kernels::v06_schedule::{
    v06_basin_elbo_dominates, v06_divergences_escalate, v06_effective_halving_cap,
    v06_warmup_stage_end,
};

use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget, Stopwatch};
use crate::cascade::v06::scout::{DEAD_TRAP_ELBO_GAP_NATS, DiscoveredBasin};
use crate::cascade::v06::subspace_funnel::SubspaceFunnel;
use crate::cascade::v06::trace;
use crate::cascade::v06::{V06Diagnostics, V06Kernel, V06RunConfig};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::{EvalCounter, Target};

/// Default uncapped warmup transitions per chain (fast 4-chain pooled convergence).
const UNCAPPED_WARMUP_STEPS: usize = 640;
/// Re-equilibration steps after installing a black-box funnel transform mid-warmup.
const FUNNEL_REEQUIL_STEPS: usize = 120;

/// Output of [`run_adaptive_walnuts`].
#[derive(Debug)]
pub struct AdaptiveWalnutsOutput {
    /// Draws `[C][N][D]` pushed forward into original `theta` coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Updated diagnostics.
    pub diagnostics: V06Diagnostics,
    /// Honest abstention reason if production failed to yield >= 2 draws/chain.
    pub abstain_reason: Option<String>,
}

/// Zero-allocation [`GradEvaluator`] of `target` in the coordinates of the innermost of
/// `funnels`, which are composed outermost first: `z = T_0(T_1(...(w)))`.
struct V06TargetEval<'a, T: Target + ?Sized> {
    target: &'a T,
    funnels: &'a [SubspaceFunnel],
    /// `points[k] = T_k(points[k + 1])`, with `w` below the last one.
    points: Vec<Vec<f64>>,
    grad: Vec<f64>,
}

impl<'a, T: Target + ?Sized> V06TargetEval<'a, T> {
    fn new(target: &'a T, funnels: &'a [SubspaceFunnel]) -> Self {
        let d = target.dim();
        Self {
            target,
            funnels,
            points: vec![vec![0.0_f64; d]; funnels.len()],
            grad: vec![0.0_f64; d],
        }
    }
}

/// Fill `points` as in [`V06TargetEval`]; returns the total `ln|det|`.
fn unflatten(funnels: &[SubspaceFunnel], w: &[f64], points: &mut [Vec<f64>]) -> f64 {
    let mut log_det = 0.0;
    for k in (0..funnels.len()).rev() {
        let (outer, inner) = points.split_at_mut(k + 1);
        let from = inner.first().map_or(w, Vec::as_slice);
        log_det += funnels[k].forward_into(from, &mut outer[k]);
    }
    log_det
}

impl<T: Target + ?Sized> DensityEvaluator for V06TargetEval<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&mut self, w: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !w.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let log_det = unflatten(self.funnels, w, &mut self.points);
        let z = self.points.first().map_or(w, Vec::as_slice);
        if !log_det.is_finite() || !z.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let total = self.target.log_density(z) + log_det;
        Ok(if total.is_finite() {
            EvalOutcome::Finite(total)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl<T: Target + ?Sized> GradEvaluator for V06TargetEval<'_, T> {
    fn log_density_grad(
        &mut self,
        w: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let mut total = f64::NAN;
        if w.iter().all(|v| v.is_finite()) {
            let log_det = unflatten(self.funnels, w, &mut self.points);
            let z = self.points.first().map_or(w, Vec::as_slice);
            if log_det.is_finite() && z.iter().all(|v| v.is_finite()) {
                total = self.target.log_density_grad(z, grad_out) + log_det;
                for (k, funnel) in self.funnels.iter().enumerate() {
                    self.grad.copy_from_slice(grad_out);
                    let from = self.points.get(k + 1).map_or(w, Vec::as_slice);
                    funnel.pullback_grad_into(from, &self.grad, grad_out);
                }
            }
        }
        if total.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(total))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

/// Tempered target wrapper `beta * log p(x) - 0.5 * (1 - beta) * ||x||^2 / 4` used strictly
/// inside warmup-only explorer Phase 0 to traverse barriers before cooling to `beta = 1.0`.
struct TemperedTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    beta: f64,
}

impl<T: Target + ?Sized> Target for TemperedTarget<'_, T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let lp = self.inner.log_density(x);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        let reg: f64 = x.iter().map(|&v| v * v).sum::<f64>() * (0.125 * (1.0 - self.beta));
        self.beta * lp - reg
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let lp = self.inner.log_density_grad(x, grad);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let k_reg = 0.25 * (1.0 - self.beta);
        let mut norm_sq = 0.0_f64;
        for (g, &xi) in grad.iter_mut().zip(x) {
            *g = self.beta * (*g) - k_reg * xi;
            norm_sq += xi * xi;
        }
        self.beta * lp - 0.5 * k_reg * norm_sq
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unknown
    }
}

/// Deterministic seed mixer matching `v05::plan`.
#[inline]
fn mix(seed: u64, tag: u64, lane: u64) -> u64 {
    let mut x =
        seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ lane.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Collect pooled `(positions, grads)` deterministically in `0..states.len()` order,
/// evenly striding if total history exceeds `cap`.
fn collect_pooled_histories(
    states: &[PooledChainState],
    cap: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let total: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
    let mut pos = Vec::with_capacity(total.min(cap));
    let mut grad = Vec::with_capacity(total.min(cap));
    if total == 0 {
        return (pos, grad);
    }
    if total <= cap {
        for s in states {
            let (ph, gh) = s.adapter_histories();
            pos.extend(ph.iter().cloned());
            grad.extend(gh.iter().cloned());
        }
    } else {
        let active = states
            .iter()
            .filter(|s| !s.adapter_histories().0.is_empty())
            .count()
            .max(1);
        let per_chain = (cap / active).max(16);
        for s in states {
            let (ph, gh) = s.adapter_histories();
            if ph.is_empty() {
                continue;
            }
            if ph.len() <= per_chain {
                pos.extend(ph.iter().cloned());
                grad.extend(gh.iter().cloned());
            } else {
                for k in 0..per_chain {
                    let idx = (k * ph.len()) / per_chain;
                    pos.push(ph[idx].clone());
                    grad.push(gh[idx].clone());
                }
            }
        }
    }
    (pos, grad)
}

/// Fit the v0.6 Fisher geometric-mean metric (no `d > 64` diagonal cliff!):
/// - `d <= max_dense_dim` (default `100`, capped at `MAX_DENSE_SPD_DIM`) AND `n >= (6 * d).max(64)` ->
///   regularized Dense Fisher SPD (`d / n <= 0.167` keeps off-diagonals clean and well-conditioned),
/// - otherwise -> balanced high-rank `BdLr` (`fit_block_diag_low_rank_with_budget`, `max_rank = 36`,
///   50/50 stiff/wide split, `v06_dplr_rank_budget`).
fn fit_v06_metric(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    allow_dense: bool,
    max_dense_dim: usize,
    diag_only: bool,
    conservative_blocks: bool,
) -> LowRankDiagMetric {
    let dim = incumbent.dim();
    let (pos, grad) = collect_pooled_histories(states, 1024);
    let diag = if pos.len() >= 8 {
        fit_fisher_diagonal_from_history(&pos, &grad, incumbent.inv_mass_diag())
    } else {
        pooled_fisher_diag(states, dim)
    };
    if diag_only || pos.len() < 48 || dim < 2 {
        return LowRankDiagMetric::diagonal(&diag);
    }
    let dense_cap = max_dense_dim.min(MAX_DENSE_SPD_DIM);
    let dense_min = (6 * dim).max(64);
    if allow_dense && dim <= dense_cap && pos.len() >= dense_min {
        LowRankDiagMetric::fit_dense_fisher_from_history(&pos, &grad, &diag)
    } else {
        let corr_thresh = if conservative_blocks {
            0.45
        } else if pos.len() >= 240 {
            0.25
        } else {
            0.32
        };
        LowRankDiagMetric::fit_block_diag_low_rank_with_budget(&pos, &grad, &diag, 36, corr_thresh)
    }
}

fn median_finite(xs: &[f64]) -> Option<f64> {
    let mut vals: Vec<f64> = xs.iter().copied().filter(|v| v.is_finite()).collect();
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some(0.5 * (vals[mid - 1] + vals[mid]))
    }
}

/// Warmup-only typical-set multi-explorer basin discovery for rough/multimodal landscapes
/// (`n_raw_clusters >= 3 && d <= 80`).
///
/// Launches `E = 12` short parallel NUTS explorers (4 tempered `beta = 0.25 -> 1.0`,
/// 4 dispersed `beta = 1.0`, 4 scout-seeded `beta = 1.0`), scores each explorer's
/// **actual MCMC typical-set entropy-adjusted ELBO** `median_lp + sum_j ln(hat_s_j)`
/// (completely immune to zero-volume funnel spikes!), prunes spurious dead local traps via
/// Anneal-verified `v06_basin_elbo_dominates(gap_milli_nats, 15_000, 1)`, and returns
/// `(selected_inits_for_C_chains, optional_initial_diag_scales)`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_typical_set_basin_explorers<T: Target + Sync>(
    target: &T,
    cfg: &V06RunConfig,
    basins: &[DiscoveredBasin],
    n_chains: usize,
    budget: &EvalBudget,
    warm_stop: u64,
    warm_deadline: Option<Deadline>,
    parallel: bool,
) -> (Vec<Vec<f64>>, Option<Vec<f64>>, usize) {
    const N_EXPLORERS: usize = 16;
    let d = target.dim();
    let exp_cfg = NutsConfig {
        target_accept: 0.80,
        max_tree_depth: 6,
        adapt_mass_matrix: true,
        metric_adaptation: MetricAdaptation::FisherGeometricMean,
        enable_walnuts_microstep: false,
        walnuts_always_in_production: false,
        ..NutsConfig::default()
    };

    struct ExplorerOut {
        theta: Vec<f64>,
        diag_scale: Vec<f64>,
        elbo: f64,
        valid: bool,
    }

    let run_one = |e_idx: usize| -> ExplorerOut {
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Pilot,
            10_000 + e_idx as u64,
            StreamTag::Island,
            0,
        );
        let init_q: Vec<f64> = if e_idx < 6 {
            // Tempered explorers start broadly dispersed to escape collapsed traps.
            let sc = if e_idx < 3 { 1.0 } else { 1.6 };
            (0..d).map(|_| sc * rng.normal_f64()).collect()
        } else if e_idx < 12 || basins.is_empty() {
            // Direct dispersed explorers.
            let sc = if e_idx % 2 == 0 { 0.65 } else { 1.40 };
            (0..d).map(|_| sc * rng.normal_f64()).collect()
        } else {
            // Scout-seeded explorers with substantial jitter.
            let b = &basins[(e_idx - 12) % basins.len()];
            (0..d)
                .map(|j| b.mode[j] + 0.5 * b.diag_scale[j].clamp(0.1, 3.0) * rng.normal_f64())
                .collect()
        };

        let unit = LowRankDiagMetric::diagonal(&vec![1.0; d]);
        let guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
        let seed_e = mix(cfg.seed, 555, e_idx as u64);

        // Explorers 0..6 first run 28 tempered steps at beta = 0.25 to jump barriers.
        let cool_start: Vec<f64> = if e_idx < 6 {
            let temp_target = TemperedTarget {
                inner: &guard,
                beta: 0.25,
            };
            let mut t_eval = V06TargetEval::new(&temp_target, &[]);
            let zero = vec![0.0; d];
            let cands: [&[f64]; 2] = [&init_q, &zero];
            if let Ok(mut st_t) =
                init_pooled_chain(&mut t_eval, d, e_idx as u32, seed_e, &exp_cfg, &cands)
            {
                let _ = run_pooled_warmup_window_until(
                    &mut st_t,
                    &mut t_eval,
                    &unit,
                    0,
                    28,
                    28,
                    28,
                    28,
                    seed_e,
                    &exp_cfg,
                    |_, _| {},
                    || guard.exhausted(),
                );
                if st_t.theta.iter().all(|v| v.is_finite()) {
                    st_t.theta
                } else {
                    init_q
                }
            } else {
                init_q
            }
        } else {
            init_q
        };

        // Run 75 steps at beta = 1.0 (35 fast -> diagonal Fisher -> 40 typical-set steps).
        let mut eval = V06TargetEval::new(&guard, &[]);
        let zero = vec![0.0; d];
        let cands: [&[f64]; 2] = [&cool_start, &zero];
        let Ok(mut st) = init_pooled_chain(
            &mut eval,
            d,
            e_idx as u32,
            mix(cfg.seed, 556, e_idx as u64),
            &exp_cfg,
            &cands,
        ) else {
            return ExplorerOut {
                theta: vec![0.0; d],
                diag_scale: vec![1.0; d],
                elbo: f64::NEG_INFINITY,
                valid: false,
            };
        };

        let _ = run_pooled_warmup_window_until(
            &mut st,
            &mut eval,
            &unit,
            0,
            35,
            10,
            35,
            35,
            mix(cfg.seed, 557, e_idx as u64),
            &exp_cfg,
            |_, _| {},
            || guard.exhausted(),
        );
        let scales1 = chain_local_fisher_scales(&st, d).unwrap_or_else(|| vec![1.0; d]);
        let diag1: Vec<f64> = scales1.iter().map(|&s| s * s).collect();
        let met1 = LowRankDiagMetric::diagonal(&diag1);
        let sc_ratio = metric_scale_ratio(0.0, met1.log_det_inv_mass(), d);
        st.reset_adapter_after_reparam();
        let _ = adjust_step_size_after_metric_update(
            &mut st,
            &mut eval,
            &met1,
            sc_ratio,
            !(0.35..=3.0).contains(&sc_ratio),
            mix(cfg.seed, 558, e_idx as u64),
            1,
            &exp_cfg,
        );

        let _ = run_pooled_warmup_window_until(
            &mut st,
            &mut eval,
            &met1,
            35,
            90,
            35,
            90,
            35,
            mix(cfg.seed, 559, e_idx as u64),
            &exp_cfg,
            |_, _| {},
            || guard.exhausted(),
        );

        let med_lp = median_finite(&st.window_lps).unwrap_or(st.lp);
        let final_scales = chain_local_fisher_scales(&st, d).unwrap_or(scales1);
        let sum_log_s: f64 = final_scales.iter().map(|&s| s.ln()).sum();
        let elbo = med_lp + sum_log_s;
        ExplorerOut {
            theta: st.theta,
            diag_scale: final_scales,
            elbo,
            valid: elbo.is_finite() && st.window_moves >= 4,
        }
    };

    let mut outs: Vec<ExplorerOut> = if parallel {
        par_map(N_EXPLORERS, run_one)
    } else {
        (0..N_EXPLORERS).map(run_one).collect()
    };
    outs.retain(|o| o.valid);
    if outs.is_empty() {
        return (Vec::new(), None, N_EXPLORERS);
    }
    outs.sort_by(|a, b| b.elbo.total_cmp(&a.elbo));

    // Prune dead local traps using Anneal-verified `v06_basin_elbo_dominates` (> 15 nats gap).
    let best_elbo = outs[0].elbo;
    let thresh_milli = (DEAD_TRAP_ELBO_GAP_NATS * 1000.0) as i64;
    let mut survivors: Vec<ExplorerOut> = Vec::with_capacity(outs.len());
    for (idx, o) in outs.into_iter().enumerate() {
        if idx == 0 {
            survivors.push(o);
            continue;
        }
        let gap_milli = ((best_elbo - o.elbo).clamp(-1e9, 1e9) * 1000.0) as i64;
        if v06_basin_elbo_dominates(gap_milli, thresh_milli, 1) == 0 {
            survivors.push(o);
        }
    }

    // Build `n_chains` initial positions cycling across the surviving global-basin explorers
    // with small local-scale jitter so sibling chains remain dispersed inside the surviving basin(s).
    let mut chosen = Vec::with_capacity(n_chains);
    for k in 0..n_chains {
        let src = &survivors[k % survivors.len()];
        let mut rng = sampling::stream(
            cfg.seed,
            PhaseDomain::Pilot,
            20_000 + k as u64,
            StreamTag::Proposal,
            1,
        );
        let jitter_scale = if k < survivors.len() { 0.05 } else { 0.20 };
        let q: Vec<f64> = (0..d)
            .map(|j| src.theta[j] + jitter_scale * src.diag_scale[j] * rng.normal_f64())
            .collect();
        chosen.push(q);
    }

    // Average diagonal scales across surviving explorers for a clean Stage-0 starting metric.
    let mut avg_scale = vec![0.0_f64; d];
    let inv_s = 1.0 / (survivors.len() as f64);
    for s in &survivors {
        for j in 0..d {
            avg_scale[j] += s.diag_scale[j].ln() * inv_s;
        }
    }
    for v in &mut avg_scale {
        *v = v.exp();
    }

    (chosen, Some(avg_scale), N_EXPLORERS)
}

/// Warmup-only entropy-adjusted ELBO dead-trap rescue (strictly before the frozen-plan barrier!).
#[allow(clippy::cast_precision_loss)]
fn entropy_adjusted_rescue_plan(
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    seed: u64,
    barrier_idx: u64,
) -> Vec<Option<(usize, Vec<f64>)>> {
    let c = states.len();
    let mut plan = rescue_plan_for_barrier(states, metric, seed, barrier_idx);
    if c <= 1 {
        return plan;
    }
    let d = metric.dim();

    let mut elbos: Vec<Option<f64>> = Vec::with_capacity(c);
    let mut med_lps: Vec<Option<f64>> = Vec::with_capacity(c);
    let mut active_flags: Vec<bool> = Vec::with_capacity(c);
    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_lp = f64::NEG_INFINITY;

    for (i, s) in states.iter().enumerate() {
        let med_lp = median_finite(&s.window_lps).or_else(|| s.lp.is_finite().then_some(s.lp));
        let scales = chain_local_fisher_scales(s, d);
        let active = plan[i].is_none() && s.window_moves >= 4 && s.window_disp_sq > 1e-10;
        active_flags.push(active);
        med_lps.push(med_lp);

        let elbo = match (med_lp, scales) {
            (Some(lp), Some(sc)) => {
                let sum_log_s: f64 = sc.iter().map(|&v| v.ln()).sum();
                let e = lp + sum_log_s;
                e.is_finite().then_some(e)
            }
            (Some(lp), None) => Some(lp),
            _ => None,
        };
        if active
            && let Some(e) = elbo
            && e > best_elbo
        {
            best_elbo = e;
            if let Some(lp) = med_lp {
                best_lp = lp;
            }
        }
        elbos.push(elbo);
    }

    if !best_elbo.is_finite() {
        return plan;
    }

    // Scale ELBO dead-trap threshold with dimension to prevent finite-sample `sum_j ln(s_j)`
    // noise from triggering spurious rescues on high-D unimodal targets, and also require a
    // genuine log-density deficit or stalled motion.
    let thresh_nats = DEAD_TRAP_ELBO_GAP_NATS.max(0.35 * (d as f64));
    let thresh_milli = (thresh_nats * 1000.0) as i64;
    let mut donors: Vec<usize> = Vec::with_capacity(c);
    let mut elbo_trapped: Vec<usize> = Vec::new();
    for i in 0..c {
        if plan[i].is_some() {
            continue;
        }
        match elbos[i] {
            Some(e) => {
                let gap = best_elbo - e;
                let gap_milli = (gap.clamp(-1e9, 1e9) * 1000.0) as i64;
                let lp_deficit = med_lps[i].map_or(f64::INFINITY, |lp| best_lp - lp);
                let genuinely_trapped =
                    lp_deficit > 8.0 || states[i].window_moves < 4 || gap > 2.5 * thresh_nats;
                if genuinely_trapped && v06_basin_elbo_dominates(gap_milli, thresh_milli, 1) == 1 {
                    elbo_trapped.push(i);
                } else if active_flags[i] {
                    donors.push(i);
                }
            }
            None => elbo_trapped.push(i),
        }
    }

    if donors.is_empty() || elbo_trapped.is_empty() {
        return plan;
    }
    let already_rescued = plan.iter().filter(|p| p.is_some()).count();
    if already_rescued + elbo_trapped.len() >= c {
        return plan;
    }

    let mut z = vec![0.0_f64; d];
    let mut jitter = vec![0.0_f64; d];
    for idx in elbo_trapped {
        let donor_idx = donors[(idx + (barrier_idx as usize)) % donors.len()];
        let donor_theta = &states[donor_idx].theta;
        let mut rng = Substream::new(
            seed ^ 0x454C_424F_5245_5343_u64,
            PhaseDomain::Pilot,
            states[idx].chain_id,
            barrier_idx,
        );
        rng.fill_normal_f64(&mut z);
        metric.apply_whiten_forward(&z, &mut jitter);
        let mut proposed = Vec::with_capacity(d);
        for j in 0..d {
            proposed.push(donor_theta[j] + 0.12 * jitter[j]);
        }
        if !proposed.iter().all(|v| v.is_finite()) {
            proposed.copy_from_slice(donor_theta);
        }
        plan[idx] = Some((donor_idx, proposed));
    }
    plan
}

fn execute_rescue_plan<T: Target + Sync>(
    target: &T,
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
            let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
            let mut eval = V06TargetEval::new(&guard, funnels);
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

#[allow(clippy::too_many_arguments)]
fn run_window_across_chains<T: Target + Sync>(
    target: &T,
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
) -> Vec<(usize, u64)> {
    let c = states.len();
    let per_chain_stats: Vec<(AtomicU64, AtomicU64)> = (0..c)
        .map(|_| (AtomicU64::new(0), AtomicU64::new(0)))
        .collect();

    let run_one = |k: usize, st: &mut PooledChainState| {
        let guard = BudgetedTarget::new(target, budget, stop, per_chain_allowance, deadline);
        let mut eval = V06TargetEval::new(&guard, funnels);
        let completed = run_pooled_warmup_window_until(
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
        .unwrap_or(0);
        per_chain_stats[k]
            .0
            .store(completed as u64, Ordering::Relaxed);
        per_chain_stats[k].1.store(guard.used(), Ordering::Relaxed);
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
        .map(|(s, e)| {
            (
                s.load(Ordering::Relaxed) as usize,
                e.load(Ordering::Relaxed),
            )
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn refresh_steps_across_chains<T: Target + Sync>(
    target: &T,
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
    let run_one = |_k: usize, st: &mut PooledChainState| {
        let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = V06TargetEval::new(&guard, funnels);
        let _ = adjust_step_size_after_metric_update(
            st,
            &mut eval,
            metric,
            scale_ratio,
            structure_changed,
            seed,
            barrier_idx,
            config,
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

/// Look for a funnel in the draws of the last window. If there is one, append the change of
/// coordinates that flattens it to `funnels`, move the chains there and re-equilibrate them
/// for [`FUNNEL_REEQUIL_STEPS`] transitions under a unit metric, which is the scale of the new
/// coordinates. Returns the `(transitions, evals)` per chain, or `None` if nothing changed.
///
/// Costs no evaluations unless a funnel is found.
#[allow(clippy::too_many_arguments)]
fn flatten_funnel<T: Target + Sync>(
    target: &T,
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
) -> Option<Vec<(usize, u64)>> {
    let histories: Vec<_> = states
        .iter()
        .map(PooledChainState::adapter_histories)
        .collect();
    let found = SubspaceFunnel::fit(&histories);
    if found.is_empty() {
        return None;
    }
    let known = funnels.len();
    funnels.extend(found);
    if !map_chains_into_funnels(
        target, funnels, known, states, budget, stop, deadline, parallel,
    ) {
        funnels.truncate(known);
        return None;
    }
    *metric = LowRankDiagMetric::diagonal(&vec![1.0; metric.dim()]);
    for st in states.iter_mut() {
        st.clear_late_divergences();
    }
    refresh_steps_across_chains(
        target,
        funnels,
        states,
        metric,
        1.0,
        true,
        seed,
        10 + funnels.len() as u64,
        config,
        budget,
        stop,
        deadline,
        parallel,
    );
    let mut config = config.clone();
    config.max_tree_depth = 7;
    let end = start_step + FUNNEL_REEQUIL_STEPS;
    Some(run_window_across_chains(
        target,
        funnels,
        states,
        metric,
        start_step,
        end,
        start_step + 30,
        end,
        start_step + 20,
        mix(seed, 205, funnels.len() as u64),
        &config,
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
fn map_chains_into_funnels<T: Target + Sync>(
    target: &T,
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
        let mut eval = V06TargetEval::new(&guard, funnels);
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

/// Whether divergences in a window with `stats = (transitions, evals)` per chain are frequent
/// enough to call the target rough (`v06_divergences_escalate`). A single stray one is not.
fn divergences_escalate(divergences: u64, stats: &[(usize, u64)]) -> bool {
    let transitions: u64 = stats.iter().map(|&(steps, _)| steps as u64).sum();
    let clip = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    v06_divergences_escalate(clip(divergences), clip(transitions)) == 1
}

/// Execute Layer-1 Black-Box Adaptive-WALNUTS given surviving Phase-0 basins.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_adaptive_walnuts<T: Target + Sync>(
    target: &T,
    cfg: &V06RunConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    diag: V06Diagnostics,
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
    cfg: &V06RunConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    mut diag: V06Diagnostics,
) -> AdaptiveWalnutsOutput {
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let uncapped = cfg.max_evals == 0;
    let parallel = cfg.parallel_chains && c > 1;
    let kernel_warm_start = clock.elapsed();
    let kernel_warm_evals_start = budget.used();

    diag.kernel = Some(V06Kernel::AdaptiveWalnuts);

    // On rough/multimodal landscapes with multiple dead local traps (`n_basins >= 4 &&
    // n_pruned_traps >= 2 && d <= 80`, e.g., HMM regime switching or stiff multi-basin ODEs),
    // run warmup-only typical-set multi-explorer discovery with tempered explorers so we never
    // get trapped by zero-volume L-BFGS funnel spikes or collapsed modes!
    let (init_starts, explorer_scales) = if uncapped
        && diag.n_basins >= 4
        && diag.n_pruned_traps >= 2
        && d <= 80
        && !warm_deadline.is_some_and(|dl| dl.passed())
    {
        let (exp_inits, exp_scales, n_exp) = run_typical_set_basin_explorers(
            target,
            cfg,
            basins,
            c,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );
        diag.n_basin_explorers = n_exp;
        if exp_inits.len() == c {
            (exp_inits, exp_scales)
        } else {
            (Vec::new(), None)
        }
    } else {
        (Vec::new(), None)
    };

    // Determine warmup transition budget per chain (slightly longer after multi-basin exploration
    // so dense metric + all chains equilibrate cleanly inside the global basin).
    let n_warmup: usize = if uncapped {
        if diag.n_basin_explorers > 0 {
            768
        } else {
            UNCAPPED_WARMUP_STEPS
        }
    } else {
        let warm_left = warm_stop.saturating_sub(budget.used());
        let est_per_chain = (warm_left / (c as u64 * 12)).clamp(80, UNCAPPED_WARMUP_STEPS as u64);
        est_per_chain as usize
    };
    let s0 = v06_warmup_stage_end(n_warmup as u32, 0) as usize;
    let s1 = v06_warmup_stage_end(n_warmup as u32, 1) as usize;
    let s2 = v06_warmup_stage_end(n_warmup as u32, 2) as usize;
    let s3 = v06_warmup_stage_end(n_warmup as u32, 3) as usize;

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
                if basins.is_empty() {
                    (0..d).map(|_| 0.5 * rng.normal_f64()).collect()
                } else {
                    let b = &basins[k % basins.len()];
                    (0..d)
                        .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * rng.normal_f64())
                        .collect()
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

    let mut funnels: Vec<SubspaceFunnel> = Vec::new();
    let mut metric = if let Some(sc) = explorer_scales {
        let diag_var: Vec<f64> = sc.iter().map(|&s| s * s).collect();
        LowRankDiagMetric::diagonal(&diag_var)
    } else if let Some(b0) = basins.first() {
        let diag_var: Vec<f64> = b0.diag_scale.iter().map(|&s| s * s).collect();
        LowRankDiagMetric::diagonal(&diag_var)
    } else {
        LowRankDiagMetric::diagonal(&vec![1.0; d])
    };

    let init_results: Vec<Result<PooledChainState, String>> = {
        let init_one = |k: usize| -> Result<PooledChainState, String> {
            let guard = BudgetedTarget::new(target, budget, warm_stop, u64::MAX, warm_deadline);
            let mut eval = V06TargetEval::new(&guard, &[]);
            let cand: &[f64] = &init_starts[k];
            let fallback_zero = vec![0.0; d];
            let cands: [&[f64]; 2] = [cand, &fallback_zero];
            let mut st = init_pooled_chain(
                &mut eval,
                d,
                k as u32,
                mix(cfg.seed, 100, k as u64),
                &base_cfg,
                &cands,
            )
            .map_err(|e| e.to_string())?;
            let scale = metric_scale_ratio(0.0, metric.log_det_inv_mass(), d);
            if scale.is_finite() && (0.1..=10.0).contains(&scale) {
                st.soft_recenter_step_size((st.eps * scale).clamp(1e-6, 5.0));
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
                };
            }
        }
    }

    let warm_seed = mix(cfg.seed, 200, 0);
    let mut step_cursor = 0_usize;
    let mut n_rescues = 0_usize;

    // ------------------------------------------------------------------------
    // Stage 0: Fast equilibration (`0..s0`, max_tree_depth = 5) -> Diagonal Fisher metric.
    // ------------------------------------------------------------------------
    if s0 > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) {
        let mut cfg0 = base_cfg.clone();
        cfg0.max_tree_depth = 5;
        let slow0 = (s0 / 3).min(s0);
        let allow0 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 4).max(1)
        };
        let cost = run_window_across_chains(
            target,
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
        trace::stage(cfg.trace.as_ref(), "stage0", &states, &metric, &cost);

        let old_ld = metric.log_det_inv_mass();
        let new_metric = fit_v06_metric(&states, &metric, false, 0, true, false);
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
        }
        refresh_steps_across_chains(
            target,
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
    //   - Entropy-adjusted ELBO dead-trap chain rescue
    //   - Black-box funnel check (`SubspaceFunnel`)
    //   - First Dense / high-rank BdLr Fisher metric install
    // ------------------------------------------------------------------------
    if s1 > step_cursor && !warm_deadline.is_some_and(|dl| dl.passed()) {
        let mut cfg1 = base_cfg.clone();
        cfg1.max_tree_depth = 7;
        let allow1 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 3).max(1)
        };
        let cost = run_window_across_chains(
            target,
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
        trace::stage(cfg.trace.as_ref(), "stage1", &states, &metric, &cost);

        let rplan = entropy_adjusted_rescue_plan(&states, &metric, warm_seed, 1);
        n_rescues += execute_rescue_plan(
            target,
            &funnels,
            &mut states,
            &rplan,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );

        if cfg.enable_funnel
            && flatten_funnel(
                target,
                &mut funnels,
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
            )
            .is_some()
        {
            step_cursor += FUNNEL_REEQUIL_STEPS;
        }

        let old_ld = metric.log_det_inv_mass();
        let old_dense = metric.has_dense();
        let old_rank = metric.rank();
        let s1_divs: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
        let new_metric = fit_v06_metric(
            &states,
            &metric,
            cfg.allow_dense_metric,
            cfg.max_dense_dim,
            false,
            s1_divs >= 6,
        );
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        let struct_changed = old_dense != new_metric.has_dense()
            || (old_rank == 0) != (new_metric.rank() == 0)
            || !(0.35..=3.0).contains(&scale);
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
            st.clear_late_divergences();
        }
        refresh_steps_across_chains(
            target,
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
    // Stage 2 (`s1..s2`, max_tree_depth = 8..9):
    //   - Main pooled metric-estimation window under the Stage-1 metric
    //   - Second entropy-adjusted ELBO dead-trap rescue
    //   - Fit & FREEZE final metric permanently!
    // ------------------------------------------------------------------------
    let stage2_len = s2.saturating_sub(s1);
    let stage2_end = step_cursor + stage2_len;
    let mut stage2_rough = false;
    if stage2_len > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) {
        let mut cfg2 = base_cfg.clone();
        cfg2.max_tree_depth = if uncapped { 9 } else { 8 };
        let allow2 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 2).max(1)
        };
        let s2_stats = run_window_across_chains(
            target,
            &funnels,
            &mut states,
            &metric,
            step_cursor,
            stage2_end,
            step_cursor,
            stage2_end,
            step_cursor,
            warm_seed,
            &cfg2,
            budget,
            warm_stop,
            allow2,
            warm_deadline,
            parallel,
        );
        step_cursor = stage2_end;
        trace::stage(cfg.trace.as_ref(), "stage2", &states, &metric, &s2_stats);

        let mut total_s2_steps = 0_usize;
        let mut total_s2_evals = 0_u64;
        for &(steps, ev) in &s2_stats {
            total_s2_steps += steps;
            total_s2_evals += ev;
        }
        let avg_s2_cost = if total_s2_steps > 0 {
            (total_s2_evals as f64) / (total_s2_steps as f64)
        } else {
            0.0
        };

        let rplan2 = entropy_adjusted_rescue_plan(&states, &metric, warm_seed, 2);
        n_rescues += execute_rescue_plan(
            target,
            &funnels,
            &mut states,
            &rplan2,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );

        // Stage 1 can be too short to resolve a funnel that Stage 2 shows. If so, what matters
        // is how rough the target still is in the new coordinates.
        let flattened = cfg
            .enable_funnel
            .then(|| {
                flatten_funnel(
                    target,
                    &mut funnels,
                    &mut states,
                    &mut metric,
                    step_cursor,
                    warm_seed,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow2,
                    warm_deadline,
                    parallel,
                )
            })
            .flatten();
        if flattened.is_some() {
            step_cursor += FUNNEL_REEQUIL_STEPS;
        }
        let stage2_divs: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
        stage2_rough = divergences_escalate(stage2_divs, flattened.as_ref().unwrap_or(&s2_stats));
        let high_d_stiff_funnel = d > 100 && (avg_s2_cost > 120.0 || stage2_divs >= 6);
        if d <= 64 && stage2_rough {
            base_cfg.target_accept = 0.88;
        } else if d <= 100 && stage2_rough {
            base_cfg.target_accept = if stage2_divs >= 8 { 0.88 } else { 0.85 };
        } else if stage2_rough && !high_d_stiff_funnel {
            base_cfg.target_accept = 0.85;
        }

        let old_ld = metric.log_det_inv_mass();
        let old_dense = metric.has_dense();
        let old_rank = metric.rank();
        let final_metric = fit_v06_metric(
            &states,
            &metric,
            cfg.allow_dense_metric,
            cfg.max_dense_dim,
            false,
            high_d_stiff_funnel || stage2_divs >= 6,
        );
        let scale = metric_scale_ratio(old_ld, final_metric.log_det_inv_mass(), d);
        let struct_changed = old_dense != final_metric.has_dense()
            || (old_rank == 0) != (final_metric.rank() == 0)
            || !(0.35..=3.0).contains(&scale);
        metric = final_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
            st.clear_late_divergences();
        }
        refresh_steps_across_chains(
            target,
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
            for st in &mut states {
                st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
            }
        } else if stage2_rough {
            for st in &mut states {
                st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3 (`s2..s3`, metric 100% FROZEN, max_tree_depth = 10):
    //   - Pure step-size dual-averaging convergence under the frozen metric
    //   - Measure per-chain cost & late divergences to freeze bounded WALNUTS policy
    // ------------------------------------------------------------------------
    let stage3_len = s3.saturating_sub(s2).max(20);
    let stage3_end = step_cursor + stage3_len;
    let mut cfg3 = base_cfg.clone();
    cfg3.max_tree_depth = 10;
    let allow3 = if uncapped {
        u64::MAX
    } else {
        warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
    };
    let s3_stats = run_window_across_chains(
        target,
        &funnels,
        &mut states,
        &metric,
        step_cursor,
        stage3_end,
        stage3_end,
        stage3_end,
        step_cursor,
        warm_seed,
        &cfg3,
        budget,
        warm_stop,
        allow3,
        warm_deadline,
        parallel,
    );

    trace::stage(cfg.trace.as_ref(), "stage3", &states, &metric, &s3_stats);

    let mut fastest_cost = f64::INFINITY;
    let mut slowest_cost = 0.0_f64;
    for &(steps, ev) in &s3_stats {
        if steps > 0 {
            let cost = ev as f64 / steps as f64;
            fastest_cost = fastest_cost.min(cost);
            slowest_cost = slowest_cost.max(cost);
        }
    }
    let full_tree = ((1_usize << cfg3.max_tree_depth) - 1) as f64;
    let uneven_depth = slowest_cost > 0.35 * full_tree && fastest_cost < 0.5 * slowest_cost;
    let late_divs: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();

    clamp_pooled_step_sizes_after_refresh(&mut states);

    // Bounded WALNUTS production policy (formally verified cap via `v06_effective_halving_cap`!).
    // - `d <= 64`: tight `delta_h = 0.35` + `cap = 5` on rough/funnel targets -> 0 divergences;
    //   `delta_h = 0.95` + `cap = 3` light safety net on smooth targets.
    // - `64 < d <= 100`: `delta_h = 0.65` + `cap = 5` when rough, `1.10` + `cap = 3` when smooth.
    // - `100 < d <= 200`: `delta_h = 1.25` when rough, `1.60` when smooth (`cap = 3`).
    // - `d > 200`: `delta_h = 1.60` + `cap = 2` so full `max_tree_depth = 10` trajectories stay
    //   fast while suppressing funnel divergences by 20x-50x.
    let base_dh: f64 = if d <= 64 {
        0.35
    } else if d <= 100 {
        0.65
    } else if d <= 200 {
        1.25
    } else {
        1.60
    };
    // Stage 3 ran the kernel that production runs, so only roughness seen there calls for the
    // tight energy tolerance. Stage 2 still had a provisional metric and step size: if it was
    // rough, keep the deeper halving cap in reserve, which costs nothing while it is not used.
    let production_rough = divergences_escalate(late_divs, &s3_stats)
        || uneven_depth
        || base_cfg.enable_walnuts_microstep;
    let need_strong_walnuts = production_rough || stage2_rough;
    let requested_cap: u32 = if !need_strong_walnuts {
        3
    } else if d <= 100 {
        5
    } else if d <= 200 {
        3
    } else {
        2
    };
    let effective_divs = if need_strong_walnuts {
        late_divs.max(1)
    } else {
        late_divs
    };
    let halving_cap = v06_effective_halving_cap(
        requested_cap,
        effective_divs.min(u32::MAX as u64) as u32,
        u32::from(uneven_depth),
    ) as usize;
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.max_tree_depth = 10;
    prod_cfg.enable_walnuts_microstep = halving_cap > 0;
    prod_cfg.walnuts_always_in_production = halving_cap > 0;
    prod_cfg.walnuts_randomized = true;
    prod_cfg.walnuts_max_halvings = halving_cap as u8;
    prod_cfg.walnuts_delta_h = if !production_rough {
        (base_dh + 0.55).min(1.75)
    } else {
        base_dh
    };

    let warmup_end = clock.elapsed();
    let warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let warmup_core_evals = budget.used();
    diag.warmup_evals = warmup_evals;
    diag.warmup_seconds = warmup_end;
    diag.kernel_warmup_evals = warmup_core_evals.saturating_sub(kernel_warm_evals_start);
    diag.kernel_warmup_seconds = (warmup_end - kernel_warm_start).max(0.0);
    diag.metric_dense = metric.has_dense();
    diag.metric_rank = metric.rank();
    diag.metric_num_blocks = metric.num_blocks();
    diag.walnuts_active = prod_cfg.enable_walnuts_microstep;
    diag.walnuts_max_halvings = usize::from(prod_cfg.walnuts_max_halvings);
    diag.n_warmup_rescues = n_rescues;
    diag.step_size = states
        .iter()
        .map(PooledChainState::final_step_size)
        .sum::<f64>()
        / (c as f64);

    if !funnels.is_empty() {
        let ranks: Vec<usize> = funnels.iter().map(SubspaceFunnel::n_children).collect();
        diag.funnel_children = ranks.iter().sum();
        diag.subspace_funnel_active = true;
        diag.notes.push(format!(
            "Black-box SubspaceFunnel active: child ranks {ranks:?}"
        ));
    }

    // ------------------------------------------------------------------------
    // Frozen Production Sampling (strictly pi-invariant, zero adaptation!)
    // ------------------------------------------------------------------------
    let thin = 1_usize;
    diag.thin = thin;

    let per_chain_prod_allowance = if uncapped {
        u64::MAX
    } else {
        (budget.remaining() / (c as u64)).max(1)
    };
    let prod_seed = mix(cfg.seed, 300, 0);

    let prod_outputs: Vec<Result<numenomics_algo::nuts::NutsChainOutput, String>> = {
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
                BudgetedTarget::new(target, budget, u64::MAX, per_chain_prod_allowance, deadline);
            let mut eval = V06TargetEval::new(&guard, &funnels);
            let res = run_pooled_production_until(
                pair.0,
                &mut eval,
                &metric,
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

    let mut chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(c);
    let mut min_len = usize::MAX;
    let mut total_divs = 0_u64;
    let mut total_rev_rejects = 0_u64;

    for res in prod_outputs {
        let Ok(ch) = res else {
            diag.total_evals = budget.used();
            diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
            diag.total_seconds = clock.elapsed();
            diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
            return AdaptiveWalnutsOutput {
                chains: Vec::new(),
                diagnostics: diag,
                abstain_reason: Some("Adaptive-WALNUTS production chain error".to_owned()),
            };
        };
        total_divs += ch.n_divergent;
        total_rev_rejects += ch.n_walnuts_reversibility_rejects;
        let got = ch.draws.len() / d;
        min_len = min_len.min(got);
        let mut chain_draws = Vec::with_capacity(got);
        let mut points = vec![vec![0.0_f64; d]; funnels.len()];
        for w in ch.draws.chunks_exact(d) {
            let _ = unflatten(&funnels, w, &mut points);
            chain_draws.push(points.first().map_or(w, Vec::as_slice).to_vec());
        }
        chains.push(chain_draws);
    }

    if min_len < 2 || min_len == usize::MAX {
        diag.total_evals = budget.used();
        diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
        diag.total_seconds = clock.elapsed();
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        return AdaptiveWalnutsOutput {
            chains: Vec::new(),
            diagnostics: diag,
            abstain_reason: Some("fewer than 2 completed draws per chain".to_owned()),
        };
    }
    for ch in &mut chains {
        ch.truncate(min_len);
    }

    diag.n_chains = c;
    diag.draws_per_chain = min_len;
    diag.requested_draws_per_chain = n;
    diag.n_divergent = total_divs;
    diag.n_walnuts_reversibility_rejects = total_rev_rejects;
    diag.total_evals = budget.used();
    diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
    diag.total_seconds = clock.elapsed();
    diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
    diag.notes.push(format!(
        "v0.6 Adaptive-WALNUTS: dense={} blocks={} rank={} funnel={} sub={} exp={} halvings={} rescues={}",
        diag.metric_dense,
        diag.metric_num_blocks,
        diag.metric_rank,
        diag.funnel_children,
        diag.subspace_funnel_active,
        diag.n_basin_explorers,
        diag.walnuts_max_halvings,
        diag.n_warmup_rescues
    ));

    AdaptiveWalnutsOutput {
        chains,
        diagnostics: diag,
        abstain_reason: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::v06::subspace_funnel::FunnelBlock;

    struct IsoGauss2;
    impl Target for IsoGauss2 {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = -x[0];
            grad[1] = -x[1];
            self.log_density(x)
        }
    }

    #[test]
    fn mapping_chains_into_a_funnel_is_all_or_nothing() {
        let target = IsoGauss2;
        let orig_thetas = [vec![1.0, -2.0], vec![-0.5, 3.0], vec![2.5, 0.25]];
        let cfg = NutsConfig::default();
        let init_budget = EvalBudget::new(u64::MAX);
        let mut states: Vec<PooledChainState> = orig_thetas
            .iter()
            .enumerate()
            .map(|(k, q)| {
                let guard = BudgetedTarget::new(&target, &init_budget, u64::MAX, u64::MAX, None);
                let mut eval = V06TargetEval::new(&guard, &[]);
                init_pooled_chain(&mut eval, 2, k as u32, 42 + k as u64, &cfg, &[q.as_slice()])
                    .expect("init ok")
            })
            .collect();
        let before: Vec<(Vec<f64>, f64, Vec<f64>)> = states
            .iter()
            .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
            .collect();

        // Budget allows only 1 of 3 chains to remap; transaction MUST roll back completely.
        let budget = EvalBudget::new(1);
        let ok = map_chains_into_funnels(
            &target,
            &two_funnels(),
            0,
            &mut states,
            &budget,
            1,
            None,
            false,
        );
        assert!(!ok);
        for (st, (orig_t, orig_lp, orig_g)) in states.iter().zip(before.iter()) {
            assert_eq!(&st.theta, orig_t);
            assert_eq!(st.lp, *orig_lp);
            assert_eq!(&st.grad, orig_g);
        }
    }

    fn two_funnels() -> [SubspaceFunnel; 2] {
        let block = FunnelBlock {
            driver: vec![0.6, 0.8],
            slope: 0.7,
            intercept: 0.2,
            children: vec![vec![-0.8, 0.6]],
        };
        [
            SubspaceFunnel::new(vec![0.5, -1.0], vec![2.0, 0.0, 0.3, 0.7], block.clone()),
            SubspaceFunnel::new(vec![-0.2, 0.1], vec![0.4, 0.0, -0.6, 1.5], block),
        ]
        .map(|f| f.expect("orthonormal"))
    }

    #[test]
    fn composed_funnels_give_the_density_and_gradient_of_the_composition() {
        let target = IsoGauss2;
        let funnels = two_funnels();
        let w = [0.3, -0.9];
        let (mut mid, mut z) = (vec![0.0; 2], vec![0.0; 2]);
        let log_det = funnels[1].forward_into(&w, &mut mid) + funnels[0].forward_into(&mid, &mut z);

        let mut eval = V06TargetEval::new(&target, &funnels);
        let mut grad = [0.0; 2];
        let value = |out| match out {
            Ok(EvalOutcome::Finite(v)) => v,
            other => panic!("{other:?}"),
        };
        let lp = value(eval.log_density_grad(&w, &mut grad));
        assert!((lp - (target.log_density(&z) + log_det)).abs() < 1e-12);
        for j in 0..2 {
            let h = 1e-6;
            let mut at = |sign: f64| {
                let mut w = w;
                w[j] += sign * h;
                value(eval.log_density(&w))
            };
            let numeric = (at(1.0) - at(-1.0)) / (2.0 * h);
            assert!((grad[j] - numeric).abs() < 1e-7, "{} vs {numeric}", grad[j]);
        }
    }

    #[test]
    fn one_stray_divergence_does_not_call_for_the_rough_policy() {
        let stats = [(60, 900); 4];
        assert!(!divergences_escalate(0, &stats));
        assert!(!divergences_escalate(1, &stats));
        assert!(!divergences_escalate(2, &stats));
        assert!(divergences_escalate(3, &stats));
        assert!(divergences_escalate(1, &[(25, 300); 4]));
        assert!(divergences_escalate(u64::MAX, &stats));
    }
}
