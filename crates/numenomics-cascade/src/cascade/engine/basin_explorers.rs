//! Warmup-only search for the basins that carry the posterior mass, and the rescue of chains
//! that sit in one that does not.
//!
//! [`explore_basins`] runs a tournament. Short chains start from tempered, dispersed and
//! scouted positions; those that explore the same basin form a group; each basin is
//! weighed by [`basin_evidence`]; negligible ones drop out; and the others are explored
//! further until their masses settle the matter. The production chains are then spread over
//! the remaining basins in proportion to mass.
//!
//! [`rescue_plan`] applies the same test to the production chains between warmup stages.
//!
//! # Draw-selection boundary (`Numenomics/pudding#181`)
//!
//! - **Pre-evaluation grouping and fresh evaluation batches:** [`Tournament::weigh`] and
//!   [`rescue_plan`] run `align_chains` / `group_chains` strictly on pre-evaluation draws
//!   (`group_draws` or the fixed grouping prefix in `rescue_plan`), never on the evaluation draws
//!   scored by [`basin_evidence::log_mass`]. Whenever Stage A escalates to Stage B or any round
//!   `round >= 1` refits pooled metrics, the previously evaluated `draws`/`levels` are promoted
//!   into `group_draws`/`group_levels` and cleared before collecting a brand-new post-selection
//!   evaluation batch; unchanged `rest` basins (exact same sorted explorer lane set) carry over
//!   their cached [`LogMass`], while any stale `rest` member whose group split or merged is
//!   promoted and refreshed with fresh evaluation draws before `log_mass` runs.
//! - **Certified upper bounds:** multi-chain basins (`>= 2` independent chains) are weighed by
//!   cross-chain split cross-fitting (`DependentBasinEvidence.splitChainCrossFit_from_prod_evalue`,
//!   `upperBet_one_valid`). Single-explorer basins with a prior-phase frozen Phase-0 `scout`
//!   Student-`t` reference are weighed under `pilotFrozen_from_prod_evalue` with an exact
//!   Bonferroni union bound over `n_pilot_choices` pre-frozen scout references; symmetry alignment
//!   preserves exact linear equivariance (`P L Lᵀ Pᵀ`) and fails closed (`upper = f64::INFINITY`)
//!   if transformed Cholesky fails, with zero data-dependent diagonal fallback. Single-chain basins
//!   without a valid frozen pilot receive `upper = f64::INFINITY` and are never dropped.
//! - **Remaining assumptions outside `pudding#181`:** exact `MarginalSample`,
//!   `splitChainCrossFit_from_prod_evalue`, and `pilotFrozen_from_prod_evalue` guarantees require
//!   that chains have mixed to their basin's stationary law (past initialization and past any
//!   transient serial correlation with their own chain's pre-evaluation grouping prefix), that
//!   distinct chains remain mutually independent across parity folds, that the evaluated folds
//!   satisfy the basin's weighted bridge identity (`MarginalSample.bridge`), and that each call
//!   bounds a single decision (sequential rounds are not jointly union-bounded). Neither routine
//!   can weigh a basin that no chain entered ([`BasinReport::undiscovered`] estimates that risk).
//!
//! Where the density has a [`CoordinateSymmetry`], every basin has copies of equal mass, and
//! explorers are moved into one of them before they are compared. Otherwise the tournament would
//! weigh each copy as if it were a basin, and leave the chains in different ones.
//!
//! [`basin_evidence`]: super::basin_evidence

use numenomics_algo::nuts::{
    LowRankDiagMetric, MetricAdaptation, NutsConfig, PooledChainState,
    adjust_step_size_after_metric_update, chain_local_fisher_scales,
    fit_fisher_diagonal_from_history, init_pooled_chain_with_metric, metric_scale_ratio,
    rescue_plan_for_barrier, run_pooled_warmup_window_until,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;

use super::adaptive_walnuts::{
    CascadeTargetEval, clamp_relative_scales, fit_structured_metric, mix,
};
use super::basin_evidence::{
    CONNECTED_DROP_NATS, Chain, LogMass, MAX_REFERENCE_DOF, align_chains, assign_chains, centre,
    draws_to_weigh, group_chains, is_calibrated_mass, keeps_basin, log_mass,
    log_mass_frozen_t_pilot, needs_draws, negligible, path_height, settled_from,
};
use super::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use super::pair_search::pair_search;
use super::scout::DiscoveredBasin;
use super::warmup_split::WarmupWindow;
use crate::cascade::plan::{BudgetedTarget, EvalBudget};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::Target;

/// Largest dimension for which basins are explored unconditionally: weighing one takes about
/// `d² / 10` draws.
pub(super) const MAX_EXPLORED_DIM: usize = 80;

/// Extended dimension cap for basin exploration strictly when Phase-0 scout flags
/// multimodality (so unimodal high-D targets in `(MAX_EXPLORED_DIM, 128]` pay zero
/// basin-exploration overhead).
pub(super) const MAX_MULTIMODAL_EXPLORED_DIM: usize = 128;

/// Explorers that start tempered, to leave the traps closest to the origin.
const N_TEMPERED: usize = 6;
/// Explorers that start from tempered or from dispersed positions. The untempered ones start from a
/// [`pair_search`] each if there is a sign that plain starts miss a mode: no scout start converged, or
/// the screen found several basins.
const N_DISPERSED: usize = 12;
/// Dispersed explorer indices run in the Stage-A progressive screen (including both broad probes
/// `0` and `N_TEMPERED`, plus one tempered and one untempered local-scale probe). The remaining
/// indices are launched on escalation.
const STAGE_A_DISPERSED: [usize; 4] = [0, 3, 6, 7];
/// Explorers that start at a scouted basin.
pub(super) const MAX_SCOUTED: usize = 8;
/// Transitions of the first round that find the typical set, settle under the local diagonal
/// metric, screen, and follow.
const APPROACH_STEPS: usize = 35;
const SCREEN_APPROACH_STEPS: usize = 24;
const SCREEN_SETTLE_STEPS: usize = 16;
const SCREEN_FOLLOW_STEPS: usize = 28;
const FIRST_ROUND_STEPS: usize = 90;
/// Rounds that explore basins further, each doubling the number of draws.
const MAX_FURTHER_ROUNDS: usize = 2;
/// Explorers that share the work of exploring one basin further. Each is bounded on its own, so
/// a few long chains tell more than many short ones.
const EXPLORERS_PER_BASIN: usize = 2;
/// Transitions after a change of metric that are not kept as draws.
const SETTLE_STEPS: usize = 20;
/// Pre-evaluation grouping prefix carved from a newly forked explorer in Rounds 1+.
const FORK_GROUP_PREFIX_STEPS: usize = 14;
/// Minimum moves/draws required to carve a pre-evaluation grouping prefix.
const MIN_GROUP_PREFIX_MOVES: usize = 4;
/// Maximum per-dimension squared whitened distance `||L⁻¹(c - μ)||² / d` permitted between an
/// explorer's pre-evaluation centre and a Phase-0 scout pilot reference.
const MAX_PILOT_WHITENED_DIST_SQ_PER_DIM: f64 = 16.0;
/// Transitions per window, no more than a chain's history holds.
const WINDOW_STEPS: usize = 128;

/// What the tournament found.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct BasinReport {
    /// Explorers run.
    pub(super) n_explorers: usize,
    /// Distinct basins that they ended in.
    pub(super) n_basins: usize,
    /// Basins dropped because they hold a negligible share of the mass.
    pub(super) n_negligible: usize,
    /// The budget ended the search before the bounds settled which basins hold the mass. What is
    /// reported here is what the last complete round showed.
    pub(super) cut_short: bool,
    /// Basins that a search cut short had not weighed, or not well enough. None of them was
    /// dropped.
    pub(super) n_undecided: usize,
    /// Basins that remained, but in which no chain starts, for want of chains or of mass.
    pub(super) n_without_chain: usize,
    /// Latest estimate of the log-mass gap between the heaviest basin and the next.
    pub(super) runner_up_gap: Option<f64>,
    /// Estimated bound on the probability that one more dispersed start would end in a basin
    /// not seen yet.
    pub(super) undiscovered: f64,
    /// Whether the tournament stopped early after Stage-A progressive screening confirmed a
    /// single surviving basin.
    pub(super) screened: bool,
    /// What each round cost and showed, for the trace.
    pub(super) rounds: Vec<Round>,
}

impl BasinReport {
    /// Distinct basins that remain after dropping those proven negligible.
    pub(super) fn n_surviving_basins(&self) -> usize {
        self.n_basins.saturating_sub(self.n_negligible)
    }
}

/// One round of the tournament.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Round {
    /// Evaluations spent on moving the explorers.
    pub(super) explore_evals: u64,
    /// Evaluations spent on telling basins apart and weighing them.
    pub(super) weigh_evals: u64,
    /// Explorers and log mass of each basin.
    pub(super) basins: Vec<(usize, Option<LogMass>)>,
}

impl Round {
    fn new(basins: &[Basin], explore_evals: u64, weigh_evals: u64) -> Self {
        Self {
            explore_evals,
            weigh_evals,
            basins: basins.iter().map(|b| (b.members.len(), b.mass)).collect(),
        }
    }
}

impl BasinReport {
    /// Count the basins, given how many dispersed starts ended in each. The first `n_negligible`
    /// were dropped.
    #[allow(clippy::cast_precision_loss)]
    fn count(&mut self, starts_by_basin: &[usize], n_negligible: usize) {
        self.n_negligible = n_negligible;
        self.n_basins = starts_by_basin.len();
        // For exchangeable starts, start `n + 1` reaches a new basin exactly if it ends up as the
        // only one there. The chance of that is the expected number of such starts among `n + 1`,
        // divided by `n + 1`, and one more start adds at most one to their number (Good-Turing,
        // `Cascade.Certificates.UndiscoveredBasins`).
        let singletons = starts_by_basin.iter().filter(|n| **n == 1).count();
        let n_starts: usize = starts_by_basin.iter().sum();
        self.undiscovered = (singletons + 1) as f64 / (n_starts + 1) as f64;
    }
}

impl std::fmt::Display for BasinReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.cut_short && self.n_basins == 0 {
            return write!(
                f,
                "Basin search: the budget ended it before any basin was weighed ({} explorers); \
                 the chains start in the basins of the scout",
                self.n_explorers
            );
        }
        write!(
            f,
            "Basin search: {} explorers ended in {} basin(s), {} of negligible mass",
            self.n_explorers, self.n_basins, self.n_negligible
        )?;
        if let Some(gap) = self.runner_up_gap {
            write!(f, ", next heaviest {gap:.1} nats below the heaviest")?;
        }
        if self.screened {
            write!(f, " (1 basin confirmed by progressive screen)")?;
        }
        write!(
            f,
            "; a further start would find a new basin with probability at most about {:.2}",
            self.undiscovered
        )?;
        if self.cut_short {
            write!(
                f,
                "; the budget ended the search with {} basin(s) undecided, none of which was \
                 dropped; no chain starts in {} of those that remain",
                self.n_undecided, self.n_without_chain
            )?;
        }
        Ok(())
    }
}

/// Where the production chains start.
#[derive(Clone, Debug)]
pub(super) struct BasinStarts {
    /// One position in the typical set per chain.
    pub(super) positions: Vec<Vec<f64>>,
    /// Metric fitted to the basin that most chains start in.
    pub(super) metric: LowRankDiagMetric,
    /// Median explorer step size rescaled to `metric`, if finite and positive.
    pub(super) step_size: Option<f64>,
}

/// `beta * log p(x) - (1 - beta) * ||x||² / 8`.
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

/// Prior-phase frozen Student-`t` reference constructed strictly from Phase-0 `scout`
/// (`DiscoveredBasin`) before any explorer chain runs (`pilotFrozen_from_prod_evalue`).
#[derive(Clone)]
struct ScoutPilotRef {
    mean: Vec<f64>,
    chol: Vec<f64>,
}

/// Binding of a pre-frozen Phase-0 scout reference to an [`Explorer`].
///
/// [`Self::FailedAlignment`] is fail-closed: if transforming a bound scout reference under a
/// coordinate symmetry fails numerically, we never substitute a diagonal fallback or re-match
/// against `scout_pilots` (`upper = f64::INFINITY`).
#[derive(Clone)]
enum PilotBinding {
    Unbound,
    Bound(ScoutPilotRef),
    FailedAlignment,
}

impl ScoutPilotRef {
    fn from_scouted(basin: &DiscoveredBasin, clamped_scale: &[f64]) -> Option<Self> {
        let d = basin.mode.len();
        if d == 0
            || clamped_scale.len() != d
            || !basin.mode.iter().all(|v| v.is_finite())
            || !clamped_scale.iter().all(|v| v.is_finite() && *v > 0.0)
        {
            return None;
        }
        let chol = if let Some(local) = basin.local_chol.as_ref()
            && local.len() == d * d
            && local.iter().all(|v| v.is_finite())
            && (0..d).all(|i| local[i * d + i] > 0.0)
        {
            local.clone()
        } else {
            Self::diag_chol(clamped_scale)
        };
        Some(Self {
            mean: basin.mode.clone(),
            chol,
        })
    }

    fn diag_chol(scales: &[f64]) -> Vec<f64> {
        let d = scales.len();
        let mut chol = vec![0.0_f64; d * d];
        for (i, &s) in scales.iter().enumerate() {
            chol[i * d + i] = s;
        }
        chol
    }

    /// Apply exact linear equivariance `x -> P x` (`mean -> P mean`, `L Lᵀ -> P L Lᵀ Pᵀ`).
    ///
    /// Returns `false` (fail-closed, zero diagonal fallback) if `P L Lᵀ Pᵀ` fails numerical
    /// Cholesky factorization or produces non-finite / non-positive diagonal entries.
    fn apply_symmetry(&mut self, g: &SignedPermutation) -> bool {
        let d = self.mean.len();
        if self.chol.len() != d * d {
            return false;
        }
        let new_mean = g.apply(&self.mean);
        if !new_mean.iter().all(|v| v.is_finite()) {
            return false;
        }
        let mut cov = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..=i {
                let mut sum = 0.0_f64;
                for k in 0..=j {
                    sum += self.chol[i * d + k] * self.chol[j * d + k];
                }
                cov[i * d + j] = sum;
                cov[j * d + i] = sum;
            }
        }
        let mut moved = vec![0.0_f64; d * d];
        let mut col = vec![0.0_f64; d];
        for j in 0..d {
            for i in 0..d {
                col[i] = cov[i * d + j];
            }
            let pcol = g.apply(&col);
            for i in 0..d {
                moved[i * d + j] = pcol[i];
            }
        }
        let mut permuted_cov = vec![0.0_f64; d * d];
        let mut row = vec![0.0_f64; d];
        for i in 0..d {
            row.copy_from_slice(&moved[i * d..(i + 1) * d]);
            let prow = g.apply(&row);
            permuted_cov[i * d..(i + 1) * d].copy_from_slice(&prow);
        }
        if numenomics_ir::linalg::cholesky_f64(&mut permuted_cov, d).is_err()
            || !permuted_cov.iter().all(|v| v.is_finite())
            || !(0..d).all(|i| permuted_cov[i * d + i] > 0.0)
        {
            return false;
        }
        self.mean = new_mean;
        self.chol = permuted_cov;
        true
    }

    /// Compute `||L⁻¹(c - μ)||² / d`, failing closed (`None`) if dimensions mismatch, `L` is
    /// absent/singular/non-positive on the diagonal, or any entry is non-finite.
    #[allow(clippy::cast_precision_loss)]
    fn whitened_dist_sq_per_dim(&self, c: &[f64]) -> Option<f64> {
        let d = c.len();
        if d == 0 || self.mean.len() != d || self.chol.len() != d * d {
            return None;
        }
        if !c.iter().all(|v| v.is_finite())
            || !self.mean.iter().all(|v| v.is_finite())
            || !self.chol.iter().all(|v| v.is_finite())
        {
            return None;
        }
        for i in 0..d {
            let diag = self.chol[i * d + i];
            if !(diag.is_finite() && diag > 0.0) {
                return None;
            }
        }
        let mut z: Vec<f64> = c.iter().zip(&self.mean).map(|(a, b)| a - b).collect();
        crate::linalg::solve_lower(&self.chol, d, &mut z);
        if !z.iter().all(|v| v.is_finite()) {
            return None;
        }
        let dist_sq_per_dim = numenomics_core::simd::dot(&z, &z) / (d as f64);
        dist_sq_per_dim.is_finite().then_some(dist_sq_per_dim)
    }
}

/// Cached mass from a prior `weigh` call, keyed by the exact sorted `explorer.lane` set and
/// `n_basins` count that produced it so splits, merges, or stricter `n_basins` Bonferroni levels
/// never inherit a stale basin's mass.
#[derive(Clone, Debug, PartialEq)]
struct CachedBasinMass {
    lanes: Vec<u64>,
    n_basins: usize,
    mass: Option<LogMass>,
}

/// A short chain and its draws that count.
struct Explorer {
    lane: u64,
    state: PooledChainState,
    /// Diagonal and log determinant of the inverse mass that its step size belongs to.
    inv_mass: Vec<f64>,
    log_det_inv_mass: f64,
    /// Pre-evaluation draws/levels used exclusively by `align_chains` and `group_chains`,
    /// strictly disjoint from the post-grouping evaluation draws in `draws`/`levels`.
    group_draws: Vec<Vec<f64>>,
    group_levels: Vec<f64>,
    /// Post-grouping evaluation draws scored by `basin_evidence`.
    draws: Vec<Vec<f64>>,
    grads: Vec<Vec<f64>>,
    /// Log-density of each evaluation draw.
    levels: Vec<f64>,
    /// How often its older half was dropped.
    cuts: u32,
    /// Dispersed starts that ended where this one did, itself included.
    starts: usize,
    /// Whether this explorer was forked from a parent explorer inside Rounds 1+ (sharing the
    /// parent's metric/initialization history). Fork-derived cross-fit evidence is pinned to
    /// `upper = f64::INFINITY` (honestly uncertified for `negligible()` dropping under
    /// `splitChainCrossFit_from_prod_evalue`), while still supplying accurate mass estimates for
    /// `assign_chains`.
    from_fork: bool,
    /// Optional Phase-0 scout reference frozen prior to launching this explorer.
    scout_pilot: PilotBinding,
    /// Cumulative coordinate symmetry applied to this explorer during `align`.
    align_moves: Vec<SignedPermutation>,
    /// Monotonic counter incremented each time this explorer collects a fresh post-selection
    /// evaluation batch (enforces zero adaptive reuse across Stage A→B and rounds >= 1).
    eval_batch_id: u64,
    /// Cached mass from the last `weigh` call if this explorer's draws have already been weighed.
    cached_mass: Option<CachedBasinMass>,
}

impl Explorer {
    fn group_chain(&self) -> Chain<'_> {
        Chain {
            draws: &self.group_draws,
            levels: &self.group_levels,
            cuts: 0,
        }
    }

    fn chain(&self) -> Chain<'_> {
        Chain {
            draws: &self.draws,
            levels: &self.levels,
            cuts: self.cuts,
        }
    }

    /// Move previously evaluated draws into the pre-evaluation grouping prefix and clear
    /// `draws`/`grads`/`levels`/`cuts` before collecting a fresh post-selection evaluation batch.
    fn promote_draws_to_group_prefix(&mut self) {
        if !self.draws.is_empty() && self.draws.len() == self.levels.len() {
            self.group_draws = std::mem::take(&mut self.draws);
            self.group_levels = std::mem::take(&mut self.levels);
        } else {
            self.draws.clear();
            self.levels.clear();
        }
        self.grads.clear();
        self.cuts = 0;
        self.eval_batch_id += 1;
        self.cached_mass = None;
    }
}

/// The target under the warmup budget, with what every explorer shares.
struct Tournament<'a, T: Target + Sync> {
    target: &'a T,
    seed: u64,
    budget: &'a EvalBudget,
    window: WarmupWindow,
    parallel: bool,
    nuts: NutsConfig,
    symmetry: Option<&'a CoordinateSymmetry>,
    /// Frozen Phase-0 scout Student-`t` references built strictly before any explorer runs.
    scout_pilots: Vec<ScoutPilotRef>,
}

impl<T: Target + Sync> Tournament<'_, T> {
    fn guard(&self) -> BudgetedTarget<'_> {
        BudgetedTarget::new(
            &self.target,
            self.budget,
            self.window.stop,
            u64::MAX,
            self.window.deadline,
        )
    }

    /// The search has spent its budget, so that the density reads as zero from here on.
    fn spent(&self) -> bool {
        self.window.over(self.budget)
    }

    fn map<R: Send>(&self, n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
        if self.parallel {
            par_map(n, f)
        } else {
            (0..n).map(f).collect()
        }
    }

    /// Start explorer `idx`: tempered steps if asked, then `approach_steps` followed by
    /// `settle_steps` settling transitions and `follow_steps` recorded transitions under the
    /// explorer's local diagonal Fisher metric. `None` if the chain does not move.
    #[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
    fn start(
        &self,
        idx: usize,
        position: Vec<f64>,
        tempered: bool,
        init_metric: &LowRankDiagMetric,
        broad_probe: bool,
        approach_steps: usize,
        settle_steps: usize,
        follow_steps: usize,
        scout_pilot: Option<ScoutPilotRef>,
    ) -> Option<Explorer> {
        const TEMPERED_STEPS: usize = 28;
        const MIN_MOVES: usize = 4;
        let d = self.target.dim();
        let lane = idx as u64;
        let guard = self.guard();
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; d]);
        let tempered_metric = if broad_probe { &unit } else { init_metric };
        let zero = vec![0.0; d];

        let mut position = position;
        if tempered {
            let warm = TemperedTarget {
                inner: &guard,
                beta: 0.25,
            };
            let mut eval = CascadeTargetEval::new(&warm, None, &[]);
            let seed = mix(self.seed, 555, lane);
            if let Ok(mut st) = init_pooled_chain_with_metric(
                &mut eval,
                d,
                idx as u32,
                seed,
                &self.nuts,
                &[&position, &zero],
                tempered_metric,
            ) {
                let _ = run_pooled_warmup_window_until(
                    &mut st,
                    &mut eval,
                    tempered_metric,
                    0,
                    TEMPERED_STEPS,
                    TEMPERED_STEPS,
                    TEMPERED_STEPS,
                    TEMPERED_STEPS,
                    seed,
                    &self.nuts,
                    |_, _| {},
                    || guard.exhausted(),
                );
                if st.theta.iter().all(|v| v.is_finite()) {
                    position = st.theta;
                }
            }
        }

        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let state = init_pooled_chain_with_metric(
            &mut eval,
            d,
            idx as u32,
            mix(self.seed, 556, lane),
            &self.nuts,
            &[&position, &zero],
            init_metric,
        )
        .ok()?;
        let mut explorer = Explorer {
            lane,
            state,
            inv_mass: init_metric.inv_mass_diag().to_vec(),
            log_det_inv_mass: init_metric.log_det_inv_mass(),
            group_draws: Vec::new(),
            group_levels: Vec::new(),
            draws: Vec::new(),
            grads: Vec::new(),
            levels: Vec::new(),
            cuts: 0,
            starts: usize::from(idx < N_DISPERSED),
            from_fork: false,
            scout_pilot: match scout_pilot {
                Some(p) => PilotBinding::Bound(p),
                None => PilotBinding::Unbound,
            },
            align_moves: Vec::new(),
            eval_batch_id: 0,
            cached_mass: None,
        };
        let record_from = (approach_steps / 3).min(10);
        let _ = run_pooled_warmup_window_until(
            &mut explorer.state,
            &mut eval,
            init_metric,
            0,
            approach_steps,
            record_from,
            approach_steps,
            approach_steps,
            mix(self.seed, 557, lane),
            &self.nuts,
            |_, _| {},
            || guard.exhausted(),
        );
        let scales = chain_local_fisher_scales(&explorer.state, d);
        let next_metric = match scales {
            Some(s) => LowRankDiagMetric::from_diag_scales(&s),
            None => init_metric.clone(),
        };
        self.explore(
            &mut explorer,
            lane,
            0,
            next_metric,
            settle_steps,
            follow_steps,
        );
        // Carve a fixed pre-evaluation grouping prefix from the start of the post-approach
        // draws so `align_chains` and `group_chains` inspect only settled draws that are
        // strictly prior to and memory-disjoint from the evaluation draws scored by `log_mass`.
        if explorer.draws.len() >= 2 * MIN_MOVES && explorer.draws.len() == explorer.levels.len() {
            let prefix_len = (explorer.draws.len() / 2).clamp(MIN_MOVES, 14);
            let eval_draws = explorer.draws.split_off(prefix_len);
            let eval_levels = explorer.levels.split_off(prefix_len);
            if explorer.grads.len() == prefix_len + eval_draws.len() {
                explorer.grads = explorer.grads.split_off(prefix_len);
            }
            explorer.group_draws = std::mem::replace(&mut explorer.draws, eval_draws);
            explorer.group_levels = std::mem::replace(&mut explorer.levels, eval_levels);
        }
        (explorer.state.window_moves >= MIN_MOVES
            && explorer.draws.len() >= MIN_MOVES
            && !explorer.group_draws.is_empty())
        .then_some(explorer)
    }

    /// Extend a Stage-A explorer with a fresh post-escalation batch under its already-adapted
    /// diagonal Fisher metric when Stage A escalates to Stage B.
    fn continue_first_round(&self, explorer: &mut Explorer, steps: usize) {
        let _ = self.continue_with_current_metric(explorer, 0, 0, steps);
    }

    /// Collect `steps` fresh draws under `explorer`'s current diagonal metric after `settle`
    /// unrecorded transitions using a round-keyed substream (`590 + round`) so refreshed stale
    /// members never reuse earlier RNG or evaluation draws.
    ///
    /// Returns `true` iff every warmup window succeeded without error, budget did not exhaust,
    /// and at least one fresh evaluation draw was recorded.
    fn continue_with_current_metric(
        &self,
        explorer: &mut Explorer,
        round: u64,
        settle: usize,
        steps: usize,
    ) -> bool {
        if steps == 0 {
            return !explorer.draws.is_empty();
        }
        let guard = self.guard();
        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let metric = LowRankDiagMetric::diagonal(&explorer.inv_mass);
        explorer.state.reset_adapter_after_reparam();
        let mut from = 0;
        while from < settle + steps {
            let to = if from < settle {
                settle
            } else {
                (from + WINDOW_STEPS).min(settle + steps)
            };
            let record_from = if from < settle { to } else { from };
            if run_pooled_warmup_window_until(
                &mut explorer.state,
                &mut eval,
                &metric,
                from,
                to,
                record_from,
                to,
                0,
                mix(self.seed, 590 + round, explorer.lane),
                &self.nuts,
                |_, _| {},
                || guard.exhausted(),
            )
            .is_err()
            {
                return false;
            }
            let (draws, grads) = explorer.state.adapter_histories();
            let lp_hist = explorer.state.adapter_lp_hist();
            if lp_hist.len() == draws.len() {
                explorer.levels.extend_from_slice(lp_hist);
            } else {
                let levels = draws.iter().map(|x| guard.log_density(x));
                explorer.levels.extend(levels);
            }
            explorer.draws.extend_from_slice(draws);
            explorer.grads.extend_from_slice(grads);
            if guard.exhausted() {
                return false;
            }
            if to < settle + steps {
                explorer.state.reset_adapter_after_reparam();
            }
            from = to;
        }
        !explorer.draws.is_empty() && explorer.draws.len() == explorer.levels.len()
    }

    /// Add `steps` draws under `metric`, after `settle` steps that adapt the step size to it.
    fn explore(
        &self,
        explorer: &mut Explorer,
        lane: u64,
        round: u64,
        metric: LowRankDiagMetric,
        settle: usize,
        steps: usize,
    ) {
        let d = self.target.dim();
        let guard = self.guard();
        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let state = &mut explorer.state;
        let seed = mix(self.seed, 558 + 2 * round, lane);
        let ratio = metric_scale_ratio(explorer.log_det_inv_mass, metric.log_det_inv_mass(), d);
        state.reset_adapter_after_reparam();
        let _ = adjust_step_size_after_metric_update(
            state,
            &mut eval,
            &metric,
            ratio,
            round > 0 || !(0.35..=3.0).contains(&ratio),
            seed,
            1 + round,
            &self.nuts,
        );
        explorer.inv_mass = metric.inv_mass_diag().to_vec();
        explorer.log_det_inv_mass = metric.log_det_inv_mass();
        let mut from = 0;
        while from < settle + steps {
            let to = if from < settle {
                settle
            } else {
                (from + WINDOW_STEPS).min(settle + steps)
            };
            // Only a window past the settling steps records its draws.
            let record_from = if from < settle { to } else { from };
            let _ = run_pooled_warmup_window_until(
                state,
                &mut eval,
                &metric,
                from,
                to,
                record_from,
                to,
                0,
                mix(self.seed, 559 + 2 * round, lane),
                &self.nuts,
                |_, _| {},
                || guard.exhausted(),
            );
            let (draws, grads) = state.adapter_histories();
            let lp_hist = state.adapter_lp_hist();
            // Symmetries keep them, so they are good for as long as the draws are.
            if lp_hist.len() == draws.len() {
                explorer.levels.extend_from_slice(lp_hist);
            } else {
                let levels = draws.iter().map(|x| guard.log_density(x));
                explorer.levels.extend(levels);
            }
            explorer.draws.extend_from_slice(draws);
            explorer.grads.extend_from_slice(grads);
            if guard.exhausted() {
                break;
            }
            // Keeps the move count of the last window for the caller.
            if to < settle + steps {
                state.reset_adapter_after_reparam();
            }
            from = to;
        }
    }

    /// Drop the draws that an explorer made before it settled.
    fn drop_burn_in_one(&self, explorer: &mut Explorer) {
        let (from, cuts) = settled_from(&explorer.levels, self.target.dim());
        explorer.draws.drain(..from);
        explorer.grads.drain(..from);
        explorer.levels.drain(..from);
        explorer.cuts += cuts;
    }

    /// Drop the draws that explorers made before they settled.
    fn drop_burn_in(&self, explorers: &mut [Explorer]) {
        for explorer in explorers {
            self.drop_burn_in_one(explorer);
        }
    }

    /// Move explorers of copies of one basin into the same copy, using strictly pre-evaluation
    /// `group_draws` so symmetry alignment never snoops evaluation draws.
    fn align(&self, explorers: &mut [Explorer]) {
        let Some(symmetry) = self.symmetry else {
            return;
        };
        let guard = self.guard();
        let chains: Vec<&[Vec<f64>]> = explorers.iter().map(|e| e.group_draws.as_slice()).collect();
        let moves = align_chains(&chains, symmetry, |x| guard.log_density(x));
        for (explorer, g) in explorers.iter_mut().zip(moves) {
            let Some(g) = g else { continue };
            explorer.state.map_coordinates(|x| g.apply(x));
            for x in explorer
                .group_draws
                .iter_mut()
                .chain(&mut explorer.draws)
                .chain(&mut explorer.grads)
            {
                *x = g.apply(x);
            }
            explorer.inv_mass = g.permute(&explorer.inv_mass);
            if let PilotBinding::Bound(pilot) = &mut explorer.scout_pilot
                && !pilot.apply_symmetry(&g)
            {
                explorer.scout_pilot = PilotBinding::FailedAlignment;
            }
            explorer.align_moves.push(g);
        }
    }

    /// Verify that a Phase-0 `pilot` lies in the same basin as `c` (an explorer's strictly
    /// pre-evaluation `centre(&group_draws)`): requires BOTH a finite whitened squared distance
    /// `||L⁻¹(c - μ)||² / d <= 16.0` AND no log-density barrier dropping more than
    /// [`CONNECTED_DROP_NATS`] below `min(lp(c), lp(μ))` along the straight segment from `c` to
    /// `μ`.
    fn pilot_in_same_basin(
        c: &[f64],
        lp_c: f64,
        pilot: &ScoutPilotRef,
        mut log_density: impl FnMut(&[f64]) -> f64,
    ) -> bool {
        if !lp_c.is_finite() {
            return false;
        }
        let Some(dist) = pilot.whitened_dist_sq_per_dim(c) else {
            return false;
        };
        if dist > MAX_PILOT_WHITENED_DIST_SQ_PER_DIM {
            return false;
        }
        let lp_p = log_density(&pilot.mean);
        if !lp_p.is_finite() {
            return false;
        }
        let floor = lp_c.min(lp_p) - CONNECTED_DROP_NATS;
        path_height(c, &pilot.mean, floor, &mut log_density).is_some()
    }

    /// Select the nearest compatible frozen Phase-0 scout Student-`t` reference for a
    /// single-explorer basin, applying exact linear equivariance (`P L Lᵀ Pᵀ`) under that
    /// explorer's cumulative alignment moves. Fails closed (`None` -> uncertified or unweighed)
    /// if the transformed Cholesky fails numerically, if the whitened squared distance exceeds
    /// [`MAX_PILOT_WHITENED_DIST_SQ_PER_DIM`], or if a log-density barrier separates the explorer's
    /// pre-evaluation centre from the pilot centre (including `Bound` explorers that migrated away
    /// from their initial pilot).
    /// Returns `(pilot, n_pilot_choices)` for exact Bonferroni union bounding across `scout_pilots`.
    fn match_scout_pilot_with(
        &self,
        explorer: &Explorer,
        mut log_density: impl FnMut(&[f64]) -> f64,
    ) -> Option<(ScoutPilotRef, usize)> {
        if explorer.group_draws.is_empty() {
            return None;
        }
        let c = centre(&explorer.group_draws);
        match &explorer.scout_pilot {
            PilotBinding::Bound(pilot) => {
                // Cheap pre-filter before touching `log_density`.
                if pilot
                    .whitened_dist_sq_per_dim(&c)
                    .is_none_or(|d| d > MAX_PILOT_WHITENED_DIST_SQ_PER_DIM)
                {
                    return None;
                }
                let lp_c = log_density(&c);
                return Self::pilot_in_same_basin(&c, lp_c, pilot, &mut log_density)
                    .then(|| (pilot.clone(), 1));
            }
            PilotBinding::FailedAlignment => return None,
            PilotBinding::Unbound => {}
        }
        if self.scout_pilots.is_empty() {
            return None;
        }
        let mut candidates: Vec<(f64, ScoutPilotRef)> = Vec::new();
        for base in &self.scout_pilots {
            let mut candidate = base.clone();
            let mut aligned = true;
            for g in &explorer.align_moves {
                if !candidate.apply_symmetry(g) {
                    aligned = false;
                    break;
                }
            }
            if !aligned {
                continue;
            }
            if let Some(dist) = candidate.whitened_dist_sq_per_dim(&c)
                && dist <= MAX_PILOT_WHITENED_DIST_SQ_PER_DIM
            {
                candidates.push((dist, candidate));
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by(|(da, _), (db, _)| da.total_cmp(db));
        let lp_c = log_density(&c);
        if !lp_c.is_finite() {
            return None;
        }
        for (_, candidate) in candidates {
            if Self::pilot_in_same_basin(&c, lp_c, &candidate, &mut log_density) {
                return Some((candidate, self.scout_pilots.len()));
            }
        }
        None
    }

    #[cfg(test)]
    fn match_scout_pilot(&self, explorer: &Explorer) -> Option<(ScoutPilotRef, usize)> {
        let guard = self.guard();
        let matched = self.match_scout_pilot_with(explorer, |x| guard.log_density(x));
        (!guard.exhausted()).then_some(matched).flatten()
    }

    /// Fork an auxiliary explorer inside `parent`'s basin for Rounds 1+, initialized from a
    /// settled pre-evaluation draw of `parent` plus a fresh metric-scaled perturbation, so a
    /// surviving singleton basin obtains an accurate cross-fit `value` for `assign_chains`
    /// without relying on a fragile single Phase-0 pilot.
    ///
    /// Sets `starts = 0` (not an independent dispersed start for Good-Turing or `cut_short`
    /// ranking) and `from_fork = true` (so `weigh` marks fork-derived cross-fit bounds as
    /// uncertified for `negligible()` dropping under `splitChainCrossFit_from_prod_evalue`).
    /// Leaves `group_draws` empty until [`Self::collect_fork_group_prefix`] collects and freezes
    /// a fixed-budget pre-evaluation grouping prefix strictly before any evaluation draws run.
    #[allow(clippy::cast_possible_truncation)]
    fn fork_explorer(
        &self,
        parent: &Explorer,
        fork_lane: u64,
        round: u64,
        metric: &LowRankDiagMetric,
    ) -> Option<Explorer> {
        if self.spent() {
            return None;
        }
        let d = self.target.dim();
        let anchor = parent
            .group_draws
            .last()
            .or_else(|| parent.draws.last())
            .map_or(parent.state.theta.as_slice(), Vec::as_slice);
        if anchor.len() != d || !anchor.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut rng = sampling::stream(
            self.seed,
            PhaseDomain::Pilot,
            20_000 + fork_lane,
            StreamTag::Island,
            round,
        );
        let mut z = vec![0.0_f64; d];
        rng.fill_normal_f64(&mut z);
        let mut jitter = vec![0.0_f64; d];
        metric.apply_whiten_forward(&z, &mut jitter);
        let position: Vec<f64> = anchor
            .iter()
            .zip(&jitter)
            .map(|(&a, &j)| a + 0.12 * j)
            .collect();
        let guard = self.guard();
        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let state = init_pooled_chain_with_metric(
            &mut eval,
            d,
            fork_lane as u32,
            mix(self.seed, 570 + round, fork_lane),
            &self.nuts,
            &[&position, anchor],
            metric,
        )
        .ok()?;
        if guard.exhausted() {
            return None;
        }
        Some(Explorer {
            lane: fork_lane,
            state,
            inv_mass: metric.inv_mass_diag().to_vec(),
            log_det_inv_mass: metric.log_det_inv_mass(),
            group_draws: Vec::new(),
            group_levels: Vec::new(),
            draws: Vec::new(),
            grads: Vec::new(),
            levels: Vec::new(),
            cuts: 0,
            starts: 0,
            from_fork: true,
            scout_pilot: PilotBinding::Unbound,
            align_moves: parent.align_moves.clone(),
            eval_batch_id: 0,
            cached_mass: None,
        })
    }

    /// Phase 1 for a newly forked explorer: adapt step size to `metric`, run `SETTLE_STEPS`
    /// unrecorded transitions and a fixed `FORK_GROUP_PREFIX_STEPS` pre-evaluation grouping
    /// window, then **freeze** `group_draws`/`group_levels` and clear `draws`/`grads`/`levels`
    /// strictly BEFORE any evaluation transitions run.
    ///
    /// Because `group_draws` is finalized in its own prior phase, subsequent evaluation-window
    /// divergences or budget cutoffs can never shift which draws enter `group_draws`.
    fn collect_fork_group_prefix(
        &self,
        explorer: &mut Explorer,
        round: u64,
        metric: &LowRankDiagMetric,
    ) -> bool {
        let d = self.target.dim();
        let lane = explorer.lane;
        let guard = self.guard();
        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let ratio = metric_scale_ratio(explorer.log_det_inv_mass, metric.log_det_inv_mass(), d);
        explorer.state.reset_adapter_after_reparam();
        let _ = adjust_step_size_after_metric_update(
            &mut explorer.state,
            &mut eval,
            metric,
            ratio,
            true,
            mix(self.seed, 571 + 2 * round, lane),
            1 + round,
            &self.nuts,
        );
        explorer.inv_mass = metric.inv_mass_diag().to_vec();
        explorer.log_det_inv_mass = metric.log_det_inv_mass();

        let total = SETTLE_STEPS + FORK_GROUP_PREFIX_STEPS;
        let _ = run_pooled_warmup_window_until(
            &mut explorer.state,
            &mut eval,
            metric,
            0,
            SETTLE_STEPS,
            SETTLE_STEPS,
            SETTLE_STEPS,
            0,
            mix(self.seed, 572 + 2 * round, lane),
            &self.nuts,
            |_, _| {},
            || guard.exhausted(),
        );
        if guard.exhausted() {
            return false;
        }
        explorer.state.reset_adapter_after_reparam();
        let _ = run_pooled_warmup_window_until(
            &mut explorer.state,
            &mut eval,
            metric,
            SETTLE_STEPS,
            total,
            SETTLE_STEPS,
            total,
            0,
            mix(self.seed, 573 + 2 * round, lane),
            &self.nuts,
            |_, _| {},
            || guard.exhausted(),
        );
        let (draws, _) = explorer.state.adapter_histories();
        let lp_hist = explorer.state.adapter_lp_hist();
        let levels: Vec<f64> = if lp_hist.len() == draws.len() {
            lp_hist.to_vec()
        } else {
            draws.iter().map(|x| guard.log_density(x)).collect()
        };
        explorer.group_draws = draws.to_vec();
        explorer.group_levels = levels;
        explorer.draws.clear();
        explorer.grads.clear();
        explorer.levels.clear();
        explorer.cuts = 0;
        explorer.state.reset_adapter_after_reparam();
        !guard.exhausted()
            && explorer.group_draws.len() >= MIN_GROUP_PREFIX_MOVES
            && explorer.group_draws.len() == explorer.group_levels.len()
    }

    /// Phase 2 for a newly forked explorer: collect `steps` strictly post-grouping evaluation
    /// draws under the already-settled `metric`, never modifying `group_draws` or `group_levels`.
    fn collect_fork_eval_draws(
        &self,
        explorer: &mut Explorer,
        round: u64,
        metric: &LowRankDiagMetric,
        steps: usize,
    ) {
        if steps == 0 {
            return;
        }
        let lane = explorer.lane;
        let guard = self.guard();
        let mut eval = CascadeTargetEval::new(&guard, None, &[]);
        let mut from = 0;
        while from < steps {
            let to = (from + WINDOW_STEPS).min(steps);
            let _ = run_pooled_warmup_window_until(
                &mut explorer.state,
                &mut eval,
                metric,
                from,
                to,
                from,
                to,
                0,
                mix(self.seed, 574 + 2 * round, lane),
                &self.nuts,
                |_, _| {},
                || guard.exhausted(),
            );
            let (draws, grads) = explorer.state.adapter_histories();
            let lp_hist = explorer.state.adapter_lp_hist();
            if lp_hist.len() == draws.len() {
                explorer.levels.extend_from_slice(lp_hist);
            } else {
                let levels = draws.iter().map(|x| guard.log_density(x));
                explorer.levels.extend(levels);
            }
            explorer.draws.extend_from_slice(draws);
            explorer.grads.extend_from_slice(grads);
            if guard.exhausted() {
                break;
            }
            if to < steps {
                explorer.state.reset_adapter_after_reparam();
            }
            from = to;
        }
    }

    /// Group explorers by basin using strictly pre-evaluation `group_draws` and weigh each basin
    /// on strictly post-grouping evaluation draws, with all its copies.
    ///
    /// Cache reuse requires **exact sorted lane-set equality** across all members of a regrouped
    /// basin AND `cached.n_basins >= n_basins` (so a split that increases `n_basins` never reuses
    /// a looser Bonferroni bound). If any member in a non-cached group still holds already-weighed
    /// draws (`cached_mass.is_some()`), it promotes those draws into `group_draws`, collects a
    /// fresh post-`SETTLE_STEPS` evaluation batch, and trims burn-in before `log_mass` runs.
    ///
    /// Returns `(basins, refresh_evals)` where `refresh_evals` counts transition evaluations spent
    /// refreshing stale members (charged to exploration accounting, not `weigh_evals`).
    ///
    /// `None` if the budget ran out before they were grouped or if any stale refresh errored or
    /// yielded empty evaluation draws.
    fn weigh(&self, explorers: &mut [Explorer], round: u64) -> Option<(Vec<Basin>, u64)> {
        let guard = self.guard();
        let group_input: Vec<Chain<'_>> = explorers.iter().map(Explorer::group_chain).collect();
        let groups = group_chains(&group_input, |x| guard.log_density(x));
        if guard.exhausted() {
            return None;
        }
        // Release the grouping guard's pre-reserved budget lease before opening per-basin guards.
        drop(guard);
        let n = groups.iter().max().map_or(0, |g| g + 1);
        let mut basins: Vec<Basin> = vec![Basin::default(); n];
        for (explorer, g) in groups.into_iter().enumerate() {
            basins[g].members.push(explorer);
        }
        let mut refresh_evals = 0_u64;
        if n > 1 {
            // Compute exact sorted lane sets and check strict cache equality + Bonferroni level
            // (`cached.n_basins >= n`) for every group.
            let group_lanes: Vec<Vec<u64>> = basins
                .iter()
                .map(|b| {
                    let mut lanes: Vec<u64> =
                        b.members.iter().map(|&i| explorers[i].lane).collect();
                    lanes.sort_unstable();
                    lanes
                })
                .collect();
            let cached_hits: Vec<Option<Option<LogMass>>> = basins
                .iter()
                .zip(&group_lanes)
                .map(|(b, lanes)| {
                    let first = explorers[b.members[0]].cached_mass.as_ref()?;
                    if first.lanes != *lanes || first.n_basins < n {
                        return None;
                    }
                    b.members
                        .iter()
                        .all(|&i| explorers[i].cached_mass.as_ref() == Some(first))
                        .then_some(first.mass)
                })
                .collect();

            // Refresh any stale member (`cached_mass.is_some()`) inside a non-cached group so
            // previously weighed evaluation draws are NEVER re-evaluated in `log_mass`.
            let mut needs_refresh = vec![false; explorers.len()];
            for (g, basin) in basins.iter().enumerate() {
                if cached_hits[g].is_some() {
                    continue;
                }
                for &i in &basin.members {
                    if explorers[i].cached_mass.is_some() {
                        needs_refresh[i] = true;
                    }
                }
            }
            if needs_refresh.iter().any(|&flag| flag) {
                let before_refresh = self.budget.used();
                let refresh_failed = std::sync::atomic::AtomicBool::new(false);
                let refresh_one = |idx: usize, explorer: &mut Explorer| {
                    if !needs_refresh[idx] {
                        return;
                    }
                    let fresh_steps = explorer.draws.len().max(SCREEN_FOLLOW_STEPS);
                    explorer.promote_draws_to_group_prefix();
                    let ok = self.continue_with_current_metric(
                        explorer,
                        round + 1,
                        SETTLE_STEPS,
                        fresh_steps,
                    );
                    if ok {
                        self.drop_burn_in_one(explorer);
                    }
                    if !ok || explorer.draws.is_empty() {
                        refresh_failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                };
                if self.parallel {
                    par_for_each_mut(explorers, refresh_one);
                } else {
                    for (idx, explorer) in explorers.iter_mut().enumerate() {
                        refresh_one(idx, explorer);
                    }
                }
                refresh_evals = self.budget.used().saturating_sub(before_refresh);
                if self.spent() || refresh_failed.load(std::sync::atomic::Ordering::Relaxed) {
                    return None;
                }
            }

            let masses = self.map(n, |g| {
                if let Some(cached) = cached_hits[g] {
                    return cached;
                }
                let members = &basins[g].members;
                if members.iter().any(|&i| explorers[i].draws.is_empty()) {
                    return None;
                }
                let guard = self.guard();
                let independent_members: Vec<usize> = members
                    .iter()
                    .copied()
                    .filter(|&i| !explorers[i].from_fork)
                    .collect();
                let mut rng = sampling::stream(
                    self.seed,
                    PhaseDomain::Pilot,
                    30_000 + g as u64,
                    StreamTag::Proposal,
                    round,
                );
                let mut mass = if independent_members.len() >= 2 {
                    // Certified multi-chain split cross-fitting strictly across genuinely
                    // independent (non-forked) explorers (`splitChainCrossFit_from_prod_evalue`).
                    let indep_chains: Vec<Chain<'_>> = independent_members
                        .iter()
                        .map(|&i| explorers[i].chain())
                        .collect();
                    log_mass(&indep_chains, n, |x| guard.log_density(x), &mut rng)?
                } else if members.len() == 1 && !explorers[members[0]].from_fork {
                    let chains = [explorers[members[0]].chain()];
                    // Single non-forked explorer: try a compatible prior-phase frozen Phase-0
                    // scout Student-t reference (`pilotFrozen_from_prod_evalue`) with an exact
                    // Bonferroni union bound over `n_choices`. If no pilot matches or the pilot
                    // bridge is rejected as overlap-collapsed, cleanly fall back to uncertified
                    // single-chain `log_mass` (`upper = +inf`) rather than starving the basin.
                    let pilot_mass = self
                        .match_scout_pilot_with(&explorers[members[0]], |x| guard.log_density(x))
                        .and_then(|(pilot, n_choices)| {
                            log_mass_frozen_t_pilot(
                                &pilot.mean,
                                &pilot.chol,
                                MAX_REFERENCE_DOF,
                                &chains,
                                n,
                                n_choices,
                                |x| guard.log_density(x),
                                &mut rng,
                            )
                        });
                    match pilot_mass {
                        Some(m) => m,
                        None => log_mass(&chains, n, |x| guard.log_density(x), &mut rng)?,
                    }
                } else {
                    // Fork-derived pair (or lone fork): shares parent metric/initialization
                    // history, so `splitChainCrossFit_from_prod_evalue` independence does NOT
                    // hold. Weigh via cross-fitting to obtain an accurate `value` and valid
                    // reference-only `lower` bound for `assign_chains`, while pinning `upper` to
                    // `+inf` so fork-derived evidence NEVER triggers a certified `negligible()`
                    // drop.
                    let chains: Vec<Chain<'_>> =
                        members.iter().map(|&i| explorers[i].chain()).collect();
                    let mut m = log_mass(&chains, n, |x| guard.log_density(x), &mut rng)?;
                    m.upper = f64::INFINITY;
                    m
                };
                if let Some(symmetry) = self.symmetry {
                    // How many copies there are is an estimate, that there are no more than
                    // symmetries is not. The lower bound is one on the whole posterior, copies
                    // included, and must not be raised (`drop_orbit`, `lower_shift_unsound`).
                    let at = centre(&explorers[members[0]].group_draws);
                    mass.value +=
                        symmetry.ln_copies(&at, |g| keeps_basin(g, &at, |x| guard.log_density(x)));
                    mass.upper += symmetry.ln_order();
                }
                (!guard.exhausted()).then_some(mass)
            });
            for (((basin, mass), lanes), cached_hit) in basins
                .iter_mut()
                .zip(masses)
                .zip(group_lanes)
                .zip(cached_hits)
            {
                basin.mass = mass;
                if cached_hit.is_none() {
                    let entry = CachedBasinMass {
                        lanes,
                        n_basins: n,
                        mass,
                    };
                    for &i in &basin.members {
                        explorers[i].cached_mass = Some(entry.clone());
                    }
                }
            }
        }
        Some((basins, refresh_evals))
    }
}

/// Explorers that ended in the same basin, by index, and its mass once weighed.
#[derive(Clone, Debug, Default)]
struct Basin {
    members: Vec<usize>,
    mass: Option<LogMass>,
}

impl Basin {
    /// Metric fitted to the pooled draws of its explorers.
    fn fit_metric(&self, explorers: &[Explorer]) -> LowRankDiagMetric {
        let pooled = |of: fn(&Explorer) -> &[Vec<f64>]| -> Vec<Vec<f64>> {
            self.members
                .iter()
                .flat_map(|&i| of(&explorers[i]).iter().cloned())
                .collect()
        };
        let (draws, grads) = (pooled(|e| &e.draws), pooled(|e| &e.grads));
        let incumbent = &explorers[self.members[0]].inv_mass;
        let diag = fit_fisher_diagonal_from_history(&draws, &grads, incumbent);
        fit_structured_metric(
            &draws,
            &grads,
            &diag,
            true,
            MAX_EXPLORED_DIM,
            None,
            None,
            None,
        )
    }
}

/// Find where the mass is, starting from `scouted` basins and dispersed positions.
///
/// When Phase-0 scout found fewer than two converged surviving modes (`n_converged_unpruned < 2`),
/// runs a Stage-A progressive screen first (`STAGE_A_DISPERSED` plus all scouted starts,
/// including converged pruned traps). If no scouted start converged, the screen also runs every
/// [`pair_search`] lane: one lane alone misses the heaviest mode too often. If Stage A confirms at
/// most one surviving basin with at least two moving dispersed starts, stops early and reports the
/// exact Good-Turing bound for the explorers that actually ran. Otherwise escalates unconditionally to the full
/// `N_DISPERSED + scouted.len()` explorer fleet.
///
/// Returns no starts if no explorer moved or no basin could be weighed.
/// If `window` ends the search, the last complete round stands. A basin is dropped on the evidence
/// of [`negligible`] and for no other reason: the round that was cut short drops none, and those
/// without a mass share the chains with the others.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
pub(super) fn explore_basins<T: Target + Sync>(
    target: &T,
    seed: u64,
    scouted: &[&DiscoveredBasin],
    n_converged_unpruned: usize,
    n_chains: usize,
    budget: &EvalBudget,
    window: WarmupWindow,
    parallel: bool,
    symmetry: Option<&CoordinateSymmetry>,
) -> (Option<BasinStarts>, BasinReport) {
    let d = target.dim();
    let scouted = &scouted[..scouted.len().min(MAX_SCOUTED)];
    let scout_pilots: Vec<ScoutPilotRef> = scouted
        .iter()
        .filter_map(|b| {
            let clamped = clamp_relative_scales(&b.diag_scale);
            ScoutPilotRef::from_scouted(b, &clamped)
        })
        .collect();
    let run = Tournament {
        target,
        seed,
        budget,
        window,
        parallel,
        nuts: NutsConfig {
            target_accept: 0.80,
            max_tree_depth: 5,
            adapt_mass_matrix: true,
            metric_adaptation: MetricAdaptation::FisherGeometricMean,
            enable_walnuts_microstep: false,
            walnuts_always_in_production: false,
            ..NutsConfig::default()
        },
        symmetry,
        scout_pilots,
    };
    let base_scales = scouted
        .first()
        .map(|b| clamp_relative_scales(&b.diag_scale));
    let base_metric = base_scales.as_deref().map_or_else(
        || LowRankDiagMetric::diagonal(&vec![1.0; d]),
        LowRankDiagMetric::from_diag_scales,
    );
    let full_follow = FIRST_ROUND_STEPS - APPROACH_STEPS;
    let launch_one = |idx: usize,
                      by_pairs: bool,
                      approach_steps: usize,
                      settle_steps: usize,
                      follow_steps: usize|
     -> Option<Explorer> {
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Pilot,
            10_000 + idx as u64,
            StreamTag::Island,
            0,
        );
        // Keep 2 broad origin/wide probes (one tempered, one untempered) so genuinely
        // far-away modes remain discoverable even when scouted[0] has narrow scales.
        let broad_probe = idx == 0 || idx == N_TEMPERED;
        if idx < N_DISPERSED {
            let spread = match (idx < N_TEMPERED, idx % 2) {
                (true, _) if idx < N_TEMPERED / 2 => 1.0,
                (true, _) => 1.6,
                (false, 0) => 0.65,
                (false, _) => 1.40,
            };
            let position =
                if let (true, Some(b0)) = (by_pairs && idx >= N_TEMPERED, scouted.first()) {
                    pair_search(&run.guard(), b0, &mut rng)
                } else if broad_probe {
                    (0..d).map(|_| spread * rng.normal_f64()).collect()
                } else if let (Some(b0), Some(scales)) = (scouted.first(), base_scales.as_deref()) {
                    (0..d)
                        .map(|j| b0.mode[j] + spread * scales[j] * rng.normal_f64())
                        .collect()
                } else {
                    (0..d).map(|_| spread * rng.normal_f64()).collect()
                };
            run.start(
                idx,
                position,
                idx < N_TEMPERED,
                &base_metric,
                broad_probe,
                approach_steps,
                settle_steps,
                follow_steps,
                None,
            )
        } else {
            let b = scouted[idx - N_DISPERSED];
            let clamped = clamp_relative_scales(&b.diag_scale);
            let local_metric = LowRankDiagMetric::from_diag_scales(&clamped);
            let scout_pilot = ScoutPilotRef::from_scouted(b, &clamped);
            let position = (0..d)
                .map(|j| b.mode[j] + 0.5 * clamped[j] * rng.normal_f64())
                .collect();
            run.start(
                idx,
                position,
                false,
                &local_metric,
                false,
                approach_steps,
                settle_steps,
                follow_steps,
                scout_pilot,
            )
        }
    };
    let starts_in = |explorers: &[Explorer], b: &Basin| -> usize {
        b.members.iter().map(|&i| explorers[i].starts).sum()
    };
    let limited = window.stop != u64::MAX || window.deadline.is_some();

    let before = budget.used();
    let unconverged = !scouted.iter().any(|b| b.converged);
    let use_screen = n_converged_unpruned < 2;
    let mut report = BasinReport::default();
    let (mut explorers, mut basins) = if use_screen {
        let (stage_a, stage_b): (Vec<usize>, Vec<usize>) = (0..N_DISPERSED)
            .partition(|i| STAGE_A_DISPERSED.contains(i) || (unconverged && *i >= N_TEMPERED));
        let stage_a_indices: Vec<usize> = (stage_a.into_iter())
            .chain(N_DISPERSED..N_DISPERSED + scouted.len())
            .collect();
        report.n_explorers = stage_a_indices.len();
        let started = run.map(stage_a_indices.len(), |i| {
            let idx = stage_a_indices[i];
            let approach = if idx < N_DISPERSED {
                APPROACH_STEPS
            } else {
                SCREEN_APPROACH_STEPS
            };
            launch_one(
                idx,
                unconverged,
                approach,
                SCREEN_SETTLE_STEPS,
                SCREEN_FOLLOW_STEPS,
            )
        });
        let mut explorers: Vec<Explorer> = started.into_iter().flatten().collect();
        if explorers.is_empty() {
            report.cut_short = run.spent();
            return (None, report);
        }
        let explored_a = budget.used();
        run.align(&mut explorers);
        let Some((screen_basins, refresh_a)) = run.weigh(&mut explorers, 0) else {
            report.cut_short = true;
            return (None, report);
        };
        let weigh_a = budget
            .used()
            .saturating_sub(explored_a)
            .saturating_sub(refresh_a);
        let explore_a = explored_a.saturating_sub(before).saturating_add(refresh_a);

        let screen_masses: Vec<Option<LogMass>> = screen_basins.iter().map(|b| b.mass).collect();
        let screen_out = negligible(&screen_masses);
        let screen_dropped: Vec<usize> = screen_basins
            .iter()
            .zip(&screen_out)
            .filter(|(_, out)| **out)
            .map(|(b, _)| starts_in(&explorers, b))
            .collect();
        let screen_surviving: Vec<Basin> = screen_basins
            .iter()
            .cloned()
            .zip(&screen_out)
            .filter_map(|(b, out)| (!out).then_some(b))
            .collect();
        let n_dispersed_surviving: usize = screen_surviving
            .iter()
            .map(|b| starts_in(&explorers, b))
            .sum();

        if screen_surviving.len() <= 1 && n_dispersed_surviving >= 2 && !run.spent() {
            report
                .rounds
                .push(Round::new(&screen_basins, explore_a, weigh_a));
            report.runner_up_gap = gap_to_runner_up(&screen_masses);
            report.screened = true;
            let mut starts_by_basin = screen_dropped.clone();
            starts_by_basin.extend(screen_surviving.iter().map(|b| starts_in(&explorers, b)));
            report.count(&starts_by_basin, screen_dropped.len());
            let (found, empty) = starts(&run, &explorers, &screen_surviving, n_chains, false);
            report.n_without_chain = empty;
            return (found, report);
        }

        if run.spent() {
            report
                .rounds
                .push(Round::new(&screen_basins, explore_a, weigh_a));
            (explorers, screen_basins)
        } else {
            // Escalate unconditionally to the full explorer fleet: promote Stage-A evaluation
            // draws into `group_draws` and collect a fresh post-escalation evaluation batch so
            // draws that decided escalation are never reused in Stage-B `weigh`.
            let fresh_steps = full_follow.saturating_sub(14).max(SCREEN_FOLLOW_STEPS / 2);
            let top_up = |e: &mut Explorer| {
                e.promote_draws_to_group_prefix();
                run.continue_first_round(e, fresh_steps);
            };
            if parallel {
                par_for_each_mut(&mut explorers, |_, e| top_up(e));
            } else {
                for e in &mut explorers {
                    top_up(e);
                }
            }
            let stage_b = run.map(stage_b.len(), |i| {
                launch_one(stage_b[i], true, APPROACH_STEPS, 0, full_follow)
            });
            explorers.extend(stage_b.into_iter().flatten());
            report.n_explorers = N_DISPERSED + scouted.len();
            let explored_b = budget.used();
            run.align(&mut explorers);
            let Some((basins, refresh_b)) = run.weigh(&mut explorers, 0) else {
                report.cut_short = true;
                return (None, report);
            };
            let weigh_b = budget
                .used()
                .saturating_sub(explored_b)
                .saturating_sub(refresh_b);
            report.rounds.push(Round::new(
                &basins,
                explored_b
                    .saturating_sub(before)
                    .saturating_sub(weigh_a)
                    .saturating_add(refresh_b),
                weigh_a + weigh_b,
            ));
            (explorers, basins)
        }
    } else {
        let n_explorers = N_DISPERSED + scouted.len();
        report.n_explorers = n_explorers;
        let started = run.map(n_explorers, |idx| {
            launch_one(idx, false, APPROACH_STEPS, 0, full_follow)
        });
        let mut explorers: Vec<Explorer> = started.into_iter().flatten().collect();
        if explorers.is_empty() {
            report.cut_short = run.spent();
            return (None, report);
        }
        let explored = budget.used();
        run.align(&mut explorers);
        let Some((basins, refresh_evals)) = run.weigh(&mut explorers, 0) else {
            report.cut_short = true;
            return (None, report);
        };
        report.rounds.push(Round::new(
            &basins,
            explored
                .saturating_sub(before)
                .saturating_add(refresh_evals),
            budget
                .used()
                .saturating_sub(explored)
                .saturating_sub(refresh_evals),
        ));
        (explorers, basins)
    };
    // Dispersed starts that ended in each basin that was dropped.
    let mut dropped: Vec<usize> = Vec::new();
    let mut last_complete: Option<BasinStarts> = None;
    let mut next_lane: u64 = (N_DISPERSED + scouted.len()) as u64;

    for round in 1..=MAX_FURTHER_ROUNDS + 1 {
        let masses: Vec<Option<LogMass>> = basins.iter().map(|b| b.mass).collect();
        let out = negligible(&masses);
        dropped.extend(
            basins
                .iter()
                .zip(&out)
                .filter(|(_, out)| **out)
                .map(|(b, _)| starts_in(&explorers, b)),
        );
        report.runner_up_gap = gap_to_runner_up(&masses).or(report.runner_up_gap);
        basins = basins
            .into_iter()
            .zip(out)
            .filter_map(|(b, out)| (!out).then_some(b))
            .collect();
        let masses: Vec<Option<LogMass>> = basins.iter().map(|b| b.mass).collect();
        let needs = needs_draws(&masses);
        let spent = run.spent();
        if !needs.contains(&true) || (round > MAX_FURTHER_ROUNDS && !spent) {
            break;
        }
        // Another round spends the explorers, so what stands if it is cut short comes first.
        if limited {
            report.n_undecided = needs.iter().filter(|n| **n).count();
            let found: Vec<usize> = (dropped.iter().copied())
                .chain(basins.iter().map(|b| starts_in(&explorers, b)))
                .collect();
            report.count(&found, dropped.len());
            (last_complete, report.n_without_chain) =
                starts(&run, &explorers, &basins, n_chains, true);
        }
        if spent {
            report.cut_short = true;
            return (last_complete, report);
        }

        let before = budget.used();
        let (mut jobs, mut rest): (Vec<(Explorer, LowRankDiagMetric, usize)>, Vec<Explorer>) =
            (Vec::new(), Vec::new());
        let metrics: Vec<Option<LowRankDiagMetric>> = run.map(basins.len(), |g| {
            needs[g].then(|| basins[g].fit_metric(&explorers))
        });
        let mut pool: Vec<Option<Explorer>> = explorers.into_iter().map(Some).collect();
        for (basin, metric) in basins.iter().zip(metrics) {
            let mut members: Vec<Explorer> = basin
                .members
                .iter()
                .filter_map(|&i| pool[i].take())
                .collect();
            let Some(metric) = metric else {
                rest.append(&mut members);
                continue;
            };
            // Always retain genuinely independent explorers (highest dispersed `starts` first)
            // ahead of auxiliary forks so a migrated fork can never evict an independent pair
            // and strip a multi-explorer basin of its certified `splitChainCrossFit` upper bound.
            members.sort_by_key(|e| (e.from_fork, std::cmp::Reverse(e.starts), e.lane));
            for spare in members.split_off(members.len().min(EXPLORERS_PER_BASIN)) {
                members[0].starts += spare.starts;
            }
            let prior_draws = members.first().map_or(0, |e| e.draws.len());
            // Promote the prior round's evaluation draws into `group_draws` on EVERY round
            // `round >= 1` before collecting a fresh post-metric-refit, post-settling evaluation
            // batch (zero reuse of draws that fitted the pooled metric or decided continuation).
            for e in &mut members {
                e.promote_draws_to_group_prefix();
            }
            // Fork a 2nd auxiliary explorer in surviving non-forked singleton basins that could not
            // yet be weighed or have fewer draws than `draws_to_weigh(d, 1)`, so cross-fit `value`
            // replaces under-sampled single-chain half-splitting or single-pilot bridging without
            // spawning redundant forks on already well-sampled low-dimensional curved ridges.
            // Marked `from_fork = true` so `weigh` keeps `upper = +inf` and never claims a
            // certified drop from fork-derived evidence.
            if members.len() == 1
                && !members[0].from_fork
                && (basin.mass.is_none() || prior_draws < draws_to_weigh(d, 1))
                && !run.spent()
            {
                let fork_lane = next_lane;
                next_lane += 1;
                if let Some(forked) =
                    run.fork_explorer(&members[0], fork_lane, round as u64, &metric)
                {
                    members.push(forked);
                }
            }
            let wanted = draws_to_weigh(d, members.len()) << (round - 1);
            let steps = wanted.div_ceil(members.len());
            jobs.extend(members.into_iter().map(|e| (e, metric.clone(), steps)));
        }
        let extend = |_idx: usize, job: &mut (Explorer, LowRankDiagMetric, usize)| {
            let (explorer, metric, steps) = job;
            if explorer.group_draws.is_empty() {
                // Newly forked explorer: collect and freeze a fixed-budget pre-evaluation
                // grouping prefix STRICTLY BEFORE running evaluation draws so subsequent
                // evaluation divergences or budget exhaustion cannot shift `group_draws`.
                if run.collect_fork_group_prefix(explorer, round as u64, metric) {
                    run.collect_fork_eval_draws(explorer, round as u64, metric, *steps);
                }
            } else {
                let lane = explorer.lane;
                run.explore(
                    explorer,
                    lane,
                    round as u64,
                    metric.clone(),
                    SETTLE_STEPS,
                    *steps,
                );
            }
        };
        if parallel {
            par_for_each_mut(&mut jobs, extend);
        } else {
            for (lane, job) in jobs.iter_mut().enumerate() {
                extend(lane, job);
            }
        }
        if run.spent() {
            report.cut_short = true;
            return (last_complete, report);
        }
        let mut refreshed: Vec<Explorer> = jobs.into_iter().map(|(e, _, _)| e).collect();
        refreshed.retain(|e| !e.draws.is_empty() && !e.group_draws.is_empty());
        let explored = budget.used();
        // Only trim burn-in on newly refreshed explorers; unchanged `rest` explorers keep their
        // already-weighed draws untouched and reuse their cached `LogMass`.
        run.drop_burn_in(&mut refreshed);
        explorers = refreshed.into_iter().chain(rest).collect();
        if explorers.is_empty() {
            return (None, report);
        }
        run.align(&mut explorers);
        let Some((weighed, refresh_evals)) = run.weigh(&mut explorers, round as u64) else {
            report.cut_short = true;
            return (last_complete, report);
        };
        basins = weighed;
        report.rounds.push(Round::new(
            &basins,
            explored
                .saturating_sub(before)
                .saturating_add(refresh_evals),
            budget
                .used()
                .saturating_sub(explored)
                .saturating_sub(refresh_evals),
        ));
    }

    let mut found = dropped.clone();
    found.extend(basins.iter().map(|b| starts_in(&explorers, b)));
    report.count(&found, dropped.len());
    report.n_undecided = 0;
    let starts;
    (starts, report.n_without_chain) = self::starts(&run, &explorers, &basins, n_chains, false);
    (starts, report)
}

/// Spread `n_chains` chains over `basins` in proportion to mass, each at the latest draw of
/// another explorer as far as they go, and at an earlier one after that. Also returns the number of
/// basins in which no chain starts.
///
/// If the search was `cut_short` before all basins were calibrated, calibrated basins retain
/// priority (receiving at least `ceil(n_chains / 2)` chains) and uncalibrated basins are ranked
/// strictly by independent dispersed `starts` (excluding zero-start forks) rather than raw member
/// count. If all surviving basins have unresolved (`None`) masses, falls back to round-robin
/// ranked by dispersed `starts` so legitimate unresolved survivors are never starved.
fn starts<T: Target + Sync>(
    run: &Tournament<'_, T>,
    explorers: &[Explorer],
    basins: &[Basin],
    n_chains: usize,
    cut_short: bool,
) -> (Option<BasinStarts>, usize) {
    let dispersed_starts =
        |g: usize| -> usize { basins[g].members.iter().map(|&i| explorers[i].starts).sum() };
    let independent_members = |g: usize| -> usize {
        basins[g]
            .members
            .iter()
            .filter(|&&i| !explorers[i].from_fork)
            .count()
    };
    let rank_by_dispersed = |indices: &mut [usize]| {
        indices.sort_by_key(|&g| {
            (
                std::cmp::Reverse(dispersed_starts(g)),
                std::cmp::Reverse(independent_members(g)),
                g,
            )
        });
    };
    let assigned = if basins.is_empty() {
        Vec::new()
    } else if basins.len() == 1 {
        vec![0; n_chains]
    } else if cut_short
        && basins
            .iter()
            .any(|b| !b.mass.is_some_and(is_calibrated_mass))
    {
        let mut calibrated: Vec<usize> = (0..basins.len())
            .filter(|&g| basins[g].mass.is_some_and(is_calibrated_mass))
            .collect();
        let mut uncalibrated: Vec<usize> = (0..basins.len())
            .filter(|&g| !basins[g].mass.is_some_and(is_calibrated_mass))
            .collect();
        rank_by_dispersed(&mut uncalibrated);
        if calibrated.is_empty() {
            uncalibrated.into_iter().cycle().take(n_chains).collect()
        } else {
            // Preserve calibrated-basin protection even when cut short: calibrated basins receive
            // at least `ceil(n_chains / 2)` chains (never starved by uncalibrated basins), while
            // remaining slots go to the top uncalibrated basins ranked by dispersed `starts`.
            calibrated.sort_by(|&a, &b| {
                let va = basins[a].mass.map_or(f64::NEG_INFINITY, |m| m.value);
                let vb = basins[b].mass.map_or(f64::NEG_INFINITY, |m| m.value);
                vb.total_cmp(&va)
                    .then_with(|| dispersed_starts(b).cmp(&dispersed_starts(a)))
                    .then_with(|| a.cmp(&b))
            });
            let n_uncal = (n_chains / 2).min(uncalibrated.len());
            let n_cal = n_chains - n_uncal;
            let cal_masses: Vec<Option<LogMass>> =
                calibrated.iter().map(|&g| basins[g].mass).collect();
            let mut rng = sampling::stream(run.seed, PhaseDomain::Pilot, 0, StreamTag::Resample, 0);
            let mut out: Vec<usize> = assign_chains(&cal_masses, n_cal, rng.uniform_f64())
                .into_iter()
                .map(|local| calibrated[local])
                .collect();
            if out.len() < n_cal {
                out.extend(calibrated.iter().copied().cycle().take(n_cal - out.len()));
            }
            out.extend(uncalibrated.into_iter().take(n_uncal));
            out
        }
    } else {
        let masses: Vec<Option<LogMass>> = basins.iter().map(|b| b.mass).collect();
        let mut rng = sampling::stream(run.seed, PhaseDomain::Pilot, 0, StreamTag::Resample, 0);
        let assigned = assign_chains(&masses, n_chains, rng.uniform_f64());
        if assigned.is_empty() {
            let mut order: Vec<usize> = (0..basins.len()).collect();
            rank_by_dispersed(&mut order);
            order.into_iter().cycle().take(n_chains).collect()
        } else {
            assigned
        }
    };
    let mut in_basin = vec![0_usize; basins.len()];
    let positions: Vec<Vec<f64>> = assigned
        .iter()
        .filter_map(|&g| {
            let members = &basins[g].members;
            if members.is_empty() {
                return None;
            }
            let nth = in_basin[g];
            in_basin[g] += 1;
            let member = members
                .iter()
                .cycle()
                .skip(nth % members.len())
                .take(members.len())
                .map(|&idx| &explorers[idx])
                .find(|e| !e.draws.is_empty() || !e.group_draws.is_empty())?;
            let draws = if !member.draws.is_empty() {
                &member.draws
            } else {
                &member.group_draws
            };
            let back = (nth / members.len()) * (draws.len() / 4).max(1);
            draws.get((draws.len() - 1).saturating_sub(back)).cloned()
        })
        .collect();
    let empty = in_basin.iter().filter(|n| **n == 0).count();
    let busiest = in_basin.iter().enumerate().max_by_key(|(_, n)| **n);
    let starts = busiest
        .filter(|_| positions.len() == n_chains)
        .map(|(g, _)| {
            let metric = basins[g].fit_metric(explorers);
            let d = metric.dim();
            let mut eps_vals: Vec<f64> = basins[g]
                .members
                .iter()
                .filter_map(|&i| {
                    let e = &explorers[i];
                    let base_eps = e.state.final_step_size();
                    let ratio =
                        metric_scale_ratio(e.log_det_inv_mass, metric.log_det_inv_mass(), d);
                    let scaled = base_eps * ratio;
                    (scaled.is_finite() && scaled > 0.0).then_some(scaled)
                })
                .collect();
            eps_vals.sort_by(f64::total_cmp);
            let step_size = if eps_vals.is_empty() {
                None
            } else {
                Some(f64::midpoint(
                    eps_vals[(eps_vals.len() - 1) / 2],
                    eps_vals[eps_vals.len() / 2],
                ))
            };
            BasinStarts {
                positions,
                metric,
                step_size,
            }
        });
    (starts, empty)
}

/// Difference between the two largest log masses.
fn gap_to_runner_up(masses: &[Option<LogMass>]) -> Option<f64> {
    let mut values: Vec<f64> = masses.iter().flatten().map(|m| m.value).collect();
    values.sort_by(|a, b| b.total_cmp(a));
    Some(values.first()? - values.get(1)?)
}

/// Chains to move at a warmup barrier, each with its donor and new position: those that
/// stalled, and those in a basin that holds a negligible share of the mass that the others
/// found. `log_density` is that of the coordinates in which the chains currently move, and
/// `ln_copies` bounds the number of copies of a basin.
pub(super) fn rescue_plan(
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    seed: u64,
    barrier: u64,
    ln_copies: f64,
    mut log_density: impl FnMut(&[f64]) -> f64,
    exhausted: impl Fn() -> bool,
) -> Vec<Option<(usize, Vec<f64>)>> {
    let mut plan = rescue_plan_for_barrier(states, metric, seed, barrier);
    let moving: Vec<usize> = (0..states.len())
        .filter(|&i| plan[i].is_none() && !states[i].adapter_histories().0.is_empty())
        .collect();
    let draws = |i: usize| states[i].adapter_histories().0;
    let levels: Vec<Vec<f64>> = (states.iter())
        .enumerate()
        .map(|(i, st)| match plan[i] {
            None => {
                let lp_hist = st.adapter_lp_hist();
                let d_hist = draws(i);
                if lp_hist.len() == d_hist.len() {
                    lp_hist.to_vec()
                } else {
                    d_hist.iter().map(|x| log_density(x)).collect()
                }
            }
            Some(_) => Vec::new(),
        })
        .collect();
    // Separate each chain's warmup history into a fixed pre-evaluation grouping prefix and a
    // strictly disjoint post-grouping evaluation suffix so `group_chains` never snoops the draws
    // scored by `log_mass`.
    let split_idx = |len: usize| -> usize { (len / 4).clamp(1, 32).min(len) };
    let group_chain = |i: usize| {
        let d = draws(i);
        let k = split_idx(d.len());
        Chain {
            draws: &d[..k],
            levels: &levels[i][..k],
            cuts: 0,
        }
    };
    let eval_chain = |i: usize| {
        let d = draws(i);
        let k = split_idx(d.len());
        Chain {
            draws: &d[k..],
            levels: &levels[i][k..],
            cuts: 0,
        }
    };
    let group_chains_input: Vec<Chain<'_>> = moving.iter().map(|&i| group_chain(i)).collect();
    let groups = group_chains(&group_chains_input, &mut log_density);
    let n = groups.iter().max().map_or(0, |g| g + 1);
    if n < 2 {
        return plan;
    }
    let members = |g: usize| -> Vec<usize> {
        moving
            .iter()
            .zip(&groups)
            .filter_map(|(&i, &h)| (h == g).then_some(i))
            .collect()
    };
    let masses: Vec<Option<LogMass>> = (0..n)
        .map(|g| {
            let chains: Vec<Chain<'_>> = members(g).into_iter().map(eval_chain).collect();
            let mut rng = sampling::stream(
                seed,
                PhaseDomain::Pilot,
                40_000 + g as u64,
                StreamTag::Proposal,
                barrier,
            );
            let mut mass = log_mass(&chains, n, &mut log_density, &mut rng)?;
            mass.upper += ln_copies;
            (!exhausted()).then_some(mass)
        })
        .collect();
    let out = negligible(&masses);
    let donors: Vec<usize> = (0..n)
        .filter(|&g| !out[g] && masses[g].is_some())
        .flat_map(members)
        .collect();
    let d = metric.dim();
    let (mut z, mut jitter) = (vec![0.0_f64; d], vec![0.0_f64; d]);
    for idx in (0..n).filter(|&g| out[g]).flat_map(members) {
        let Some(&donor) = donors.get(idx % donors.len().max(1)) else {
            break;
        };
        let mut rng = sampling::stream(
            seed,
            PhaseDomain::Pilot,
            50_000 + idx as u64,
            StreamTag::Proposal,
            barrier,
        );
        rng.fill_normal_f64(&mut z);
        metric.apply_whiten_forward(&z, &mut jitter);
        let position = states[donor]
            .theta
            .iter()
            .zip(&jitter)
            .map(|(t, j)| t + 0.12 * j)
            .collect();
        plan[idx] = Some((donor, position));
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::super::adaptive_walnuts::run_adaptive_walnuts_with_counter;
    use super::super::{CascadeConfig, CascadeDiagnostics};
    use super::*;
    use crate::cascade::plan::Stopwatch;
    use numenomics_core::simd;

    /// A round unit Gaussian, and a ridge `N(0, I + c 1 1ᵀ)` that is `gap` nats lighter. The
    /// score by median log-density and coordinate scales overrates the ridge
    /// (`scoreBias_ridge` in `BasinEvidence.lean`), and dispersed starts end up on it.
    struct RidgeTrap {
        d: usize,
        c: f64,
        gap: f64,
        distance: f64,
    }

    impl RidgeTrap {
        /// Offset of coordinate `j` from the ridge to the round basin, across the ridge.
        #[allow(clippy::cast_precision_loss)]
        fn offset(&self, j: usize) -> f64 {
            let step = self.distance / (self.d as f64).sqrt();
            if j.is_multiple_of(2) { step } else { -step }
        }

        #[allow(clippy::cast_precision_loss)]
        fn ridge_log_det(&self) -> f64 {
            (1.0 + self.d as f64 * self.c).ln()
        }

        /// How much the score adds to the log mass of the ridge.
        #[allow(clippy::cast_precision_loss)]
        fn score_bias(&self) -> f64 {
            let (d, c) = (self.d as f64, self.c);
            let precision = 1.0 - c / (1.0 + d * c);
            0.25 * d * ((1.0 + c).ln() - precision.ln()) - 0.5 * self.ridge_log_det()
        }

        fn in_round_basin(&self, x: &[f64]) -> bool {
            let along: f64 = (0..self.d).map(|j| x[j] * self.offset(j)).sum();
            along > 0.5 * self.distance * self.distance
        }

        fn scouted(&self) -> [DiscoveredBasin; 2] {
            let basin = |mode: Vec<f64>, scale: f64| DiscoveredBasin {
                mode_lp: self.log_density(&mode),
                mode,
                diag_scale: vec![scale; self.d],
                elbo: 0.0,
                weight: 0.5,
                hit_count: 1,
                converged: true,
                local_chol: None,
            };
            [
                basin(vec![0.0; self.d], 1.0),
                basin((0..self.d).map(|j| self.offset(j)).collect(), 1.0),
            ]
        }
    }

    impl Target for RidgeTrap {
        fn dim(&self) -> usize {
            self.d
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            let mut grad = vec![0.0; self.d];
            self.log_density_grad(x, &mut grad)
        }

        #[allow(clippy::cast_precision_loss)]
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            let shrink = self.c / (1.0 + self.d as f64 * self.c) * x.iter().sum::<f64>();
            let round: f64 = (0..self.d)
                .map(|j| -0.5 * (x[j] - self.offset(j)).powi(2))
                .sum();
            let ridge = -0.5 * (simd::dot(x, x) - shrink * x.iter().sum::<f64>())
                - 0.5 * self.ridge_log_det()
                - self.gap;
            let top = round.max(ridge);
            let lp = top + ((round - top).exp() + (ridge - top).exp()).ln();
            let share = (round - lp).exp();
            for (j, g) in grad.iter_mut().enumerate() {
                *g = -share * (x[j] - self.offset(j)) - (1.0 - share) * (x[j] - shrink);
            }
            lp
        }

        fn normalization(&self) -> NormalizationProvenance {
            NormalizationProvenance::Unknown
        }
    }

    fn explore(target: &RidgeTrap, seed: u64) -> (Option<BasinStarts>, BasinReport) {
        let scouted = target.scouted();
        explore_basins(
            target,
            seed,
            &scouted.iter().collect::<Vec<_>>(),
            scouted.len(),
            4,
            &EvalBudget::new(u64::MAX),
            WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            true,
            None,
        )
    }

    /// Without a converged start the untempered explorers search by pairs, and the threads that run
    /// them do not matter.
    #[test]
    fn lanes_do_not_depend_on_threads() {
        let target = RidgeTrap {
            d: 10,
            c: 30.0,
            gap: 0.0,
            distance: 14.0,
        };
        let search = |converged: bool, parallel: bool| {
            let [mut ridge, _] = target.scouted();
            ridge.converged = converged;
            let budget = EvalBudget::new(u64::MAX);
            let window = WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            };
            let (starts, report) = explore_basins(
                &target,
                2,
                &[&ridge],
                usize::from(converged),
                4,
                &budget,
                window,
                parallel,
                None,
            );
            (starts.expect("starts").positions, report, budget.used())
        };
        let serial = search(false, false);
        // The screen does not stop before all lanes ran.
        let lanes = N_DISPERSED - N_TEMPERED;
        assert!(serial.1.n_explorers > lanes, "{}", serial.1);
        assert_eq!(serial, search(false, true));
        assert_ne!(serial.0, search(true, true).0);
    }

    /// Two basins of equal mass: whenever the budget ends the search, both keep chains, or the
    /// search says that it knows nothing.
    #[test]
    fn a_search_cut_short_drops_no_basin() {
        let target = RidgeTrap {
            d: 8,
            c: 4.0,
            gap: 0.0,
            distance: 14.0,
        };
        let scouted = target.scouted();
        let search = |stop: u64| {
            let budget = EvalBudget::new(u64::MAX);
            let window = WarmupWindow {
                stop,
                deadline: None,
            };
            let scouted: Vec<_> = scouted.iter().collect();
            let found = explore_basins(
                &target,
                3,
                &scouted,
                scouted.len(),
                4,
                &budget,
                window,
                false,
                None,
            );
            (found, budget.used())
        };
        let ((whole, report), cost) = search(u64::MAX);
        assert!(whole.is_some() && !report.cut_short, "{report}");
        let (mut unweighed, mut partly) = (0, 0);
        for part in 1..48 {
            let ((starts, report), used) = search(cost * part / 48);
            assert!(used <= cost * part / 48);
            assert!(report.cut_short, "{part}: {report}");
            assert!(report.to_string().contains("the budget ended"), "{report}");
            assert_eq!(report.n_negligible, 0, "{part}: {report}");
            let Some(starts) = starts else {
                assert_eq!(report.n_basins, 0, "{part}: {report}");
                unweighed += 1;
                continue;
            };
            partly += 1;
            let round = (starts.positions.iter())
                .filter(|x| target.in_round_basin(x))
                .count();
            assert!((1..4).contains(&round), "{part}: {round} {report}");
        }
        assert!(unweighed > 0 && partly > 0, "{unweighed} {partly}");
    }

    /// A search that uses up the warmup leaves the kernel enough to adapt, and the run says so.
    #[test]
    fn the_kernel_warms_up_after_a_search_cut_short() {
        let target = RidgeTrap {
            d: 8,
            c: 4.0,
            gap: 0.0,
            distance: 3.0,
        };
        let cfg = CascadeConfig {
            max_evals: 0,
            n_chains: 4,
            draws_per_chain: 200,
            seed: 5,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        for warm_stop in [300, 3_000, 30_000] {
            let out = run_adaptive_walnuts_with_counter(
                &target,
                &cfg,
                &target.scouted(),
                &EvalBudget::new(1_000_000),
                None,
                Stopwatch::start(),
                None,
                None,
                warm_stop,
                CascadeDiagnostics::default(),
            );
            let diag = &out.diagnostics;
            assert_eq!(out.abstain_reason, None, "{warm_stop}");
            assert_eq!(diag.draws_per_chain, 200, "{warm_stop}");
            assert!(diag.step_size > 0.05, "{warm_stop}: {}", diag.step_size);
        }
    }

    /// The score puts the ridge 25 nats ahead although it is 30 nats lighter.
    #[test]
    fn starts_every_chain_in_the_heavy_basin_where_the_score_errs() {
        let target = RidgeTrap {
            d: 40,
            c: 400.0,
            gap: 30.0,
            distance: 14.0,
        };
        assert!(target.score_bias() - target.gap > 20.0);
        for seed in 0..3 {
            let (starts, report) = explore(&target, seed);
            let starts = starts.expect("starts");
            assert!(report.n_negligible >= 1, "seed {seed}: {report}");
            assert_eq!(starts.positions.len(), 4);
            for x in &starts.positions {
                assert!(target.in_round_basin(x), "seed {seed}: {report}");
            }
        }
    }

    /// Two basins of equal mass both keep their chains, whatever the score says.
    #[test]
    fn keeps_basins_of_equal_mass() {
        let target = RidgeTrap {
            d: 20,
            c: 100.0,
            gap: 0.0,
            distance: 14.0,
        };
        assert!(target.score_bias() > 15.0);
        for seed in 0..3 {
            let (starts, report) = explore(&target, seed);
            let positions = starts.expect("starts").positions;
            let round = positions
                .iter()
                .filter(|x| target.in_round_basin(x))
                .count();
            assert_eq!(report.n_negligible, 0, "seed {seed}: {report}");
            assert!((1..=3).contains(&round), "seed {seed}: {round} of 4");
        }
    }

    /// Chains that moved for `steps` transitions from the given positions.
    fn chains(target: &RidgeTrap, from: &[Vec<f64>], steps: usize) -> Vec<PooledChainState> {
        let nuts = NutsConfig::default();
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);
        from.iter()
            .enumerate()
            .map(|(i, x)| {
                let mut eval = CascadeTargetEval::new(target, None, &[]);
                let lane = u32::try_from(i).expect("few chains");
                let mut state =
                    init_pooled_chain_with_metric(&mut eval, target.d, lane, 9, &nuts, &[x], &unit)
                        .expect("start");
                run_pooled_warmup_window_until(
                    &mut state,
                    &mut eval,
                    &unit,
                    0,
                    steps,
                    20,
                    steps,
                    20,
                    9,
                    &nuts,
                    |_, _| {},
                    || false,
                )
                .expect("window");
                state
            })
            .collect()
    }

    #[test]
    fn moves_chains_out_of_a_basin_only_if_it_is_negligible() {
        for (gap, moved) in [(60.0, true), (0.0, false)] {
            let target = RidgeTrap {
                d: 4,
                c: 20.0,
                gap,
                distance: 16.0,
            };
            let [ridge, round] = target.scouted().map(|b| b.mode);
            // Two independent chains in the trap basin satisfy `splitChainCrossFit_from_prod_evalue`,
            // so `rescue_plan` rescues them iff the trap is provably negligible.
            let states = chains(
                &target,
                &[round.clone(), ridge.clone(), ridge.clone(), round.clone()],
                200,
            );
            assert!(!target.in_round_basin(&states[1].theta));
            assert!(!target.in_round_basin(&states[2].theta));
            let unit = LowRankDiagMetric::diagonal(&[1.0; 4]);
            let plan = rescue_plan(
                &states,
                &unit,
                1,
                1,
                0.0,
                |x| target.log_density(x),
                || false,
            );
            assert!(plan[0].is_none() && plan[3].is_none());
            assert_eq!(plan[1].is_some(), moved, "gap {gap}");
            assert_eq!(plan[2].is_some(), moved, "gap {gap}");
            // Without a budget to weigh basins, the density reads as zero and proves nothing.
            let spent = rescue_plan(
                &states,
                &unit,
                1,
                1,
                0.0,
                |x| target.log_density(x),
                || true,
            );
            assert!(spent.iter().all(Option::is_none));
            for idx in [1, 2] {
                if let Some((donor, x)) = &plan[idx] {
                    assert!(*donor == 0 || *donor == 3);
                    assert!(target.in_round_basin(x));
                }
            }

            // A single uncertified chain alone in the trap (no independent pilot) must NEVER
            // certify `negligible()`, even at `gap = 60.0`.
            let single_states = chains(&target, &[round.clone(), ridge, round], 200);
            assert!(!target.in_round_basin(&single_states[1].theta));
            let single_plan = rescue_plan(
                &single_states,
                &unit,
                1,
                1,
                0.0,
                |x| target.log_density(x),
                || false,
            );
            assert!(
                single_plan.iter().all(Option::is_none),
                "single uncertified chain in rescue_plan must never be dropped: {single_plan:?}"
            );
        }
    }

    /// When scout keeps one basin and prunes a spurious deep trap, the Stage-A progressive screen
    /// stops early with an honest Good-Turing bound and seeds warm starts + step size.
    #[test]
    fn progressive_screen_stops_early_with_honest_bound_on_unimodal_trap() {
        let target = RidgeTrap {
            d: 6,
            c: 1.0,
            gap: 40.0,
            distance: 12.0,
        };
        let [trap, heavy] = target.scouted();
        let (starts, report) = explore_basins(
            &target,
            7,
            &[&heavy, &trap],
            1,
            4,
            &EvalBudget::new(u64::MAX),
            WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            true,
            None,
        );
        let starts = starts.expect("starts");
        assert!(report.screened, "expected Stage-A early stop: {report}");
        assert_eq!(report.n_explorers, STAGE_A_DISPERSED.len() + 2);
        assert_eq!(report.n_surviving_basins(), 1);
        let min_honest_bound = 1.0 / (STAGE_A_DISPERSED.len() as f64 + 1.0);
        assert!(
            report.undiscovered + 1e-12 >= min_honest_bound,
            "undiscovered {} must not overclaim below {min_honest_bound}",
            report.undiscovered
        );
        assert!(
            starts.step_size.is_some_and(|s| s.is_finite() && s > 0.0),
            "expected finite positive seeded step size"
        );
        for x in &starts.positions {
            assert!(target.in_round_basin(x), "chain stuck in trap: {report}");
        }
    }

    /// Even if scout wrongly prunes the heavier mode (putting only the lighter ridge in
    /// `unpruned`), Stage A tests the pruned start, sees two surviving basins, escalates
    /// unconditionally to the full explorer fleet, and places every chain in the heavy mode.
    #[test]
    fn progressive_screen_escalates_when_heavy_mode_was_pruned() {
        let target = RidgeTrap {
            d: 16,
            c: 80.0,
            gap: 30.0,
            distance: 14.0,
        };
        let [ridge, round] = target.scouted();
        let (starts, report) = explore_basins(
            &target,
            11,
            &[&ridge, &round],
            1,
            4,
            &EvalBudget::new(u64::MAX),
            WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            true,
            None,
        );
        let starts = starts.expect("starts");
        assert!(!report.screened, "must escalate to Stage B: {report}");
        assert_eq!(report.n_explorers, N_DISPERSED + 2);
        assert!(report.n_negligible >= 1, "{report}");
        for x in &starts.positions {
            assert!(target.in_round_basin(x), "missed heavy mode: {report}");
        }
    }

    /// Equal-mass bimodal posterior with one mode placed in `pruned` escalates to the full fleet
    /// and retains both basins without dropping either.
    #[test]
    fn progressive_screen_escalates_on_equal_mass_bimodal_with_pruned_mode() {
        let target = RidgeTrap {
            d: 10,
            c: 30.0,
            gap: 0.0,
            distance: 14.0,
        };
        let [ridge, round] = target.scouted();
        let (starts, report) = explore_basins(
            &target,
            5,
            &[&ridge, &round],
            1,
            4,
            &EvalBudget::new(u64::MAX),
            WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            true,
            None,
        );
        let positions = starts.expect("starts").positions;
        assert!(
            !report.screened,
            "must escalate on equal-mass bimodal: {report}"
        );
        assert_eq!(report.n_explorers, N_DISPERSED + 2);
        assert_eq!(report.n_negligible, 0, "{report}");
        assert_eq!(report.n_surviving_basins(), 2, "{report}");
        let round_count = positions
            .iter()
            .filter(|x| target.in_round_basin(x))
            .count();
        assert!(
            (1..=3).contains(&round_count),
            "expected both basins populated, got {round_count} of 4"
        );
    }

    /// Regression test for Astra R2 P1 #1: aligning a pre-frozen Phase-0 `ScoutPilotRef` under a
    /// coordinate `SignedPermutation` preserves exact linear equivariance (`P L Lᵀ Pᵀ`) with zero
    /// data-dependent diagonal fallback, and fails closed (`false` / `None` -> `upper = +inf`) if
    /// the transformed Cholesky fails numerically.
    #[test]
    fn scout_pilot_alignment_preserves_equivariance_and_fails_closed() {
        use numenomics_core::rng::Substream;
        let d = 4;
        // Discover the full signed-permutation group B_4 on the isotropic standard Gaussian.
        let mut sym_rng = Substream::new(42, PhaseDomain::Pilot, 0, 0);
        let sym = CoordinateSymmetry::find(
            d,
            &[],
            |x, g| {
                for (gi, &xi) in g.iter_mut().zip(x) {
                    *gi = -xi;
                }
                -0.5 * simd::dot(x, x)
            },
            &mut sym_rng,
        )
        .expect("discover B_4 symmetry");
        let elements = sym.elements(512).expect("B_4 elements (|B_4| = 384)");
        // Pick a non-trivial move that both permutes coordinates and flips signs.
        let probe = vec![1.0, 2.0, 3.0, 4.0];
        let g = elements
            .into_iter()
            .find(|m| {
                let y = m.apply(&probe);
                y.iter().any(|&v| v < 0.0)
                    && y.iter()
                        .zip(&probe)
                        .any(|(&yi, &pi)| (yi.abs() - pi.abs()).abs() > 0.5)
            })
            .expect("non-trivial signed permutation");

        // Build a correlated SPD covariance `Sigma = I + 10 * v v^T` with non-zero mean.
        let v = [1.0_f64, -0.5, 0.75, -1.25];
        let mut cov = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] = 10.0 * v[i] * v[j] + if i == j { 1.0 } else { 0.0 };
            }
        }
        let mut chol = cov.clone();
        numenomics_ir::linalg::cholesky_f64(&mut chol, d).expect("SPD");
        let mean = vec![0.7, -1.3, 2.1, -0.4];
        let mut aligned = ScoutPilotRef {
            mean: mean.clone(),
            chol: chol.clone(),
        };
        assert!(
            aligned.apply_symmetry(&g),
            "exact SPD signed-permutation alignment must succeed"
        );
        assert_eq!(aligned.mean, g.apply(&mean));

        // Verify exact equivariance of quadratic form:
        // `(g(x) - g(mean))^T (L' L'^T)^{-1} (g(x) - g(mean)) == (x - mean)^T (L L^T)^{-1} (x - mean)`.
        for x in [
            vec![1.5, -0.2, 0.9, 1.1],
            vec![-2.0, 0.5, -1.0, 3.0],
            vec![0.1, 0.2, 0.3, 0.4],
        ] {
            let mut z_orig: Vec<f64> = x.iter().zip(&mean).map(|(a, b)| a - b).collect();
            crate::linalg::solve_lower(&chol, d, &mut z_orig);
            let gx = g.apply(&x);
            let mut z_moved: Vec<f64> = gx.iter().zip(&aligned.mean).map(|(a, b)| a - b).collect();
            crate::linalg::solve_lower(&aligned.chol, d, &mut z_moved);
            let q_orig = simd::dot(&z_orig, &z_orig);
            let q_moved = simd::dot(&z_moved, &z_moved);
            assert!(
                (q_orig - q_moved).abs() < 1e-11 * (1.0 + q_orig.abs()),
                "equivariance violated: orig={q_orig} vs moved={q_moved}"
            );
        }

        // Fail-closed check: a numerically singular Cholesky MUST return `false` instead of
        // silently substituting a diagonal fallback, and a failed binding / candidate must make
        // `match_scout_pilot` return `None` (so single-chain weighing yields `upper = +inf`).
        let mut singular_chol = vec![0.0_f64; d * d];
        singular_chol[0] = 1.0; // rank-1 -> Cholesky fails
        let mut singular = ScoutPilotRef {
            mean: mean.clone(),
            chol: singular_chol,
        };
        assert!(
            !singular.apply_symmetry(&g),
            "singular scout pilot must fail closed instead of falling back to diagonal"
        );
        // Unchanged on failure.
        assert_eq!(singular.mean, mean);

        let target = RidgeTrap {
            d,
            c: 1.0,
            gap: 40.0,
            distance: 12.0,
        };
        let budget = EvalBudget::new(u64::MAX);
        let run = Tournament {
            target: &target,
            seed: 9,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: vec![singular.clone()],
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; d]);
        let mut explorer = run
            .start(0, mean.clone(), false, &unit, false, 16, 4, 16, None)
            .expect("explorer");
        explorer.align_moves.push(g.clone());
        assert!(
            run.match_scout_pilot(&explorer).is_none(),
            "dispersed explorer matching singular aligned pilot must fail closed"
        );
        explorer.scout_pilot = PilotBinding::FailedAlignment;
        assert!(
            run.match_scout_pilot(&explorer).is_none(),
            "FailedAlignment binding must fail closed instead of matching scout_pilots"
        );
    }

    /// Regression test for Astra R2 P1 #2: Stage A→B escalation and multi-round (`round = 1, 2`)
    /// metric refitting must promote prior evaluation draws into `group_draws`, clear `draws`, and
    /// collect strictly fresh post-selection evaluation draws before calling `weigh` (zero reuse).
    #[test]
    fn stage_escalation_and_multi_round_refit_never_reuse_evaluation_draws() {
        let target = RidgeTrap {
            d: 6,
            c: 4.0,
            gap: 0.0,
            distance: 12.0,
        };
        let budget = EvalBudget::new(u64::MAX);
        let run = Tournament {
            target: &target,
            seed: 17,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);
        let [_, round_basin] = target.scouted();
        let mut explorer = run
            .start(
                0,
                round_basin.mode.clone(),
                false,
                &unit,
                false,
                SCREEN_APPROACH_STEPS,
                SCREEN_SETTLE_STEPS,
                SCREEN_FOLLOW_STEPS,
                None,
            )
            .expect("stage A explorer");

        let stage_a_group = explorer.group_draws.clone();
        let stage_a_eval = explorer.draws.clone();
        assert!(!stage_a_group.is_empty() && !stage_a_eval.is_empty());
        assert_eq!(explorer.draws.len(), explorer.levels.len());
        assert_eq!(explorer.draws.len(), explorer.grads.len());
        assert_eq!(explorer.eval_batch_id, 0);

        // 1. Stage A -> Stage B escalation: promote Stage-A evaluation draws and collect fresh batch.
        explorer.promote_draws_to_group_prefix();
        assert_eq!(explorer.group_draws, stage_a_eval);
        assert!(explorer.draws.is_empty() && explorer.levels.is_empty());
        assert_eq!(explorer.eval_batch_id, 1);
        run.continue_first_round(&mut explorer, 30);
        let stage_b_eval = explorer.draws.clone();
        assert_eq!(stage_b_eval.len(), 30);
        assert_eq!(explorer.draws.len(), explorer.levels.len());
        assert_eq!(explorer.draws.len(), explorer.grads.len());
        assert!(
            stage_b_eval.iter().all(|x| !stage_a_eval.contains(x)),
            "Stage B reused Stage A evaluation draws"
        );

        // 2. Round 1 metric refit: promote Stage-B draws and collect fresh Round-1 evaluation draws.
        explorer.promote_draws_to_group_prefix();
        assert_eq!(explorer.group_draws, stage_b_eval);
        assert_eq!(explorer.eval_batch_id, 2);
        run.explore(&mut explorer, 0, 1, unit.clone(), SETTLE_STEPS, 40);
        let round1_eval = explorer.draws.clone();
        assert_eq!(round1_eval.len(), 40);
        assert!(
            round1_eval.iter().all(|x| !stage_b_eval.contains(x)),
            "Round 1 reused Stage B evaluation draws"
        );

        // 3. Round 2 metric refit: promote Round-1 draws (NOT appending onto Round 1!) and collect
        //    strictly fresh Round-2 evaluation draws.
        explorer.promote_draws_to_group_prefix();
        assert_eq!(explorer.group_draws, round1_eval);
        assert_eq!(explorer.draws.len(), 0);
        assert_eq!(explorer.eval_batch_id, 3);
        run.explore(&mut explorer, 0, 2, unit, SETTLE_STEPS, 40);
        let round2_eval = explorer.draws.clone();
        assert_eq!(round2_eval.len(), 40);
        assert!(
            round2_eval.iter().all(|x| !round1_eval.contains(x)),
            "Round 2 reused Round 1 evaluation draws"
        );
    }

    /// Regression test for Astra R3 cached-`LogMass` regrouping edge case:
    /// 1. Splitting a cached basin into strict subsets (`{0, 1, 2}` -> `{0, 1}` + `{2}`) must
    ///    NEVER inherit the parent basin's cached `LogMass` and must refresh stale evaluation
    ///    draws before calling `log_mass`, while an untouched sibling basin (`{3, 4}`) preserves
    ///    its exact cached `LogMass` without extra evaluation draws.
    /// 2. Merging a freshly explored member into a cached `rest` basin (`{0, 1}` + fresh `3`)
    ///    must NEVER reuse the old basin's cached `LogMass` or re-evaluate the `rest` members'
    ///    already-weighed draws, refreshing only the stale members before calling `log_mass`.
    #[test]
    fn cached_mass_requires_exact_membership_and_refreshes_stale_members() {
        let target = RidgeTrap {
            d: 4,
            c: 4.0,
            gap: 0.0,
            distance: 14.0,
        };
        let budget = EvalBudget::new(u64::MAX);
        let run = Tournament {
            target: &target,
            seed: 23,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);
        let [ridge_basin, round_basin] = target.scouted();
        let make_explorer = |idx: usize, pos: &Vec<f64>| {
            run.start(idx, pos.clone(), false, &unit, false, 24, 12, 40, None)
                .expect("start explorer")
        };

        // 5 explorers: lanes 0, 1, 2 in `round`; lanes 3, 4 in `ridge`.
        let mut explorers = vec![
            make_explorer(0, &round_basin.mode),
            make_explorer(1, &round_basin.mode),
            make_explorer(2, &round_basin.mode),
            make_explorer(3, &ridge_basin.mode),
            make_explorer(4, &ridge_basin.mode),
        ];

        // Round 0 weigh: establishes exact cached groups `{0, 1, 2}` and `{3, 4}` at `n_basins = 2`.
        let (b0, refresh0) = run.weigh(&mut explorers, 0).expect("round 0 weigh");
        assert_eq!(b0.len(), 2, "expected 2 basins initially");
        assert_eq!(refresh0, 0, "no stale refreshes in round 0");
        let round_mass_0 = explorers[0]
            .cached_mass
            .as_ref()
            .expect("cached round")
            .clone();
        let ridge_mass_0 = explorers[3]
            .cached_mass
            .as_ref()
            .expect("cached ridge")
            .clone();
        assert_eq!(round_mass_0.lanes, vec![0, 1, 2]);
        assert_eq!(round_mass_0.n_basins, 2);
        assert_eq!(ridge_mass_0.lanes, vec![3, 4]);
        assert_eq!(ridge_mass_0.n_basins, 2);
        assert!(round_mass_0.mass.is_some_and(|m| m.upper.is_finite()));
        assert!(ridge_mass_0.mass.is_some_and(|m| m.upper.is_finite()));

        // Scenario A: Split `{0, 1, 2}` into `{0, 1}` and `{2}` (`n_basins` increases `2 -> 3`).
        // Neither subset may inherit `round_mass_0`, AND untouched sibling `{3, 4}` must ALSO
        // invalidate its `n_basins = 2` cache (looser Bonferroni bound) and refresh at `n = 3`.
        let old_draws_0 = explorers[0].draws.clone();
        let old_draws_1 = explorers[1].draws.clone();
        let old_draws_2 = explorers[2].draws.clone();
        let old_draws_3 = explorers[3].draws.clone();
        let old_draws_4 = explorers[4].draws.clone();
        let shifted_group = vec![vec![50.0, 50.0, 50.0, 50.0]; explorers[2].group_draws.len()];
        let shifted_levels: Vec<f64> = shifted_group
            .iter()
            .map(|x| target.log_density(x))
            .collect();
        explorers[2].group_draws = shifted_group;
        explorers[2].group_levels = shifted_levels;

        let (b1, refresh1) = run.weigh(&mut explorers, 1).expect("round 1 split weigh");
        assert_eq!(b1.len(), 3, "expected 3 basins after split");
        assert!(
            refresh1 > 0,
            "refresh transition evals must be reported separately from weigh_evals"
        );

        let split_pair = explorers[0]
            .cached_mass
            .as_ref()
            .expect("cached {0, 1}")
            .clone();
        let split_singleton = explorers[2]
            .cached_mass
            .as_ref()
            .expect("cached {2}")
            .clone();
        let ridge_mass_n3 = explorers[3]
            .cached_mass
            .as_ref()
            .expect("refreshed {3, 4} at n=3")
            .clone();
        assert_eq!(split_pair.lanes, vec![0, 1]);
        assert_eq!(split_pair.n_basins, 3);
        assert_eq!(split_singleton.lanes, vec![2]);
        assert_eq!(split_singleton.n_basins, 3);
        assert_eq!(ridge_mass_n3.lanes, vec![3, 4]);
        assert_eq!(ridge_mass_n3.n_basins, 3);
        assert!(
            split_singleton
                .mass
                .is_some_and(|m| m.upper.is_infinite() && m.upper.is_sign_positive()),
            "singleton split without pilot must NOT inherit parent finite upper: {split_singleton:?}"
        );
        for (idx, old_draws) in [
            (0, &old_draws_0),
            (1, &old_draws_1),
            (2, &old_draws_2),
            (3, &old_draws_3),
            (4, &old_draws_4),
        ] {
            assert_eq!(explorers[idx].eval_batch_id, 1, "explorer {idx}");
            assert!(
                explorers[idx].draws.iter().all(|x| !old_draws.contains(x)),
                "stale member {idx} draws were reused after n_basins 2->3 split"
            );
        }

        // Scenario B: Merge fresh member 2 back into cached `{0, 1}` (`n_basins` decreases `3 -> 2`).
        // Stale `rest` members 0 and 1 MUST refresh before weighing `{0, 1, 2}`, while untouched
        // sibling `{3, 4}` has exact lane match AND `cached.n_basins = 3 >= 2` so it reuses its
        // stricter cached bound with zero refreshes.
        let rest_old_0 = explorers[0].draws.clone();
        let rest_old_1 = explorers[1].draws.clone();
        let ridge_draws_n3_3 = explorers[3].draws.clone();
        let ridge_draws_n3_4 = explorers[4].draws.clone();
        explorers[2].promote_draws_to_group_prefix();
        explorers[2].group_draws = explorers[0].group_draws.clone();
        explorers[2].group_levels = explorers[0].group_levels.clone();
        run.explore(&mut explorers[2], 2, 2, unit, SETTLE_STEPS, 40);
        let fresh_2_draws = explorers[2].draws.clone();
        let fresh_2_batch = explorers[2].eval_batch_id;
        assert!(explorers[2].cached_mass.is_none());

        let (b2, refresh2) = run.weigh(&mut explorers, 2).expect("round 2 merge weigh");
        assert_eq!(b2.len(), 2, "expected 2 basins after merge back");
        assert!(refresh2 > 0, "stale rest members 0 and 1 must be refreshed");

        assert_eq!(explorers[0].eval_batch_id, 2);
        assert_eq!(explorers[1].eval_batch_id, 2);
        assert_eq!(explorers[2].eval_batch_id, fresh_2_batch);
        assert!(
            explorers[0].draws.iter().all(|x| !rest_old_0.contains(x)),
            "stale rest member 0 draws were reused after merge"
        );
        assert!(
            explorers[1].draws.iter().all(|x| !rest_old_1.contains(x)),
            "stale rest member 1 draws were reused after merge"
        );
        assert_eq!(explorers[2].draws, fresh_2_draws);
        let merged_cache = explorers[0]
            .cached_mass
            .as_ref()
            .expect("merged cache")
            .clone();
        assert_eq!(merged_cache.lanes, vec![0, 1, 2]);
        assert_eq!(merged_cache.n_basins, 2);
        assert_eq!(
            explorers[2].cached_mass.as_ref().expect("lane 2 cache"),
            &merged_cache
        );
        // Untouched `{3, 4}` (`n_basins = 3 >= 2`) keeps its cached mass with zero refreshes.
        assert_eq!(explorers[3].eval_batch_id, 1);
        assert_eq!(explorers[4].eval_batch_id, 1);
        assert_eq!(explorers[3].draws, ridge_draws_n3_3);
        assert_eq!(explorers[4].draws, ridge_draws_n3_4);
        assert_eq!(
            explorers[3].cached_mass.as_ref().expect("untouched 3"),
            &ridge_mass_n3
        );
    }

    /// Regression test for Astra R4 #2: failed or budget-exhausted stale refreshes must fail
    /// closed (`weigh` returns `None`) instead of weighing empty draws, and `starts` must never
    /// panic on unchecked indexing when an explorer has empty `draws`.
    #[test]
    fn failed_or_empty_refresh_fails_closed_and_starts_guards_empty_draws() {
        let target = RidgeTrap {
            d: 4,
            c: 4.0,
            gap: 0.0,
            distance: 14.0,
        };
        let budget = EvalBudget::new(u64::MAX);
        let run = Tournament {
            target: &target,
            seed: 29,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);
        let [ridge_basin, round_basin] = target.scouted();
        let mut explorers = vec![
            run.start(
                0,
                round_basin.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("e0"),
            run.start(
                1,
                round_basin.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("e1"),
            run.start(
                2,
                ridge_basin.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("e2"),
        ];
        // Establish initial cache at `n_basins = 2`.
        let (basins0, _) = run.weigh(&mut explorers, 0).expect("initial weigh");
        assert_eq!(basins0.len(), 2);

        // Force a stale refresh (invalidate lane 0's cached lane set) under a tight budget that
        // runs out during refresh: `weigh` MUST fail closed (`None`) instead of weighing empty
        // draws.
        if let Some(c) = explorers[0].cached_mass.as_mut() {
            c.n_basins = 1; // strictly less than n=2 -> triggers stale refresh
        }
        let tight_stop = budget.used() + 50;
        let tight_run = Tournament {
            target: &target,
            seed: 29,
            budget: &budget,
            window: WarmupWindow {
                stop: tight_stop,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        assert!(
            tight_run.weigh(&mut explorers, 1).is_none(),
            "budget-exhausted stale refresh must fail closed"
        );

        // `starts` must never panic even if an explorer's `draws` (or both `draws` and
        // `group_draws`) are empty.
        explorers[0].draws.clear();
        explorers[1].draws.clear();
        let (maybe_starts, _) = starts(&run, &explorers, &basins0, 4, true);
        assert!(
            maybe_starts.is_some(),
            "starts should safely fall back to group_draws when draws is empty"
        );
        for e in &mut explorers {
            e.draws.clear();
            e.group_draws.clear();
        }
        let (empty_starts, _) = starts(&run, &explorers, &basins0, 4, true);
        assert!(
            empty_starts.is_none(),
            "starts must return None without panicking when all draw buffers are empty"
        );
    }

    /// Regression test for `#397` Part 2: `match_scout_pilot` MUST fail closed (`None`) unless
    /// BOTH `||L⁻¹(c - μ)||² / d <= 16.0` AND no log-density barrier separates the explorer's
    /// pre-evaluation centre from the pilot centre — for both `Unbound` dispersed explorers AND
    /// `Bound` explorers that migrated away from their initial scout pilot.
    #[test]
    fn match_scout_pilot_enforces_whitened_distance_barrier_and_bound_migration() {
        let d = 6;
        let target = RidgeTrap {
            d,
            c: 4.0,
            gap: 32.0,
            distance: 14.0,
        };
        let [trap_scout, true_scout] = target.scouted();
        let true_pilot = ScoutPilotRef {
            mean: true_scout.mode.clone(),
            chol: ScoutPilotRef::diag_chol(&vec![1.0; d]),
        };
        // A wide pilot centered at the true mode whose whitened distance reaches the trap
        // (`||L⁻¹(c - μ)||² / d <= 16.0`) while STILL separated by a deep log-density barrier.
        let wide_true_pilot = ScoutPilotRef {
            mean: true_scout.mode.clone(),
            chol: ScoutPilotRef::diag_chol(&vec![4.0; d]),
        };
        let budget = EvalBudget::new(u64::MAX);
        let run_true_only = Tournament {
            target: &target,
            seed: 397,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: vec![true_pilot.clone()],
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; d]);

        // 1. Unbound explorer sitting in the `-32`-nat trap (14σ away from true mode):
        //    MUST NOT bind to the true mode's pilot.
        let mut trap_explorer = run_true_only
            .start(
                0,
                trap_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("trap explorer");
        assert!(
            !target.in_round_basin(&centre(&trap_explorer.group_draws)),
            "trap explorer unexpectedly left trap"
        );
        assert!(
            run_true_only.match_scout_pilot(&trap_explorer).is_none(),
            "Unbound trap explorer must reject distant true-mode pilot"
        );

        // 2. Wide pilot that satisfies `||L⁻¹(c - μ)||² / d <= 16.0` at the trap centre,
        //    but is separated from the trap by a log-density barrier: MUST STILL be rejected.
        let dist_wide = wide_true_pilot
            .whitened_dist_sq_per_dim(&centre(&trap_explorer.group_draws))
            .expect("finite whitened dist");
        assert!(
            dist_wide <= MAX_PILOT_WHITENED_DIST_SQ_PER_DIM,
            "test setup requires wide pilot within whitened radius: {dist_wide}"
        );
        let run_wide_only = Tournament {
            target: &target,
            seed: 397,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: vec![wide_true_pilot.clone()],
        };
        assert!(
            run_wide_only.match_scout_pilot(&trap_explorer).is_none(),
            "barrier-separated pilot must be rejected even within whitened radius"
        );

        // 3. `Bound` explorer that migrated away from its initial pilot (bound to `true_pilot`
        //    or `wide_true_pilot` while sitting in the trap): MUST be rejected (no stale pilot).
        trap_explorer.scout_pilot = PilotBinding::Bound(true_pilot.clone());
        assert!(
            run_true_only.match_scout_pilot(&trap_explorer).is_none(),
            "Bound explorer that migrated away from its pilot must be rejected"
        );
        trap_explorer.scout_pilot = PilotBinding::Bound(wide_true_pilot);
        assert!(
            run_true_only.match_scout_pilot(&trap_explorer).is_none(),
            "Bound explorer separated by a barrier from its pilot must be rejected"
        );

        // 4. Positive control: explorer genuinely in the true mode matches `true_pilot`.
        let true_explorer = run_true_only
            .start(
                1,
                true_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                Some(true_pilot),
            )
            .expect("true explorer");
        assert!(
            target.in_round_basin(&centre(&true_explorer.group_draws)),
            "true explorer unexpectedly left true mode"
        );
        assert!(
            run_true_only.match_scout_pilot(&true_explorer).is_some(),
            "same-basin Bound explorer must keep its valid scout pilot"
        );
    }

    /// Regression test for `#397` Part 2: when a singleton explorer lands in a `-32`-nat trap
    /// with ONLY the true mode scouted (zero scout pilot for the trap), Round 1+ MUST fork a
    /// 2nd independent explorer in the singleton trap basin so cross-chain `log_mass` weighs and
    /// drops the trap, routing all 4 production chains to the true mode.
    #[test]
    fn singleton_trap_forks_second_explorer_and_drops_trap_in_rounds() {
        let target = RidgeTrap {
            d: 6,
            c: 4.0,
            gap: 32.0,
            distance: 14.0,
        };
        let [trap_scout, true_scout] = target.scouted();
        let budget = EvalBudget::new(u64::MAX);
        // Only the true mode is scouted (mirroring `friends_hmm_regime` where the trap was
        // entered by a dispersed explorer with no matching scout pilot).
        let (starts, report) = explore_basins(
            &target,
            1,
            &[&true_scout],
            1,
            4,
            &budget,
            WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            false,
            None,
        );
        let starts = starts.expect("starts");
        assert_eq!(starts.positions.len(), 4);
        for x in &starts.positions {
            assert!(
                target.in_round_basin(x),
                "every chain must start in the heavy mode, not the -32 nat trap: {report}"
            );
        }

        // Direct unit check on `fork_explorer`: produces a distinct lane, `starts == 0`
        // (preserving Good-Turing), empty `group_draws`, and valid initialized state in the trap.
        let run = Tournament {
            target: &target,
            seed: 1,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);
        let parent = run
            .start(
                0,
                trap_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("parent in trap");
        let forked = run
            .fork_explorer(&parent, 99, 1, &unit)
            .expect("forked explorer");
        assert_eq!(forked.lane, 99);
        assert_eq!(
            forked.starts, 0,
            "forked explorer must not count as dispersed start"
        );
        assert_eq!(forked.group_draws.len(), 0);
        assert!(forked.from_fork);
        assert!(matches!(forked.scout_pilot, PilotBinding::Unbound));
        assert!(!target.in_round_basin(&forked.state.theta));
    }

    /// Regression test for Astra R1 P0:
    /// 1. Collecting a forked explorer's grouping prefix in a separate prior phase freezes
    ///    `group_draws`/`group_levels` BEFORE evaluation starts, so subsequent divergences or
    ///    failures during the evaluation phase CANNOT alter `group_draws` or `group_chains`
    ///    membership.
    /// 2. Fork-derived cross-fit pairs (`from_fork == true`) MUST receive `upper = f64::INFINITY`
    ///    (honestly uncertified for `negligible()` dropping under
    ///    `splitChainCrossFit_from_prod_evalue`), while still supplying an accurate cross-fit
    ///    `value` so `assign_chains` routes all production chains to the heavy true mode.
    #[test]
    fn fork_grouping_prefix_is_frozen_before_eval_and_fork_evidence_is_uncertified_for_dropping() {
        use std::sync::atomic::{AtomicU64, Ordering};

        struct PostGroupDivergeTarget {
            inner: RidgeTrap,
            evals: AtomicU64,
            diverge_after: u64,
        }

        impl Target for PostGroupDivergeTarget {
            fn dim(&self) -> usize {
                self.inner.dim()
            }

            fn log_density(&self, x: &[f64]) -> f64 {
                let n = self.evals.fetch_add(1, Ordering::AcqRel);
                if n >= self.diverge_after {
                    f64::NEG_INFINITY
                } else {
                    self.inner.log_density(x)
                }
            }

            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let n = self.evals.fetch_add(1, Ordering::AcqRel);
                if n >= self.diverge_after {
                    grad.fill(0.0);
                    f64::NEG_INFINITY
                } else {
                    self.inner.log_density_grad(x, grad)
                }
            }

            fn normalization(&self) -> NormalizationProvenance {
                NormalizationProvenance::Unknown
            }
        }

        let base = RidgeTrap {
            d: 6,
            c: 4.0,
            gap: 32.0,
            distance: 14.0,
        };
        let [trap_scout, true_scout] = base.scouted();
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; base.d]);

        // Run A (clean target): fork -> Phase 1 frozen grouping prefix -> measure exact evals ->
        // Phase 2 evaluation draws.
        let clean_target = PostGroupDivergeTarget {
            inner: RidgeTrap {
                d: base.d,
                c: base.c,
                gap: base.gap,
                distance: base.distance,
            },
            evals: AtomicU64::new(0),
            diverge_after: u64::MAX,
        };
        let clean_budget = EvalBudget::new(u64::MAX);
        let clean_run = Tournament {
            target: &clean_target,
            seed: 41,
            budget: &clean_budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let parent_clean = clean_run
            .start(
                0,
                trap_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("clean parent");
        let mut forked_clean = clean_run
            .fork_explorer(&parent_clean, 50, 1, &unit)
            .expect("clean fork");
        assert!(clean_run.collect_fork_group_prefix(&mut forked_clean, 1, &unit));
        let evals_after_group_prefix = clean_target.evals.load(Ordering::Acquire);
        clean_run.collect_fork_eval_draws(&mut forked_clean, 1, &unit, 40);

        // Run B (diverges immediately after the grouping prefix finishes, during evaluation):
        let div_target = PostGroupDivergeTarget {
            inner: RidgeTrap {
                d: base.d,
                c: base.c,
                gap: base.gap,
                distance: base.distance,
            },
            evals: AtomicU64::new(0),
            diverge_after: evals_after_group_prefix + 5,
        };
        let div_budget = EvalBudget::new(u64::MAX);
        let div_run = Tournament {
            target: &div_target,
            seed: 41,
            budget: &div_budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let parent_div = div_run
            .start(
                0,
                trap_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                28,
                None,
            )
            .expect("div parent");
        let mut forked_div = div_run
            .fork_explorer(&parent_div, 50, 1, &unit)
            .expect("div fork");
        assert!(div_run.collect_fork_group_prefix(&mut forked_div, 1, &unit));
        div_run.collect_fork_eval_draws(&mut forked_div, 1, &unit, 40);

        // Grouping prefix & grouping membership MUST be bit-for-bit identical despite later
        // evaluation-window divergences!
        assert_eq!(forked_clean.group_draws, forked_div.group_draws);
        assert_eq!(forked_clean.group_levels, forked_div.group_levels);
        let g_clean = group_chains(
            &[parent_clean.group_chain(), forked_clean.group_chain()],
            |x| base.log_density(x),
        );
        let g_div = group_chains(&[parent_div.group_chain(), forked_div.group_chain()], |x| {
            base.log_density(x)
        });
        assert_eq!(g_clean, g_div);

        // Now verify `weigh`: a fork-derived pair in the `-32`-nat trap weighed alongside 2
        // genuinely independent explorers in the true mode MUST pin the forked trap's `upper` to
        // `+inf` (never claiming a certified `negligible()` drop), while still giving `assign_chains`
        // an accurate `-32`-nat gap so all 4 production chains go to the true mode!
        let mut parent_trap = parent_clean;
        let parent_lane = parent_trap.lane;
        parent_trap.promote_draws_to_group_prefix();
        clean_run.explore(&mut parent_trap, parent_lane, 1, unit.clone(), 20, 40);
        let true_a = clean_run
            .start(
                1,
                true_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                40,
                None,
            )
            .expect("true_a");
        let true_b = clean_run
            .start(
                2,
                true_scout.mode.clone(),
                false,
                &unit,
                false,
                20,
                8,
                40,
                None,
            )
            .expect("true_b");
        let mut all = vec![parent_trap, forked_clean, true_a, true_b];
        let (basins, _) = clean_run.weigh(&mut all, 1).expect("weigh");
        assert_eq!(
            basins.len(),
            2,
            "expected 2 basins (forked trap + true mode)"
        );
        let trap_basin = basins
            .iter()
            .find(|b| b.members.iter().any(|&i| all[i].from_fork))
            .expect("forked trap basin");
        let true_basin = basins
            .iter()
            .find(|b| b.members.iter().all(|&i| !all[i].from_fork))
            .expect("independent true basin");
        let trap_mass = trap_basin.mass.expect("forked trap weighed");
        let true_mass = true_basin.mass.expect("true basin weighed");
        assert!(
            trap_mass.upper.is_infinite() && trap_mass.upper.is_sign_positive(),
            "fork-derived pair MUST remain uncertified (upper = +inf) for dropping: {trap_mass:?}"
        );
        assert!(
            true_mass.upper.is_finite(),
            "independent pair must keep finite certified upper: {true_mass:?}"
        );
        assert_eq!(
            negligible(&[Some(true_mass), Some(trap_mass)]),
            [false, false],
            "fork-derived pair must NEVER be dropped via negligible()"
        );
        assert!(
            true_mass.value - trap_mass.value > 20.0,
            "fork cross-fit should still estimate ~32-nat trap gap: true={true_mass:?}, trap={trap_mass:?}"
        );
        for u in [0.01, 0.25, 0.5, 0.75, 0.99] {
            assert_eq!(
                assign_chains(&[Some(true_mass), Some(trap_mass)], 4, u),
                [0, 0, 0, 0],
                "all 4 chains must go to the true mode at u={u}"
            );
        }
    }

    /// Regression test for Astra R1 P1 #1 & P1 #2 fallback:
    /// 1. On `cut_short` with 2 uncalibrated 2-member basins (each containing 1 dispersed start +
    ///    1 zero-start fork) + 1 calibrated singleton + 2 production chains, the calibrated
    ///    singleton MUST be guaranteed a chain (never starved by fork-inflated member counts).
    /// 2. Among uncalibrated basins on `cut_short`, ranking uses dispersed `starts` (excluding
    ///    `starts == 0` forks) rather than raw `members.len()`.
    /// 3. When all surviving basins have unresolved `mass == None` (non-`cut_short`), `starts`
    ///    still falls back cleanly to dispersed-start round-robin without starving survivors.
    #[test]
    fn cut_short_ranks_by_dispersed_starts_and_protects_calibrated_singleton() {
        let target = RidgeTrap {
            d: 4,
            c: 4.0,
            gap: 0.0,
            distance: 14.0,
        };
        let [ridge, round] = target.scouted();
        let budget = EvalBudget::new(u64::MAX);
        let run = Tournament {
            target: &target,
            seed: 77,
            budget: &budget,
            window: WarmupWindow {
                stop: u64::MAX,
                deadline: None,
            },
            parallel: false,
            nuts: NutsConfig::default(),
            symmetry: None,
            scout_pilots: Vec::new(),
        };
        let unit = LowRankDiagMetric::diagonal(&vec![1.0; target.d]);

        let make_exp = |lane: usize, pos: &Vec<f64>, starts_cnt: usize, from_fork: bool| {
            let mut e = run
                .start(lane, pos.clone(), false, &unit, false, 16, 4, 16, None)
                .expect("explorer");
            e.starts = starts_cnt;
            e.from_fork = from_fork;
            e
        };

        // Basin 0: uncalibrated (None), 2 members (1 dispersed start + 1 zero-start fork) in ridge.
        // Basin 1: uncalibrated (+inf), 2 members (1 dispersed start + 1 zero-start fork) in ridge.
        // Basin 2: calibrated singleton (1 dispersed start) in round.
        let explorers = vec![
            make_exp(0, &ridge.mode, 1, false),
            make_exp(1, &ridge.mode, 0, true),
            make_exp(2, &ridge.mode, 1, false),
            make_exp(3, &ridge.mode, 0, true),
            make_exp(4, &round.mode, 1, false),
        ];
        let basins = vec![
            Basin {
                members: vec![0, 1],
                mass: None,
            },
            Basin {
                members: vec![2, 3],
                mass: Some(LogMass {
                    value: 10.0,
                    lower: -5.0,
                    upper: f64::INFINITY,
                }),
            },
            Basin {
                members: vec![4],
                mass: Some(LogMass {
                    value: 0.0,
                    lower: -1.5,
                    upper: 1.5,
                }),
            },
        ];

        // Astra's exact scenario: `n_chains = 2`, `cut_short = true`.
        let (found, _) = starts(&run, &explorers, &basins, 2, true);
        let positions = found.expect("starts").positions;
        assert_eq!(positions.len(), 2);
        let in_calibrated_round = positions
            .iter()
            .filter(|x| target.in_round_basin(x))
            .count();
        assert!(
            in_calibrated_round >= 1,
            "calibrated singleton MUST be guaranteed a chain on cut_short: got {in_calibrated_round} in round"
        );

        // All-uncalibrated `cut_short` ranking: 1-member basin with 2 dispersed starts MUST
        // outrank 2-member basin with 1 dispersed start + 1 zero-start fork.
        let explorers_rank = vec![
            make_exp(0, &ridge.mode, 1, false),
            make_exp(1, &ridge.mode, 0, true),
            make_exp(2, &round.mode, 2, false),
        ];
        let basins_rank = vec![
            Basin {
                members: vec![0, 1],
                mass: None,
            },
            Basin {
                members: vec![2],
                mass: None,
            },
        ];
        let (found_1, _) = starts(&run, &explorers_rank, &basins_rank, 1, true);
        let pos_1 = found_1.expect("1-chain start").positions;
        assert!(
            target.in_round_basin(&pos_1[0]),
            "2-dispersed-start singleton must outrank 1-start+1-fork basin on cut_short"
        );

        // Unresolved-survivor fallback (`cut_short = false`, all surviving basins have `None`):
        // must still return `n_chains` valid starts instead of starving all basins.
        let (found_unresolved, _) = starts(&run, &explorers_rank, &basins_rank, 2, false);
        let pos_u = found_unresolved
            .expect("unresolved fallback starts")
            .positions;
        assert_eq!(pos_u.len(), 2);
        assert_eq!(
            pos_u.iter().filter(|x| target.in_round_basin(x)).count(),
            1,
            "unresolved survivors must receive balanced round-robin allocation"
        );
    }
}
