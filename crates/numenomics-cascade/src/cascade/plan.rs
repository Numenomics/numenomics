//! **`CascadePlan`** (Cascade v0.5) — the two-phase posterior engine: a budget-adaptive warmup (at most
//! `warmup_frac` of the evaluation and wall-clock budgets) that discovers the geometry, then a
//! fixed-length multi-chain sampling phase on the remaining budget.
//!
//! Warmup ([`fit_cascade_plan`]):
//! 1. **Basins** — multi-path Pathfinder ([`multipath_basins`]) on ~10% of the budget; a tiny
//!    budget (`< 4 (d + 1)` evaluations) falls back to an origin anchor.
//! 2. **Conditional subspace** — [`discover_conditional_subspace`] at the dominant basin. Its
//!    Stage-0 gate declines constant-Hessian (Gaussian) targets in `<= 32` gradients (`r = 0`);
//!    hierarchies with a driver subspace get a [`MultiDriverCgtt`] (`r >= 1`) after a
//!    held-out residual and forward/inverse round-trip check, and the target is pulled back through [`CgttTarget`].
//! 3. **Routing** — separated modes, repeatedly folded planar ridges,
//!    distinct nested scales, or heavy tails (HZ-PSIS `k_hat > 0.45` confirmed
//!    by radial decay) select the [`MultiChartResidualBridge`] (defensive chart
//!    weight `>= 1 / (2 (B + 1))`, [`RadialF2`](crate::cascade::RadialF2) tails, DEO ladder sized
//!    to the sampling budget); a constant Hessian selects `ROW-MHMC` with Newton–Cholesky
//!    whitening when affordable, otherwise a fitted [`FrozenDplrHarmonic`].
//!    Everything else runs NUTS with a fixed metric and a warmup-selected
//!    WALNUTS policy in the whitened, pulled-back coordinates.
//!
//! [`certify_uncensored_coupled_burnin`] diagnoses a separate coupled kernel. Its
//! meeting counts give no guarantee for the fitted initial states, transitions or
//! replica state used here. Requiring a production certificate therefore causes
//! [`run_cascade`] to abstain before warmup.
//!
//! Every target evaluation goes through a [`BudgetedTarget`]: once the evaluation cap or the
//! deadline is reached it refuses further calls (`-inf`), the transition in flight is
//! discarded, and the run returns the completed draws — or abstains when fewer than two draws
//! per chain completed. All draws are pushed forward to the original `theta` coordinates.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use numenomics_algo::nuts::{
    LowRankDiagMetric, NutsConfig, NutsSegment, metric_scale_ratio, run_nuts_segment_until,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd;
use serde::{Deserialize, Serialize};

use crate::cascade::cgtt::MultiDriverCgtt;
use crate::cascade::discover::{DiscoveryConfig, discover_conditional_subspace_with_cancel};
use crate::cascade::engine::scout::DiscoveredBasin;
use crate::cascade::harmonic_window::{
    FrozenDplrHarmonic, RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState, WindowOrigin,
};
use crate::cascade::heavy_tail_probe::{HeavyTailProbeResult, probe_affine_radial_score};
use crate::cascade::multichart_tail::{
    BridgeBuildConfig, BridgeChart, BridgeRunConfig, BridgeState, ChartScale,
    MultiChartResidualBridge, StudentTMixture, basin_moments,
};
use crate::linalg;
use crate::sampling::{self, StreamTag};
use crate::target::{Target, TargetEvaluator};
use crate::tce::coupled::{CoupledConfig, coupled_meeting_times, mean_lagged_meeting_count};
use crate::tce::hmc::Metric;
use crate::tce::pathfinder::{MultipathReference, PathfinderConfig, multipath_basins};
use crate::tce::proposal::{GaussianProposal, Proposal};

// ------------------------------------------------------------------------------------------
// Clock (wall-clock budgets are unavailable on wasm32, where they are ignored).
// ------------------------------------------------------------------------------------------

#[cfg(not(target_arch = "wasm32"))]
mod clock {
    use std::time::{Duration, Instant};

    /// Start of a run.
    #[derive(Clone, Copy, Debug)]
    pub struct Stopwatch(Instant);

    impl Stopwatch {
        pub fn start() -> Self {
            Self(Instant::now())
        }
        pub fn elapsed(&self) -> f64 {
            self.0.elapsed().as_secs_f64()
        }
        /// Deadline `secs` after the start (`None` for a non-positive / non-finite budget).
        pub fn deadline(&self, secs: Option<f64>) -> Option<Deadline> {
            let s = secs?;
            (s.is_finite() && s > 0.0).then(|| Deadline(self.0 + Duration::from_secs_f64(s)))
        }
        /// Deadline `secs` from now (`None` for a non-positive / non-finite budget).
        pub fn deadline_from_now(&self, secs: Option<f64>) -> Option<Deadline> {
            let s = secs?;
            (s.is_finite() && s > 0.0)
                .then(|| Deadline(Instant::now() + Duration::from_secs_f64(s)))
        }
    }

    /// A wall-clock deadline.
    #[derive(Clone, Copy, Debug)]
    pub struct Deadline(Instant);

    impl Deadline {
        pub fn passed(&self) -> bool {
            Instant::now() >= self.0
        }
        pub fn remaining(&self) -> f64 {
            self.0
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
        }
    }
}

#[cfg(target_arch = "wasm32")]
mod clock {
    #[derive(Clone, Copy, Debug)]
    pub struct Stopwatch;

    impl Stopwatch {
        pub fn start() -> Self {
            Self
        }
        pub fn elapsed(&self) -> f64 {
            0.0
        }
        pub fn deadline(&self, _secs: Option<f64>) -> Option<Deadline> {
            None
        }
        pub fn deadline_from_now(&self, _secs: Option<f64>) -> Option<Deadline> {
            None
        }
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Deadline;

    impl Deadline {
        pub fn passed(&self) -> bool {
            false
        }
        pub fn remaining(&self) -> f64 {
            f64::INFINITY
        }
    }
}

pub use clock::{Deadline, Stopwatch};

// ------------------------------------------------------------------------------------------
// Configuration and output.
// ------------------------------------------------------------------------------------------

/// Production kernel of a [`CascadePlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CascadeKernel {
    /// Multinomial NUTS with a warmup-selected WALNUTS policy.
    WalnutsNuts,
    /// `ROW-MHMC` with a fitted frozen DPLR split-harmonic integrator.
    RowMhmc,
    /// Multi-chart latent residual bridge with DEO tempering.
    MultiChartBridge,
}

/// Inputs of [`run_cascade`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeRunConfig {
    /// Hard cap on target evaluations (values and gradients each count one), or `0` for
    /// Cascade's uncapped default warmup/production schedule (metering evaluations without
    /// mid-run cutoffs and using `thin = 1`).
    pub max_evals: usize,
    /// Optional wall-clock budget in seconds.
    pub max_seconds: Option<f64>,
    /// Number of chains `C`.
    pub n_chains: usize,
    /// Requested draws per chain `N`.
    pub draws_per_chain: usize,
    /// Share of the budgets spent on warmup (clamped to `[0.05, 0.5]`).
    pub warmup_frac: f64,
    /// Root seed.
    pub seed: u64,
    /// Require a TV certificate for the production chains. Currently this always abstains
    /// before fitting. For independent diagnostics use [`certify_uncensored_coupled_burnin`].
    pub require_coupled_burnin: bool,
    /// Run chains on Rayon workers (bit-identical to the sequential order).
    pub parallel_chains: bool,
    /// Allow the CGTT pullback (off: identity map, for ablations).
    pub enable_cgtt: bool,
    /// Force a production kernel instead of the routed one.
    pub force_kernel: Option<CascadeKernel>,
}

impl Default for CascadeRunConfig {
    fn default() -> Self {
        Self {
            max_evals: 100_000,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 500,
            warmup_frac: 0.25,
            seed: 0,
            require_coupled_burnin: false,
            parallel_chains: true,
            enable_cgtt: true,
            force_kernel: None,
        }
    }
}

/// Outcome of [`certify_uncensored_coupled_burnin`] for the standalone diagnostic kernel.
/// A completed batch can have a zero empirical count while its TV guarantee is vacuous.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "BurnInEvidence")]
pub struct CoupledBurnInCertification {
    /// All pairs completed and the deterministic TV upper bound reached 0.05 within the cap.
    pub certified: bool,
    /// Lag `L`.
    pub lag: usize,
    /// Pairs requested.
    pub n_pairs: usize,
    /// Pairs without an observed meeting, including invalid starts.
    pub n_censored: usize,
    /// Observed meeting times.
    pub meeting_times: Vec<usize>,
    /// TV upper bound at `burn_in` for a fresh marginal of the diagnostic kernel.
    /// The fallback `1` means no certificate.
    pub tv_upper: f64,
    /// Horizon certified using the caller's domination proof, if available.
    pub burn_in: Option<usize>,
    /// The caller required the certificate and it failed.
    pub abstain: bool,
    /// Whether a nonempty batch completed without censoring.
    pub pairs_complete: bool,
    /// First time the sample mean of lagged counts fell to 0.05 or less.
    /// Selected on the same batch, this time has no coverage guarantee.
    pub empirical_burn_in: Option<usize>,
    /// Sample mean at `empirical_burn_in`, withheld on incomplete batches.
    pub empirical_mean_count: Option<f64>,
    /// Per-step minorization coefficient from the frozen independence-MH component.
    pub imh_minorization: Option<f64>,
    /// Maximum horizon considered for the diagnostic.
    pub max_iters: usize,
}

// Recompute all derived fields on input. In particular, legacy reports labeled the
// sample mean as tv_upper and have no minorization evidence.
#[derive(Deserialize)]
struct BurnInEvidence {
    lag: usize,
    n_pairs: usize,
    n_censored: usize,
    meeting_times: Vec<usize>,
    #[serde(default)]
    max_iters: usize,
    #[serde(default)]
    imh_minorization: Option<f64>,
    certified: bool,
    abstain: bool,
}

impl From<BurnInEvidence> for CoupledBurnInCertification {
    fn from(data: BurnInEvidence) -> Self {
        Self::from_meetings(
            data.lag,
            data.n_pairs,
            data.n_censored,
            data.meeting_times,
            data.max_iters,
            data.imh_minorization,
            // A legacy success didn't record whether the certificate was required.
            data.abstain || data.certified,
        )
    }
}

/// Run diagnostics (serialized into the worker's `diagnostics_json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CascadeDiagnostics {
    /// Target dimension.
    pub dim: usize,
    /// Production kernel.
    pub kernel: Option<CascadeKernel>,
    /// Distinct basins found.
    pub n_basins: usize,
    /// Basins with ELBO weight `>= 2%`.
    pub n_basins_effective: usize,
    /// ELBO weights of the basins.
    pub basin_weights: Vec<f64>,
    /// Origin anchor used (tiny budget or failed Pathfinder).
    pub origin_anchor: bool,
    /// CGTT driver rank `r`.
    pub cgtt_rank: usize,
    /// Discovery ran.
    pub cgtt_attempted: bool,
    /// Stage 0 declined (constant Hessian).
    pub cgtt_declined_at_stage0: bool,
    /// Stage-0 gradient evaluations.
    pub cgtt_stage0_grad_evals: usize,
    /// All discovery gradient evaluations.
    pub cgtt_grad_evals: usize,
    /// Held-out certificate of the splitting.
    pub cgtt_certified: bool,
    /// Largest held-out residual used to screen the proposed splitting.
    #[serde(default)]
    pub cgtt_heldout_residual: f64,
    /// Max relative forward/inverse round-trip error.
    pub cgtt_round_trip_err: f64,
    /// HZ-PSIS `k_hat` of the dominant basin Gaussian (when measured).
    pub psis_k_hat: Option<f64>,
    /// Heavy-tail route taken.
    pub heavy_tailed: bool,
    /// Bridge chart weights (defensive first).
    pub bridge_weights: Vec<f64>,
    /// Charts with a radial tail map.
    pub bridge_radial_charts: usize,
    /// DEO ladder.
    pub bridge_betas: Vec<f64>,
    /// Mean adjacent-swap acceptance.
    pub bridge_swap_accept: Vec<f64>,
    /// Chart-jump acceptance.
    pub bridge_jump_accept: f64,
    /// Within-chart ROW-MHMC move rate.
    #[serde(default)]
    pub bridge_within_move: f64,
    /// Cold-replica chart occupancy (defensive first).
    pub bridge_cold_chart_occupancy: Vec<f64>,
    /// Low-rank terms of the fitted harmonic model.
    pub harmonic_rank: usize,
    /// `ROW-MHMC` window length (states).
    pub row_window_len: usize,
    /// Production step size (mean over chains).
    pub step_size: f64,
    /// Kept draw every `thin` transitions.
    pub thin: usize,
    /// Production divergences.
    pub n_divergent: u64,
    /// Production transitions that hit `max_tree_depth` without U-turning.
    #[serde(default)]
    pub n_max_treedepth: u64,
    /// Production transitions stopped by deterministic WALNUTS backward coarsening.
    #[serde(default)]
    pub n_walnuts_reversibility_rejects: u64,
    /// Evaluations spent in warmup.
    pub warmup_evals: u64,
    /// Evaluations spent sampling.
    pub sampling_evals: u64,
    /// Total evaluations.
    pub total_evals: u64,
    /// Evaluation cap.
    pub max_evals: u64,
    /// Warmup wall-clock seconds.
    pub warmup_seconds: f64,
    /// Evaluations spent in kernel-fitting warmup (trajectory only; excludes Pathfinder/CGTT/PSIS).
    #[serde(default)]
    pub kernel_warmup_evals: u64,
    /// Wall-clock seconds spent in kernel-fitting warmup (trajectory only).
    #[serde(default)]
    pub kernel_warmup_seconds: f64,
    /// Total wall-clock seconds.
    pub total_seconds: f64,
    /// Chains returned.
    pub n_chains: usize,
    /// Draws per chain returned.
    pub draws_per_chain: usize,
    /// Draws per chain requested.
    pub requested_draws_per_chain: usize,
    /// Standalone coupled diagnostics, if available. Retained for older worker reports.
    pub coupled: Option<CoupledBurnInCertification>,
    /// Free-form notes (fallbacks taken).
    pub notes: Vec<String>,
}

/// Output of [`run_cascade`].
#[derive(Clone, Debug, PartialEq)]
pub struct CascadeRunOutput {
    /// Draws `[C][N][D]` in the original coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (`C * N`, chain-major); `None` for exact MCMC.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention.
    pub abstained: bool,
    /// Why the run abstained.
    pub abstain_reason: Option<String>,
    /// Diagnostics.
    pub diagnostics: CascadeDiagnostics,
}

impl CascadeRunOutput {
    /// Chains `C`.
    pub fn n_chains(&self) -> usize {
        self.chains.len()
    }

    /// Draws per chain `N`.
    pub fn draws_per_chain(&self) -> usize {
        self.chains.first().map_or(0, Vec::len)
    }

    /// Chain-major flat draws (`C * N * D`).
    pub fn flat_draws(&self) -> Vec<f64> {
        self.chains.iter().flatten().flatten().copied().collect()
    }

    /// All draws pooled.
    pub fn pooled(&self) -> Vec<Vec<f64>> {
        self.chains.iter().flatten().cloned().collect()
    }

    fn abstain(reason: impl Into<String>, diagnostics: CascadeDiagnostics) -> Self {
        Self {
            chains: Vec::new(),
            log_weights: None,
            abstained: true,
            abstain_reason: Some(reason.into()),
            diagnostics,
        }
    }
}

// ------------------------------------------------------------------------------------------
// Budget guard.
// ------------------------------------------------------------------------------------------

/// Shared evaluation counter with a hard cap and optional fail-closed abort latch.
#[derive(Debug)]
pub struct EvalBudget {
    used: AtomicU64,
    cap: u64,
    aborted: AtomicBool,
}

impl EvalBudget {
    /// Counter with cap `cap`.
    pub const fn new(cap: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            cap,
            aborted: AtomicBool::new(false),
        }
    }

    /// Trip the fail-closed abort latch so every [`BudgetedTarget`] sharing this budget
    /// immediately stops issuing evaluations and stage loops unwind without burning remaining work.
    pub fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }

    /// Whether the fail-closed abort latch has been tripped.
    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    /// Evaluations taken so far.
    pub fn used(&self) -> u64 {
        self.used.load(Ordering::Relaxed)
    }

    /// Hard cap.
    pub const fn cap(&self) -> u64 {
        self.cap
    }

    /// Evaluations left under the cap.
    pub fn remaining(&self) -> u64 {
        self.cap.saturating_sub(self.used())
    }

    /// Charge `n` gradient-equivalent evaluations directly (e.g. metered HVP probes or
    /// conditional Schur lifts performed outside [`BudgetedTarget`]).
    pub fn add(&self, n: u64) {
        self.used.fetch_add(n, Ordering::Relaxed);
    }
}

use core::cell::Cell;

/// Batch flush threshold for uncapped [`BudgetedTarget`] instances so parallel chains do not
/// contend on `EvalBudget`'s shared `AtomicU64` cache line on every evaluation.
const BUDGET_BATCH_FLUSH: u64 = 32;

/// Maximum evaluations leased per shared-budget CAS in capped mode.
const MAX_LEASE_CHUNK: u64 = 256;

/// Adaptive lease fraction divisor: `chunk = min(256, max(1, remaining / 16))` so sibling
/// chains are never starved as the shared budget approaches `stop_at`.
const LEASE_FRACTION_DIV: u64 = 16;

/// Single-evaluation duration threshold (20 µs) above which deadline checks run on every
/// evaluation so slow targets have zero overshoot.
const DEADLINE_SLOW_EVAL_NS: u64 = 20_000;

/// Target wall-clock window between deadline polls (0.5 ms), keeping overshoot `< 1 ms`.
const DEADLINE_TARGET_WINDOW_NS: u64 = 500_000;

/// Remaining-time threshold (2 ms) below which deadline polling drops to stride `1`.
const DEADLINE_NEAR_EXPIRY_NS: u64 = 2_000_000;

/// Maximum evaluations between deadline polls when a [`Deadline`] is set.
const DEADLINE_MAX_STRIDE: u64 = 16;

/// Adaptive lease chunk `min(256, max(1, remaining / 16))` bounded by `[need, remaining]`.
#[inline]
fn adaptive_lease_chunk(remaining: u64, need: u64) -> u64 {
    let frac = (remaining / LEASE_FRACTION_DIV).clamp(1, MAX_LEASE_CHUNK);
    frac.max(need).min(remaining)
}

/// Convert `Deadline::remaining()` seconds to saturating nanoseconds (`u64::MAX` for infinite
/// deadlines such as on `wasm32`).
#[inline]
fn deadline_remaining_ns(d: Deadline) -> u64 {
    let rem = d.remaining();
    if !rem.is_finite() {
        u64::MAX
    } else if rem <= 0.0 {
        0
    } else {
        let ns = rem * 1e9;
        if ns >= u64::MAX as f64 {
            u64::MAX - 1
        } else {
            ns as u64
        }
    }
}

/// Adaptive deadline-check stride: `1` for slow targets (`> 20 µs/eval`), on the first poll,
/// or within `2 ms` of expiry, otherwise `1..=16` (targeting `<= 0.5 ms` between polls so
/// overshoot stays strictly bounded even on sudden slowdowns or repeated unsupported HVPs).
#[inline]
fn next_deadline_stride(rem_ns: u64, prev_rem_ns: u64, evals_since: u64) -> u64 {
    if rem_ns == u64::MAX {
        return DEADLINE_MAX_STRIDE;
    }
    if rem_ns <= DEADLINE_NEAR_EXPIRY_NS || prev_rem_ns == u64::MAX || evals_since == 0 {
        return 1;
    }
    let elapsed_ns = prev_rem_ns.saturating_sub(rem_ns);
    let ns_per_eval = elapsed_ns / evals_since.max(1);
    if ns_per_eval > DEADLINE_SLOW_EVAL_NS {
        1
    } else if let Some(target) = DEADLINE_TARGET_WINDOW_NS.checked_div(ns_per_eval) {
        target.clamp(1, DEADLINE_MAX_STRIDE)
    } else {
        DEADLINE_MAX_STRIDE
    }
}

/// Slow-path state for [`BudgetedTarget`], serialized only on chunk refill, refund, flush, and
/// deadline polling (the fast path remains lock-free).
struct BudgetSlowState {
    /// Capped mode: evaluations currently reserved from `budget` (`spent + pending`).
    local_reserved: u64,
    /// Remaining nanoseconds at the previous deadline check (`u64::MAX` = uninitialized).
    last_rem_ns: u64,
    /// Evaluations covered by the previous deadline polling window.
    deadline_window: u64,
    /// Most recent adaptive deadline polling stride (`1..=DEADLINE_MAX_STRIDE`).
    last_stride: u64,
}

/// Budget-guarded view of a target (`Sync`): each call takes one evaluation from the shared
/// [`EvalBudget`] (never past `stop_at` nor the hard cap), from an optional local allowance,
/// and only before the deadline.
///
/// In capped mode (`stop_at < u64::MAX`) evaluations are drawn from a safe atomic chunked
/// lease (`take = min(chunk, stop_at - cur)` with `chunk = min(256, max(1, remaining / 16))`),
/// so the fast path executes lock-free atomics without touching the shared `EvalBudget`
/// cache line and without calling `Instant::now()`. Refills, refunds, flushes, and deadline
/// polls serialize on a leaf mutex so concurrent threads sharing one `Arc<BudgetedTarget>`
/// never prematurely latch exhaustion while a sibling is publishing its chunk lease, and
/// deadline polling uses a separate non-refundable countdown that unsupported HVP refunds
/// can never reset. Unspent leased evaluations are refunded on [`Self::flush`] and [`Drop`],
/// preserving the hard-cap invariant `∑(spent_i + lease_i) = reserved <= stop_at <= cap` at
/// every instant.
///
/// A refused call returns `-inf` and latches [`Self::exhausted`]; callers discard the
/// transition in flight.
pub struct BudgetedTarget<'a> {
    inner: &'a dyn Target,
    budget: &'a EvalBudget,
    stop_at: u64,
    /// Exact committed evaluations consumed through this guard (never includes unspent leases).
    spent: AtomicU64,
    local_cap: u64,
    /// Uncapped mode: unflushed batch count. Capped mode: unspent pre-reserved lease.
    pending: AtomicU64,
    deadline: Option<Deadline>,
    /// Separate non-refundable countdown before the next deadline poll (never refunded on HVP).
    deadline_countdown: AtomicU64,
    /// Serializes slow-path refill, refund, flush, and deadline polling across shared callers.
    slow: Mutex<BudgetSlowState>,
    exhausted: AtomicBool,
}

impl Drop for BudgetedTarget<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

impl core::fmt::Debug for BudgetedTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BudgetedTarget")
            .field("dim", &self.inner.dim())
            .field("stop_at", &self.stop_at)
            .field("local_cap", &self.local_cap)
            .field("exhausted", &self.exhausted())
            .finish_non_exhaustive()
    }
}

impl<'a> BudgetedTarget<'a> {
    /// Guard taking at most `local_cap` evaluations and never moving the shared counter past
    /// `stop_at` (nor the hard cap).
    pub fn new(
        inner: &'a dyn Target,
        budget: &'a EvalBudget,
        stop_at: u64,
        local_cap: u64,
        deadline: Option<Deadline>,
    ) -> Self {
        Self {
            inner,
            budget,
            stop_at: stop_at.min(budget.cap),
            spent: AtomicU64::new(0),
            local_cap,
            pending: AtomicU64::new(0),
            deadline,
            deadline_countdown: AtomicU64::new(0),
            slow: Mutex::new(BudgetSlowState {
                local_reserved: 0,
                last_rem_ns: u64::MAX,
                deadline_window: 0,
                last_stride: 1,
            }),
            exhausted: AtomicBool::new(false),
        }
    }

    fn flush_locked(&self, st: &mut BudgetSlowState) {
        if self.stop_at == u64::MAX {
            let flushed = self.pending.swap(0, Ordering::AcqRel);
            if flushed > 0 {
                self.budget.used.fetch_add(flushed, Ordering::Relaxed);
            }
        } else {
            let unspent = self.pending.swap(0, Ordering::AcqRel);
            if unspent > 0 {
                st.local_reserved = st.local_reserved.saturating_sub(unspent);
                self.budget.used.fetch_sub(unspent, Ordering::Relaxed);
            }
        }
    }

    /// Flush batched uncapped evaluations into, or refund unspent capped leases back to, the
    /// shared [`EvalBudget`].
    pub fn flush(&self) {
        let mut st = self
            .slow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.flush_locked(&mut st);
    }

    /// A refused call happened or the shared [`EvalBudget`] was aborted fail-closed.
    pub fn exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Acquire) || self.budget.is_aborted()
    }

    /// Exact evaluations taken through this guard (excludes unspent pre-reserved leases).
    pub fn used(&self) -> u64 {
        self.spent.load(Ordering::Acquire)
    }

    /// Decrement the non-refundable deadline countdown on every attempted oracle call when a
    /// deadline is set, polling [`Deadline`] on exhaustion of the countdown.
    #[inline]
    fn check_deadline(&self, n: u64) -> bool {
        if self.deadline.is_none() {
            return true;
        }
        let mut cd = self.deadline_countdown.load(Ordering::Acquire);
        while cd >= n {
            match self.deadline_countdown.compare_exchange_weak(
                cd,
                cd - n,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cd = actual,
            }
        }
        self.poll_deadline_slow(n)
    }

    #[cold]
    fn poll_deadline_slow(&self, n: u64) -> bool {
        let Some(dl) = self.deadline else {
            return true;
        };
        let mut st = self
            .slow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.exhausted.load(Ordering::Acquire) {
            return false;
        }
        let mut cd = self.deadline_countdown.load(Ordering::Acquire);
        while cd >= n {
            match self.deadline_countdown.compare_exchange_weak(
                cd,
                cd - n,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cd = actual,
            }
        }
        if dl.passed() {
            self.exhausted.store(true, Ordering::Release);
            self.flush_locked(&mut st);
            return false;
        }
        let rem_ns = deadline_remaining_ns(dl);
        let prev_ns = core::mem::replace(&mut st.last_rem_ns, rem_ns);
        let stride = next_deadline_stride(rem_ns, prev_ns, st.deadline_window);
        st.last_stride = stride;
        st.deadline_window = stride.max(n);
        self.deadline_countdown
            .store(stride.saturating_sub(n), Ordering::Release);
        true
    }

    /// Atomically reserve `n` evaluations from both local and shared budgets.
    #[inline]
    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn take_n(&self, n: u64) -> bool {
        if n == 0 {
            return !self.exhausted();
        }
        if self.exhausted() {
            return false;
        }
        if !self.check_deadline(n) {
            return false;
        }
        if self.stop_at == u64::MAX {
            return self.take_n_uncapped(n);
        }
        // Fast path (capped): consume `n` from this guard's pre-reserved atomic lease.
        let mut cur_lease = self.pending.load(Ordering::Acquire);
        while cur_lease >= n {
            match self.pending.compare_exchange_weak(
                cur_lease,
                cur_lease - n,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.spent.fetch_add(n, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur_lease = actual,
            }
        }
        self.take_n_capped_slow(n)
    }

    #[cold]
    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn take_n_capped_slow(&self, n: u64) -> bool {
        let mut st = self
            .slow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.exhausted.load(Ordering::Acquire) {
            return false;
        }
        // Recheck `pending` under `slow` in case a sibling thread just refilled or refunded.
        let mut cur_lease = self.pending.load(Ordering::Acquire);
        while cur_lease >= n {
            match self.pending.compare_exchange_weak(
                cur_lease,
                cur_lease - n,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.spent.fetch_add(n, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur_lease = actual,
            }
        }
        // Reclaim any stranded sub-`n` lease (only possible when `n > 1`, e.g. HVP) so both
        // `local_reserved` and `budget.used` expose every unspent unit before checking availability.
        if cur_lease > 0 {
            let reclaimed = self.pending.swap(0, Ordering::AcqRel);
            if reclaimed > 0 {
                st.local_reserved = st.local_reserved.saturating_sub(reclaimed);
                self.budget.used.fetch_sub(reclaimed, Ordering::Relaxed);
            }
        }
        let local_avail = self.local_cap.saturating_sub(st.local_reserved);
        if local_avail < n {
            self.exhausted.store(true, Ordering::Release);
            return false;
        }
        let max_chunk = if self.deadline.is_some() && st.last_stride <= 1 {
            n
        } else {
            MAX_LEASE_CHUNK.max(n)
        }
        .min(local_avail);

        let mut actual = 0_u64;
        let budget_ok = self
            .budget
            .used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
                let avail = self.stop_at.saturating_sub(u);
                if avail < n {
                    return None;
                }
                let take = adaptive_lease_chunk(avail, n)
                    .min(max_chunk)
                    .max(n)
                    .min(avail);
                actual = take;
                Some(u + take)
            })
            .is_ok();
        if !budget_ok {
            self.exhausted.store(true, Ordering::Release);
            return false;
        }
        st.local_reserved += actual;
        if actual > n {
            self.pending.fetch_add(actual - n, Ordering::Release);
        }
        self.spent.fetch_add(n, Ordering::Relaxed);
        true
    }

    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn take_n_uncapped(&self, n: u64) -> bool {
        if self.local_cap == u64::MAX {
            self.spent.fetch_add(n, Ordering::Relaxed);
        } else {
            let local_ok = self
                .spent
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |u| {
                    u.checked_add(n).filter(|&next| next <= self.local_cap)
                })
                .is_ok();
            if !local_ok {
                self.exhausted.store(true, Ordering::Release);
                return false;
            }
        }
        let prev = self.pending.fetch_add(n, Ordering::Relaxed);
        if prev.saturating_add(n) >= BUDGET_BATCH_FLUSH {
            self.flush();
        }
        true
    }

    #[inline]
    fn take(&self) -> bool {
        self.take_n(1)
    }

    /// Refund `n` previously reserved evaluations without transiently underflowing
    /// `EvalBudget::used` and without resetting the non-refundable deadline countdown.
    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn refund_n(&self, n: u64) {
        let mut st = self
            .slow
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.spent.fetch_sub(n, Ordering::Relaxed);
        if self.stop_at == u64::MAX {
            let mut taken = 0_u64;
            let _ = self
                .pending
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |p| {
                    taken = p.min(n);
                    Some(p - taken)
                });
            let rem = n - taken;
            if rem > 0 {
                let _ = self
                    .budget
                    .used
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
                        Some(u.saturating_sub(rem))
                    });
            }
        } else if self.exhausted.load(Ordering::Acquire) {
            st.local_reserved = st.local_reserved.saturating_sub(n);
            self.budget.used.fetch_sub(n, Ordering::Relaxed);
        } else {
            // Return `n` back to this guard's pre-reserved lease (`flush`/`Drop` returns it
            // to `local_reserved` and `budget.used`).
            self.pending.fetch_add(n, Ordering::Release);
        }
    }
}

impl Target for BudgetedTarget<'_> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        if self.take() {
            self.inner.log_density(x)
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.take() {
            self.inner.log_density_grad(x, grad)
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        // `apin#79` metering rule: 1 HVP = 2 evals.
        if !self.take_n(2) {
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        match self.inner.log_density_hvp(x, v, hvp_out) {
            Some(lp) => Some(lp),
            None => {
                // Target does not support HVP; refund the evaluation reservation without
                // refunding the deadline polling countdown.
                self.refund_n(2);
                None
            }
        }
    }
}

/// Dedicated per-chain non-`Sync` budget guard (`Send + !Sync`) with **zero per-evaluation
/// atomic operations** on the fast path and static dispatch when `T` is concrete.
///
/// Holds a plain `u64` lease/countdown (`Cell<u64>`, zero `unsafe`), refilling from the shared
/// [`EvalBudget`] via a single adaptive-chunk CAS (`min(256, max(1, remaining / 16))`) and
/// polling [`Deadline`] via a separate non-refundable countdown (`1` eval for targets
/// `> 20 µs/eval` or near expiry, up to `16` for fast targets). Unspent leased evaluations are
/// refunded accurately on [`Self::flush`] and [`Drop`], guaranteeing
/// `total_evals <= stop_at <= budget.cap()` across all concurrent chains and respecting the
/// fail-closed [`EvalBudget::abort`] latch.
pub struct LocalBudgetGuard<'a, T: Target + ?Sized> {
    inner: &'a T,
    budget: &'a EvalBudget,
    stop_at: u64,
    local_cap: u64,
    deadline: Option<Deadline>,
    /// Fast-path remaining allowance (unspent lease in capped mode; batch countdown in uncapped).
    fast_rem: Cell<u64>,
    /// Total evaluations accounted as `spent + fast_rem` (`used() == local_reserved - fast_rem`).
    local_reserved: Cell<u64>,
    /// Uncapped mode only: size of the current unflushed batch (`unflushed == batch - fast_rem`).
    current_batch: Cell<u64>,
    /// Separate non-refundable countdown before the next deadline poll (never refunded on HVP).
    deadline_countdown: Cell<u64>,
    /// Remaining nanoseconds observed at the last deadline poll (`u64::MAX` = uninitialized).
    last_rem_ns: Cell<u64>,
    /// Evaluations covered since the previous deadline poll.
    last_window: Cell<u64>,
    /// Most recent adaptive deadline stride (`1..=DEADLINE_MAX_STRIDE`).
    last_stride: Cell<u64>,
    exhausted: Cell<bool>,
}

/// Type-erased [`LocalBudgetGuard`] over `&dyn Target` (preserved for backwards compatibility).
pub type ChainBudgetGuard<'a> = LocalBudgetGuard<'a, dyn Target + 'a>;

impl<T: Target + ?Sized> Drop for LocalBudgetGuard<'_, T> {
    fn drop(&mut self) {
        self.flush();
    }
}

impl<T: Target + ?Sized> core::fmt::Debug for LocalBudgetGuard<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LocalBudgetGuard")
            .field("dim", &self.inner.dim())
            .field("stop_at", &self.stop_at)
            .field("local_cap", &self.local_cap)
            .field("exhausted", &self.exhausted())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> LocalBudgetGuard<'a, T> {
    /// Construct a per-chain guard sharing `budget`, never exceeding `stop_at`, `budget.cap()`,
    /// `local_cap`, or `deadline`.
    pub fn new(
        inner: &'a T,
        budget: &'a EvalBudget,
        stop_at: u64,
        local_cap: u64,
        deadline: Option<Deadline>,
    ) -> Self {
        Self {
            inner,
            budget,
            stop_at: stop_at.min(budget.cap),
            local_cap,
            deadline,
            fast_rem: Cell::new(0),
            local_reserved: Cell::new(0),
            current_batch: Cell::new(0),
            deadline_countdown: Cell::new(0),
            last_rem_ns: Cell::new(u64::MAX),
            last_window: Cell::new(0),
            last_stride: Cell::new(1),
            exhausted: Cell::new(false),
        }
    }

    /// Borrow the underlying [`Target`] directly (zero vtable indirection when `T` is concrete).
    #[inline]
    pub const fn inner(&self) -> &'a T {
        self.inner
    }

    /// Flush batched uncapped evaluations into, or refund unspent capped lease back to, `budget`.
    pub fn flush(&self) {
        let rem = self.fast_rem.replace(0);
        if self.stop_at == u64::MAX {
            let batch = self.current_batch.replace(0);
            let unflushed = batch.saturating_sub(rem);
            self.local_reserved
                .set(self.local_reserved.get().saturating_sub(rem));
            if unflushed > 0 {
                self.budget.used.fetch_add(unflushed, Ordering::Relaxed);
            }
        } else if rem > 0 {
            self.local_reserved
                .set(self.local_reserved.get().saturating_sub(rem));
            self.budget.used.fetch_sub(rem, Ordering::Relaxed);
        }
    }

    /// Whether a call was refused by cap, local allowance, deadline, or fail-closed abort.
    #[inline]
    pub fn exhausted(&self) -> bool {
        self.exhausted.get() || self.budget.is_aborted()
    }

    /// Exact evaluations consumed through this guard.
    #[inline]
    pub fn used(&self) -> u64 {
        self.local_reserved
            .get()
            .saturating_sub(self.fast_rem.get())
    }

    /// Parameter dimension of the wrapped target.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[inline]
    fn check_deadline(&self, n: u64) -> bool {
        if self.deadline.is_none() {
            return true;
        }
        let cd = self.deadline_countdown.get();
        if cd >= n {
            self.deadline_countdown.set(cd - n);
            return true;
        }
        self.poll_deadline_slow(n)
    }

    #[cold]
    fn poll_deadline_slow(&self, n: u64) -> bool {
        let Some(dl) = self.deadline else {
            return true;
        };
        if dl.passed() {
            self.exhausted.set(true);
            self.flush();
            return false;
        }
        let rem_ns = deadline_remaining_ns(dl);
        let prev_ns = self.last_rem_ns.replace(rem_ns);
        let stride = next_deadline_stride(rem_ns, prev_ns, self.last_window.get());
        self.last_stride.set(stride);
        self.last_window.set(stride.max(n));
        self.deadline_countdown.set(stride.saturating_sub(n));
        true
    }

    /// Reserve one evaluation from this guard's thread-local chunk lease.
    #[inline]
    pub fn take(&self) -> bool {
        self.take_n(1)
    }

    #[inline]
    fn take_n(&self, n: u64) -> bool {
        if n == 0 {
            return !self.exhausted();
        }
        if self.exhausted.get() || self.budget.is_aborted() {
            return false;
        }
        if !self.check_deadline(n) {
            return false;
        }
        let rem = self.fast_rem.get();
        if rem >= n {
            self.fast_rem.set(rem - n);
            return true;
        }
        self.take_n_slow(n)
    }

    #[cold]
    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn take_n_slow(&self, n: u64) -> bool {
        // Flush any previous batch / stranded sub-`n` lease cleanly first.
        self.flush();

        let spent = self.local_reserved.get();
        let local_avail = self.local_cap.saturating_sub(spent);
        if local_avail < n {
            self.exhausted.set(true);
            return false;
        }
        let max_chunk = if self.deadline.is_some() && self.last_stride.get() <= 1 {
            n
        } else {
            MAX_LEASE_CHUNK.max(n)
        }
        .min(local_avail);

        if self.stop_at == u64::MAX {
            let batch = max_chunk;
            self.local_reserved.set(spent + batch);
            self.current_batch.set(batch);
            self.fast_rem.set(batch - n);
            return true;
        }

        let mut actual = 0_u64;
        let budget_ok = self
            .budget
            .used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
                let avail = self.stop_at.saturating_sub(u);
                if avail < n {
                    return None;
                }
                let take = adaptive_lease_chunk(avail, n)
                    .min(max_chunk)
                    .max(n)
                    .min(avail);
                actual = take;
                Some(u + take)
            })
            .is_ok();
        if !budget_ok {
            self.exhausted.set(true);
            return false;
        }
        self.local_reserved.set(spent + actual);
        self.fast_rem.set(actual - n);
        true
    }

    #[inline]
    fn refund_n(&self, n: u64) {
        // Refund only the evaluation lease/batch — never touch `deadline_countdown`.
        self.fast_rem.set(self.fast_rem.get() + n);
    }

    /// Evaluate `log_density` under this chain's budget guard.
    #[inline]
    pub fn log_density(&self, x: &[f64]) -> f64 {
        if self.take_n(1) {
            self.inner.log_density(x)
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Evaluate `log_density_grad` under this chain's budget guard.
    #[inline]
    pub fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        if self.take_n(1) {
            self.inner.log_density_grad(x, grad)
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    /// Evaluate `log_density_hvp` (`apin#79`: 1 HVP = 2 evals, refunded if unsupported).
    #[inline]
    pub fn log_density_hvp(&self, x: &[f64], v: &[f64], hvp_out: &mut [f64]) -> Option<f64> {
        if !self.take_n(2) {
            hvp_out.fill(0.0);
            return Some(f64::NEG_INFINITY);
        }
        match self.inner.log_density_hvp(x, v, hvp_out) {
            Some(lp) => Some(lp),
            None => {
                self.refund_n(2);
                None
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// Latent geometry: theta = pre_center + pre_chol * CGTT(center + L y).
// ------------------------------------------------------------------------------------------

/// Target pulled back through an invertible lower-triangular affine pre-whitener
/// `theta = center + chol * w` (constant `log |det chol|` dropped).
struct PrewhitenedTarget<'a> {
    base: &'a dyn Target,
    center: &'a [f64],
    chol: &'a [f64],
}

impl Target for PrewhitenedTarget<'_> {
    fn dim(&self) -> usize {
        self.base.dim()
    }

    fn log_density(&self, w: &[f64]) -> f64 {
        if w.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let d = self.dim();
        let mut theta = linalg::mul_lower(self.chol, d, w);
        for (t, c) in theta.iter_mut().zip(self.center) {
            *t += c;
        }
        self.base.log_density(&theta)
    }

    fn log_density_grad(&self, w: &[f64], grad: &mut [f64]) -> f64 {
        if w.iter().any(|v| !v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let d = self.dim();
        let mut theta = linalg::mul_lower(self.chol, d, w);
        for (t, c) in theta.iter_mut().zip(self.center) {
            *t += c;
        }
        let mut g_theta = vec![0.0; d];
        let lp = self.base.log_density_grad(&theta, &mut g_theta);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        linalg::mul_lower_t_into(self.chol, d, &g_theta, grad);
        lp
    }

    fn normalization(&self) -> NormalizationProvenance {
        NormalizationProvenance::Unnormalized
    }
}

fn lower_log_abs_det(chol: &[f64], d: usize) -> f64 {
    (0..d).map(|i| chol[i * d + i].abs().ln()).sum()
}

/// Composite latent coordinates `y`: `xi = center + L y` (affine whitening), then
/// `w = T(xi)` through the CGTT, and optionally `theta = pre_center + pre_chol * w`
/// when CGTT discovery ran in local-Hessian pre-whitened coordinates.
#[derive(Clone, Debug)]
pub struct LatentGeometry {
    /// Optional outer invertible affine map `(pre_center, pre_chol)` (row-major `d x d`).
    pre: Option<(Vec<f64>, Vec<f64>)>,
    map: MultiDriverCgtt,
    center: Vec<f64>,
    /// Lower-triangular whitening factor (row-major `d x d`).
    chol: Vec<f64>,
    /// Optional `O(d)` fast-path when `chol` is strictly diagonal.
    chol_diag: Option<Vec<f64>>,
    /// Exact constant Jacobian term `log |det L| + log |det pre_chol|`.
    affine_log_det: f64,
}

impl LatentGeometry {
    fn pre_log_det(&self) -> f64 {
        let d = self.dim();
        self.pre
            .as_ref()
            .map_or(0.0, |(_, l)| lower_log_abs_det(l, d))
    }

    fn dense(
        pre: Option<(Vec<f64>, Vec<f64>)>,
        map: MultiDriverCgtt,
        center: Vec<f64>,
        chol: Vec<f64>,
    ) -> Self {
        let d = center.len();
        let pre_ld = pre.as_ref().map_or(0.0, |(_, l)| lower_log_abs_det(l, d));
        let affine_log_det = pre_ld + lower_log_abs_det(&chol, d);
        Self {
            pre,
            map,
            center,
            chol,
            chol_diag: None,
            affine_log_det,
        }
    }

    fn set_dense(&mut self, center: Vec<f64>, chol: Vec<f64>) {
        let d = center.len();
        self.center = center;
        self.affine_log_det = self.pre_log_det() + lower_log_abs_det(&chol, d);
        self.chol = chol;
        self.chol_diag = None;
    }

    fn set_diagonal(&mut self, center: Vec<f64>, diag: Vec<f64>) {
        let d = diag.len();
        let mut chol = vec![0.0; d * d];
        let mut ld = 0.0;
        for (i, &s) in diag.iter().enumerate() {
            chol[i * d + i] = s;
            ld += s.abs().ln();
        }
        self.center = center;
        self.affine_log_det = self.pre_log_det() + ld;
        self.chol = chol;
        self.chol_diag = Some(diag);
    }

    /// Dimension.
    pub fn dim(&self) -> usize {
        self.center.len()
    }

    /// Affine center in CGTT latent coordinates.
    pub fn center(&self) -> &[f64] {
        &self.center
    }

    /// Lower-triangular whitening factor, row-major.
    pub fn chol(&self) -> &[f64] {
        &self.chol
    }

    /// Whether the inner whitening factor uses the `O(d)` diagonal fast-path.
    pub const fn is_diagonal(&self) -> bool {
        self.chol_diag.is_some()
    }

    /// Optional outer affine pre-whitener `(pre_center, pre_chol)`.
    pub fn pre(&self) -> Option<(&[f64], &[f64])> {
        self.pre.as_ref().map(|(c, l)| (c.as_slice(), l.as_slice()))
    }

    /// The CGTT.
    pub const fn map(&self) -> &MultiDriverCgtt {
        &self.map
    }

    /// Exact normalized view of `base` pulled back into this geometry's `y` coordinates
    /// (includes `log |det L|`, `log |det J_CGTT(xi)|`, and `log |det pre_chol|`).
    pub fn pullback<'a>(&'a self, base: &'a dyn Target) -> LatentTarget<'a> {
        assert_eq!(
            base.dim(),
            self.dim(),
            "geometry dimension matches the target"
        );
        LatentTarget {
            base,
            geo: self,
            normalized: true,
        }
    }

    fn xi(&self, y: &[f64]) -> Vec<f64> {
        if let Some(diag) = &self.chol_diag {
            self.center
                .iter()
                .zip(diag)
                .zip(y)
                .map(|((c, s), yi)| c + s * yi)
                .collect()
        } else {
            let ly = linalg::mul_lower(&self.chol, self.dim(), y);
            self.center.iter().zip(ly).map(|(c, v)| c + v).collect()
        }
    }

    /// `theta = pre(T(center + L y))`.
    pub fn to_theta(&self, y: &[f64]) -> Vec<f64> {
        let w = self.map.forward_latent(&self.xi(y)).0;
        if let Some((pre_center, pre_chol)) = &self.pre {
            let lw = linalg::mul_lower(pre_chol, self.dim(), &w);
            pre_center.iter().zip(lw).map(|(c, v)| c + v).collect()
        } else {
            w
        }
    }

    /// `y = L^{-1} (T^{-1}(pre^{-1}(theta)) - center)`.
    pub fn from_theta(&self, theta: &[f64]) -> Vec<f64> {
        let d = self.dim();
        let xi = if let Some((pre_center, pre_chol)) = &self.pre {
            let mut w: Vec<f64> = theta.iter().zip(pre_center).map(|(a, b)| a - b).collect();
            linalg::solve_lower(pre_chol, d, &mut w);
            self.map.inverse_latent(&w)
        } else {
            self.map.inverse_latent(theta)
        };
        if let Some(diag) = &self.chol_diag {
            xi.iter()
                .zip(&self.center)
                .zip(diag)
                .map(|((a, b), s)| (a - b) / s)
                .collect()
        } else {
            let mut v: Vec<f64> = xi.iter().zip(&self.center).map(|(a, b)| a - b).collect();
            linalg::solve_lower(&self.chol, d, &mut v);
            v
        }
    }
}

/// The target pulled back into `y` coordinates.
///
/// Public [`LatentGeometry::pullback`] views set `normalized = true` and include the exact
/// `log |det L|` and `log |det pre_chol|` constant Jacobian terms alongside `log |det J_CGTT(xi)|`.
/// Internal MCMC/HMC sampling views (`latent_target`) drop the constant affine log-determinant to
/// preserve IEEE-754 mantissa bits in Hamiltonian energy differences and report `Unnormalized`.
pub struct LatentTarget<'a> {
    base: &'a dyn Target,
    geo: &'a LatentGeometry,
    normalized: bool,
}

impl core::fmt::Debug for LatentTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("LatentTarget")
            .field("dim", &self.geo.dim())
            .field("rank", &self.geo.map.rank())
            .field("prewhitened", &self.geo.pre.is_some())
            .field("diagonal", &self.geo.chol_diag.is_some())
            .field("normalized", &self.normalized)
            .finish_non_exhaustive()
    }
}

impl Target for LatentTarget<'_> {
    fn dim(&self) -> usize {
        self.geo.dim()
    }

    fn log_density(&self, y: &[f64]) -> f64 {
        if y.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let xi = self.geo.xi(y);
        let (w, lad) = self.geo.map.forward_latent(&xi);
        let lp = if let Some((pre_c, pre_l)) = &self.geo.pre {
            let mut theta = linalg::mul_lower(pre_l, self.geo.dim(), &w);
            for (t, c) in theta.iter_mut().zip(pre_c) {
                *t += c;
            }
            self.base.log_density(&theta)
        } else {
            self.base.log_density(&w)
        };
        if lp.is_finite() && (!self.normalized || self.geo.affine_log_det.is_finite()) {
            lp + lad
                + if self.normalized {
                    self.geo.affine_log_det
                } else {
                    0.0
                }
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, y: &[f64], grad: &mut [f64]) -> f64 {
        if y.iter().any(|v| !v.is_finite())
            || (self.normalized && !self.geo.affine_log_det.is_finite())
        {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let d = self.geo.dim();
        let xi = self.geo.xi(y);
        let (w, lad) = self.geo.map.forward_latent(&xi);
        let mut g_w = vec![0.0; d];
        let lp = if let Some((pre_c, pre_l)) = &self.geo.pre {
            let mut theta = linalg::mul_lower(pre_l, d, &w);
            for (t, c) in theta.iter_mut().zip(pre_c) {
                *t += c;
            }
            let mut g_theta = vec![0.0; d];
            let lp = self.base.log_density_grad(&theta, &mut g_theta);
            if !lp.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            linalg::mul_lower_t_into(pre_l, d, &g_theta, &mut g_w);
            lp
        } else {
            let lp = self.base.log_density_grad(&w, &mut g_w);
            if !lp.is_finite() {
                grad.fill(0.0);
                return f64::NEG_INFINITY;
            }
            lp
        };
        let g_xi = self.geo.map.pullback_grad_latent(&xi, &g_w);
        if let Some(diag) = &self.geo.chol_diag {
            for i in 0..d {
                grad[i] = diag[i] * g_xi[i];
            }
        } else {
            linalg::mul_lower_t_into(&self.geo.chol, d, &g_xi, grad);
        }
        lp + lad
            + if self.normalized {
                self.geo.affine_log_det
            } else {
                0.0
            }
    }

    fn normalization(&self) -> NormalizationProvenance {
        if self.normalized {
            self.base.normalization()
        } else {
            NormalizationProvenance::Unnormalized
        }
    }
}

fn latent_target<'a>(base: &'a dyn Target, geo: &'a LatentGeometry) -> LatentTarget<'a> {
    assert_eq!(
        base.dim(),
        geo.dim(),
        "geometry dimension matches the target"
    );
    LatentTarget {
        base,
        geo,
        normalized: false,
    }
}

// ------------------------------------------------------------------------------------------
// The fitted plan.
// ------------------------------------------------------------------------------------------

/// Production move of a fitted plan.
#[derive(Clone, Debug)]
pub enum PlanKernel {
    /// NUTS with a frozen residual metric and per-chain step sizes.
    Nuts {
        /// Frozen diagonal plus low-rank inverse mass in `y`.
        metric: LowRankDiagMetric,
        /// Per-chain step sizes.
        step_sizes: Vec<f64>,
        /// Fixed production settings, including the WALNUTS policy.
        config: NutsConfig,
        /// Warmup cost per transition.
        cost_per_draw: f64,
    },
    /// `ROW-MHMC` with a frozen DPLR harmonic model in `y`.
    Row {
        /// Window settings.
        config: RowMhmcConfig,
        /// Frozen harmonic model.
        model: FrozenDplrHarmonic,
    },
    /// Multi-chart bridge in `theta`.
    Bridge {
        /// Charts (defensive first).
        charts: Vec<BridgeChart>,
        /// Normalized chart weights (defensive floor applied).
        weights: Vec<f64>,
        /// Optional frozen conservative-`nu` Student-`t` mixture IMH proposal.
        imh_proposal: Option<StudentTMixture>,
        /// DEO settings.
        config: BridgeRunConfig,
        /// Per-chain replica states after burn-in.
        states: Vec<Vec<BridgeState>>,
        /// Evaluations per DEO round.
        cost_per_round: f64,
    },
}

/// Warmup output: the frozen geometry, kernel and per-chain starting states.
#[derive(Clone, Debug)]
pub struct CascadePlan {
    /// Latent geometry (`y -> theta`).
    pub geometry: LatentGeometry,
    /// Production kernel.
    pub kernel: PlanKernel,
    /// Per-chain starting points in `y` (unused by the bridge).
    pub inits: Vec<Vec<f64>>,
    /// Warmup diagnostics.
    pub diagnostics: CascadeDiagnostics,
}

struct Ctx<'a> {
    target: &'a dyn Target,
    cfg: &'a CascadeRunConfig,
    budget: &'a EvalBudget,
    warm_stop: u64,
    warm_deadline: Option<Deadline>,
    deadline: Option<Deadline>,
    clock: &'a Stopwatch,
}

/// Internal ceiling (`2^50`, exact in IEEE-754 `f64`) used when `CascadeRunConfig::max_evals == 0`
/// so evaluation counters continue metering exact oracle usage without imposing a mid-run cutoff.
const UNCAPPED_EVAL_CEILING: u64 = 1_u64 << 50;

impl Ctx<'_> {
    fn d(&self) -> usize {
        self.target.dim()
    }

    fn uncapped(&self) -> bool {
        self.cfg.max_evals == 0
    }

    fn warm_left(&self) -> u64 {
        self.warm_stop.saturating_sub(self.budget.used())
    }

    /// Guard for a warmup sub-phase taking at most `n` more evaluations.
    fn warm_guard(&self, n: u64) -> BudgetedTarget<'_> {
        let stop = (self.budget.used() + n).min(self.warm_stop);
        BudgetedTarget::new(self.target, self.budget, stop, u64::MAX, self.warm_deadline)
    }

    fn chains(&self) -> usize {
        self.cfg.n_chains.max(1)
    }

    fn map_chains<T: Send, F: Fn(usize) -> T + Sync + Send>(&self, f: F) -> Vec<T> {
        if self.cfg.parallel_chains {
            crate::par::par_map(self.chains(), f)
        } else {
            (0..self.chains()).map(f).collect()
        }
    }
}

fn mix(seed: u64, a: u64, b: u64) -> u64 {
    let mut z =
        seed ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn identity_chol(d: usize) -> Vec<f64> {
    let mut l = vec![0.0; d * d];
    for i in 0..d {
        l[i * d + i] = 1.0;
    }
    l
}

/// Phase 1: basins.
fn find_basins(ctx: &Ctx<'_>, diag: &mut CascadeDiagnostics) -> Option<MultipathReference> {
    let d = ctx.d();
    let pf_cap = 6000_u64.saturating_add(250 * d as u64);
    let pf_budget = if ctx.uncapped() {
        pf_cap
    } else {
        ((0.10 * ctx.cfg.max_evals as f64) as u64)
            .min(pf_cap)
            .min(ctx.warm_left() * 45 / 100)
    };
    if pf_budget < 4 * (d as u64 + 1) {
        diag.notes
            .push(format!("pathfinder skipped: {pf_budget} evals < 4 (d + 1)"));
        return None;
    }
    let guard = ctx.warm_guard(pf_budget);
    let pilot = d <= 16 && pf_budget >= 400;
    let initial = if pilot {
        pf_budget * 65 / 100
    } else {
        pf_budget
    };
    let pcfg = PathfinderConfig::new(initial as usize, mix(ctx.cfg.seed, 1, 0), 0.05);
    let mut r = match multipath_basins(&guard, None, &pcfg, 0.1) {
        Ok(r) if !r.basins.is_empty() => r,
        Ok(_) => return None,
        Err(e) => {
            diag.notes.push(format!("pathfinder failed: {e}"));
            return None;
        }
    };
    if pilot {
        if r.basins[0].laplace.is_some() && pf_budget.saturating_sub(guard.used()) >= 512 {
            if r.basins.iter().all(|b| b.laplace.is_some()) {
                probe_off_axis_wells(&guard, &mut r, pf_budget);
            } else {
                refine_contenders(&guard, &mut r, pf_budget);
            }
        }
        if r.basins.len() == 1 && pf_budget.saturating_sub(guard.used()) >= 256 {
            probe_distant_well(&guard, &mut r, pf_budget);
        }
        let n = (pf_budget as usize / 14).clamp(96, 320);
        let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 1, StreamTag::Proposal, 0);
        for round in 0..2 {
            if guard.used() + n as u64 >= pf_budget || guard.exhausted() {
                break;
            }
            let mut draws = Vec::with_capacity(n);
            let mut lw = Vec::with_capacity(n);
            for i in 0..n {
                let x = if d <= 4 && i < n / 2 {
                    r.basins[0]
                        .q
                        .unwhiten(&halton_normal(round * (n / 2) + i + 1, d))
                } else {
                    r.mixture.sample(&mut rng)
                };
                lw.push(guard.log_density(&x) - r.mixture.log_prob(&x));
                draws.push(x);
            }
            let mut order: Vec<_> = (0..n).filter(|&i| lw[i].is_finite()).collect();
            order.sort_by(|&i, &j| lw[j].total_cmp(&lw[i]));
            let Some(&top) = order.first() else { break };
            if lw[top] - lw[order[order.len() / 2]] <= 1.5
                && !pareto_k(&lw).is_some_and(|k| k >= 0.5)
            {
                break;
            }
            let distance = |i: usize| {
                r.basins
                    .iter()
                    .map(|b| {
                        let z = b.q.whiten(&draws[i]);
                        simd::dot(&z, &z)
                    })
                    .fold(f64::INFINITY, f64::min)
            };
            let far = order
                .iter()
                .take(16)
                .copied()
                .max_by(|&i, &j| distance(i).total_cmp(&distance(j)))
                .unwrap_or(top);
            // Account for the pilot draws as well as Pathfinder's internal counter.
            r.config.max_evals = r.n_evals + pf_budget.saturating_sub(guard.used()) as usize;
            r.restart_from(&guard, &draws[top]);
            if far != top {
                r.restart_from(&guard, &draws[far]);
            }
        }
    }
    Some(r)
}

/// An unfinished path can have a low ELBO even after its endpoint
/// reaches the typical density range of the best certified mode. Give the
/// most promising such endpoints a fresh curvature history before ranking.
fn refine_contenders(guard: &BudgetedTarget<'_>, r: &mut MultipathReference, budget: u64) {
    let peak = guard.log_density(&r.basins[0].mode);
    let mut starts: Vec<_> = r
        .basins
        .iter()
        .filter(|b| b.laplace.is_none())
        .filter_map(|b| {
            let lp = guard.log_density(&b.mode);
            (lp.is_finite() && lp >= peak - guard.dim() as f64).then(|| (lp, b.mode.clone()))
        })
        .collect();
    starts.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, start) in starts.into_iter().take(4) {
        let left = budget.saturating_sub(guard.used());
        if left < 512 || guard.exhausted() {
            break;
        }
        r.config.max_evals = r.n_evals + (left / 2) as usize;
        r.restart_directed(guard, &start);
    }
}

/// A ray can pass beside an isolated well without ever showing a rebound.
/// Take a few ascent steps in the local Laplace metric from dispersed shell
/// points. For a quadratic one step lands at its center, even off axis.
/// Only launch Pathfinder across an observed valley from the nearest mode.
fn probe_off_axis_wells(guard: &BudgetedTarget<'_>, r: &mut MultipathReference, budget: u64) {
    let d = guard.dim();
    let mut rng = sampling::stream(r.config.seed, PhaseDomain::Pilot, 8, StreamTag::Proposal, 0);
    let mut grad = vec![0.0; d];
    let mut starts = Vec::new();
    let Some(q) = r.basins[0].laplace.as_ref() else {
        return;
    };
    'directions: for i in 0..64 {
        let radius = if i % 2 == 0 { 10.0 } else { 20.0 };
        let dir = sampling::std_normal_vec(&mut rng, d);
        let norm = simd::dot(&dir, &dir).sqrt().max(f64::MIN_POSITIVE);
        for sign in [-1.0, 1.0] {
            let mut z: Vec<_> = dir.iter().map(|x| sign * radius * x / norm).collect();
            let mut last = f64::NEG_INFINITY;
            for step in 0..=12 {
                if guard.used() + 512 >= budget || guard.exhausted() {
                    break 'directions;
                }
                let x = q.unwhiten(&z);
                let lp = guard.log_density_grad(&x, &mut grad);
                if !lp.is_finite() || lp <= last {
                    break;
                }
                last = lp;
                let (near, dist) = r
                    .basins
                    .iter()
                    .map(|b| {
                        let v = b.q.whiten(&x);
                        (&b.mode, simd::dot(&v, &v))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                if dist < 9.0 {
                    break;
                }
                let delta = linalg::mul_lower_t(&q.chol, d, &grad);
                let speed = simd::dot(&delta, &delta).sqrt();
                if !speed.is_finite() {
                    break;
                }
                if step == 12 || speed < 1e-4 || (step > 0 && speed < 2.0) {
                    let mid: Vec<_> = near.iter().zip(&x).map(|(a, b)| 0.5 * (a + b)).collect();
                    if guard.log_density(&mid) < lp - 1.0 {
                        starts.push((lp, x));
                        break;
                    }
                    if speed < 1e-4 {
                        break;
                    }
                }
                // On heavy tails the score decays with radius. Avoid spending
                // the entire probe inching back along a nearly flat ray.
                let gain = (3.0 / speed).clamp(1.0, 6.0);
                for (zi, di) in z.iter_mut().zip(delta) {
                    *zi += gain * di;
                }
            }
        }
    }
    starts.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, x) in starts {
        if guard.used() + 128 >= budget || guard.exhausted() {
            break;
        }
        if r.basins.iter().any(|b| {
            let v = b.q.whiten(&x);
            simd::dot(&v, &v) < 9.0
        }) {
            continue;
        }
        r.config.max_evals = r.n_evals + budget.saturating_sub(guard.used()) as usize;
        r.restart_directed(guard, &x);
    }
}

/// A locally Gaussian well can have negligible importance-weight variation
/// even when a second well has equal mass. Probe concentric shells before
/// the Gaussian fast path. Require a density rebound as well as a positive
/// Gaussian residual, so a diffuse monotone tail alone cannot trigger a fit.
fn probe_distant_well(guard: &BudgetedTarget<'_>, r: &mut MultipathReference, budget: u64) {
    let q = &r.basins[0].q;
    let d = guard.dim();
    let peak = guard.log_density(&q.mean);
    let mut best = None;
    let mut best_lp = f64::NEG_INFINITY;
    let mut rng = sampling::stream(r.config.seed, PhaseDomain::Pilot, 7, StreamTag::Proposal, 0);
    let n_dirs = if d == 1 { 1 } else { 16 };
    for i in 0..n_dirs {
        let mut dir = if d == 2 {
            let (s, c) = (std::f64::consts::PI * i as f64 / 16.0).sin_cos();
            vec![c, s]
        } else {
            sampling::std_normal_vec(&mut rng, d)
        };
        let norm = simd::dot(&dir, &dir).sqrt().max(f64::MIN_POSITIVE);
        for x in &mut dir {
            *x /= norm;
        }
        for sign in [-1.0, 1.0] {
            let mut trough = peak;
            for radius in [4.0, 8.0, 14.0] {
                if guard.exhausted() {
                    return;
                }
                let z: Vec<_> = dir.iter().map(|x| sign * radius * x).collect();
                let x = q.unwhiten(&z);
                let lp = guard.log_density(&x);
                if lp.is_finite()
                    && lp > best_lp
                    && lp > trough + 1.0
                    && lp - peak + 0.5 * radius * radius > 3.0
                {
                    best = Some(x);
                    best_lp = lp;
                }
                trough = trough.min(lp);
            }
        }
    }
    if let Some(start) = best {
        r.config.max_evals = r.n_evals + budget.saturating_sub(guard.used()) as usize;
        r.restart_directed(guard, &start);
    }
}

fn halton_normal(index: usize, d: usize) -> Vec<f64> {
    [2, 3, 5, 7, 11, 13, 17, 19][..d]
        .iter()
        .map(|&base| {
            numenomics_core::special::normal_quantile(crate::tce::polish::halton_value(index, base))
        })
        .collect()
}

fn pareto_k(lw: &[f64]) -> Option<f64> {
    numenomics_diag::psis::compute_hz_psis(lw, numenomics_diag::psis::TiedWeightsPolicy::Undefined)
        .k_hat
}

const EFFECTIVE_WEIGHT: f64 = 0.02;

fn refresh_basins(reference: Option<&MultipathReference>, diag: &mut CascadeDiagnostics) {
    diag.basin_weights = reference.map_or_else(Vec::new, |r| {
        crate::num::normalize_log_weights(&r.basins.iter().map(|b| b.elbo).collect::<Vec<_>>())
    });
    diag.n_basins = diag.basin_weights.len();
    diag.n_basins_effective = diag
        .basin_weights
        .iter()
        .filter(|&&w| w >= EFFECTIVE_WEIGHT)
        .count()
        .max(1);
    diag.origin_anchor = reference.is_none();
}

/// Label connected components under all edges except the one being tested.
fn components(n: usize, edges: &[(usize, usize)], skip: Option<usize>) -> Vec<usize> {
    let mut labels: Vec<_> = (0..n).collect();
    for (k, &(i, j)) in edges.iter().enumerate() {
        if Some(k) != skip {
            let (a, b) = (labels[i], labels[j]);
            for l in &mut labels {
                if *l == b {
                    *l = a;
                }
            }
        }
    }
    labels
}

/// Probe short local chords along Prim's Euclidean minimum spanning tree.
/// A blocked edge gets a second chance via the nearest alternative across its cut.
fn connect_ridge(
    guard: &BudgetedTarget<'_>,
    points: &[&[f64]],
    barrier: f64,
    connected: &mut Vec<(usize, usize)>,
) {
    let n = points.len();
    let mut edges = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            let dist: f64 = points[i]
                .iter()
                .zip(points[j])
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            edges.push((dist, i, j));
        }
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut seen = vec![false; n];
    seen[0] = true;
    let mut tree = Vec::new();
    while let Some(&(_, i, j)) = edges.iter().find(|&&(_, i, j)| seen[i] != seen[j]) {
        tree.push((i, j));
        seen[i] = true;
        seen[j] = true;
    }
    let lp: Vec<_> = points.iter().map(|x| guard.log_density(x)).collect();
    let traversable = |i: usize, j: usize| {
        if !lp[i].is_finite() || !lp[j].is_finite() {
            return true; // An invalid endpoint provides no evidence of separation.
        }
        let mut worst = f64::INFINITY;
        for k in 1..8 {
            let t = f64::from(k) / 8.0;
            let x: Vec<_> = points[i]
                .iter()
                .zip(points[j])
                .map(|(a, b)| a + t * (b - a))
                .collect();
            worst = worst.min(guard.log_density(&x));
        }
        lp[i].min(lp[j]) - worst <= barrier
    };
    for (k, &(i, j)) in tree.iter().enumerate() {
        if traversable(i, j) {
            connected.push((i, j));
        } else {
            let labels = components(n, &tree, Some(k));
            if let Some(&(_, a, b)) = edges
                .iter()
                .find(|&&(_, a, b)| (a, b) != (i, j) && labels[a] != labels[b])
                && traversable(a, b)
            {
                connected.push((a, b));
            }
        }
    }
}

use numenomics_kernels::cascade::{deo_edge_tries, stage0_fallback_allowance};
use numenomics_kernels::walnuts::{fold_inside_step, fold_peaks_step};

#[inline]
fn separation_allowance(n: usize, planar: bool) -> u64 {
    (n + 14 * (n - 1)) as u64 * if planar { 1 } else { 2 }
}

/// A straight slice can cross a banana or a ring twice. Three high-density
/// intervals separated by deep troughs indicate repeated folds or aliases,
/// even if all the optimizer paths climb to the same maximum. Use the same
/// origin and scale as the antithetic Pathfinder starts, within the warmup cap.
fn repeated_planar_folds(ctx: &Ctx<'_>, r: &MultipathReference) -> bool {
    const LINES: i32 = 8;
    const HALF: i32 = 64;
    let cost = (LINES * (2 * HALF + 1) + 1) as u64;
    if ctx.d() != 2 || ctx.warm_left() < 4 * cost {
        return false;
    }
    let guard = ctx.warm_guard(cost);
    let anchor = guard.log_density(&r.basins[0].mode);
    if !anchor.is_finite() {
        return false;
    }
    for line in 0..LINES {
        let angle = core::f64::consts::PI * f64::from(line) / f64::from(LINES);
        let (s, c) = angle.sin_cos();
        let mut peaks = 0;
        let mut inside = false;
        for i in -HALF..=HALF {
            let t = 4.0 * f64::from(i) / f64::from(HALF);
            let lp = guard.log_density(&[t * c, t * s]);
            if guard.exhausted() {
                return false;
            }
            // Hysteresis prevents noise near a single contour from splitting it.
            let below_low = lp < anchor - 6.0;
            let above_high = lp >= anchor - 3.0;
            peaks = fold_peaks_step(peaks, inside, below_low, above_high);
            inside = fold_inside_step(inside, below_low, above_high);
            if peaks == 3 {
                return true;
            }
        }
    }
    false
}

fn basins_are_separated(ctx: &Ctx<'_>, r: &MultipathReference, diag: &CascadeDiagnostics) -> bool {
    // In the plane the optimizer endpoints can expose a saddle that the
    // Gaussian means straddle. Keep low-weight certified wells in that graph.
    let planar = ctx.d() == 2;
    let basins: Vec<_> = r
        .basins
        .iter()
        .zip(&diag.basin_weights)
        .filter(|&(b, &w)| w >= EFFECTIVE_WEIGHT || (planar && b.laplace.is_some()))
        .map(|(b, _)| b)
        .take(if planar { r.basins.len() } else { 12 })
        .collect();
    let n = basins.len();
    if n < 2 {
        return false;
    }
    let allowance = separation_allowance(n, planar);
    if ctx.warm_left() < allowance + 64 {
        return false;
    }
    let guard = ctx.warm_guard(allowance);
    let mut connected = Vec::new();
    let modes: Vec<_> = basins.iter().map(|b| b.mode.as_slice()).collect();
    // Lattices can consist of many wells with individually modest barriers.
    let lattice = planar && basins.iter().filter(|b| b.laplace.is_some()).count() >= 3;
    connect_ridge(
        &guard,
        &modes,
        if lattice { 1.5 } else { 3.0 },
        &mut connected,
    );
    if !planar {
        // On higher-dimensional funnels, optimizer paths down the neck can
        // look disconnected even though the fitted means trace a single ridge.
        let means: Vec<_> = basins.iter().map(|b| b.q.mean.as_slice()).collect();
        connect_ridge(&guard, &means, 3.0, &mut connected);
    }
    let labels = components(n, &connected, None);
    !guard.exhausted() && labels.iter().any(|&l| l != labels[0])
}

fn has_multiscale_basins(r: &MultipathReference, weights: &[f64]) -> bool {
    let d = r.basins[0].q.mean.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (b, &w) in r.basins.iter().zip(weights) {
        if w >= EFFECTIVE_WEIGHT || (d == 2 && b.laplace.is_some() && w >= 0.001) {
            // Different paths to the same mode can have very different ELBO-optimal
            // scales. Require a gap between the intervals spanned by the path and
            // Laplace log standard deviations, so a curved ridge counts only once.
            let scale = b.q.log_det_half() / d as f64;
            let local = if d == 2 {
                b.laplace
                    .as_ref()
                    .map_or(scale, |q| q.log_det_half() / d as f64)
            } else {
                scale
            };
            lo = lo.min(scale.max(local));
            hi = hi.max(scale.min(local));
        }
    }
    hi - lo > 1.5
}

/// Minimum gradient evaluations needed to complete Stage 0 + Stage 1 anchor sweep at dim `d`.
fn min_stage1_discovery_evals(d: usize) -> u64 {
    let n_lanczos = DiscoveryConfig::default().n_lanczos.min(d) as u64;
    33 + 4 * d as u64 * (1 + 2 * n_lanczos)
}

/// Warmup evaluations reserved for downstream PSIS tail diagnostics and kernel tuning.
fn downstream_discovery_reserve(ctx: &Ctx<'_>) -> u64 {
    numenomics_kernels::cascade::downstream_discovery_reserve(ctx.chains())
}

fn shared_discovery_deadline(ctx: &Ctx<'_>) -> Option<Deadline> {
    ctx.warm_deadline.and_then(|wd| {
        let rem = wd.remaining();
        if rem <= 0.0 {
            Some(wd)
        } else {
            let cap_s = (rem * 0.45).clamp(0.05, 6.0).min(rem);
            ctx.clock.deadline_from_now(Some(cap_s))
        }
    })
}

/// Phase 2: CGTT discovery and validation on an arbitrary target view (either the raw target
/// or a local-Hessian pre-whitened view). Returns `(map, constant_hessian)`.
#[allow(clippy::too_many_arguments)]
fn discover_on(
    ctx: &mut Ctx<'_>,
    target: &dyn Target,
    x0: &[f64],
    scale: &[f64],
    allow_full: bool,
    budget_share: f64,
    disc_dl: Option<Deadline>,
    diag: &mut CascadeDiagnostics,
    is_prewhitened: bool,
) -> (MultiDriverCgtt, Option<bool>) {
    let d = ctx.d();
    let identity = MultiDriverCgtt::identity(d);
    if disc_dl.is_some_and(|dl| dl.passed()) {
        return (identity, None);
    }
    let reserve = downstream_discovery_reserve(ctx);
    let avail = ctx.warm_left().saturating_sub(reserve);
    let share_cap = if ctx.uncapped() {
        (4 * min_stage1_discovery_evals(d)).max(8_000).min(avail)
    } else {
        ((ctx.warm_left() as f64 * budget_share) as u64).min(avail)
    };
    let full = allow_full
        && d <= 36
        && ctx.cfg.enable_cgtt
        && (ctx.uncapped() || ctx.cfg.max_evals >= 1500.max(40 * d))
        && share_cap >= min_stage1_discovery_evals(d);
    // Without the full gate only Stage 0 fits (exact 32 gradient evaluations): it either
    // declines (constant Hessian) or cancels immediately after Stage 0 before Stage 1 begins.
    if is_prewhitened && !full {
        return (identity, Some(false));
    }
    let allowance = if full {
        share_cap
    } else {
        stage0_fallback_allowance(ctx.warm_left(), reserve)
    };
    if allowance < 32 {
        return (identity, None);
    }
    diag.cgtt_attempted = true;
    let start_used = ctx.budget.used();
    let stop = start_used.saturating_add(allowance).min(ctx.warm_stop);
    let eff_dl = disc_dl.or(ctx.warm_deadline);
    let guard = BudgetedTarget::new(target, ctx.budget, stop, u64::MAX, eff_dl);
    let mut dcfg = DiscoveryConfig {
        seed: mix(ctx.cfg.seed, if is_prewhitened { 22 } else { 2 }, 0),
        stage0_rel_tol: if d >= 40 { 1e-3 } else { 1e-6 },
        ..DiscoveryConfig::default()
    };
    if d > 16 {
        dcfg.lm_screen_iters = 3;
        dcfg.lm_full_iters = 24;
    }
    let rep = match discover_conditional_subspace_with_cancel(&guard, x0, &dcfg, || {
        guard.exhausted() || (!full && guard.used() >= 32) || disc_dl.is_some_and(|dl| dl.passed())
    }) {
        Ok(r) => r,
        Err(e) => {
            guard.flush();
            let used = ctx.budget.used().saturating_sub(start_used) as usize;
            if is_prewhitened {
                diag.cgtt_grad_evals += used;
            } else {
                diag.cgtt_grad_evals = used;
            }
            if full && !is_prewhitened {
                diag.notes.push(format!("cgtt discovery failed: {e}"));
            }
            // Stage 0 never declined, so the Hessian varies.
            return (identity, Some(false));
        }
    };
    guard.flush();
    let actual_used = ctx.budget.used().saturating_sub(start_used) as usize;
    if is_prewhitened {
        diag.cgtt_grad_evals += actual_used;
    } else {
        diag.cgtt_declined_at_stage0 = rep.declined_at_stage0;
        diag.cgtt_stage0_grad_evals = rep.stage0_grad_evals;
        diag.cgtt_grad_evals = actual_used;
        diag.cgtt_certified = rep.certified;
        diag.cgtt_heldout_residual = rep.heldout_residual;
    }
    if rep.declined_at_stage0 {
        return (identity, Some(true));
    }
    if rep.rank == 0 || !ctx.cfg.enable_cgtt {
        // Keep the planned Stage 1 allowance out of subsequent tuning. Otherwise
        // an early incompatibility changes the pilot lengths and fitted metric.
        // Only actual calls are metered, so production can use the savings.
        if full && !ctx.uncapped() && !eff_dl.is_some_and(|dl| dl.passed()) {
            let saved = min_stage1_discovery_evals(d).saturating_sub(actual_used as u64);
            ctx.warm_stop = ctx.warm_stop.saturating_sub(saved);
        }
        return (identity, Some(false));
    }
    if !rep.certified || !(rep.heldout_residual <= 1e-6) {
        if !is_prewhitened {
            diag.notes.push(format!(
                "cgtt rejected: failed certification (held-out residual {:.3e})",
                rep.heldout_residual
            ));
        }
        return (identity, Some(false));
    }
    // Forward / inverse round trip on points spread around the anchor.
    let mut err = 0.0_f64;
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 3, StreamTag::Fit, 0);
    for _ in 0..16 {
        let z = sampling::std_normal_vec(&mut rng, d);
        let theta: Vec<f64> = x0
            .iter()
            .zip(&z)
            .zip(scale)
            .map(|((a, b), s)| a + s * b)
            .collect();
        let inv = rep.map.inverse_latent(&theta);
        let back = rep.map.forward_latent(&inv);
        let lad = rep.map.log_abs_det(&inv[..rep.rank]);
        let num: f64 = theta
            .iter()
            .zip(&back.0)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let den = 1.0 + theta.iter().map(|v| v * v).sum::<f64>().sqrt();
        err = err.max(if lad.is_finite() && back.1.is_finite() {
            num / den
        } else {
            f64::INFINITY
        });
    }
    if !(err <= 1e-8) {
        if !is_prewhitened {
            diag.cgtt_round_trip_err = err;
            diag.notes
                .push(format!("cgtt rejected: round-trip error {err:.3e}"));
        }
        return (identity, Some(false));
    }
    diag.cgtt_certified = rep.certified;
    diag.cgtt_heldout_residual = rep.heldout_residual;
    diag.cgtt_round_trip_err = err;
    diag.cgtt_rank = rep.rank;
    (rep.map, Some(false))
}

fn discover(
    ctx: &mut Ctx<'_>,
    x0: &[f64],
    scale: &[f64],
    allow_full: bool,
    disc_dl: Option<Deadline>,
    diag: &mut CascadeDiagnostics,
) -> (MultiDriverCgtt, Option<bool>) {
    discover_on(
        ctx, ctx.target, x0, scale, allow_full, 0.55, disc_dl, diag, false,
    )
}

/// Central differences shared by the exact Gaussian and CGTT charts.
fn local_curvature(
    guard: &BudgetedTarget<'_>,
    x_ref: &[f64],
    scale: &[f64],
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let d = x_ref.len();
    let mut g0 = vec![0.0; d];
    let lp = guard.log_density_grad(x_ref, &mut g0);
    if !lp.is_finite() || !g0.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut neg_h = vec![0.0; d * d];
    let mut x = x_ref.to_vec();
    let mut plus = vec![0.0; d];
    let mut minus = vec![0.0; d];
    for j in 0..d {
        let h = 1e-4 * scale[j].clamp(1e-3, 1e3);
        x[j] = x_ref[j] + h;
        if !guard.log_density_grad(&x, &mut plus).is_finite() {
            return None;
        }
        x[j] = x_ref[j] - h;
        if !guard.log_density_grad(&x, &mut minus).is_finite() {
            return None;
        }
        x[j] = x_ref[j];
        for i in 0..d {
            neg_h[i * d + j] = (minus[i] - plus[i]) / (2.0 * h);
        }
    }
    if guard.exhausted() || !neg_h.iter().all(|v| v.is_finite()) {
        return None;
    }
    for i in 0..d {
        for j in 0..i {
            let v = f64::midpoint(neg_h[i * d + j], neg_h[j * d + i]);
            neg_h[i * d + j] = v;
            neg_h[j * d + i] = v;
        }
    }
    Some((lp, g0, neg_h))
}

/// Compute a local SPD inverse-Hessian Cholesky factor `L_pre` at `x_ref` for
/// `GL(d)`-invariant pre-whitened CGTT discovery. An unfinished
/// Pathfinder path may stop off the conditional ridge, where curvature is
/// indefinite. Try bounded Newton steps to find a usable local chart. Only
/// the unregularized, positive-definite Hessian can supply that chart.
fn local_hessian_prewhitener(
    ctx: &Ctx<'_>,
    x_ref: &[f64],
    scale: &[f64],
    disc_dl: Option<Deadline>,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let d = ctx.d();
    if d == 0
        || d > 24
        || disc_dl.is_some_and(|dl| dl.passed())
        || !x_ref.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let need = 2 * d as u64 + 2;
    let min_after = downstream_discovery_reserve(ctx) + min_stage1_discovery_evals(d);
    if ctx.warm_left() < need + min_after {
        return None;
    }
    let allowance = (10 * need).min(ctx.warm_left() - min_after);
    let stop = ctx
        .budget
        .used()
        .saturating_add(allowance)
        .min(ctx.warm_stop);
    let guard = BudgetedTarget::new(
        ctx.target,
        ctx.budget,
        stop,
        allowance,
        disc_dl.or(ctx.warm_deadline),
    );
    let mut center = x_ref.to_vec();
    let mut best = None;
    for _ in 0..allowance / need {
        let Some((_, g0, neg_h)) = local_curvature(&guard, &center, scale) else {
            break;
        };
        let (vals, vecs) = linalg::sym_eig(&neg_h, d);
        if !vals.iter().all(|v| v.is_finite()) {
            break;
        }
        let max_lam = vals.iter().copied().fold(0.0_f64, f64::max);
        let min_lam = vals.iter().copied().fold(f64::INFINITY, f64::min);
        if min_lam > 1e-8 && max_lam < 1e8 {
            let mut cov = linalg::eig_rebuild(&vals, &vecs, d, f64::recip);
            if numenomics_ir::linalg::cholesky_f64(&mut cov, d).is_ok()
                && cov.iter().all(|v| v.is_finite())
            {
                best = Some((center.clone(), cov));
            }
        }
        let inv = linalg::eig_rebuild(&vals, &vecs, d, |lam| lam.abs().max(0.5).recip());
        let step = linalg::matvec(&inv, d, d, &g0);
        let len = simd::dot(&step, &step).sqrt();
        if len < 1e-6 || max_lam > 1e7 {
            break;
        }
        for (x, dx) in center.iter_mut().zip(step) {
            *x += dx / len.max(1.0);
        }
    }
    best
}

/// Solve `pre_l * X = dom_chol` column-by-column; since both are lower triangular,
/// `X` is lower triangular and satisfies `X X^T = pre_l^{-1} dom_chol dom_chol^T pre_l^{-T}`.
fn prewhitened_chol(pre_l: &[f64], dom_chol: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut out = vec![0.0; d * d];
    let mut col = vec![0.0; d];
    for j in 0..d {
        col.fill(0.0);
        for i in j..d {
            col[i] = dom_chol[i * d + j];
        }
        linalg::solve_lower(pre_l, d, &mut col);
        for i in j..d {
            if !col[i].is_finite() {
                return None;
            }
            out[i * d + j] = col[i];
        }
    }
    Some(out)
}

/// HZ-PSIS `k_hat` of a Gaussian proposal against the target.
fn psis_k_hat(ctx: &Ctx<'_>, q: &GaussianProposal, n: usize) -> Option<f64> {
    let guard = ctx.warm_guard(n as u64);
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 4, StreamTag::Proposal, 0);
    let lw: Vec<f64> = (0..n)
        .map(|_| {
            let x = q.sample(&mut rng);
            guard.log_density(&x) - q.log_prob(&x)
        })
        .collect();
    if guard.exhausted() {
        return None;
    }
    pareto_k(&lw)
}

/// Distinguish a polynomial tail from a Gaussian or exponential/hyperbolic tail using the
/// scale-invariant two-radius affine radial score probe (works in any dimension `d`).
fn confirm_polynomial_tail(
    ctx: &Ctx<'_>,
    reference: Option<&MultipathReference>,
    q: &GaussianProposal,
) -> Option<HeavyTailProbeResult> {
    let guard = ctx.warm_guard(32);
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 5, StreamTag::Proposal, 0);
    let (center, chol, scale) = if let Some(lap) = reference
        .and_then(|r| r.basins.first())
        .and_then(|b| b.laplace.as_ref())
    {
        (&lap.mean[..], &lap.chol[..], ChartScale::LaplacePrecision)
    } else {
        (&q.mean[..], &q.chol[..], ChartScale::StudentScale)
    };
    let res = probe_affine_radial_score(&guard, center, chol, scale, &mut rng);
    (!guard.exhausted()).then_some(res)
}

/// Stage 0 is local. Check the quadratic prediction throughout the fitted
/// Gaussian and return the most underestimated point for a possible restart.
fn gaussian_discrepancy(ctx: &Ctx<'_>, center: &[f64], chol: &[f64]) -> (f64, Option<Vec<f64>>) {
    let d = ctx.d();
    let n = if d <= 8 { 128 } else { 32 };
    let guard = ctx.warm_guard(n + 1);
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 6, StreamTag::Proposal, 0);
    let lp = guard.log_density(center);
    let mut worst = 0.0_f64;
    let mut best = 1.0;
    let mut start = None;
    for i in 1..=n {
        let z = if d <= 8 {
            halton_normal(i as usize, d)
        } else {
            sampling::std_normal_vec(&mut rng, d)
        };
        let mut x = linalg::mul_lower(chol, d, &z);
        for (xi, mu) in x.iter_mut().zip(center) {
            *xi += mu;
        }
        let delta = guard.log_density(&x) - lp + 0.5 * simd::dot(&z, &z);
        if !delta.is_finite() {
            worst = f64::INFINITY;
        } else {
            worst = worst.max(delta.abs());
            if delta > best {
                best = delta;
                start = Some(x);
            }
        }
    }
    (worst, start)
}

/// Factor W_a^T L L^T W_a, leaving the standardized fibers untouched.
fn driver_chol(map: &MultiDriverCgtt, chol: &[f64]) -> Vec<f64> {
    let (d, r) = (map.dim(), map.rank());
    let mut out = identity_chol(d);
    let projected: Vec<_> = (0..r)
        .map(|k| {
            let w: Vec<_> = (0..d).map(|i| map.w_a()[i * r + k]).collect();
            linalg::mul_lower_t(chol, d, &w)
        })
        .collect();
    let mut block = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            block[i * r + j] = simd::dot(&projected[i], &projected[j]);
        }
    }
    let (vals, vecs) = linalg::sym_eig(&block, r);
    let mut block = linalg::eig_rebuild(&vals, &vecs, r, |v| v.clamp(1e-6, 1e6));
    if numenomics_ir::linalg::cholesky_f64(&mut block, r).is_ok() {
        for i in 0..r {
            out[i * d..=i * d + i].copy_from_slice(&block[i * r..=i * r + i]);
        }
    }
    out
}

/// Fit the plan within the warmup budget, optionally reusing Cascade
/// [`DiscoveredBasin`]s (with their saved local Cholesky factors) directly in
/// `MultiChartResidualBridge` without re-running `find_basins()`.
fn fit_with_seeded(
    ctx: &mut Ctx<'_>,
    diag: &mut CascadeDiagnostics,
    seeded_basins: &[DiscoveredBasin],
) -> CascadePlan {
    let d = ctx.d();
    // Fast direct handoff: when Cascade hands us a constant-Hessian scout mode for
    // `RowMhmc`, run exact Hessian Cholesky whitening + global Gaussian check directly from
    // `seeded_basins[0]` and skip v0.5's redundant Pathfinder (`find_basins`) and CGTT (`discover`).
    if !seeded_basins.is_empty()
        && d <= 1024
        && ctx.cfg.force_kernel == Some(CascadeKernel::RowMhmc)
    {
        if let Some(plan) = fit_row_from_seeded_basin(ctx, &seeded_basins[0], diag) {
            return plan;
        }
    }
    // Fast direct handoff: when Cascade hands us validated scout basins for the
    // MultiChartBridge kernel, bypass v0.5's `find_basins()` Pathfinder search entirely
    // (saving ~10k wasted warmup evals and guaranteeing no discovered mode is dropped).
    if !seeded_basins.is_empty()
        && d <= 96
        && matches!(
            ctx.cfg.force_kernel,
            None | Some(CascadeKernel::MultiChartBridge)
        )
    {
        diag.n_basins = seeded_basins.len();
        diag.basin_weights = seeded_basins.iter().map(|b| b.weight).collect();
        diag.n_basins_effective = seeded_basins.iter().filter(|b| b.weight >= 0.02).count();
        let geometry = LatentGeometry::dense(
            None,
            MultiDriverCgtt::identity(d),
            vec![0.0; d],
            identity_chol(d),
        );
        let k0 = ctx.budget.used();
        let t0 = ctx.clock.elapsed();
        match fit_bridge_from_scout_basins(ctx, seeded_basins, diag) {
            Ok(k) => {
                diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
                diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
                diag.kernel = Some(CascadeKernel::MultiChartBridge);
                return CascadePlan {
                    geometry,
                    kernel: k,
                    inits: Vec::new(),
                    diagnostics: diag.clone(),
                };
            }
            Err(e) => {
                diag.notes.push(format!(
                    "seeded bridge build failed ({e}); falling back to standard warmup"
                ));
            }
        }
    }
    let mut reference = find_basins(ctx, diag);
    refresh_basins(reference.as_ref(), diag);

    // Dominant basin Gaussian: always keep the best-ELBO typical-set Pathfinder proposal
    // `b.q` (never unconditionally override with a sharp MAP funnel-neck `b.laplace` that
    // lost the CRN ELBO check).
    let dominant = reference.as_ref().map(|r| r.basins[0].q.clone());
    let (x0, chol) = dominant.as_ref().map_or_else(
        || (vec![0.0; d], identity_chol(d)),
        |q| (q.mean.clone(), q.chol.clone()),
    );
    let scale: Vec<f64> = (0..d).map(|i| q_sd(&chol, d, i)).collect();
    // ELBO mass is a proposal diagnostic, not a veto on geometric evidence.
    let mut multimodal = reference
        .as_ref()
        .is_some_and(|r| basins_are_separated(ctx, r, diag));

    let disc_x0: &[f64] = reference
        .as_ref()
        .and_then(|r| r.basins[0].laplace.as_ref())
        .map_or(x0.as_slice(), |lap| lap.mean.as_slice());
    let disc_budget_start = ctx.budget.used();
    let disc_dl = if multimodal {
        None
    } else {
        shared_discovery_deadline(ctx)
    };
    let (map, mut constant_hessian) = if multimodal {
        (MultiDriverCgtt::identity(d), Some(false))
    } else {
        discover(ctx, disc_x0, &scale, true, disc_dl, diag)
    };
    let mut pre_geo: Option<LatentGeometry> = None;

    // GL(d) affine-invariant CGTT discovery: when raw O(d) discovery yields rank 0 on a
    // non-Gaussian target, pre-whiten by a local SPD inverse-Hessian Cholesky factor
    // `L_pre` so oblique/anisotropically scaled fiber blocks become orthogonal in `w`-space.
    if !multimodal
        && constant_hessian == Some(false)
        && diag.cgtt_rank == 0
        && d <= 36
        && ctx.cfg.enable_cgtt
        && !disc_dl.is_some_and(|dl| dl.passed())
        && ctx.warm_left() >= downstream_discovery_reserve(ctx) + min_stage1_discovery_evals(d)
    {
        let pre_cand = reference
            .as_ref()
            .and_then(|r| r.basins[0].laplace.as_ref())
            .map(|lap| (lap.mean.clone(), lap.chol.clone()))
            .or_else(|| {
                if d > 24 {
                    return None;
                }
                let mode_ref = reference
                    .as_ref()
                    .map(|r| r.basins[0].mode.as_slice())
                    .filter(|m| m.len() == d && m.iter().all(|v| v.is_finite()));
                mode_ref
                    .and_then(|m| local_hessian_prewhitener(ctx, m, &scale, disc_dl))
                    .or_else(|| local_hessian_prewhitener(ctx, &x0, &scale, disc_dl))
            });
        if let Some((pre_c, pre_l)) = pre_cand {
            let pre_target = PrewhitenedTarget {
                base: ctx.target,
                center: &pre_c,
                chol: &pre_l,
            };
            let w0 = vec![0.0; d];
            let w_scale = vec![1.0; d];
            let (pre_map, _) = discover_on(
                ctx,
                &pre_target,
                &w0,
                &w_scale,
                true,
                0.85,
                disc_dl,
                diag,
                true,
            );
            if diag.cgtt_rank > 0 && pre_map.rank() > 0 {
                let mut w_center: Vec<f64> = x0.iter().zip(&pre_c).map(|(a, b)| a - b).collect();
                linalg::solve_lower(&pre_l, d, &mut w_center);
                if !w_center.iter().all(|v| v.is_finite()) {
                    w_center = vec![0.0; d];
                }
                let center_cand = pre_map.inverse_latent(&w_center);
                let chol_w = prewhitened_chol(&pre_l, &chol, d).unwrap_or_else(|| identity_chol(d));
                let chol_cand = driver_chol(&pre_map, &chol_w);
                let pre_rank = pre_map.rank();
                let cand_geo =
                    LatentGeometry::dense(Some((pre_c, pre_l)), pre_map, center_cand, chol_cand);
                let mut rt_err = 0.0_f64;
                let mut rng =
                    sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 7, StreamTag::Fit, 0);
                for _ in 0..16 {
                    let y = sampling::std_normal_vec(&mut rng, d);
                    let theta = cand_geo.to_theta(&y);
                    let y_back = cand_geo.from_theta(&theta);
                    let num: f64 = y
                        .iter()
                        .zip(&y_back)
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let den = 1.0 + y.iter().map(|v| v * v).sum::<f64>().sqrt();
                    rt_err = rt_err.max(if num.is_finite() && den.is_finite() {
                        num / den
                    } else {
                        f64::INFINITY
                    });
                }
                if rt_err <= 1e-6 {
                    diag.cgtt_round_trip_err = diag.cgtt_round_trip_err.max(rt_err);
                    diag.notes.push(format!(
                        "cgtt discovered via local-Hessian prewhitening (rank {pre_rank})"
                    ));
                    pre_geo = Some(cand_geo);
                } else {
                    diag.cgtt_rank = 0;
                    diag.cgtt_certified = false;
                    diag.notes.push(format!(
                        "prewhitened cgtt rejected: composite round-trip error {rt_err:.3e}"
                    ));
                }
            }
        }
    }
    if diag.cgtt_attempted {
        diag.cgtt_grad_evals = ctx.budget.used().saturating_sub(disc_budget_start) as usize;
    }
    let rank = diag.cgtt_rank;

    let mut exact = if constant_hessian == Some(true) {
        try_exact_hessian_whitening(ctx, &x0, &scale, diag)
    } else {
        None
    };
    if let Some((center, l)) = exact.as_ref().filter(|_| ctx.warm_left() > 300) {
        let (error, start) = gaussian_discrepancy(ctx, center, l);
        if error > 0.15 {
            diag.notes.push(format!(
                "global Gaussian check failed (max error {error:.3})"
            ));
            constant_hessian = Some(false);
            diag.cgtt_certified = false;
            exact = None;
            if let (Some(r), Some(x)) = (&mut reference, start) {
                let allowance = (ctx.warm_left() / 4).min(2000);
                r.config.max_evals = r.n_evals + allowance as usize;
                r.restart_from(&ctx.warm_guard(allowance), &x);
                refresh_basins(Some(r), diag);
                multimodal = basins_are_separated(ctx, r, diag);
            }
        }
    }
    // Avoid the slice probes on a certified Gaussian or a ridge already
    // straightened by CGTT. A fold can exist even with just one optimum.
    let folded = !multimodal
        && rank == 0
        && constant_hessian != Some(true)
        && reference
            .as_ref()
            .is_some_and(|r| repeated_planar_folds(ctx, r));
    multimodal |= folded;
    let multiscale = !multimodal
        && rank == 0
        && reference
            .as_ref()
            .is_some_and(|r| has_multiscale_basins(r, &diag.basin_weights));
    if !multimodal && !multiscale && rank == 0 && constant_hessian != Some(true) {
        if let Some(q) = dominant.as_ref() {
            // A short PSIS pilot can miss a polynomial tail.
            // Double it when the same warmup reserve still fits.
            let n = if ctx.warm_left() > 3 * 192 && (d == 2 || (ctx.uncapped() && d <= 16)) {
                192
            } else {
                96
            };
            if ctx.warm_left() > 3 * n as u64 {
                diag.psis_k_hat = psis_k_hat(ctx, q, n);
                // Gaussian draws from a Laplace covariance undersample polynomial tails,
                // so `psis_k_hat` can occasionally dip below 0.45 on true heavy-tailed
                // targets (e.g. Student-t with small df). Run the scale-free two-radius
                // affine radial score probe (up to 32 evals) directly: require >=2/4 hits
                // when PSIS agrees, or >=3/4 unanimous-style polynomial hits across
                // independent random directions.
                let probe = confirm_polynomial_tail(ctx, reference.as_ref(), q);
                diag.heavy_tailed = probe.is_some_and(|p| {
                    (diag.psis_k_hat.is_some_and(|k| k > 0.45) && p.random_hits >= 2)
                        || p.is_heavy_tailed
                });
            }
        }
    }

    // A long list of unfinished optimization paths can look disconnected
    // under straight-line interpolation. Without two certified peaks a
    // large chart bank is expensive and poorly supported. Use these paths
    // as chain starts instead.
    let diffuse_paths = d > 16
        && reference.as_ref().is_some_and(|r| {
            r.basins.len() > 12 && r.basins.iter().filter(|b| b.laplace.is_some()).count() < 2
        });
    let routed = if d <= 96
        && !diffuse_paths
        && (multimodal || multiscale || diag.heavy_tailed)
        && reference.is_some()
    {
        CascadeKernel::MultiChartBridge
    } else if constant_hessian == Some(true) && !multimodal {
        CascadeKernel::RowMhmc
    } else {
        if d > 96
            && (multimodal || multiscale || diag.heavy_tailed)
            && ctx.cfg.force_kernel.is_none()
        {
            diag.notes.push(format!(
                "bridge bypassed for high dimension ({d}d > 96); routing to NUTS"
            ));
        }
        CascadeKernel::WalnutsNuts
    };
    let mut kernel = ctx.cfg.force_kernel.unwrap_or(routed);
    if kernel == CascadeKernel::MultiChartBridge && reference.is_none() {
        kernel = CascadeKernel::WalnutsNuts;
    }

    let exact_whitened = exact.is_some();
    let mut geometry = if let Some(geo) = pre_geo {
        geo
    } else if rank == 0 {
        let (center, chol) = exact.unwrap_or((x0, chol));
        LatentGeometry::dense(None, map, center, chol)
    } else {
        let center = map.inverse_latent(&x0);
        let chol = driver_chol(&map, &chol);
        LatentGeometry::dense(None, map, center, chol)
    };

    if kernel == CascadeKernel::MultiChartBridge {
        if let Some(r) = reference.as_ref() {
            let k0 = ctx.budget.used();
            let t0 = ctx.clock.elapsed();
            match fit_bridge(ctx, r, folded, diag) {
                Ok(k) => {
                    diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
                    diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
                    diag.kernel = Some(CascadeKernel::MultiChartBridge);
                    return CascadePlan {
                        geometry,
                        kernel: k,
                        inits: Vec::new(),
                        diagnostics: diag.clone(),
                    };
                }
                Err(e) => {
                    diag.notes
                        .push(format!("bridge build failed ({e}); falling back to NUTS"));
                    kernel = CascadeKernel::WalnutsNuts;
                }
            }
        }
    }
    let k0 = ctx.budget.used();
    let t0 = ctx.clock.elapsed();
    let (kernel, inits) = if kernel == CascadeKernel::RowMhmc {
        fit_row(ctx, &geometry, exact_whitened, diag)
    } else {
        let mut starts = Vec::new();
        // Even a single curved ridge can make the mode's Laplace metric a
        // poor global fit. Use Pathfinder's proposal when PSIS flags it.
        if let Some(r) = reference.as_ref().filter(|r| {
            let lap_mismatch = r.basins[0]
                .laplace
                .as_ref()
                .is_some_and(|lap| (r.basins[0].q.log_det_half() - lap.log_det_half()).abs() > 0.5);
            rank == 0
                && (diag.n_basins_effective >= 2
                    || (d > 16 && r.basins.len() > 1)
                    || diag.psis_k_hat.is_some_and(|k| k > 0.45)
                    || lap_mismatch)
        }) {
            let mut weights = diag.basin_weights.clone();
            if d > 16 {
                starts = r.dispersed_starts(ctx.chains());
            }
            for (b, w) in r.basins.iter().zip(&mut weights) {
                if *w < EFFECTIVE_WEIGHT {
                    *w = 0.0;
                } else if d <= 16 {
                    starts.push(b.q.mean.as_slice());
                }
            }
            let sum = weights.iter().sum::<f64>();
            if sum > 0.0 {
                for w in &mut weights {
                    *w /= sum;
                }
                let (mean, mut cov) = basin_moments(r, &weights);
                if d > 64 && !exact_whitened {
                    let diag_sd: Vec<f64> = (0..d)
                        .map(|i| {
                            let v = cov[i * d + i];
                            if v.is_finite() && v > 0.0 {
                                v.sqrt().clamp(1e-4, 1e4)
                            } else {
                                1.0
                            }
                        })
                        .collect();
                    geometry.set_diagonal(mean, diag_sd);
                } else if numenomics_ir::linalg::cholesky_f64(&mut cov, d).is_ok() {
                    geometry.set_dense(mean, cov);
                }
            }
        } else if d > 64 && rank == 0 && !exact_whitened {
            let diag_sd: Vec<f64> = (0..d)
                .map(|i| q_sd(&geometry.chol, d, i).clamp(1e-4, 1e4))
                .collect();
            let center = geometry.center.clone();
            geometry.set_diagonal(center, diag_sd);
        }
        fit_nuts(ctx, &geometry, &starts, diag)
    };
    diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
    diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
    CascadePlan {
        geometry,
        kernel,
        inits,
        diagnostics: diag.clone(),
    }
}

fn q_sd(chol: &[f64], d: usize, i: usize) -> f64 {
    (0..d)
        .map(|k| chol[i * d + k].powi(2))
        .sum::<f64>()
        .sqrt()
        .max(1e-12)
}

/// Overdispersed per-chain starts in `y` (`y = 0` is the anchor).
fn chain_inits(ctx: &Ctx<'_>, spread: f64) -> Vec<Vec<f64>> {
    (0..ctx.chains())
        .map(|c| {
            let mut rng = sampling::stream(
                ctx.cfg.seed,
                PhaseDomain::Pilot,
                100 + c as u64,
                StreamTag::Proposal,
                0,
            );
            sampling::std_normal_vec(&mut rng, ctx.d())
                .into_iter()
                .map(|v| spread * v)
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------------------- ROW-MHMC

/// Direct handoff from a Cascade constant-Hessian [`DiscoveredBasin`] to exact
/// Hessian Cholesky whitening + [`fit_row`], bypassing redundant Pathfinder (`find_basins`)
/// and CGTT (`discover`). Returns `None` if whitening fails or the global Gaussian check rejects.
fn fit_row_from_seeded_basin(
    ctx: &Ctx<'_>,
    basin: &DiscoveredBasin,
    diag: &mut CascadeDiagnostics,
) -> Option<CascadePlan> {
    let d = ctx.d();
    if basin.mode.len() != d || !basin.mode.iter().all(|v| v.is_finite()) {
        return None;
    }
    let scale: Vec<f64> = if basin.diag_scale.len() == d {
        basin
            .diag_scale
            .iter()
            .map(|&s| {
                if s.is_finite() && s > 0.0 {
                    s.clamp(1e-4, 1e4)
                } else {
                    1.0
                }
            })
            .collect()
    } else {
        vec![1.0; d]
    };
    let (center, chol) = try_exact_hessian_whitening(ctx, &basin.mode, &scale, diag)?;
    if ctx.warm_left() > 64 {
        let (error, _start) = gaussian_discrepancy(ctx, &center, &chol);
        if error > 0.15 {
            diag.notes.push(format!(
                "seeded row global Gaussian check failed (max error {error:.3}); falling back to standard warmup"
            ));
            return None;
        }
    }
    diag.n_basins = 1;
    diag.n_basins_effective = 1;
    diag.basin_weights = vec![1.0];
    let geometry = LatentGeometry::dense(None, MultiDriverCgtt::identity(d), center, chol);
    let k0 = ctx.budget.used();
    let t0 = ctx.clock.elapsed();
    let (kernel, inits) = fit_row(ctx, &geometry, true, diag);
    diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
    diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
    diag.kernel = Some(CascadeKernel::RowMhmc);
    Some(CascadePlan {
        geometry,
        kernel,
        inits,
        diagnostics: diag.clone(),
    })
}

/// Invert the constant negative Hessian and take one Newton step to the Gaussian mean.
///
/// Uses an `O(d^3 / 3)` Cholesky precision-inversion fast path (`P = L_P L_P^T`,
/// `Sigma = L_P^{-T} L_P^{-1} = L L^T`, `delta = P^{-1} g_0`) with automatic fallback to
/// `sym_eig` + `eig_rebuild` only when `P` is indefinite or near-singular.
fn try_exact_hessian_whitening(
    ctx: &Ctx<'_>,
    x0: &[f64],
    scale: &[f64],
    diag: &mut CascadeDiagnostics,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let d = ctx.d();
    if d == 0 || d > 1024 || ctx.warm_left() < 2 * d as u64 + 64 {
        return None;
    }
    let guard = ctx.warm_guard(2 * d as u64 + 2);
    let (lp0, g0, p_raw) = local_curvature(&guard, x0, scale)?;

    // Fast path: direct Cholesky of `P` -> `chol_solve` + `chol_inverse` -> Cholesky of `Sigma`.
    let cholesky_fast = || -> Option<(Vec<f64>, Vec<f64>)> {
        let mut p_chol = p_raw.clone();
        numenomics_ir::linalg::cholesky_f64(&mut p_chol, d).ok()?;
        let delta = linalg::chol_solve(&p_chol, d, &g0);
        if !delta.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut cov = linalg::chol_inverse(&p_chol, d);
        for i in 0..d {
            for j in 0..i {
                let v = f64::midpoint(cov[i * d + j], cov[j * d + i]);
                cov[i * d + j] = v;
                cov[j * d + i] = v;
            }
        }
        if !cov.iter().all(|v| v.is_finite()) {
            return None;
        }
        numenomics_ir::linalg::cholesky_f64(&mut cov, d).ok()?;
        Some((cov, delta))
    };

    let (chol, delta) = if let Some(fast) = cholesky_fast() {
        fast
    } else {
        // Spectral fallback for indefinite or near-singular Hessians.
        let (vals, vecs) = linalg::sym_eig(&p_raw, d);
        let max_lam = vals.iter().copied().fold(0.0_f64, f64::max);
        if !vals.iter().all(|v| v.is_finite()) || max_lam <= 1e-8 {
            return None;
        }
        let floor = (max_lam * 1e-10).max(1e-8);
        let mut chol = linalg::eig_rebuild(&vals, &vecs, d, |lam| 1.0 / lam.max(floor));
        let delta = linalg::matvec(&chol, d, d, &g0);
        numenomics_ir::linalg::cholesky_f64(&mut chol, d).ok()?;
        (chol, delta)
    };

    let cand_center: Vec<f64> = x0.iter().zip(delta).map(|(a, b)| a + b).collect();
    let lp_c = guard.log_density(&cand_center);
    let center = if lp_c.is_finite() && lp_c >= lp0 - 1e-4 {
        cand_center
    } else {
        x0.to_vec()
    };
    diag.notes
        .push(format!("row exact hessian cholesky whitening ({d}d)"));
    Some((center, chol))
}

fn fit_row(
    ctx: &Ctx<'_>,
    geo: &LatentGeometry,
    exact_whitened: bool,
    diag: &mut CascadeDiagnostics,
) -> (PlanKernel, Vec<Vec<f64>>) {
    let d = ctx.d();
    let mut config = if exact_whitened {
        // A quarter rotation replaces position by fresh momentum on a
        // whitened Gaussian. A two-state, strongly antithetic window chooses
        // that endpoint with near-unit probability at equal energy.
        RowMhmcConfig {
            window_len: 2,
            step_size: std::f64::consts::FRAC_PI_2,
            step_jitter: 0.0,
            eta: 0.99,
            origin: WindowOrigin::Uniform,
        }
    } else {
        RowMhmcConfig {
            window_len: 3,
            step_size: 1.2,
            step_jitter: 0.3,
            eta: 0.5,
            origin: WindowOrigin::Uniform,
        }
    };
    let mut model = FrozenDplrHarmonic::isotropic(vec![0.0; d], 1.0).expect("unit model");
    let mut inits = chain_inits(ctx, if exact_whitened { 1.0 } else { 0.5 });
    let cost = (config.window_len - 1) as u64;
    let per_chain = ctx.warm_left() / ctx.chains() as u64;
    let n_warm = if exact_whitened {
        if per_chain >= 30 { 12 } else { 0 }
    } else {
        (per_chain / cost).saturating_sub(2).min(150) as usize
    };
    if n_warm >= 10 {
        let runs: Vec<(Vec<Vec<f64>>, f64, Vec<f64>)> = ctx.map_chains(|c| {
            let guard = BudgetedTarget::new(
                ctx.target,
                ctx.budget,
                ctx.warm_stop,
                per_chain,
                ctx.warm_deadline,
            );
            let lt = latent_target(&guard, geo);
            let Ok(sampler) = RowMhmcSampler::new(
                &lt,
                config.clone(),
                RowIntegrator::SplitHarmonic(model.clone()),
            ) else {
                return (Vec::new(), 0.0, inits[c].clone());
            };
            let Some(mut st) = RowState::new(&lt, inits[c].clone()) else {
                return (Vec::new(), 0.0, inits[c].clone());
            };
            let mut out = Vec::with_capacity(n_warm);
            let mut moved = 0usize;
            for t in 0..n_warm {
                let mut rng = sampling::stream(
                    ctx.cfg.seed,
                    PhaseDomain::Pilot,
                    c as u64,
                    StreamTag::Kernel,
                    t as u64,
                );
                let prev = st.clone();
                let tr = sampler.transition(&mut st, &mut rng);
                if guard.exhausted() {
                    st = prev;
                    break;
                }
                moved += usize::from(tr.selected != tr.origin);
                out.push(st.q.clone());
            }
            let rate = moved as f64 / out.len().max(1) as f64;
            (out, rate, st.q)
        });
        let rate = runs.iter().map(|r| r.1).sum::<f64>() / runs.len() as f64;
        if rate < 0.35 {
            config.step_size *= 0.5;
            diag.notes
                .push(format!("row warmup move rate {rate:.2}; step halved"));
        }
        inits = runs.iter().map(|r| r.2.clone()).collect();
        // DPLR fit: precision a I + V diag(lambda) V^T from the pooled warmup covariance.
        let pooled: Vec<&Vec<f64>> = runs
            .iter()
            .flat_map(|r| r.0.iter().skip(r.0.len() / 4))
            .collect();
        if !exact_whitened && pooled.len() >= 2 * d + 10 {
            if let Some(m) = fit_dplr(&pooled, d) {
                diag.harmonic_rank = m.1;
                model = m.0;
            }
        }
        // Post-DPLR step-size retune under the fitted harmonic model.
        if diag.harmonic_rank > 0 {
            let pre_dplr_rate = rate;
            let per_chain2 = ctx.warm_left() / ctx.chains() as u64;
            let n_probe = 16usize;
            if per_chain2 >= 36 {
                let runs2: Vec<(f64, Vec<f64>)> = ctx.map_chains(|c| {
                    let guard = BudgetedTarget::new(
                        ctx.target,
                        ctx.budget,
                        ctx.warm_stop,
                        per_chain2,
                        ctx.warm_deadline,
                    );
                    let lt = latent_target(&guard, geo);
                    let Ok(sampler) = RowMhmcSampler::new(
                        &lt,
                        config.clone(),
                        RowIntegrator::SplitHarmonic(model.clone()),
                    ) else {
                        return (0.0, inits[c].clone());
                    };
                    let Some(mut st) = RowState::new(&lt, inits[c].clone()) else {
                        return (0.0, inits[c].clone());
                    };
                    let mut moved = 0usize;
                    let mut done = 0usize;
                    for t in 0..n_probe {
                        let mut rng = sampling::stream(
                            ctx.cfg.seed,
                            PhaseDomain::Pilot,
                            200 + c as u64,
                            StreamTag::Kernel,
                            t as u64,
                        );
                        let prev = st.clone();
                        let tr = sampler.transition(&mut st, &mut rng);
                        if guard.exhausted() {
                            st = prev;
                            break;
                        }
                        moved += usize::from(tr.selected != tr.origin);
                        done += 1;
                    }
                    let rate = moved as f64 / done.max(1) as f64;
                    (rate, st.q)
                });
                let rate = runs2.iter().map(|r| r.0).sum::<f64>() / runs2.len() as f64;
                inits = runs2.into_iter().map(|r| r.1).collect();
                if rate < 0.40 && pre_dplr_rate >= 0.45 {
                    model = FrozenDplrHarmonic::isotropic(vec![0.0; d], 1.0).expect("unit model");
                    diag.harmonic_rank = 0;
                    diag.notes.push(format!(
                        "row rejected dplr: move rate {pre_dplr_rate:.2} -> {rate:.2}"
                    ));
                } else if rate < 0.45 {
                    config.step_size *= 0.65;
                    diag.notes.push(format!(
                        "row post-dplr move rate {rate:.2}; step scaled 0.65"
                    ));
                } else if rate > 0.90 {
                    config.step_size = (config.step_size * 1.25).min(1.6);
                    diag.notes.push(format!(
                        "row post-dplr move rate {rate:.2}; step scaled 1.25"
                    ));
                }
            }
        }
    }
    diag.row_window_len = config.window_len;
    diag.step_size = config.step_size;
    (PlanKernel::Row { config, model }, inits)
}

/// Fit `A = a I + V diag(lambda) V^T` to the inverse sample covariance, keeping the
/// `k <= min(4, d)` eigen-directions whose variance deviates most from the bulk.
fn fit_dplr(draws: &[&Vec<f64>], d: usize) -> Option<(FrozenDplrHarmonic, usize)> {
    let n = draws.len() as f64;
    let mut mean = vec![0.0; d];
    for x in draws {
        for (m, v) in mean.iter_mut().zip(x.iter()) {
            *m += v / n;
        }
    }
    let mut cov = vec![0.0; d * d];
    for x in draws {
        for i in 0..d {
            for j in 0..d {
                cov[i * d + j] += (x[i] - mean[i]) * (x[j] - mean[j]) / (n - 1.0);
            }
        }
    }
    let (vals, vecs) = linalg::sym_eig(&cov, d);
    if vals.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return None;
    }
    let mut logs: Vec<f64> = vals.iter().map(|v| v.ln()).collect();
    logs.sort_by(f64::total_cmp);
    let a = (-logs[d / 2]).exp();
    let mut idx: Vec<usize> = (0..d).collect();
    idx.sort_by(|&i, &j| {
        (vals[j].ln() + a.ln())
            .abs()
            .total_cmp(&(vals[i].ln() + a.ln()).abs())
    });
    let k = d.min(4);
    let mut v_cols = Vec::new();
    let mut lambda = Vec::new();
    for &i in idx.iter().take(k) {
        let prec = 1.0 / vals[i];
        if (prec / a - 1.0).abs() < 0.25 {
            continue;
        }
        v_cols.push((0..d).map(|r| vecs[r * d + i]).collect::<Vec<f64>>());
        lambda.push(prec - a);
    }
    let r = v_cols.len();
    FrozenDplrHarmonic::new(mean, a, v_cols, lambda)
        .ok()
        .map(|m| (m, r))
}

// ---------------------------------------------------------------------------- NUTS

const PILOT_DEPTH: usize = 5;

fn walnuts_config() -> NutsConfig {
    NutsConfig {
        target_accept: 0.80,
        max_tree_depth: PILOT_DEPTH,
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        walnuts_randomized: true,
        ..NutsConfig::default()
    }
}

/// A failed initial evaluation is the only case with no checkpoint. In
/// particular a segment interrupted during retuning still has a position.
struct Pilot {
    segment: Option<NutsSegment>,
    evals: u64,
}

impl Pilot {
    fn position<'a>(&'a self, initial: &'a [f64]) -> &'a [f64] {
        self.segment.as_ref().map_or(initial, |s| &s.final_theta)
    }

    fn cost(&self) -> Option<f64> {
        let n = self.segment.as_ref()?.steps();
        (n > 0).then_some(self.evals as f64 / n as f64)
    }

    fn step_size(&self) -> Option<f64> {
        let s = self.segment.as_ref()?;
        let eps = s.chain.final_step_size;
        (s.completed_retune_steps >= 3 && eps.is_finite() && eps > 0.0).then_some(eps)
    }

    fn late_divergence(&self) -> bool {
        self.segment
            .as_ref()
            .is_some_and(|s| s.last_divergence > s.steps() / 2)
    }
}

/// Use only completed warmup evidence. Never move a chain to a sibling's
/// position or change its step size in production.
fn rescue_steps(steps: &mut [f64], pilots: &[Pilot]) {
    let mut healthy: Vec<_> = steps
        .iter()
        .zip(pilots)
        .filter(|(_, p)| !p.late_divergence() && p.step_size().is_some())
        .map(|(&eps, _)| eps)
        .collect();
    if healthy.len() < 3 {
        return;
    }
    healthy.sort_by(f64::total_cmp);
    let median = healthy[healthy.len() / 2];
    for (i, eps) in steps.iter_mut().enumerate() {
        if *eps < median / 4.0
            && pilots
                .iter()
                .enumerate()
                .all(|(j, p)| i == j || !p.late_divergence())
        {
            *eps = median * 0.75;
        }
    }
}

/// Compare the slowest pilot with the budget per retained draw. Each
/// additional doubling can double cost. Leave slack for occasional deep trees.
#[cfg(test)]
fn production_schedule(cost: f64, allowance: f64) -> (usize, f64) {
    production_schedule_from(PILOT_DEPTH, cost, allowance)
}

fn production_schedule_from(base_depth: usize, cost: f64, allowance: f64) -> (usize, f64) {
    let mut depth = base_depth;
    let mut projected = cost.max(1.0);
    let limit = if allowance >= 16.0 * projected { 8 } else { 7 }.max(base_depth);
    while depth < limit && allowance >= 2.5 * projected {
        depth += 1;
        projected *= 2.0;
    }
    (depth, projected)
}

fn fit_nuts(
    ctx: &Ctx<'_>,
    geo: &LatentGeometry,
    starts: &[&[f64]],
    diag: &mut CascadeDiagnostics,
) -> (PlanKernel, Vec<Vec<f64>>) {
    let d = ctx.d();
    let mut config = walnuts_config();
    let c = ctx.chains();
    let mut inits0 = chain_inits(ctx, if starts.is_empty() { 0.5 } else { 0.25 });
    for (init, mean) in inits0.iter_mut().zip(starts.iter().cycle()) {
        for (x, mu) in init.iter_mut().zip(geo.from_theta(mean)) {
            *x += mu;
        }
    }
    // Stage A is evaluation-limited. The transition caps bound memory and
    // leave unused cheap-target evaluations available to retune and sample.
    let pilot_start = ctx.clock.elapsed();
    let pilot_evals_start = ctx.budget.used();
    let uncapped = ctx.uncapped();
    let per_chain_a = ctx.warm_left() * 65 / 100 / c as u64;
    let unit = LowRankDiagMetric::diagonal(&vec![1.0; d]);
    let pilot = |k: usize,
                 stage,
                 allowance,
                 init: &[f64],
                 metric: &LowRankDiagMetric,
                 eps,
                 retune,
                 draws,
                 cfg: &NutsConfig| {
        let guard = BudgetedTarget::new(
            ctx.target,
            ctx.budget,
            ctx.warm_stop,
            allowance,
            ctx.warm_deadline,
        );
        let lt = latent_target(&guard, geo);
        let segment = run_nuts_segment_until(
            &mut TargetEvaluator::new(&lt),
            init,
            metric.clone(),
            eps,
            retune,
            draws,
            cfg,
            mix(ctx.cfg.seed, stage, k as u64),
            k as u32,
            || guard.exhausted(),
        )
        .ok();
        Pilot {
            segment,
            evals: guard.used(),
        }
    };
    let mut cfg_a = config.clone();
    if uncapped {
        // Measure the stability of ordinary leapfrog directly. Subdivision in
        // a WALNUTS pilot is a randomized event even on smooth targets.
        cfg_a.enable_walnuts_microstep = false;
        cfg_a.walnuts_always_in_production = false;
        cfg_a.max_tree_depth = 6;
    }
    let (retune_a, draws_a) = if uncapped {
        if d > 16 { (150, 150) } else { (75, 75) }
    } else {
        (128, 128)
    };
    let mut a = ctx.map_chains(|k| {
        pilot(
            k,
            10,
            per_chain_a,
            &inits0[k],
            &unit,
            f64::NAN,
            retune_a,
            draws_a,
            &cfg_a,
        )
    });
    let mut metric = NutsSegment::pooled_metric(d, a.iter().filter_map(|p| p.segment.as_ref()));
    let mut scale = metric_scale_ratio(0.0, metric.log_det_inv_mass(), d);
    let mut inits_after_a: Vec<Vec<f64>> =
        (0..c).map(|k| a[k].position(&inits0[k]).to_vec()).collect();
    if a.iter().any(Pilot::late_divergence) {
        config.target_accept = 0.85;
    }

    // In uncapped default mode on medium/high-dimensional targets (`d > 16`), run a second
    // expanding metric window under the Stage-A metric at deeper tree depth before freezing
    // the residual mass matrix, mirroring multi-window HMC warmup so global ridge directions
    // are captured after initial scale equilibration.
    if uncapped && d > 16 {
        let old_ld = metric.log_det_inv_mass();
        let mut cfg_a2 = cfg_a.clone();
        let pilot_limit = ((1_usize << cfg_a.max_tree_depth) - 1) as f64;
        let saturated = a
            .iter()
            .filter_map(Pilot::cost)
            .any(|cost| cost > 0.75 * pilot_limit);
        cfg_a2.max_tree_depth = if saturated { 9 } else { 8 };
        cfg_a2.target_accept = config.target_accept;
        let per_chain_a2 = ctx.warm_left() / c as u64;
        let a2 = ctx.map_chains(|k| {
            let eps0 = a[k]
                .step_size()
                .map_or(f64::NAN, |eps| (eps * scale).clamp(1e-7, 10.0));
            pilot(
                k,
                12,
                per_chain_a2,
                &inits_after_a[k],
                &metric,
                eps0,
                100,
                if saturated { 350 } else { 200 },
                &cfg_a2,
            )
        });
        if a2
            .iter()
            .filter_map(|p| p.segment.as_ref())
            .map(NutsSegment::steps)
            .sum::<usize>()
            >= 64
        {
            let refined =
                NutsSegment::pooled_metric(d, a2.iter().filter_map(|p| p.segment.as_ref()));
            scale = metric_scale_ratio(old_ld, refined.log_det_inv_mass(), d);
            metric = refined;
            inits_after_a = (0..c)
                .map(|k| a2[k].position(&inits_after_a[k]).to_vec())
                .collect();
            if a2.iter().any(Pilot::late_divergence) {
                config.target_accept = 0.85;
            }
            a = a2;
        }
    }
    let cost_a = a.iter().filter_map(Pilot::cost).fold(0.0, f64::max);

    // Stage B spends the remaining warmup budget at the new metric. Use
    // each chain's measured cost and account for the change in metric volume.
    let per_chain_b = ctx.warm_left() / c as u64;
    let rescaled = |k: usize| a[k].step_size().map(|eps| (eps * scale).clamp(1e-7, 10.0));
    let mut cfg_b = config.clone();
    if uncapped {
        cfg_b.enable_walnuts_microstep = false;
        cfg_b.walnuts_always_in_production = false;
        cfg_b.max_tree_depth = 10;
        if a.iter().any(Pilot::late_divergence) && diag.n_basins_effective > 2 {
            cfg_b.target_accept = 0.90;
            config.target_accept = 0.90;
        }
    }
    let b = ctx.map_chains(|k| {
        let cost = a[k].cost().unwrap_or(cost_a.max(1.0));
        // Longer windows help high-dimensional scales equilibrate. On
        // small curved targets leave that budget for independent momenta
        // under the frozen kernel rather than prolonged dual averaging.
        let retune = if uncapped {
            if d <= 16 { 150 } else { 200 }
        } else {
            let max_retune = if d <= 16 { 150 } else { 512 };
            ((per_chain_b as f64 / cost) as usize).clamp(5, max_retune)
        };
        pilot(
            k,
            11,
            per_chain_b,
            &inits_after_a[k],
            &metric,
            rescaled(k).unwrap_or(f64::NAN),
            retune,
            0,
            &cfg_b,
        )
    });
    let mut step_sizes: Vec<_> = (0..c)
        .map(|k| {
            let eps = b[k].step_size().or_else(|| rescaled(k)).unwrap_or(0.1);
            if geo.map.rank() > 0 {
                eps.min(0.45 / (d as f64).powf(0.25))
            } else {
                eps
            }
        })
        .collect();
    rescue_steps(&mut step_sizes, &b);
    let inits = (0..c)
        .map(|k| b[k].position(&inits_after_a[k]).to_vec())
        .collect();
    // With zero retune steps the production API preserves the input switch,
    // so freeze both switches here. No decision depends on a production state.
    // A broad global proposal (high PSIS k) says little about local
    // integrator stability. Trust the post-adaptation trajectories.
    let pilot_depth = cfg_b.max_tree_depth;
    let full_tree = ((1usize << pilot_depth) - 1) as f64;
    let costs = b.iter().filter_map(Pilot::cost);
    let fastest = costs.clone().fold(f64::INFINITY, f64::min);
    let slowest = costs.fold(0.0, f64::max);
    // The final metric is shared. A whole doubling of disagreement between
    // chains reaching deep trees suggests uneven local stiffness. Keep a
    // safety margin for such trajectories even after a short clean retune.
    let uneven_depth = slowest > 0.5 * full_tree && fastest < 0.5 * slowest;
    let keep_walnuts = if uncapped {
        uneven_depth
            || a.iter()
                .any(|p| p.segment.as_ref().is_none_or(|s| s.steps() < 8) || p.late_divergence())
            || b.iter().any(|p| {
                p.segment
                    .as_ref()
                    .is_none_or(|s| s.steps() < 8 || s.last_divergence > s.steps() / 4)
            })
    } else {
        geo.map.rank() > 0
            || diag.heavy_tailed
            || diag.n_basins_effective > 1
            || diag.psis_k_hat.is_some_and(|k| k > 0.45)
            || a.iter().chain(&b).any(|p| {
                p.segment.as_ref().is_none_or(|s| {
                    s.steps() < 8
                        || (d <= 32 && (s.last_divergence > 0 || s.last_subdivision > 0))
                        || s.last_divergence.max(s.last_subdivision) > s.steps() / 2
                })
            })
    };
    if uncapped && keep_walnuts {
        config.walnuts_max_halvings = 8;
    }
    config.enable_walnuts_microstep = keep_walnuts;
    config.walnuts_always_in_production = keep_walnuts;

    let cost = slowest.max(cost_a).max(1.0);
    // Keep retries rare on long trajectories. A one-nat threshold still
    // corrects every randomized level choice in both directions.
    if keep_walnuts
        && ((uncapped && uneven_depth) || cost > 1.5 * full_tree)
        && !a.iter().chain(&b).any(Pilot::late_divergence)
    {
        config.walnuts_delta_h = 1.0;
    }
    let mut available = ctx.budget.remaining() as f64;
    let elapsed = ctx.clock.elapsed() - pilot_start;
    if let Some(deadline) = ctx.deadline.filter(|_| elapsed > 0.0) {
        let spent = ctx.budget.used().saturating_sub(pilot_evals_start);
        available = available.min(deadline.remaining() * spent as f64 / elapsed);
    }
    let allowance = available / (c as f64 * ctx.cfg.draws_per_chain.max(1) as f64);
    let (depth, cost_per_draw) = if uncapped && ctx.deadline.is_none() {
        (pilot_depth, cost)
    } else {
        production_schedule_from(pilot_depth, cost, allowance)
    };
    config.max_tree_depth = depth;
    diag.step_size = step_sizes.iter().sum::<f64>() / c as f64;
    diag.notes.push(format!(
        "NUTS residual rank {}, depth {depth}, WALNUTS {keep_walnuts}, pilot cost {cost:.1}",
        metric.rank()
    ));
    (
        PlanKernel::Nuts {
            metric,
            step_sizes,
            config,
            cost_per_draw,
        },
        inits,
    )
}

// ---------------------------------------------------------------------------- bridge

/// Estimated target evaluations per DEO round with bit-identical state caching active.
fn bridge_round_cost(cfg: &BridgeRunConfig, has_imh: bool) -> f64 {
    let m = cfg.betas.len();
    // Current residual & grad_r are cached across chart jumps, within-chart entry, and swaps.
    // The `+ 1` conservatively accounts for occasional chart-jump cache invalidations.
    let per_replica =
        cfg.n_jumps + usize::from(has_imh) + 1 + cfg.n_within * (cfg.row.window_len - 1);
    ((m - 1) * per_replica + 1) as f64
}

/// Redistribute `new_m` inverse temperatures `0 = beta_0 < ... < beta_{new_m - 1} = 1`
/// using cumulative empirical swap rejection rates `r_e = 1 - swap_accept[e]`
/// (Syed et al. 2022 optimal communication-barrier spacing).
fn grow_barrier_ladder(betas: &[f64], swap_accept: &[f64], new_m: usize) -> Vec<f64> {
    let k = betas.len();
    if new_m <= k || k < 2 {
        return betas.to_vec();
    }
    let n_edges = k - 1;
    let mut cum = Vec::with_capacity(k);
    cum.push(0.0_f64);
    for e in 0..n_edges {
        let rej = (1.0 - swap_accept.get(e).copied().unwrap_or(0.0)).clamp(0.05, 1.0);
        cum.push(cum[e] + rej);
    }
    let total = cum[n_edges].max(1e-12);
    let mut next = Vec::with_capacity(new_m);
    next.push(0.0);
    for i in 1..(new_m - 1) {
        let target = total * (i as f64) / ((new_m - 1) as f64);
        let mut idx = 0;
        while idx + 1 < n_edges && cum[idx + 1] < target {
            idx += 1;
        }
        let span = (cum[idx + 1] - cum[idx]).max(1e-12);
        let frac = ((target - cum[idx]) / span).clamp(0.0, 1.0);
        let b = betas[idx] + frac * (betas[idx + 1] - betas[idx]);
        let prev = *next.last().unwrap_or(&0.0);
        next.push(b.max(prev + 1e-4).min(1.0 - 1e-4 * (new_m - 1 - i) as f64));
    }
    next.push(1.0);
    next
}

/// Resize each chain's replica states when growing the DEO ladder from `old_betas` to
/// `new_betas`, cloning the nearest warmed replica state for each new slot.
fn resize_bridge_states(
    states: Vec<Vec<BridgeState>>,
    old_betas: &[f64],
    new_betas: &[f64],
) -> Vec<Vec<BridgeState>> {
    states
        .into_iter()
        .map(|chain| {
            new_betas
                .iter()
                .map(|&nb| {
                    let best_idx = old_betas
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| ((*a - nb).abs()).total_cmp(&(*b - nb).abs()))
                        .map_or(0, |(idx, _)| idx);
                    chain[best_idx].clone()
                })
                .collect()
        })
        .collect()
}

fn fit_bridge(
    ctx: &Ctx<'_>,
    reference: &MultipathReference,
    folded: bool,
    diag: &mut CascadeDiagnostics,
) -> Result<PlanKernel, String> {
    let d = ctx.d();
    let b = reference.basins.len();
    let psis_draws = ((ctx.warm_left() / (3 * (b as u64 + 1))) as usize).clamp(16, 256);
    let build_guard = ctx.warm_guard((psis_draws * (b + 1)) as u64);
    let built = MultiChartResidualBridge::from_basins(
        &build_guard,
        reference,
        &BridgeBuildConfig {
            psis_draws,
            seed: mix(ctx.cfg.seed, 20, 0),
            ..BridgeBuildConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    fit_bridge_from_built(ctx, built, folded, d, diag)
}

fn fit_bridge_from_scout_basins(
    ctx: &Ctx<'_>,
    basins: &[DiscoveredBasin],
    diag: &mut CascadeDiagnostics,
) -> Result<PlanKernel, String> {
    let d = ctx.d();
    let b = basins.len();
    let psis_draws = ((ctx.warm_left() / (3 * (b as u64 + 1))) as usize).clamp(16, 256);
    let build_guard = ctx.warm_guard((psis_draws * (b + 1)) as u64);
    let built = MultiChartResidualBridge::from_scout_basins(
        &build_guard,
        basins,
        &BridgeBuildConfig {
            psis_draws,
            seed: mix(ctx.cfg.seed, 20, 0),
            ..BridgeBuildConfig::default()
        },
    )
    .map_err(|e| e.to_string())?;
    fit_bridge_from_built(ctx, built, false, d, diag)
}

#[allow(clippy::too_many_lines)]
fn fit_bridge_from_built(
    ctx: &Ctx<'_>,
    built: MultiChartResidualBridge<'_>,
    folded: bool,
    d: usize,
    diag: &mut CascadeDiagnostics,
) -> Result<PlanKernel, String> {
    let mut charts = built.charts().to_vec();
    if folded && diag.n_basins_effective < 3 {
        // The slice found at least three crossings. Inflating just one or two
        // narrow local fits can still miss a whole arm. Use the slice probe's
        // origin and unit scale for the defensive chart, keeping its radial tail.
        charts[0] = BridgeChart::new(vec![0.0; d], identity_chol(d), charts[0].radial())
            .map_err(|e| e.to_string())?;
    }
    let weights = built.weights();
    let imh_proposal = built.imh_proposal().cloned();
    let has_imh = imh_proposal.is_some();
    if built.heavy_tail_detected() {
        diag.heavy_tailed = true;
    }
    diag.bridge_weights.clone_from(&weights);
    diag.bridge_radial_charts = charts.iter().filter(|c| c.radial().is_some()).count();

    // Adaptive communication-barrier ladder: start lean at M = 2, n_within = 1, n_jumps = 1
    // and only escalate M (up to 6) / n_within (up to 2) when empirical swap acceptance or
    // cold within-chart move rate stays below 0.35 and predicted round-trips per eval fit
    // inside the sampling budget. Freeze before production.
    let c = ctx.chains() as f64;
    let n = ctx.cfg.draws_per_chain.max(2) as f64;
    let sampling = ctx.budget.cap().saturating_sub(ctx.warm_stop) as f64;
    let row = RowMhmcConfig {
        window_len: if diag.heavy_tailed { 6 } else { 4 },
        step_size: 0.75 / (d as f64).powf(0.25),
        step_jitter: 0.45,
        eta: 0.5,
        origin: WindowOrigin::Uniform,
    };
    let mut config = BridgeRunConfig {
        betas: vec![0.0, 1.0],
        row,
        n_within: 1,
        n_jumps: 1,
    };
    let m_max = 6_usize;

    // Initial reference draws at beta = [0.0, 1.0].
    let mut states: Vec<Vec<BridgeState>> = ctx.map_chains(|k| {
        let mut rng = sampling::stream(
            ctx.cfg.seed,
            PhaseDomain::Pilot,
            200 + k as u64,
            StreamTag::Island,
            0,
        );
        config
            .betas
            .iter()
            .map(|_| built.exact_reference_draw(&mut rng))
            .collect()
    });
    drop(built);

    // Helper to execute one warmup wave across all chains with the current frozen config.
    let run_wave = |states: &[Vec<BridgeState>],
                    config: &BridgeRunConfig,
                    rounds: usize,
                    start_parity: usize,
                    wave_tag: u64|
     -> Vec<(Vec<BridgeState>, f64, Vec<f64>, usize)> {
        let allowance = ctx.warm_left() / ctx.chains() as u64;
        ctx.map_chains(|k| {
            let guard = BudgetedTarget::new(
                ctx.target,
                ctx.budget,
                ctx.warm_stop,
                allowance,
                ctx.warm_deadline,
            );
            let bridge = MultiChartResidualBridge::new(&guard, charts.clone(), &weights)
                .expect("validated charts")
                .with_imh(imh_proposal.clone());
            let seed = mix(ctx.cfg.seed, 21 + wave_tag, k as u64);
            match bridge.run_deo_until(&states[k], config, rounds, start_parity, seed, || {
                guard.exhausted()
            }) {
                Ok(run) if !run.draws.is_empty() => (
                    run.states,
                    run.cold_within_move,
                    run.swap_accept,
                    run.draws.len(),
                ),
                _ => (states[k].clone(), 0.0, Vec::new(), 0),
            }
        })
    };

    let summarize_wave = |runs: &[(Vec<BridgeState>, f64, Vec<f64>, usize)],
                          n_edges: usize,
                          start_parity: usize|
     -> (bool, bool, f64, f64, Vec<f64>) {
        let mut edge_acc = vec![0.0_f64; n_edges];
        let mut edge_try = vec![0_usize; n_edges];
        let mut cold_move_weighted = 0.0_f64;
        let mut cold_rounds = 0_usize;
        for r in runs {
            if r.3 == 0 {
                continue;
            }
            cold_move_weighted += r.1 * r.3 as f64;
            cold_rounds += r.3;
            for e in 0..n_edges {
                let tries = deo_edge_tries(r.3, start_parity, e);
                edge_acc[e] += tries as f64 * r.2.get(e).copied().unwrap_or(0.0);
                edge_try[e] += tries;
            }
        }
        let completed = cold_rounds > 0;
        let rate_ev = completed && edge_try.iter().all(|&t| t > 0);
        let within_move = if completed {
            cold_move_weighted / cold_rounds as f64
        } else {
            0.0
        };
        let edge_rates: Vec<f64> = edge_acc
            .iter()
            .zip(&edge_try)
            .map(|(&a, &t)| if t > 0 { a / t as f64 } else { 0.0 })
            .collect();
        let min_swap = edge_rates.iter().copied().fold(1.0_f64, f64::min);
        (completed, rate_ev, min_swap, within_move, edge_rates)
    };

    // Wave 0..: adaptive communication-barrier ladder escalation starting at M = 2.
    let mut wave_idx = 0_u64;
    let mut parity = 0_usize;
    let mut last_completed = true;
    let mut last_rate_ev = false;
    let mut last_min_swap = 0.0_f64;
    let mut last_within_move = 0.0_f64;
    let mut total_burn_rounds = 0_usize;
    let mut adapted_step = false;

    loop {
        let cost = bridge_round_cost(&config, has_imh);
        let per_chain = ctx.warm_left() / ctx.chains() as u64;
        let max_affordable = (per_chain as f64 / cost) as usize;
        let rounds = max_affordable.min(16) & !1;
        if rounds < 2 {
            break;
        }
        let start_parity = parity;
        let runs = run_wave(&states, &config, rounds, start_parity, wave_idx);
        wave_idx += 1;
        parity = (parity + rounds) & 1;
        total_burn_rounds += rounds;
        let n_edges = config.betas.len().saturating_sub(1);
        let (completed, rate_ev, min_swap, within_move, edge_rates) =
            summarize_wave(&runs, n_edges, start_parity);
        last_completed = completed;
        last_rate_ev = rate_ev;
        last_min_swap = min_swap;
        last_within_move = within_move;
        states = runs.into_iter().map(|r| r.0).collect();

        // Adapt ROW-MHMC step size on the first completed wave.
        if !adapted_step && completed {
            adapted_step = true;
            if within_move < 0.20 {
                config.row.step_size *= 0.30;
            } else if within_move < 0.35 {
                config.row.step_size *= 0.5;
            } else if within_move < 0.45 {
                config.row.step_size *= 0.70;
            } else if within_move > 0.90 {
                config.row.step_size = (config.row.step_size * 1.25).min(1.2);
            }
        }

        if !completed || !rate_ev {
            break;
        }

        // Check Syed et al. (2022) barrier criterion: grow M only when an edge swap rate is
        // below 0.35 and predicted round-trips per eval improve within the sampling budget.
        let cur_m = config.betas.len();
        let cur_lambda: f64 = edge_rates.iter().map(|&a| (1.0 - a).clamp(0.0, 1.0)).sum();
        let cur_rt_per_eval =
            1.0 / (2.0 * (1.0 + cur_lambda) * bridge_round_cost(&config, has_imh));
        let mut escalated = false;
        if min_swap < 0.35 && cur_m < m_max && wave_idx < 4 {
            let new_m = if cur_m == 2 && min_swap < 0.12 {
                4.min(m_max)
            } else {
                (cur_m + 1).min(m_max)
            };
            let new_betas = grow_barrier_ladder(&config.betas, &edge_rates, new_m);
            let trial = BridgeRunConfig {
                betas: new_betas.clone(),
                ..config.clone()
            };
            let trial_cost = bridge_round_cost(&trial, has_imh);
            // Predict barrier drop assuming edges split uniformly in rejection rate.
            let pred_edge_rej = (cur_lambda / (new_m - 1) as f64).min(0.95);
            let pred_rt_per_eval =
                1.0 / (2.0 * (1.0 + (new_m - 1) as f64 * pred_edge_rej) * trial_cost);
            let fits_budget = c * n * trial_cost <= 0.9 * sampling;
            if fits_budget && (min_swap < 0.25 || pred_rt_per_eval >= 0.75 * cur_rt_per_eval) {
                states = resize_bridge_states(states, &config.betas, &new_betas);
                config = trial;
                escalated = true;
            }
        } else if within_move < 0.35 && config.n_within < 2 && wave_idx < 4 {
            let trial = BridgeRunConfig {
                n_within: 2,
                ..config.clone()
            };
            if c * n * bridge_round_cost(&trial, has_imh) <= 0.85 * sampling {
                config = trial;
                escalated = true;
            }
        }
        if !escalated {
            break;
        }
    }

    // Freeze M, beta, n_within, step_size, and imh_proposal before production.
    diag.bridge_betas.clone_from(&config.betas);
    let cost_per_round = bridge_round_cost(&config, has_imh);
    let phase2_rounds =
        (((ctx.warm_left() / ctx.chains() as u64) as f64 / cost_per_round) as usize).min(20) & !1;
    let phase2_completed;
    let phase2_rate_evidence;
    let phase2_min_swap;
    let phase2_within_move;
    if phase2_rounds >= 2 {
        let start_parity = parity;
        let runs = run_wave(&states, &config, phase2_rounds, start_parity, wave_idx);
        let n_edges = config.betas.len().saturating_sub(1);
        let (comp, ev, ms, wm, _) = summarize_wave(&runs, n_edges, start_parity);
        phase2_completed = comp;
        phase2_rate_evidence = ev;
        phase2_min_swap = ms;
        phase2_within_move = wm;
        states = runs.into_iter().map(|r| r.0).collect();
        total_burn_rounds += phase2_rounds;
    } else {
        phase2_completed = last_completed;
        phase2_rate_evidence = last_rate_ev;
        phase2_min_swap = last_min_swap;
        phase2_within_move = last_within_move;
    }

    if ctx.cfg.force_kernel.is_none()
        && ((!phase2_completed && phase2_rounds > 0)
            || (total_burn_rounds >= 4
                && (!phase2_rate_evidence || phase2_min_swap < 0.02 || phase2_within_move < 0.02)))
    {
        return Err(format!(
            "bridge burn-in stalled (completed={phase2_completed}, evidence={phase2_rate_evidence}, min_swap={phase2_min_swap:.3}, cold_within_move={phase2_within_move:.3})"
        ));
    }
    diag.step_size = config.row.step_size;
    Ok(PlanKernel::Bridge {
        charts,
        weights,
        imh_proposal,
        config,
        states,
        cost_per_round,
    })
}

// ------------------------------------------------------------------------------------------
// Standalone coupled burn-in diagnostic.
// ------------------------------------------------------------------------------------------

/// Locate the first crossing of a nonincreasing diagnostic without scanning a large cap.
fn first_crossing(
    cap: usize,
    threshold: f64,
    value: impl Fn(usize) -> f64,
) -> Option<(usize, f64)> {
    if !(value(cap) <= threshold) {
        return None;
    }
    let (mut lo, mut hi) = (0, cap);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if value(mid) <= threshold {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some((lo, value(lo)))
}

/// Upper enclosure of `(1 - beta)^t` by repeated squaring, rounding outwards at each step.
fn minorization_tv_upper(beta: f64, mut t: usize) -> f64 {
    let mut factor = (1.0 - beta).next_up().min(1.0);
    let mut upper = 1.0;
    while t > 0 {
        if t % 2 == 1 {
            upper = (upper * factor).next_up().min(1.0);
        }
        factor = (factor * factor).next_up().min(1.0);
        t /= 2;
    }
    upper
}

impl CoupledBurnInCertification {
    fn from_meetings(
        lag: usize,
        n_pairs: usize,
        n_censored: usize,
        meeting_times: Vec<usize>,
        max_iters: usize,
        imh_minorization: Option<f64>,
        require: bool,
    ) -> Self {
        // Old reports did not record a cap. Their times can still be described,
        // but only a positive, recorded horizon can support a certificate.
        let pairs_complete = lag > 0
            && n_pairs > 0
            && n_censored == 0
            && meeting_times.len() == n_pairs
            && meeting_times
                .iter()
                .all(|&tau| lag < tau && (max_iters == 0 || tau <= max_iters));
        let empirical = if pairs_complete {
            let last = meeting_times.iter().copied().max().unwrap_or(0);
            first_crossing(last, 0.05, |t| {
                mean_lagged_meeting_count(&meeting_times, lag, t)
            })
        } else {
            None
        };
        // Even a perfectly matched independence proposal cannot contribute
        // more minorization than the probability of choosing its branch.
        let imh_minorization = imh_minorization
            .filter(|&b| lag > 0 && b > 0.0 && b <= CoupledConfig::default_rwm_prob(lag));
        let bound = imh_minorization
            .filter(|_| pairs_complete && max_iters > 0)
            .and_then(|b| {
                first_crossing(max_iters, 0.05_f64.next_down(), |t| {
                    minorization_tv_upper(b, t)
                })
            });
        Self {
            certified: bound.is_some(),
            lag,
            n_pairs,
            n_censored,
            meeting_times,
            tv_upper: bound.map_or(1.0, |(_, upper)| upper),
            burn_in: bound.map(|(t, _)| t),
            abstain: require && bound.is_none(),
            pairs_complete,
            empirical_burn_in: empirical.map(|(t, _)| t),
            empirical_mean_count: empirical.map(|(_, mean)| mean),
            imh_minorization,
            max_iters,
        }
    }
}

/// Run `L`-lag pairs from `pi0` and report empirical meeting counts. Pass `require = false`
/// for diagnostics alone. Invalid initial draws, censoring, invalid dimensions or metric,
/// and an empty batch all withhold the empirical crossing and certificate.
///
/// The only certificate comes from a caller-proved
/// [`DominationCertificate`](crate::tce::proposal::DominationCertificate) **for this target**.
/// With `pi / pi0 <= M = C / (1 - lambda)`, independence MH accepts a proposal
/// `z` with probability at least `pi(z) / (M pi0(z))`. The frozen marginal kernel `K`
/// therefore dominates `beta * pi`, where `beta = rwm_prob * imh_share / M`. Invariance
/// gives `TV(mu K^t, pi) <= (1 - beta)^t` from any valid initial law `mu`. The horizon
/// depends only on this bound and the cap. Observed meeting times cannot tighten it.
///
/// This concerns a fresh chain at a fixed horizon under the ideal invariant kernel,
/// assuming correct target evaluations and proposal sampling. It does not cover the
/// stopped pairs or any draws from [`run_cascade`]. Without a certificate, `require`
/// controls abstention and `tv_upper` remains the trivial bound `1`.
pub fn certify_uncensored_coupled_burnin(
    target: &dyn Target,
    pi0: &dyn Proposal,
    eps: f64,
    n_steps: usize,
    inv_mass_diag: Vec<f64>,
    lag: usize,
    n_pairs: usize,
    max_iters: usize,
    seed: u64,
    require: bool,
) -> CoupledBurnInCertification {
    let lag = lag.max(1);
    let dim = target.dim();
    if dim == 0
        || pi0.dim() != dim
        || inv_mass_diag.len() != dim
        || !inv_mass_diag.iter().all(|&m| m.is_finite() && m > 0.0)
        || !(eps.is_finite() && eps > 0.0)
        || n_pairs == 0
        || max_iters <= lag
    {
        return CoupledBurnInCertification::from_meetings(
            lag,
            n_pairs,
            n_pairs,
            Vec::new(),
            max_iters,
            None,
            require,
        );
    }
    let mut cfg = CoupledConfig::from_kernel(
        eps,
        n_steps.max(1),
        Metric::Diag(inv_mass_diag),
        lag,
        1,
        n_pairs,
        seed,
    );
    cfg.max_iters = max_iters;
    let (meeting_times, imh_minorization) = coupled_meeting_times(target, pi0, cfg);
    CoupledBurnInCertification::from_meetings(
        lag,
        n_pairs,
        n_pairs - meeting_times.len(),
        meeting_times,
        max_iters,
        imh_minorization,
        require,
    )
}

// ------------------------------------------------------------------------------------------
// Sampling phase.
// ------------------------------------------------------------------------------------------

#[derive(Default)]
struct ChainRun {
    draws: Vec<Vec<f64>>,
    n_divergent: u64,
    n_max_treedepth: u64,
    n_walnuts_reversibility_rejects: u64,
    swap_accept: Vec<f64>,
    jump_accept: f64,
    within_move: f64,
    charts: Vec<usize>,
}

/// State-independent uniform thinning stride selected purely from warmup cost and budgets.
fn thin_for(
    allowance: u64,
    n: usize,
    cost: f64,
    time_left: f64,
    secs_per_eval: f64,
    eval_headroom: f64,
) -> usize {
    let by_evals = eval_headroom * allowance as f64 / (n as f64 * cost.max(1.0));
    let by_time = if secs_per_eval > 0.0 && time_left.is_finite() {
        (eval_headroom * 0.9) * time_left / (secs_per_eval * n as f64 * cost.max(1.0))
    } else {
        f64::INFINITY
    };
    (by_evals.min(by_time).floor() as usize).clamp(1, 16)
}

fn sample_plan(
    ctx: &Ctx<'_>,
    plan: &CascadePlan,
    secs_per_eval: f64,
    diag: &mut CascadeDiagnostics,
) -> Vec<ChainRun> {
    let c = ctx.chains();
    let n = ctx.cfg.draws_per_chain.max(1);
    let start = ctx.budget.used();
    let allowance = ctx.budget.cap().saturating_sub(start) / c as u64;
    let time_left = ctx.deadline.map_or(f64::INFINITY, |d| d.remaining());
    // Sequential chains share the clock.
    let seq_factor = if ctx.cfg.parallel_chains {
        1.0
    } else {
        c as f64
    };
    let time_per_chain = time_left / seq_factor;
    let geo = &plan.geometry;
    match &plan.kernel {
        PlanKernel::Row { config, model } => {
            let cost = (config.window_len - 1) as f64;
            let thin = if ctx.uncapped() {
                1
            } else {
                thin_for(allowance, n, cost, time_per_chain, secs_per_eval, 0.90)
            };
            diag.thin = thin;
            ctx.map_chains(|k| {
                let guard =
                    BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, allowance, ctx.deadline);
                let lt = latent_target(&guard, geo);
                let mut draws = Vec::with_capacity(n);
                if let (Ok(sampler), Some(mut st)) = (
                    RowMhmcSampler::new(
                        &lt,
                        config.clone(),
                        RowIntegrator::SplitHarmonic(model.clone()),
                    ),
                    RowState::new(&lt, plan.inits[k].clone()),
                ) {
                    let mut t = 0u64;
                    'outer: while draws.len() < n {
                        for _ in 0..thin {
                            let mut rng = sampling::stream(
                                ctx.cfg.seed,
                                PhaseDomain::Production,
                                k as u64,
                                StreamTag::Kernel,
                                t,
                            );
                            t += 1;
                            sampler.transition(&mut st, &mut rng);
                            if guard.exhausted() {
                                break 'outer;
                            }
                        }
                        draws.push(geo.to_theta(&st.q));
                    }
                }
                ChainRun {
                    draws,
                    ..ChainRun::default()
                }
            })
        }
        PlanKernel::Nuts {
            metric,
            step_sizes,
            config,
            cost_per_draw,
        } => {
            // Variable-cost trajectories: choose a state-independent uniform stride with
            // evaluation headroom and retain the fixed prefix `(X_s, X_{2s}, ..., X_{ns})` so
            // stopping times never introduce post-hoc selection bias.
            let thin = if ctx.uncapped() {
                1
            } else {
                thin_for(
                    allowance,
                    n,
                    *cost_per_draw,
                    time_per_chain,
                    secs_per_eval,
                    0.55,
                )
            };
            diag.thin = thin;
            // Run the same fixed chunks in lockstep. Unused calls return
            // to the common budget at each barrier. A slow chain can use
            // them without racing its siblings or changing their kernels,
            // RNG streams, or retention indices.
            let mut last = plan.inits.clone();
            let mut runs: Vec<_> = (0..c)
                .map(|_| ChainRun {
                    draws: Vec::with_capacity(n),
                    ..ChainRun::default()
                })
                .collect();
            let transitions = n.saturating_mul(thin);
            for (chunk, start) in (0..transitions).step_by(64).enumerate() {
                let want = (transitions - start).min(64);
                let share = ctx.budget.remaining() / c as u64;
                if share == 0 {
                    break;
                }
                let segments = ctx.map_chains(|k| {
                    let guard =
                        BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, share, ctx.deadline);
                    let lt = latent_target(&guard, geo);
                    run_nuts_segment_until(
                        &mut TargetEvaluator::new(&lt),
                        &last[k],
                        metric.clone(),
                        step_sizes[k],
                        0,
                        want,
                        config,
                        mix(ctx.cfg.seed, 30 + chunk as u64, k as u64),
                        k as u32,
                        || guard.exhausted(),
                    )
                });
                if segments.iter().any(Result::is_err) {
                    break;
                }
                let mut complete = true;
                for (k, segment) in segments.into_iter().enumerate() {
                    let Ok(seg) = segment else {
                        unreachable!("checked above");
                    };
                    complete &= seg.steps() == want;
                    last[k] = seg.final_theta;
                    let run = &mut runs[k];
                    run.n_divergent += seg.chain.n_divergent;
                    run.n_max_treedepth = run
                        .n_max_treedepth
                        .saturating_add(seg.chain.n_max_treedepth);
                    run.n_walnuts_reversibility_rejects +=
                        seg.chain.n_walnuts_reversibility_rejects;
                    for (i, q) in seg.chain.draws.chunks_exact(ctx.d()).enumerate() {
                        if (start + i + 1) % thin == 0 {
                            run.draws.push(geo.to_theta(q));
                        }
                    }
                }
                // Never restart an interrupted trajectory with fresh randomness.
                if !complete {
                    break;
                }
            }
            runs
        }
        PlanKernel::Bridge {
            charts,
            weights,
            imh_proposal,
            config,
            states,
            cost_per_round,
        } => {
            let thin = if ctx.uncapped() {
                // On polynomial tails retain after a full even/odd swap
                // cycle, so every retained state has had a cold exchange.
                if diag.heavy_tailed { 2 } else { 1 }
            } else {
                thin_for(
                    allowance,
                    n,
                    *cost_per_round,
                    time_per_chain,
                    secs_per_eval,
                    0.90,
                )
            };
            diag.thin = thin;
            ctx.map_chains(|k| {
                let guard =
                    BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, allowance, ctx.deadline);
                let bridge = MultiChartResidualBridge::new(&guard, charts.clone(), weights)
                    .expect("validated charts")
                    .with_imh(imh_proposal.clone());
                let mut st = states[k].clone();
                let mut draws = Vec::with_capacity(n);
                let mut kept_charts = Vec::with_capacity(n);
                let n_edges = config.betas.len() - 1;
                let mut swap_acc_sum = vec![0.0; n_edges];
                let mut swap_try_sum = vec![0_usize; n_edges];
                let mut jump_sum = 0.0;
                let mut within_sum = 0.0;
                let mut total_rounds = 0usize;
                let mut chunk_idx = 0u64;
                let mut seen = 0usize;
                let mut parity = 0usize;
                while draws.len() < n && !guard.exhausted() {
                    let rem_rounds = (n - draws.len()) * thin - (seen % thin);
                    let rounds = rem_rounds.min(16.max(2 * thin)).max(1);
                    let chunk_parity = parity;
                    let Ok(run) = bridge.run_deo_until(
                        &st,
                        config,
                        rounds,
                        chunk_parity,
                        mix(ctx.cfg.seed, 40 + chunk_idx, k as u64),
                        || guard.exhausted(),
                    ) else {
                        break;
                    };
                    chunk_idx += 1;
                    let completed = run.draws.len();
                    if completed == 0 {
                        break;
                    }
                    parity = (chunk_parity + completed) % 2;
                    for (x, ch) in run.draws.into_iter().zip(run.charts) {
                        seen += 1;
                        if seen % thin == 0 && draws.len() < n {
                            draws.push(x);
                            kept_charts.push(ch);
                        }
                    }
                    for e in 0..n_edges {
                        let tries = deo_edge_tries(completed, chunk_parity, e);
                        swap_acc_sum[e] += tries as f64 * run.swap_accept[e];
                        swap_try_sum[e] += tries;
                    }
                    let w = completed as f64;
                    jump_sum += w * run.jump_accept;
                    within_sum += w * run.within_move;
                    total_rounds += completed;
                    st = run.states;
                }
                let nr = total_rounds.max(1) as f64;
                ChainRun {
                    draws,
                    swap_accept: swap_acc_sum
                        .iter()
                        .zip(&swap_try_sum)
                        .map(|(&a, &t)| if t > 0 { a / t as f64 } else { 0.0 })
                        .collect(),
                    jump_accept: jump_sum / nr,
                    within_move: within_sum / nr,
                    charts: kept_charts,
                    ..ChainRun::default()
                }
            })
        }
    }
}

// ------------------------------------------------------------------------------------------
// Entry points.
// ------------------------------------------------------------------------------------------

/// Fit a [`CascadePlan`] on at most `cfg.warmup_frac` of the budgets, charging `budget`.
pub fn fit_cascade_plan(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
    budget: &EvalBudget,
    clock: &Stopwatch,
) -> CascadePlan {
    fit_cascade_plan_with_seeded_basins(target, cfg, budget, clock, &[])
}

/// Fit a [`CascadePlan`] reusing Cascade [`DiscoveredBasin`]s directly in
/// `MultiChartResidualBridge` (bypassing redundant `find_basins()` Pathfinder calls).
pub fn fit_cascade_plan_with_seeded_basins(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
    budget: &EvalBudget,
    clock: &Stopwatch,
    seeded_basins: &[DiscoveredBasin],
) -> CascadePlan {
    let frac = cfg.warmup_frac.clamp(0.05, 0.5);
    let warm_stop = if cfg.max_evals == 0 {
        budget.used().saturating_add(UNCAPPED_EVAL_CEILING / 2)
    } else {
        budget.used() + (frac * budget.cap() as f64).floor() as u64
    };
    let mut ctx = Ctx {
        target,
        cfg,
        budget,
        warm_stop,
        warm_deadline: clock.deadline(cfg.max_seconds.map(|s| s * frac)),
        deadline: clock.deadline(cfg.max_seconds),
        clock,
    };
    let mut diag = CascadeDiagnostics {
        dim: target.dim(),
        max_evals: if cfg.max_evals == 0 { 0 } else { budget.cap() },
        requested_draws_per_chain: cfg.draws_per_chain,
        ..CascadeDiagnostics::default()
    };
    let mut plan = fit_with_seeded(&mut ctx, &mut diag, seeded_basins);
    if plan.diagnostics.kernel.is_none() {
        plan.diagnostics.kernel = Some(match plan.kernel {
            PlanKernel::Nuts { .. } => CascadeKernel::WalnutsNuts,
            PlanKernel::Row { .. } => CascadeKernel::RowMhmc,
            PlanKernel::Bridge { .. } => CascadeKernel::MultiChartBridge,
        });
    }
    plan
}

/// Run the composed engine. Requiring a production burn-in certificate currently causes
/// pre-fit abstention. Otherwise warmup ([`fit_cascade_plan`]) is followed by
/// `C` chains of up to `N` draws each, all in `theta` coordinates and never past
/// `cfg.max_evals` evaluations.
pub fn run_cascade(target: &dyn Target, cfg: &CascadeRunConfig) -> CascadeRunOutput {
    run_cascade_with_plan(target, cfg).0
}

/// Run the composed engine seeded with Cascade [`DiscoveredBasin`]s directly in
/// `MultiChartResidualBridge` (eliminating redundant `find_basins()` calls).
pub fn run_cascade_with_seeded_basins(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
    seeded_basins: &[DiscoveredBasin],
) -> CascadeRunOutput {
    run_cascade_with_seeded_basins_and_plan(target, cfg, seeded_basins).0
}

/// Run once and retain the frozen plan for inspection. Only pre-fit abstentions
/// lack a plan.
pub fn run_cascade_with_plan(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
) -> (CascadeRunOutput, Option<CascadePlan>) {
    run_cascade_with_seeded_basins_and_plan(target, cfg, &[])
}

/// As [`run_cascade_with_plan`], seeded with Cascade [`DiscoveredBasin`]s.
pub fn run_cascade_with_seeded_basins_and_plan(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
    seeded_basins: &[DiscoveredBasin],
) -> (CascadeRunOutput, Option<CascadePlan>) {
    let clock = Stopwatch::start();
    let d = target.dim();
    let uncapped = cfg.max_evals == 0;
    let budget = EvalBudget::new(if uncapped {
        UNCAPPED_EVAL_CEILING
    } else {
        cfg.max_evals as u64
    });
    let base_diag = CascadeDiagnostics {
        dim: d,
        max_evals: if uncapped { 0 } else { budget.cap() },
        requested_draws_per_chain: cfg.draws_per_chain,
        ..CascadeDiagnostics::default()
    };
    if d == 0 || cfg.n_chains == 0 || cfg.draws_per_chain == 0 {
        return (
            CascadeRunOutput::abstain("empty problem (dim, chains or draws is zero)", base_diag),
            None,
        );
    }
    if cfg.require_coupled_burnin {
        // ROW and NUTS use plan.inits. The bridge starts from warmed replica states.
        // None runs a prefix of the kernel covered by the standalone diagnostic.
        return (
            CascadeRunOutput::abstain(
                "coupled burn-in not certified for production: Cascade uses different initial states and transitions from the coupled diagnostic",
                base_diag,
            ),
            None,
        );
    }
    // Two draws per chain need at least a handful of evaluations each.
    if !uncapped && cfg.max_evals < 4 * cfg.n_chains + 8 {
        return (
            CascadeRunOutput::abstain(
                format!(
                    "budget of {} evaluations cannot produce 2 draws on {} chains",
                    cfg.max_evals, cfg.n_chains
                ),
                base_diag,
            ),
            None,
        );
    }
    let plan = fit_cascade_plan_with_seeded_basins(target, cfg, &budget, &clock, seeded_basins);
    let output = run_fitted(target, cfg, &budget, &clock, &plan);
    (output, Some(plan))
}

fn run_fitted(
    target: &dyn Target,
    cfg: &CascadeRunConfig,
    budget: &EvalBudget,
    clock: &Stopwatch,
    plan: &CascadePlan,
) -> CascadeRunOutput {
    let mut diag = plan.diagnostics.clone();
    diag.warmup_evals = budget.used();
    diag.warmup_seconds = clock.elapsed();
    let secs_per_eval = if diag.kernel_warmup_evals >= 16 {
        diag.kernel_warmup_seconds / diag.kernel_warmup_evals as f64
    } else if diag.warmup_evals > 0 {
        diag.warmup_seconds / diag.warmup_evals as f64
    } else {
        0.0
    };

    let ctx = Ctx {
        target,
        cfg,
        budget,
        warm_stop: budget.used(),
        warm_deadline: None,
        deadline: clock.deadline(cfg.max_seconds),
        clock,
    };

    let sampling_start = budget.used();
    let runs = sample_plan(&ctx, plan, secs_per_eval, &mut diag);
    diag.sampling_evals = budget.used() - sampling_start;
    diag.total_evals = budget.used();
    diag.total_seconds = clock.elapsed();
    diag.n_divergent = runs.iter().map(|r| r.n_divergent).sum();
    diag.n_max_treedepth = runs
        .iter()
        .map(|r| r.n_max_treedepth)
        .fold(0_u64, u64::saturating_add);
    diag.n_walnuts_reversibility_rejects =
        runs.iter().map(|r| r.n_walnuts_reversibility_rejects).sum();
    if let PlanKernel::Bridge { charts, .. } = &plan.kernel {
        let m = runs.first().map_or(0, |r| r.swap_accept.len());
        diag.bridge_swap_accept = (0..m)
            .map(|i| runs.iter().map(|r| r.swap_accept[i]).sum::<f64>() / runs.len() as f64)
            .collect();
        diag.bridge_jump_accept =
            runs.iter().map(|r| r.jump_accept).sum::<f64>() / runs.len() as f64;
        diag.bridge_within_move =
            runs.iter().map(|r| r.within_move).sum::<f64>() / runs.len() as f64;
        let mut occ = vec![0.0; charts.len()];
        let total: usize = runs.iter().map(|r| r.charts.len()).sum();
        for r in &runs {
            for &ch in &r.charts {
                occ[ch] += 1.0 / total.max(1) as f64;
            }
        }
        diag.bridge_cold_chart_occupancy = occ;
    }
    let n_out = runs.iter().map(|r| r.draws.len()).min().unwrap_or(0);
    if n_out < 2 {
        return CascadeRunOutput::abstain(
            format!("budget exhausted after {n_out} draws per chain (< 2)"),
            diag,
        );
    }
    let chains: Vec<Vec<Vec<f64>>> = runs
        .into_iter()
        .map(|r| r.draws.into_iter().take(n_out).collect())
        .collect();
    if chains.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return CascadeRunOutput::abstain("non-finite pushed-forward draw", diag);
    }
    diag.n_chains = chains.len();
    diag.draws_per_chain = n_out;
    CascadeRunOutput {
        chains,
        log_weights: None,
        abstained: false,
        abstain_reason: None,
        diagnostics: diag,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::target::FnTarget;

    #[test]
    fn skipped_anchors_free_production_budget_without_extending_tuning() {
        // At zero, the gradient points along the all-positive diagonal.
        // The first anchor has unchanged curvature. The opposite one gives
        // a rank-two commutator per pair against the central Hessian.
        fn log_density(x: &[f64], g: &mut [f64]) -> f64 {
            let mut lp = 0.0;
            for (p, grad) in x.as_chunks::<2>().0.iter().zip(g.as_chunks_mut::<2>().0) {
                let (a, b) = (p[0], p[1]);
                let s = (a + b).min(0.0);
                lp += a + b - 0.5 * a * a - b * b - 0.25 * s.powi(4);
                grad[0] = 1.0 - a - s.powi(3);
                grad[1] = 1.0 - 2.0 * b - s.powi(3);
            }
            lp
        }

        const D: usize = 20;
        let target = FnTarget::new(D, |x| log_density(x, &mut [0.0; D]), log_density);
        let cfg = CascadeRunConfig::default();
        let budget = EvalBudget::new(cfg.max_evals as u64);
        let mut ctx = Ctx {
            target: &target,
            cfg: &cfg,
            budget: &budget,
            warm_stop: 25_000,
            warm_deadline: None,
            deadline: None,
            clock: &Stopwatch::start(),
        };
        let mut diag = CascadeDiagnostics::default();
        let (map, constant) = discover(&mut ctx, &[0.0; D], &[1.0; D], true, None, &mut diag);
        assert!(map.is_identity());
        assert_eq!(constant, Some(false));
        assert_eq!(budget.used(), 33 + 3 * 4 * D as u64);
        assert_eq!(ctx.warm_left(), 25_000 - min_stage1_discovery_evals(D));
    }

    #[test]
    fn interrupted_pilots_match_the_last_complete_prefix() {
        let target = FnTarget::new(
            2,
            |q: &[f64]| -0.5 * (4.0 * q[0].powi(2) + 0.25 * q[1].powi(2)),
            |q: &[f64], g: &mut [f64]| {
                g[0] = -4.0 * q[0];
                g[1] = -0.25 * q[1];
                0.5 * simd::dot(q, g)
            },
        );
        let initial = [1.5, -2.0];
        let run = |start: &[f64], metric: &LowRankDiagMetric, stage, cap, retune, draws| {
            let budget = EvalBudget::new(cap);
            let guard = BudgetedTarget::new(&target, &budget, cap, cap, None);
            let segment = run_nuts_segment_until(
                &mut TargetEvaluator::new(&guard),
                start,
                metric.clone(),
                0.2,
                retune,
                draws,
                &walnuts_config(),
                mix(101, stage, 0),
                0,
                || guard.exhausted(),
            )
            .unwrap();
            assert!(guard.used() <= cap);
            segment
        };

        for cap in [95, 173, 229, 347, 513] {
            let mut metric = LowRankDiagMetric::diagonal(&[1.0; 2]);
            let mut start = initial.to_vec();
            for stage in [10, 11] {
                let seg = run(&start, &metric, stage, cap, 128, 16);
                assert_eq!(seg.chain.draws.len(), 0);
                assert!(seg.completed_retune_steps >= 2 && seg.completed_retune_steps < 128);
                let prefix = run(
                    &start,
                    &metric,
                    stage,
                    u64::MAX,
                    seg.completed_retune_steps,
                    0,
                );
                assert_eq!(seg.final_theta, prefix.final_theta);
                assert_eq!(seg.final_grad, prefix.final_grad);
                assert_eq!(seg.warmup_variances().count(), 2);
                assert!(seg.warmup_variances().eq(prefix.warmup_variances()));
                assert_eq!(seg.final_lp, prefix.final_lp);
                assert_eq!(seg.chain.final_step_size, prefix.chain.final_step_size);
                assert_ne!(seg.final_theta, initial);
                let learned = NutsSegment::pooled_metric(2, [&seg]);
                assert_eq!(learned, NutsSegment::pooled_metric(2, [&prefix]));
                assert_ne!(learned.inv_mass_diag(), &[1.0, 1.0]);
                let pilot = Pilot {
                    segment: Some(seg),
                    evals: cap,
                };
                start = pilot.position(&start).to_vec();
                assert_eq!(start, prefix.final_theta);
                metric = learned;
            }
            let prod = run(&start, &metric, 30, cap, 0, 1000);
            assert_eq!(
                prod.final_theta,
                prod.chain.draws.last_chunk::<2>().unwrap()
            );
            let mut g = [0.0; 2];
            assert_eq!(
                target.log_density_grad(&prod.final_theta, &mut g),
                prod.final_lp
            );
            assert_eq!(g.as_slice(), prod.final_grad);
        }
    }

    #[test]
    fn oblique_pilot_retains_low_rank_and_rescues_only_isolated_small_steps() {
        let d = 72;
        // A wide direction oblique to every coordinate in the diagonal chart.
        let lp = move |q: &[f64]| {
            let proj = q.iter().sum::<f64>();
            -0.5 * (simd::dot(q, q) - (63.0 / 64.0) * proj * proj / d as f64)
        };
        let target = FnTarget::new(d, lp, move |q: &[f64], g: &mut [f64]| {
            let center = (63.0 / 64.0) * q.iter().sum::<f64>() / d as f64;
            for (gi, qi) in g.iter_mut().zip(q) {
                *gi = center - qi;
            }
            lp(q)
        });
        let mut pilots: Vec<_> = (0..4)
            .map(|k| {
                let segment = run_nuts_segment_until(
                    &mut TargetEvaluator::new(&target),
                    &vec![0.0; d],
                    LowRankDiagMetric::diagonal(&vec![1.0; d]),
                    0.3,
                    100,
                    40,
                    &walnuts_config(),
                    1234,
                    k,
                    || false,
                )
                .unwrap();
                Pilot {
                    segment: Some(segment),
                    evals: 0,
                }
            })
            .collect();
        let short = NutsSegment::pooled_metric(d, pilots[0].segment.iter());
        assert_eq!(short.rank(), 0);
        let metric =
            NutsSegment::pooled_metric(d, pilots.iter().filter_map(|p| p.segment.as_ref()));
        assert!((1..=12).contains(&metric.rank()));
        assert!(
            metric
                .basis()
                .iter()
                .any(|u| u.iter().sum::<f64>().abs() > 0.8 * (d as f64).sqrt())
        );
        let mut steps = [0.2, 0.001, 0.2, 0.2];
        rescue_steps(&mut steps, &pilots);
        assert!(steps[1] > 0.1);
        let sibling = pilots[2].segment.as_mut().unwrap();
        sibling.last_divergence = sibling.steps();
        steps[1] = 0.001;
        rescue_steps(&mut steps, &pilots);
        assert_eq!(steps[1], 0.001);
    }

    #[test]
    fn off_axis_search_finds_multiple_wells_and_respects_the_guard() {
        use crate::tce::pathfinder::pathfinder;
        // A translated mixture with non-collinear centers. Start with only
        // the first mode, so random Pathfinder launches cannot mask a miss.
        let centers = [[2., -3., 1.], [8., 2., 4.], [-3., -2., 9.]];
        let scores = |x: &[f64]| {
            centers.map(|c| -0.5 * x.iter().zip(c).map(|(a, b)| (a - b).powi(2)).sum::<f64>())
        };
        let target = FnTarget::new(
            3,
            |x| numenomics_core::special::log_sum_exp(&scores(x)),
            |x, g| {
                let lps = scores(x);
                let lp = numenomics_core::special::log_sum_exp(&lps);
                for j in 0..3 {
                    g[j] = centers
                        .iter()
                        .zip(lps)
                        .map(|(c, l)| (l - lp).exp() * (c[j] - x[j]))
                        .sum();
                }
                lp
            },
        );
        let cfg = PathfinderConfig::new(3000, 42, 0.05);
        let basin = pathfinder(&target, Some(&centers[0]), &cfg).unwrap();
        for cap in [540, 3000] {
            let mut reference =
                MultipathReference::from_basins(vec![basin.clone()], cfg.clone(), 0.1).unwrap();
            let budget = EvalBudget::new(cap);
            let guard = BudgetedTarget::new(&target, &budget, cap, cap, None);
            probe_off_axis_wells(&guard, &mut reference, cap);
            assert!(budget.used() <= cap);
            if cap == 3000 {
                for center in centers {
                    assert!(
                        reference.basins.iter().any(|b| {
                            b.mode.iter().zip(center).all(|(a, b)| (a - b).abs() < 1e-3)
                        })
                    );
                }
            }
        }
    }

    #[test]
    fn unfinished_high_density_endpoint_can_displace_a_certified_peak() {
        use crate::tce::pathfinder::pathfinder;
        let scores = |x: &[f64]| {
            [
                -0.5 * (x[0] + 5.0).powi(2),
                3.0 - 0.5 * (x[0] - 5.0).powi(2),
            ]
        };
        let target = FnTarget::new(
            1,
            |x| numenomics_core::special::log_sum_exp(&scores(x)),
            |x, g| {
                let lps = scores(x);
                let lp = numenomics_core::special::log_sum_exp(&lps);
                g[0] = 5.0 * ((lps[1] - lp).exp() - (lps[0] - lp).exp()) - x[0];
                lp
            },
        );
        let cfg = PathfinderConfig::new(2000, 91, 0.05);
        let peak = pathfinder(&target, Some(&[-5.0]), &cfg).unwrap();
        let mut unfinished = peak.clone();
        unfinished.mode = vec![3.0];
        unfinished.q = GaussianProposal::isotropic(vec![0.0], 5.0);
        unfinished.elbo -= 50.0;
        unfinished.laplace = None;
        let mut reference =
            MultipathReference::from_basins(vec![peak, unfinished], cfg, 0.1).unwrap();
        let budget = EvalBudget::new(2000);
        let guard = BudgetedTarget::new(&target, &budget, 2000, 2000, None);
        refine_contenders(&guard, &mut reference, 2000);
        assert!((reference.basins[0].mode[0] - 5.0).abs() < 1e-4);
        // A restart identifying the same peak should update its mass and
        // re-sort the bank without claiming another component.
        reference.basins[0].elbo -= 100.0;
        reference.basins.swap(0, 1);
        reference.hits.swap(0, 1);
        assert!(!reference.restart_directed(&guard, &[5.0]));
        assert!(reference.basins[0].elbo > reference.basins[1].elbo);
        assert_eq!(reference.hits[0], 2);
    }

    #[test]
    fn single_well_probe_finds_a_distant_mode_after_random_launch_cap() {
        use crate::tce::pathfinder::{discovery_launch_cap, pathfinder};
        let center = [3.0, -4.0];
        let lp = |x: &[f64]| {
            let z = simd::dot(x, &center).abs();
            -0.5 * (simd::dot(x, x) + 25.0) + z + (-2.0 * z).exp().ln_1p()
        };
        let target = FnTarget::new(2, lp, |x: &[f64], g: &mut [f64]| {
            let tangent = simd::dot(x, &center).tanh();
            for j in 0..2 {
                g[j] = center[j] * tangent - x[j];
            }
            lp(x)
        });
        let cfg = PathfinderConfig::new(1000, 7, 0.05);
        let basin = pathfinder(&target, Some(&center), &cfg).unwrap();
        let mut reference = MultipathReference::from_basins(vec![basin], cfg, 0.1).unwrap();
        reference.launches = discovery_launch_cap(reference.config.alpha);
        let budget = EvalBudget::new(1000);
        let guard = BudgetedTarget::new(&target, &budget, 1000, 1000, None);
        probe_distant_well(&guard, &mut reference, 1000);
        assert_eq!(reference.basins.len(), 2);
        let means = reference.dispersed_starts(2);
        assert!(simd::dot(means[0], means[1]) < -20.0);
    }

    #[test]
    fn fixed_batches_share_unused_calls_without_changing_production_draws() {
        let target = FnTarget::new(
            1,
            |q: &[f64]| -0.5 * q[0] * q[0],
            |q: &[f64], g: &mut [f64]| {
                g[0] = -q[0];
                -0.5 * q[0] * q[0]
            },
        );
        let plan = CascadePlan {
            geometry: LatentGeometry::dense(
                None,
                MultiDriverCgtt::identity(1),
                vec![0.0],
                vec![1.0],
            ),
            kernel: PlanKernel::Nuts {
                metric: LowRankDiagMetric::diagonal(&[1.0]),
                step_sizes: vec![0.001, 0.8],
                config: NutsConfig {
                    max_tree_depth: 5,
                    ..NutsConfig::default()
                },
                cost_per_draw: 31.0,
            },
            inits: vec![vec![0.0]; 2],
            diagnostics: CascadeDiagnostics::default(),
        };
        let sample = |cap, parallel_chains| {
            let cfg = CascadeRunConfig {
                n_chains: 2,
                draws_per_chain: 128,
                parallel_chains,
                ..CascadeRunConfig::default()
            };
            let budget = EvalBudget::new(cap);
            let out = run_fitted(&target, &cfg, &budget, &Stopwatch::start(), &plan);
            assert_eq!(out.diagnostics.thin, 1);
            assert_eq!(out.draws_per_chain(), 128);
            assert!(budget.used() <= cap);
            out.chains
        };
        // At depth five the first chain needs nearly 4,000 calls. Half
        // the tight budget would truncate it despite the cheap sibling.
        let reference = sample(10_000, false);
        assert_eq!(sample(6_800, false), reference);
        assert_eq!(sample(6_800, true), reference);
    }

    #[test]
    fn tight_budget_keeps_stride_one_and_short_trees() {
        let (depth, cost) = production_schedule(45.0, 60.0);
        assert_eq!(depth, 5);
        assert_eq!(thin_for(60_000, 1000, cost, f64::INFINITY, 0.0, 0.55), 1);
        assert_eq!(production_schedule(20.0, 1000.0).0, 8);
    }

    #[test]
    fn uncapped_zero_max_evals_uses_stride_one_and_full_draws() {
        let target = FnTarget::new(
            20,
            |q: &[f64]| {
                -0.5 * q
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| {
                        let s = 1.0 + 0.25 * i as f64;
                        (x / s).powi(2)
                    })
                    .sum::<f64>()
            },
            |q: &[f64], g: &mut [f64]| {
                let mut lp = 0.0;
                for (i, (&x, gi)) in q.iter().zip(g.iter_mut()).enumerate() {
                    let s2 = (1.0 + 0.25 * i as f64).powi(2);
                    *gi = -x / s2;
                    lp -= 0.5 * x * x / s2;
                }
                lp
            },
        );
        let cfg = CascadeRunConfig {
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 64,
            parallel_chains: false,
            force_kernel: Some(CascadeKernel::WalnutsNuts),
            ..CascadeRunConfig::default()
        };
        let (out, plan) = run_cascade_with_plan(&target, &cfg);
        let PlanKernel::Nuts { config, .. } = plan.unwrap().kernel else {
            panic!("expected NUTS");
        };
        assert_eq!(config.max_tree_depth, 10);
        assert!(!config.enable_walnuts_microstep);
        assert!(!out.abstained);
        assert_eq!(out.n_chains(), 4);
        assert_eq!(out.draws_per_chain(), 64);
        assert_eq!(out.diagnostics.thin, 1);
        assert_eq!(out.diagnostics.max_evals, 0);
        assert!(out.diagnostics.total_evals > out.diagnostics.warmup_evals);
    }

    #[test]
    fn adaptive_bridge_starts_at_m2_on_easy_bimodal_under_60k_evals() {
        let target = FnTarget::new(
            4,
            |x: &[f64]| {
                let a = -0.5 * ((x[0] + 4.0).powi(2) + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
                let b = -0.5 * ((x[0] - 4.0).powi(2) + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
                numenomics_core::special::log_sum_exp(&[a, b])
            },
            |x: &[f64], g: &mut [f64]| {
                let a = -0.5 * ((x[0] + 4.0).powi(2) + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
                let b = -0.5 * ((x[0] - 4.0).powi(2) + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
                let m = numenomics_core::special::log_sum_exp(&[a, b]);
                let (pa, pb) = ((a - m).exp(), (b - m).exp());
                g[0] = -pa * (x[0] + 4.0) - pb * (x[0] - 4.0);
                g[1] = -x[1];
                g[2] = -x[2];
                g[3] = -x[3];
                m
            },
        );
        let mut eye = vec![0.0; 16];
        for i in 0..4 {
            eye[i * 4 + i] = 1.0;
        }
        let seeded = vec![
            DiscoveredBasin {
                mode: vec![-4.0, 0.0, 0.0, 0.0],
                diag_scale: vec![1.0; 4],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 0.5,
                hit_count: 8,
                converged: true,
                local_chol: Some(eye.clone()),
            },
            DiscoveredBasin {
                mode: vec![4.0, 0.0, 0.0, 0.0],
                diag_scale: vec![1.0; 4],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 0.5,
                hit_count: 8,
                converged: true,
                local_chol: Some(eye),
            },
        ];
        let cfg = CascadeRunConfig {
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 500,
            parallel_chains: false,
            seed: 19,
            force_kernel: Some(CascadeKernel::MultiChartBridge),
            ..CascadeRunConfig::default()
        };
        let (out, plan) = run_cascade_with_seeded_basins_and_plan(&target, &cfg, &seeded);
        assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
        let plan = plan.expect("plan");
        assert_eq!(
            out.diagnostics.kernel,
            Some(CascadeKernel::MultiChartBridge)
        );
        assert!(
            out.diagnostics.bridge_betas.len() <= 3,
            "easy bimodal should keep M <= 3, got betas={:?}",
            out.diagnostics.bridge_betas
        );
        assert!(
            out.diagnostics.total_evals < 60_000,
            "expected < 60k total evals, got {}",
            out.diagnostics.total_evals
        );
        // Check split R-hat <= 1.01 on x[0].
        let chain_x0: Vec<Vec<f64>> = out
            .chains
            .iter()
            .map(|c| c.iter().map(|d| d[0]).collect())
            .collect();
        let refs: Vec<&[f64]> = chain_x0.iter().map(Vec::as_slice).collect();
        let rhat = numenomics_diag::rhat::rank_split_rhat(&refs).value;
        assert!(
            rhat <= 1.01,
            "expected R-hat <= 1.01 on easy bimodal, got {rhat} (betas={:?})",
            out.diagnostics.bridge_betas
        );
        assert!(matches!(plan.kernel, PlanKernel::Bridge { .. }));
    }

    #[test]
    fn seeded_heavy_tailed_three_mode_mixture_balances_modes_with_t_imh() {
        let d = 10_usize;
        let nu = 3.0_f64;
        let target = FnTarget::new(
            d,
            move |x: &[f64]| {
                let centers = [-8.0_f64, 0.0, 8.0];
                let mut lps = [0.0_f64; 3];
                for (k, &c) in centers.iter().enumerate() {
                    let mut r2 = (x[0] - c).powi(2);
                    for j in 1..d {
                        r2 += x[j] * x[j];
                    }
                    lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
                }
                numenomics_core::special::log_sum_exp(&lps)
            },
            move |x: &[f64], g: &mut [f64]| {
                let centers = [-8.0_f64, 0.0, 8.0];
                let mut lps = [0.0_f64; 3];
                let mut r2s = [0.0_f64; 3];
                for (k, &c) in centers.iter().enumerate() {
                    let mut r2 = (x[0] - c).powi(2);
                    for j in 1..d {
                        r2 += x[j] * x[j];
                    }
                    r2s[k] = r2;
                    lps[k] = -0.5 * (nu + d as f64) * (r2 / nu).ln_1p();
                }
                let m = numenomics_core::special::log_sum_exp(&lps);
                let ps: [f64; 3] = [(lps[0] - m).exp(), (lps[1] - m).exp(), (lps[2] - m).exp()];
                g.fill(0.0);
                for (k, &c) in centers.iter().enumerate() {
                    let coef = -ps[k] * (nu + d as f64) / (nu + r2s[k]);
                    g[0] += coef * (x[0] - c);
                    for j in 1..d {
                        g[j] += coef * x[j];
                    }
                }
                m
            },
        );
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i * d + i] = 1.0;
        }
        let seeded: Vec<DiscoveredBasin> = [-8.0_f64, 0.0, 8.0]
            .into_iter()
            .map(|c| DiscoveredBasin {
                mode: {
                    let mut m = vec![0.0; d];
                    m[0] = c;
                    m
                },
                diag_scale: vec![1.0; d],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 1.0 / 3.0,
                hit_count: 5,
                converged: true,
                local_chol: Some(eye.clone()),
            })
            .collect();
        let cfg = CascadeRunConfig {
            max_evals: 0,
            max_seconds: None,
            n_chains: 4,
            draws_per_chain: 400,
            parallel_chains: false,
            seed: 4,
            force_kernel: Some(CascadeKernel::MultiChartBridge),
            ..CascadeRunConfig::default()
        };
        let (out, plan) = run_cascade_with_seeded_basins_and_plan(&target, &cfg, &seeded);
        assert!(!out.abstained, "abstained: {:?}", out.abstain_reason);
        assert!(out.diagnostics.heavy_tailed, "must flag heavy_tailed");
        let plan = plan.expect("plan");
        let PlanKernel::Bridge { imh_proposal, .. } = plan.kernel else {
            panic!("expected Bridge kernel");
        };
        assert!(
            imh_proposal.is_some(),
            "heavy-tailed 3-mode mixture must activate frozen StudentTMixture IMH"
        );
        let mut counts = [0_usize; 3];
        let mut total = 0_usize;
        for chain in &out.chains {
            for draw in chain {
                total += 1;
                if draw[0] < -4.0 {
                    counts[0] += 1;
                } else if draw[0] > 4.0 {
                    counts[2] += 1;
                } else {
                    counts[1] += 1;
                }
            }
        }
        for (k, &cnt) in counts.iter().enumerate() {
            let frac = cnt as f64 / total as f64;
            assert!(
                (frac - 1.0 / 3.0).abs() < 0.08,
                "mode {k} fraction {frac:.3} out of balance (counts={counts:?})"
            );
        }
    }

    #[test]
    fn budgeted_target_uncapped_batches_and_flushes_exact_count() {
        let target = FnTarget::new(
            2,
            |x: &[f64]| -0.5 * (x[0] * x[0] + x[1] * x[1]),
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0];
                g[1] = -x[1];
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            },
        );
        // 1. Uncapped guard batches increments and flushes on threshold, explicit flush, and Drop.
        let budget = EvalBudget::new(u64::MAX);
        {
            let guard = BudgetedTarget::new(&target, &budget, u64::MAX, u64::MAX, None);
            let mut g = [0.0; 2];
            for _ in 0..10 {
                let _ = guard.log_density_grad(&[0.5, -0.5], &mut g);
            }
            assert_eq!(guard.used(), 10);
            assert_eq!(budget.used(), 0, "below batch threshold should stay local");
            guard.flush();
            assert_eq!(budget.used(), 10);

            for _ in 0..40 {
                let _ = guard.log_density(&[0.5, -0.5]);
            }
            assert_eq!(guard.used(), 50);
            assert!(
                budget.used() >= 42 && budget.used() < 50,
                "threshold flush should leave only remainder pending, got {}",
                budget.used()
            );
        }
        assert_eq!(budget.used(), 50, "Drop must flush exact remaining count");

        // 2. Parallel threads with per-thread uncapped guards flush exact total on Drop.
        let par_budget = EvalBudget::new(u64::MAX);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let guard = BudgetedTarget::new(&target, &par_budget, u64::MAX, u64::MAX, None);
                    for _ in 0..75 {
                        let _ = guard.log_density(&[0.1, 0.2]);
                    }
                });
            }
        });
        assert_eq!(par_budget.used(), 300);

        // 3. Capped guard remains exact to the single evaluation without batching.
        let capped_budget = EvalBudget::new(17);
        let guard = BudgetedTarget::new(&target, &capped_budget, 17, u64::MAX, None);
        let mut accepted = 0_u64;
        for _ in 0..25 {
            if guard.log_density(&[0.0, 0.0]).is_finite() {
                accepted += 1;
            }
        }
        assert_eq!(accepted, 17);
        assert!(guard.exhausted());
        assert_eq!(capped_budget.used(), 17);
    }

    #[test]
    fn plan_nuts_propagates_real_max_treedepth_hits() {
        let target = FnTarget::new(
            2,
            |q: &[f64]| -0.5 * (q[0] * q[0] + q[1] * q[1]),
            |q: &[f64], g: &mut [f64]| {
                g[0] = -q[0];
                g[1] = -q[1];
                -0.5 * (q[0] * q[0] + q[1] * q[1])
            },
        );
        let plan = CascadePlan {
            geometry: LatentGeometry::dense(
                None,
                MultiDriverCgtt::identity(2),
                vec![0.0, 0.0],
                vec![1.0, 0.0, 0.0, 1.0],
            ),
            kernel: PlanKernel::Nuts {
                metric: LowRankDiagMetric::diagonal(&[1.0, 1.0]),
                step_sizes: vec![0.1, 0.1],
                config: NutsConfig {
                    max_tree_depth: 1,
                    ..NutsConfig::default()
                },
                cost_per_draw: 2.0,
            },
            inits: vec![vec![0.0, 0.0]; 2],
            diagnostics: CascadeDiagnostics::default(),
        };
        let cfg = CascadeRunConfig {
            n_chains: 2,
            draws_per_chain: 25,
            seed: 42,
            parallel_chains: false,
            ..CascadeRunConfig::default()
        };
        let out = run_fitted(
            &target,
            &cfg,
            &EvalBudget::new(u64::MAX),
            &Stopwatch::start(),
            &plan,
        );
        assert!(!out.abstained);
        let max_transitions =
            (cfg.n_chains * cfg.draws_per_chain * out.diagnostics.thin.max(1)) as u64;
        assert!(
            out.diagnostics.n_max_treedepth > 0
                && out.diagnostics.n_max_treedepth <= max_transitions,
            "expected n_max_treedepth in 1..={max_transitions} for max_tree_depth=1, got {}",
            out.diagnostics.n_max_treedepth
        );
    }
}
