//! **`SotaPlan`** — the composed posterior engine: a budget-adaptive warmup (at most
//! `warmup_frac` of the evaluation and wall-clock budgets) that discovers the geometry, then a
//! fixed-length multi-chain sampling phase on the remaining budget.
//!
//! Warmup ([`fit_sota_plan`]):
//! 1. **Basins** — multi-path Pathfinder ([`multipath_basins`]) on ~10% of the budget; a tiny
//!    budget (`< 4 (d + 1)` evaluations) falls back to an origin anchor.
//! 2. **Conditional subspace** — [`discover_conditional_subspace`] at the dominant basin. Its
//!    Stage-0 gate declines constant-Hessian (Gaussian) targets in `<= 32` gradients (`r = 0`);
//!    hierarchies with a driver subspace get a [`MultiDriverCgtt`] (`r >= 1`) after a
//!    held-out residual and forward/inverse round-trip check, and the target is pulled back through [`CgttTarget`].
//! 3. **Routing** — separated basins (a barrier above 3 nats on both the mode and mean
//!    graphs), distinct nested scales, or heavy tails (HZ-PSIS `k_hat > 0.45` confirmed
//!    by radial decay) select the [`MultiChartResidualBridge`] (defensive chart
//!    weight `>= 1 / (2 (B + 1))`, [`RadialF2`](crate::sota::RadialF2) tails, DEO ladder sized
//!    to the sampling budget); a constant Hessian selects `ROW-MHMC` with Newton–Cholesky
//!    whitening when affordable, otherwise a fitted [`FrozenDplrHarmonic`].
//!    Everything else runs WALNUTS-enabled NUTS (micro-stepping kept on
//!    in production) in the whitened, pulled-back coordinates.
//! 4. **Optional coupled burn-in certificate** ([`certify_uncensored_coupled_burnin`]): `L`-lag
//!    coupled HMC pairs; any censored pair voids the certificate (`tv_upper = 1`), and with
//!    `require_coupled_burnin` the run abstains instead of conditioning on `tau <= cap`.
//!
//! Every target evaluation goes through a [`BudgetedTarget`]: once the evaluation cap or the
//! deadline is reached it refuses further calls (`-inf`), the transition in flight is
//! discarded, and the run returns the completed draws — or abstains when fewer than two draws
//! per chain completed. All draws are pushed forward to the original `theta` coordinates.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use numenomics_algo::nuts::{LowRankDiagMetric, NutsConfig, run_nuts_chain_with_pretrained_metric};
use numenomics_core::rng::PhaseDomain;
use serde::{Deserialize, Serialize};

use crate::linalg;
use crate::sampling::{self, StreamTag};
use crate::sota::cgtt::{CgttTarget, MultiDriverCgtt};
use crate::sota::discover::{DiscoveryConfig, discover_conditional_subspace};
use crate::sota::harmonic_window::{
    FrozenDplrHarmonic, RowIntegrator, RowMhmcConfig, RowMhmcSampler, RowState, WindowOrigin,
};
use crate::sota::multichart_tail::{
    BridgeBuildConfig, BridgeChart, BridgeRunConfig, BridgeState, MultiChartResidualBridge, basin_moments,
};
use crate::target::{Target, TargetEvaluator};
use crate::tce::coupled::{CoupledConfig, run_coupled, tv_upper_bound};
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
    }

    /// A wall-clock deadline.
    #[derive(Clone, Copy, Debug)]
    pub struct Deadline(Instant);

    impl Deadline {
        pub fn passed(&self) -> bool {
            Instant::now() >= self.0
        }
        pub fn remaining(&self) -> f64 {
            self.0.saturating_duration_since(Instant::now()).as_secs_f64()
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

/// Production kernel of a [`SotaPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SotaKernel {
    /// WALNUTS-enabled multinomial NUTS in whitened (pulled-back) coordinates.
    WalnutsNuts,
    /// `ROW-MHMC` with a fitted frozen DPLR split-harmonic integrator.
    RowMhmc,
    /// Multi-chart latent residual bridge with DEO tempering.
    MultiChartBridge,
}

/// Inputs of [`run_sota`].
#[derive(Clone, Debug, PartialEq)]
pub struct SotaRunConfig {
    /// Hard cap on target evaluations (values and gradients each count one).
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
    /// Require an uncensored `L`-lag coupled burn-in certificate; abstain without it.
    pub require_coupled_burnin: bool,
    /// Run chains on Rayon workers (bit-identical to the sequential order).
    pub parallel_chains: bool,
    /// Allow the CGTT pullback (off: identity map, for ablations).
    pub enable_cgtt: bool,
    /// Force a production kernel instead of the routed one.
    pub force_kernel: Option<SotaKernel>,
}

impl Default for SotaRunConfig {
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

/// Outcome of [`certify_uncensored_coupled_burnin`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CoupledBurnInCertification {
    /// Every pair met before its cap (`unbiased_complete`, zero censored pairs).
    pub certified: bool,
    /// Lag `L`.
    pub lag: usize,
    /// Pairs run.
    pub n_pairs: usize,
    /// Pairs that hit the cap without meeting.
    pub n_censored: usize,
    /// Meeting times of the pairs that met.
    pub meeting_times: Vec<usize>,
    /// Upper bound on `TV(pi_t, pi)` at `t = burn_in` (`1` when not certified).
    pub tv_upper: f64,
    /// Smallest `t` with bound `<= 0.05` (`None` when not certified).
    pub burn_in: Option<usize>,
    /// The caller required the certificate and it failed.
    pub abstain: bool,
}

/// Run diagnostics (serialized into the worker's `diagnostics_json`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SotaDiagnostics {
    /// Target dimension.
    pub dim: usize,
    /// Production kernel.
    pub kernel: Option<SotaKernel>,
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
    /// Coupled burn-in certificate (when run).
    pub coupled: Option<CoupledBurnInCertification>,
    /// Free-form notes (fallbacks taken).
    pub notes: Vec<String>,
}

/// Output of [`run_sota`].
#[derive(Clone, Debug, PartialEq)]
pub struct SotaRunOutput {
    /// Draws `[C][N][D]` in the original coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Optional importance log-weights (`C * N`, chain-major); `None` for exact MCMC.
    pub log_weights: Option<Vec<f64>>,
    /// Honest abstention.
    pub abstained: bool,
    /// Why the run abstained.
    pub abstain_reason: Option<String>,
    /// Diagnostics.
    pub diagnostics: SotaDiagnostics,
}

impl SotaRunOutput {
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

    fn abstain(reason: impl Into<String>, diagnostics: SotaDiagnostics) -> Self {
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

/// Shared evaluation counter with a hard cap.
#[derive(Debug)]
pub struct EvalBudget {
    used: AtomicU64,
    cap: u64,
}

impl EvalBudget {
    /// Counter with cap `cap`.
    pub const fn new(cap: u64) -> Self {
        Self {
            used: AtomicU64::new(0),
            cap,
        }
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
}

/// Budget-guarded view of a target: each call takes one evaluation from the shared
/// [`EvalBudget`] (never past `stop_at` nor the hard cap), from an optional local allowance,
/// and only before the deadline. A refused call returns `-inf` and latches
/// [`Self::exhausted`]; callers discard the transition in flight.
pub struct BudgetedTarget<'a> {
    inner: &'a dyn Target,
    budget: &'a EvalBudget,
    stop_at: u64,
    local_used: AtomicU64,
    local_cap: u64,
    deadline: Option<Deadline>,
    exhausted: AtomicBool,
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
            local_used: AtomicU64::new(0),
            local_cap,
            deadline,
            exhausted: AtomicBool::new(false),
        }
    }

    /// A refused call happened.
    pub fn exhausted(&self) -> bool {
        self.exhausted.load(Ordering::Relaxed)
    }

    /// Evaluations taken through this guard.
    pub fn used(&self) -> u64 {
        self.local_used.load(Ordering::Relaxed)
    }

    #[allow(deprecated)] // `fetch_update` renamed to `try_update` in newer toolchains; MSRV keeps the old name.
    fn take(&self) -> bool {
        if self.exhausted() {
            return false;
        }
        let ok = !self.deadline.is_some_and(|d| d.passed())
            && self
                .local_used
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
                    (u < self.local_cap).then_some(u + 1)
                })
                .is_ok()
            && self
                .budget
                .used
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |u| {
                    (u < self.stop_at).then_some(u + 1)
                })
                .is_ok();
        if !ok {
            self.exhausted.store(true, Ordering::Relaxed);
        }
        ok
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
}

// ------------------------------------------------------------------------------------------
// Latent geometry: theta = CGTT(center + L y).
// ------------------------------------------------------------------------------------------

/// Composite latent coordinates `y`: `xi = center + L y` (affine whitening), then
/// `theta = T(xi)` through the CGTT.
#[derive(Clone, Debug)]
pub struct LatentGeometry {
    map: MultiDriverCgtt,
    center: Vec<f64>,
    /// Lower-triangular whitening factor (row-major `d x d`).
    chol: Vec<f64>,
}

impl LatentGeometry {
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

    /// The CGTT.
    pub const fn map(&self) -> &MultiDriverCgtt {
        &self.map
    }

    fn xi(&self, y: &[f64]) -> Vec<f64> {
        let ly = linalg::mul_lower(&self.chol, self.dim(), y);
        self.center.iter().zip(ly).map(|(c, v)| c + v).collect()
    }

    /// `theta = T(center + L y)`.
    pub fn to_theta(&self, y: &[f64]) -> Vec<f64> {
        self.map.forward_latent(&self.xi(y)).0
    }

    /// `y = L^{-1} (T^{-1}(theta) - center)`.
    pub fn from_theta(&self, theta: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = self
            .map
            .inverse_latent(theta)
            .iter()
            .zip(&self.center)
            .map(|(a, b)| a - b)
            .collect();
        linalg::solve_lower(&self.chol, self.dim(), &mut v);
        v
    }
}

/// The target in `y` coordinates (constant `log |det L|` dropped).
struct LatentTarget<'a> {
    pull: CgttTarget<'a>,
    geo: &'a LatentGeometry,
}

impl Target for LatentTarget<'_> {
    fn dim(&self) -> usize {
        self.geo.dim()
    }

    fn log_density(&self, y: &[f64]) -> f64 {
        if y.iter().any(|v| !v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        self.pull.log_density(&self.geo.xi(y))
    }

    fn log_density_grad(&self, y: &[f64], grad: &mut [f64]) -> f64 {
        if y.iter().any(|v| !v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let d = self.geo.dim();
        let mut g = vec![0.0; d];
        let lp = self.pull.log_density_grad(&self.geo.xi(y), &mut g);
        if !lp.is_finite() {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        linalg::mul_lower_t_into(&self.geo.chol, d, &g, grad);
        lp
    }
}

fn latent_target<'a>(
    base: &'a dyn Target,
    geo: &'a LatentGeometry,
) -> LatentTarget<'a> {
    LatentTarget {
        pull: CgttTarget::new(base, &geo.map).expect("geometry dimension matches the target"),
        geo,
    }
}

// ------------------------------------------------------------------------------------------
// The fitted plan.
// ------------------------------------------------------------------------------------------

/// Production move of a fitted plan.
#[derive(Clone, Debug)]
pub enum PlanKernel {
    /// WALNUTS NUTS with a frozen diagonal metric and per-chain step sizes.
    Nuts {
        /// Frozen diagonal inverse mass in `y`.
        inv_mass: Vec<f64>,
        /// Per-chain step sizes.
        step_sizes: Vec<f64>,
        /// NUTS settings (WALNUTS on, kept in production).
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
pub struct SotaPlan {
    /// Latent geometry (`y -> theta`).
    pub geometry: LatentGeometry,
    /// Production kernel.
    pub kernel: PlanKernel,
    /// Per-chain starting points in `y` (unused by the bridge).
    pub inits: Vec<Vec<f64>>,
    /// Warmup diagnostics.
    pub diagnostics: SotaDiagnostics,
}

struct Ctx<'a> {
    target: &'a dyn Target,
    cfg: &'a SotaRunConfig,
    budget: &'a EvalBudget,
    warm_stop: u64,
    warm_deadline: Option<Deadline>,
    deadline: Option<Deadline>,
    clock: &'a Stopwatch,
}

impl Ctx<'_> {
    fn d(&self) -> usize {
        self.target.dim()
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
    let mut z = seed ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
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

/// Stan-style regularized diagonal variance from pooled draws.
fn regularized_var(draws: &[&Vec<f64>], d: usize) -> Option<Vec<f64>> {
    let n = draws.len();
    if n < 10 {
        return None;
    }
    let nf = n as f64;
    let mut out = vec![0.0; d];
    for (i, o) in out.iter_mut().enumerate() {
        let m = draws.iter().map(|x| x[i]).sum::<f64>() / nf;
        let v = draws.iter().map(|x| (x[i] - m).powi(2)).sum::<f64>() / (nf - 1.0);
        *o = (nf / (nf + 5.0)) * v + 1e-3 * (5.0 / (nf + 5.0));
    }
    out.iter().all(|v| v.is_finite() && *v > 0.0).then_some(out)
}

/// Phase 1: basins.
fn find_basins(ctx: &Ctx<'_>, diag: &mut SotaDiagnostics) -> Option<MultipathReference> {
    let d = ctx.d();
    let pf_cap = 6000_u64.saturating_add(250 * d as u64);
    let pf_budget = ((0.10 * ctx.cfg.max_evals as f64) as u64)
        .min(pf_cap)
        .min(ctx.warm_left());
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
                        linalg::dot(&z, &z)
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

fn halton_normal(index: usize, d: usize) -> Vec<f64> {
    [2, 3, 5, 7, 11, 13, 17, 19][..d]
        .iter()
        .map(|&base| crate::num::norm_quantile(crate::tce::polish::halton_value(index, base)))
        .collect()
}

fn pareto_k(lw: &[f64]) -> Option<f64> {
    numenomics_diag::psis::compute_hz_psis(lw, numenomics_diag::psis::TiedWeightsPolicy::Undefined)
        .k_hat
}

const EFFECTIVE_WEIGHT: f64 = 0.02;

fn refresh_basins(reference: Option<&MultipathReference>, diag: &mut SotaDiagnostics) {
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
        lp[i].min(lp[j]) - worst <= 3.0
    };
    for (k, &(i, j)) in tree.iter().enumerate() {
        if traversable(i, j) {
            connected.push((i, j));
        } else {
            let labels = components(n, &tree, Some(k));
            if let Some(&(_, a, b)) = edges
                .iter()
                .find(|&&(_, a, b)| (a, b) != (i, j) && labels[a] != labels[b])
            {
                if traversable(a, b) {
                    connected.push((a, b));
                }
            }
        }
    }
}

fn basins_are_separated(ctx: &Ctx<'_>, r: &MultipathReference, diag: &SotaDiagnostics) -> bool {
    let effective: Vec<_> = r
        .basins
        .iter()
        .zip(&diag.basin_weights)
        .filter(|&(_, &w)| w >= EFFECTIVE_WEIGHT)
        .map(|(b, _)| b)
        .take(12)
        .collect();
    let n = effective.len();
    if n < 2 {
        return false;
    }
    let allowance = (2 * n + 28 * (n - 1)) as u64;
    if ctx.warm_left() < allowance + 64 {
        return false;
    }
    let guard = ctx.warm_guard(allowance);
    let mut connected = Vec::new();
    for modes in [true, false] {
        let points: Vec<&[f64]> = effective
            .iter()
            .map(|b| {
                if modes {
                    b.mode.as_slice()
                } else {
                    b.q.mean.as_slice()
                }
            })
            .collect();
        connect_ridge(&guard, &points, &mut connected);
    }
    // A cut must be blocked in both representations. Equivalently, the union
    // of low-barrier edges must still have more than one component.
    let labels = components(n, &connected, None);
    !guard.exhausted() && labels.iter().any(|&l| l != labels[0])
}

fn has_multiscale_basins(r: &MultipathReference, weights: &[f64]) -> bool {
    let d = r.basins[0].q.mean.len();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (b, &w) in r.basins.iter().zip(weights) {
        if w >= EFFECTIVE_WEIGHT {
            // Compare log standard deviations. chol_log_det returns log det(LLᵀ).
            let scale = b.q.log_det_half() / d as f64;
            lo = lo.min(scale);
            hi = hi.max(scale);
        }
    }
    hi - lo > 1.5
}

/// Phase 2: CGTT discovery and validation. Returns `(map, constant_hessian)`.
fn discover(
    ctx: &Ctx<'_>,
    x0: &[f64],
    scale: &[f64],
    allow_full: bool,
    diag: &mut SotaDiagnostics,
) -> (MultiDriverCgtt, Option<bool>) {
    let d = ctx.d();
    let identity = MultiDriverCgtt::identity(d);
    let full = allow_full
        && d <= 36
        && ctx.cfg.enable_cgtt
        && ctx.cfg.max_evals >= 1500.max(40 * d)
        && ctx.warm_left() > 64;
    // Without the full gate only Stage 0 fits: it then either declines or runs out of
    // evaluations (the Hessian varies). For d > 36, Stage-2 SO(d) LM has O(d^6) cost and
    // is skipped; Stage 0 still runs in <= 32 gradient evaluations.
    let allowance = if full {
        (ctx.warm_left() as f64 * 0.6) as u64
    } else {
        40.min(ctx.warm_left() / 2)
    };
    if allowance < 33 {
        return (identity, None);
    }
    diag.cgtt_attempted = true;
    let guard = ctx.warm_guard(allowance);
    let mut dcfg = DiscoveryConfig {
        seed: mix(ctx.cfg.seed, 2, 0),
        stage0_rel_tol: if d >= 40 { 1e-3 } else { 1e-6 },
        ..DiscoveryConfig::default()
    };
    if d > 16 {
        dcfg.lm_screen_iters = 3;
        dcfg.lm_full_iters = 24;
    }
    let rep = match discover_conditional_subspace(&guard, x0, &dcfg) {
        Ok(r) => r,
        Err(e) => {
            if full {
                diag.notes.push(format!("cgtt discovery failed: {e}"));
            }
            // Stage 0 never declined, so the Hessian varies.
            return (identity, Some(false));
        }
    };
    diag.cgtt_declined_at_stage0 = rep.declined_at_stage0;
    diag.cgtt_stage0_grad_evals = rep.stage0_grad_evals;
    diag.cgtt_grad_evals = rep.grad_evals;
    diag.cgtt_certified = rep.certified;
    diag.cgtt_heldout_residual = rep.heldout_residual;
    if rep.declined_at_stage0 {
        return (identity, Some(true));
    }
    if rep.rank == 0 || !ctx.cfg.enable_cgtt {
        return (identity, Some(false));
    }
    if !rep.certified || !(rep.heldout_residual <= 1e-6) {
        diag.notes.push(format!(
            "cgtt rejected: failed certification (held-out residual {:.3e})",
            rep.heldout_residual
        ));
        return (identity, Some(false));
    }
    // Forward / inverse round trip on points spread around the anchor.
    let mut err = 0.0_f64;
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 3, StreamTag::Fit, 0);
    for _ in 0..16 {
        let z = sampling::std_normal_vec(&mut rng, d);
        let theta: Vec<f64> = x0.iter().zip(&z).zip(scale).map(|((a, b), s)| a + s * b).collect();
        let back = rep.map.forward_latent(&rep.map.inverse_latent(&theta));
        let lad = rep.map.log_abs_det(&rep.map.inverse_latent(&theta)[..rep.rank]);
        let num: f64 = theta.iter().zip(&back.0).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let den = 1.0 + theta.iter().map(|v| v * v).sum::<f64>().sqrt();
        err = err.max(if lad.is_finite() && back.1.is_finite() { num / den } else { f64::INFINITY });
    }
    diag.cgtt_round_trip_err = err;
    if !(err <= 1e-8) {
        diag.notes.push(format!("cgtt rejected: round-trip error {err:.3e}"));
        return (identity, Some(false));
    }
    diag.cgtt_rank = rep.rank;
    (rep.map, Some(false))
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

/// Distinguish a polynomial tail from a Gaussian that misses a curved ridge.
fn confirm_polynomial_tail(ctx: &Ctx<'_>, q: &GaussianProposal) -> bool {
    let guard = ctx.warm_guard(9);
    let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 5, StreamTag::Proposal, 0);
    let lp = guard.log_density(&q.mean);
    let mut hits = 0;
    for _ in 0..4 {
        let u = sampling::std_normal_vec(&mut rng, ctx.d());
        let norm = linalg::dot(&u, &u).sqrt();
        let drop = |r: f64| {
            let z: Vec<_> = u.iter().map(|x| r * x / norm).collect();
            lp - guard.log_density(&q.unwhiten(&z))
        };
        let (d4, d8) = (drop(4.0), drop(8.0));
        if d4.is_finite() && d8.is_finite() && d4 > 0.5 && d8 / d4 < 1.95 {
            hits += 1;
        }
    }
    !guard.exhausted() && hits >= 2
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
        let delta = guard.log_density(&x) - lp + 0.5 * linalg::dot(&z, &z);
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
            block[i * r + j] = linalg::dot(&projected[i], &projected[j]);
        }
    }
    let (vals, vecs) = linalg::sym_eig(&block, r);
    let mut block = linalg::eig_rebuild(&vals, &vecs, r, |v| v.clamp(1e-6, 1e6));
    if linalg::cholesky(&mut block, r).is_ok() {
        for i in 0..r {
            out[i * d..=i * d + i].copy_from_slice(&block[i * r..=i * r + i]);
        }
    }
    out
}

/// Fit the plan within the warmup budget.
fn fit(ctx: &Ctx<'_>, diag: &mut SotaDiagnostics) -> SotaPlan {
    let d = ctx.d();
    let mut reference = find_basins(ctx, diag);
    refresh_basins(reference.as_ref(), diag);

    // Dominant basin Gaussian (Laplace when certified).
    let dominant = reference.as_ref().map(|r| {
        let b = &r.basins[0];
        b.laplace.clone().unwrap_or_else(|| b.q.clone())
    });
    let (x0, chol) = dominant.as_ref().map_or_else(
        || (vec![0.0; d], identity_chol(d)),
        |q| (q.mean.clone(), q.chol.clone()),
    );
    let scale: Vec<f64> = (0..d).map(|i| q_sd(&chol, d, i)).collect();
    // Effective basins only route to the bridge when they are separated modes; ridge
    // fragments (no chord barrier) still get CGTT discovery at the dominant basin.
    let mut multimodal = diag.n_basins_effective >= 2
        && reference
            .as_ref()
            .is_some_and(|r| basins_are_separated(ctx, r, diag));

    let (map, mut constant_hessian) = if multimodal {
        (MultiDriverCgtt::identity(d), Some(false))
    } else {
        discover(ctx, &x0, &scale, true, diag)
    };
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
    let multiscale = !multimodal
        && rank == 0
        && diag.n_basins_effective >= 2
        && reference
            .as_ref()
            .is_some_and(|r| has_multiscale_basins(r, &diag.basin_weights));
    if !multimodal && !multiscale && rank == 0 && constant_hessian != Some(true) {
        if let Some(q) = dominant.as_ref() {
            let n = 96usize;
            if ctx.warm_left() > 3 * n as u64 {
                diag.psis_k_hat = psis_k_hat(ctx, q, n);
                diag.heavy_tailed =
                    diag.psis_k_hat.is_some_and(|k| k > 0.45) && confirm_polynomial_tail(ctx, q);
            }
        }
    }

    let routed = if (multimodal || multiscale || diag.heavy_tailed) && reference.is_some() {
        SotaKernel::MultiChartBridge
    } else if constant_hessian == Some(true) {
        SotaKernel::RowMhmc
    } else {
        SotaKernel::WalnutsNuts
    };
    let mut kernel = ctx.cfg.force_kernel.unwrap_or(routed);
    if kernel == SotaKernel::MultiChartBridge && reference.is_none() {
        kernel = SotaKernel::WalnutsNuts;
    }

    let exact_whitened = exact.is_some();
    let mut geometry = if rank == 0 {
        let (center, chol) = exact.unwrap_or((x0, chol));
        LatentGeometry { map, center, chol }
    } else {
        let center = map.inverse_latent(&x0);
        let chol = driver_chol(&map, &chol);
        LatentGeometry { map, center, chol }
    };

    if kernel == SotaKernel::MultiChartBridge {
        if let Some(r) = reference.as_ref() {
            let k0 = ctx.budget.used();
            let t0 = ctx.clock.elapsed();
            match fit_bridge(ctx, r, multimodal, diag) {
                Ok(k) => {
                    diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
                    diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
                    diag.kernel = Some(SotaKernel::MultiChartBridge);
                    return SotaPlan {
                        geometry,
                        kernel: k,
                        inits: Vec::new(),
                        diagnostics: diag.clone(),
                    };
                }
                Err(e) => {
                    diag.notes
                        .push(format!("bridge build failed ({e}); falling back to NUTS"));
                    kernel = SotaKernel::WalnutsNuts;
                }
            }
        }
    }
    let k0 = ctx.budget.used();
    let t0 = ctx.clock.elapsed();
    let (kernel, inits) = if kernel == SotaKernel::RowMhmc {
        fit_row(ctx, &geometry, exact_whitened, diag)
    } else {
        let mut starts = Vec::new();
        // Even a single curved ridge can make the mode's Laplace metric a
        // poor global fit. Use Pathfinder's proposal when PSIS flags it.
        if let Some(r) = reference
            .as_ref()
            .filter(|_| rank == 0 && (diag.n_basins_effective >= 2 || diag.psis_k_hat.is_some_and(|k| k > 0.45)))
        {
            let mut weights = diag.basin_weights.clone();
            for (b, w) in r.basins.iter().zip(&mut weights) {
                if *w >= EFFECTIVE_WEIGHT {
                    starts.push(b.q.mean.as_slice());
                } else {
                    *w = 0.0;
                }
            }
            let sum = weights.iter().sum::<f64>();
            weights.iter_mut().for_each(|w| *w /= sum);
            let (mean, mut cov) = basin_moments(r, &weights);
            if linalg::cholesky(&mut cov, d).is_ok() {
                geometry.center = mean;
                geometry.chol = cov;
            }
        }
        fit_nuts(ctx, &geometry, &starts, diag)
    };
    diag.kernel_warmup_evals = ctx.budget.used().saturating_sub(k0);
    diag.kernel_warmup_seconds = (ctx.clock.elapsed() - t0).max(0.0);
    SotaPlan {
        geometry,
        kernel,
        inits,
        diagnostics: diag.clone(),
    }
}

fn q_sd(chol: &[f64], d: usize, i: usize) -> f64 {
    (0..d).map(|k| chol[i * d + k].powi(2)).sum::<f64>().sqrt().max(1e-12)
}

/// Overdispersed per-chain starts in `y` (`y = 0` is the anchor).
fn chain_inits(ctx: &Ctx<'_>, spread: f64) -> Vec<Vec<f64>> {
    (0..ctx.chains())
        .map(|c| {
            let mut rng =
                sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 100 + c as u64, StreamTag::Proposal, 0);
            sampling::std_normal_vec(&mut rng, ctx.d())
                .into_iter()
                .map(|v| spread * v)
                .collect()
        })
        .collect()
}

// ---------------------------------------------------------------------------- ROW-MHMC

/// Invert the constant negative Hessian and take one Newton step to the Gaussian mean.
fn try_exact_hessian_whitening(
    ctx: &Ctx<'_>,
    x0: &[f64],
    scale: &[f64],
    diag: &mut SotaDiagnostics,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let d = ctx.d();
    if d > 256 || ctx.warm_left() < 2 * d as u64 + 64 {
        return None;
    }
    let guard = ctx.warm_guard(2 * d as u64 + 2);
    let mut g0 = vec![0.0; d];
    let lp0 = guard.log_density_grad(x0, &mut g0);
    if !lp0.is_finite() {
        return None;
    }
    let mut p_raw = vec![0.0; d * d];
    let mut x = x0.to_vec();
    let mut plus = vec![0.0; d];
    let mut minus = vec![0.0; d];
    for j in 0..d {
        let h = 1e-4 * scale[j].clamp(1e-3, 1e3);
        x[j] = x0[j] + h;
        if !guard.log_density_grad(&x, &mut plus).is_finite() {
            return None;
        }
        x[j] = x0[j] - h;
        if !guard.log_density_grad(&x, &mut minus).is_finite() {
            return None;
        }
        x[j] = x0[j];
        for i in 0..d {
            p_raw[i * d + j] = (minus[i] - plus[i]) / (2.0 * h);
        }
    }
    if guard.exhausted() || !p_raw.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (vals, vecs) = linalg::sym_eig(&p_raw, d);
    let max_lam = vals.iter().copied().fold(0.0_f64, f64::max);
    if !vals.iter().all(|v| v.is_finite()) || max_lam <= 1e-8 {
        return None;
    }
    let floor = (max_lam * 1e-10).max(1e-8);
    let mut chol = linalg::eig_rebuild(&vals, &vecs, d, |lam| 1.0 / lam.max(floor));
    let delta = linalg::matvec(&chol, d, d, &g0);
    let cand_center: Vec<f64> = x0.iter().zip(delta).map(|(a, b)| a + b).collect();
    let lp_c = guard.log_density(&cand_center);
    let center = if lp_c.is_finite() && lp_c >= lp0 - 1e-4 { cand_center } else { x0.to_vec() };
    linalg::cholesky(&mut chol, d).ok()?;
    diag.notes.push(format!("row exact hessian cholesky whitening ({d}d)"));
    Some((center, chol))
}

fn fit_row(
    ctx: &Ctx<'_>,
    geo: &LatentGeometry,
    exact_whitened: bool,
    diag: &mut SotaDiagnostics,
) -> (PlanKernel, Vec<Vec<f64>>) {
    let d = ctx.d();
    let mut config = RowMhmcConfig {
        window_len: 3,
        step_size: if exact_whitened { 1.4 } else { 1.2 },
        step_jitter: if exact_whitened { 0.2 } else { 0.3 },
        eta: 0.5,
        origin: WindowOrigin::Uniform,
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
            let guard = BudgetedTarget::new(ctx.target, ctx.budget, ctx.warm_stop, per_chain, ctx.warm_deadline);
            let lt = latent_target(&guard, geo);
            let Ok(sampler) = RowMhmcSampler::new(&lt, config.clone(), RowIntegrator::SplitHarmonic(model.clone())) else {
                return (Vec::new(), 0.0, inits[c].clone());
            };
            let Some(mut st) = RowState::new(&lt, inits[c].clone()) else {
                return (Vec::new(), 0.0, inits[c].clone());
            };
            let mut out = Vec::with_capacity(n_warm);
            let mut moved = 0usize;
            for t in 0..n_warm {
                let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, c as u64, StreamTag::Kernel, t as u64);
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
            diag.notes.push(format!("row warmup move rate {rate:.2}; step halved"));
        }
        inits = runs.iter().map(|r| r.2.clone()).collect();
        // DPLR fit: precision a I + V diag(lambda) V^T from the pooled warmup covariance.
        let pooled: Vec<&Vec<f64>> = runs.iter().flat_map(|r| r.0.iter().skip(r.0.len() / 4)).collect();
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
                    diag.notes.push(format!("row rejected dplr: move rate {pre_dplr_rate:.2} -> {rate:.2}"));
                } else if rate < 0.45 {
                    config.step_size *= 0.65;
                    diag.notes
                        .push(format!("row post-dplr move rate {rate:.2}; step scaled 0.65"));
                } else if rate > 0.90 {
                    config.step_size = (config.step_size * 1.25).min(1.6);
                    diag.notes
                        .push(format!("row post-dplr move rate {rate:.2}; step scaled 1.25"));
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
        (vals[j].ln() + a.ln()).abs().total_cmp(&(vals[i].ln() + a.ln()).abs())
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
    FrozenDplrHarmonic::new(mean, a, v_cols, lambda).ok().map(|m| (m, r))
}

// ---------------------------------------------------------------------------- NUTS

fn walnuts_config() -> NutsConfig {
    NutsConfig {
        target_accept: 0.85,
        max_tree_depth: 9,
        enable_walnuts_microstep: true,
        walnuts_always_in_production: true,
        ..NutsConfig::default()
    }
}

/// One NUTS segment from `init`: returns the valid production draws (those completed before
/// the guard refused a call), the final step size, and the divergences among them.
fn nuts_segment(
    lt: &dyn Target,
    guard: &BudgetedTarget<'_>,
    init: &[f64],
    inv_mass: &[f64],
    eps: f64,
    n_retune: usize,
    n_draws: usize,
    config: &NutsConfig,
    seed: u64,
    chain: u32,
) -> (Vec<Vec<f64>>, f64, u64) {
    let d = init.len();
    let mut ev = TargetEvaluator::new(lt);
    let mut valid = 0usize;
    let mut div_valid = 0u64;
    let mut stopped = false;
    let res = run_nuts_chain_with_pretrained_metric(
        &mut ev,
        init,
        LowRankDiagMetric::diagonal(inv_mass),
        eps,
        n_retune,
        n_draws,
        config,
        seed,
        chain,
        |prod, divergent| {
            if prod && !stopped {
                if guard.exhausted() {
                    stopped = true;
                } else {
                    valid += 1;
                    div_valid += u64::from(divergent);
                }
            }
        },
    );
    match res {
        Ok(out) => {
            let rows: Vec<Vec<f64>> = out.draws.chunks_exact(d).take(valid).map(<[f64]>::to_vec).collect();
            (rows, out.final_step_size, div_valid)
        }
        Err(_) => (Vec::new(), eps, 0),
    }
}

fn fit_nuts(
    ctx: &Ctx<'_>,
    geo: &LatentGeometry,
    starts: &[&[f64]],
    diag: &mut SotaDiagnostics,
) -> (PlanKernel, Vec<Vec<f64>>) {
    let d = ctx.d();
    let mut config = walnuts_config();
    if !starts.is_empty() {
        // A single metric spanning several local tangents needs a more
        // conservative integration step in the high-curvature stretches.
        config.target_accept = 0.95;
    }
    let c = ctx.chains();
    let per_chain = ctx.warm_left() / c as u64;
    let mut inits0 = chain_inits(ctx, if starts.is_empty() { 0.5 } else { 0.25 });
    for (init, mean) in inits0.iter_mut().zip(starts.iter().cycle()) {
        for (x, mu) in init.iter_mut().zip(geo.from_theta(mean)) {
            *x += mu;
        }
    }
    // Stage A: step-size retune + metric draws under the unit metric (cost guess 16 / step).
    let steps = (per_chain * 6 / 10 / 16) as usize;
    let a_retune = (steps / 2).clamp(10, 150);
    let a_draws = (steps / 2).clamp(10, 150);
    let ones = vec![1.0; d];
    let stage_a: Vec<(Vec<Vec<f64>>, f64, u64)> = ctx.map_chains(|k| {
        let guard = BudgetedTarget::new(ctx.target, ctx.budget, ctx.warm_stop, per_chain * 6 / 10, ctx.warm_deadline);
        let lt = latent_target(&guard, geo);
        let (rows, eps, _) = nuts_segment(
            &lt, &guard, &inits0[k], &ones, f64::NAN, a_retune, a_draws, &config,
            mix(ctx.cfg.seed, 10, k as u64), k as u32,
        );
        (rows, eps, guard.used())
    });
    let cost_a: u64 = stage_a.iter().map(|s| s.2).sum();
    let steps_a: usize = stage_a.iter().map(|s| s.0.len()).sum::<usize>() + c * a_retune;
    let pooled: Vec<&Vec<f64>> = stage_a.iter().flat_map(|s| s.0.iter().skip(s.0.len() / 3)).collect();
    let inv_mass = regularized_var(&pooled, d).unwrap_or_else(|| ones.clone());
    let inits_b: Vec<Vec<f64>> = stage_a
        .iter()
        .zip(&inits0)
        .map(|(s, i0)| s.0.last().cloned().unwrap_or_else(|| i0.clone()))
        .collect();
    // Stage B: retune the step size under the frozen metric.
    let per_chain_b = ctx.warm_left() / c as u64;
    let b_retune = ((per_chain_b / 12) as usize).clamp(5, 100);
    let stage_b: Vec<(Vec<f64>, f64, u64)> = ctx.map_chains(|k| {
        let guard = BudgetedTarget::new(ctx.target, ctx.budget, ctx.warm_stop, per_chain_b, ctx.warm_deadline);
        let lt = latent_target(&guard, geo);
        let (rows, eps, _) = nuts_segment(
            &lt, &guard, &inits_b[k], &inv_mass, f64::NAN, b_retune, 1, &config,
            mix(ctx.cfg.seed, 11, k as u64), k as u32,
        );
        let fallback = stage_a[k].1;
        // A refused retune evaluation behaves like a divergence and can
        // drive dual averaging to zero. Discard such an incomplete retune.
        let eps = if !guard.exhausted() && eps.is_finite() && eps > 0.0 { eps } else { fallback };
        (rows.last().cloned().unwrap_or_else(|| inits_b[k].clone()), eps, guard.used())
    });
    let cost_b: u64 = stage_b.iter().map(|s| s.2).sum();
    let cost_per_draw = if steps_a > 0 {
        ((cost_a + cost_b) as f64 / (steps_a + c * (b_retune + 1)) as f64).max(1.0)
    } else {
        16.0
    };
    let step_sizes: Vec<f64> = stage_b
        .iter()
        .map(|s| {
            let eps = if s.1.is_finite() && s.1 > 0.0 { s.1 } else { 0.1 };
            if geo.map.rank() > 0 {
                // In standardized coordinates the leapfrog energy error
                // accumulates across the Gaussian fibers. Keep a margin
                // below the WALNUTS subdivision threshold.
                eps.min(0.45 / (d as f64).powf(0.25))
            } else {
                eps
            }
        })
        .collect();
    diag.step_size = step_sizes.iter().sum::<f64>() / c as f64;
    (
        PlanKernel::Nuts {
            inv_mass,
            step_sizes,
            config,
            cost_per_draw,
        },
        stage_b.into_iter().map(|s| s.0).collect(),
    )
}

// ---------------------------------------------------------------------------- bridge

fn bridge_round_cost(cfg: &BridgeRunConfig) -> f64 {
    let m = cfg.betas.len();
    let per_replica = 2 * cfg.n_jumps + 1 + cfg.n_within * (cfg.row.window_len - 1);
    ((m - 1) * per_replica + 2 * m.div_ceil(2)) as f64
}

fn fit_bridge(
    ctx: &Ctx<'_>,
    reference: &MultipathReference,
    multimodal: bool,
    diag: &mut SotaDiagnostics,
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
    let charts = built.charts().to_vec();
    let weights = built.weights();
    diag.bridge_weights.clone_from(&weights);
    diag.bridge_radial_charts = charts.iter().filter(|c| c.radial().is_some()).count();

    // Ladder sized to the sampling budget: the most temperatures whose cost covers N draws.
    let c = ctx.chains() as f64;
    let n = ctx.cfg.draws_per_chain.max(2) as f64;
    let sampling = ctx.budget.cap().saturating_sub(ctx.warm_stop) as f64;
    let row = RowMhmcConfig {
        window_len: if diag.heavy_tailed && !multimodal { 6 } else { 4 },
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
    let m_max = if diag.heavy_tailed && !multimodal { 3 } else { 6 };
    for m in (2..=m_max).rev() {
        let betas: Vec<f64> = (0..m).map(|i| i as f64 / (m - 1) as f64).collect();
        let trial = BridgeRunConfig {
            betas,
            ..config.clone()
        };
        if c * n * bridge_round_cost(&trial) <= 0.9 * sampling || m == 2 {
            config = trial;
            break;
        }
    }
    let trial = BridgeRunConfig { n_within: 2, ..config.clone() };
    if c * n * bridge_round_cost(&trial) <= 0.85 * sampling {
        config = trial;
    }
    diag.bridge_betas.clone_from(&config.betas);
    let cost_per_round = bridge_round_cost(&config);

    // Burn-in from exact reference draws.
    let per_chain = ctx.warm_left() / ctx.chains() as u64;
    let burn = ((per_chain as f64 / cost_per_round) as usize).min(40) & !1;
    let mut states: Vec<Vec<BridgeState>> = ctx.map_chains(|k| {
        let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Pilot, 200 + k as u64, StreamTag::Island, 0);
        config.betas.iter().map(|_| built.exact_reference_draw(&mut rng)).collect()
    });
    drop(built);
    let phase1 = burn / 2;
    for (phase, rounds) in [phase1, burn - phase1].into_iter().enumerate() {
        if rounds == 0 {
            continue;
        }
        let allowance = ctx.warm_left() / ctx.chains() as u64;
        let runs = ctx.map_chains(|k| {
            let guard = BudgetedTarget::new(ctx.target, ctx.budget, ctx.warm_stop, allowance, ctx.warm_deadline);
            let bridge = MultiChartResidualBridge::new(&guard, charts.clone(), &weights).expect("validated charts");
            let seed = mix(ctx.cfg.seed, 21 + phase as u64, k as u64);
            match bridge.run_deo(&states[k], &config, rounds, seed) {
                Ok(run) if !guard.exhausted() => (run.states, run.cold_within_move),
                _ => (states[k].clone(), 0.0),
            }
        });
        if phase == 0 && phase1 >= 2 {
            let rate = runs.iter().map(|r| r.1).sum::<f64>() / runs.len() as f64;
            if rate < 0.20 {
                config.row.step_size *= 0.30;
            } else if rate < 0.35 {
                config.row.step_size *= 0.5;
            } else if rate < 0.45 {
                config.row.step_size *= 0.70;
            } else if rate > 0.90 {
                config.row.step_size = (config.row.step_size * 1.25).min(1.2);
            }
        }
        states = runs.into_iter().map(|r| r.0).collect();
    }
    diag.step_size = config.row.step_size;
    Ok(PlanKernel::Bridge {
        charts,
        weights,
        config,
        states,
        cost_per_round,
    })
}

// ------------------------------------------------------------------------------------------
// Coupled burn-in certificate.
// ------------------------------------------------------------------------------------------

/// `L`-lag coupled HMC pairs from `pi0` on `target`: certified only when **every** pair met
/// before `max_iters` (never conditioning on `tau <= cap`). With `require`, a failed
/// certificate sets `abstain`.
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
    let mut cfg = CoupledConfig::from_kernel(eps, n_steps.max(1), Metric::Diag(inv_mass_diag), lag, 1, n_pairs.max(1), seed);
    cfg.max_iters = max_iters.max(cfg.lag + 1);
    let res = run_coupled(target, pi0, &cfg);
    let certified = res.unbiased_complete && res.n_censored == 0 && !res.meeting_times.is_empty();
    let (tv_upper, burn_in) = if certified {
        let max_tau = res.meeting_times.iter().copied().max().unwrap_or(0);
        let t = (0..=max_tau).find(|&t| tv_upper_bound(&res.meeting_times, cfg.lag, t) <= 0.05);
        (tv_upper_bound(&res.meeting_times, cfg.lag, t.unwrap_or(max_tau)), t)
    } else {
        (1.0, None)
    };
    CoupledBurnInCertification {
        certified,
        lag: cfg.lag,
        n_pairs: cfg.n_pairs,
        n_censored: res.n_censored,
        meeting_times: res.meeting_times,
        tv_upper,
        burn_in,
        abstain: require && !certified,
    }
}

// ------------------------------------------------------------------------------------------
// Sampling phase.
// ------------------------------------------------------------------------------------------

struct ChainRun {
    draws: Vec<Vec<f64>>,
    n_divergent: u64,
    swap_accept: Vec<f64>,
    jump_accept: f64,
    within_move: f64,
    charts: Vec<usize>,
}

/// Thinning that spends (at most ~90% of) a chain's allowance on `n` kept draws.
fn thin_for(allowance: u64, n: usize, cost: f64, time_left: f64, secs_per_eval: f64) -> usize {
    let by_evals = 0.9 * allowance as f64 / (n as f64 * cost.max(1.0));
    let by_time = if secs_per_eval > 0.0 && time_left.is_finite() {
        0.8 * time_left / (secs_per_eval * n as f64 * cost.max(1.0))
    } else {
        f64::INFINITY
    };
    (by_evals.min(by_time).floor() as usize).clamp(1, 16)
}

fn sample_plan(ctx: &Ctx<'_>, plan: &SotaPlan, secs_per_eval: f64, diag: &mut SotaDiagnostics) -> Vec<ChainRun> {
    let c = ctx.chains();
    let n = ctx.cfg.draws_per_chain.max(1);
    let start = ctx.budget.used();
    let allowance = ctx.budget.cap().saturating_sub(start) / c as u64;
    let time_left = ctx.deadline.map_or(f64::INFINITY, |d| d.remaining());
    // Sequential chains share the clock.
    let seq_factor = if ctx.cfg.parallel_chains { 1.0 } else { c as f64 };
    let time_per_chain = time_left / seq_factor;
    let geo = &plan.geometry;
    match &plan.kernel {
        PlanKernel::Row { config, model } => {
            let cost = (config.window_len - 1) as f64;
            let thin = thin_for(allowance, n, cost, time_per_chain, secs_per_eval);
            diag.thin = thin;
            ctx.map_chains(|k| {
                let guard = BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, allowance, ctx.deadline);
                let lt = latent_target(&guard, geo);
                let mut draws = Vec::with_capacity(n);
                if let (Ok(sampler), Some(mut st)) = (
                    RowMhmcSampler::new(&lt, config.clone(), RowIntegrator::SplitHarmonic(model.clone())),
                    RowState::new(&lt, plan.inits[k].clone()),
                ) {
                    let mut t = 0u64;
                    'outer: while draws.len() < n {
                        for _ in 0..thin {
                            let mut rng = sampling::stream(ctx.cfg.seed, PhaseDomain::Production, k as u64, StreamTag::Kernel, t);
                            t += 1;
                            sampler.transition(&mut st, &mut rng);
                            if guard.exhausted() {
                                break 'outer;
                            }
                        }
                        draws.push(geo.to_theta(&st.q));
                    }
                }
                ChainRun { draws, n_divergent: 0, swap_accept: Vec::new(), jump_accept: 0.0, within_move: 0.0, charts: Vec::new() }
            })
        }
        PlanKernel::Nuts { inv_mass, step_sizes, config, cost_per_draw } => {
            let thin = thin_for(allowance, n, *cost_per_draw, time_per_chain, secs_per_eval);
            diag.thin = thin;
            ctx.map_chains(|k| {
                let guard = BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, allowance, ctx.deadline);
                let lt = latent_target(&guard, geo);
                let mut draws = Vec::with_capacity(n);
                let mut last = plan.inits[k].clone();
                let mut div = 0u64;
                let mut chunk_idx = 0u64;
                while draws.len() < n && !guard.exhausted() {
                    let want = ((n - draws.len()) * thin).min(64.max(thin));
                    let (rows, _, dv) = nuts_segment(
                        &lt, &guard, &last, inv_mass, step_sizes[k], 0, want, config,
                        mix(ctx.cfg.seed, 30 + chunk_idx, k as u64), k as u32,
                    );
                    chunk_idx += 1;
                    if rows.is_empty() {
                        break;
                    }
                    div += dv;
                    for (i, r) in rows.iter().enumerate() {
                        if (i + 1) % thin == 0 && draws.len() < n {
                            draws.push(geo.to_theta(r));
                        }
                    }
                    last = rows.last().cloned().unwrap_or(last);
                }
                ChainRun { draws, n_divergent: div, swap_accept: Vec::new(), jump_accept: 0.0, within_move: 0.0, charts: Vec::new() }
            })
        }
        PlanKernel::Bridge { charts, weights, config, states, cost_per_round } => {
            let thin = thin_for(allowance, n, *cost_per_round, time_per_chain, secs_per_eval);
            diag.thin = thin;
            ctx.map_chains(|k| {
                let guard = BudgetedTarget::new(ctx.target, ctx.budget, u64::MAX, allowance, ctx.deadline);
                let bridge = MultiChartResidualBridge::new(&guard, charts.clone(), weights).expect("validated charts");
                let mut st = states[k].clone();
                let mut draws = Vec::with_capacity(n);
                let mut kept_charts = Vec::with_capacity(n);
                let mut swap_sum = vec![0.0; config.betas.len() - 1];
                let mut jump_sum = 0.0;
                let mut within_sum = 0.0;
                let mut n_chunks = 0usize;
                let mut chunk_idx = 0u64;
                while draws.len() < n {
                    let k_draws = (n - draws.len()).min(8);
                    let rounds = (k_draws * thin).next_multiple_of(2);
                    let Ok(run) = bridge.run_deo(&st, config, rounds, mix(ctx.cfg.seed, 40 + chunk_idx, k as u64)) else {
                        break;
                    };
                    chunk_idx += 1;
                    if guard.exhausted() {
                        break;
                    }
                    for (i, (x, ch)) in run.draws.iter().zip(&run.charts).enumerate() {
                        if (i + 1) % thin == 0 && draws.len() < n {
                            draws.push(x.clone());
                            kept_charts.push(*ch);
                        }
                    }
                    for (s, a) in swap_sum.iter_mut().zip(&run.swap_accept) {
                        *s += a;
                    }
                    jump_sum += run.jump_accept;
                    within_sum += run.within_move;
                    n_chunks += 1;
                    st = run.states;
                }
                let nc = n_chunks.max(1) as f64;
                ChainRun {
                    draws,
                    n_divergent: 0,
                    swap_accept: swap_sum.iter().map(|s| s / nc).collect(),
                    jump_accept: jump_sum / nc,
                    within_move: within_sum / nc,
                    charts: kept_charts,
                }
            })
        }
    }
}

// ------------------------------------------------------------------------------------------
// Entry points.
// ------------------------------------------------------------------------------------------

/// Fit a [`SotaPlan`] on at most `cfg.warmup_frac` of the budgets, charging `budget`.
pub fn fit_sota_plan(
    target: &dyn Target,
    cfg: &SotaRunConfig,
    budget: &EvalBudget,
    clock: &Stopwatch,
) -> SotaPlan {
    let frac = cfg.warmup_frac.clamp(0.05, 0.5);
    let ctx = Ctx {
        target,
        cfg,
        budget,
        warm_stop: budget.used() + (frac * budget.cap() as f64).floor() as u64,
        warm_deadline: clock.deadline(cfg.max_seconds.map(|s| s * frac)),
        deadline: clock.deadline(cfg.max_seconds),
        clock,
    };
    let mut diag = SotaDiagnostics {
        dim: target.dim(),
        max_evals: budget.cap(),
        requested_draws_per_chain: cfg.draws_per_chain,
        ..SotaDiagnostics::default()
    };
    let mut plan = fit(&ctx, &mut diag);
    if plan.diagnostics.kernel.is_none() {
        plan.diagnostics.kernel = Some(match plan.kernel {
            PlanKernel::Nuts { .. } => SotaKernel::WalnutsNuts,
            PlanKernel::Row { .. } => SotaKernel::RowMhmc,
            PlanKernel::Bridge { .. } => SotaKernel::MultiChartBridge,
        });
    }
    plan
}

/// Run the composed engine: warmup ([`fit_sota_plan`]), optional coupled certificate, then
/// `C` chains of up to `N` draws each, all in `theta` coordinates and never past
/// `cfg.max_evals` evaluations.
pub fn run_sota(target: &dyn Target, cfg: &SotaRunConfig) -> SotaRunOutput {
    run_sota_with_plan(target, cfg).0
}

/// Run once and retain the frozen plan for inspection. Only pre-fit abstentions
/// lack a plan.
pub fn run_sota_with_plan(
    target: &dyn Target,
    cfg: &SotaRunConfig,
) -> (SotaRunOutput, Option<SotaPlan>) {
    let clock = Stopwatch::start();
    let d = target.dim();
    let budget = EvalBudget::new(cfg.max_evals as u64);
    let base_diag = SotaDiagnostics {
        dim: d,
        max_evals: budget.cap(),
        requested_draws_per_chain: cfg.draws_per_chain,
        ..SotaDiagnostics::default()
    };
    if d == 0 || cfg.n_chains == 0 || cfg.draws_per_chain == 0 {
        return (
            SotaRunOutput::abstain("empty problem (dim, chains or draws is zero)", base_diag),
            None,
        );
    }
    // Two draws per chain need at least a handful of evaluations each.
    if cfg.max_evals < 4 * cfg.n_chains + 8 {
        return (
            SotaRunOutput::abstain(
                format!(
                    "budget of {} evaluations cannot produce 2 draws on {} chains",
                    cfg.max_evals, cfg.n_chains
                ),
                base_diag,
            ),
            None,
        );
    }
    let plan = fit_sota_plan(target, cfg, &budget, &clock);
    let output = run_fitted(target, cfg, &budget, &clock, &plan);
    (output, Some(plan))
}

fn run_fitted(
    target: &dyn Target,
    cfg: &SotaRunConfig,
    budget: &EvalBudget,
    clock: &Stopwatch,
    plan: &SotaPlan,
) -> SotaRunOutput {
    let d = target.dim();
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

    if cfg.require_coupled_burnin {
        let share = (budget.remaining() as f64 * 0.3) as u64;
        let guard = BudgetedTarget::new(target, budget, budget.used() + share, u64::MAX, ctx.deadline);
        let lt = latent_target(&guard, &plan.geometry);
        let pi0 = GaussianProposal::isotropic(vec![0.0; d], 1.0);
        let (eps, inv_mass) = match &plan.kernel {
            PlanKernel::Nuts { inv_mass, step_sizes, .. } => (
                step_sizes.iter().copied().fold(f64::INFINITY, f64::min),
                inv_mass.clone(),
            ),
            _ => (0.5 / (d as f64).powf(0.25), vec![1.0; d]),
        };
        let eps = if eps.is_finite() && eps > 0.0 { eps } else { 0.1 };
        let n_steps = ((1.5 / eps).ceil() as usize).clamp(1, 64);
        let n_pairs = cfg.n_chains.max(2);
        let per_iter = (2 * (n_steps + 1) * n_pairs) as u64;
        let max_iters = (share / per_iter.max(1)).max(2) as usize;
        let cert = certify_uncensored_coupled_burnin(
            &lt, &pi0, eps, n_steps, inv_mass, 1, n_pairs, max_iters, mix(cfg.seed, 50, 0), true,
        );
        let abstain = cert.abstain || guard.exhausted() && !cert.certified;
        diag.coupled = Some(cert);
        if abstain {
            diag.total_evals = budget.used();
            diag.total_seconds = clock.elapsed();
            return SotaRunOutput::abstain(
                "coupled burn-in not certified: censored pairs (no conditioning on tau <= cap)",
                diag,
            );
        }
    }

    let sampling_start = budget.used();
    let runs = sample_plan(&ctx, plan, secs_per_eval, &mut diag);
    diag.sampling_evals = budget.used() - sampling_start;
    diag.total_evals = budget.used();
    diag.total_seconds = clock.elapsed();
    diag.n_divergent = runs.iter().map(|r| r.n_divergent).sum();
    if let PlanKernel::Bridge { charts, .. } = &plan.kernel {
        let m = runs.first().map_or(0, |r| r.swap_accept.len());
        diag.bridge_swap_accept = (0..m)
            .map(|i| runs.iter().map(|r| r.swap_accept[i]).sum::<f64>() / runs.len() as f64)
            .collect();
        diag.bridge_jump_accept = runs.iter().map(|r| r.jump_accept).sum::<f64>() / runs.len() as f64;
        diag.bridge_within_move = runs.iter().map(|r| r.within_move).sum::<f64>() / runs.len() as f64;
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
        return SotaRunOutput::abstain(
            format!("budget exhausted after {n_out} draws per chain (< 2)"),
            diag,
        );
    }
    let chains: Vec<Vec<Vec<f64>>> = runs.into_iter().map(|r| r.draws.into_iter().take(n_out).collect()).collect();
    if chains.iter().flatten().flatten().any(|v| !v.is_finite()) {
        return SotaRunOutput::abstain("non-finite pushed-forward draw", diag);
    }
    diag.n_chains = chains.len();
    diag.draws_per_chain = n_out;
    SotaRunOutput {
        chains,
        log_weights: None,
        abstained: false,
        abstain_reason: None,
        diagnostics: diag,
    }
}
