//! `AutoHorizon-SPDMP`: Continuous-Time Sticky PDMP Event Engine.
//!
//! Implements:
//! - **1D Ray Taylor-Model Certified Thinning** ([`RayIntervalTarget`], [`RayTaylorOracle`]):
//!   evaluates 1D interval bounds along `x(t) + s * v` (`d_eff = 1`) for zero-violation
//!   [`LinearRateBound`]s without hand-derived rate bounds.
//! - **Exact Analytic Log-Barrier Simulation & Pole-Aware Horizons** (Bierkens §4.4,
//!   [`SparseCholeskyBarrierOracle`]): exact `t_pole = (x / |v|) * (1 - exp(-E / n))`
//!   for `-n log g(x)` barriers (zero magic `0.5` horizon constant).
//! - **State-Dependent Interacting Inclusion-Mask Sticky Zig-Zag** (Astra A5,
//!   [`ImplicitIsingLatticeOracle`]): exact face-flux-balanced release clocks
//!   `kappa_i(x_S)` with zero-alloc implicit lattice neighbor iterators scaling to `d = 10^6`
//!   in `< 64 MB` RAM.
//! - **Windowed Conservative-Parallel Sticky Zig-Zag** (Fable F3,
//!   [`run_windowed_parallel_sticky_zigzag`]): Lubachevsky lookahead window `[t, t + Delta]`,
//!   2-hop independent-set parallel resolution, online `Delta` throughput tuning, and
//!   **bit-identical** event sequence to [`run_sequential_sticky_zigzag`].
//! - **Global-Clock Sticky Bouncy Particle Sampler** ([`StickyBpsTarget`], [`run_sticky_bps`]):
//!   1 full gradient per reflection + `O(log d)` stick/unstick heap for dense spike-and-slab.

use numenomics_core::rng::{PhaseDomain, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub use numenomics_algo::cascade_pdmp::LinearRateBound;

use crate::enclosure::Interval;

const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

// ============================================================================
// Core Traits & Compact Indexed 4-ary Min-Heap
// ============================================================================

/// Kind of scheduled coordinate event.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum EventKind {
    /// Poisson reflection (or thinning check).
    Reflection = 0,
    /// Coordinate hits `x_i = 0` and sticks.
    HitZero = 1,
    /// Stuck coordinate unsticks from `x_i = 0`.
    Unstick = 2,
    /// Finite bound horizon expired; refresh bound without changing velocity.
    HorizonRefresh = 3,
}

impl EventKind {
    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Reflection,
            1 => Self::HitZero,
            2 => Self::Unstick,
            _ => Self::HorizonRefresh,
        }
    }
}

/// Read-only lazy view of the piecewise-linear trajectory at `t_now`.
#[derive(Debug)]
pub struct LazyCoordView<'a> {
    x: &'a [f64],
    v: &'a [f64],
    last_t: &'a [f64],
    t_now: f64,
}

impl LazyCoordView<'_> {
    /// Exact position `x_k(t_now) = x[k] + v[k] * (t_now - last_t[k])`.
    #[inline]
    #[must_use]
    pub fn pos(&self, coord: usize) -> f64 {
        self.x[coord] + self.v[coord] * (self.t_now - self.last_t[coord])
    }

    /// Current velocity `v[coord]`.
    #[inline]
    #[must_use]
    pub fn vel(&self, coord: usize) -> f64 {
        self.v[coord]
    }

    /// Current simulation clock `t_now`.
    #[inline]
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.t_now
    }

    /// Ambient dimension `d`.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.x.len()
    }
}

/// Compact 4-ary indexed min-heap using `u32` indices (`~17 bytes/coord` total).
#[derive(Clone, Debug)]
struct IndexedEventHeap {
    heap: Vec<u32>,
    pos: Vec<u32>,
    times: Vec<f64>,
    kinds: Vec<u8>,
}

impl IndexedEventHeap {
    fn new(dim: usize) -> Self {
        let mut heap = Vec::with_capacity(dim);
        let mut pos = Vec::with_capacity(dim);
        for i in 0..dim {
            #[allow(clippy::cast_possible_truncation)]
            let idx = i as u32;
            heap.push(idx);
            pos.push(idx);
        }
        Self {
            heap,
            pos,
            times: vec![f64::INFINITY; dim],
            kinds: vec![EventKind::Reflection as u8; dim],
        }
    }

    #[inline]
    fn peek(&self) -> Option<(usize, f64, EventKind)> {
        let &top = self.heap.first()?;
        let i = top as usize;
        Some((i, self.times[i], EventKind::from_u8(self.kinds[i])))
    }

    #[inline]
    fn time_of(&self, coord: usize) -> f64 {
        self.times[coord]
    }

    /// Read-only 4-ary heap DFS collecting all entries `(time, coord, kind)` with
    /// `time <= t_limit` without mutating the heap.
    ///
    /// Returns `true` if all matching entries were collected within `max_cands`, or `false`
    /// early if the window contains more than `max_cands` entries (signaling the caller to
    /// shrink `Delta`).
    fn collect_le_capped(
        &self,
        t_limit: f64,
        max_cands: usize,
        stack: &mut Vec<usize>,
        out: &mut Vec<(f64, usize, EventKind)>,
    ) -> bool {
        out.clear();
        stack.clear();
        let n = self.heap.len();
        if n == 0 {
            return true;
        }
        let root_c = self.heap[0] as usize;
        let root_t = self.times[root_c];
        if !root_t.is_finite() || root_t > t_limit {
            return true;
        }
        stack.push(0);
        while let Some(idx) = stack.pop() {
            let c = self.heap[idx] as usize;
            let tc = self.times[c];
            if tc <= t_limit {
                if out.len() >= max_cands {
                    return false;
                }
                out.push((tc, c, EventKind::from_u8(self.kinds[c])));
                let c0 = (idx << 2) + 1;
                let end = (c0 + 4).min(n);
                for child in c0..end {
                    let ch_c = self.heap[child] as usize;
                    if self.times[ch_c] <= t_limit {
                        stack.push(child);
                    }
                }
            }
        }
        true
    }

    #[inline]
    fn update(&mut self, coord: usize, new_time: f64, kind: EventKind) {
        let old_time = self.times[coord];
        self.times[coord] = new_time;
        self.kinds[coord] = kind as u8;
        let p = self.pos[coord] as usize;
        if new_time < old_time {
            self.sift_up(p);
        } else {
            self.sift_down(p);
        }
    }

    #[inline]
    fn less(&self, a: u32, b: u32) -> bool {
        let ta = self.times[a as usize];
        let tb = self.times[b as usize];
        ta < tb || (ta.to_bits() == tb.to_bits() && a < b)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn sift_up(&mut self, mut idx: usize) {
        let node = self.heap[idx];
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            let p_node = self.heap[parent];
            if self.less(node, p_node) {
                self.heap[idx] = p_node;
                self.pos[p_node as usize] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = node;
        self.pos[node as usize] = idx as u32;
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn sift_down(&mut self, mut idx: usize) {
        let n = self.heap.len();
        let node = self.heap[idx];
        loop {
            let c0 = (idx << 2) + 1;
            if c0 >= n {
                break;
            }
            let end = (c0 + 4).min(n);
            let mut best_idx = c0;
            let mut best_node = self.heap[c0];
            for c in (c0 + 1)..end {
                let cand = self.heap[c];
                if self.less(cand, best_node) {
                    best_node = cand;
                    best_idx = c;
                }
            }
            if self.less(best_node, node) {
                self.heap[idx] = best_node;
                self.pos[best_node as usize] = idx as u32;
                idx = best_idx;
            } else {
                break;
            }
        }
        self.heap[idx] = node;
        self.pos[node as usize] = idx as u32;
    }
}

/// Factor-graph oracle for `AutoHorizon-SPDMP`.
pub trait SpdmpOracle: Sync {
    /// Ambient state dimension `d`.
    fn dim(&self) -> usize;

    /// Zero-alloc neighbor visitor: invokes `f(m)` for every coordinate `m != coord`
    /// whose partial derivative or sticky rate depends on `coord`.
    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize));

    /// Partial derivative `\partial_{coord} U(x)` at `t_now`.
    fn partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        rng: &mut Substream,
    ) -> f64;

    /// Affine upper bound `LinearRateBound` and finite validity horizon `h > 0` for
    /// `max(0, v_{coord} * \partial_{coord} U(x + s * v))` over `s in [0, h]`.
    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
    ) -> (LinearRateBound, f64);

    /// State-dependent sticky unsticking parameter `kappa_i(x_{-i}) >= 0` (Astra A5).
    ///
    /// Exact face-flux balance uses unsticking rate `s_i * kappa_i(x_{-i})`.
    fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64;

    /// Preconditioned coordinate velocity magnitude `s_i > 0`. Defaults to `1.0`.
    fn velocity_scale(&self, _coord: usize) -> f64 {
        1.0
    }

    /// Optional exact analytic barrier event time for `-n * log g(x)` terms (Bierkens §4.4).
    ///
    /// Returns `Some(t_pole)` if a barrier term contributes an analytic Poisson clock.
    fn analytic_barrier_time(
        &self,
        _coord: usize,
        _state: &LazyCoordView<'_>,
        _exp1_draw: f64,
    ) -> Option<f64> {
        None
    }

    /// Instantaneous barrier rate contributed by [`Self::analytic_barrier_time`] at `t_now`.
    fn analytic_barrier_rate_lazy(&self, _coord: usize, _state: &LazyCoordView<'_>) -> f64 {
        0.0
    }

    /// Optional default initial state (e.g., positive diagonal for Cholesky factors).
    fn default_init(&self) -> Option<Vec<f64>> {
        None
    }

    /// Returns `true` when [`Self::sticky_rate_lazy`] is strictly independent of other
    /// coordinates (constant `kappa_i`), allowing the engine to skip memoryless rescheduling
    /// of stuck neighbors (`v_m == 0.0`) when a coordinate flips velocity.
    ///
    /// Defaults to `false` (conservative: always reschedules stuck neighbors for state-dependent
    /// sticky rates such as [`ImplicitIsingLatticeOracle`] with `ising_j != 0`).
    #[inline]
    fn has_constant_sticky_rate(&self) -> bool {
        false
    }

    /// Minimum independent-set size required before [`run_windowed_parallel_sticky_zigzag`]
    /// dispatches event evaluation to Rayon. Cheap `O(1)` oracles (e.g. lattice MRF/Ising)
    /// benefit from a high threshold to avoid thread-pool barrier overhead, whereas expensive
    /// interval/subsampled oracles (e.g. [`RayTaylorOracle`]) can lower this threshold.
    #[inline]
    fn parallel_eval_threshold(&self) -> usize {
        512
    }

    /// Optional oracle-specific specialized execution path for [`run_sequential_sticky_zigzag`]
    /// (`parallel = false`) and [`run_windowed_parallel_sticky_zigzag`] (`parallel = true`).
    fn run_specialized_spdmp(&self, _config: &SpdmpConfig, _parallel: bool) -> Option<SpdmpResult> {
        None
    }
}

// ============================================================================
// 1D Ray Taylor-Model Certified Thinning (`RayIntervalTarget`)
// ============================================================================

/// Target supplying 1D interval bounds along ray segments `x + s * v` (`d_eff = 1`).
pub trait RayIntervalTarget: Sync {
    /// Ambient dimension `d`.
    fn dim(&self) -> usize;

    /// Zero-alloc neighbor visitor.
    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize));

    /// Exact point partial derivative `\partial_{coord} U(x)`.
    fn partial_deriv_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64;

    /// Sound 1D interval enclosure of `\partial_{coord} U(x + s * v)` for `s in s_iv`.
    fn ray_partial_deriv_interval(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        s_iv: Interval,
    ) -> Option<Interval>;

    /// State-dependent sticky parameter `kappa_i(x_{-i}) >= 0`.
    fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64;

    /// Velocity scale `s_i > 0`.
    fn velocity_scale(&self, _coord: usize) -> f64 {
        1.0
    }

    /// Adaptive horizon `h > 0` for 1D ray bounding.
    fn ray_horizon(&self, _coord: usize, _state: &LazyCoordView<'_>) -> f64 {
        0.25
    }
}

/// Adapter turning any [`RayIntervalTarget`] into a certified [`SpdmpOracle`] with
/// zero-violation 1D ray Taylor-model thinning bounds.
#[derive(Clone, Debug)]
pub struct RayTaylorOracle<T> {
    /// Inner ray-interval target.
    pub inner: T,
}

impl<T> RayTaylorOracle<T> {
    /// Wrap a [`RayIntervalTarget`].
    #[must_use]
    pub const fn new(inner: T) -> Self {
        Self { inner }
    }
}

impl<T: RayIntervalTarget> SpdmpOracle for RayTaylorOracle<T> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize)) {
        self.inner.for_each_neighbor(coord, f);
    }

    fn partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        _rng: &mut Substream,
    ) -> f64 {
        self.inner.partial_deriv_lazy(coord, state)
    }

    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
    ) -> (LinearRateBound, f64) {
        let v_i = state.vel(coord);
        if v_i == 0.0 {
            return (LinearRateBound::constant(0.0), f64::INFINITY);
        }
        let h = self.inner.ray_horizon(coord, state).max(1e-6);
        let s_iv = Interval { lo: 0.0, hi: h };
        if let Some(g_iv) = self.inner.ray_partial_deriv_interval(coord, state, s_iv) {
            let rate_iv = Interval::point(v_i).mul(g_iv);
            let upper = rate_iv.hi.max(0.0);
            (LinearRateBound::constant(upper), h)
        } else {
            (LinearRateBound::constant(1e12), h * 0.25)
        }
    }

    fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
        self.inner.sticky_rate_lazy(coord, state)
    }

    fn velocity_scale(&self, coord: usize) -> f64 {
        self.inner.velocity_scale(coord)
    }

    #[inline]
    fn parallel_eval_threshold(&self) -> usize {
        32
    }
}

// ============================================================================
// Sticky Zig-Zag Configuration, Result & Sequential / Windowed-Parallel Engines
// ============================================================================

/// Configuration for [`run_sequential_sticky_zigzag`] and [`run_windowed_parallel_sticky_zigzag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpdmpConfig {
    /// Total simulated PDMP time `T > 0`.
    pub total_time: f64,
    /// Burn-in duration `T_burn in [0, total_time)`.
    pub burnin_time: f64,
    /// Hard cap on processed events.
    pub max_events: u64,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Whether to allocate and accumulate per-coordinate posterior moments.
    /// Set `false` for `d = 10^6` memory-constrained runs when only final state/counts are needed.
    pub track_moments: bool,
    /// Whether to record `(time, coord, EventKind as u8)` trace for verification tests.
    pub record_trace: bool,
    /// Initial lookahead window `Delta` for [`run_windowed_parallel_sticky_zigzag`].
    pub initial_window_delta: f64,
    /// Optional initial position vector.
    pub init_x: Option<Vec<f64>>,
    /// Optional initial velocity signs (`>= 0` -> `+s_i`, `< 0` -> `-s_i`).
    pub init_sign: Option<Vec<f64>>,
}

impl Default for SpdmpConfig {
    fn default() -> Self {
        Self {
            total_time: 100.0,
            burnin_time: 20.0,
            max_events: 50_000_000,
            seed: 42,
            track_moments: true,
            record_trace: false,
            initial_window_delta: 0.25,
            init_x: None,
            init_sign: None,
        }
    }
}

/// Output of Sticky Zig-Zag simulation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpdmpResult {
    /// Final state vector `x(T)`.
    pub final_x: Vec<f64>,
    /// Final velocity vector `v(T)`.
    pub final_v: Vec<f64>,
    /// Posterior inclusion probabilities `Pr(x_i != 0)` (empty if `track_moments == false`).
    pub inclusion_probs: Vec<f64>,
    /// Posterior means `E[x_i]` (empty if `track_moments == false`).
    pub posterior_means: Vec<f64>,
    /// Posterior second moments `E[x_i^2]` (empty if `track_moments == false`).
    pub posterior_second_moments: Vec<f64>,
    /// Final simulation clock reached (equals `simulated_time`; `< config.total_time` when
    /// `budget_exhausted == true`).
    pub final_time: f64,
    /// Actual simulated PDMP time reached (stops at the last processed event when `max_events`
    /// is exhausted rather than extrapolating).
    pub simulated_time: f64,
    /// Whether the event cap `config.max_events` was exhausted before reaching `config.total_time`.
    pub budget_exhausted: bool,
    /// Total heap events processed.
    pub n_events: u64,
    /// Accepted reflections.
    pub n_reflections: u64,
    /// Hit-zero stick events.
    pub n_sticks: u64,
    /// Unstick events.
    pub n_unsticks: u64,
    /// Horizon refresh events.
    pub n_horizon_refreshes: u64,
    /// Thinning bound violations (`lambda_actual > lambda_bound`; must be `0` for sound bounds).
    pub n_thinning_violations: u64,
    /// Final online-tuned window `Delta` (for windowed parallel runner).
    pub final_window_delta: f64,
    /// Optional event trace `(t, coord, kind_u8)`.
    pub event_trace: Vec<(f64, usize, u8)>,
}

struct EngineState {
    x: Vec<f64>,
    v: Vec<f64>,
    last_t: Vec<f64>,
    epochs: Vec<u64>,
    heap: IndexedEventHeap,
    sum_active_t: Vec<f64>,
    sum_x: Vec<f64>,
    sum_x2: Vec<f64>,
    track_moments: bool,
    burnin_time: f64,
    seed: u64,
    n_events: u64,
    n_reflections: u64,
    n_sticks: u64,
    n_unsticks: u64,
    n_horizon_refreshes: u64,
    n_thinning_violations: u64,
}

impl EngineState {
    fn new<O: SpdmpOracle>(oracle: &O, config: &SpdmpConfig) -> Self {
        let d = oracle.dim();
        let x = config
            .init_x
            .clone()
            .or_else(|| oracle.default_init())
            .unwrap_or_else(|| vec![0.0; d]);
        assert_eq!(x.len(), d, "init_x length mismatch");

        let zeros = vec![0.0_f64; d];
        let init_view = LazyCoordView {
            x: &x,
            v: &zeros,
            last_t: &zeros,
            t_now: 0.0,
        };
        let mut v = vec![0.0_f64; d];
        for i in 0..d {
            let s_i = oracle.velocity_scale(i);
            if x[i] == 0.0 && oracle.sticky_rate_lazy(i, &init_view) > 0.0 {
                v[i] = 0.0;
            } else if let Some(ref signs) = config.init_sign {
                v[i] = if signs[i] >= 0.0 { s_i } else { -s_i };
            } else {
                let c_u32 = u32::try_from(i).unwrap_or(u32::MAX);
                let mut rng = Substream::new(config.seed, PhaseDomain::Pilot, c_u32, 0);
                v[i] = if rng.uniform_f64() < 0.5 { s_i } else { -s_i };
            }
        }

        let (sum_active_t, sum_x, sum_x2) = if config.track_moments {
            (vec![0.0; d], vec![0.0; d], vec![0.0; d])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        Self {
            x,
            v,
            last_t: vec![0.0; d],
            epochs: vec![0; d],
            heap: IndexedEventHeap::new(d),
            sum_active_t,
            sum_x,
            sum_x2,
            track_moments: config.track_moments,
            burnin_time: config.burnin_time,
            seed: config.seed,
            n_events: 0,
            n_reflections: 0,
            n_sticks: 0,
            n_unsticks: 0,
            n_horizon_refreshes: 0,
            n_thinning_violations: 0,
        }
    }

    #[inline]
    fn sync_coord(&mut self, coord: usize, t_now: f64) {
        let t0 = self.last_t[coord];
        if t_now <= t0 {
            self.last_t[coord] = t_now;
            return;
        }
        let x0 = self.x[coord];
        let v0 = self.v[coord];
        let x1 = x0 + v0 * (t_now - t0);

        if self.track_moments && t_now > self.burnin_time {
            let ta = t0.max(self.burnin_time);
            let dt = t_now - ta;
            if dt > 0.0 {
                let xa = x0 + v0 * (ta - t0);
                if v0 != 0.0 || x0 != 0.0 {
                    self.sum_active_t[coord] += dt;
                }
                self.sum_x[coord] += dt * 0.5 * (xa + x1);
                self.sum_x2[coord] += (dt / 3.0) * (xa * xa + xa * x1 + x1 * x1);
            }
        }

        self.x[coord] = x1;
        self.last_t[coord] = t_now;
    }

    fn finish(
        mut self,
        simulated_time: f64,
        budget_exhausted: bool,
        final_delta: f64,
        trace: Vec<(f64, usize, u8)>,
    ) -> SpdmpResult {
        let d = self.x.len();
        for i in 0..d {
            self.sync_coord(i, simulated_time);
        }
        let eff_t = (simulated_time - self.burnin_time).max(1e-12);
        let (inclusion_probs, posterior_means, posterior_second_moments) = if self.track_moments {
            let inc = self.sum_active_t.iter().map(|&t| t / eff_t).collect();
            let mean = self.sum_x.iter().map(|&s| s / eff_t).collect();
            let m2 = self.sum_x2.iter().map(|&s| s / eff_t).collect();
            (inc, mean, m2)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        SpdmpResult {
            final_x: self.x,
            final_v: self.v,
            inclusion_probs,
            posterior_means,
            posterior_second_moments,
            final_time: simulated_time,
            simulated_time,
            budget_exhausted,
            n_events: self.n_events,
            n_reflections: self.n_reflections,
            n_sticks: self.n_sticks,
            n_unsticks: self.n_unsticks,
            n_horizon_refreshes: self.n_horizon_refreshes,
            n_thinning_violations: self.n_thinning_violations,
            final_window_delta: final_delta,
            event_trace: trace,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutcomeEffect {
    None,
    Reflected,
    Stuck,
    Unstuck,
    Refreshed,
}

#[derive(Clone, Copy, Debug)]
struct CoordEventOutcome {
    coord: usize,
    t_now: f64,
    kind: EventKind,
    new_x: f64,
    new_v: f64,
    effect: OutcomeEffect,
    violation: bool,
}

fn compute_next_event<O: SpdmpOracle>(
    oracle: &O,
    coord: usize,
    view: &LazyCoordView<'_>,
    rng: &mut Substream,
) -> (f64, EventKind, LinearRateBound) {
    let x_i = view.pos(coord);
    let v_i = view.vel(coord);
    let s_i = oracle.velocity_scale(coord);

    if v_i == 0.0 {
        let kappa = oracle.sticky_rate_lazy(coord, view);
        let rate = s_i * kappa;
        if rate > 0.0 && rate.is_finite() {
            let e = -rng.uniform_f64().ln();
            return (e / rate, EventKind::Unstick, LinearRateBound::constant(0.0));
        }
        return (
            f64::INFINITY,
            EventKind::Unstick,
            LinearRateBound::constant(0.0),
        );
    }

    // Time to hit zero if moving toward x = 0
    let t_zero = if (x_i > 0.0 && v_i < 0.0) || (x_i < 0.0 && v_i > 0.0) {
        let tz = -x_i / v_i;
        if tz > 0.0 { tz } else { f64::INFINITY }
    } else {
        f64::INFINITY
    };

    let (bound, horizon) = oracle.event_bound_and_horizon_lazy(coord, view);
    let e_nonbarrier = -rng.uniform_f64().ln();
    let t_nonbarrier = bound.sample_time(e_nonbarrier);

    let e_barrier = -rng.uniform_f64().ln();
    let t_barrier = oracle
        .analytic_barrier_time(coord, view, e_barrier)
        .unwrap_or(f64::INFINITY);

    let t_refl = t_nonbarrier.min(t_barrier);
    let mut best_t = t_refl;
    let mut kind = EventKind::Reflection;

    if horizon < best_t {
        best_t = horizon;
        kind = EventKind::HorizonRefresh;
    }
    if t_zero <= best_t {
        best_t = t_zero;
        kind = EventKind::HitZero;
    }

    (best_t, kind, bound)
}

fn evaluate_non_reflection_event<O: SpdmpOracle>(
    oracle: &O,
    coord: usize,
    t_now: f64,
    kind: EventKind,
    view: &LazyCoordView<'_>,
    seed: u64,
    epoch: u64,
) -> CoordEventOutcome {
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Production,
        u32::try_from(coord).unwrap_or(u32::MAX),
        epoch,
    );
    let x_now = view.pos(coord);
    let v_now = view.vel(coord);
    let s_i = oracle.velocity_scale(coord);

    match kind {
        EventKind::HitZero => {
            let kappa = oracle.sticky_rate_lazy(coord, view);
            if kappa > 0.0 {
                CoordEventOutcome {
                    coord,
                    t_now,
                    kind,
                    new_x: 0.0,
                    new_v: 0.0,
                    effect: OutcomeEffect::Stuck,
                    violation: false,
                }
            } else {
                CoordEventOutcome {
                    coord,
                    t_now,
                    kind,
                    new_x: 0.0,
                    new_v: v_now,
                    effect: OutcomeEffect::None,
                    violation: false,
                }
            }
        }
        EventKind::Unstick => {
            let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
            CoordEventOutcome {
                coord,
                t_now,
                kind,
                new_x: 0.0,
                new_v: sign * s_i,
                effect: OutcomeEffect::Unstuck,
                violation: false,
            }
        }
        EventKind::HorizonRefresh | EventKind::Reflection => CoordEventOutcome {
            coord,
            t_now,
            kind,
            new_x: x_now,
            new_v: v_now,
            effect: OutcomeEffect::Refreshed,
            violation: false,
        },
    }
}

/// Evaluate reflection thinning using the exact stored `LinearRateBound` from scheduling time.
#[allow(clippy::too_many_arguments)]
fn evaluate_coord_event_with_bound<O: SpdmpOracle>(
    oracle: &O,
    coord: usize,
    t_now: f64,
    kind: EventKind,
    view: &LazyCoordView<'_>,
    seed: u64,
    epoch: u64,
    scheduled_bound: LinearRateBound,
    scheduled_t: f64,
) -> CoordEventOutcome {
    if kind != EventKind::Reflection {
        return evaluate_non_reflection_event(oracle, coord, t_now, kind, view, seed, epoch);
    }
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Production,
        u32::try_from(coord).unwrap_or(u32::MAX),
        epoch,
    );
    let x_now = view.pos(coord);
    let v_now = view.vel(coord);
    let g_hat = oracle.partial_deriv_lazy(coord, view, &mut rng);
    let actual_rate = (v_now * g_hat).max(0.0);

    let elapsed = (t_now - scheduled_t).max(0.0);
    let upper_rate = scheduled_bound.eval(elapsed) + oracle.analytic_barrier_rate_lazy(coord, view);

    let violation = actual_rate > upper_rate * (1.0 + 1e-12) + 1e-12;
    let denom = upper_rate.max(actual_rate);
    let u = rng.uniform_f64();
    let accepted = actual_rate > 0.0 && u * denom <= actual_rate;

    CoordEventOutcome {
        coord,
        t_now,
        kind,
        new_x: x_now,
        new_v: if accepted { -v_now } else { v_now },
        effect: if accepted {
            OutcomeEffect::Reflected
        } else {
            OutcomeEffect::None
        },
        violation,
    }
}

/// Run Sequential Sticky Zig-Zag (`AutoHorizon-SPDMP`).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_sequential_sticky_zigzag<O: SpdmpOracle>(
    oracle: &O,
    config: &SpdmpConfig,
) -> SpdmpResult {
    if let Some(specialized) = oracle.run_specialized_spdmp(config, false) {
        return specialized;
    }

    let d = oracle.dim();
    let mut state = EngineState::new(oracle, config);
    let mut sched_bounds = vec![LinearRateBound::constant(0.0); d];
    let mut sched_t = vec![0.0_f64; d];
    let mut trace = Vec::new();
    let const_kappa = oracle.has_constant_sticky_rate();

    for i in 0..d {
        let ep = state.epochs[i];
        state.epochs[i] = ep + 1;
        let mut rng = Substream::new(
            config.seed,
            PhaseDomain::Production,
            u32::try_from(i).unwrap_or(u32::MAX),
            ep,
        );
        let view = LazyCoordView {
            x: &state.x,
            v: &state.v,
            last_t: &state.last_t,
            t_now: 0.0,
        };
        let (rel_t, kind, bound) = compute_next_event(oracle, i, &view, &mut rng);
        sched_bounds[i] = bound;
        sched_t[i] = 0.0;
        state.heap.update(i, rel_t, kind);
    }

    let mut neighbors_buf = Vec::with_capacity(16);
    let mut last_event_time = 0.0_f64;
    let mut reached_total_time = false;

    while state.n_events < config.max_events {
        let Some((coord, t_ev, kind)) = state.heap.peek() else {
            reached_total_time = true;
            break;
        };
        if !t_ev.is_finite() || t_ev > config.total_time {
            reached_total_time = true;
            break;
        }

        last_event_time = t_ev;
        state.n_events += 1;
        if config.record_trace {
            trace.push((t_ev, coord, kind as u8));
        }

        let ep = state.epochs[coord];
        state.epochs[coord] = ep + 1;
        let view = LazyCoordView {
            x: &state.x,
            v: &state.v,
            last_t: &state.last_t,
            t_now: t_ev,
        };
        let outcome = evaluate_coord_event_with_bound(
            oracle,
            coord,
            t_ev,
            kind,
            &view,
            config.seed,
            ep,
            sched_bounds[coord],
            sched_t[coord],
        );

        state.sync_coord(coord, t_ev);
        state.x[coord] = outcome.new_x;
        state.v[coord] = outcome.new_v;
        match outcome.effect {
            OutcomeEffect::Reflected => state.n_reflections += 1,
            OutcomeEffect::Stuck => state.n_sticks += 1,
            OutcomeEffect::Unstuck => state.n_unsticks += 1,
            OutcomeEffect::Refreshed => state.n_horizon_refreshes += 1,
            OutcomeEffect::None => {}
        }
        if outcome.violation {
            state.n_thinning_violations += 1;
        }

        if matches!(
            outcome.effect,
            OutcomeEffect::Reflected | OutcomeEffect::Stuck | OutcomeEffect::Unstuck
        ) {
            neighbors_buf.clear();
            oracle.for_each_neighbor(coord, &mut |m| {
                if m != coord {
                    neighbors_buf.push(m);
                }
            });
            neighbors_buf.sort_unstable();
            neighbors_buf.dedup();

            // Sync coord + 1-hop neighbors to t_ev
            for &m in &neighbors_buf {
                if state.v[m] != 0.0 || state.x[m] != 0.0 {
                    state.sync_coord(m, t_ev);
                }
            }
            // Reschedule coord and all affected 1-hop neighbors (skip stuck neighbors iff kappa is constant)
            reschedule_with_bound(
                oracle,
                &mut state,
                &mut sched_bounds,
                &mut sched_t,
                coord,
                t_ev,
            );
            for &m in &neighbors_buf {
                if const_kappa && state.v[m] == 0.0 {
                    continue;
                }
                reschedule_with_bound(oracle, &mut state, &mut sched_bounds, &mut sched_t, m, t_ev);
            }
        } else {
            reschedule_with_bound(
                oracle,
                &mut state,
                &mut sched_bounds,
                &mut sched_t,
                coord,
                t_ev,
            );
        }
    }

    let budget_exhausted = !reached_total_time;
    let simulated_time = if budget_exhausted {
        last_event_time
    } else {
        config.total_time
    };
    state.finish(simulated_time, budget_exhausted, 0.0, trace)
}

#[inline]
fn reschedule_with_bound<O: SpdmpOracle>(
    oracle: &O,
    state: &mut EngineState,
    sched_bounds: &mut [LinearRateBound],
    sched_t: &mut [f64],
    coord: usize,
    t_now: f64,
) {
    let ep = state.epochs[coord];
    state.epochs[coord] = ep + 1;
    let mut rng = Substream::new(
        state.seed,
        PhaseDomain::Production,
        u32::try_from(coord).unwrap_or(u32::MAX),
        ep,
    );
    let view = LazyCoordView {
        x: &state.x,
        v: &state.v,
        last_t: &state.last_t,
        t_now,
    };
    let (rel_t, kind, bound) = compute_next_event(oracle, coord, &view, &mut rng);
    sched_bounds[coord] = bound;
    sched_t[coord] = t_now;
    let abs_t = if rel_t.is_finite() {
        t_now + rel_t
    } else {
        f64::INFINITY
    };
    state.heap.update(coord, abs_t, kind);
}

/// Run Windowed Conservative-Parallel Sticky Zig-Zag (Fable F3).
///
/// Uses Lubachevsky lookahead window `[t, t + Delta]`, 2-hop independent-set parallel
/// resolution, online `Delta` throughput tuning, and per-coordinate `Philox4x32` epochs,
/// producing an event sequence **bit-identical** to [`run_sequential_sticky_zigzag`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_windowed_parallel_sticky_zigzag<O: SpdmpOracle>(
    oracle: &O,
    config: &SpdmpConfig,
) -> SpdmpResult {
    const MIN_WINDOW_DELTA: f64 = 1e-9;

    if let Some(specialized) = oracle.run_specialized_spdmp(config, true) {
        return specialized;
    }

    let par_threshold = oracle.parallel_eval_threshold().max(1);
    let max_window_cands: usize = if par_threshold <= 64 { 128 } else { 16 };

    let d = oracle.dim();
    let mut state = EngineState::new(oracle, config);
    let mut sched_bounds = vec![LinearRateBound::constant(0.0); d];
    let mut sched_t = vec![0.0_f64; d];
    let mut trace = Vec::new();
    let const_kappa = oracle.has_constant_sticky_rate();

    for i in 0..d {
        let ep = state.epochs[i];
        state.epochs[i] = ep + 1;
        let mut rng = Substream::new(
            config.seed,
            PhaseDomain::Production,
            u32::try_from(i).unwrap_or(u32::MAX),
            ep,
        );
        let view = LazyCoordView {
            x: &state.x,
            v: &state.v,
            last_t: &state.last_t,
            t_now: 0.0,
        };
        let (rel_t, kind, bound) = compute_next_event(oracle, i, &view, &mut rng);
        sched_bounds[i] = bound;
        sched_t[i] = 0.0;
        state.heap.update(i, rel_t, kind);
    }

    let mut delta = config.initial_window_delta.clamp(MIN_WINDOW_DELTA, 10.0);
    let mut blocked = vec![false; d];
    let mut blocked_list: Vec<usize> = Vec::with_capacity(64);

    // Hoisted scratch buffers (zero per-round heap allocations)
    let mut candidates: Vec<(f64, usize, EventKind)> = Vec::with_capacity(max_window_cands);
    let mut dfs_stack: Vec<usize> = Vec::with_capacity(max_window_cands * 2);
    let mut ind_set: Vec<(f64, usize, EventKind, u64)> = Vec::with_capacity(max_window_cands);
    let mut outcomes: Vec<CoordEventOutcome> = Vec::with_capacity(max_window_cands);
    let mut neighbors_buf: Vec<usize> = Vec::with_capacity(16);

    let mut last_event_time = 0.0_f64;
    let mut reached_total_time = false;

    while state.n_events < config.max_events {
        let Some((root_c, t_min, root_k)) = state.heap.peek() else {
            reached_total_time = true;
            break;
        };
        if !t_min.is_finite() || t_min > config.total_time {
            reached_total_time = true;
            break;
        }

        // Read-only 4-ary heap DFS over [t_min, t_min + delta] (zero heap pop/re-push churn).
        // If delta covers > max_window_cands events, shrink delta immediately before sorting.
        let mut t_win_end = (t_min + delta).min(config.total_time);
        while !state.heap.collect_le_capped(
            t_win_end,
            max_window_cands,
            &mut dfs_stack,
            &mut candidates,
        ) {
            if delta <= MIN_WINDOW_DELTA {
                candidates.clear();
                candidates.push((t_min, root_c, root_k));
                break;
            }
            delta = (delta * 0.5).max(MIN_WINDOW_DELTA);
            t_win_end = (t_min + delta).min(config.total_time);
        }

        ind_set.clear();
        if candidates.len() == 1 {
            // Fast path: the single heap minimum is trivially a 2-hop independent global minimum.
            let (tc, c, kc) = candidates[0];
            let ep = state.epochs[c];
            state.epochs[c] = ep + 1;
            ind_set.push((tc, c, kc, ep));
        } else {
            // Sort candidates in strict (t, coord) order
            candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            // Select 2-hop independent set of local minima:
            // A candidate (t_c, c) is causally safe if no neighbor m in N(c) has t_m < t_c (or equal with m < c).
            // Furthermore, to guarantee bit-identity with sequential execution, no two selected
            // coordinates may be in each other's 1-hop neighborhoods or share a neighbor.
            blocked_list.clear();

            for &(tc, c, kc) in &candidates {
                if state.n_events + (ind_set.len() as u64) >= config.max_events {
                    break;
                }
                if blocked[c] {
                    continue;
                }
                let mut is_local_min = true;
                oracle.for_each_neighbor(c, &mut |m| {
                    if m != c {
                        let tm = state.heap.time_of(m);
                        if tm < tc || (tm.to_bits() == tc.to_bits() && m < c) {
                            is_local_min = false;
                        }
                        if blocked[m] {
                            is_local_min = false;
                        }
                    }
                });
                if !is_local_min {
                    continue;
                }

                // Accept c into 2-hop independent set and mark {c} U N(c) as blocked for this round
                let ep = state.epochs[c];
                state.epochs[c] = ep + 1;
                ind_set.push((tc, c, kc, ep));
                blocked[c] = true;
                blocked_list.push(c);
                oracle.for_each_neighbor(c, &mut |m| {
                    if !blocked[m] {
                        blocked[m] = true;
                        blocked_list.push(m);
                    }
                });
            }

            for &b in &blocked_list {
                blocked[b] = false;
            }
        }

        if ind_set.is_empty() {
            break;
        }

        // Evaluate all events in `ind_set` (pure read-only on `state`); gate Rayon dispatch by
        // `oracle.parallel_eval_threshold()` so cheap oracles avoid thread-pool barrier overhead.
        let eval_one = |&(tc, c, kc, ep): &(f64, usize, EventKind, u64)| -> CoordEventOutcome {
            let view = LazyCoordView {
                x: &state.x,
                v: &state.v,
                last_t: &state.last_t,
                t_now: tc,
            };
            evaluate_coord_event_with_bound(
                oracle,
                c,
                tc,
                kc,
                &view,
                config.seed,
                ep,
                sched_bounds[c],
                sched_t[c],
            )
        };

        outcomes.clear();
        #[cfg(feature = "parallel")]
        if ind_set.len() >= par_threshold {
            outcomes.par_extend(ind_set.par_iter().map(eval_one));
        } else {
            outcomes.extend(ind_set.iter().map(eval_one));
        }
        #[cfg(not(feature = "parallel"))]
        {
            outcomes.extend(ind_set.iter().map(eval_one));
        }

        // Commit outcomes in deterministic (t, coord) order ONLY while each outcome
        // remains the true global heap minimum (guaranteeing 100% bit-identity with sequential).
        let mut t_last_ev = t_min;
        let mut committed = 0_usize;
        for (idx, &outcome) in outcomes.iter().enumerate() {
            let Some((top_c, top_t, _)) = state.heap.peek() else {
                break;
            };
            if top_c != outcome.coord || top_t.to_bits() != outcome.t_now.to_bits() {
                for rem in &outcomes[idx..] {
                    state.epochs[rem.coord] -= 1;
                }
                break;
            }
            committed += 1;
            let coord = outcome.coord;
            let t_ev = outcome.t_now;
            t_last_ev = t_ev;
            last_event_time = t_ev;
            state.n_events += 1;
            if config.record_trace {
                trace.push((t_ev, coord, outcome.kind as u8));
            }

            state.sync_coord(coord, t_ev);
            state.x[coord] = outcome.new_x;
            state.v[coord] = outcome.new_v;
            match outcome.effect {
                OutcomeEffect::Reflected => state.n_reflections += 1,
                OutcomeEffect::Stuck => state.n_sticks += 1,
                OutcomeEffect::Unstuck => state.n_unsticks += 1,
                OutcomeEffect::Refreshed => state.n_horizon_refreshes += 1,
                OutcomeEffect::None => {}
            }
            if outcome.violation {
                state.n_thinning_violations += 1;
            }

            if matches!(
                outcome.effect,
                OutcomeEffect::Reflected | OutcomeEffect::Stuck | OutcomeEffect::Unstuck
            ) {
                neighbors_buf.clear();
                oracle.for_each_neighbor(coord, &mut |m| {
                    if m != coord {
                        neighbors_buf.push(m);
                    }
                });
                neighbors_buf.sort_unstable();
                neighbors_buf.dedup();
                for &m in &neighbors_buf {
                    if state.v[m] != 0.0 || state.x[m] != 0.0 {
                        state.sync_coord(m, t_ev);
                    }
                }
                reschedule_with_bound(
                    oracle,
                    &mut state,
                    &mut sched_bounds,
                    &mut sched_t,
                    coord,
                    t_ev,
                );
                for &m in &neighbors_buf {
                    if const_kappa && state.v[m] == 0.0 {
                        continue;
                    }
                    reschedule_with_bound(
                        oracle,
                        &mut state,
                        &mut sched_bounds,
                        &mut sched_t,
                        m,
                        t_ev,
                    );
                }
            } else {
                reschedule_with_bound(
                    oracle,
                    &mut state,
                    &mut sched_bounds,
                    &mut sched_t,
                    coord,
                    t_ev,
                );
            }
        }

        // Online Delta throughput tuning
        if committed == outcomes.len() && committed >= 4 && candidates.len() < max_window_cands / 2
        {
            delta = (delta * 1.15).min(10.0);
        } else if committed < outcomes.len() {
            let span = (t_last_ev - t_min).max(MIN_WINDOW_DELTA);
            delta = span.max(delta * 0.25).clamp(MIN_WINDOW_DELTA, 10.0);
        } else if committed <= 1 && candidates.len() <= 2 {
            delta = (delta * 1.25).min(10.0);
        }
    }

    let budget_exhausted = !reached_total_time;
    let simulated_time = if budget_exhausted {
        last_event_time
    } else {
        config.total_time
    };
    state.finish(simulated_time, budget_exhausted, delta, trace)
}

// ============================================================================
// Implicit-Neighbor Ising-Mask Spike-and-Slab 2D Lattice Oracle (Astra A5)
// ============================================================================

/// Zero-alloc implicit 2D lattice oracle with Ising binary inclusion mask and Gaussian slab:
/// ```text
/// U(x) = 0.5 * slab_prec * sum_i (x_i - obs_mean_i)^2
///      + 0.5 * slab_coupling * sum_{(i,j) in E} (x_i - x_j)^2
/// kappa_i(x_{-i}) = kappa_0 * exp(ising_h + ising_j * sum_{j in N(i)} I(x_j != 0))
/// ```
/// Scales to `d = 10^6` (`1000 x 1000`) in `< 64 MB` RAM!
#[derive(Clone, Debug)]
pub struct ImplicitIsingLatticeOracle {
    /// Grid rows.
    pub rows: usize,
    /// Grid columns.
    pub cols: usize,
    /// Diagonal slab precision `tau > 0`.
    pub slab_prec: f64,
    /// Pairwise slab coupling `beta >= 0` on 4-neighbor edges.
    pub slab_coupling: f64,
    /// Optional observations `obs_mean` (if empty, treated as `0.0`).
    pub obs_mean: Vec<f64>,
    /// Base sticky parameter `kappa_0 >= 0`.
    pub kappa_0: f64,
    /// Ising external field `h` on `gamma_i = I(x_i != 0)`.
    pub ising_h: f64,
    /// Ising coupling `J` on `gamma_i * gamma_j` for adjacent pairs `(i, j)`.
    pub ising_j: f64,
    /// Scalar fallback velocity scale `s > 0` (used when `per_coord_vel_scale` is empty).
    pub vel_scale: f64,
    /// Optional per-coordinate velocity scales `s_i > 0` (e.g., `1 / sqrt(tau + beta * deg(i))`).
    /// Exact Ising spike-and-slab stationarity is invariant to arbitrary `s_i > 0`
    /// (Lean `Spdmp.ising_face_flux_balance_engine`).
    pub per_coord_vel_scale: Vec<f64>,
}

impl ImplicitIsingLatticeOracle {
    /// Construct a homogeneous 2D Ising-mask spike-and-slab lattice oracle.
    #[must_use]
    pub fn new(
        rows: usize,
        cols: usize,
        slab_prec: f64,
        slab_coupling: f64,
        kappa_0: f64,
        ising_h: f64,
        ising_j: f64,
    ) -> Self {
        Self {
            rows,
            cols,
            slab_prec,
            slab_coupling,
            obs_mean: Vec::new(),
            kappa_0,
            ising_h,
            ising_j,
            vel_scale: 1.0,
            per_coord_vel_scale: Vec::new(),
        }
    }

    /// Attach explicit per-coordinate velocity scales `s_i > 0` (must have length `rows * cols`).
    #[must_use]
    pub fn with_per_coord_vel_scale(mut self, scales: Vec<f64>) -> Self {
        self.per_coord_vel_scale = scales;
        self
    }

    /// Enable diagonal curvature preconditioning `s_i = 1 / sqrt(slab_prec + slab_coupling * deg(i))`
    /// to equalize coordinate crossing times while preserving exact Ising invariance.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn with_curvature_preconditioning(mut self) -> Self {
        let d = self.rows * self.cols;
        let mut scales = Vec::with_capacity(d);
        for coord in 0..d {
            let mut deg = 0.0_f64;
            self.for_each_neighbor(coord, &mut |_| deg += 1.0);
            let local_prec = (self.slab_prec + self.slab_coupling * deg).max(1e-12);
            scales.push(1.0 / local_prec.sqrt());
        }
        self.per_coord_vel_scale = scales;
        self
    }
}

impl SpdmpOracle for ImplicitIsingLatticeOracle {
    #[inline]
    fn dim(&self) -> usize {
        self.rows * self.cols
    }

    #[inline]
    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize)) {
        let r = coord / self.cols;
        let c = coord % self.cols;
        if r > 0 {
            f(coord - self.cols);
        }
        if r + 1 < self.rows {
            f(coord + self.cols);
        }
        if c > 0 {
            f(coord - 1);
        }
        if c + 1 < self.cols {
            f(coord + 1);
        }
    }

    fn partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        _rng: &mut Substream,
    ) -> f64 {
        let xi = state.pos(coord);
        let mu = self.obs_mean.get(coord).copied().unwrap_or(0.0);
        let mut g = self.slab_prec * (xi - mu);
        if self.slab_coupling != 0.0 {
            let mut diff_sum = 0.0;
            self.for_each_neighbor(coord, &mut |m| {
                diff_sum += xi - state.pos(m);
            });
            g += self.slab_coupling * diff_sum;
        }
        g
    }

    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
    ) -> (LinearRateBound, f64) {
        let xi = state.pos(coord);
        let vi = state.vel(coord);
        if vi == 0.0 {
            return (LinearRateBound::constant(0.0), f64::INFINITY);
        }
        let mu = self.obs_mean.get(coord).copied().unwrap_or(0.0);
        let mut a = vi * self.slab_prec * (xi - mu);
        let mut b = vi * vi * self.slab_prec;
        if self.slab_coupling != 0.0 {
            let mut deg = 0.0;
            let mut sum_neighbor_x = 0.0;
            let mut sum_neighbor_v = 0.0;
            self.for_each_neighbor(coord, &mut |m| {
                deg += 1.0;
                sum_neighbor_x += state.pos(m);
                sum_neighbor_v += state.vel(m);
            });
            a += vi * self.slab_coupling * (deg * xi - sum_neighbor_x);
            b += vi * self.slab_coupling * (deg * vi - sum_neighbor_v);
        }
        (LinearRateBound::new(a, b), f64::INFINITY)
    }

    fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
        if self.kappa_0 <= 0.0 {
            return 0.0;
        }
        let mut active_neighbors = 0.0;
        self.for_each_neighbor(coord, &mut |m| {
            if state.pos(m) != 0.0 || state.vel(m) != 0.0 {
                active_neighbors += 1.0;
            }
        });
        self.kappa_0 * (self.ising_h + self.ising_j * active_neighbors).exp()
    }

    fn velocity_scale(&self, coord: usize) -> f64 {
        self.per_coord_vel_scale
            .get(coord)
            .copied()
            .unwrap_or(self.vel_scale)
    }

    #[inline]
    fn has_constant_sticky_rate(&self) -> bool {
        self.ising_j == 0.0 || self.kappa_0 <= 0.0
    }
}

/// Ising-mask spike-and-slab Sticky PDMP oracle on an **arbitrary undirected sparse graph**
/// `G = (V, E)` with per-coordinate diagonal precision `tau_i` and per-coordinate curvature
/// preconditioning velocity scales `s_i > 0` (Lean `Spdmp.ising_face_flux_balance_engine`).
#[derive(Clone, Debug)]
pub struct SparseGraphIsingOracle {
    /// Undirected adjacency lists `adjacency[i]` = neighbors of vertex `i` (no self-loops).
    pub adjacency: Vec<Vec<usize>>,
    /// Per-coordinate diagonal slab precision `tau_i > 0`.
    pub slab_prec: Vec<f64>,
    /// Pairwise slab coupling `beta >= 0` on graph edges `(i, j) in E`.
    pub slab_coupling: f64,
    /// Optional per-coordinate slab means `obs_mean_i` (default `0.0` if empty).
    pub obs_mean: Vec<f64>,
    /// Base sticky parameter `kappa_0 >= 0`.
    pub kappa_0: f64,
    /// Ising external field `h` on `gamma_i = I(x_i != 0)`.
    pub ising_h: f64,
    /// Ising coupling `J` on `gamma_i * gamma_j` for `(i, j) in E`.
    pub ising_j: f64,
    /// Per-coordinate velocity scales `s_i > 0` (default `1.0`).
    pub vel_scales: Vec<f64>,
}

impl SparseGraphIsingOracle {
    /// Construct a sparse-graph Ising spike-and-slab oracle with uniform `slab_prec` and
    /// unit velocity scales `s_i = 1.0`.
    #[must_use]
    pub fn new(
        adjacency: Vec<Vec<usize>>,
        slab_prec: f64,
        slab_coupling: f64,
        kappa_0: f64,
        ising_h: f64,
        ising_j: f64,
    ) -> Self {
        let d = adjacency.len();
        Self {
            adjacency,
            slab_prec: vec![slab_prec; d],
            slab_coupling,
            obs_mean: Vec::new(),
            kappa_0,
            ising_h,
            ising_j,
            vel_scales: vec![1.0; d],
        }
    }

    /// Set explicit per-coordinate velocity scales `s_i > 0`.
    #[must_use]
    pub fn with_vel_scales(mut self, vel_scales: Vec<f64>) -> Self {
        self.vel_scales = vel_scales;
        self
    }

    /// Enable diagonal curvature preconditioning `s_i = 1 / sqrt(tau_i + beta * deg(i))`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn with_curvature_preconditioning(mut self) -> Self {
        self.vel_scales = self
            .adjacency
            .iter()
            .enumerate()
            .map(|(i, nbrs)| {
                let tau_i = self.slab_prec.get(i).copied().unwrap_or(1.0);
                let local_prec = (tau_i + self.slab_coupling * (nbrs.len() as f64)).max(1e-12);
                1.0 / local_prec.sqrt()
            })
            .collect();
        self
    }
}

impl SpdmpOracle for SparseGraphIsingOracle {
    #[inline]
    fn dim(&self) -> usize {
        self.adjacency.len()
    }

    #[inline]
    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize)) {
        if let Some(nbrs) = self.adjacency.get(coord) {
            for &m in nbrs {
                f(m);
            }
        }
    }

    fn partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        _rng: &mut Substream,
    ) -> f64 {
        let xi = state.pos(coord);
        let mu = self.obs_mean.get(coord).copied().unwrap_or(0.0);
        let tau_i = self.slab_prec.get(coord).copied().unwrap_or(1.0);
        let mut g = tau_i * (xi - mu);
        if self.slab_coupling != 0.0 {
            let mut diff_sum = 0.0;
            self.for_each_neighbor(coord, &mut |m| {
                diff_sum += xi - state.pos(m);
            });
            g += self.slab_coupling * diff_sum;
        }
        g
    }

    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
    ) -> (LinearRateBound, f64) {
        let xi = state.pos(coord);
        let vi = state.vel(coord);
        if vi == 0.0 {
            return (LinearRateBound::constant(0.0), f64::INFINITY);
        }
        let mu = self.obs_mean.get(coord).copied().unwrap_or(0.0);
        let tau_i = self.slab_prec.get(coord).copied().unwrap_or(1.0);
        let mut a = vi * tau_i * (xi - mu);
        let mut b = vi * vi * tau_i;
        if self.slab_coupling != 0.0 {
            let mut deg = 0.0;
            let mut sum_neighbor_x = 0.0;
            let mut sum_neighbor_v = 0.0;
            self.for_each_neighbor(coord, &mut |m| {
                deg += 1.0;
                sum_neighbor_x += state.pos(m);
                sum_neighbor_v += state.vel(m);
            });
            a += vi * self.slab_coupling * (deg * xi - sum_neighbor_x);
            b += vi * self.slab_coupling * (deg * vi - sum_neighbor_v);
        }
        (LinearRateBound::new(a, b), f64::INFINITY)
    }

    fn sticky_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
        if self.kappa_0 <= 0.0 {
            return 0.0;
        }
        let mut active_neighbors = 0.0;
        self.for_each_neighbor(coord, &mut |m| {
            if state.pos(m) != 0.0 || state.vel(m) != 0.0 {
                active_neighbors += 1.0;
            }
        });
        self.kappa_0 * (self.ising_h + self.ising_j * active_neighbors).exp()
    }

    fn velocity_scale(&self, coord: usize) -> f64 {
        self.vel_scales.get(coord).copied().unwrap_or(1.0)
    }

    #[inline]
    fn has_constant_sticky_rate(&self) -> bool {
        self.ising_j == 0.0 || self.kappa_0 <= 0.0
    }
}

// ============================================================================
// Exact Analytic Log-Barrier Sparse Cholesky Oracle (Bierkens §4.4)
// ============================================================================

/// Sparse/lower-triangular Cholesky precision oracle `Omega = L L^T` with exact
/// analytic log-barrier event simulation for `-n * log L_{ii}` (zero magic `0.5` horizon).
#[derive(Clone, Debug)]
pub struct SparseCholeskyBarrierOracle {
    /// Matrix dimension `p`.
    pub p: usize,
    /// Number of observations `n_obs`.
    pub n_obs: f64,
    /// Empirical scatter matrix `S = Y^T Y` (`p x p` row-major).
    pub scatter: Vec<f64>,
    /// Gaussian prior precision on Cholesky entries.
    pub prior_prec: f64,
    /// Sticky rate `kappa >= 0` on off-diagonal entries (`0` on diagonal).
    pub kappa: f64,
    /// Coordinates `(row, col)` for `0 <= col <= row < p` (`d = p*(p+1)/2`).
    pub coords: Vec<(usize, usize)>,
    /// Column index lists `col_indices[col]`.
    pub col_indices: Vec<Vec<usize>>,
}

impl SparseCholeskyBarrierOracle {
    /// Construct a Cholesky precision oracle from scatter matrix `S = Y^T Y`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn new(p: usize, n_obs: usize, scatter: Vec<f64>, prior_sd: f64, kappa: f64) -> Self {
        let d = p * (p + 1) / 2;
        let mut coords = Vec::with_capacity(d);
        let mut col_indices = Vec::with_capacity(p);
        for col in 0..p {
            let mut cv = Vec::with_capacity(p - col);
            for row in col..p {
                cv.push(coords.len());
                coords.push((row, col));
            }
            col_indices.push(cv);
        }
        Self {
            p,
            n_obs: n_obs as f64,
            scatter,
            prior_prec: 1.0 / (prior_sd * prior_sd),
            kappa,
            coords,
            col_indices,
        }
    }

    fn scatter_is_symmetric(&self) -> bool {
        let p = self.p;
        for r in 0..p {
            let row_base = r * p;
            for c in (r + 1)..p {
                if self.scatter[row_base + c].to_bits() != self.scatter[c * p + r].to_bits() {
                    return false;
                }
            }
        }
        true
    }

    /// Run a single decoupled Cholesky column `col` (`rows col..p`, length `len = p - col`)
    /// with exact analytic log-barrier simulation (`-n_obs * log L_{c,c}`), `O(len)` cached
    /// `(quad_x, quad_v)` updates, periodic 1024-event re-anchoring, L1-resident heap, and
    /// deterministic per-column `Substream(seed, Production, col, 0)`.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::many_single_char_names,
        clippy::similar_names
    )]
    fn run_single_column(
        &self,
        col: usize,
        config: &SpdmpConfig,
        symm_scatter: bool,
    ) -> BarrierColResult {
        const REANCHOR_INTERVAL: u64 = 1024;

        let p = self.p;
        let len = p - col;
        let start = self.col_indices[col][0];
        let prior_prec = self.prior_prec;
        let n_obs = self.n_obs;
        let kappa = self.kappa;
        let gamma_len = ((len as f64) + 4.0) * f64::EPSILON;

        let mut x = vec![0.0_f64; len];
        if let Some(ref init_x) = config.init_x {
            x.copy_from_slice(&init_x[start..start + len]);
        } else {
            let s_rr = self.scatter[col * p + col].max(1e-6);
            x[0] = (n_obs / (s_rr + prior_prec)).sqrt();
        }

        let mut v = vec![0.0_f64; len];
        for k in 0..len {
            let global_i = start + k;
            let k_kappa = if k == 0 { 0.0 } else { kappa };
            if x[k] == 0.0 && k_kappa > 0.0 {
                v[k] = 0.0;
            } else if let Some(ref signs) = config.init_sign {
                v[k] = if signs[global_i] >= 0.0 { 1.0 } else { -1.0 };
            } else {
                let c_u32 = u32::try_from(global_i).unwrap_or(u32::MAX);
                let mut init_rng = Substream::new(config.seed, PhaseDomain::Pilot, c_u32, 0);
                v[k] = if init_rng.uniform_f64() < 0.5 {
                    1.0
                } else {
                    -1.0
                };
            }
        }

        let mut s_row_l1 = vec![0.0_f64; len];
        for (a, slot) in s_row_l1.iter_mut().enumerate() {
            let row_base = (col + a) * p + col;
            let mut l1 = 0.0_f64;
            for &val in &self.scatter[row_base..row_base + len] {
                l1 += val.abs();
            }
            *slot = l1;
        }

        let mut quad_x = vec![0.0_f64; len];
        let mut quad_v = vec![0.0_f64; len];

        let reanchor_quad = |x_cur: &[f64],
                             v_cur: &[f64],
                             qx_out: &mut [f64],
                             qv_out: &mut [f64]|
         -> (f64, f64, f64, f64) {
            let mut max_x = 0.0_f64;
            let mut max_v = 0.0_f64;
            for b in 0..len {
                max_x = max_x.max(x_cur[b].abs());
                max_v = max_v.max(v_cur[b].abs());
            }
            for a in 0..len {
                let row_base = (col + a) * p + col;
                let s_row = &self.scatter[row_base..row_base + len];
                let mut qx = 0.0_f64;
                let mut qv = 0.0_f64;
                for b in 0..len {
                    let s_ab = s_row[b];
                    qx += s_ab * x_cur[b];
                    qv += s_ab * v_cur[b];
                }
                qx_out[a] = qx;
                qv_out[a] = qv;
            }
            (max_x, max_v, gamma_len * max_x, gamma_len * max_v)
        };
        let (mut max_abs_x, mut max_abs_v, mut err_qx_scale, mut err_qv_scale) =
            reanchor_quad(&x, &v, &mut quad_x, &mut quad_v);

        let mut rng = Substream::new(
            config.seed,
            PhaseDomain::Production,
            u32::try_from(col).unwrap_or(u32::MAX),
            0,
        );

        let mut sched_bounds = vec![LinearRateBound::constant(0.0); len];
        let mut sched_t = vec![0.0_f64; len];
        let mut heap = IndexedEventHeap::new(len);

        let schedule_local = |k: usize,
                              t_now: f64,
                              x_cur: &[f64],
                              v_cur: &[f64],
                              qx: &[f64],
                              qv: &[f64],
                              eqx_s: f64,
                              eqv_s: f64,
                              sb: &mut [LinearRateBound],
                              st: &mut [f64],
                              hp: &mut IndexedEventHeap,
                              r: &mut Substream| {
            let vk = v_cur[k];
            if vk == 0.0 {
                let k_kappa = if k == 0 { 0.0 } else { kappa };
                sb[k] = LinearRateBound::constant(0.0);
                st[k] = t_now;
                if k_kappa > 0.0 && k_kappa.is_finite() {
                    let e = -r.uniform_f64().ln();
                    hp.update(k, t_now + e / k_kappa, EventKind::Unstick);
                } else {
                    hp.update(k, f64::INFINITY, EventKind::Unstick);
                }
                return;
            }

            let xk = x_cur[k];
            let abs_vk_l1 = vk.abs() * s_row_l1[k];
            let a = vk * (qx[k] + prior_prec * xk) + abs_vk_l1 * eqx_s;
            let b = vk * (qv[k] + prior_prec * vk) + abs_vk_l1 * eqv_s;
            let bound = LinearRateBound::new(a, b);
            sb[k] = bound;
            st[k] = t_now;

            let t_zero = if (xk > 0.0 && vk < 0.0) || (xk < 0.0 && vk > 0.0) {
                let tz = -xk / vk;
                if tz > 0.0 { tz } else { f64::INFINITY }
            } else {
                f64::INFINITY
            };

            let e_nonbarrier = -r.uniform_f64().ln();
            let t_nonbarrier = bound.sample_time(e_nonbarrier);
            let t_barrier = if k == 0 && vk < 0.0 && xk > 0.0 {
                let e_barrier = -r.uniform_f64().ln();
                (xk / (-vk)) * (-(-e_barrier / n_obs).exp_m1())
            } else {
                f64::INFINITY
            };

            let mut best_t = t_nonbarrier.min(t_barrier);
            let mut kind = EventKind::Reflection;
            if t_zero <= best_t {
                best_t = t_zero;
                kind = EventKind::HitZero;
            }
            let abs_t = if best_t.is_finite() {
                t_now + best_t
            } else {
                f64::INFINITY
            };
            hp.update(k, abs_t, kind);
        };

        for k in 0..len {
            schedule_local(
                k,
                0.0,
                &x,
                &v,
                &quad_x,
                &quad_v,
                err_qx_scale,
                err_qv_scale,
                &mut sched_bounds,
                &mut sched_t,
                &mut heap,
                &mut rng,
            );
        }

        let (mut sum_active_t, mut sum_x, mut sum_x2) = if config.track_moments {
            (vec![0.0_f64; len], vec![0.0_f64; len], vec![0.0_f64; len])
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        let mut trace = Vec::new();

        let mut t_col = 0.0_f64;
        let mut n_events = 0_u64;
        let mut n_reflections = 0_u64;
        let mut n_sticks = 0_u64;
        let mut n_unsticks = 0_u64;
        let mut n_thinning_violations = 0_u64;
        let mut reached_total_time = false;

        while n_events < config.max_events {
            let Some((i, t_ev, kind)) = heap.peek() else {
                reached_total_time = true;
                break;
            };
            if !t_ev.is_finite() || t_ev > config.total_time {
                reached_total_time = true;
                break;
            }

            // Column-synchronized O(len) advance for x, moments, and cached quad_x.
            let dt = t_ev - t_col;
            if dt > 0.0 {
                let max_abs_x_old = max_abs_x;
                let mut new_max_x = 0.0_f64;
                if config.track_moments && t_ev > config.burnin_time {
                    let ta = t_col.max(config.burnin_time);
                    let dt_eff = t_ev - ta;
                    let s_off = ta - t_col;
                    let dt_eff_third = dt_eff / 3.0;
                    for a in 0..len {
                        let va = v[a];
                        let x0 = x[a];
                        if va != 0.0 {
                            let xa = x0 + va * s_off;
                            let x1 = x0 + va * dt;
                            sum_active_t[a] += dt_eff;
                            sum_x[a] += dt_eff * 0.5 * (xa + x1);
                            sum_x2[a] += dt_eff_third * (xa * xa + xa * x1 + x1 * x1);
                            x[a] = x1;
                            new_max_x = new_max_x.max(x1.abs());
                        } else if x0 != 0.0 {
                            sum_active_t[a] += dt_eff;
                            sum_x[a] += dt_eff * x0;
                            sum_x2[a] += dt_eff * (x0 * x0);
                            new_max_x = new_max_x.max(x0.abs());
                        }
                    }
                } else {
                    for a in 0..len {
                        let va = v[a];
                        if va == 0.0 {
                            new_max_x = new_max_x.max(x[a].abs());
                        } else {
                            let x1 = x[a] + va * dt;
                            x[a] = x1;
                            new_max_x = new_max_x.max(x1.abs());
                        }
                    }
                }
                max_abs_x = new_max_x;
                for a in 0..len {
                    quad_x[a] += quad_v[a] * dt;
                }
                let step_mag =
                    max_abs_x_old + err_qx_scale + (max_abs_v + err_qv_scale) * dt + max_abs_x;
                err_qx_scale += err_qv_scale * dt + 6.0 * f64::EPSILON * step_mag;
                t_col = t_ev;
            }

            n_events += 1;
            if config.record_trace {
                trace.push((t_ev, start + i, kind as u8));
            }

            let mut velocity_changed = false;
            let mut dv = 0.0_f64;
            let mut dx = 0.0_f64;

            match kind {
                EventKind::Reflection => {
                    // Exact O(len) dot product for zero-drift thinning evaluation, refreshing quad_x[i].
                    let s_base = (col + i) * p + col;
                    let s_slice = &self.scatter[s_base..s_base + len];
                    let chunks = len / 4;
                    let mut q0 = 0.0_f64;
                    let mut q1 = 0.0_f64;
                    let mut q2 = 0.0_f64;
                    let mut q3 = 0.0_f64;
                    for c in 0..chunks {
                        let k = c * 4;
                        q0 += s_slice[k] * x[k];
                        q1 += s_slice[k + 1] * x[k + 1];
                        q2 += s_slice[k + 2] * x[k + 2];
                        q3 += s_slice[k + 3] * x[k + 3];
                    }
                    let mut exact_qx = (q0 + q1) + (q2 + q3);
                    for k in (chunks * 4)..len {
                        exact_qx += s_slice[k] * x[k];
                    }
                    quad_x[i] = exact_qx;

                    let x_now = x[i];
                    let v_now = v[i];
                    let mut grad = prior_prec * x_now + exact_qx;
                    if i == 0 {
                        grad -= n_obs / x_now.max(1e-300);
                    }
                    let actual_rate = (v_now * grad).max(0.0);
                    let elapsed = (t_ev - sched_t[i]).max(0.0);
                    let barrier_rate = if i == 0 && v_now < 0.0 && x_now > 0.0 {
                        n_obs * (-v_now) / x_now
                    } else {
                        0.0
                    };
                    let upper_rate = sched_bounds[i].eval(elapsed) + barrier_rate;
                    if actual_rate > upper_rate * (1.0 + 1e-12) + 1e-12 {
                        n_thinning_violations += 1;
                    }
                    let denom = upper_rate.max(actual_rate);
                    let u = rng.uniform_f64();
                    if actual_rate > 0.0 && u * denom <= actual_rate {
                        v[i] = -v_now;
                        dv = -2.0 * v_now;
                        n_reflections += 1;
                        velocity_changed = true;
                    }
                }
                EventKind::HitZero => {
                    let k_kappa = if i == 0 { 0.0 } else { kappa };
                    dx = -x[i];
                    x[i] = 0.0;
                    if k_kappa > 0.0 {
                        dv = -v[i];
                        v[i] = 0.0;
                        n_sticks += 1;
                        velocity_changed = true;
                    }
                }
                EventKind::Unstick => {
                    let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
                    dx = -x[i];
                    x[i] = 0.0;
                    dv = sign - v[i];
                    v[i] = sign;
                    n_unsticks += 1;
                    velocity_changed = true;
                }
                EventKind::HorizonRefresh => {}
            }

            if n_events.is_multiple_of(REANCHOR_INTERVAL) {
                let (mx, mv, ex, ev_s) = reanchor_quad(&x, &v, &mut quad_x, &mut quad_v);
                max_abs_x = mx;
                max_abs_v = mv;
                err_qx_scale = ex;
                err_qv_scale = ev_s;
            } else if velocity_changed || dx != 0.0 {
                if symm_scatter {
                    let s_row_i = &self.scatter[(col + i) * p + col..(col + i) * p + col + len];
                    if dx == 0.0 {
                        for a in 0..len {
                            quad_v[a] += s_row_i[a] * dv;
                        }
                    } else if dv == 0.0 {
                        for a in 0..len {
                            quad_x[a] += s_row_i[a] * dx;
                        }
                    } else {
                        for a in 0..len {
                            let s_ai = s_row_i[a];
                            quad_v[a] += s_ai * dv;
                            quad_x[a] += s_ai * dx;
                        }
                    }
                } else {
                    for a in 0..len {
                        let s_ai = self.scatter[(col + a) * p + (col + i)];
                        if dv != 0.0 {
                            quad_v[a] += s_ai * dv;
                        }
                        if dx != 0.0 {
                            quad_x[a] += s_ai * dx;
                        }
                    }
                }
                if dv != 0.0 {
                    max_abs_v = max_abs_v.max(v[i].abs());
                    err_qv_scale += 6.0 * f64::EPSILON * (max_abs_v + err_qv_scale + dv.abs());
                }
                if dx != 0.0 {
                    err_qx_scale += 6.0 * f64::EPSILON * (max_abs_x + err_qx_scale + dx.abs());
                }
            }

            schedule_local(
                i,
                t_ev,
                &x,
                &v,
                &quad_x,
                &quad_v,
                err_qx_scale,
                err_qv_scale,
                &mut sched_bounds,
                &mut sched_t,
                &mut heap,
                &mut rng,
            );

            if velocity_changed {
                // Skip stuck off-diagonal neighbors (constant kappa -> memoryless unstick clock).
                for j in 0..len {
                    if j == i || v[j] == 0.0 {
                        continue;
                    }
                    schedule_local(
                        j,
                        t_ev,
                        &x,
                        &v,
                        &quad_x,
                        &quad_v,
                        err_qx_scale,
                        err_qv_scale,
                        &mut sched_bounds,
                        &mut sched_t,
                        &mut heap,
                        &mut rng,
                    );
                }
            }
        }

        let budget_exhausted = !reached_total_time;
        let simulated_time = if budget_exhausted {
            t_col
        } else {
            config.total_time
        };
        let dt_rem = simulated_time - t_col;
        if dt_rem > 0.0 {
            if config.track_moments && simulated_time > config.burnin_time {
                let ta = t_col.max(config.burnin_time);
                let dt_eff = simulated_time - ta;
                let s_off = ta - t_col;
                let dt_eff_third = dt_eff / 3.0;
                for a in 0..len {
                    let va = v[a];
                    let x0 = x[a];
                    let xa = x0 + va * s_off;
                    let x1 = x0 + va * dt_rem;
                    if va != 0.0 || x0 != 0.0 {
                        sum_active_t[a] += dt_eff;
                    }
                    sum_x[a] += dt_eff * 0.5 * (xa + x1);
                    sum_x2[a] += dt_eff_third * (xa * xa + xa * x1 + x1 * x1);
                    x[a] = x1;
                }
            } else {
                for a in 0..len {
                    x[a] += v[a] * dt_rem;
                }
            }
        }

        let eff_t = (simulated_time - config.burnin_time).max(1e-12);
        let (inclusion_probs, posterior_means, posterior_second_moments) = if config.track_moments {
            (
                sum_active_t.iter().map(|&t| t / eff_t).collect(),
                sum_x.iter().map(|&s| s / eff_t).collect(),
                sum_x2.iter().map(|&s| s / eff_t).collect(),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        BarrierColResult {
            final_x: x,
            final_v: v,
            inclusion_probs,
            posterior_means,
            posterior_second_moments,
            simulated_time,
            budget_exhausted,
            n_events,
            n_reflections,
            n_sticks,
            n_unsticks,
            n_thinning_violations,
            trace,
        }
    }

    /// Execute the column-factored analytic log-barrier Sticky Zig-Zag sampler across all `p`
    /// decoupled columns.
    ///
    /// Deterministic per-column `Substream(seed, Production, col, 0)` guarantees **bit-identical**
    /// results whether `parallel` is `true` or `false`.
    ///
    /// # Panics
    ///
    /// Panics if `config.init_x` is provided with length not equal to `self.dim()`.
    #[must_use]
    pub fn run_column_factored(&self, config: &SpdmpConfig, parallel: bool) -> SpdmpResult {
        let d = self.coords.len();
        if let Some(ref init_x) = config.init_x {
            assert_eq!(init_x.len(), d, "init_x length mismatch");
        }
        let symm_scatter = self.scatter_is_symmetric();

        #[cfg(feature = "parallel")]
        let col_results: Vec<BarrierColResult> = if parallel && self.p >= 2 {
            (0..self.p)
                .into_par_iter()
                .map(|col| self.run_single_column(col, config, symm_scatter))
                .collect()
        } else {
            (0..self.p)
                .map(|col| self.run_single_column(col, config, symm_scatter))
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let col_results: Vec<BarrierColResult> = {
            let _ = parallel;
            (0..self.p)
                .map(|col| self.run_single_column(col, config, symm_scatter))
                .collect()
        };

        let mut final_x = Vec::with_capacity(d);
        let mut final_v = Vec::with_capacity(d);
        let mut inclusion_probs = Vec::with_capacity(if config.track_moments { d } else { 0 });
        let mut posterior_means = Vec::with_capacity(if config.track_moments { d } else { 0 });
        let mut posterior_second_moments =
            Vec::with_capacity(if config.track_moments { d } else { 0 });
        let mut n_events = 0_u64;
        let mut n_reflections = 0_u64;
        let mut n_sticks = 0_u64;
        let mut n_unsticks = 0_u64;
        let mut n_thinning_violations = 0_u64;
        let mut simulated_time = config.total_time;
        let mut budget_exhausted = false;
        let mut event_trace = Vec::new();

        for cr in col_results {
            final_x.extend_from_slice(&cr.final_x);
            final_v.extend_from_slice(&cr.final_v);
            if config.track_moments {
                inclusion_probs.extend_from_slice(&cr.inclusion_probs);
                posterior_means.extend_from_slice(&cr.posterior_means);
                posterior_second_moments.extend_from_slice(&cr.posterior_second_moments);
            }
            n_events += cr.n_events;
            n_reflections += cr.n_reflections;
            n_sticks += cr.n_sticks;
            n_unsticks += cr.n_unsticks;
            n_thinning_violations += cr.n_thinning_violations;
            simulated_time = simulated_time.min(cr.simulated_time);
            budget_exhausted |= cr.budget_exhausted;
            if config.record_trace {
                event_trace.extend_from_slice(&cr.trace);
            }
        }
        if config.record_trace {
            event_trace.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        }

        SpdmpResult {
            final_x,
            final_v,
            inclusion_probs,
            posterior_means,
            posterior_second_moments,
            final_time: simulated_time,
            simulated_time,
            budget_exhausted,
            n_events,
            n_reflections,
            n_sticks,
            n_unsticks,
            n_horizon_refreshes: 0,
            n_thinning_violations,
            final_window_delta: if parallel {
                config.initial_window_delta.clamp(1e-9, 10.0)
            } else {
                0.0
            },
            event_trace,
        }
    }
}

struct BarrierColResult {
    final_x: Vec<f64>,
    final_v: Vec<f64>,
    inclusion_probs: Vec<f64>,
    posterior_means: Vec<f64>,
    posterior_second_moments: Vec<f64>,
    simulated_time: f64,
    budget_exhausted: bool,
    n_events: u64,
    n_reflections: u64,
    n_sticks: u64,
    n_unsticks: u64,
    n_thinning_violations: u64,
    trace: Vec<(f64, usize, u8)>,
}

impl SpdmpOracle for SparseCholeskyBarrierOracle {
    fn dim(&self) -> usize {
        self.coords.len()
    }

    fn for_each_neighbor(&self, coord: usize, f: &mut dyn FnMut(usize)) {
        let (_, col) = self.coords[coord];
        for &m in &self.col_indices[col] {
            if m != coord {
                f(m);
            }
        }
    }

    fn partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        _rng: &mut Substream,
    ) -> f64 {
        let (row, col) = self.coords[coord];
        let x_i = state.pos(coord);
        let mut grad = self.prior_prec * x_i;
        let s_row_base = row * self.p;
        for &m in &self.col_indices[col] {
            let (r_m, _) = self.coords[m];
            grad += self.scatter[s_row_base + r_m] * state.pos(m);
        }
        if row == col {
            grad -= self.n_obs / x_i.max(1e-300);
        }
        grad
    }

    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
    ) -> (LinearRateBound, f64) {
        let (row, col) = self.coords[coord];
        let xi = state.pos(coord);
        let vi = state.vel(coord);
        if vi == 0.0 {
            return (LinearRateBound::constant(0.0), f64::INFINITY);
        }
        // Quadratic/Gaussian part (exact affine rate in s!)
        let mut a = vi * self.prior_prec * xi;
        let mut b = vi * vi * self.prior_prec;
        let s_row_base = row * self.p;
        for &m in &self.col_indices[col] {
            let (r_m, _) = self.coords[m];
            let s_val = self.scatter[s_row_base + r_m];
            a += vi * s_val * state.pos(m);
            b += vi * s_val * state.vel(m);
        }
        // Barrier part -n / x_i is handled analytically by `analytic_barrier_time` when vi < 0;
        // when vi > 0, vi * (-n / (xi + vi*s)) < 0, so it only decreases the rate (0 upper bound).
        (LinearRateBound::new(a, b), f64::INFINITY)
    }

    fn analytic_barrier_time(
        &self,
        coord: usize,
        state: &LazyCoordView<'_>,
        exp1_draw: f64,
    ) -> Option<f64> {
        let (row, col) = self.coords[coord];
        if row != col {
            return None;
        }
        let x_i = state.pos(coord);
        let v_i = state.vel(coord);
        if v_i < 0.0 && x_i > 0.0 {
            // Exact analytic log-barrier event time: t_pole = (x_i / |v_i|) * (1 - exp(-E / n))
            let t_pole = (x_i / (-v_i)) * (-(-exp1_draw / self.n_obs).exp_m1());
            Some(t_pole)
        } else {
            None
        }
    }

    fn analytic_barrier_rate_lazy(&self, coord: usize, state: &LazyCoordView<'_>) -> f64 {
        let (row, col) = self.coords[coord];
        if row != col {
            return 0.0;
        }
        let x_i = state.pos(coord);
        let v_i = state.vel(coord);
        if v_i < 0.0 && x_i > 0.0 {
            self.n_obs * (-v_i) / x_i
        } else {
            0.0
        }
    }

    fn sticky_rate_lazy(&self, coord: usize, _state: &LazyCoordView<'_>) -> f64 {
        let (row, col) = self.coords[coord];
        if row == col { 0.0 } else { self.kappa }
    }

    fn default_init(&self) -> Option<Vec<f64>> {
        let mut init = vec![0.0; self.coords.len()];
        for (idx, &(row, col)) in self.coords.iter().enumerate() {
            if row == col {
                let s_rr = self.scatter[row * self.p + row].max(1e-6);
                init[idx] = (self.n_obs / (s_rr + self.prior_prec)).sqrt();
            }
        }
        Some(init)
    }

    #[inline]
    fn has_constant_sticky_rate(&self) -> bool {
        true
    }

    fn run_specialized_spdmp(&self, config: &SpdmpConfig, parallel: bool) -> Option<SpdmpResult> {
        if self.p == 0 || (self.p > 1 && config.max_events < (self.p as u64).saturating_mul(64)) {
            return None;
        }
        Some(self.run_column_factored(config, parallel))
    }
}

// ============================================================================
// Global-Clock Sticky Bouncy Particle Sampler (`StickyBps`, Harlequin #22)
// ============================================================================

/// Target for Global-Clock Sticky Bouncy Particle Sampler (`StickyBps`).
pub trait StickyBpsTarget {
    /// Ambient dimension `d`.
    fn dim(&self) -> usize;

    /// Compute full slab gradient `\nabla U(x)` into `grad_out`.
    fn grad_u(&self, x: &[f64], grad_out: &mut [f64]);

    /// Global affine upper bound `LinearRateBound` and horizon `h > 0` on
    /// `max(0, <grad_active U(x + s v), v_active>)` over `s in [0, h]`.
    fn ray_rate_bound(&self, x: &[f64], v: &[f64]) -> (LinearRateBound, f64);

    /// Sticky parameter `kappa_i >= 0` for coordinate `i`.
    fn sticky_rate(&self, coord: usize, x: &[f64]) -> f64;

    /// Optional `O(1)` incremental update of the global ray-rate bound `(bound, horizon)`
    /// when ONLY coordinate `coord` changes from `(old_x, old_v)` to `(new_x, new_v)` at
    /// elapsed time `dt = t_now - t_ref_bound` since `prev_bound` was computed.
    ///
    /// Return `Some((new_bound, new_horizon))` to skip the `O(d)` global state sync and full
    /// [`Self::ray_rate_bound`] recomputation on single-coordinate stick/unstick events.
    /// Defaults to `None` (safe fallback: sync all `d` coordinates and call [`Self::ray_rate_bound`]).
    #[allow(clippy::too_many_arguments)]
    fn update_ray_bound_on_coord_change(
        &self,
        _coord: usize,
        _old_x: f64,
        _old_v: f64,
        _new_x: f64,
        _new_v: f64,
        _prev_bound: LinearRateBound,
        _prev_horizon: f64,
        _dt: f64,
    ) -> Option<(LinearRateBound, f64)> {
        None
    }

    /// Returns `true` if [`Self::sticky_rate`] depends only on `coord` (not on other
    /// coordinates `x[j]` for `j != coord`), allowing [`run_sticky_bps`] to sync only
    /// `coord` in `O(1)` on `HitZero` events instead of syncing all `d` coordinates.
    ///
    /// Defaults to `false` (conservative: syncs all coordinates before querying `sticky_rate`).
    #[inline]
    fn has_local_sticky_rate(&self) -> bool {
        false
    }
}

/// Configuration for [`run_sticky_bps`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StickyBpsConfig {
    /// Total simulated time `T > 0`.
    pub total_time: f64,
    /// Burn-in time `T_burn in [0, T)`.
    pub burnin_time: f64,
    /// Global velocity refreshment rate `lambda_ref > 0`.
    pub refresh_rate: f64,
    /// Hard cap on events.
    pub max_events: u64,
    /// Root `Philox-4x32-10` seed.
    pub seed: u64,
    /// Optional initial state.
    pub init_x: Option<Vec<f64>>,
}

impl Default for StickyBpsConfig {
    fn default() -> Self {
        Self {
            total_time: 200.0,
            burnin_time: 40.0,
            refresh_rate: 1.0,
            max_events: 5_000_000,
            seed: 42,
            init_x: None,
        }
    }
}

/// Result of [`run_sticky_bps`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StickyBpsResult {
    /// Final state `x(simulated_time)`.
    pub final_x: Vec<f64>,
    /// Actual simulated time reached (stops at the last processed event when `max_events`
    /// is exhausted rather than extrapolating to `config.total_time`).
    pub simulated_time: f64,
    /// Whether the event cap `config.max_events` was exhausted before reaching `config.total_time`.
    pub budget_exhausted: bool,
    /// Posterior inclusion probabilities `Pr(x_i != 0)`.
    pub inclusion_probs: Vec<f64>,
    /// Posterior means `E[x_i]`.
    pub posterior_means: Vec<f64>,
    /// Posterior second moments `E[x_i^2]`.
    pub posterior_second_moments: Vec<f64>,
    /// Total processed events counted against `config.max_events` (accepted reflections,
    /// rejected thinning proposals, horizon refreshes, velocity refreshes, sticks, and unsticks).
    pub n_events: u64,
    /// Total accepted reflection events.
    pub n_reflections: u64,
    /// Total refreshment events.
    pub n_refreshes: u64,
    /// Total stick events.
    pub n_sticks: u64,
    /// Total unstick events.
    pub n_unsticks: u64,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_bps_coord(
    i: usize,
    t_target: f64,
    burnin_time: f64,
    x: &mut [f64],
    v: &[f64],
    last_t: &mut [f64],
    sum_active_t: &mut [f64],
    sum_x: &mut [f64],
    sum_x2: &mut [f64],
) {
    let t0 = last_t[i];
    let dt = t_target - t0;
    if dt <= 0.0 {
        last_t[i] = t_target;
        return;
    }
    let x0 = x[i];
    let vi = v[i];
    let x1 = x0 + vi * dt;
    if t_target > burnin_time {
        let ta = t0.max(burnin_time);
        let dt_eff = t_target - ta;
        if dt_eff > 0.0 {
            let xa = x0 + vi * (ta - t0);
            if vi != 0.0 || x0 != 0.0 {
                sum_active_t[i] += dt_eff;
            }
            sum_x[i] += dt_eff * 0.5 * (xa + x1);
            sum_x2[i] += (dt_eff / 3.0) * (xa * xa + xa * x1 + x1 * x1);
        }
    }
    x[i] = x1;
    last_t[i] = t_target;
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn sync_all_bps_coords(
    t_target: f64,
    burnin_time: f64,
    x: &mut [f64],
    v: &[f64],
    last_t: &mut [f64],
    sum_active_t: &mut [f64],
    sum_x: &mut [f64],
    sum_x2: &mut [f64],
) {
    for i in 0..x.len() {
        sync_bps_coord(
            i,
            t_target,
            burnin_time,
            x,
            v,
            last_t,
            sum_active_t,
            sum_x,
            sum_x2,
        );
    }
}

/// Run Global-Clock Sticky Bouncy Particle Sampler (`StickyBps`).
///
/// Uses lazy per-coordinate timestamps `last_t[i]` so single-coordinate stick/unstick events
/// sync only 1 coordinate in `O(1)` when the target supports incremental bound updates
/// ([`StickyBpsTarget::update_ray_bound_on_coord_change`]), syncing all `d` coordinates only
/// on global reflections, velocity refreshes, and periodic 1024-event drift re-anchors.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_sticky_bps<T: StickyBpsTarget>(target: &T, config: &StickyBpsConfig) -> StickyBpsResult {
    const REANCHOR_INTERVAL: u32 = 1024;

    let d = target.dim();
    let mut rng = Substream::new(config.seed, PhaseDomain::Production, 0, 0);
    let mut x = config.init_x.clone().unwrap_or_else(|| vec![0.1; d]);
    let mut v = vec![0.0; d];
    for i in 0..d {
        let kappa = target.sticky_rate(i, &x);
        if x[i] != 0.0 || kappa <= 0.0 {
            let mut vi = rng.normal_f64();
            if vi == 0.0 {
                vi = 1.0;
            }
            v[i] = vi;
        }
    }

    let mut heap = IndexedEventHeap::new(d);
    for i in 0..d {
        if v[i] == 0.0 {
            let kappa = target.sticky_rate(i, &x);
            let rate = kappa * SQRT_2_OVER_PI;
            let t_unstick = if rate > 0.0 {
                -rng.uniform_f64().ln() / rate
            } else {
                f64::INFINITY
            };
            heap.update(i, t_unstick, EventKind::Unstick);
        } else if (x[i] > 0.0 && v[i] < 0.0) || (x[i] < 0.0 && v[i] > 0.0) {
            heap.update(i, -x[i] / v[i], EventKind::HitZero);
        } else {
            heap.update(i, f64::INFINITY, EventKind::HitZero);
        }
    }

    let mut t_now = 0.0_f64;
    let mut last_t = vec![0.0_f64; d];
    let mut sum_active_t = vec![0.0; d];
    let mut sum_x = vec![0.0; d];
    let mut sum_x2 = vec![0.0; d];
    let mut grad = vec![0.0; d];

    let (mut bound, mut horizon) = target.ray_rate_bound(&x, &v);
    let mut t_refl = t_now + bound.sample_time(-rng.uniform_f64().ln()).min(horizon);
    let mut t_ref_bound = t_now;
    let mut t_refresh = if config.refresh_rate > 0.0 {
        t_now - rng.uniform_f64().ln() / config.refresh_rate
    } else {
        f64::INFINITY
    };

    let local_sticky = target.has_local_sticky_rate();
    let mut inc_updates = 0_u32;
    let mut n_events = 0_u64;
    let mut n_reflections = 0_u64;
    let mut n_refreshes = 0_u64;
    let mut n_sticks = 0_u64;
    let mut n_unsticks = 0_u64;
    let mut reached_total_time = false;

    while n_events < config.max_events {
        let heap_top = heap.peek();
        let t_stick = heap_top.map_or(f64::INFINITY, |(_, t, _)| t);
        let t_next = t_stick.min(t_refl).min(t_refresh);
        if !t_next.is_finite() || t_next > config.total_time {
            reached_total_time = true;
            break;
        }
        n_events += 1;
        t_now = t_next;

        if t_stick <= t_refl && t_stick <= t_refresh {
            let Some((coord, _, kind)) = heap_top else {
                break;
            };
            let mut synced_all = false;
            match kind {
                EventKind::HitZero => {
                    if local_sticky {
                        sync_bps_coord(
                            coord,
                            t_now,
                            config.burnin_time,
                            &mut x,
                            &v,
                            &mut last_t,
                            &mut sum_active_t,
                            &mut sum_x,
                            &mut sum_x2,
                        );
                    } else {
                        sync_all_bps_coords(
                            t_now,
                            config.burnin_time,
                            &mut x,
                            &v,
                            &mut last_t,
                            &mut sum_active_t,
                            &mut sum_x,
                            &mut sum_x2,
                        );
                        synced_all = true;
                    }
                    let old_x = x[coord];
                    let old_v = v[coord];
                    let kappa = target.sticky_rate(coord, &x);
                    x[coord] = 0.0;
                    if kappa > 0.0 {
                        v[coord] = 0.0;
                        n_sticks += 1;
                        let rate = kappa * SQRT_2_OVER_PI;
                        let dt_u = -rng.uniform_f64().ln() / rate;
                        heap.update(coord, t_now + dt_u, EventKind::Unstick);
                    } else {
                        heap.update(coord, f64::INFINITY, EventKind::HitZero);
                    }
                    let dt_bound = t_now - t_ref_bound;
                    if inc_updates < REANCHOR_INTERVAL
                        && let Some((nb, nh)) = target.update_ray_bound_on_coord_change(
                            coord, old_x, old_v, 0.0, v[coord], bound, horizon, dt_bound,
                        )
                    {
                        bound = nb;
                        horizon = nh;
                        inc_updates += 1;
                    } else {
                        if !synced_all {
                            sync_all_bps_coords(
                                t_now,
                                config.burnin_time,
                                &mut x,
                                &v,
                                &mut last_t,
                                &mut sum_active_t,
                                &mut sum_x,
                                &mut sum_x2,
                            );
                        }
                        let (nb, nh) = target.ray_rate_bound(&x, &v);
                        bound = nb;
                        horizon = nh;
                        inc_updates = 0;
                    }
                }
                EventKind::Unstick => {
                    sync_bps_coord(
                        coord,
                        t_now,
                        config.burnin_time,
                        &mut x,
                        &v,
                        &mut last_t,
                        &mut sum_active_t,
                        &mut sum_x,
                        &mut sum_x2,
                    );
                    let old_x = x[coord];
                    let old_v = v[coord];
                    // Exact flux-weighted release velocity p(v) proportional to |v| * phi(v):
                    // symmetric two-sided Rayleigh(1) with |v| = sqrt(2 * Exp(1)).
                    x[coord] = 0.0;
                    let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
                    let new_v = sign * (-2.0 * rng.uniform_f64().ln()).sqrt();
                    v[coord] = new_v;
                    n_unsticks += 1;
                    heap.update(coord, f64::INFINITY, EventKind::HitZero);

                    let dt_bound = t_now - t_ref_bound;
                    if inc_updates < REANCHOR_INTERVAL
                        && let Some((nb, nh)) = target.update_ray_bound_on_coord_change(
                            coord, old_x, old_v, 0.0, new_v, bound, horizon, dt_bound,
                        )
                    {
                        bound = nb;
                        horizon = nh;
                        inc_updates += 1;
                    } else {
                        sync_all_bps_coords(
                            t_now,
                            config.burnin_time,
                            &mut x,
                            &v,
                            &mut last_t,
                            &mut sum_active_t,
                            &mut sum_x,
                            &mut sum_x2,
                        );
                        let (nb, nh) = target.ray_rate_bound(&x, &v);
                        bound = nb;
                        horizon = nh;
                        inc_updates = 0;
                    }
                }
                _ => {
                    sync_all_bps_coords(
                        t_now,
                        config.burnin_time,
                        &mut x,
                        &v,
                        &mut last_t,
                        &mut sum_active_t,
                        &mut sum_x,
                        &mut sum_x2,
                    );
                    let (nb, nh) = target.ray_rate_bound(&x, &v);
                    bound = nb;
                    horizon = nh;
                    inc_updates = 0;
                }
            }
        } else if t_refl <= t_refresh {
            sync_all_bps_coords(
                t_now,
                config.burnin_time,
                &mut x,
                &v,
                &mut last_t,
                &mut sum_active_t,
                &mut sum_x,
                &mut sum_x2,
            );
            let elapsed = t_now - t_ref_bound;
            if elapsed >= horizon * (1.0 - 1e-12) {
                // Horizon refresh
            } else {
                target.grad_u(&x, &mut grad);
                let mut dot_gv = 0.0;
                let mut norm_g2 = 0.0;
                for i in 0..d {
                    if v[i] != 0.0 {
                        dot_gv += grad[i] * v[i];
                        norm_g2 += grad[i] * grad[i];
                    }
                }
                let actual = dot_gv.max(0.0);
                let upper = bound.eval(elapsed).max(actual);
                if actual > 0.0 && norm_g2 > 0.0 && rng.uniform_f64() * upper <= actual {
                    n_reflections += 1;
                    let factor = 2.0 * dot_gv / norm_g2;
                    for i in 0..d {
                        if v[i] != 0.0 {
                            v[i] -= factor * grad[i];
                            if (x[i] > 0.0 && v[i] < 0.0) || (x[i] < 0.0 && v[i] > 0.0) {
                                heap.update(i, t_now - x[i] / v[i], EventKind::HitZero);
                            } else {
                                heap.update(i, f64::INFINITY, EventKind::HitZero);
                            }
                        }
                    }
                }
            }
            let (nb, nh) = target.ray_rate_bound(&x, &v);
            bound = nb;
            horizon = nh;
            inc_updates = 0;
        } else {
            // Global velocity refreshment
            sync_all_bps_coords(
                t_now,
                config.burnin_time,
                &mut x,
                &v,
                &mut last_t,
                &mut sum_active_t,
                &mut sum_x,
                &mut sum_x2,
            );
            n_refreshes += 1;
            for i in 0..d {
                if v[i] != 0.0 {
                    v[i] = rng.normal_f64();
                    if (x[i] > 0.0 && v[i] < 0.0) || (x[i] < 0.0 && v[i] > 0.0) {
                        heap.update(i, t_now - x[i] / v[i], EventKind::HitZero);
                    } else {
                        heap.update(i, f64::INFINITY, EventKind::HitZero);
                    }
                }
            }
            t_refresh = t_now - rng.uniform_f64().ln() / config.refresh_rate;
            let (nb, nh) = target.ray_rate_bound(&x, &v);
            bound = nb;
            horizon = nh;
            inc_updates = 0;
        }

        t_ref_bound = t_now;
        t_refl = t_now + bound.sample_time(-rng.uniform_f64().ln()).min(horizon);
    }

    let budget_exhausted = !reached_total_time;
    let simulated_time = if budget_exhausted {
        t_now
    } else {
        config.total_time
    };
    sync_all_bps_coords(
        simulated_time,
        config.burnin_time,
        &mut x,
        &v,
        &mut last_t,
        &mut sum_active_t,
        &mut sum_x,
        &mut sum_x2,
    );

    let eff_t = (simulated_time - config.burnin_time).max(1e-12);
    StickyBpsResult {
        final_x: x,
        simulated_time,
        budget_exhausted,
        inclusion_probs: sum_active_t.iter().map(|&t| t / eff_t).collect(),
        posterior_means: sum_x.iter().map(|&s| s / eff_t).collect(),
        posterior_second_moments: sum_x2.iter().map(|&s| s / eff_t).collect(),
        n_events,
        n_reflections,
        n_refreshes,
        n_sticks,
        n_unsticks,
    }
}
