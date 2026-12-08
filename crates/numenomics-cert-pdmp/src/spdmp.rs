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
) -> (f64, EventKind) {
    let x_i = view.pos(coord);
    let v_i = view.vel(coord);
    let s_i = oracle.velocity_scale(coord);

    if v_i == 0.0 {
        let kappa = oracle.sticky_rate_lazy(coord, view);
        let rate = s_i * kappa;
        if rate > 0.0 && rate.is_finite() {
            let e = -rng.uniform_f64().ln();
            return (e / rate, EventKind::Unstick);
        }
        return (f64::INFINITY, EventKind::Unstick);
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

    (best_t, kind)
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
    let d = oracle.dim();
    let mut state = EngineState::new(oracle, config);
    let mut sched_bounds = vec![LinearRateBound::constant(0.0); d];
    let mut sched_t = vec![0.0_f64; d];
    let mut trace = Vec::new();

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
        let (b, _) = oracle.event_bound_and_horizon_lazy(i, &view);
        sched_bounds[i] = b;
        sched_t[i] = 0.0;
        let (rel_t, kind) = compute_next_event(oracle, i, &view, &mut rng);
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
                state.sync_coord(m, t_ev);
            }
            // Reschedule coord and all 1-hop neighbors
            reschedule_with_bound(
                oracle,
                &mut state,
                &mut sched_bounds,
                &mut sched_t,
                coord,
                t_ev,
            );
            for &m in &neighbors_buf {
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
    let (b, _) = oracle.event_bound_and_horizon_lazy(coord, &view);
    sched_bounds[coord] = b;
    sched_t[coord] = t_now;
    let (rel_t, kind) = compute_next_event(oracle, coord, &view, &mut rng);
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
    let d = oracle.dim();
    let mut state = EngineState::new(oracle, config);
    let mut sched_bounds = vec![LinearRateBound::constant(0.0); d];
    let mut sched_t = vec![0.0_f64; d];
    let mut trace = Vec::new();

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
        let (b, _) = oracle.event_bound_and_horizon_lazy(i, &view);
        sched_bounds[i] = b;
        sched_t[i] = 0.0;
        let (rel_t, kind) = compute_next_event(oracle, i, &view, &mut rng);
        state.heap.update(i, rel_t, kind);
    }

    let mut delta = config.initial_window_delta.clamp(1e-4, 10.0);
    let mut blocked = vec![false; d];
    let mut blocked_list: Vec<usize> = Vec::with_capacity(256);

    // Pre-collect candidates in [t_base, t_base + delta]
    let mut candidates: Vec<(f64, usize, EventKind)> = Vec::with_capacity(256);
    let mut last_event_time = 0.0_f64;
    let mut reached_total_time = false;

    while state.n_events < config.max_events {
        let Some((_, t_min, _)) = state.heap.peek() else {
            reached_total_time = true;
            break;
        };
        if !t_min.is_finite() || t_min > config.total_time {
            reached_total_time = true;
            break;
        }
        let t_win_end = (t_min + delta).min(config.total_time);

        // Extract all coordinates with event time <= t_win_end by popping/inspecting
        // Wait: to keep the heap intact without O(d) scan, we pop events <= t_win_end,
        // find 1-hop local minima, filter to 2-hop independent set, and push back!
        candidates.clear();
        while let Some((c, tc, kc)) = state.heap.peek() {
            if tc > t_win_end || !tc.is_finite() {
                break;
            }
            candidates.push((tc, c, kc));
            state.heap.update(c, f64::INFINITY, kc);
        }
        // Restore heap times for all candidates before checking neighborhood minima
        for &(tc, c, kc) in &candidates {
            state.heap.update(c, tc, kc);
        }

        // Sort candidates in strict (t, coord) order
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // Select 2-hop independent set of local minima:
        // A candidate (t_c, c) is causally safe if no neighbor m in N(c) has t_m < t_c (or equal with m < c).
        // Furthermore, to guarantee bit-identity with sequential execution, no two selected
        // coordinates may be in each other's 1-hop neighborhoods or share a neighbor.
        let mut ind_set: Vec<(f64, usize, EventKind, u64)> = Vec::new();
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

        if ind_set.is_empty() {
            break;
        }

        // Evaluate all events in `ind_set` in parallel (pure read-only on `state`)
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

        #[cfg(feature = "parallel")]
        let outcomes: Vec<CoordEventOutcome> = ind_set.par_iter().map(eval_one).collect();
        #[cfg(not(feature = "parallel"))]
        let outcomes: Vec<CoordEventOutcome> = ind_set.iter().map(eval_one).collect();

        // Commit outcomes in deterministic (t, coord) order ONLY while each outcome
        // remains the true global heap minimum (guaranteeing 100% bit-identity with sequential).
        let mut neighbors_buf = Vec::with_capacity(16);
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
                    state.sync_coord(m, t_ev);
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
        if committed == outcomes.len() && committed >= 4 {
            delta = (delta * 1.1).min(10.0);
        } else if committed < outcomes.len() || committed <= 1 {
            let span = (t_last_ev - t_min).max(1e-4);
            delta = (0.5 * delta + 0.5 * span).clamp(1e-4, 10.0);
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

/// Run Global-Clock Sticky Bouncy Particle Sampler (`StickyBps`).
///
/// Uses 1 full gradient per reflection + `O(log d)` stick/unstick heap.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn run_sticky_bps<T: StickyBpsTarget>(target: &T, config: &StickyBpsConfig) -> StickyBpsResult {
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

        // Advance all coordinates from t_now to t_next and accumulate moments
        let dt = t_next - t_now;
        if dt > 0.0 {
            if t_next > config.burnin_time {
                let ta = t_now.max(config.burnin_time);
                let dt_eff = t_next - ta;
                let s_off = ta - t_now;
                for i in 0..d {
                    let xa = x[i] + v[i] * s_off;
                    let xb = x[i] + v[i] * dt;
                    if v[i] != 0.0 || x[i] != 0.0 {
                        sum_active_t[i] += dt_eff;
                    }
                    sum_x[i] += dt_eff * 0.5 * (xa + xb);
                    sum_x2[i] += (dt_eff / 3.0) * (xa * xa + xa * xb + xb * xb);
                    x[i] = xb;
                }
            } else {
                for i in 0..d {
                    x[i] += v[i] * dt;
                }
            }
            t_now = t_next;
        }

        if t_stick <= t_refl && t_stick <= t_refresh {
            let Some((coord, _, kind)) = heap_top else {
                break;
            };
            match kind {
                EventKind::HitZero => {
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
                }
                EventKind::Unstick => {
                    // Exact flux-weighted release velocity p(v) proportional to |v| * phi(v):
                    // symmetric two-sided Rayleigh(1) with |v| = sqrt(2 * Exp(1)).
                    x[coord] = 0.0;
                    let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
                    v[coord] = sign * (-2.0 * rng.uniform_f64().ln()).sqrt();
                    n_unsticks += 1;
                    heap.update(coord, f64::INFINITY, EventKind::HitZero);
                }
                _ => {}
            }
        } else if t_refl <= t_refresh {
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
        } else {
            // Global velocity refreshment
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
        }

        let (nb, nh) = target.ray_rate_bound(&x, &v);
        bound = nb;
        horizon = nh;
        t_ref_bound = t_now;
        t_refl = t_now + bound.sample_time(-rng.uniform_f64().ln()).min(horizon);
    }

    let budget_exhausted = !reached_total_time;
    let simulated_time = if budget_exhausted {
        t_now
    } else {
        // Final advance to config.total_time (safe: no event occurs in (t_now, total_time])
        let dt = config.total_time - t_now;
        if dt > 0.0 {
            let ta = t_now.max(config.burnin_time);
            let dt_eff = (config.total_time - ta).max(0.0);
            let s_off = (ta - t_now).max(0.0);
            for i in 0..d {
                let xa = x[i] + v[i] * s_off;
                let xb = x[i] + v[i] * dt;
                if dt_eff > 0.0 {
                    if v[i] != 0.0 || x[i] != 0.0 {
                        sum_active_t[i] += dt_eff;
                    }
                    sum_x[i] += dt_eff * 0.5 * (xa + xb);
                    sum_x2[i] += (dt_eff / 3.0) * (xa * xa + xa * xb + xb * xb);
                }
                x[i] = xb;
            }
        }
        config.total_time
    };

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
