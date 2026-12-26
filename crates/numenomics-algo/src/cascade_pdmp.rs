//! Cascade v5.4 Preconditioned Fully-Local Sticky Zig-Zag PDMP sampler.
//!
//! Pure-Rust, `wasm32`-clean implementation (standard library only: zero OS threads, zero
//! `std::time`, zero GPU, zero `unsafe`; all randomness from the counter-based Philox-4x32-10
//! [`Substream`]).
//!
//! Implements the Sticky Zig-Zag piecewise-deterministic Markov process of Bierkens, Grazzi,
//! van der Meulen, and Schauer (2023, *Statistics and Computing*, `10.1007/s11222-022-10180-5`)
//! targeting sparse spike-and-slab measures
//!
//! ```text
//! mu(dx) \propto exp(-U(x)) \prod_{i=1}^d (dx_i + (1 / kappa_i) delta_0(dx_i))
//! ```
//!
//! with two architectural upgrades:
//!
//! 1. **Preconditioned coordinate velocities**: each coordinate `i` moves at velocity
//!    `v_i in {-s_i, 0, +s_i}` with positive scale `s_i = oracle.velocity_scale(i)`. Exact flux
//!    balance at the sticky hyperplane `x_i = 0` requires the unsticking rate `r_unstick = s_i * kappa_i`,
//!    preserving the exact invariant measure `mu` for arbitrary positive preconditioners `s_i > 0`.
//! 2. **Fully-local lazy event engine**: coordinates advance lazily between events using a
//!    4-ary indexed min-heap (`IndexedEventHeap`, zero stale entries or compactions). When
//!    coordinate `i` changes velocity (reflection, hit-zero stick, or unstick), only `i` and
//!    `oracle.neighbors(i)` are rescheduled in `O(deg(i) log_4 d)` time, and continuous-time
//!    posterior inclusion probabilities, means, and second moments are accumulated analytically
//!    via exact piecewise-linear path integration.
//!
//! Includes three high-dimensional production oracles from Bierkens et al. (2023):
//! - [`SparseGaussianMrfOracle`] (Sec. 4.2): spatially structured sparse image denoising on 2D grids.
//! - [`SparseLogisticSubsampleOracle`] (Sec. 4.3): high-dimensional sparse logistic regression with
//!   exact unbiased control-variate `O(1)` subsampling.
//! - [`SparsePrecisionCholeskyOracle`] (Sec. 4.4): sparse lower-triangular Cholesky precision
//!   estimation with decoupled column updates and exact log-barrier horizon bounds.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::module_name_repetitions
)]

use numenomics_core::rng::{PhaseDomain, Substream};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Core types & LocalFactorOracle trait
// ---------------------------------------------------------------------------

/// Affine upper bound `lambda_bar(s) = max(0, a + b * s)` for `s >= 0` on a coordinate's
/// Poisson reflection rate.
///
/// Supports exact closed-form inversion of `\int_0^tau max(0, a + b * s) ds = E` for any
/// exponential draw `E ~ Exp(1)` and any real `(a, b)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LinearRateBound {
    /// Intercept `a` at elapsed time `s = 0`.
    pub a: f64,
    /// Slope `b` with respect to elapsed time `s >= 0`.
    pub b: f64,
}

impl LinearRateBound {
    /// Construct a new affine rate bound `max(0, a + b * s)`.
    #[inline]
    #[must_use]
    pub const fn new(a: f64, b: f64) -> Self {
        Self { a, b }
    }

    /// Construct a constant rate bound `max(0, rate)`.
    #[inline]
    #[must_use]
    pub const fn constant(rate: f64) -> Self {
        Self { a: rate, b: 0.0 }
    }

    /// Evaluate the bound `max(0, a + b * s)` at `s >= 0`.
    #[inline]
    #[must_use]
    pub fn eval(self, s: f64) -> f64 {
        (self.a + self.b * s).max(0.0)
    }

    /// Exact closed-form inversion of `\int_0^tau max(0, a + b * s) ds = exp1_draw`.
    ///
    /// Returns `f64::INFINITY` when the total integrated rate over `[0, infinity)` is strictly
    /// less than `exp1_draw` (i.e. no Poisson event occurs under this bound).
    #[inline]
    #[must_use]
    pub fn sample_time(self, exp1_draw: f64) -> f64 {
        debug_assert!(exp1_draw > 0.0);
        let a = self.a;
        let b = self.b;

        if b == 0.0 {
            if a > 0.0 {
                return exp1_draw / a;
            }
            return f64::INFINITY;
        }

        if b > 0.0 {
            if a == 0.0 {
                (2.0 * exp1_draw / b).sqrt()
            } else if a > 0.0 {
                // Overflow-free & cancellation-free Citardauq root of 0.5*b*tau^2 + a*tau - E = 0.
                // Using hypot(a, sqrt(2*b*E)) avoids overflow in a*a even for a ~ 1e200.
                let two_b_e = 2.0 * b * exp1_draw;
                if two_b_e.is_finite() {
                    let disc = a.hypot(two_b_e.sqrt());
                    (2.0 * exp1_draw) / (a + disc)
                } else {
                    // 2*b*E overflowed -> scale by sqrt(b) safely: tau ~ sqrt(2*E / b).
                    (2.0 * exp1_draw / b).sqrt()
                }
            } else {
                // Rate is 0 on [0, -a / b], then increases linearly with slope b.
                (-a / b) + (2.0 * exp1_draw / b).sqrt()
            }
        } else {
            // b < 0: rate decreases linearly from a to 0 at t_zero = -a / b.
            if a <= 0.0 {
                return f64::INFINITY;
            }
            // Overflow-free check for 2 * (-b) * E < a^2 without squaring a.
            let ratio = ((2.0 * (-b)) * (exp1_draw / a)) / a;
            if !ratio.is_finite() || ratio >= 1.0 {
                return f64::INFINITY;
            }
            let disc = a * (1.0 - ratio).sqrt();
            (2.0 * exp1_draw) / (a + disc)
        }
    }
}

/// Read-only view of the lazy piecewise-linear trajectory at the current event time `t_now`.
///
/// Enables subsampled oracles to query `x_k(t_now) = x[k] + v[k] * (t_now - last_t[k])` for
/// arbitrary coordinates in `O(1)` without forcing an `O(d)` state synchronization.
#[derive(Debug)]
pub struct LazyCoordState<'a> {
    x: &'a [f64],
    v: &'a [f64],
    last_t: &'a [f64],
    t_now: f64,
    scaled_ref_dist_sq: Option<f64>,
}

impl LazyCoordState<'_> {
    /// Exact position of `coord` at the current event time.
    #[inline]
    #[must_use]
    pub fn pos(&self, coord: usize) -> f64 {
        self.x[coord] + self.v[coord] * (self.t_now - self.last_t[coord])
    }

    /// Current velocity of `coord`.
    #[inline]
    #[must_use]
    pub fn vel(&self, coord: usize) -> f64 {
        self.v[coord]
    }

    /// Current simulation clock time.
    #[inline]
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.t_now
    }

    /// Ambient state dimension.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.x.len()
    }

    /// Engine-tracked `O(1)` weighted squared distance `sum_k ((x_k(t_now) - x_ref[k]) * inv_s[k])^2`
    /// when the oracle provides [`LocalFactorOracle::scaled_ref_metric`].
    #[inline]
    #[must_use]
    pub const fn scaled_ref_dist_sq(&self) -> Option<f64> {
        self.scaled_ref_dist_sq
    }
}

/// Factor-graph oracle for the Preconditioned Fully-Local Sticky Zig-Zag PDMP sampler.
///
/// Implementors define the slab potential partial derivatives `\partial_i U(x) = -\partial_i log pi_slab(x)`,
/// local dependency neighborhood, affine reflection-rate upper bound, per-coordinate sticky rate
/// `kappa_i >= 0`, and optional positive velocity preconditioner `s_i > 0`.
pub trait LocalFactorOracle {
    /// State dimension `d`.
    fn dim(&self) -> usize;

    /// Indices whose partial derivative or event bound depends on `coord`.
    ///
    /// May omit or include `coord` itself; the engine always synchronizes and reschedules `coord`.
    fn neighbors(&self, coord: usize) -> &[usize];

    /// Partial derivative `\partial_{coord} U(x) = -\partial_{coord} log pi_slab(x)`.
    ///
    /// Evaluated in `O(deg(coord))` time; the engine guarantees `x[m]` is synchronized at the
    /// current time for `coord` and all `m` in `neighbors(coord)`.
    fn partial_deriv(&self, coord: usize, x: &[f64]) -> f64;

    /// Affine upper bound `\bar{\lambda}_{coord}(s) = max(0, a + b * s)` dominating the realized
    /// positive reflection rate `max(0, v_{coord} * g_hat_{coord}(x + s * v, xi))` almost surely
    /// for `s in [0, bound_horizon]` (for exact oracles `g_hat == \partial U`; for subsampled
    /// oracles, the envelope must dominate every realization of [`Self::eval_partial_deriv_lazy`]).
    fn event_bound(&self, coord: usize, x: &[f64], v: &[f64]) -> LinearRateBound;

    /// Sticky unsticking parameter `kappa_i >= 0` for coordinate `coord`.
    ///
    /// The target marginal weight at `x_i = 0` relative to Lebesgue slab density is `1 / kappa_i`.
    /// Return `0.0` to disable sticking for `coord` (pure continuous Zig-Zag coordinate).
    fn sticky_rate(&self, coord: usize) -> f64;

    /// Preconditioned coordinate velocity magnitude `s_i > 0` (`v_i in {-s_i, 0, +s_i}`).
    ///
    /// Exact flux balance at `x_i = 0` uses unsticking rate `s_i * kappa_i`, preserving the exact
    /// invariant measure for any positive `s_i`. Defaults to `1.0`.
    fn velocity_scale(&self, _coord: usize) -> f64 {
        1.0
    }

    /// Maximum validity horizon `h > 0` for [`Self::event_bound`] starting from `(x, v)`.
    ///
    /// Defaults to `f64::INFINITY` (globally valid affine bound). When finite and the sampled
    /// Poisson time exceeds `h`, the engine advances only `coord` to `t + h` and recomputes its
    /// bound without modifying velocity or rescheduling neighbors.
    fn bound_horizon(&self, _coord: usize, _x: &[f64], _v: &[f64]) -> f64 {
        f64::INFINITY
    }

    /// Affine upper bound using full lazy state access at `t_now`.
    ///
    /// Defaults to calling [`Self::event_bound`] on the synchronized local neighborhood.
    fn event_bound_lazy(&self, coord: usize, state: &LazyCoordState<'_>) -> LinearRateBound {
        self.event_bound(coord, state.x, state.v)
    }

    /// Maximum validity horizon using full lazy state access at `t_now`.
    ///
    /// Defaults to calling [`Self::bound_horizon`] on the synchronized local neighborhood.
    fn bound_horizon_lazy(&self, coord: usize, state: &LazyCoordState<'_>) -> f64 {
        self.bound_horizon(coord, state.x, state.v)
    }

    /// Combined `(event_bound_lazy, bound_horizon_lazy)` query at `t_now`.
    ///
    /// Oracles whose bound and horizon share intermediate computations (such as global norms or
    /// barrier terms) can override this to compute both in a single pass.
    #[inline]
    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        (
            self.event_bound_lazy(coord, state),
            self.bound_horizon_lazy(coord, state),
        )
    }

    /// Returns `true` when `neighbors(i)` forms a closed clique (for every `j in neighbors(i)`,
    /// `neighbors(j)` is a subset of `{i} U neighbors(i)`), allowing the engine to skip redundant
    /// 2-hop neighbor synchronization loops.
    #[inline]
    fn neighbors_are_clique(&self) -> bool {
        false
    }

    /// Optional `(x_ref, inv_scale)` metric slices enabling the engine to track
    /// `sum_k ((x_k(t_now) - x_ref[k]) * inv_scale[k])^2` in amortized `O(1)` per event
    /// and expose it via [`LazyCoordState::scaled_ref_dist_sq`].
    #[inline]
    fn scaled_ref_metric(&self) -> Option<(&[f64], &[f64])> {
        None
    }

    /// Evaluate the exact or unbiased subsampled partial derivative `g_hat_{coord}(x, xi)` at
    /// `t_now` using lazy state access and deterministic `Substream` randomness.
    ///
    /// **Exactness contract for randomized/subsampled oracles:**
    /// 1. `E[g_hat_{coord}(x, xi)] = \partial_{coord} U(x)` (unbiased),
    /// 2. The law of `g_hat_{coord}(x, xi)` is independent of the velocity sign `sgn(v_{coord})`,
    /// 3. The bound returned by [`Self::event_bound_lazy`] dominates the **realized** positive
    ///    rate `max(0, v_{coord} * g_hat_{coord}(x, xi))` almost surely (e.g., via control-variate
    ///    Lipschitz bounds as in [`SparseLogisticSubsampleOracle`]).
    ///
    /// Defaults to calling [`Self::partial_deriv`] on the synchronized local neighborhood.
    fn eval_partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
        _rng: &mut Substream,
    ) -> f64 {
        self.partial_deriv(coord, state.x)
    }

    /// Optional oracle-specific default initial state used when [`StickyZigZagConfig::init_x`]
    /// is `None` (e.g., strictly positive diagonal for Cholesky precision factors).
    fn default_init(&self) -> Option<Vec<f64>> {
        None
    }

    /// Optional oracle-specific specialized runner for [`run_sticky_zigzag`].
    ///
    /// Oracles with exact block factorization (such as decoupled columns in
    /// [`SparsePrecisionCholeskyOracle`]) can override this to execute an exact specialized
    /// engine (e.g., per-column L1-resident heaps, `O(p)` cached matrix-vector updates, and
    /// deterministic Rayon column parallelism) preserving the invariant PDMP law.
    fn run_specialized_sticky_zigzag(
        &self,
        _config: &StickyZigZagConfig,
    ) -> Option<StickyZigZagResult> {
        None
    }
}

// ---------------------------------------------------------------------------
// Engine configuration, result, and runner
// ---------------------------------------------------------------------------

/// Configuration for [`run_sticky_zigzag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StickyZigZagConfig {
    /// Total PDMP clock horizon `T > 0`.
    pub total_time: f64,
    /// Burn-in clock duration `T_burn in [0, total_time)` excluded from posterior integrals.
    pub burnin_time: f64,
    /// Hard upper bound on processed heap events (safety cap for bounded budgets).
    pub max_events: u64,
    /// Root seed for the deterministic Philox-4x32-10 [`Substream`].
    pub seed: u64,
    /// Logical chain identifier for [`Substream`].
    pub chain_id: u32,
    /// Number of evenly-spaced trajectory snapshots to record over `(burnin_time, total_time]`.
    /// Set to `0` to skip snapshot allocation.
    pub n_snapshots: usize,
    /// Optional initial position vector of length `d`.
    pub init_x: Option<Vec<f64>>,
    /// Optional initial velocity signs (`>= 0.0` -> `+s_i`, `< 0.0` -> `-s_i`) of length `d`.
    pub init_sign: Option<Vec<f64>>,
}

impl Default for StickyZigZagConfig {
    fn default() -> Self {
        Self {
            total_time: 100.0,
            burnin_time: 20.0,
            max_events: 50_000_000,
            seed: 42,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None,
            init_sign: None,
        }
    }
}

/// Output summary of [`run_sticky_zigzag`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StickyZigZagResult {
    /// Exact continuous-time posterior inclusion probability `P(x_i != 0)` for each coordinate.
    pub inclusion_probs: Vec<f64>,
    /// Exact continuous-time posterior mean `E[x_i]` for each coordinate.
    pub posterior_mean: Vec<f64>,
    /// Exact continuous-time posterior standard deviation `SD(x_i)` for each coordinate.
    pub posterior_sd: Vec<f64>,
    /// Optional evenly-spaced trajectory snapshots of length `n_snapshots`.
    pub snapshots: Vec<Vec<f64>>,
    /// Total valid events processed (reflections + thinning rejects + sticks + unsticks + refreshes).
    pub n_events: u64,
    /// Accepted Poisson velocity reflections.
    pub n_reflections: u64,
    /// Number of hit-zero sticky freeze events.
    pub n_stick_events: u64,
    /// Rejected Poisson thinning proposals.
    pub n_thin_rejects: u64,
    /// Diagnostic count of thinning checks where `lambda_actual > lambda_bar` beyond numerical tolerance.
    /// Always `0` for valid upper bounds.
    pub n_bound_violations: u64,
    /// Final simulation clock time reached.
    pub final_time: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum EventKind {
    Reflection,
    HitZero,
    Unstick,
    Refresh,
}

const NOT_IN_HEAP: u32 = u32::MAX;
const MAX_HEAP_DIM: usize = 0x1FFF_FFFF;

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    time: f64,
    coord: u32,
    kind: EventKind,
}

#[inline]
fn heap_entry_less(a: &HeapEntry, b: &HeapEntry) -> bool {
    a.time
        .total_cmp(&b.time)
        .then_with(|| a.coord.cmp(&b.coord))
        .is_lt()
}

/// Compact 4-ary indexed min-heap with `O(log_4 d)` in-place updates, zero stale entries,
/// and exact `(time.total_cmp, coord)` ordering.
struct IndexedEventHeap {
    entries: Vec<HeapEntry>,
    pos: Vec<u32>,
}

impl IndexedEventHeap {
    fn new(dim: usize) -> Self {
        assert!(
            dim <= MAX_HEAP_DIM,
            "IndexedEventHeap dimension exceeds MAX_HEAP_DIM (0x1FFF_FFFF)"
        );
        Self {
            entries: Vec::with_capacity(dim),
            pos: vec![NOT_IN_HEAP; dim],
        }
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize) {
        let item = self.entries[idx];
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            let p_entry = self.entries[parent];
            if heap_entry_less(&item, &p_entry) {
                self.entries[idx] = p_entry;
                self.pos[p_entry.coord as usize] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.entries[idx] = item;
        self.pos[item.coord as usize] = idx as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.entries.len();
        let item = self.entries[idx];
        loop {
            let first = (idx << 2) + 1;
            if first >= len {
                break;
            }
            let end = (first + 4).min(len);
            let mut best = first;
            let mut best_entry = self.entries[first];
            let mut c = first + 1;
            while c < end {
                let cand = self.entries[c];
                if heap_entry_less(&cand, &best_entry) {
                    best = c;
                    best_entry = cand;
                }
                c += 1;
            }
            if heap_entry_less(&best_entry, &item) {
                self.entries[idx] = best_entry;
                self.pos[best_entry.coord as usize] = idx as u32;
                idx = best;
            } else {
                break;
            }
        }
        self.entries[idx] = item;
        self.pos[item.coord as usize] = idx as u32;
    }

    #[inline]
    fn upsert(&mut self, coord: usize, time: f64, kind: EventKind) {
        let entry = HeapEntry {
            time,
            coord: coord as u32,
            kind,
        };
        let p = self.pos[coord];
        if p == NOT_IN_HEAP {
            let idx = self.entries.len();
            self.entries.push(entry);
            self.sift_up(idx);
        } else {
            let idx = p as usize;
            let old = self.entries[idx];
            self.entries[idx] = entry;
            if heap_entry_less(&entry, &old) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
    }

    #[inline]
    fn remove(&mut self, coord: usize) {
        let p = self.pos[coord];
        if p == NOT_IN_HEAP {
            return;
        }
        self.pos[coord] = NOT_IN_HEAP;
        let idx = p as usize;
        let last = self.entries.pop().expect("heap non-empty when pos valid");
        if idx < self.entries.len() {
            let old = self.entries[idx];
            self.entries[idx] = last;
            self.pos[last.coord as usize] = idx as u32;
            if heap_entry_less(&last, &old) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
    }

    #[inline]
    fn is_pending_hit_zero_at(&self, coord: usize, t_now: f64) -> bool {
        let p = self.pos[coord];
        if p == NOT_IN_HEAP {
            return false;
        }
        let entry = self.entries[p as usize];
        entry.kind == EventKind::HitZero && entry.time <= t_now
    }

    #[inline]
    fn pop(&mut self) -> Option<HeapEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let top = self.entries[0];
        self.pos[top.coord as usize] = NOT_IN_HEAP;
        let last = self.entries.pop().expect("heap non-empty");
        if !self.entries.is_empty() {
            self.entries[0] = last;
            self.pos[last.coord as usize] = 0;
            self.sift_down(0);
        }
        Some(top)
    }
}

struct LazyStats {
    burnin_time: f64,
    total_time: f64,
    active_time: Vec<f64>,
    mean_int: Vec<f64>,
    sq_int: Vec<f64>,
}

impl LazyStats {
    fn new(dim: usize, burnin_time: f64, total_time: f64) -> Self {
        Self {
            burnin_time,
            total_time,
            active_time: vec![0.0; dim],
            mean_int: vec![0.0; dim],
            sq_int: vec![0.0; dim],
        }
    }

    /// Advance coordinate `k` from `last_t[k]` to `t_now`, accumulating exact continuous-time
    /// piecewise-linear path integrals over `[burnin_time, total_time]`.
    #[inline]
    fn advance_coord(
        &mut self,
        k: usize,
        t_now: f64,
        x: &mut [f64],
        v: &[f64],
        last_t: &mut [f64],
    ) -> bool {
        let t_prev = last_t[k];
        if t_now <= t_prev {
            return false;
        }
        let vk = v[k];
        let x_old = x[k];
        let dt = t_now - t_prev;
        let x_new = x_old + vk * dt;

        let t0 = t_prev.max(self.burnin_time);
        let t1 = t_now.min(self.total_time);
        if t1 > t0 && vk != 0.0 {
            let obs_dt = t1 - t0;
            let x0 = x_old + vk * (t0 - t_prev);
            let x1 = x_old + vk * (t1 - t_prev);
            self.active_time[k] += obs_dt;
            self.mean_int[k] += f64::midpoint(x0, x1) * obs_dt;
            self.sq_int[k] += (x0 * x0 + x0 * x1 + x1 * x1) * (obs_dt / 3.0);
        }

        x[k] = x_new;
        last_t[k] = t_now;
        vk != 0.0
    }
}

/// Amortized `O(1)` tracker for `sum_k ((x_k(t) - x_ref[k]) * inv_s[k])^2` along a
/// piecewise-linear lazy trajectory, with periodic re-anchoring to prevent drift.
struct RefDistTracker<'a> {
    x_ref: &'a [f64],
    inv_s: &'a [f64],
    t_anchor: f64,
    a: Vec<f64>,
    b: Vec<f64>,
    sum_a2: f64,
    sum_ab: f64,
    sum_b2: f64,
    err_a2: f64,
    err_ab: f64,
    err_b2: f64,
    updates_since_anchor: u32,
}

impl<'a> RefDistTracker<'a> {
    fn new(x_ref: &'a [f64], inv_s: &'a [f64], x: &[f64], v: &[f64]) -> Self {
        let d = x.len();
        let mut a = Vec::with_capacity(d);
        let mut b = Vec::with_capacity(d);
        let mut sum_a2 = 0.0_f64;
        let mut sum_ab = 0.0_f64;
        let mut sum_abs_ab = 0.0_f64;
        let mut sum_b2 = 0.0_f64;
        let mut init_err_a2 = 0.0_f64;
        let mut init_err_ab = 0.0_f64;
        for k in 0..d {
            let inv_sk = inv_s[k];
            let ak = (x[k] - x_ref[k]) * inv_sk;
            let bk = v[k] * inv_sk;
            a.push(ak);
            b.push(bk);
            let a2 = ak * ak;
            sum_a2 += a2;
            let ab = ak * bk;
            sum_ab += ab;
            sum_abs_ab += ab.abs();
            sum_b2 += bk * bk;
            let x_scale = (x[k].abs() + x_ref[k].abs()) * inv_sk;
            let eps_a = 4.0 * f64::EPSILON * x_scale;
            init_err_a2 += 2.0 * ak.abs() * eps_a + eps_a * eps_a;
            init_err_ab += eps_a * bk.abs();
        }
        let gamma_d = ((d as f64) + 4.0) * f64::EPSILON;
        Self {
            x_ref,
            inv_s,
            t_anchor: 0.0,
            a,
            b,
            sum_a2,
            sum_ab,
            sum_b2,
            err_a2: gamma_d * sum_a2 + init_err_a2,
            err_ab: gamma_d * sum_abs_ab + init_err_ab,
            err_b2: gamma_d * sum_b2,
            updates_since_anchor: 0,
        }
    }

    #[inline]
    fn query_upper(&self, t_now: f64) -> Option<f64> {
        let dt = t_now - self.t_anchor;
        let adt = dt.abs();
        let dt2 = dt * dt;
        let raw = self.sum_a2 + dt * (2.0 * self.sum_ab + dt * self.sum_b2);
        // Conservative Higham forward-error bound covering both initial O(d) summation error
        // (e.g. small terms absorbed into a 2^54 outlier) and incremental update / quadratic
        // evaluation rounding errors, guaranteeing `upper >= exact_dist_sq` in O(1) time.
        let quad_round = 8.0
            * f64::EPSILON
            * (self.sum_a2.abs() + 2.0 * adt * self.sum_ab.abs() + dt2 * self.sum_b2.abs());
        let total_err = self.err_a2 + 2.0 * adt * self.err_ab + dt2 * self.err_b2 + quad_round;
        let upper = raw.max(0.0) + total_err;
        upper.is_finite().then_some(upper)
    }

    #[inline]
    fn update_coord(&mut self, k: usize, t_now: f64, xk: f64, vk: f64) {
        let old_a = self.a[k];
        let old_b = self.b[k];
        let old_a2 = old_a * old_a;
        let old_ab = old_a * old_b;
        let old_b2 = old_b * old_b;
        self.sum_a2 -= old_a2;
        self.sum_ab -= old_ab;
        self.sum_b2 -= old_b2;

        let dt = t_now - self.t_anchor;
        let inv_sk = self.inv_s[k];
        let new_b = vk * inv_sk;
        let shift = (xk - self.x_ref[k]) * inv_sk;
        let new_a = shift - new_b * dt;
        let new_a2 = new_a * new_a;
        let new_ab = new_a * new_b;
        let new_b2 = new_b * new_b;
        self.a[k] = new_a;
        self.b[k] = new_b;
        self.sum_a2 += new_a2;
        self.sum_ab += new_ab;
        self.sum_b2 += new_b2;

        let a_mag = (xk.abs() + self.x_ref[k].abs()) * inv_sk + (new_b * dt).abs();
        let eps_a = 4.0 * f64::EPSILON * a_mag;
        self.err_a2 += 4.0 * f64::EPSILON * (self.sum_a2.abs() + old_a2 + new_a2)
            + 2.0 * new_a.abs() * eps_a
            + eps_a * eps_a;
        self.err_ab += 4.0 * f64::EPSILON * (self.sum_ab.abs() + old_ab.abs() + new_ab.abs())
            + eps_a * new_b.abs();
        self.err_b2 += 4.0 * f64::EPSILON * (self.sum_b2.abs() + old_b2 + new_b2);
        self.updates_since_anchor += 1;
    }

    #[inline]
    fn maybe_reanchor(&mut self, t_now: f64, x: &[f64], v: &[f64], last_t: &[f64]) {
        // Amortize the O(d) re-anchor strictly over >= max(d, 2048) local coordinate updates
        // so event cost stays O(1) amortized even when only a few coordinates are active in
        // very high dimension (no clock-driven O(d) full-vector scans).
        let threshold = (self.a.len().max(2048)).min(u32::MAX as usize) as u32;
        if self.updates_since_anchor < threshold {
            return;
        }
        self.reanchor_now(t_now, x, v, last_t);
    }

    fn reanchor_now(&mut self, t_now: f64, x: &[f64], v: &[f64], last_t: &[f64]) {
        self.t_anchor = t_now;
        self.updates_since_anchor = 0;
        let d = self.a.len();
        let mut sa2 = 0.0_f64;
        let mut sab = 0.0_f64;
        let mut s_abs_ab = 0.0_f64;
        let mut sb2 = 0.0_f64;
        let mut pos_err_a2 = 0.0_f64;
        let mut pos_err_ab = 0.0_f64;
        for k in 0..d {
            let inv_sk = self.inv_s[k];
            let drift = v[k] * (t_now - last_t[k]);
            // Subtract x_ref before adding drift so large equal offsets (x_k = x_ref_k = 2^54)
            // cancel exactly instead of absorbing small drift increments, and bound residual
            // binary64 error against `(|x_k| + |x_ref_k| + |drift|) * inv_sk`.
            let ak = ((x[k] - self.x_ref[k]) + drift) * inv_sk;
            let bk = v[k] * inv_sk;
            self.a[k] = ak;
            self.b[k] = bk;
            sa2 += ak * ak;
            let ab = ak * bk;
            sab += ab;
            s_abs_ab += ab.abs();
            sb2 += bk * bk;
            let x_scale = (x[k].abs() + self.x_ref[k].abs() + drift.abs()) * inv_sk;
            let eps_a = 4.0 * f64::EPSILON * x_scale;
            pos_err_a2 += 2.0 * ak.abs() * eps_a + eps_a * eps_a;
            pos_err_ab += eps_a * bk.abs();
        }
        let gamma_d = ((d as f64) + 4.0) * f64::EPSILON;
        self.sum_a2 = sa2;
        self.sum_ab = sab;
        self.sum_b2 = sb2;
        self.err_a2 = gamma_d * sa2 + pos_err_a2;
        self.err_ab = gamma_d * s_abs_ab + pos_err_ab;
        self.err_b2 = gamma_d * sb2;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn schedule_coord<O: LocalFactorOracle>(
    oracle: &O,
    k: usize,
    t_now: f64,
    total_time: f64,
    x: &[f64],
    v: &[f64],
    last_t: &[f64],
    inv_unstick_rate: &[f64],
    has_sticky: &[bool],
    scaled_ref_dist_sq: Option<f64>,
    bound_a: &mut [f64],
    bound_b: &mut [f64],
    bound_t0: &mut [f64],
    heap: &mut IndexedEventHeap,
    rng: &mut Substream,
) {
    let vk = v[k];

    if vk == 0.0 {
        // Stuck at x_k = 0: exact preconditioned flux balance requires rate s_k * kappa_k.
        let inv_rate = inv_unstick_rate[k];
        if inv_rate > 0.0 {
            let e_draw = -rng.uniform_f64().ln();
            let t_ev = t_now + e_draw * inv_rate;
            if t_ev < total_time {
                heap.upsert(k, t_ev, EventKind::Unstick);
                return;
            }
        }
        heap.remove(k);
        return;
    }

    let state = LazyCoordState {
        x,
        v,
        last_t,
        t_now,
        scaled_ref_dist_sq,
    };
    let (bound, horizon) = oracle.event_bound_and_horizon_lazy(k, &state);
    bound_a[k] = bound.a;
    bound_b[k] = bound.b;
    bound_t0[k] = t_now;

    let e_draw = -rng.uniform_f64().ln();
    let dt_refl = bound.sample_time(e_draw);

    let dt_hit = if x[k] * vk < 0.0 && has_sticky[k] {
        -x[k] / vk
    } else {
        f64::INFINITY
    };

    let (mut dt_next, mut kind) = if dt_refl <= horizon {
        (dt_refl, EventKind::Reflection)
    } else {
        (horizon, EventKind::Refresh)
    };

    if dt_hit <= dt_next {
        dt_next = dt_hit;
        kind = EventKind::HitZero;
    }

    if dt_next.is_finite() {
        let t_ev = t_now + dt_next;
        if t_ev < total_time {
            heap.upsert(k, t_ev, kind);
            return;
        }
    }
    heap.remove(k);
}

/// Run the Preconditioned Fully-Local Sticky Zig-Zag PDMP sampler.
///
/// # Panics
///
/// Panics if `config.total_time <= 0.0`, `config.burnin_time < 0.0`,
/// `config.burnin_time > config.total_time`, or if provided `init_x` / `init_sign` lengths
/// do not match `oracle.dim()`.
#[must_use]
pub fn run_sticky_zigzag<O: LocalFactorOracle>(
    oracle: &O,
    config: &StickyZigZagConfig,
) -> StickyZigZagResult {
    let d = oracle.dim();
    assert!(
        config.total_time.is_finite() && config.total_time > 0.0,
        "total_time must be finite and positive"
    );
    assert!(
        config.burnin_time.is_finite()
            && config.burnin_time >= 0.0
            && config.burnin_time <= config.total_time,
        "burnin_time must lie in [0, total_time]"
    );

    if d == 0 {
        return StickyZigZagResult {
            inclusion_probs: Vec::new(),
            posterior_mean: Vec::new(),
            posterior_sd: Vec::new(),
            snapshots: Vec::new(),
            n_events: 0,
            n_reflections: 0,
            n_stick_events: 0,
            n_thin_rejects: 0,
            n_bound_violations: 0,
            final_time: config.total_time,
        };
    }

    if let Some(ref init_x) = config.init_x {
        assert_eq!(init_x.len(), d, "init_x length must equal oracle.dim()");
    }
    if let Some(ref signs) = config.init_sign {
        assert_eq!(signs.len(), d, "init_sign length must equal oracle.dim()");
    }

    if let Some(specialized) = oracle.run_specialized_sticky_zigzag(config) {
        return specialized;
    }

    let mut rng = Substream::new(config.seed, PhaseDomain::Production, config.chain_id, 0);

    let mut x = if let Some(ref init_x) = config.init_x {
        init_x.clone()
    } else if let Some(default_x) = oracle.default_init() {
        assert_eq!(
            default_x.len(),
            d,
            "oracle.default_init() length must equal oracle.dim()"
        );
        default_x
    } else {
        vec![0.0; d]
    };

    let mut v = vec![0.0; d];
    let mut frozen_sign = vec![0.0; d];
    let mut last_t = vec![0.0; d];
    let mut inv_unstick_rate = vec![0.0; d];
    let mut has_sticky = vec![false; d];
    let mut bound_a = vec![0.0; d];
    let mut bound_b = vec![0.0; d];
    let mut bound_t0 = vec![0.0; d];

    for k in 0..d {
        let scale = oracle.velocity_scale(k);
        assert!(
            scale.is_finite() && scale > 0.0,
            "velocity_scale({k}) must be finite and positive"
        );
        let dir = if let Some(ref signs) = config.init_sign {
            if signs[k] < 0.0 { -1.0 } else { 1.0 }
        } else {
            let g0 = oracle.partial_deriv(k, &x);
            if g0 > 0.0 {
                -1.0
            } else if g0 < 0.0 {
                1.0
            } else if rng.uniform_f64() < 0.5 {
                -1.0
            } else {
                1.0
            }
        };
        let signed_vel = dir * scale;
        frozen_sign[k] = signed_vel;
        let kappa = oracle.sticky_rate(k);
        assert!(
            kappa.is_finite() && kappa >= 0.0,
            "sticky_rate({k}) must be finite and non-negative"
        );
        let unstick_rate = scale * kappa;
        if unstick_rate > 0.0 {
            inv_unstick_rate[k] = 1.0 / unstick_rate;
        }
        has_sticky[k] = kappa > 0.0;
        // Always launch active at t = 0 (pointing downhill when init_sign is None) so strong
        // signals immediately enter the slab rather than waiting O(1 / (s_k * kappa)) stuck at 0.
        v[k] = signed_vel;
    }

    let mut stats = LazyStats::new(d, config.burnin_time, config.total_time);
    let mut heap = IndexedEventHeap::new(d);
    let mut ref_tracker = oracle
        .scaled_ref_metric()
        .map(|(x_ref, inv_s)| RefDistTracker::new(x_ref, inv_s, &x, &v));

    // Precompute snapshot timestamps evenly spaced in (burnin_time, total_time].
    let snap_times: Vec<f64> = if config.n_snapshots > 0 && config.total_time > config.burnin_time {
        let span = config.total_time - config.burnin_time;
        let m = config.n_snapshots;
        (1..=m)
            .map(|idx| config.burnin_time + span * (idx as f64) / (m as f64))
            .collect()
    } else {
        Vec::new()
    };
    let mut snapshots: Vec<Vec<f64>> = Vec::with_capacity(snap_times.len());
    let mut next_snap_idx = 0_usize;

    // Initial schedule for all coordinates at t = 0.0.
    let init_ref_dist_sq = ref_tracker.as_ref().and_then(|tr| tr.query_upper(0.0));
    for k in 0..d {
        schedule_coord(
            oracle,
            k,
            0.0,
            config.total_time,
            &x,
            &v,
            &last_t,
            &inv_unstick_rate,
            &has_sticky,
            init_ref_dist_sq,
            &mut bound_a,
            &mut bound_b,
            &mut bound_t0,
            &mut heap,
            &mut rng,
        );
    }

    let mut n_events = 0_u64;
    let mut n_reflections = 0_u64;
    let mut n_stick_events = 0_u64;
    let mut n_thin_rejects = 0_u64;
    let mut n_bound_violations = 0_u64;
    let mut current_time = 0.0_f64;
    let mut hit_max_events = false;
    let clique_neighbors = oracle.neighbors_are_clique();

    while let Some(ev) = heap.pop() {
        if ev.time >= config.total_time {
            break;
        }
        if n_events >= config.max_events {
            hit_max_events = true;
            break;
        }

        let t_now = ev.time;
        let i = ev.coord as usize;

        // Record any snapshots that fall at or before t_now (velocities are constant since last_t).
        while next_snap_idx < snap_times.len() && snap_times[next_snap_idx] <= t_now {
            let ts = snap_times[next_snap_idx];
            let mut snap = Vec::with_capacity(d);
            for k in 0..d {
                snap.push(x[k] + v[k] * (ts - last_t[k]));
            }
            snapshots.push(snap);
            next_snap_idx += 1;
        }

        current_time = t_now;
        n_events += 1;

        // Synchronize coordinate i and its direct neighbors to t_now, updating RefDistTracker
        // on every stored position advance so accumulated binary64 rounding stays bounded.
        if stats.advance_coord(i, t_now, &mut x, &v, &mut last_t)
            && let Some(ref mut tr) = ref_tracker
        {
            tr.update_coord(i, t_now, x[i], v[i]);
        }
        let nbrs_i = oracle.neighbors(i);
        for &m in nbrs_i {
            if stats.advance_coord(m, t_now, &mut x, &v, &mut last_t)
                && let Some(ref mut tr) = ref_tracker
            {
                tr.update_coord(m, t_now, x[m], v[m]);
            }
        }

        let mut velocity_changed = false;

        match ev.kind {
            EventKind::Reflection => {
                let state = LazyCoordState {
                    x: &x,
                    v: &v,
                    last_t: &last_t,
                    t_now,
                    scaled_ref_dist_sq: None,
                };
                let grad_i = oracle.eval_partial_deriv_lazy(i, &state, &mut rng);
                let lambda_actual = (v[i] * grad_i).max(0.0);
                let elapsed = (t_now - bound_t0[i]).max(0.0);
                let lambda_bar = (bound_a[i] + bound_b[i] * elapsed).max(0.0);

                if lambda_actual > lambda_bar * (1.0 + 1e-8) + 1e-10 {
                    n_bound_violations += 1;
                }

                let u = rng.uniform_f64();
                if lambda_bar > 0.0 && u * lambda_bar <= lambda_actual {
                    v[i] = -v[i];
                    n_reflections += 1;
                    velocity_changed = true;
                } else {
                    n_thin_rejects += 1;
                }
            }
            EventKind::HitZero => {
                x[i] = 0.0;
                frozen_sign[i] = v[i];
                v[i] = 0.0;
                n_stick_events += 1;
                velocity_changed = true;
            }
            EventKind::Unstick => {
                x[i] = 0.0;
                v[i] = frozen_sign[i];
                velocity_changed = true;
            }
            EventKind::Refresh => {
                // Position already advanced to t_now; velocity unchanged.
            }
        }

        let mut cur_ref_dist_sq = if let Some(ref mut tr) = ref_tracker {
            if velocity_changed {
                tr.update_coord(i, t_now, x[i], v[i]);
            }
            tr.maybe_reanchor(t_now, &x, &v, &last_t);
            tr.query_upper(t_now)
        } else {
            None
        };

        // Always reschedule coordinate i (its neighbors are already at t_now).
        schedule_coord(
            oracle,
            i,
            t_now,
            config.total_time,
            &x,
            &v,
            &last_t,
            &inv_unstick_rate,
            &has_sticky,
            cur_ref_dist_sq,
            &mut bound_a,
            &mut bound_b,
            &mut bound_t0,
            &mut heap,
            &mut rng,
        );

        // If v[i] changed, reschedule every active neighbor j of i (ensuring j's own neighborhood
        // is at t_now). Stuck neighbors (`v[j] == 0.0`) have a constant unstick rate `s_j * kappa_j`
        // in `LocalFactorOracle`; by the memoryless property of the exponential clock, their
        // scheduled `Unstick` event is unaffected by neighbor velocity flips and is skipped.
        if velocity_changed {
            for &j in nbrs_i {
                if j == i || v[j] == 0.0 {
                    continue;
                }
                // Preserve simultaneous HitZero events at `t_now`: advancing `j` to `t_now`
                // places `x[j] == 0.0` while `v[j] != 0.0`, and rescheduling `j` would miss
                // `x * v < 0` and let `j` fly past zero without sticking.
                if heap.is_pending_hit_zero_at(j, t_now) {
                    continue;
                }
                let mut nbr_advanced = false;
                if !clique_neighbors {
                    for &m in oracle.neighbors(j) {
                        if stats.advance_coord(m, t_now, &mut x, &v, &mut last_t) {
                            if let Some(ref mut tr) = ref_tracker {
                                tr.update_coord(m, t_now, x[m], v[m]);
                            }
                            nbr_advanced = true;
                        }
                    }
                }
                if nbr_advanced {
                    cur_ref_dist_sq = if let Some(ref mut tr) = ref_tracker {
                        tr.maybe_reanchor(t_now, &x, &v, &last_t);
                        tr.query_upper(t_now)
                    } else {
                        None
                    };
                }
                schedule_coord(
                    oracle,
                    j,
                    t_now,
                    config.total_time,
                    &x,
                    &v,
                    &last_t,
                    &inv_unstick_rate,
                    &has_sticky,
                    cur_ref_dist_sq,
                    &mut bound_a,
                    &mut bound_b,
                    &mut bound_t0,
                    &mut heap,
                    &mut rng,
                );
            }
        }
    }

    let final_time = if hit_max_events {
        current_time
    } else {
        config.total_time
    };

    // Record any remaining snapshots up to final_time.
    while next_snap_idx < snap_times.len() && snap_times[next_snap_idx] <= final_time {
        let ts = snap_times[next_snap_idx];
        let mut snap = Vec::with_capacity(d);
        for k in 0..d {
            snap.push(x[k] + v[k] * (ts - last_t[k]));
        }
        snapshots.push(snap);
        next_snap_idx += 1;
    }

    // Flush all coordinates to final_time once at the end.
    for k in 0..d {
        stats.advance_coord(k, final_time, &mut x, &v, &mut last_t);
    }

    let obs_time = (final_time - config.burnin_time).max(0.0);
    let mut inclusion_probs = Vec::with_capacity(d);
    let mut posterior_mean = Vec::with_capacity(d);
    let mut posterior_sd = Vec::with_capacity(d);

    if obs_time > 0.0 {
        for k in 0..d {
            let p_inc = (stats.active_time[k] / obs_time).clamp(0.0, 1.0);
            let mean = stats.mean_int[k] / obs_time;
            let second_moment = stats.sq_int[k] / obs_time;
            let var = (second_moment - mean * mean).max(0.0);
            inclusion_probs.push(p_inc);
            posterior_mean.push(mean);
            posterior_sd.push(var.sqrt());
        }
    } else {
        for k in 0..d {
            inclusion_probs.push(if v[k] == 0.0 { 0.0 } else { 1.0 });
            posterior_mean.push(x[k]);
            posterior_sd.push(0.0);
        }
    }

    StickyZigZagResult {
        inclusion_probs,
        posterior_mean,
        posterior_sd,
        snapshots,
        n_events,
        n_reflections,
        n_stick_events,
        n_thin_rejects,
        n_bound_violations,
        final_time,
    }
}

// ---------------------------------------------------------------------------
// Built-in Oracle 1: Sparse Gaussian MRF (Bierkens et al. 2023, Sec. 4.2)
// ---------------------------------------------------------------------------

/// Spatially structured sparse Gaussian Markov Random Field on a 2D `rows x cols` grid
/// (Bierkens et al. 2023, Section 4.2 — scales to `100 x 100 = 10,000D`).
///
/// Slab potential:
/// ```text
/// U(x) = (1 / (2 * sigma^2)) * sum_k (x_k - y_k)^2 + 0.5 * x^T (c_1 * Lambda + c_2 * I) x
/// ```
/// where `Lambda` is the 4-neighbor grid graph Laplacian. Because `U` is quadratic, the affine
/// event bound is exact (zero thinning rejections) and each pixel has degree at most 4.
#[derive(Clone, Debug)]
pub struct SparseGaussianMrfOracle {
    rows: usize,
    cols: usize,
    neg_inv_noise_obs: Vec<f64>,
    c1: f64,
    kappas: Vec<f64>,
    diag_prec: Vec<f64>,
    vel_scales: Vec<f64>,
    neighbors_fixed: Vec<[usize; 4]>,
    neighbor_lens: Vec<u8>,
    preconditioned: bool,
}

impl SparseGaussianMrfOracle {
    /// Construct a `rows x cols` 2D sparse Gaussian MRF denoising oracle.
    ///
    /// # Panics
    ///
    /// Panics if `observations.len() != rows * cols`, `noise_sd <= 0.0`, `c1 < 0.0`, `c2 < 0.0`,
    /// or `kappa < 0.0`.
    #[must_use]
    pub fn new(
        rows: usize,
        cols: usize,
        observations: Vec<f64>,
        noise_sd: f64,
        c1: f64,
        c2: f64,
        kappa: f64,
    ) -> Self {
        let d = rows.checked_mul(cols).expect("grid dimensions overflow");
        assert_eq!(
            observations.len(),
            d,
            "observations length must equal rows * cols"
        );
        assert!(
            noise_sd.is_finite() && noise_sd > 0.0,
            "noise_sd must be positive"
        );
        assert!(c1.is_finite() && c1 >= 0.0, "c1 must be non-negative");
        assert!(c2.is_finite() && c2 >= 0.0, "c2 must be non-negative");
        assert!(
            kappa.is_finite() && kappa >= 0.0,
            "kappa must be non-negative"
        );

        let inv_noise_var = 1.0 / (noise_sd * noise_sd);
        let mut neg_inv_noise_obs = observations;
        for y in &mut neg_inv_noise_obs {
            *y *= -inv_noise_var;
        }
        let mut neighbors_fixed = Vec::with_capacity(d);
        let mut neighbor_lens = Vec::with_capacity(d);
        let mut diag_prec = Vec::with_capacity(d);
        let mut vel_scales = Vec::with_capacity(d);

        for r in 0..rows {
            for c in 0..cols {
                let mut nbrs = [0_usize; 4];
                let mut len = 0_usize;
                if r > 0 {
                    nbrs[len] = (r - 1) * cols + c;
                    len += 1;
                }
                if r + 1 < rows {
                    nbrs[len] = (r + 1) * cols + c;
                    len += 1;
                }
                if c > 0 {
                    nbrs[len] = r * cols + (c - 1);
                    len += 1;
                }
                if c + 1 < cols {
                    nbrs[len] = r * cols + (c + 1);
                    len += 1;
                }
                let deg = len as f64;
                let diag = inv_noise_var + c2 + deg * c1;
                diag_prec.push(diag);
                vel_scales.push(1.0 / diag.sqrt());
                neighbors_fixed.push(nbrs);
                neighbor_lens.push(len as u8);
            }
        }

        Self {
            rows,
            cols,
            neg_inv_noise_obs,
            c1,
            kappas: vec![kappa; d],
            diag_prec,
            vel_scales,
            neighbors_fixed,
            neighbor_lens,
            preconditioned: true,
        }
    }

    /// Convenience constructor for an `n x n` square image grid.
    #[must_use]
    pub fn new_square(
        n: usize,
        observations: Vec<f64>,
        noise_sd: f64,
        c1: f64,
        c2: f64,
        kappa: f64,
    ) -> Self {
        Self::new(n, n, observations, noise_sd, c1, c2, kappa)
    }

    /// Enable or disable diagonal-precision velocity preconditioning (enabled by default).
    #[must_use]
    pub const fn with_preconditioning(mut self, enabled: bool) -> Self {
        self.preconditioned = enabled;
        self
    }

    /// Override sticky rates with per-pixel values `kappas`.
    ///
    /// # Panics
    ///
    /// Panics if `kappas.len() != self.dim()` or any entry is negative/non-finite.
    #[must_use]
    pub fn with_per_pixel_kappa(mut self, kappas: Vec<f64>) -> Self {
        assert_eq!(
            kappas.len(),
            self.dim(),
            "kappas length must equal grid size"
        );
        assert!(
            kappas.iter().all(|&k| k.is_finite() && k >= 0.0),
            "all kappas must be finite and non-negative"
        );
        self.kappas = kappas;
        self
    }

    /// Grid row count.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Grid column count.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }
}

impl LocalFactorOracle for SparseGaussianMrfOracle {
    #[inline]
    fn dim(&self) -> usize {
        self.neg_inv_noise_obs.len()
    }

    #[inline]
    fn neighbors(&self, coord: usize) -> &[usize] {
        let len = self.neighbor_lens[coord] as usize;
        &self.neighbors_fixed[coord][..len]
    }

    #[inline]
    fn partial_deriv(&self, coord: usize, x: &[f64]) -> f64 {
        let len = self.neighbor_lens[coord] as usize;
        let nbrs = &self.neighbors_fixed[coord][..len];
        let mut nbr_sum = 0.0;
        for &m in nbrs {
            nbr_sum += x[m];
        }
        self.diag_prec[coord] * x[coord] + self.neg_inv_noise_obs[coord] - self.c1 * nbr_sum
    }

    #[inline]
    fn event_bound(&self, coord: usize, x: &[f64], v: &[f64]) -> LinearRateBound {
        let vk = v[coord];
        let len = self.neighbor_lens[coord] as usize;
        let nbrs = &self.neighbors_fixed[coord][..len];
        let mut nbr_x = 0.0;
        let mut nbr_v = 0.0;
        for &m in nbrs {
            nbr_x += x[m];
            nbr_v += v[m];
        }
        let diag = self.diag_prec[coord];
        let g0 = diag * x[coord] + self.neg_inv_noise_obs[coord] - self.c1 * nbr_x;
        let dg = diag * vk - self.c1 * nbr_v;
        LinearRateBound::new(vk * g0, vk * dg)
    }

    #[inline]
    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        (self.event_bound(coord, state.x, state.v), f64::INFINITY)
    }

    #[inline]
    fn sticky_rate(&self, coord: usize) -> f64 {
        self.kappas[coord]
    }

    #[inline]
    fn velocity_scale(&self, coord: usize) -> f64 {
        if self.preconditioned {
            self.vel_scales[coord]
        } else {
            1.0
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in Oracle 2: High-D Sparse Logistic Regression with Control-Variate
// Subsampling (Bierkens et al. 2023, Sec. 4.3)
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

/// High-dimensional sparse logistic regression oracle with exact unbiased control-variate
/// `O(1)` subsampling (Bierkens et al. 2023, Section 4.3).
///
/// Stores the design matrix `A` in sparse row format together with an inverted column-to-row
/// index. Coordinates appearing in `<= subsample_threshold` rows (default `64`) evaluate their
/// exact sparse column gradient; coordinates appearing in more rows use exact importance-weighted
/// control-variate subsampling around a reference point `x_ref` with a globally valid affine
/// thinning bound and zero neighbor rescheduling.
const LOGISTIC_CDF_BUCKETS: usize = 256;
/// Global 2nd-order Taylor remainder constant for logistic sigmoid: `1 / (12 * sqrt(3))`,
/// rounded up by 1 ULP so `|sigma(eta) - sigma(eta0) - sigma'(eta0)(eta - eta0)| <= C2 * (eta - eta0)^2`
/// holds strictly everywhere on `R`.
const LOGISTIC_TAYLOR2_C2: f64 = 0.048_112_522_432_468_82;

/// Packed dense-sparse pair bound coefficients for a dense column `di` and sparse column `si`.
#[derive(Clone, Copy, Debug, Default)]
struct DenseSparsePairStats {
    /// Exact Hessian entry `H_{j, k}^* = sum_{i in R_j cap R_k} a_{ij} a_{ik} w_i^*`.
    hess: f64,
    /// `q_s1 = sum_{i in R_j cap R_k} |a_{ij}| * |a_{ik}|`.
    q_s1: f64,
    /// `q_dd1 = q_s1 * max_{i in R_j cap R_k} row_dense_l2[i]`.
    q_dd1: f64,
    /// `q_ss2 = q_s1 * max_{i in R_j cap R_k} row_sparse_l1_a[i]`.
    q_ss2: f64,
    /// `q_ss2 * s_k` for fused linear-slope accumulation.
    q_ss2_sk: f64,
}

#[derive(Clone, Debug)]
pub struct SparseLogisticSubsampleOracle {
    dim: usize,
    /// CSR row offsets (length `n_obs + 1`) indexing into `row_entries`.
    row_offsets: Vec<usize>,
    /// Flat sparse row entries `(col_idx, a_ij)` across all rows.
    row_entries: Vec<(usize, f64)>,
    /// Binary outcomes `y_i in [0, 1]`.
    labels: Vec<f64>,
    /// Inverted index: `col_rows[j]` holds `(row_idx, a_ij)` pairs touching column `j`.
    col_rows: Vec<Vec<(usize, f64)>>,
    /// Velocity-scaled Euclidean row norms `r_i^{(2)} = sqrt(sum_k (a_{ik} * s_k)^2)`.
    row_vel_l2: Vec<f64>,
    /// Precomputed reciprocals `1.0 / r_i^{(2)}` (0.0 when `r_i^{(2)} == 0.0`).
    inv_row_vel_l2: Vec<f64>,
    /// Cumulative velocity-scaled Lipschitz importance weights `0.25 * |a_ij| * r_i^{(2)} / L_j^{(2)}`
    /// per column for `O(log n_j)` draws (fallback 1st-order CV path).
    col_cdf: Vec<Vec<f64>>,
    /// 256-bucket index tables into `col_cdf[j]` for columns with `len > 64` (bit-identical `partition_point`).
    col_cdf_buckets: Vec<Vec<u32>>,
    /// Exact unweighted Lipschitz constant `L_j = 0.25 * sum_{i in R_j} |a_ij| * ||a_i||_2`.
    col_lipschitz: Vec<f64>,
    /// Velocity-scaled Lipschitz constant `L_j^{(2)} = 0.25 * sum_{i in R_j} |a_ij| * r_i^{(2)}`.
    col_vel_lip: Vec<f64>,
    /// Exact per-column slope multiplier `max_{i in R_j} (r_i^{(inf)} / r_i^{(2)}) <= sqrt(max_row_nnz)`.
    col_slope_ratio: Vec<f64>,
    /// Uniform exact-regime upper bounds `U_j^+` (`v_j > 0`) and `U_j^-` (`v_j < 0`).
    exact_upper_pos: Vec<f64>,
    exact_upper_neg: Vec<f64>,
    /// Control-variate reference point `x*`.
    x_ref: Vec<f64>,
    /// Reference linear predictors `eta_i^* = a_i^T x*`.
    eta_ref: Vec<f64>,
    /// Reference probabilities `p_i^* = sigmoid(eta_i^*)`.
    p_ref: Vec<f64>,
    /// Reference logistic curvatures `w_i^* = p_i^* * (1 - p_i^*)`.
    w_ref: Vec<f64>,
    /// Reference likelihood gradient `g_j^* = sum_{i in R_j} a_ij * (p_i^* - y_i)`.
    grad_ref: Vec<f64>,
    /// Uniform control-variate directional caps `max_i (4 * L_j^{(2)} / r_i^{(2)} * dir_excess_i)`.
    cv_cap_pos: Vec<f64>,
    cv_cap_neg: Vec<f64>,
    inv_prior_var: f64,
    kappas: Vec<f64>,
    vel_scales: Vec<f64>,
    /// Precomputed active inverse velocity scales (`1 / vel_scales[k]` if preconditioned, else `1.0`).
    inv_vel_scales: Vec<f64>,
    /// Dense-only inverse velocity scales (`inv_vel_scales[k]` if dense, `0.0` if sparse) for `RefDistTracker`.
    inv_dense_vel_scales: Vec<f64>,
    subsample_threshold: usize,
    preconditioned: bool,

    // --- 2nd-order Taylor Hessian control variate state ---
    use_hessian_cv: bool,
    dense_cols: Vec<usize>,
    sparse_cols: Vec<usize>,
    col_to_dense_idx: Vec<usize>,
    col_to_sparse_idx: Vec<usize>,
    row_dense_l2: Vec<f64>,
    row_sparse_l1_a: Vec<f64>,
    row_sparse_count: Vec<u16>,
    /// Diagonal Hessian entries `H_{jj}^* = sum_{i in R_j} a_{ij}^2 w_i^*`.
    hess_diag: Vec<f64>,
    /// Precomputed off-diagonal Hessian slope `sum_{k != j} |H_{jk}^*| * s_k`.
    hess_off_slope: Vec<f64>,
    /// Dense-dense Hessian block `|D| x |D|` (row-major).
    hess_dd: Vec<f64>,
    /// Sparse-dense Hessian block `|S| x |D|` (row-major, transpose of dense-sparse block).
    hess_sd: Vec<f64>,
    /// Sparse-sparse off-diagonal Hessian rows `hess_ss_off[si]` (empty when `row_sparse_count <= 1`).
    hess_ss_off: Vec<Vec<(usize, f64)>>,
    /// Pure-dense 2nd-order remainder CDFs & bucket accelerators per dense column `di`.
    dense_rem_cdf: Vec<Vec<f64>>,
    dense_rem_buckets: Vec<Vec<u32>>,
    /// Per dense column `di`, `(row_idx, W_D * sign(a_{ij}) / r_{i,D}^{(2)2})` for rows with `r_{i,D}^{(2)} > 0`.
    dense_rem_rows: Vec<Vec<(u32, f64)>>,
    dense_rem_w: Vec<f64>,
    dense_rem_slope_ratio: Vec<f64>,
    dense_rem_inv_r2_max: Vec<f64>,
    /// Dense-sparse pair statistics `[di * n_sparse + si]`.
    ds_pair_stats: Vec<DenseSparsePairStats>,
    /// Precomputed dense-sparse slope constants per dense column `di`.
    ds_slope_dd1_u: Vec<f64>,
    ds_slope_quad_const: Vec<f64>,
    ds_slope_lin_const: Vec<f64>,
    /// CSR offsets into `ds_pair_rows` / `ds_pair_cdf` indexed by `pair_idx = di * n_sparse + si`.
    ds_pair_offsets: Vec<usize>,
    /// `(row_idx, sign(a_{ij}) / |a_{ik}|)` for rows in `R_j cap R_k`.
    ds_pair_rows: Vec<(u32, f64)>,
    /// Within-bucket CDF of `|a_{ij}| * |a_{ik}| / q_s1` for `R_j cap R_k`.
    ds_pair_cdf: Vec<f64>,
    /// Sparse column 2nd-order 1-row remainder CDFs & scales (`W_j * sign(a_{ij}) / rho_i^2`).
    sparse_rem_cdf: Vec<Vec<f64>>,
    sparse_rem_scales: Vec<Vec<f64>>,
    sparse_rem_w: Vec<f64>,
    sp_alpha_self: Vec<f64>,
    sp_alpha_dense: Vec<f64>,
    sp_alpha_other_s: Vec<f64>,
    sp_beta: Vec<f64>,
    sp_gamma_lin: Vec<f64>,
}

impl SparseLogisticSubsampleOracle {
    /// Construct a sparse logistic regression oracle from sparse row entries `(col, value)` and
    /// binary labels `labels[i] in {0.0, 1.0}`.
    ///
    /// # Panics
    ///
    /// Panics if `rows.len() != labels.len()`, any column index is `>= dim`, `prior_sd <= 0.0`,
    /// or `kappa < 0.0`.
    #[must_use]
    pub fn new(
        dim: usize,
        rows: &[Vec<(usize, f64)>],
        labels: &[f64],
        prior_sd: f64,
        kappa: f64,
    ) -> Self {
        assert_eq!(rows.len(), labels.len(), "rows and labels length mismatch");
        assert!(
            prior_sd.is_finite() && prior_sd > 0.0,
            "prior_sd must be positive"
        );
        assert!(
            kappa.is_finite() && kappa >= 0.0,
            "kappa must be non-negative"
        );

        let n_obs = rows.len();
        let total_nnz: usize = rows.iter().map(Vec::len).sum();
        let mut row_offsets = Vec::with_capacity(n_obs + 1);
        let mut row_entries = Vec::with_capacity(total_nnz);
        let mut col_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); dim];
        let mut row_l2 = Vec::with_capacity(n_obs);

        row_offsets.push(0);
        let mut canon_row: Vec<(usize, f64)> = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            canon_row.clear();
            for &(col, val) in row {
                assert!(col < dim, "column index {col} out of bounds for dim {dim}");
                assert!(val.is_finite(), "sparse logistic entry must be finite");
                if val != 0.0 {
                    canon_row.push((col, val));
                }
            }
            // Canonicalize each row by sorting and merging duplicate column entries so
            // row L2 norms, column indices, and dot products share identical coefficients.
            canon_row.sort_unstable_by_key(|&(col, _)| col);
            let mut norm_sq = 0.0;
            let mut idx = 0_usize;
            while idx < canon_row.len() {
                let col = canon_row[idx].0;
                let mut merged_val = canon_row[idx].1;
                idx += 1;
                while idx < canon_row.len() && canon_row[idx].0 == col {
                    merged_val += canon_row[idx].1;
                    idx += 1;
                }
                if merged_val != 0.0 {
                    row_entries.push((col, merged_val));
                    col_rows[col].push((i, merged_val));
                    norm_sq += merged_val * merged_val;
                }
            }
            row_offsets.push(row_entries.len());
            row_l2.push(norm_sq.sqrt());
        }

        let mut col_lipschitz = vec![0.0; dim];
        let mut exact_upper_pos = vec![0.0; dim];
        let mut exact_upper_neg = vec![0.0; dim];

        for j in 0..dim {
            let mut lip = 0.0;
            let mut u_pos = 0.0;
            let mut u_neg = 0.0;
            for &(i, a_ij) in &col_rows[j] {
                let abs_a = a_ij.abs();
                lip += 0.25 * abs_a * row_l2[i];
                let yi = labels[i];
                u_pos += (a_ij * (1.0 - yi)).max(-a_ij * yi);
                u_neg += (-a_ij * (1.0 - yi)).max(a_ij * yi);
            }
            col_lipschitz[j] = lip;
            exact_upper_pos[j] = u_pos;
            exact_upper_neg[j] = u_neg;
        }

        let mut oracle = Self {
            dim,
            row_offsets,
            row_entries,
            labels: labels.to_vec(),
            col_rows,
            row_vel_l2: vec![1.0; n_obs],
            inv_row_vel_l2: vec![1.0; n_obs],
            col_cdf: vec![Vec::new(); dim],
            col_cdf_buckets: vec![Vec::new(); dim],
            col_lipschitz,
            col_vel_lip: vec![0.0; dim],
            col_slope_ratio: vec![1.0; dim],
            exact_upper_pos,
            exact_upper_neg,
            x_ref: vec![0.0; dim],
            eta_ref: vec![0.0; n_obs],
            p_ref: vec![0.5; n_obs],
            w_ref: vec![0.25; n_obs],
            grad_ref: vec![0.0; dim],
            cv_cap_pos: vec![0.0; dim],
            cv_cap_neg: vec![0.0; dim],
            inv_prior_var: 1.0 / (prior_sd * prior_sd),
            kappas: vec![kappa; dim],
            vel_scales: vec![1.0; dim],
            inv_vel_scales: vec![1.0; dim],
            inv_dense_vel_scales: vec![0.0; dim],
            subsample_threshold: 64,
            preconditioned: true,
            use_hessian_cv: false,
            dense_cols: Vec::new(),
            sparse_cols: Vec::new(),
            col_to_dense_idx: vec![usize::MAX; dim],
            col_to_sparse_idx: vec![usize::MAX; dim],
            row_dense_l2: Vec::new(),
            row_sparse_l1_a: Vec::new(),
            row_sparse_count: Vec::new(),
            hess_diag: vec![0.0; dim],
            hess_off_slope: vec![0.0; dim],
            hess_dd: Vec::new(),
            hess_sd: Vec::new(),
            hess_ss_off: Vec::new(),
            dense_rem_cdf: Vec::new(),
            dense_rem_buckets: Vec::new(),
            dense_rem_rows: Vec::new(),
            dense_rem_w: Vec::new(),
            dense_rem_slope_ratio: Vec::new(),
            dense_rem_inv_r2_max: Vec::new(),
            ds_pair_stats: Vec::new(),
            ds_slope_dd1_u: Vec::new(),
            ds_slope_quad_const: Vec::new(),
            ds_slope_lin_const: Vec::new(),
            ds_pair_offsets: Vec::new(),
            ds_pair_rows: Vec::new(),
            ds_pair_cdf: Vec::new(),
            sparse_rem_cdf: Vec::new(),
            sparse_rem_scales: Vec::new(),
            sparse_rem_w: Vec::new(),
            sp_alpha_self: Vec::new(),
            sp_alpha_dense: Vec::new(),
            sp_alpha_other_s: Vec::new(),
            sp_beta: Vec::new(),
            sp_gamma_lin: Vec::new(),
        };
        oracle.recompute_reference();
        oracle
    }

    #[inline]
    fn row_slice(&self, row_idx: usize) -> &[(usize, f64)] {
        let start = self.row_offsets[row_idx];
        let end = self.row_offsets[row_idx + 1];
        &self.row_entries[start..end]
    }

    fn build_cdf_buckets(cdf: &[f64]) -> Vec<u32> {
        let mut buckets = Vec::new();
        if cdf.len() > 64 {
            buckets.reserve(LOGISTIC_CDF_BUCKETS + 1);
            let inv_b = 1.0 / (LOGISTIC_CDF_BUCKETS as f64);
            let mut pos = 0_usize;
            for b in 0..LOGISTIC_CDF_BUCKETS {
                let thresh = (b as f64) * inv_b;
                while pos < cdf.len() && cdf[pos] < thresh {
                    pos += 1;
                }
                buckets.push(pos as u32);
            }
            buckets.push(cdf.len() as u32);
        }
        buckets
    }

    #[inline]
    fn sample_cdf_index(cdf: &[f64], buckets: &[u32], u: f64) -> usize {
        let raw_pick = if buckets.len() == LOGISTIC_CDF_BUCKETS + 1 {
            let b = ((u * (LOGISTIC_CDF_BUCKETS as f64)) as usize).min(LOGISTIC_CDF_BUCKETS - 1);
            let lo = buckets[b] as usize;
            let hi = (buckets[b + 1] as usize).min(cdf.len());
            lo + cdf[lo..hi].partition_point(|&c| c < u)
        } else {
            cdf.partition_point(|&c| c < u)
        };
        raw_pick.min(cdf.len() - 1)
    }

    /// Recompute control-variate reference probabilities, gradients, Fisher preconditioner,
    /// velocity-scaled Lipschitz importance tables, 2nd-order Hessian CV tables, and caps.
    fn recompute_reference(&mut self) {
        let n_obs = self.labels.len();
        self.eta_ref.resize(n_obs, 0.0);
        self.p_ref.resize(n_obs, 0.5);
        self.w_ref.resize(n_obs, 0.25);
        for i in 0..n_obs {
            let mut eta = 0.0;
            for &(col, val) in self.row_slice(i) {
                eta += val * self.x_ref[col];
            }
            let p = sigmoid(eta);
            self.eta_ref[i] = eta;
            self.p_ref[i] = p;
            self.w_ref[i] = p * (1.0 - p);
        }

        self.hess_diag.resize(self.dim, 0.0);
        for j in 0..self.dim {
            let mut g_ref = 0.0;
            let mut h_jj = 0.0;
            for &(i, a_ij) in &self.col_rows[j] {
                g_ref += a_ij * (self.p_ref[i] - self.labels[i]);
                h_jj += a_ij * a_ij * self.w_ref[i];
            }
            self.grad_ref[j] = g_ref;
            self.hess_diag[j] = h_jj;
            let fisher = self.inv_prior_var + h_jj;
            self.vel_scales[j] = 1.0 / fisher.max(self.inv_prior_var).sqrt();
        }

        self.rebuild_velocity_bounds();
    }

    /// Rebuild velocity-scaled row norms, Lipschitz importance CDFs, 2nd-order Hessian CV tables,
    /// slope ratios, and caps whenever `vel_scales`, `p_ref`, `subsample_threshold`, or
    /// `preconditioned` changes.
    fn rebuild_velocity_bounds(&mut self) {
        let n_obs = self.labels.len();
        self.inv_vel_scales.resize(self.dim, 1.0);
        if self.preconditioned {
            for k in 0..self.dim {
                self.inv_vel_scales[k] = 1.0 / self.vel_scales[k];
            }
        } else {
            self.inv_vel_scales.fill(1.0);
        }

        self.row_vel_l2.resize(n_obs, 0.0);
        self.inv_row_vel_l2.resize(n_obs, 0.0);
        let mut row_vel_l1 = vec![0.0_f64; n_obs];
        let mut max_row_nnz = 0_usize;
        for i in 0..n_obs {
            let slice = self.row_slice(i);
            max_row_nnz = max_row_nnz.max(slice.len());
            let mut sq = 0.0_f64;
            let mut l1 = 0.0_f64;
            for &(col, val) in slice {
                let s_c = if self.preconditioned {
                    self.vel_scales[col]
                } else {
                    1.0
                };
                let vs = (val * s_c).abs();
                sq += vs * vs;
                l1 += vs;
            }
            let r2 = sq.sqrt();
            self.row_vel_l2[i] = r2;
            self.inv_row_vel_l2[i] = if r2 > 0.0 { 1.0 / r2 } else { 0.0 };
            row_vel_l1[i] = l1;
        }

        // Partition columns into dense (> subsample_threshold) vs sparse (<= subsample_threshold).
        self.dense_cols.clear();
        self.sparse_cols.clear();
        self.col_to_dense_idx.fill(usize::MAX);
        self.col_to_sparse_idx.fill(usize::MAX);
        for j in 0..self.dim {
            if self.col_rows[j].len() > self.subsample_threshold {
                self.col_to_dense_idx[j] = self.dense_cols.len();
                self.dense_cols.push(j);
            } else {
                self.col_to_sparse_idx[j] = self.sparse_cols.len();
                self.sparse_cols.push(j);
            }
        }

        let n_dense = self.dense_cols.len();
        let n_sparse = self.sparse_cols.len();
        let mut ds_pair_nnz = 0_usize;
        for i in 0..n_obs {
            let mut nd = 0_usize;
            let mut ns = 0_usize;
            for &(col, _) in self.row_slice(i) {
                if self.col_to_dense_idx[col] == usize::MAX {
                    ns += 1;
                } else {
                    nd += 1;
                }
            }
            ds_pair_nnz = ds_pair_nnz.saturating_add(nd.saturating_mul(ns));
        }
        let hess_dense_mem = n_dense
            .saturating_mul(n_dense)
            .saturating_add(n_dense.saturating_mul(n_sparse));

        self.use_hessian_cv = n_obs > 0
            && max_row_nnz <= 256
            && ds_pair_nnz <= 4_000_000
            && hess_dense_mem <= 4_000_000;

        self.inv_dense_vel_scales.resize(self.dim, 0.0);
        self.inv_dense_vel_scales.fill(0.0);
        for &col in &self.dense_cols {
            self.inv_dense_vel_scales[col] = self.inv_vel_scales[col];
        }

        if self.use_hessian_cv {
            self.build_hessian_cv_tables();
        }

        // Keep 1st-order fallback tables (and uniform directional caps for non-lazy `event_bound`)
        // up to date. When `use_hessian_cv` is active, skip building unused 1st-order CDFs.
        for j in 0..self.dim {
            let rows_j = &self.col_rows[j];
            let mut lip2 = 0.0_f64;
            let mut max_ratio = 1.0_f64;
            for &(i, a_ij) in rows_j {
                let r2 = self.row_vel_l2[i];
                lip2 += 0.25 * a_ij.abs() * r2;
                if r2 > 0.0 {
                    max_ratio = max_ratio.max(row_vel_l1[i] * self.inv_row_vel_l2[i]);
                }
            }
            self.col_vel_lip[j] = lip2;
            self.col_slope_ratio[j] = max_ratio;

            let mut cap_pos = 0.0_f64;
            let mut cap_neg = 0.0_f64;
            if lip2 > 0.0 {
                let four_lip = 4.0 * lip2;
                if self.use_hessian_cv {
                    self.col_cdf[j].clear();
                    self.col_cdf_buckets[j].clear();
                    for &(i, a_ij) in rows_j {
                        let pi = self.p_ref[i];
                        let scale_i = four_lip * self.inv_row_vel_l2[i];
                        if a_ij > 0.0 {
                            cap_pos = cap_pos.max(scale_i * (1.0 - pi));
                            cap_neg = cap_neg.max(scale_i * pi);
                        } else {
                            cap_pos = cap_pos.max(scale_i * pi);
                            cap_neg = cap_neg.max(scale_i * (1.0 - pi));
                        }
                    }
                } else {
                    let cdf = &mut self.col_cdf[j];
                    cdf.clear();
                    cdf.reserve(rows_j.len());
                    let inv_lip2 = 1.0 / lip2;
                    let mut acc = 0.0_f64;
                    for &(i, a_ij) in rows_j {
                        let r2 = self.row_vel_l2[i];
                        acc += (0.25 * a_ij.abs() * r2) * inv_lip2;
                        cdf.push(acc);
                        let pi = self.p_ref[i];
                        let scale_i = four_lip * self.inv_row_vel_l2[i];
                        if a_ij > 0.0 {
                            cap_pos = cap_pos.max(scale_i * (1.0 - pi));
                            cap_neg = cap_neg.max(scale_i * pi);
                        } else {
                            cap_pos = cap_pos.max(scale_i * pi);
                            cap_neg = cap_neg.max(scale_i * (1.0 - pi));
                        }
                    }
                    if let Some(last) = cdf.last_mut() {
                        *last = 1.0;
                    }
                    self.col_cdf_buckets[j] = Self::build_cdf_buckets(cdf);
                }
            } else {
                self.col_cdf[j].clear();
                self.col_cdf_buckets[j].clear();
            }
            self.cv_cap_pos[j] = cap_pos;
            self.cv_cap_neg[j] = cap_neg;
        }
    }

    /// Build exact 2nd-order Taylor Hessian control variate tables:
    /// `H^*` blocks (`DD`, `DS`/`SD`, sparse `SS`), dense-only remainder CDFs,
    /// dense-sparse cross-remainder bucket CDFs, and 1-row sparse remainder CDFs.
    fn build_hessian_cv_tables(&mut self) {
        let n_obs = self.labels.len();
        let n_dense = self.dense_cols.len();
        let n_sparse = self.sparse_cols.len();
        let precond = self.preconditioned;

        // 1. Per-row dense/sparse norms and counts.
        self.row_dense_l2.resize(n_obs, 0.0);
        self.row_sparse_l1_a.resize(n_obs, 0.0);
        self.row_sparse_count.resize(n_obs, 0);
        let mut row_dense_l1 = vec![0.0_f64; n_obs];

        for i in 0..n_obs {
            let mut d_sq = 0.0_f64;
            let mut d_l1 = 0.0_f64;
            let mut s_l1_a = 0.0_f64;
            let mut s_cnt = 0_u16;
            for &(col, val) in self.row_slice(i) {
                let s_c = if precond { self.vel_scales[col] } else { 1.0 };
                let abs_a = val.abs();
                if self.col_to_dense_idx[col] == usize::MAX {
                    s_l1_a += abs_a;
                    s_cnt = s_cnt.saturating_add(1);
                } else {
                    let vs = abs_a * s_c;
                    d_sq += vs * vs;
                    d_l1 += vs;
                }
            }
            self.row_dense_l2[i] = d_sq.sqrt();
            row_dense_l1[i] = d_l1;
            self.row_sparse_l1_a[i] = s_l1_a;
            self.row_sparse_count[i] = s_cnt;
        }

        // 2. Exact Hessian H^* blocks and dense-sparse pair statistics.
        self.hess_dd.clear();
        self.hess_dd.resize(n_dense * n_dense, 0.0);
        self.hess_sd.clear();
        self.hess_sd.resize(n_sparse * n_dense, 0.0);
        self.hess_ss_off.clear();
        self.hess_ss_off.resize_with(n_sparse, Vec::new);

        let n_pairs = n_dense * n_sparse;
        self.ds_pair_stats.clear();
        self.ds_pair_stats
            .resize(n_pairs, DenseSparsePairStats::default());
        let mut ds_pair_counts = vec![0_usize; n_pairs];
        let mut ds_max_rd2 = vec![0.0_f64; n_pairs];
        let mut ds_max_s_l1a = vec![0.0_f64; n_pairs];

        let mut row_d_buf: Vec<(usize, f64)> = Vec::with_capacity(32);
        let mut row_s_buf: Vec<(usize, usize, f64)> = Vec::with_capacity(8);
        for i in 0..n_obs {
            let wi = self.w_ref[i];
            let rd2 = self.row_dense_l2[i];
            let s_l1a = self.row_sparse_l1_a[i];
            row_d_buf.clear();
            row_s_buf.clear();
            for &(col, val) in self.row_slice(i) {
                let di = self.col_to_dense_idx[col];
                if di == usize::MAX {
                    row_s_buf.push((self.col_to_sparse_idx[col], col, val));
                } else {
                    row_d_buf.push((di, val));
                }
            }
            // DD block (symmetric).
            for a in 0..row_d_buf.len() {
                let (di, ai) = row_d_buf[a];
                let w_ai = wi * ai;
                self.hess_dd[di * n_dense + di] += w_ai * ai;
                for &(dj, aj) in &row_d_buf[(a + 1)..] {
                    let h = w_ai * aj;
                    self.hess_dd[di * n_dense + dj] += h;
                    self.hess_dd[dj * n_dense + di] += h;
                }
            }
            // DS / SD blocks and pair stats.
            for &(di, ai) in &row_d_buf {
                let w_ai = wi * ai;
                let abs_ai = ai.abs();
                let base = di * n_sparse;
                for &(si, _scol, ak) in &row_s_buf {
                    let h = w_ai * ak;
                    let idx = base + si;
                    self.ds_pair_stats[idx].hess += h;
                    self.hess_sd[si * n_dense + di] += h;
                    self.ds_pair_stats[idx].q_s1 += abs_ai * ak.abs();
                    ds_pair_counts[idx] += 1;
                    if rd2 > ds_max_rd2[idx] {
                        ds_max_rd2[idx] = rd2;
                    }
                    if s_l1a > ds_max_s_l1a[idx] {
                        ds_max_s_l1a[idx] = s_l1a;
                    }
                }
            }
            // SS off-diagonal (only when row has >= 2 sparse entries).
            if row_s_buf.len() >= 2 {
                for a in 0..row_s_buf.len() {
                    let (si, col_a, aa) = row_s_buf[a];
                    let w_aa = wi * aa;
                    for &(sj, col_b, ab) in &row_s_buf[(a + 1)..] {
                        let h = w_aa * ab;
                        self.hess_ss_off[si].push((col_b, h));
                        self.hess_ss_off[sj].push((col_a, h));
                    }
                }
            }
        }

        // Canonicalize/merge sparse-sparse off-diagonals if any exist.
        for adj in &mut self.hess_ss_off {
            if adj.len() > 1 {
                adj.sort_unstable_by_key(|&(col, _)| col);
                let mut write = 0_usize;
                let mut read = 0_usize;
                while read < adj.len() {
                    let col = adj[read].0;
                    let mut sum = adj[read].1;
                    read += 1;
                    while read < adj.len() && adj[read].0 == col {
                        sum += adj[read].1;
                        read += 1;
                    }
                    adj[write] = (col, sum);
                    write += 1;
                }
                adj.truncate(write);
            }
        }

        // Finalize dense-sparse pair stats & slope constants.
        let sqrt_nd = (n_dense as f64).sqrt();
        self.ds_slope_dd1_u.clear();
        self.ds_slope_dd1_u.resize(n_dense, 0.0);
        self.ds_slope_quad_const.clear();
        self.ds_slope_quad_const.resize(n_dense, 0.0);
        self.ds_slope_lin_const.clear();
        self.ds_slope_lin_const.resize(n_dense, 0.0);

        for di in 0..n_dense {
            let base = di * n_sparse;
            let mut slope_dd1_u = 0.0_f64;
            let mut slope_quad_c = 0.0_f64;
            let mut slope_lin_c = 0.0_f64;
            for si in 0..n_sparse {
                let idx = base + si;
                let st = &mut self.ds_pair_stats[idx];
                let q_s1 = st.q_s1;
                if q_s1 > 0.0 {
                    let k_col = self.sparse_cols[si];
                    let s_k = if precond { self.vel_scales[k_col] } else { 1.0 };
                    let q_dd1 = q_s1 * ds_max_rd2[idx];
                    let q_ss2 = q_s1 * ds_max_s_l1a[idx];
                    st.q_dd1 = q_dd1;
                    st.q_ss2 = q_ss2;
                    st.q_ss2_sk = q_ss2 * s_k;
                    slope_dd1_u += q_dd1 * s_k;
                    // Using `u_D(t0 + s) <= u_D(t0) + sqrt(|D|) * s`:
                    slope_quad_c += 2.0 * LOGISTIC_TAYLOR2_C2 * q_dd1 * sqrt_nd * s_k
                        + LOGISTIC_TAYLOR2_C2 * q_ss2 * s_k * s_k;
                    slope_lin_c += 0.25 * q_s1 * s_k;
                }
            }
            self.ds_slope_dd1_u[di] = slope_dd1_u;
            self.ds_slope_quad_const[di] = slope_quad_c;
            self.ds_slope_lin_const[di] = slope_lin_c;
        }

        // Build CSR dense-sparse pair row buckets & CDFs (single pass over rows).
        self.ds_pair_offsets.clear();
        self.ds_pair_offsets.reserve(n_pairs + 1);
        let mut total_ds = 0_usize;
        self.ds_pair_offsets.push(0);
        for &cnt in &ds_pair_counts {
            total_ds += cnt;
            self.ds_pair_offsets.push(total_ds);
        }
        self.ds_pair_rows.clear();
        self.ds_pair_rows.resize(total_ds, (0, 0.0));
        self.ds_pair_cdf.clear();
        self.ds_pair_cdf.resize(total_ds, 0.0);
        if total_ds > 0 {
            let mut cursor = self.ds_pair_offsets[..n_pairs].to_vec();
            for i in 0..n_obs {
                row_d_buf.clear();
                row_s_buf.clear();
                for &(col, val) in self.row_slice(i) {
                    let di = self.col_to_dense_idx[col];
                    if di == usize::MAX {
                        row_s_buf.push((self.col_to_sparse_idx[col], col, val));
                    } else {
                        row_d_buf.push((di, val));
                    }
                }
                for &(di, ai) in &row_d_buf {
                    let sign_ai = if ai >= 0.0 { 1.0 } else { -1.0 };
                    let abs_ai = ai.abs();
                    let base = di * n_sparse;
                    for &(si, _scol, ak) in &row_s_buf {
                        let idx = base + si;
                        let pos = cursor[idx];
                        cursor[idx] = pos + 1;
                        let abs_ak = ak.abs();
                        self.ds_pair_rows[pos] = (i as u32, sign_ai / abs_ak);
                        self.ds_pair_cdf[pos] = abs_ai * abs_ak;
                    }
                }
            }
            for idx in 0..n_pairs {
                let start = self.ds_pair_offsets[idx];
                let end = self.ds_pair_offsets[idx + 1];
                if start < end {
                    let inv_w = 1.0 / self.ds_pair_stats[idx].q_s1;
                    let mut acc = 0.0_f64;
                    for slot in &mut self.ds_pair_cdf[start..end] {
                        acc += (*slot) * inv_w;
                        *slot = acc;
                    }
                    self.ds_pair_cdf[end - 1] = 1.0;
                }
            }
        }

        // 3. Off-diagonal Hessian slopes `sum_{k != j} |H_{jk}^*| * s_k`.
        self.hess_off_slope.resize(self.dim, 0.0);
        for di in 0..n_dense {
            let j = self.dense_cols[di];
            let mut slope = 0.0_f64;
            let dd_base = di * n_dense;
            for dj in 0..n_dense {
                if dj != di {
                    let k = self.dense_cols[dj];
                    let s_k = if precond { self.vel_scales[k] } else { 1.0 };
                    slope += self.hess_dd[dd_base + dj].abs() * s_k;
                }
            }
            let ds_base = di * n_sparse;
            for si in 0..n_sparse {
                let k = self.sparse_cols[si];
                let s_k = if precond { self.vel_scales[k] } else { 1.0 };
                slope += self.ds_pair_stats[ds_base + si].hess.abs() * s_k;
            }
            self.hess_off_slope[j] = slope;
        }
        for si in 0..n_sparse {
            let j = self.sparse_cols[si];
            let mut slope = 0.0_f64;
            let sd_base = si * n_dense;
            for di in 0..n_dense {
                let k = self.dense_cols[di];
                let s_k = if precond { self.vel_scales[k] } else { 1.0 };
                slope += self.hess_sd[sd_base + di].abs() * s_k;
            }
            for &(k, h_jk) in &self.hess_ss_off[si] {
                let s_k = if precond { self.vel_scales[k] } else { 1.0 };
                slope += h_jk.abs() * s_k;
            }
            self.hess_off_slope[j] = slope;
        }

        // 4. Pure-dense 2nd-order remainder CDFs per dense column `di`.
        self.dense_rem_cdf.clear();
        self.dense_rem_cdf.resize_with(n_dense, Vec::new);
        self.dense_rem_buckets.clear();
        self.dense_rem_buckets.resize_with(n_dense, Vec::new);
        self.dense_rem_rows.clear();
        self.dense_rem_rows.resize_with(n_dense, Vec::new);
        self.dense_rem_w.clear();
        self.dense_rem_w.resize(n_dense, 0.0);
        self.dense_rem_slope_ratio.clear();
        self.dense_rem_slope_ratio.resize(n_dense, 1.0);
        self.dense_rem_inv_r2_max.clear();
        self.dense_rem_inv_r2_max.resize(n_dense, 0.0);

        for di in 0..n_dense {
            let j = self.dense_cols[di];
            let rows_j = &self.col_rows[j];
            let mut w_tot = 0.0_f64;
            let mut max_sr = 0.0_f64;
            let mut max_inv_r2 = 0.0_f64;
            for &(i, a_ij) in rows_j {
                let rd2 = self.row_dense_l2[i];
                if rd2 > 0.0 {
                    w_tot += a_ij.abs() * rd2 * rd2;
                    let inv_r2 = 1.0 / rd2;
                    max_sr = max_sr.max(row_dense_l1[i] * inv_r2);
                    max_inv_r2 = max_inv_r2.max(inv_r2);
                }
            }
            self.dense_rem_w[di] = w_tot;
            self.dense_rem_slope_ratio[di] = max_sr;
            self.dense_rem_inv_r2_max[di] = max_inv_r2;
            if w_tot > 0.0 {
                let inv_w = 1.0 / w_tot;
                let cdf = &mut self.dense_rem_cdf[di];
                let d_rows = &mut self.dense_rem_rows[di];
                cdf.reserve(rows_j.len());
                d_rows.reserve(rows_j.len());
                let mut acc = 0.0_f64;
                for &(i, a_ij) in rows_j {
                    let rd2 = self.row_dense_l2[i];
                    if rd2 > 0.0 {
                        let rd2_sq = rd2 * rd2;
                        acc += (a_ij.abs() * rd2_sq) * inv_w;
                        cdf.push(acc);
                        let sign_a = if a_ij >= 0.0 { 1.0 } else { -1.0 };
                        d_rows.push((i as u32, (w_tot / rd2_sq) * sign_a));
                    }
                }
                if let Some(last) = cdf.last_mut() {
                    *last = 1.0;
                }
                self.dense_rem_buckets[di] = Self::build_cdf_buckets(cdf);
            }
        }

        // 5. Sparse column 2nd-order 1-row remainder CDFs & bound ratios.
        self.sparse_rem_cdf.clear();
        self.sparse_rem_cdf.resize_with(n_sparse, Vec::new);
        self.sparse_rem_scales.clear();
        self.sparse_rem_scales.resize_with(n_sparse, Vec::new);
        self.sparse_rem_w.clear();
        self.sparse_rem_w.resize(n_sparse, 0.0);
        self.sp_alpha_self.clear();
        self.sp_alpha_self.resize(n_sparse, 0.0);
        self.sp_alpha_dense.clear();
        self.sp_alpha_dense.resize(n_sparse, 0.0);
        self.sp_alpha_other_s.clear();
        self.sp_alpha_other_s.resize(n_sparse, 0.0);
        self.sp_beta.clear();
        self.sp_beta.resize(n_sparse, 0.0);
        self.sp_gamma_lin.clear();
        self.sp_gamma_lin.resize(n_sparse, 0.0);

        let alpha_d_scale = (n_dense.max(1) as f64).sqrt();
        for si in 0..n_sparse {
            let j = self.sparse_cols[si];
            let rows_j = &self.col_rows[j];
            if rows_j.is_empty() {
                continue;
            }
            let s_j = if precond { self.vel_scales[j] } else { 1.0 };
            let mut rhos = Vec::with_capacity(rows_j.len());
            let mut w_tot = 0.0_f64;
            let mut a_self = 0.0_f64;
            let mut a_dense = 0.0_f64;
            let mut a_other_s = 0.0_f64;
            let mut beta = 0.0_f64;
            let mut gamma_lin = 0.0_f64;

            for &(i, a_ij) in rows_j {
                let abs_a = a_ij.abs();
                let rd2 = self.row_dense_l2[i];
                let rd1 = row_dense_l1[i];
                let (other_s_l2, other_s_l1) = if self.row_sparse_count[i] <= 1 {
                    (0.0, 0.0)
                } else {
                    let mut sq = 0.0_f64;
                    let mut l1 = 0.0_f64;
                    for &(col, val) in self.row_slice(i) {
                        if col != j && self.col_to_dense_idx[col] == usize::MAX {
                            let s_c = if precond { self.vel_scales[col] } else { 1.0 };
                            let vs = (val * s_c).abs();
                            sq += vs * vs;
                            l1 += vs;
                        }
                    }
                    (sq.sqrt(), l1)
                };
                let rho = abs_a * s_j + alpha_d_scale * rd2 + other_s_l2;
                let inv_rho = 1.0 / rho;
                rhos.push(rho);
                w_tot += abs_a * rho * rho;
                a_self = a_self.max(abs_a * inv_rho);
                a_dense = a_dense.max(rd2 * inv_rho);
                a_other_s = a_other_s.max(other_s_l2 * inv_rho);
                beta = beta.max((abs_a * s_j + rd1 + other_s_l1) * inv_rho);
                gamma_lin = gamma_lin.max(inv_rho);
            }

            self.sparse_rem_w[si] = w_tot;
            self.sp_alpha_self[si] = a_self;
            self.sp_alpha_dense[si] = a_dense;
            self.sp_alpha_other_s[si] = a_other_s;
            self.sp_beta[si] = beta;
            self.sp_gamma_lin[si] = gamma_lin;

            if w_tot > 0.0 {
                let inv_w = 1.0 / w_tot;
                let cdf = &mut self.sparse_rem_cdf[si];
                let scales = &mut self.sparse_rem_scales[si];
                cdf.reserve(rows_j.len());
                scales.reserve(rows_j.len());
                let mut acc = 0.0_f64;
                for (&(_i, a_ij), &rho) in rows_j.iter().zip(rhos.iter()) {
                    let rho_sq = rho * rho;
                    acc += (a_ij.abs() * rho_sq) * inv_w;
                    cdf.push(acc);
                    let sign_a = if a_ij >= 0.0 { 1.0 } else { -1.0 };
                    scales.push((w_tot / rho_sq) * sign_a);
                }
                if let Some(last) = cdf.last_mut() {
                    *last = 1.0;
                }
            }
        }
    }

    /// Evaluate the penalized negative log-posterior objective while caching `eta_out[i] = a_i^T x`.
    fn penalized_objective_and_eta(&self, x: &[f64], l1_pen: &[f64], eta_out: &mut [f64]) -> f64 {
        let mut obj = 0.0_f64;
        let half_inv_var = 0.5 * self.inv_prior_var;
        for (&xj, &pen) in x.iter().zip(l1_pen.iter()) {
            obj += half_inv_var * xj * xj + pen * xj.abs();
        }
        for (i, (&y_i, eta_slot)) in self.labels.iter().zip(eta_out.iter_mut()).enumerate() {
            let mut eta = 0.0_f64;
            for &(col, val) in self.row_slice(i) {
                eta += val * x[col];
            }
            *eta_slot = eta;
            let log1p_exp = if eta >= 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            obj += log1p_exp - y_i * eta;
        }
        obj
    }

    /// Evaluate the smooth slab objective on an active coordinate support while caching `eta_out`.
    fn slab_objective_active_and_eta(
        &self,
        x: &[f64],
        active: &[usize],
        eta_out: &mut [f64],
    ) -> f64 {
        let half_inv_var = 0.5 * self.inv_prior_var;
        let mut obj = 0.0_f64;
        for &j in active {
            let xj = x[j];
            obj += half_inv_var * xj * xj;
        }
        eta_out.fill(0.0);
        for &j in active {
            let xj = x[j];
            if xj != 0.0 {
                for &(row_idx, a_ij) in &self.col_rows[j] {
                    eta_out[row_idx] += a_ij * xj;
                }
            }
        }
        for (&eta, &y_i) in eta_out.iter().zip(self.labels.iter()) {
            let log1p_exp = if eta >= 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            obj += log1p_exp - y_i * eta;
        }
        obj
    }

    /// Run `max_iters` fast diagonally-preconditioned sparse proximal-gradient steps over
    /// `self.rows` to center the control-variate reference point `self.x_ref` near the sparse MAP,
    /// soft-thresholding coordinates with `kappa_j > 0` by `step_j * ln(1 + 1 / kappa_j)`, then
    /// recompute exact `p_ref`, `grad_ref`, tight `cv_cap`, and Fisher `vel_scales`.
    ///
    /// Strictly preserves exact unbiased control-variate subsampling and `n_bound_violations == 0`.
    pub fn fit_map_reference(&mut self, max_iters: usize) {
        if max_iters == 0 || self.dim == 0 {
            self.recompute_reference();
            return;
        }

        // Diagonal Hessian preconditioner D_j = 1/sigma_0^2 + 0.25 * sum_{i in R_j} a_ij^2
        // paired with monotone Armijo backtracking on the penalized objective.
        let mut diag_h = vec![self.inv_prior_var; self.dim];
        for &(col, val) in &self.row_entries {
            diag_h[col] += 0.25 * val * val;
        }
        let base_steps: Vec<f64> = diag_h.iter().map(|&h| 1.0 / h.max(1e-12)).collect();
        let l1_pen: Vec<f64> = self
            .kappas
            .iter()
            .map(|&k| if k > 0.0 { (1.0 + 1.0 / k).ln() } else { 0.0 })
            .collect();

        let n_obs = self.labels.len();
        let mut x = self.x_ref.clone();
        let mut x_cand = vec![0.0_f64; self.dim];
        let mut grad = vec![0.0_f64; self.dim];
        let mut eta_cur = vec![0.0_f64; n_obs];
        let mut eta_cand = vec![0.0_f64; n_obs];
        let mut cur_obj = self.penalized_objective_and_eta(&x, &l1_pen, &mut eta_cur);
        let mut scale = 1.0_f64;

        for _ in 0..max_iters {
            for (g, &xj) in grad.iter_mut().zip(x.iter()) {
                *g = xj * self.inv_prior_var;
            }
            for (i, (&eta, &y_i)) in eta_cur.iter().zip(self.labels.iter()).enumerate() {
                let resid = sigmoid(eta) - y_i;
                for &(col, val) in self.row_slice(i) {
                    grad[col] += val * resid;
                }
            }

            let mut accepted = false;
            let mut trial_scale = (scale * 1.25).min(2.0);
            for _ in 0..10 {
                for j in 0..self.dim {
                    let step_j = trial_scale * base_steps[j];
                    let z = x[j] - step_j * grad[j];
                    let thresh = step_j * l1_pen[j];
                    x_cand[j] = if thresh > 0.0 {
                        if z > thresh {
                            z - thresh
                        } else if z < -thresh {
                            z + thresh
                        } else {
                            0.0
                        }
                    } else {
                        z
                    };
                }
                if x_cand.iter().all(|v| v.is_finite()) {
                    let cand_obj =
                        self.penalized_objective_and_eta(&x_cand, &l1_pen, &mut eta_cand);
                    if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 {
                        x.copy_from_slice(&x_cand);
                        core::mem::swap(&mut eta_cur, &mut eta_cand);
                        cur_obj = cand_obj;
                        scale = trial_scale;
                        accepted = true;
                        break;
                    }
                }
                trial_scale *= 0.5;
            }
            if !accepted {
                break;
            }
        }

        // Debias the discovered active support on the smooth Gaussian slab potential U(x)
        // (holding inactive coordinates at 0.0) so active x_ref entries sit at the true
        // slab posterior mode rather than the L1-shrunk mode.
        let active: Vec<usize> = (0..self.dim).filter(|&j| x[j] != 0.0).collect();
        if !active.is_empty() {
            let mut slab_obj = self.slab_objective_active_and_eta(&x, &active, &mut eta_cur);
            let mut slab_scale = 1.0_f64;
            let polish_iters = (max_iters / 2).max(5);
            let mut resid_buf = vec![0.0_f64; n_obs];
            for _ in 0..polish_iters {
                for ((r, &eta), &y_i) in resid_buf
                    .iter_mut()
                    .zip(eta_cur.iter())
                    .zip(self.labels.iter())
                {
                    *r = sigmoid(eta) - y_i;
                }
                for &j in &active {
                    let mut gj = x[j] * self.inv_prior_var;
                    for &(row_idx, a_ij) in &self.col_rows[j] {
                        gj += a_ij * resid_buf[row_idx];
                    }
                    grad[j] = gj;
                }
                let mut accepted = false;
                let mut trial_scale = (slab_scale * 1.25).min(2.0);
                for _ in 0..8 {
                    x_cand.copy_from_slice(&x);
                    let mut all_finite = true;
                    for &j in &active {
                        let val = x[j] - trial_scale * base_steps[j] * grad[j];
                        if !val.is_finite() {
                            all_finite = false;
                            break;
                        }
                        x_cand[j] = val;
                    }
                    if all_finite {
                        let cand_obj =
                            self.slab_objective_active_and_eta(&x_cand, &active, &mut eta_cand);
                        if cand_obj.is_finite() && cand_obj <= slab_obj + 1e-12 {
                            for &j in &active {
                                x[j] = x_cand[j];
                            }
                            core::mem::swap(&mut eta_cur, &mut eta_cand);
                            slab_obj = cand_obj;
                            slab_scale = trial_scale;
                            accepted = true;
                            break;
                        }
                    }
                    trial_scale *= 0.5;
                }
                if !accepted {
                    break;
                }
            }
        }

        if x.iter().all(|v| v.is_finite()) {
            self.x_ref = x;
        }
        self.recompute_reference();
    }

    /// Current control-variate reference point `x_ref`.
    #[inline]
    #[must_use]
    pub fn reference_point(&self) -> &[f64] {
        &self.x_ref
    }

    /// Set the control-variate reference point `x_ref` (e.g., an approximate MAP estimate).
    ///
    /// # Panics
    ///
    /// Panics if `x_ref.len() != self.dim()`.
    #[must_use]
    pub fn with_reference_point(mut self, x_ref: Vec<f64>) -> Self {
        assert_eq!(x_ref.len(), self.dim, "x_ref length must equal dim");
        self.x_ref = x_ref;
        self.recompute_reference();
        self
    }

    /// Override sticky rates with per-coordinate values (e.g. `0.0` for an unpenalized intercept).
    ///
    /// # Panics
    ///
    /// Panics if `kappas.len() != self.dim()` or any value is negative/non-finite.
    #[must_use]
    pub fn with_per_coord_kappa(mut self, kappas: Vec<f64>) -> Self {
        assert_eq!(kappas.len(), self.dim, "kappas length must equal dim");
        assert!(
            kappas.iter().all(|&k| k.is_finite() && k >= 0.0),
            "all kappas must be finite and non-negative"
        );
        self.kappas = kappas;
        self
    }

    /// Set the column row-count threshold above which dense-column subsampling is used
    /// (default: `64`).
    #[must_use]
    pub fn with_subsample_threshold(mut self, threshold: usize) -> Self {
        self.subsample_threshold = threshold;
        self.rebuild_velocity_bounds();
        self
    }

    /// Enable or disable Fisher-diagonal velocity preconditioning (enabled by default).
    #[must_use]
    pub fn with_preconditioning(mut self, enabled: bool) -> Self {
        self.preconditioned = enabled;
        self.rebuild_velocity_bounds();
        self
    }

    /// Number of observations `N`.
    #[inline]
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.labels.len()
    }

    /// Number of rows touching column `coord`.
    #[inline]
    #[must_use]
    pub fn col_nnz(&self, coord: usize) -> usize {
        self.col_rows[coord].len()
    }

    /// Exact coordinate Lipschitz constant `L_j = 0.25 * sum_{i in R_j} |a_ij| * ||a_i||_2`.
    #[inline]
    #[must_use]
    pub fn lipschitz_bound(&self, coord: usize) -> f64 {
        self.col_lipschitz[coord]
    }

    #[inline]
    fn row_dot_lazy(&self, row_idx: usize, state: &LazyCoordState<'_>) -> f64 {
        let mut dot = 0.0;
        for &(col, val) in self.row_slice(row_idx) {
            dot += val * state.pos(col);
        }
        dot
    }

    fn eval_hessian_cv_dense(
        &self,
        coord: usize,
        di: usize,
        state: &LazyCoordState<'_>,
        rng: &mut Substream,
    ) -> f64 {
        let n_dense = self.dense_cols.len();
        let n_sparse = self.sparse_cols.len();
        let x_j = state.pos(coord);
        let prior_grad = x_j * self.inv_prior_var;

        // 1. Exact dense-dense Hessian dot + exact dense u_D norm.
        let mut h_val = 0.0_f64;
        let mut u_d_sq = 0.0_f64;
        let dd_row = &self.hess_dd[di * n_dense..(di + 1) * n_dense];
        for (dj, &col) in self.dense_cols.iter().enumerate() {
            let dx = state.pos(col) - self.x_ref[col];
            h_val += dd_row[dj] * dx;
            let u = dx * self.inv_vel_scales[col];
            u_d_sq += u * u;
        }
        let u_d_norm = u_d_sq.sqrt();

        // 2. Pure-dense 1-row remainder draw `R_D`.
        let mut rem_d = 0.0_f64;
        if self.dense_rem_w[di] > 0.0 {
            let cdf = &self.dense_rem_cdf[di];
            let buckets = &self.dense_rem_buckets[di];
            let pick = Self::sample_cdf_index(cdf, buckets, rng.uniform_f64());
            let (row_u32, scale_d) = self.dense_rem_rows[di][pick];
            let row_idx = row_u32 as usize;
            let mut d_eta_d = 0.0_f64;
            for &(col, val) in self.row_slice(row_idx) {
                if self.col_to_dense_idx[col] != usize::MAX {
                    d_eta_d += val * (state.pos(col) - self.x_ref[col]);
                }
            }
            let eta_d = self.eta_ref[row_idx] + d_eta_d;
            let r_d = sigmoid(eta_d) - self.p_ref[row_idx] - self.w_ref[row_idx] * d_eta_d;
            rem_d = scale_d * r_d;
        }

        // 3. Exact dense-sparse Hessian dot + 1-row sparse-cross remainder draw `R_S`.
        let mut rem_s = 0.0_f64;
        if n_sparse > 0 {
            let pair_base = di * n_sparse;
            let pair_slice = &self.ds_pair_stats[pair_base..pair_base + n_sparse];
            let c2_2u = 2.0 * LOGISTIC_TAYLOR2_C2 * u_d_norm;
            let mut c0 = 0.0_f64;
            let mut l0 = 0.0_f64;
            for (si, &k_col) in self.sparse_cols.iter().enumerate() {
                let dx = state.pos(k_col) - self.x_ref[k_col];
                if dx != 0.0 {
                    let st = &pair_slice[si];
                    h_val += st.hess * dx;
                    let dx_abs = dx.abs();
                    c0 += c2_2u * st.q_dd1 * dx_abs + LOGISTIC_TAYLOR2_C2 * st.q_ss2 * dx * dx;
                    l0 += 0.25 * st.q_s1 * dx_abs;
                }
            }

            let use_quad = c0 <= l0;
            let w_total = if use_quad { c0 } else { l0 };
            if w_total > 0.0 {
                let target = rng.uniform_f64() * w_total;
                let mut acc = 0.0_f64;
                let mut picked_si = None;
                let mut picked_w = 0.0_f64;
                for (si, &k_col) in self.sparse_cols.iter().enumerate() {
                    let dx = state.pos(k_col) - self.x_ref[k_col];
                    if dx != 0.0 {
                        let st = &pair_slice[si];
                        let dx_abs = dx.abs();
                        let w = if use_quad {
                            c2_2u * st.q_dd1 * dx_abs + LOGISTIC_TAYLOR2_C2 * st.q_ss2 * dx * dx
                        } else {
                            0.25 * st.q_s1 * dx_abs
                        };
                        if w > 0.0 {
                            picked_si = Some(si);
                            picked_w = w;
                            acc += w;
                            if acc >= target {
                                break;
                            }
                        }
                    }
                }
                if let Some(si) = picked_si {
                    let pair_idx = pair_base + si;
                    let start = self.ds_pair_offsets[pair_idx];
                    let end = self.ds_pair_offsets[pair_idx + 1];
                    let cdf = &self.ds_pair_cdf[start..end];
                    let u_row = rng.uniform_f64();
                    let rel_pick = cdf.partition_point(|&c| c < u_row).min(cdf.len() - 1);
                    let (row_u32, sign_aij_over_aik) = self.ds_pair_rows[start + rel_pick];
                    let row_idx = row_u32 as usize;

                    let mut d_eta_d = 0.0_f64;
                    let mut d_eta_s = 0.0_f64;
                    for &(col, val) in self.row_slice(row_idx) {
                        let dx = state.pos(col) - self.x_ref[col];
                        if self.col_to_dense_idx[col] == usize::MAX {
                            d_eta_s += val * dx;
                        } else {
                            d_eta_d += val * dx;
                        }
                    }
                    let eta_d = self.eta_ref[row_idx] + d_eta_d;
                    let r_s =
                        sigmoid(eta_d + d_eta_s) - sigmoid(eta_d) - self.w_ref[row_idx] * d_eta_s;

                    let psi = if self.row_sparse_count[row_idx] <= 1 {
                        1.0
                    } else {
                        let k_picked = self.sparse_cols[si];
                        let rd2 = self.row_dense_l2[row_idx];
                        let c_i = self.row_sparse_l1_a[row_idx];
                        let mut num_k = 0.0_f64;
                        let mut den = 0.0_f64;
                        for &(col, val) in self.row_slice(row_idx) {
                            if self.col_to_dense_idx[col] == usize::MAX {
                                let dx_m = (state.pos(col) - self.x_ref[col]).abs();
                                let term = if use_quad {
                                    val.abs()
                                        * (c2_2u * rd2 * dx_m
                                            + LOGISTIC_TAYLOR2_C2 * c_i * dx_m * dx_m)
                                } else {
                                    val.abs() * 0.25 * dx_m
                                };
                                den += term;
                                if col == k_picked {
                                    num_k = term;
                                }
                            }
                        }
                        if den > 0.0 { num_k / den } else { 0.0 }
                    };

                    let q_s1 = pair_slice[si].q_s1;
                    rem_s = (w_total / picked_w) * q_s1 * sign_aij_over_aik * psi * r_s;
                }
            }
        }

        prior_grad + self.grad_ref[coord] + h_val + rem_d + rem_s
    }

    fn eval_hessian_cv_sparse(
        &self,
        coord: usize,
        si: usize,
        state: &LazyCoordState<'_>,
        rng: &mut Substream,
    ) -> f64 {
        let n_dense = self.dense_cols.len();
        let x_j = state.pos(coord);
        let prior_grad = x_j * self.inv_prior_var;

        // 1. Exact Hessian dot: self + dense cols + co-occurring sparse cols.
        let mut h_val = self.hess_diag[coord] * (x_j - self.x_ref[coord]);
        if n_dense > 0 {
            let sd_row = &self.hess_sd[si * n_dense..(si + 1) * n_dense];
            for (di, &col) in self.dense_cols.iter().enumerate() {
                h_val += sd_row[di] * (state.pos(col) - self.x_ref[col]);
            }
        }
        for &(k_col, h_jk) in &self.hess_ss_off[si] {
            h_val += h_jk * (state.pos(k_col) - self.x_ref[k_col]);
        }

        // 2. 1-row importance-weighted 2nd-order Taylor remainder draw.
        let cdf = &self.sparse_rem_cdf[si];
        let u = rng.uniform_f64();
        let pick = cdf.partition_point(|&c| c < u).min(cdf.len() - 1);
        let (row_idx, _a_ij) = self.col_rows[coord][pick];
        let eta = self.row_dot_lazy(row_idx, state);
        let d_eta = eta - self.eta_ref[row_idx];
        let r_i = sigmoid(eta) - self.p_ref[row_idx] - self.w_ref[row_idx] * d_eta;

        prior_grad + self.grad_ref[coord] + h_val + self.sparse_rem_scales[si][pick] * r_i
    }

    fn bound_hessian_cv_dense(
        &self,
        coord: usize,
        di: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        let n_dense = self.dense_cols.len();
        let n_sparse = self.sparse_cols.len();
        let vj = state.vel(coord);
        let xj = state.pos(coord);
        let abs_v = vj.abs();
        let sign_v = if vj > 0.0 { 1.0 } else { -1.0 };

        // Exact dense-dense Hessian dot + exact dense u_D norm.
        let mut h_val = 0.0_f64;
        let mut u_d_sq = 0.0_f64;
        let dd_row = &self.hess_dd[di * n_dense..(di + 1) * n_dense];
        for (dj, &col) in self.dense_cols.iter().enumerate() {
            let dx = state.pos(col) - self.x_ref[col];
            h_val += dd_row[dj] * dx;
            let u = dx * self.inv_vel_scales[col];
            u_d_sq += u * u;
        }
        let u_d_norm = u_d_sq.sqrt();

        // Fused dense-sparse Hessian dot + sparse-cross remainder accumulators.
        let mut sum_dd1_dx = 0.0_f64;
        let mut sum_ss2_dx2 = 0.0_f64;
        let mut sum_ss2_sk_dx = 0.0_f64;
        let mut sum_s1_dx = 0.0_f64;
        if n_sparse > 0 {
            let pair_base = di * n_sparse;
            let pair_slice = &self.ds_pair_stats[pair_base..pair_base + n_sparse];
            for (si, &k_col) in self.sparse_cols.iter().enumerate() {
                let dx = state.pos(k_col) - self.x_ref[k_col];
                if dx != 0.0 {
                    let st = &pair_slice[si];
                    h_val += st.hess * dx;
                    let dx_abs = dx.abs();
                    sum_dd1_dx += st.q_dd1 * dx_abs;
                    sum_ss2_dx2 += st.q_ss2 * dx * dx;
                    sum_ss2_sk_dx += st.q_ss2_sk * dx_abs;
                    sum_s1_dx += st.q_s1 * dx_abs;
                }
            }
        }

        let base_drift = sign_v * (xj * self.inv_prior_var + self.grad_ref[coord] + h_val);
        let b_prior_hess = vj * vj * (self.inv_prior_var + self.hess_diag[coord])
            + abs_v * self.hess_off_slope[coord];

        // Pure-dense remainder `R_D`: choose quadratic vs linear bound.
        let w_d = self.dense_rem_w[di];
        let b_d = self.dense_rem_slope_ratio[di];
        let rd_a_quad = LOGISTIC_TAYLOR2_C2 * w_d * u_d_norm * u_d_norm;
        let rd_a_lin = 0.25 * w_d * self.dense_rem_inv_r2_max[di] * u_d_norm;
        let use_rd_quad = w_d > 0.0 && rd_a_quad <= rd_a_lin;

        // Sparse-cross remainder `R_S`: choose quadratic vs linear bound.
        let sqrt_nd = (n_dense as f64).sqrt();
        let rs_c0 =
            2.0 * LOGISTIC_TAYLOR2_C2 * u_d_norm * sum_dd1_dx + LOGISTIC_TAYLOR2_C2 * sum_ss2_dx2;
        let rs_l0 = 0.25 * sum_s1_dx;
        let use_rs_quad = n_sparse > 0 && rs_c0 <= rs_l0;

        let mut a_rem = 0.0_f64;
        let mut b_rem_lin = 0.0_f64;
        let mut c_rem_quad = 0.0_f64;

        if use_rd_quad {
            a_rem += rd_a_quad;
            b_rem_lin += 2.0 * LOGISTIC_TAYLOR2_C2 * w_d * u_d_norm * b_d;
            c_rem_quad += LOGISTIC_TAYLOR2_C2 * w_d * b_d * b_d;
        } else if w_d > 0.0 {
            a_rem += rd_a_lin;
            b_rem_lin += 0.25 * w_d * self.dense_rem_inv_r2_max[di] * b_d;
        }

        if use_rs_quad {
            a_rem += rs_c0;
            b_rem_lin += 2.0 * LOGISTIC_TAYLOR2_C2 * u_d_norm * self.ds_slope_dd1_u[di]
                + 2.0 * LOGISTIC_TAYLOR2_C2 * sqrt_nd * sum_dd1_dx
                + 2.0 * LOGISTIC_TAYLOR2_C2 * sum_ss2_sk_dx;
            c_rem_quad += self.ds_slope_quad_const[di];
        } else if n_sparse > 0 {
            a_rem += rs_l0;
            b_rem_lin += self.ds_slope_lin_const[di];
        }

        // Tiny safety factor absorbs IEEE-754 rounding between `t_0` and `t_now`.
        let safety = 1.0 + 1e-10;
        let a_rem = a_rem * safety + 1e-13;
        let b_rem_lin = b_rem_lin * safety;
        let c_rem_quad = c_rem_quad * safety;

        let (b_total, horizon) = if c_rem_quad > 0.0 {
            let b_base = b_prior_hess + abs_v * b_rem_lin;
            let c_scaled = abs_v * c_rem_quad;
            let h = (b_base.max(0.5) / c_scaled).clamp(0.05, 4.0);
            (b_base + c_scaled * h, h)
        } else {
            (b_prior_hess + abs_v * b_rem_lin, f64::INFINITY)
        };

        (
            LinearRateBound::new(abs_v * (base_drift + a_rem), b_total),
            horizon,
        )
    }

    fn bound_hessian_cv_sparse(
        &self,
        coord: usize,
        si: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        let n_dense = self.dense_cols.len();
        let vj = state.vel(coord);
        let xj = state.pos(coord);
        let abs_v = vj.abs();
        let sign_v = if vj > 0.0 { 1.0 } else { -1.0 };

        let dx_j = xj - self.x_ref[coord];
        let mut h_val = self.hess_diag[coord] * dx_j;
        let mut u_d_sq = 0.0_f64;
        if n_dense > 0 {
            let sd_row = &self.hess_sd[si * n_dense..(si + 1) * n_dense];
            for (di, &col) in self.dense_cols.iter().enumerate() {
                let dx = state.pos(col) - self.x_ref[col];
                h_val += sd_row[di] * dx;
                let u = dx * self.inv_vel_scales[col];
                u_d_sq += u * u;
            }
        }
        let u_d_norm = u_d_sq.sqrt();

        let mut u_other_s_sq = 0.0_f64;
        let need_other_s = self.sp_alpha_other_s[si] > 0.0;
        for &(k_col, h_jk) in &self.hess_ss_off[si] {
            let dx = state.pos(k_col) - self.x_ref[k_col];
            h_val += h_jk * dx;
            if need_other_s {
                let u = dx * self.inv_vel_scales[k_col];
                u_other_s_sq += u * u;
            }
        }
        let u_other_s_norm = u_other_s_sq.sqrt();

        let base_drift = sign_v * (xj * self.inv_prior_var + self.grad_ref[coord] + h_val);
        let b_prior_hess = vj * vj * (self.inv_prior_var + self.hess_diag[coord])
            + abs_v * self.hess_off_slope[coord];

        let w_j = self.sparse_rem_w[si];
        let a_j = self.sp_alpha_self[si] * dx_j.abs()
            + self.sp_alpha_dense[si] * u_d_norm
            + self.sp_alpha_other_s[si] * u_other_s_norm;
        let b_j = self.sp_beta[si];

        let rem_a_quad = LOGISTIC_TAYLOR2_C2 * w_j * a_j * a_j;
        let rem_a_lin = 0.25 * w_j * self.sp_gamma_lin[si] * a_j;
        let safety = 1.0 + 1e-10;

        if w_j > 0.0 && rem_a_quad <= rem_a_lin {
            let a_rem = rem_a_quad * safety + 1e-13;
            let b_rem_lin = (2.0 * LOGISTIC_TAYLOR2_C2 * w_j * a_j * b_j) * safety;
            let c_rem_quad = (LOGISTIC_TAYLOR2_C2 * w_j * b_j * b_j) * safety;
            let b_base = b_prior_hess + abs_v * b_rem_lin;
            let c_scaled = abs_v * c_rem_quad;
            let (b_total, horizon) = if c_scaled > 0.0 {
                let h = (b_base.max(0.5) / c_scaled).clamp(0.05, 4.0);
                (b_base + c_scaled * h, h)
            } else {
                (b_base, f64::INFINITY)
            };
            (
                LinearRateBound::new(abs_v * (base_drift + a_rem), b_total),
                horizon,
            )
        } else {
            let a_rem = rem_a_lin * safety + 1e-13;
            let b_rem_lin = (0.25 * w_j * self.sp_gamma_lin[si] * b_j) * safety;
            (
                LinearRateBound::new(
                    abs_v * (base_drift + a_rem),
                    b_prior_hess + abs_v * b_rem_lin,
                ),
                f64::INFINITY,
            )
        }
    }
}

impl LocalFactorOracle for SparseLogisticSubsampleOracle {
    #[inline]
    fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn neighbors(&self, _coord: usize) -> &[usize] {
        // Event bounds depend solely on coordinate j's own position and velocity;
        // lazy trajectory evaluation reads arbitrary row columns on demand in O(nnz(row)).
        &[]
    }

    fn partial_deriv(&self, coord: usize, x: &[f64]) -> f64 {
        let mut grad = x[coord] * self.inv_prior_var;
        for &(row_idx, a_ij) in &self.col_rows[coord] {
            let mut eta = 0.0;
            for &(col, val) in self.row_slice(row_idx) {
                eta += val * x[col];
            }
            grad += a_ij * (sigmoid(eta) - self.labels[row_idx]);
        }
        grad
    }

    fn eval_partial_deriv_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
        rng: &mut Substream,
    ) -> f64 {
        let rows_j = &self.col_rows[coord];
        if rows_j.is_empty() {
            return state.pos(coord) * self.inv_prior_var;
        }

        if self.use_hessian_cv {
            let di = self.col_to_dense_idx[coord];
            if di != usize::MAX {
                return self.eval_hessian_cv_dense(coord, di, state, rng);
            }
            let si = self.col_to_sparse_idx[coord];
            return self.eval_hessian_cv_sparse(coord, si, state, rng);
        }

        let x_j = state.pos(coord);
        let prior_grad = x_j * self.inv_prior_var;
        if rows_j.len() <= self.subsample_threshold {
            // Exact sparse column gradient using O(1) lazy positions.
            let mut grad = prior_grad;
            for &(row_idx, a_ij) in rows_j {
                let eta = self.row_dot_lazy(row_idx, state);
                grad += a_ij * (sigmoid(eta) - self.labels[row_idx]);
            }
            return grad;
        }

        // Fallback 1st-order velocity-scaled Lipschitz-importance-weighted CV estimator.
        let cdf = &self.col_cdf[coord];
        let buckets = &self.col_cdf_buckets[coord];
        let pick = Self::sample_cdf_index(cdf, buckets, rng.uniform_f64());
        let (row_idx, a_ij) = rows_j[pick];
        let eta = self.row_dot_lazy(row_idx, state);
        let p_cur = sigmoid(eta);
        let sign_a = if a_ij >= 0.0 { 1.0 } else { -1.0 };
        let inv_q_times_a = (4.0 * self.col_vel_lip[coord] * self.inv_row_vel_l2[row_idx]) * sign_a;

        prior_grad + self.grad_ref[coord] + inv_q_times_a * (p_cur - self.p_ref[row_idx])
    }

    #[inline]
    fn event_bound(&self, coord: usize, x: &[f64], v: &[f64]) -> LinearRateBound {
        let vj = v[coord];
        let xj = x[coord];
        let b = vj * vj * self.inv_prior_var;

        let n_j = self.col_rows[coord].len();
        if n_j == 0 {
            return LinearRateBound::new(vj * xj * self.inv_prior_var, b);
        }

        if n_j <= self.subsample_threshold {
            let a = if vj > 0.0 {
                vj * (xj * self.inv_prior_var + self.exact_upper_pos[coord])
            } else {
                (-vj) * (-xj * self.inv_prior_var + self.exact_upper_neg[coord])
            };
            LinearRateBound::new(a, b)
        } else {
            let a = if vj > 0.0 {
                vj * (xj * self.inv_prior_var + self.grad_ref[coord] + self.cv_cap_pos[coord])
            } else {
                (-vj) * (-xj * self.inv_prior_var - self.grad_ref[coord] + self.cv_cap_neg[coord])
            };
            LinearRateBound::new(a, b)
        }
    }

    #[inline]
    fn scaled_ref_metric(&self) -> Option<(&[f64], &[f64])> {
        if self.use_hessian_cv {
            if self.dense_cols.len() > 64 {
                Some((&self.x_ref, &self.inv_dense_vel_scales))
            } else {
                None
            }
        } else {
            Some((&self.x_ref, &self.inv_vel_scales))
        }
    }

    #[inline]
    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        let n_j = self.col_rows[coord].len();
        if n_j == 0 {
            let vj = state.vel(coord);
            let xj = state.pos(coord);
            return (
                LinearRateBound::new(vj * xj * self.inv_prior_var, vj * vj * self.inv_prior_var),
                f64::INFINITY,
            );
        }

        if self.use_hessian_cv {
            let di = self.col_to_dense_idx[coord];
            if di != usize::MAX {
                return self.bound_hessian_cv_dense(coord, di, state);
            }
            let si = self.col_to_sparse_idx[coord];
            return self.bound_hessian_cv_sparse(coord, si, state);
        }

        if n_j <= self.subsample_threshold {
            return (self.event_bound(coord, state.x, state.v), f64::INFINITY);
        }
        let vj = state.vel(coord);
        let xj = state.pos(coord);
        let abs_v = vj.abs();
        let (base_drift, cap_dir) = if vj > 0.0 {
            (
                xj * self.inv_prior_var + self.grad_ref[coord],
                self.cv_cap_pos[coord],
            )
        } else {
            (
                -xj * self.inv_prior_var - self.grad_ref[coord],
                self.cv_cap_neg[coord],
            )
        };

        let b_prior = vj * vj * self.inv_prior_var;
        if let Some(u_norm_sq) = state.scaled_ref_dist_sq() {
            let lip2 = self.col_vel_lip[coord];
            let lip_err = lip2 * u_norm_sq.sqrt();
            if lip_err < cap_dir {
                let slope_extra = lip2 * self.col_slope_ratio[coord];
                let a_lip = abs_v * (base_drift + lip_err);
                let b_lip = b_prior + abs_v * slope_extra;
                let horizon = if slope_extra > 0.0 {
                    ((cap_dir - lip_err) / slope_extra).max(1e-6)
                } else {
                    f64::INFINITY
                };
                return (LinearRateBound::new(a_lip, b_lip), horizon);
            }
        }
        (
            LinearRateBound::new(abs_v * (base_drift + cap_dir), b_prior),
            f64::INFINITY,
        )
    }

    fn event_bound_lazy(&self, coord: usize, state: &LazyCoordState<'_>) -> LinearRateBound {
        self.event_bound_and_horizon_lazy(coord, state).0
    }

    fn bound_horizon_lazy(&self, coord: usize, state: &LazyCoordState<'_>) -> f64 {
        self.event_bound_and_horizon_lazy(coord, state).1
    }

    #[inline]
    fn sticky_rate(&self, coord: usize) -> f64 {
        self.kappas[coord]
    }

    #[inline]
    fn velocity_scale(&self, coord: usize) -> f64 {
        if self.preconditioned {
            self.vel_scales[coord]
        } else {
            1.0
        }
    }

    fn default_init(&self) -> Option<Vec<f64>> {
        Some(self.x_ref.clone())
    }
}

#[cfg(test)]
mod sparse_logistic_hessian_cv_tests {
    use super::*;

    #[test]
    fn hessian_cv_eval_partial_deriv_lazy_is_exact_unbiased_and_dominated() {
        let d = 10_usize;
        let n_dense = 3_usize;
        let n_sparse = d - n_dense;
        let n_obs = 120_usize;
        let mut rng = Substream::new(2026_1699, PhaseDomain::Pilot, 0, 0);
        let mut rows = Vec::with_capacity(n_obs);
        let mut labels = Vec::with_capacity(n_obs);
        for i in 0..n_obs {
            let mut row = Vec::new();
            for c in 0..n_dense {
                row.push((c, rng.normal_f64() * 0.7));
            }
            let s1 = n_dense + (i % n_sparse);
            row.push((s1, if i % 3 == 0 { -1.2 } else { 1.0 }));
            // Multi-sparse-per-row entries on half the rows to exercise `psi` splitting.
            if i % 2 == 0 {
                let s2 = n_dense + ((i * 5 + 1) % n_sparse);
                if s2 != s1 {
                    row.push((s2, 0.8));
                }
            }
            rows.push(row);
            labels.push(if rng.uniform_f64() < 0.5 { 1.0 } else { 0.0 });
        }

        let mut x_ref = vec![0.0_f64; d];
        x_ref[0] = 0.6;
        x_ref[1] = -0.5;
        x_ref[n_dense] = 0.9;
        x_ref[n_dense + 1] = -0.4;

        let oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.02)
            .with_subsample_threshold(40)
            .with_reference_point(x_ref);
        assert!(oracle.use_hessian_cv);

        // Test both near x_ref (quadratic regime) and far from x_ref (linear regime).
        let test_states: [(&str, Vec<f64>); 2] = [
            (
                "near_xref",
                vec![0.75, -0.35, 0.2, 1.1, -0.25, 0.0, 0.15, -0.1, 0.0, 0.3],
            ),
            (
                "far_xref",
                vec![6.0, -5.5, 4.0, -7.0, 5.0, -4.5, 3.0, -3.5, 2.5, -2.0],
            ),
        ];
        let n_draws = if cfg!(debug_assertions) {
            2_000_usize
        } else {
            8_000_usize
        };
        let last_t = vec![0.0_f64; d];

        for (label, x) in &test_states {
            let v_pos: Vec<f64> = (0..d).map(|j| oracle.velocity_scale(j)).collect();
            let v_neg: Vec<f64> = v_pos.iter().map(|&v| -v).collect();
            let state_pos = LazyCoordState {
                x,
                v: &v_pos,
                last_t: &last_t,
                t_now: 0.0,
                scaled_ref_dist_sq: None,
            };
            let state_neg = LazyCoordState {
                x,
                v: &v_neg,
                last_t: &last_t,
                t_now: 0.0,
                scaled_ref_dist_sq: None,
            };

            for coord in [0_usize, 1, 2, n_dense, n_dense + 1, n_dense + 3] {
                let exact = oracle.partial_deriv(coord, x);
                let bound_pos = oracle.event_bound_lazy(coord, &state_pos).eval(0.0);
                let bound_neg = oracle.event_bound_lazy(coord, &state_neg).eval(0.0);
                let mut sum = 0.0_f64;
                let mut sum_sq = 0.0_f64;
                for _ in 0..n_draws {
                    let est = oracle.eval_partial_deriv_lazy(coord, &state_pos, &mut rng);
                    let rate_pos = (v_pos[coord] * est).max(0.0);
                    let rate_neg = (v_neg[coord] * est).max(0.0);
                    assert!(
                        rate_pos <= bound_pos * (1.0 + 1e-10) + 1e-12,
                        "{label} coord={coord}: +rate {rate_pos} exceeded bound {bound_pos}"
                    );
                    assert!(
                        rate_neg <= bound_neg * (1.0 + 1e-10) + 1e-12,
                        "{label} coord={coord}: -rate {rate_neg} exceeded bound {bound_neg}"
                    );
                    sum += est;
                    sum_sq += est * est;
                }
                let mean = sum / (n_draws as f64);
                let var = (sum_sq / (n_draws as f64) - mean * mean).max(0.0);
                let se = (var / (n_draws as f64)).sqrt();
                let tol = (4.5 * se).max(1e-9);
                assert!(
                    (mean - exact).abs() <= tol,
                    "{label} coord={coord}: unbiasedness failed: mean={mean:.6} vs exact={exact:.6} (se={se:.6})"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Built-in Oracle 3: Sparse Lower-Triangular Cholesky Precision
// (Bierkens et al. 2023, Sec. 4.4)
// ---------------------------------------------------------------------------

/// Sparse lower-triangular Cholesky precision matrix oracle (`Omega = X X^T`, `d = p(p+1)/2`)
/// from Bierkens et al. (2023, Section 4.4 — scales to `p = 200, d = 20,100`).
///
/// Columns of `X` are completely decoupled in the Gaussian likelihood
/// `N * sum_j log X_{jj} - 0.5 * tr(X^T S X)`, so each coordinate's neighborhood consists solely
/// of entries in the same column `j` (size at most `p`).
///
/// - Sub-diagonal entries (`i > j`) carry a Gaussian slab prior plus Dirac spike at `0` (`kappa`)
///   and have exact affine reflection bounds (zero thinning rejections).
/// - Diagonal entries (`i == j`) are strictly positive (`kappa = 0.0`, no sticking) and use exact
///   convex/concave secant-and-tangent horizon bounds around the `-N / X_{jj}` barrier so `X_{jj}`
///   never crosses `0`.
#[derive(Clone, Debug)]
pub struct SparsePrecisionCholeskyOracle {
    p: usize,
    n_obs: f64,
    /// Row-major `p x p` empirical scatter matrix `S = sum_{n=1}^N Y_n Y_n^T`.
    scatter: Vec<f64>,
    inv_prior_var: f64,
    prior_mean: Vec<f64>,
    kappa: f64,
    /// For each flat index `idx`, its `(row, col)` with `row >= col`.
    coords: Vec<(usize, usize)>,
    /// Starting flat index in `0..d` for each column `j` (column entries are contiguous `start..start+(p-j)`).
    col_start: Vec<usize>,
    /// For each column `j`, the list of flat indices in column `j` (`rows j..p`).
    col_indices: Vec<Vec<usize>>,
    vel_scales: Vec<f64>,
    preconditioned: bool,
}

impl SparsePrecisionCholeskyOracle {
    /// Column-major lower-triangular flat index for `(row, col)` with `row >= col`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= p` or `col > row`.
    #[inline]
    #[must_use]
    pub fn lower_tri_index(p: usize, row: usize, col: usize) -> usize {
        assert!(
            row < p && col <= row,
            "invalid lower-triangular entry ({row}, {col}) for p={p}"
        );
        let col_offset = col * p - col * (col.saturating_sub(1)) / 2;
        col_offset + (row - col)
    }

    /// Invert [`Self::lower_tri_index`] to recover `(row, col)` with `row >= col`.
    ///
    /// # Panics
    ///
    /// Panics if `idx >= p * (p + 1) / 2`.
    #[must_use]
    pub fn lower_tri_coords(p: usize, idx: usize) -> (usize, usize) {
        let total = p * (p + 1) / 2;
        assert!(
            idx < total,
            "lower-triangular index {idx} out of bounds for p={p}"
        );
        let mut offset = 0;
        for col in 0..p {
            let len = p - col;
            if idx < offset + len {
                return (col + (idx - offset), col);
            }
            offset += len;
        }
        unreachable!("idx < p*(p+1)/2")
    }

    /// Construct from a row-major `p x p` scatter matrix `S = sum_{n=1}^N Y_n Y_n^T`.
    ///
    /// # Panics
    ///
    /// Panics if `p == 0`, `n_obs == 0`, `scatter.len() != p * p`, `prior_sd <= 0.0`,
    /// or `kappa < 0.0`.
    #[must_use]
    pub fn new(p: usize, n_obs: usize, scatter: Vec<f64>, prior_sd: f64, kappa: f64) -> Self {
        assert!(p > 0, "matrix dimension p must be positive");
        assert!(n_obs > 0, "n_obs must be positive");
        assert_eq!(scatter.len(), p * p, "scatter length must equal p * p");
        assert!(
            prior_sd.is_finite() && prior_sd > 0.0,
            "prior_sd must be positive"
        );
        assert!(
            kappa.is_finite() && kappa >= 0.0,
            "kappa must be non-negative"
        );

        let d = p * (p + 1) / 2;
        let inv_prior_var = 1.0 / (prior_sd * prior_sd);

        let mut coords = Vec::with_capacity(d);
        let mut col_start = Vec::with_capacity(p);
        let mut col_indices = Vec::with_capacity(p);
        let mut vel_scales = Vec::with_capacity(d);

        let n_obs_f = n_obs as f64;
        for col in 0..p {
            col_start.push(coords.len());
            let mut col_vec = Vec::with_capacity(p - col);
            for row in col..p {
                let idx = coords.len();
                coords.push((row, col));
                col_vec.push(idx);
                let s_rr = scatter[row * p + row].max(0.0);
                let curvature = if row == col {
                    // Exact diagonal Hessian at feasible_init: S_{jj} + 1/sigma_0^2 + N / x0_diag^2.
                    let x0_diag = (n_obs_f / (s_rr + inv_prior_var).max(1e-6)).sqrt();
                    s_rr + inv_prior_var + n_obs_f / (x0_diag * x0_diag)
                } else {
                    s_rr + inv_prior_var
                };
                vel_scales.push(1.0 / curvature.sqrt());
            }
            col_indices.push(col_vec);
        }

        Self {
            p,
            n_obs: n_obs as f64,
            scatter,
            inv_prior_var,
            prior_mean: vec![0.0; d],
            kappa,
            coords,
            col_start,
            col_indices,
            vel_scales,
            preconditioned: true,
        }
    }

    /// Construct directly from `N` observation vectors `Y_n in R^p`.
    ///
    /// # Panics
    ///
    /// Panics if `observations` is empty or any vector length differs from `p`.
    #[must_use]
    pub fn from_observations(
        p: usize,
        observations: &[Vec<f64>],
        prior_sd: f64,
        kappa: f64,
    ) -> Self {
        assert!(!observations.is_empty(), "observations must be non-empty");
        let mut scatter = vec![0.0; p * p];
        for y in observations {
            assert_eq!(y.len(), p, "observation length must equal p");
            for r in 0..p {
                let yr = y[r];
                let base = r * p;
                for c in 0..p {
                    scatter[base + c] += yr * y[c];
                }
            }
        }
        Self::new(p, observations.len(), scatter, prior_sd, kappa)
    }

    /// Override slab prior means `c_{ij}` (flat lower-triangular ordering).
    ///
    /// # Panics
    ///
    /// Panics if `prior_mean.len() != self.dim()`.
    #[must_use]
    pub fn with_prior_mean(mut self, prior_mean: Vec<f64>) -> Self {
        assert_eq!(
            prior_mean.len(),
            self.coords.len(),
            "prior_mean length must equal p*(p+1)/2"
        );
        self.prior_mean = prior_mean;
        self
    }

    /// Enable or disable curvature velocity preconditioning (enabled by default).
    #[must_use]
    pub const fn with_preconditioning(mut self, enabled: bool) -> Self {
        self.preconditioned = enabled;
        self
    }

    /// Matrix side length `p`.
    #[inline]
    #[must_use]
    pub const fn matrix_dim(&self) -> usize {
        self.p
    }

    /// Construct a strictly feasible default initial lower-triangular vector with positive
    /// diagonal `X_{jj} = sqrt(N / (S_{jj} + 1/sigma_0^2))` and zero off-diagonals.
    #[must_use]
    pub fn feasible_init(&self) -> Vec<f64> {
        let mut x0 = vec![0.0; self.coords.len()];
        for col in 0..self.p {
            let idx = self.col_indices[col][0];
            let s_jj = self.scatter[col * self.p + col].max(0.0);
            x0[idx] = (self.n_obs / (s_jj + self.inv_prior_var).max(1e-6)).sqrt();
        }
        x0
    }

    /// Reconstruct the row-major `p x p` symmetric precision matrix `Omega = X X^T` from a flat
    /// lower-triangular vector `x_flat`.
    ///
    /// # Panics
    ///
    /// Panics if `x_flat.len() != self.dim()`.
    #[must_use]
    pub fn reconstruct_precision(&self, x_flat: &[f64]) -> Vec<f64> {
        assert_eq!(x_flat.len(), self.coords.len(), "x_flat length mismatch");
        let p = self.p;
        let mut omega = vec![0.0; p * p];
        for col in 0..p {
            let col_idxs = &self.col_indices[col];
            for (a_off, &idx_a) in col_idxs.iter().enumerate() {
                let xa = x_flat[idx_a];
                if xa == 0.0 {
                    continue;
                }
                let row_a = col + a_off;
                for (b_off, &idx_b) in col_idxs.iter().enumerate() {
                    let xb = x_flat[idx_b];
                    if xb != 0.0 {
                        let row_b = col + b_off;
                        omega[row_a * p + row_b] += xa * xb;
                    }
                }
            }
        }
        omega
    }

    /// Check whether the stored scatter matrix `S` is exact-bit symmetric (`S[r, c] == S[c, r]`),
    /// allowing contiguous row-slice reads for column updates `S[:, i] * dv`.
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
    /// using an L1-resident per-column heap, `O(len)` cached `(quad_x, quad_v)` updates with
    /// periodic full re-anchoring every 1024 events, and deterministic per-column `Substream`.
    #[allow(clippy::too_many_arguments)]
    fn run_single_column(
        &self,
        col: usize,
        config: &StickyZigZagConfig,
        snap_times: &[f64],
        symm_scatter: bool,
    ) -> CholeskyColResult {
        const REANCHOR_INTERVAL: u64 = 1024;

        let p = self.p;
        let len = p - col;
        let start = self.col_start[col];
        let inv_prior_var = self.inv_prior_var;
        let n_obs = self.n_obs;
        let gamma_len = ((len as f64) + 4.0) * f64::EPSILON;

        let mut rng = Substream::new(
            config.seed,
            PhaseDomain::Production,
            u32::try_from(col).unwrap_or(u32::MAX),
            u64::from(config.chain_id),
        );

        let mut x = vec![0.0_f64; len];
        if let Some(ref init_x) = config.init_x {
            x.copy_from_slice(&init_x[start..start + len]);
        } else {
            let s_jj = self.scatter[col * p + col].max(0.0);
            x[0] = (n_obs / (s_jj + inv_prior_var).max(1e-6)).sqrt();
        }

        let prior_mean = &self.prior_mean[start..start + len];
        let mut s_row_l1 = vec![0.0_f64; len];
        for a in 0..len {
            let row_base = (col + a) * p + col;
            let s_row = &self.scatter[row_base..row_base + len];
            let mut l1 = 0.0_f64;
            for &val in s_row {
                l1 += val.abs();
            }
            s_row_l1[a] = l1;
        }

        // Compute initial quad_x = S_sub * x so init_sign == None can choose downhill signs.
        let mut quad_x = vec![0.0_f64; len];
        let mut quad_v = vec![0.0_f64; len];
        for a in 0..len {
            let row_base = (col + a) * p + col;
            let s_row = &self.scatter[row_base..row_base + len];
            let mut qx = 0.0_f64;
            for b in 0..len {
                qx += s_row[b] * x[b];
            }
            quad_x[a] = qx;
        }

        let mut v = vec![0.0_f64; len];
        let mut frozen_sign = vec![0.0_f64; len];
        let mut inv_unstick_rate = vec![0.0_f64; len];
        let mut has_sticky = vec![false; len];

        for k in 0..len {
            let global_k = start + k;
            let scale = if self.preconditioned {
                self.vel_scales[global_k]
            } else {
                1.0
            };
            let dir = if let Some(ref signs) = config.init_sign {
                if signs[global_k] < 0.0 { -1.0 } else { 1.0 }
            } else {
                let prior_grad = (x[k] - prior_mean[k]) * inv_prior_var;
                let g0 = if k == 0 {
                    if x[0] <= 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        quad_x[0] + prior_grad - n_obs / x[0]
                    }
                } else {
                    quad_x[k] + prior_grad
                };
                if g0 > 0.0 {
                    -1.0
                } else if g0 < 0.0 {
                    1.0
                } else if rng.uniform_f64() < 0.5 {
                    -1.0
                } else {
                    1.0
                }
            };
            let signed_vel = dir * scale;
            frozen_sign[k] = signed_vel;
            let kappa = if k == 0 { 0.0 } else { self.kappa };
            let unstick_rate = scale * kappa;
            if unstick_rate > 0.0 {
                inv_unstick_rate[k] = 1.0 / unstick_rate;
            }
            has_sticky[k] = kappa > 0.0;
            v[k] = signed_vel;
        }

        // Recompute quad_x = S_sub * x, quad_v = S_sub * v, and scalar error bounds.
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

        let mut bound_a = vec![0.0_f64; len];
        let mut bound_b = vec![0.0_f64; len];
        let mut bound_t0 = vec![0.0_f64; len];
        let mut heap = IndexedEventHeap::new(len);

        let schedule_local = |k: usize,
                              t_now: f64,
                              x_cur: &[f64],
                              v_cur: &[f64],
                              qx: &[f64],
                              qv: &[f64],
                              eqx_s: f64,
                              eqv_s: f64,
                              ba: &mut [f64],
                              bb: &mut [f64],
                              bt0: &mut [f64],
                              hp: &mut IndexedEventHeap,
                              r: &mut Substream| {
            let vk = v_cur[k];
            if vk == 0.0 {
                let inv_rate = inv_unstick_rate[k];
                if inv_rate > 0.0 {
                    let e_draw = -r.uniform_f64().ln();
                    let t_ev = t_now + e_draw * inv_rate;
                    if t_ev < config.total_time {
                        hp.upsert(k, t_ev, EventKind::Unstick);
                        return;
                    }
                }
                hp.remove(k);
                return;
            }

            let xk = x_cur[k];
            let abs_vk_l1 = vk.abs() * s_row_l1[k];
            let a_lin = vk * (qx[k] + (xk - prior_mean[k]) * inv_prior_var) + abs_vk_l1 * eqx_s;
            let b_lin = vk * (qv[k] + vk * inv_prior_var) + abs_vk_l1 * eqv_s;

            let (bound, horizon) = if k != 0 {
                (LinearRateBound::new(a_lin, b_lin), f64::INFINITY)
            } else if xk <= 0.0 {
                if vk < 0.0 {
                    (LinearRateBound::new(f64::INFINITY, 0.0), 0.0)
                } else {
                    (LinearRateBound::new(a_lin, b_lin), 0.0)
                }
            } else {
                let inv_xjj = 1.0 / xk;
                if vk > 0.0 {
                    let ratio = vk * inv_xjj;
                    let a_bar = -n_obs * ratio;
                    let b_bar = n_obs * ratio * ratio;
                    (LinearRateBound::new(a_lin + a_bar, b_lin + b_bar), xk / vk)
                } else {
                    let w = -vk;
                    let ratio = w * inv_xjj;
                    let a_bar = n_obs * ratio;
                    let b_bar = 2.0 * n_obs * ratio * ratio;
                    (
                        LinearRateBound::new(a_lin + a_bar, b_lin + b_bar),
                        0.5 * xk / w,
                    )
                }
            };

            ba[k] = bound.a;
            bb[k] = bound.b;
            bt0[k] = t_now;

            let e_draw = -r.uniform_f64().ln();
            let dt_refl = bound.sample_time(e_draw);
            let dt_hit = if xk * vk < 0.0 && has_sticky[k] {
                -xk / vk
            } else {
                f64::INFINITY
            };

            let (mut dt_next, mut kind) = if dt_refl <= horizon {
                (dt_refl, EventKind::Reflection)
            } else {
                (horizon, EventKind::Refresh)
            };
            if dt_hit <= dt_next {
                dt_next = dt_hit;
                kind = EventKind::HitZero;
            }
            if dt_next.is_finite() {
                let t_ev = t_now + dt_next;
                if t_ev < config.total_time {
                    hp.upsert(k, t_ev, kind);
                    return;
                }
            }
            hp.remove(k);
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
                &mut bound_a,
                &mut bound_b,
                &mut bound_t0,
                &mut heap,
                &mut rng,
            );
        }

        let mut active_time = vec![0.0_f64; len];
        let mut mean_int = vec![0.0_f64; len];
        let mut sq_int = vec![0.0_f64; len];
        let mut col_snapshots: Vec<Vec<f64>> = Vec::with_capacity(snap_times.len());
        let mut next_snap_idx = 0_usize;

        let mut t_col = 0.0_f64;
        let mut n_events = 0_u64;
        let mut n_reflections = 0_u64;
        let mut n_stick_events = 0_u64;
        let mut n_thin_rejects = 0_u64;
        let mut n_bound_violations = 0_u64;
        let mut hit_max_events = false;

        while let Some(ev) = heap.pop() {
            if ev.time >= config.total_time {
                break;
            }
            if n_events >= config.max_events {
                hit_max_events = true;
                break;
            }

            let t_now = ev.time;
            let i = ev.coord as usize;

            while next_snap_idx < snap_times.len() && snap_times[next_snap_idx] <= t_now {
                let dt_s = snap_times[next_snap_idx] - t_col;
                let mut snap = Vec::with_capacity(len);
                for k in 0..len {
                    snap.push(x[k] + v[k] * dt_s);
                }
                col_snapshots.push(snap);
                next_snap_idx += 1;
            }

            // Column-synchronized O(len) advance for x, stats, and cached quad_x = S * x.
            let dt = t_now - t_col;
            if dt > 0.0 {
                let t0 = t_col.max(config.burnin_time);
                let t1 = t_now.min(config.total_time);
                let obs_dt = t1 - t0;
                let max_abs_x_old = max_abs_x;
                let mut new_max_x = 0.0_f64;
                if obs_dt > 0.0 {
                    let s_off = t0 - t_col;
                    let s_end = t1 - t_col;
                    let obs_dt_third = obs_dt / 3.0;
                    for a in 0..len {
                        let va = v[a];
                        if va != 0.0 {
                            let xa_old = x[a];
                            let x0 = xa_old + va * s_off;
                            let x1 = xa_old + va * s_end;
                            active_time[a] += obs_dt;
                            mean_int[a] += f64::midpoint(x0, x1) * obs_dt;
                            sq_int[a] += (x0 * x0 + x0 * x1 + x1 * x1) * obs_dt_third;
                            let xa_new = xa_old + va * dt;
                            x[a] = xa_new;
                            new_max_x = new_max_x.max(xa_new.abs());
                        }
                    }
                } else {
                    for a in 0..len {
                        let va = v[a];
                        if va != 0.0 {
                            let xa_new = x[a] + va * dt;
                            x[a] = xa_new;
                            new_max_x = new_max_x.max(xa_new.abs());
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
                t_col = t_now;
            }

            n_events += 1;
            let mut velocity_changed = false;
            let mut dv = 0.0_f64;
            let mut dx = 0.0_f64;

            match ev.kind {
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

                    let prior_grad = (x[i] - prior_mean[i]) * inv_prior_var;
                    let grad_i = if i == 0 {
                        if x[0] <= 0.0 {
                            f64::NEG_INFINITY
                        } else {
                            exact_qx + prior_grad - n_obs / x[0]
                        }
                    } else {
                        exact_qx + prior_grad
                    };
                    let lambda_actual = (v[i] * grad_i).max(0.0);
                    let elapsed = (t_now - bound_t0[i]).max(0.0);
                    let lambda_bar = (bound_a[i] + bound_b[i] * elapsed).max(0.0);

                    if lambda_actual > lambda_bar * (1.0 + 1e-8) + 1e-10 {
                        n_bound_violations += 1;
                    }

                    let u = rng.uniform_f64();
                    if lambda_bar > 0.0 && u * lambda_bar <= lambda_actual {
                        let v_old = v[i];
                        v[i] = -v_old;
                        dv = -2.0 * v_old;
                        n_reflections += 1;
                        velocity_changed = true;
                    } else {
                        n_thin_rejects += 1;
                    }
                }
                EventKind::HitZero => {
                    dx = -x[i];
                    dv = -v[i];
                    x[i] = 0.0;
                    frozen_sign[i] = v[i];
                    v[i] = 0.0;
                    n_stick_events += 1;
                    velocity_changed = true;
                }
                EventKind::Unstick => {
                    dx = -x[i];
                    dv = frozen_sign[i];
                    x[i] = 0.0;
                    v[i] = frozen_sign[i];
                    velocity_changed = true;
                }
                EventKind::Refresh => {}
            }

            if n_events.is_multiple_of(REANCHOR_INTERVAL) {
                let (mx, mv, ex, ev_s) = reanchor_quad(&x, &v, &mut quad_x, &mut quad_v);
                max_abs_x = mx;
                max_abs_v = mv;
                err_qx_scale = ex;
                err_qv_scale = ev_s;
            } else if velocity_changed {
                // O(len) pure FMA update of quad_v (and quad_x if snapped to zero).
                if symm_scatter {
                    let s_row_i = &self.scatter[(col + i) * p + col..(col + i) * p + col + len];
                    if dx == 0.0 {
                        for a in 0..len {
                            quad_v[a] += s_row_i[a] * dv;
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
                        quad_v[a] += s_ai * dv;
                        if dx != 0.0 {
                            quad_x[a] += s_ai * dx;
                        }
                    }
                }
                max_abs_v = max_abs_v.max(v[i].abs());
                err_qv_scale += 6.0 * f64::EPSILON * (max_abs_v + err_qv_scale + dv.abs());
                if dx != 0.0 {
                    err_qx_scale += 6.0 * f64::EPSILON * (max_abs_x + err_qx_scale + dx.abs());
                }
            }

            // Always reschedule coordinate i.
            schedule_local(
                i,
                t_now,
                &x,
                &v,
                &quad_x,
                &quad_v,
                err_qx_scale,
                err_qv_scale,
                &mut bound_a,
                &mut bound_b,
                &mut bound_t0,
                &mut heap,
                &mut rng,
            );

            // If velocity changed, reschedule only active (non-stuck) neighbors in this column.
            if velocity_changed {
                for j in 0..len {
                    if j == i || v[j] == 0.0 || heap.is_pending_hit_zero_at(j, t_now) {
                        continue;
                    }
                    schedule_local(
                        j,
                        t_now,
                        &x,
                        &v,
                        &quad_x,
                        &quad_v,
                        err_qx_scale,
                        err_qv_scale,
                        &mut bound_a,
                        &mut bound_b,
                        &mut bound_t0,
                        &mut heap,
                        &mut rng,
                    );
                }
            }
        }

        let final_time = if hit_max_events {
            t_col
        } else {
            config.total_time
        };

        while next_snap_idx < snap_times.len() && snap_times[next_snap_idx] <= final_time {
            let dt_s = snap_times[next_snap_idx] - t_col;
            let mut snap = Vec::with_capacity(len);
            for k in 0..len {
                snap.push(x[k] + v[k] * dt_s);
            }
            col_snapshots.push(snap);
            next_snap_idx += 1;
        }

        // Flush column stats to final_time.
        let dt_rem = final_time - t_col;
        if dt_rem > 0.0 {
            let t0 = t_col.max(config.burnin_time);
            let t1 = final_time.min(config.total_time);
            let obs_dt = t1 - t0;
            if obs_dt > 0.0 {
                let s_off = t0 - t_col;
                let s_end = t1 - t_col;
                let obs_dt_third = obs_dt / 3.0;
                for a in 0..len {
                    let va = v[a];
                    if va != 0.0 {
                        let xa_old = x[a];
                        let x0 = xa_old + va * s_off;
                        let x1 = xa_old + va * s_end;
                        active_time[a] += obs_dt;
                        mean_int[a] += f64::midpoint(x0, x1) * obs_dt;
                        sq_int[a] += (x0 * x0 + x0 * x1 + x1 * x1) * obs_dt_third;
                        x[a] = xa_old + va * dt_rem;
                    }
                }
            } else {
                for a in 0..len {
                    if v[a] != 0.0 {
                        x[a] += v[a] * dt_rem;
                    }
                }
            }
        }

        let obs_time = (final_time - config.burnin_time).max(0.0);
        let mut inclusion_probs = Vec::with_capacity(len);
        let mut posterior_mean = Vec::with_capacity(len);
        let mut posterior_sd = Vec::with_capacity(len);

        if obs_time > 0.0 {
            for k in 0..len {
                let p_inc = (active_time[k] / obs_time).clamp(0.0, 1.0);
                let mean = mean_int[k] / obs_time;
                let second_moment = sq_int[k] / obs_time;
                let var = (second_moment - mean * mean).max(0.0);
                inclusion_probs.push(p_inc);
                posterior_mean.push(mean);
                posterior_sd.push(var.sqrt());
            }
        } else {
            for k in 0..len {
                inclusion_probs.push(if v[k] == 0.0 { 0.0 } else { 1.0 });
                posterior_mean.push(x[k]);
                posterior_sd.push(0.0);
            }
        }

        CholeskyColResult {
            inclusion_probs,
            posterior_mean,
            posterior_sd,
            col_snapshots,
            n_events,
            n_reflections,
            n_stick_events,
            n_thin_rejects,
            n_bound_violations,
            final_time,
        }
    }

    /// Execute the column-factored Sticky Zig-Zag sampler across all `p` decoupled columns.
    ///
    /// Uses deterministic per-column `Substream(seed, Production, col, chain_id)`, so `parallel = true`
    /// and `parallel = false` produce **bit-identical** outputs (`0.0e0` difference).
    ///
    /// # Panics
    ///
    /// Panics if `config.total_time <= 0.0`, `config.burnin_time < 0.0`,
    /// `config.burnin_time > config.total_time`, or if `init_x` / `init_sign` lengths
    /// do not match `self.dim()`.
    #[must_use]
    pub fn run_column_factored(
        &self,
        config: &StickyZigZagConfig,
        parallel: bool,
    ) -> StickyZigZagResult {
        let d = self.coords.len();
        assert!(
            config.total_time.is_finite() && config.total_time > 0.0,
            "total_time must be finite and positive"
        );
        assert!(
            config.burnin_time.is_finite()
                && config.burnin_time >= 0.0
                && config.burnin_time <= config.total_time,
            "burnin_time must lie in [0, total_time]"
        );
        if let Some(ref init_x) = config.init_x {
            assert_eq!(init_x.len(), d, "init_x length must equal oracle.dim()");
        }
        if let Some(ref signs) = config.init_sign {
            assert_eq!(signs.len(), d, "init_sign length must equal oracle.dim()");
        }

        let snap_times: Vec<f64> =
            if config.n_snapshots > 0 && config.total_time > config.burnin_time {
                let span = config.total_time - config.burnin_time;
                let m = config.n_snapshots;
                (1..=m)
                    .map(|idx| config.burnin_time + span * (idx as f64) / (m as f64))
                    .collect()
            } else {
                Vec::new()
            };

        let symm_scatter = self.scatter_is_symmetric();

        #[cfg(feature = "parallel")]
        let col_results: Vec<CholeskyColResult> = if parallel && self.p >= 2 {
            (0..self.p)
                .into_par_iter()
                .map(|col| self.run_single_column(col, config, &snap_times, symm_scatter))
                .collect()
        } else {
            (0..self.p)
                .map(|col| self.run_single_column(col, config, &snap_times, symm_scatter))
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let col_results: Vec<CholeskyColResult> = {
            let _ = parallel;
            (0..self.p)
                .map(|col| self.run_single_column(col, config, &snap_times, symm_scatter))
                .collect()
        };

        let mut inclusion_probs = Vec::with_capacity(d);
        let mut posterior_mean = Vec::with_capacity(d);
        let mut posterior_sd = Vec::with_capacity(d);
        let mut n_events = 0_u64;
        let mut n_reflections = 0_u64;
        let mut n_stick_events = 0_u64;
        let mut n_thin_rejects = 0_u64;
        let mut n_bound_violations = 0_u64;
        let mut final_time = config.total_time;
        let min_snaps = col_results
            .iter()
            .map(|r| r.col_snapshots.len())
            .min()
            .unwrap_or(0);
        let mut snapshots = vec![Vec::with_capacity(d); min_snaps];

        for cr in col_results {
            inclusion_probs.extend_from_slice(&cr.inclusion_probs);
            posterior_mean.extend_from_slice(&cr.posterior_mean);
            posterior_sd.extend_from_slice(&cr.posterior_sd);
            for s in 0..min_snaps {
                snapshots[s].extend_from_slice(&cr.col_snapshots[s]);
            }
            n_events += cr.n_events;
            n_reflections += cr.n_reflections;
            n_stick_events += cr.n_stick_events;
            n_thin_rejects += cr.n_thin_rejects;
            n_bound_violations += cr.n_bound_violations;
            final_time = final_time.min(cr.final_time);
        }

        StickyZigZagResult {
            inclusion_probs,
            posterior_mean,
            posterior_sd,
            snapshots,
            n_events,
            n_reflections,
            n_stick_events,
            n_thin_rejects,
            n_bound_violations,
            final_time,
        }
    }
}

struct CholeskyColResult {
    inclusion_probs: Vec<f64>,
    posterior_mean: Vec<f64>,
    posterior_sd: Vec<f64>,
    col_snapshots: Vec<Vec<f64>>,
    n_events: u64,
    n_reflections: u64,
    n_stick_events: u64,
    n_thin_rejects: u64,
    n_bound_violations: u64,
    final_time: f64,
}

impl LocalFactorOracle for SparsePrecisionCholeskyOracle {
    #[inline]
    fn dim(&self) -> usize {
        self.coords.len()
    }

    #[inline]
    fn neighbors(&self, coord: usize) -> &[usize] {
        let (_, col) = self.coords[coord];
        &self.col_indices[col]
    }

    #[inline]
    fn neighbors_are_clique(&self) -> bool {
        true
    }

    #[inline]
    fn partial_deriv(&self, coord: usize, x: &[f64]) -> f64 {
        let (row, col) = self.coords[coord];
        let len = self.p - col;
        let start = self.col_start[col];
        let s_base = row * self.p + col;
        let s_slice = &self.scatter[s_base..s_base + len];
        let x_slice = &x[start..start + len];
        let chunks = len / 4;
        let mut q0 = 0.0_f64;
        let mut q1 = 0.0_f64;
        let mut q2 = 0.0_f64;
        let mut q3 = 0.0_f64;
        for c in 0..chunks {
            let k = c * 4;
            q0 += s_slice[k] * x_slice[k];
            q1 += s_slice[k + 1] * x_slice[k + 1];
            q2 += s_slice[k + 2] * x_slice[k + 2];
            q3 += s_slice[k + 3] * x_slice[k + 3];
        }
        let mut quad_grad = (q0 + q1) + (q2 + q3);
        for k in (chunks * 4)..len {
            quad_grad += s_slice[k] * x_slice[k];
        }
        let prior_grad = (x[coord] - self.prior_mean[coord]) * self.inv_prior_var;
        if row == col {
            let x_jj = x[coord];
            if x_jj <= 0.0 {
                return f64::NEG_INFINITY;
            }
            quad_grad + prior_grad - self.n_obs / x_jj
        } else {
            quad_grad + prior_grad
        }
    }

    #[inline]
    fn event_bound(&self, coord: usize, x: &[f64], v: &[f64]) -> LinearRateBound {
        let state = LazyCoordState {
            x,
            v,
            last_t: x,
            t_now: 0.0,
            scaled_ref_dist_sq: None,
        };
        self.event_bound_and_horizon_lazy(coord, &state).0
    }

    #[inline]
    fn bound_horizon(&self, coord: usize, x: &[f64], v: &[f64]) -> f64 {
        let (row, col) = self.coords[coord];
        if row != col {
            return f64::INFINITY;
        }
        let vc = v[coord];
        if vc == 0.0 {
            return f64::INFINITY;
        }
        let x_jj = x[coord];
        if x_jj <= 0.0 {
            return 0.0;
        }
        if vc > 0.0 {
            x_jj / vc
        } else {
            0.5 * x_jj / (-vc)
        }
    }

    #[inline]
    fn event_bound_and_horizon_lazy(
        &self,
        coord: usize,
        state: &LazyCoordState<'_>,
    ) -> (LinearRateBound, f64) {
        let x = state.x;
        let v = state.v;
        let (row, col) = self.coords[coord];
        let vc = v[coord];
        let len = self.p - col;
        let start = self.col_start[col];
        let s_base = row * self.p + col;
        let s_slice = &self.scatter[s_base..s_base + len];
        let x_slice = &x[start..start + len];
        let v_slice = &v[start..start + len];

        let chunks = len / 4;
        let mut qx0 = 0.0_f64;
        let mut qx1 = 0.0_f64;
        let mut qx2 = 0.0_f64;
        let mut qx3 = 0.0_f64;
        let mut qv0 = 0.0_f64;
        let mut qv1 = 0.0_f64;
        let mut qv2 = 0.0_f64;
        let mut qv3 = 0.0_f64;
        for c in 0..chunks {
            let k = c * 4;
            let s0 = s_slice[k];
            let s1 = s_slice[k + 1];
            let s2 = s_slice[k + 2];
            let s3 = s_slice[k + 3];
            qx0 += s0 * x_slice[k];
            qx1 += s1 * x_slice[k + 1];
            qx2 += s2 * x_slice[k + 2];
            qx3 += s3 * x_slice[k + 3];
            qv0 += s0 * v_slice[k];
            qv1 += s1 * v_slice[k + 1];
            qv2 += s2 * v_slice[k + 2];
            qv3 += s3 * v_slice[k + 3];
        }
        let mut quad_x = (qx0 + qx1) + (qx2 + qx3);
        let mut quad_v = (qv0 + qv1) + (qv2 + qv3);
        for k in (chunks * 4)..len {
            let s_ik = s_slice[k];
            quad_x += s_ik * x_slice[k];
            quad_v += s_ik * v_slice[k];
        }

        let a_lin = vc * (quad_x + (x[coord] - self.prior_mean[coord]) * self.inv_prior_var);
        let b_lin = vc * (quad_v + vc * self.inv_prior_var);

        if row != col {
            return (LinearRateBound::new(a_lin, b_lin), f64::INFINITY);
        }

        let x_jj = x[coord];
        if x_jj <= 0.0 {
            return if vc < 0.0 {
                (LinearRateBound::new(f64::INFINITY, 0.0), 0.0)
            } else {
                (LinearRateBound::new(a_lin, b_lin), 0.0)
            };
        }
        let inv_xjj = 1.0 / x_jj;
        if vc > 0.0 {
            let ratio = vc * inv_xjj;
            let a_bar = -self.n_obs * ratio;
            let b_bar = self.n_obs * ratio * ratio;
            (
                LinearRateBound::new(a_lin + a_bar, b_lin + b_bar),
                x_jj / vc,
            )
        } else if vc < 0.0 {
            let w = -vc;
            let ratio = w * inv_xjj;
            let a_bar = self.n_obs * ratio;
            let b_bar = 2.0 * self.n_obs * ratio * ratio;
            (
                LinearRateBound::new(a_lin + a_bar, b_lin + b_bar),
                0.5 * x_jj / w,
            )
        } else {
            (LinearRateBound::new(a_lin, b_lin), f64::INFINITY)
        }
    }

    #[inline]
    fn sticky_rate(&self, coord: usize) -> f64 {
        let (row, col) = self.coords[coord];
        if row == col { 0.0 } else { self.kappa }
    }

    #[inline]
    fn velocity_scale(&self, coord: usize) -> f64 {
        if self.preconditioned {
            self.vel_scales[coord]
        } else {
            1.0
        }
    }

    fn default_init(&self) -> Option<Vec<f64>> {
        Some(self.feasible_init())
    }

    fn run_specialized_sticky_zigzag(
        &self,
        config: &StickyZigZagConfig,
    ) -> Option<StickyZigZagResult> {
        // Preserve exact global max_events truncation semantics for tiny budgets on multi-column runs.
        if self.p > 1 && config.max_events < (self.p as u64).saturating_mul(64) {
            return None;
        }
        #[cfg(feature = "parallel")]
        let use_par = self.p >= 4;
        #[cfg(not(feature = "parallel"))]
        let use_par = false;
        Some(self.run_column_factored(config, use_par))
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// 1D conjugate Gaussian spike-and-slab oracle with configurable velocity scale `s`.
    struct Conjugate1DOracle {
        y: f64,
        inv_noise_var: f64,
        inv_prior_var: f64,
        kappa: f64,
        vel_scale: f64,
    }

    impl LocalFactorOracle for Conjugate1DOracle {
        fn dim(&self) -> usize {
            1
        }

        fn neighbors(&self, _coord: usize) -> &[usize] {
            &[]
        }

        fn partial_deriv(&self, _coord: usize, x: &[f64]) -> f64 {
            (self.inv_prior_var + self.inv_noise_var) * x[0] - self.inv_noise_var * self.y
        }

        fn event_bound(&self, _coord: usize, x: &[f64], v: &[f64]) -> LinearRateBound {
            let prec = self.inv_prior_var + self.inv_noise_var;
            let g0 = prec * x[0] - self.inv_noise_var * self.y;
            LinearRateBound::new(v[0] * g0, v[0] * v[0] * prec)
        }

        fn sticky_rate(&self, _coord: usize) -> f64 {
            self.kappa
        }

        fn velocity_scale(&self, _coord: usize) -> f64 {
            self.vel_scale
        }
    }

    #[test]
    fn test_1d_conjugate_spike_and_slab_exact_with_preconditioning() {
        let w = 0.4_f64;
        let sigma0 = 2.0_f64;
        let sigma = 1.0_f64;
        let y = 1.5_f64;

        // Exact Dirac-vs-Lebesgue sticky rate kappa = (w / (1 - w)) / (sqrt(2*pi) * sigma0).
        let kappa = (w / (1.0 - w)) / ((core::f64::consts::TAU).sqrt() * sigma0);

        // Analytic posterior quantities.
        let post_var = 1.0 / (1.0 / (sigma0 * sigma0) + 1.0 / (sigma * sigma));
        let post_sd_slab = post_var.sqrt();
        let mu_slab = post_var * y / (sigma * sigma);
        let log_bf = (post_sd_slab / sigma0).ln() + 0.5 * (mu_slab * mu_slab) / post_var;
        let post_odds = (w / (1.0 - w)) * log_bf.exp();
        let p_true = post_odds / (1.0 + post_odds);
        let mean_true = p_true * mu_slab;
        let second_moment_true = p_true * (mu_slab * mu_slab + post_var);
        let sd_true = (second_moment_true - mean_true * mean_true).sqrt();

        for (idx, &vel_scale) in [0.25_f64, 1.0_f64, 4.0_f64].iter().enumerate() {
            let oracle = Conjugate1DOracle {
                y,
                inv_noise_var: 1.0 / (sigma * sigma),
                inv_prior_var: 1.0 / (sigma0 * sigma0),
                kappa,
                vel_scale,
            };

            // Scale clock horizon inversely with velocity scale so each run covers the same path length.
            let total_time = 100_000.0 / vel_scale;
            let burnin_time = 2_000.0 / vel_scale;

            let cfg = StickyZigZagConfig {
                total_time,
                burnin_time,
                max_events: 5_000_000,
                seed: 1001 + idx as u64,
                chain_id: idx as u32,
                n_snapshots: 0,
                init_x: Some(vec![0.0]),
                init_sign: None,
            };

            let res = run_sticky_zigzag(&oracle, &cfg);
            let p_hat = res.inclusion_probs[0];
            let mean_hat = res.posterior_mean[0];
            let slab_mean_hat = mean_hat / p_hat;
            let sd_hat = res.posterior_sd[0];

            assert_eq!(res.n_bound_violations, 0, "vel_scale={vel_scale}");
            assert_eq!(
                res.n_thin_rejects, 0,
                "exact linear bound should have zero rejects"
            );
            assert!(
                (p_hat - p_true).abs() < 0.015,
                "vel_scale={vel_scale}: p_hat={p_hat:.4} vs p_true={p_true:.4}"
            );
            assert!(
                (mean_hat - mean_true).abs() < 0.015,
                "vel_scale={vel_scale}: mean_hat={mean_hat:.4} vs mean_true={mean_true:.4}"
            );
            assert!(
                (slab_mean_hat - mu_slab).abs() < 0.015,
                "vel_scale={vel_scale}: slab_mean_hat={slab_mean_hat:.4} vs mu_slab={mu_slab:.4}"
            );
            assert!(
                (sd_hat - sd_true).abs() < 0.02,
                "vel_scale={vel_scale}: sd_hat={sd_hat:.4} vs sd_true={sd_true:.4}"
            );
        }
    }

    #[test]
    fn test_sparse_mrf_image_denoising_16x16() {
        let n = 16_usize;
        let d = n * n;
        let noise_sd = 0.7_f64;

        let mut truth = vec![0.0_f64; d];
        for r in 5..11 {
            for c in 5..11 {
                truth[r * n + c] = 4.0;
            }
        }

        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 0, 0);
        let obs: Vec<f64> = truth
            .iter()
            .map(|&t| t + noise_sd * rng.normal_f64())
            .collect();

        let oracle = SparseGaussianMrfOracle::new_square(n, obs, noise_sd, 0.5, 0.05, 0.02);
        let cfg = StickyZigZagConfig {
            total_time: 180.0,
            burnin_time: 30.0,
            max_events: 5_000_000,
            seed: 4242,
            chain_id: 0,
            n_snapshots: 5,
            init_x: None,
            init_sign: None,
        };

        let res = run_sticky_zigzag(&oracle, &cfg);
        assert_eq!(res.n_bound_violations, 0);
        assert_eq!(res.n_thin_rejects, 0);
        assert_eq!(res.snapshots.len(), 5);
        assert!(res.n_stick_events > 0);

        let mut tp = 0_usize;
        let mut fp = 0_usize;
        let mut fn_cnt = 0_usize;
        let mut bg_abs_sum = 0.0_f64;
        let mut bg_cnt = 0_usize;
        let mut sig_sum = 0.0_f64;
        let mut sig_cnt = 0_usize;

        for k in 0..d {
            let is_sig = truth[k] != 0.0;
            let pred_sig = res.inclusion_probs[k] > 0.5;
            match (is_sig, pred_sig) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (true, false) => fn_cnt += 1,
                (false, false) => {}
            }
            if is_sig {
                sig_sum += res.posterior_mean[k];
                sig_cnt += 1;
            } else {
                bg_abs_sum += res.posterior_mean[k].abs();
                bg_cnt += 1;
            }
        }

        let f1 = (2 * tp) as f64 / (2 * tp + fp + fn_cnt) as f64;
        let bg_mae = bg_abs_sum / bg_cnt as f64;
        let sig_mean = sig_sum / sig_cnt as f64;

        assert!(
            f1 > 0.90,
            "16x16 MRF F1={f1:.4} (tp={tp}, fp={fp}, fn={fn_cnt}) should exceed 0.90"
        );
        assert!(
            bg_mae < 0.15,
            "background mean abs error {bg_mae:.4} should be shrunk near zero"
        );
        assert!(
            sig_mean > 3.0 && sig_mean < 4.5,
            "signal mean {sig_mean:.4} should recover ~4.0"
        );
    }

    #[test]
    fn test_sparse_logistic_sec43_small() {
        // Hybrid design matching Bierkens Sec. 4.3 structure:
        // - columns 0..8: continuous covariates present in all N=800 rows (exercises subsampling path > 64)
        // - columns 8..24: sparse one-hot dummy indicators (50 rows each, exercises exact sparse path <= 64)
        let d = 24_usize;
        let n_obs = 800_usize;
        let n_cont = 8_usize;
        let n_cat = d - n_cont;

        let mut beta_true = vec![0.0_f64; d];
        beta_true[0] = 1.8;
        beta_true[1] = -1.8;
        beta_true[8] = 2.4; // sparse categorical signal

        let mut rng = Substream::new(7777, PhaseDomain::Pilot, 0, 0);
        let mut rows = Vec::with_capacity(n_obs);
        let mut labels = Vec::with_capacity(n_obs);

        for i in 0..n_obs {
            let mut row = Vec::with_capacity(n_cont + 1);
            let mut eta = 0.0;
            for c in 0..n_cont {
                let x_ic = rng.normal_f64();
                row.push((c, x_ic));
                eta += x_ic * beta_true[c];
            }
            let cat = i % n_cat;
            let cat_col = n_cont + cat;
            row.push((cat_col, 1.0));
            eta += beta_true[cat_col];

            let p = sigmoid(eta);
            let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
            rows.push(row);
            labels.push(y);
        }

        let oracle = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.03);
        assert!(
            oracle.col_nnz(0) > 64,
            "continuous columns must use subsampling"
        );
        assert!(
            oracle.col_nnz(8) <= 64,
            "categorical columns must use exact sparse path"
        );

        let cfg = StickyZigZagConfig {
            total_time: 160.0,
            burnin_time: 40.0,
            max_events: 5_000_000,
            seed: 9001,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None,
            init_sign: None,
        };

        let res = run_sticky_zigzag(&oracle, &cfg);
        assert_eq!(
            res.n_bound_violations, 0,
            "logistic thinning bound must never be violated"
        );

        // Strong signals must be included with correct sign.
        assert!(
            res.inclusion_probs[0] > 0.90 && res.posterior_mean[0] > 1.0,
            "col 0: p={:.3}, mean={:.3}",
            res.inclusion_probs[0],
            res.posterior_mean[0]
        );
        assert!(
            res.inclusion_probs[1] > 0.90 && res.posterior_mean[1] < -1.0,
            "col 1: p={:.3}, mean={:.3}",
            res.inclusion_probs[1],
            res.posterior_mean[1]
        );
        assert!(
            res.inclusion_probs[8] > 0.80 && res.posterior_mean[8] > 1.0,
            "col 8 (sparse dummy signal): p={:.3}, mean={:.3}",
            res.inclusion_probs[8],
            res.posterior_mean[8]
        );

        // Null coordinates should be sparse on average.
        let mut null_inc_sum = 0.0;
        let mut null_cnt = 0_usize;
        for j in 0..d {
            if beta_true[j] == 0.0 {
                null_inc_sum += res.inclusion_probs[j];
                null_cnt += 1;
            }
        }
        let avg_null_inc = null_inc_sum / null_cnt as f64;
        assert!(
            avg_null_inc < 0.20,
            "average null inclusion prob {avg_null_inc:.4} should stay low"
        );
    }

    #[test]
    fn test_sparse_precision_cholesky_p10() {
        let p = 10_usize;
        let d = p * (p + 1) / 2;
        let n_obs = 800_usize;

        // Ground-truth sparse lower-triangular Cholesky factor X:
        // diagonal = 2.0, first sub-diagonal = -0.8, all other entries = 0.0.
        let mut x_true = vec![0.0_f64; d];
        for j in 0..p {
            x_true[SparsePrecisionCholeskyOracle::lower_tri_index(p, j, j)] = 2.0;
            if j + 1 < p {
                x_true[SparsePrecisionCholeskyOracle::lower_tri_index(p, j + 1, j)] = -0.8;
            }
        }

        // Sample Y_n ~ N(0, (X X^T)^{-1}) by solving upper-triangular X^T Y = Z, Z ~ N(0, I).
        let mut rng = Substream::new(31415, PhaseDomain::Pilot, 0, 0);
        let mut observations = Vec::with_capacity(n_obs);
        for _ in 0..n_obs {
            let mut z = vec![0.0; p];
            rng.fill_normal_f64(&mut z);
            let mut y = vec![0.0; p];
            for r in (0..p).rev() {
                let mut rhs = z[r];
                for c in (r + 1)..p {
                    let x_cr = x_true[SparsePrecisionCholeskyOracle::lower_tri_index(p, c, r)];
                    rhs -= x_cr * y[c];
                }
                let x_rr = x_true[SparsePrecisionCholeskyOracle::lower_tri_index(p, r, r)];
                y[r] = rhs / x_rr;
            }
            observations.push(y);
        }

        let oracle = SparsePrecisionCholeskyOracle::from_observations(p, &observations, 2.0, 0.01);
        let cfg = StickyZigZagConfig {
            total_time: 160.0,
            burnin_time: 40.0,
            max_events: 5_000_000,
            seed: 5555,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None, // Uses oracle.default_init() with strictly positive diagonal.
            init_sign: None,
        };

        let res = run_sticky_zigzag(&oracle, &cfg);
        assert_eq!(
            res.n_bound_violations, 0,
            "Cholesky barrier bound must never be violated"
        );

        // Diagonal entries must never stick and must accurately estimate ~2.0.
        for j in 0..p {
            let idx = SparsePrecisionCholeskyOracle::lower_tri_index(p, j, j);
            assert!(
                (res.inclusion_probs[idx] - 1.0).abs() < 1e-12,
                "diagonal ({j},{j}) must stay active"
            );
            assert!(
                (res.posterior_mean[idx] - 2.0).abs() < 0.3,
                "diagonal ({j},{j}) mean={:.3} vs 2.0",
                res.posterior_mean[idx]
            );
        }

        // Off-diagonal support recovery.
        let mut tp = 0_usize;
        let mut fp = 0_usize;
        let mut fn_cnt = 0_usize;
        for col in 0..p {
            for row in (col + 1)..p {
                let idx = SparsePrecisionCholeskyOracle::lower_tri_index(p, row, col);
                let is_true = row == col + 1;
                let pred = res.inclusion_probs[idx] > 0.5;
                match (is_true, pred) {
                    (true, true) => tp += 1,
                    (false, true) => fp += 1,
                    (true, false) => fn_cnt += 1,
                    (false, false) => {}
                }
            }
        }
        let f1 = (2 * tp) as f64 / (2 * tp + fp + fn_cnt) as f64;
        assert!(
            f1 > 0.90,
            "Cholesky p=10 off-diagonal support F1={f1:.4} (tp={tp}, fp={fp}, fn={fn_cnt}) should exceed 0.90"
        );

        // Sanity-check precision reconstruction symmetry and positive diagonal.
        let omega = oracle.reconstruct_precision(&res.posterior_mean);
        for r in 0..p {
            assert!(omega[r * p + r] > 0.0);
            for c in 0..p {
                assert!((omega[r * p + c] - omega[c * p + r]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_linear_rate_bound_exact_inversion() {
        // Verify \int_0^tau max(0, a + b * s) ds == E across all (a, b) branches.
        let integral = |a: f64, b: f64, tau: f64| -> f64 {
            if b.abs() <= 1e-15 {
                return a.max(0.0) * tau;
            }
            if b > 0.0 {
                if a >= 0.0 {
                    a * tau + 0.5 * b * tau * tau
                } else {
                    let t0 = -a / b;
                    if tau <= t0 {
                        0.0
                    } else {
                        0.5 * b * (tau - t0) * (tau - t0)
                    }
                }
            } else if a <= 0.0 {
                0.0
            } else {
                let t_end = tau.min(-a / b);
                a * t_end + 0.5 * b * t_end * t_end
            }
        };

        for &(a, b, e) in &[
            (2.5, 0.0, 1.3),
            (1.5, 3.0, 2.1),
            (-2.0, 4.0, 0.7),
            (3.0, -1.0, 2.0), // max integral = 4.5 > 2.0 -> finite
        ] {
            let bound = LinearRateBound::new(a, b);
            let tau = bound.sample_time(e);
            assert!(tau.is_finite() && tau > 0.0);
            let got = integral(a, b, tau);
            assert!(
                (got - e).abs() < 1e-11,
                "a={a}, b={b}, e={e}: tau={tau}, integral={got}"
            );
        }

        // Unreachable branches must return +inf.
        assert!(
            LinearRateBound::new(-1.0, 0.0)
                .sample_time(0.5)
                .is_infinite()
        );
        assert!(
            LinearRateBound::new(-1.0, -2.0)
                .sample_time(0.5)
                .is_infinite()
        );
        assert!(
            LinearRateBound::new(2.0, -1.0)
                .sample_time(2.5)
                .is_infinite()
        ); // max integral = 2.0 < 2.5
    }

    #[test]
    fn test_sparse_logistic_fit_map_reference_reduces_thin_rejects() {
        // Large-N sparse logistic regression where every column exercises control-variate
        // subsampling (N = 2400 > subsample_threshold = 64, d = 12, 3 true signals + 9 nulls).
        let d = 12_usize;
        let n_obs = 2400_usize;

        let mut beta_true = vec![0.0_f64; d];
        beta_true[0] = 1.6;
        beta_true[1] = -1.5;
        beta_true[2] = 1.2;

        let mut rng = Substream::new(7777, PhaseDomain::Pilot, 0, 0);
        let mut rows = Vec::with_capacity(n_obs);
        let mut labels = Vec::with_capacity(n_obs);

        for _ in 0..n_obs {
            let mut row = Vec::with_capacity(d);
            let mut eta = 0.0;
            for c in 0..d {
                let x_ic = rng.normal_f64();
                row.push((c, x_ic));
                eta += x_ic * beta_true[c];
            }
            let p = sigmoid(eta);
            let y = if rng.uniform_f64() < p { 1.0 } else { 0.0 };
            rows.push(row);
            labels.push(y);
        }

        let oracle_zero = SparseLogisticSubsampleOracle::new(d, &rows, &labels, 2.0, 0.02);
        let mut oracle_map = oracle_zero.clone();
        oracle_map.fit_map_reference(20);

        // MAP reference must closely track true active signals and zero out sparse nulls.
        let xref = oracle_map.reference_point();
        assert!(
            (xref[0] - beta_true[0]).abs() < 0.35,
            "x_ref[0]={} vs {}",
            xref[0],
            beta_true[0]
        );
        assert!(
            (xref[1] - beta_true[1]).abs() < 0.35,
            "x_ref[1]={} vs {}",
            xref[1],
            beta_true[1]
        );
        assert!(
            (xref[2] - beta_true[2]).abs() < 0.35,
            "x_ref[2]={} vs {}",
            xref[2],
            beta_true[2]
        );

        let cfg = StickyZigZagConfig {
            total_time: 100.0,
            burnin_time: 25.0,
            max_events: 5_000_000,
            seed: 9001,
            chain_id: 0,
            n_snapshots: 0,
            init_x: None,
            init_sign: None,
        };

        let res_zero = run_sticky_zigzag(&oracle_zero, &cfg);
        let res_map = run_sticky_zigzag(&oracle_map, &cfg);

        assert_eq!(res_zero.n_bound_violations, 0);
        assert_eq!(
            res_map.n_bound_violations, 0,
            "MAP-centered control-variate bound must never be violated"
        );
        assert!(
            res_map.n_thin_rejects * 2 < res_zero.n_thin_rejects,
            "fit_map_reference(20) should cut n_thin_rejects by >2x: map={} vs zero={} (refl map={}, zero={})",
            res_map.n_thin_rejects,
            res_zero.n_thin_rejects,
            res_map.n_reflections,
            res_zero.n_reflections
        );

        // Signal recovery must remain accurate under MAP-centered subsampling.
        for &(j, b_true) in &[(0_usize, 1.6_f64), (1, -1.5), (2, 1.2)] {
            assert!(
                res_map.inclusion_probs[j] > 0.95
                    && (res_map.posterior_mean[j] - b_true).abs() < 0.35,
                "col {j}: p={:.3}, mean={:.3} vs true {b_true}",
                res_map.inclusion_probs[j],
                res_map.posterior_mean[j]
            );
        }
        let avg_null_inc: f64 =
            (3..d).map(|j| res_map.inclusion_probs[j]).sum::<f64>() / ((d - 3) as f64);
        assert!(
            avg_null_inc < 0.15,
            "average null inclusion prob {avg_null_inc:.4} should stay low"
        );
    }

    #[test]
    fn test_pdmp_adversarial_edge_cases_from_audit() {
        // 1. Small positive slope b = 1e-16 and large a = 1e200 must never discard hazards or overflow.
        let t_small_b = LinearRateBound::new(0.0, 1e-16).sample_time(1.0);
        assert!(
            t_small_b.is_finite() && (t_small_b - 2e16_f64.sqrt()).abs() / 2e16_f64.sqrt() < 1e-12,
            "b=1e-16 must invert to sqrt(2e16), got {t_small_b}"
        );
        let t_huge_a = LinearRateBound::new(1e200, 1.0).sample_time(1.0);
        assert!(
            t_huge_a.is_finite() && t_huge_a > 0.0 && (t_huge_a - 1e-200).abs() <= 1e-210,
            "a=1e200 must not overflow a*a, got {t_huge_a}"
        );
        let t_huge_neg_b = LinearRateBound::new(1e200, -1.0).sample_time(1.0);
        assert!(
            t_huge_neg_b.is_finite()
                && t_huge_neg_b > 0.0
                && (t_huge_neg_b - 1e-200).abs() <= 1e-210,
            "a=1e200, b=-1 must not overflow a*a, got {t_huge_neg_b}"
        );

        // 2. RefDistTracker must never under-bound under binary64 cancellation (a = -1/4 + 2^-32, b = 1, dt = 1/4).
        let x_ref = vec![0.0];
        let inv_s = vec![1.0];
        let a0 = -0.25 + 2.0_f64.powi(-32);
        let tracker = RefDistTracker::new(&x_ref, &inv_s, &[a0], &[1.0]);
        let upper = tracker
            .query_upper(0.25)
            .expect("RefDistTracker must produce finite upper bound");
        let exact = 2.0_f64.powi(-64);
        assert!(
            upper >= exact,
            "RefDistTracker upper bound {upper:e} must dominate exact squared distance {exact:e}"
        );

        // 2a-bis. High-d absorption counterexample: d = 2,049, x_0 = 2^27, x_{1..} = 1, v = 1,
        //         flipping coordinate 1 at t = 1 must still strictly dominate the exact squared norm.
        let d_abs = 2049_usize;
        let xref_abs = vec![0.0; d_abs];
        let invs_abs = vec![1.0; d_abs];
        let mut x_abs = vec![1.0; d_abs];
        x_abs[0] = (1_u64 << 27) as f64;
        let v_abs = vec![1.0; d_abs];
        let mut tr_abs = RefDistTracker::new(&xref_abs, &invs_abs, &x_abs, &v_abs);
        tr_abs.update_coord(1, 1.0, 2.0, -1.0);
        let upper_abs = tr_abs
            .query_upper(1.0)
            .expect("RefDistTracker must remain finite");
        let exact_abs = ((1_u64 << 27) as f64 + 1.0).powi(2) + 4.0 * ((d_abs - 1) as f64);
        assert!(
            upper_abs >= exact_abs,
            "RefDistTracker upper {upper_abs:.1} must dominate absorbed exact squared distance {exact_abs:.1}"
        );

        // 2a-ter. Re-anchoring and repeated no-velocity-change advance rounding counterexample:
        //         x = x_ref = 2^54, v = inv_s = 1, last_t = 0, re-anchored at t = 1, queried at
        //         t = 3 (exact = 9, LazyCoordState = 16), then repeatedly advanced at t = 3, 6, ..., 300.
        let big = (1_u64 << 54) as f64;
        let xref_big = [big];
        let invs_big = [1.0];
        let mut x_big = [big];
        let v_big = [1.0];
        let mut lt_big = [0.0];
        let mut tr_big = RefDistTracker::new(&xref_big, &invs_big, &x_big, &v_big);
        tr_big.reanchor_now(1.0, &x_big, &v_big, &lt_big);
        let upper_big = tr_big
            .query_upper(3.0)
            .expect("re-anchored RefDistTracker must remain finite");
        assert!(
            upper_big >= 16.0,
            "re-anchored RefDistTracker upper {upper_big} must dominate both exact 9.0 and LazyCoordState 16.0"
        );
        let mut stats_big = LazyStats::new(1, 0.0, 300.0);
        for step in 1..=100_u32 {
            let t = 3.0 * f64::from(step);
            if stats_big.advance_coord(0, t, &mut x_big, &v_big, &mut lt_big) {
                tr_big.update_coord(0, t, x_big[0], v_big[0]);
            }
        }
        let lazy_sq = (x_big[0] - xref_big[0]).powi(2);
        let upper_300 = tr_big
            .query_upper(300.0)
            .expect("RefDistTracker must remain finite after repeated advances");
        assert!(
            upper_300 >= lazy_sq && lazy_sq >= 160_000.0,
            "RefDistTracker upper {upper_300} must dominate accumulated lazy squared distance {lazy_sq}"
        );

        // 2b. Simultaneous HitZero on two coupled adjacent pixels initialized at +1 with v = -1
        //     must stick BOTH pixels at t = 1.0 (neighbor rescheduling must not discard HitZero).
        let sim_mrf = SparseGaussianMrfOracle::new(1, 2, vec![0.0, 0.0], 1e6, 0.0, 1.0, 0.001)
            .with_preconditioning(false);
        let sim_cfg = StickyZigZagConfig {
            total_time: 2.0,
            burnin_time: 0.0,
            max_events: 100,
            seed: 777,
            chain_id: 0,
            n_snapshots: 1,
            init_x: Some(vec![1.0, 1.0]),
            init_sign: Some(vec![-1.0, -1.0]),
        };
        let sim_res = run_sticky_zigzag(&sim_mrf, &sim_cfg);
        assert!(
            sim_res.n_stick_events >= 2,
            "both simultaneously arriving coupled pixels must stick at zero, got n_stick_events={}",
            sim_res.n_stick_events
        );

        // 3. Duplicate sparse columns in SparseLogisticSubsampleOracle must canonicalize cleanly with 0 violations.
        let rows: Vec<Vec<(usize, f64)>> = vec![vec![(0, 1.0), (0, 1.0)]; 34];
        let labels: Vec<f64> = (0..34)
            .map(|i| if i % 2 == 0 { 1.0 } else { 0.0 })
            .collect();
        let log_oracle = SparseLogisticSubsampleOracle::new(1, &rows, &labels, 1.0, 0.0)
            .with_preconditioning(false);
        let state = LazyCoordState {
            x: &[0.1],
            v: &[1.0],
            last_t: &[0.0],
            t_now: 0.0,
            scaled_ref_dist_sq: Some(0.01),
        };
        let bound = log_oracle.event_bound_lazy(0, &state).eval(0.0);
        let exact_rate = log_oracle.partial_deriv(0, &[0.1]).max(0.0);
        assert!(
            bound >= exact_rate - 1e-12,
            "canonicalized duplicate-column bound {bound} must dominate exact rate {exact_rate}"
        );

        // 4. Cholesky positive diagonal wall near x = 1e-14 must keep horizon strictly before zero
        //    and reflect with strictly positive diagonal throughout.
        let chol = SparsePrecisionCholeskyOracle::new(1, 10, vec![1.0], 1.0, 0.0);
        let x_tiny = [1e-14_f64];
        let v_neg = [-1.0_f64];
        let h = chol.bound_horizon(0, &x_tiny, &v_neg);
        assert!(
            h > 0.0 && h < 1e-14,
            "Cholesky horizon at x=1e-14 with v=-1 must stay strictly < 1e-14, got {h:e}"
        );
        let d_tiny = chol.partial_deriv(0, &x_tiny);
        assert!(
            d_tiny < -1e14,
            "Cholesky wall gradient at x=1e-14 must remain -n_obs/x, got {d_tiny:e}"
        );
        let cfg = StickyZigZagConfig {
            total_time: 1.0,
            burnin_time: 0.0,
            max_events: 50_000,
            seed: 4242,
            chain_id: 0,
            n_snapshots: 20,
            init_x: Some(vec![1e-14]),
            init_sign: Some(vec![-1.0]),
        };
        let res = run_sticky_zigzag(&chol, &cfg);
        assert_eq!(res.n_bound_violations, 0);
        assert!(
            res.snapshots.iter().all(|s| s[0] > 0.0),
            "Cholesky diagonal must stay strictly positive across all snapshots"
        );
    }

    #[test]
    fn heap_entry_less_is_strict_total_order_including_nan_and_signed_zero() {
        let times = [-0.0_f64, 0.0_f64, 1.0_f64, f64::INFINITY, f64::NAN];
        let mut entries = Vec::new();
        for &time in &times {
            for coord in [0_u32, 1_u32] {
                entries.push(HeapEntry {
                    time,
                    coord,
                    kind: EventKind::Reflection,
                });
            }
        }

        // Exhaustive check against construction order (-0.0 < +0.0 < 1.0 < +inf < +NaN, then coord)
        // proves irreflexivity, asymmetry, totality, and transitivity simultaneously.
        for (i, a) in entries.iter().enumerate() {
            for (j, b) in entries.iter().enumerate() {
                assert_eq!(
                    heap_entry_less(a, b),
                    i < j,
                    "ordering mismatch at ({i}, {j}) for {a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn test_cholesky_column_factored_ill_conditioned_reanchor_and_bit_identity() {
        // Build an ill-conditioned SPD scatter matrix S with condition number 1e6 via
        // Householder reflection: S = (I - 2 u u^T) diag(lambda) (I - 2 u u^T).
        let make_ill_cond_scatter = |p: usize, cond: f64| -> Vec<f64> {
            let mut u = vec![0.0_f64; p];
            let mut norm2 = 0.0_f64;
            for i in 0..p {
                let val = ((i as f64) + 1.0).sin() + 0.5;
                u[i] = val;
                norm2 += val * val;
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for v in &mut u {
                *v *= inv_norm;
            }
            // Orthogonal Q = I - 2 u u^T
            let mut q = vec![0.0_f64; p * p];
            for r in 0..p {
                for c in 0..p {
                    q[r * p + c] = if r == c { 1.0 } else { 0.0 } - 2.0 * u[r] * u[c];
                }
            }
            let mut s = vec![0.0_f64; p * p];
            for k in 0..p {
                let frac = if p <= 1 {
                    0.0
                } else {
                    (k as f64) / ((p - 1) as f64)
                };
                let lam = cond.powf(frac);
                for r in 0..p {
                    let q_rk = q[r * p + k] * lam;
                    for c in 0..p {
                        s[r * p + c] += q_rk * q[c * p + k];
                    }
                }
            }
            // Enforce exact bit symmetry
            for r in 0..p {
                for c in (r + 1)..p {
                    let avg = f64::midpoint(s[r * p + c], s[c * p + r]);
                    s[r * p + c] = avg;
                    s[c * p + r] = avg;
                }
            }
            s
        };

        // 1. Ill-conditioned cond = 1e6 stress test with > 50,000 events (exercising multiple
        //    1024-event re-anchors per column) asserting n_bound_violations == 0 and exact
        //    bit-identity between serial and parallel columns.
        let p_stress = 20_usize;
        let scatter = make_ill_cond_scatter(p_stress, 1e6);
        let oracle = SparsePrecisionCholeskyOracle::new(p_stress, 1000, scatter, 2.0, 0.5);
        let cfg = StickyZigZagConfig {
            total_time: 2000.0,
            burnin_time: 200.0,
            max_events: 5_000_000,
            seed: 98765,
            chain_id: 3,
            n_snapshots: 5,
            init_x: None,
            init_sign: None,
        };
        let seq = oracle.run_column_factored(&cfg, false);
        let par = oracle.run_column_factored(&cfg, true);

        assert!(
            seq.n_events > 50_000,
            "stress test must exceed 50,000 events to exercise multiple 1024-event re-anchors, got {}",
            seq.n_events
        );
        assert_eq!(
            seq.n_bound_violations, 0,
            "ill-conditioned cond=1e6 Cholesky must have zero bound violations"
        );
        assert_eq!(seq.n_events, par.n_events);
        assert_eq!(seq.n_reflections, par.n_reflections);
        assert_eq!(seq.n_stick_events, par.n_stick_events);
        assert_eq!(seq.n_thin_rejects, par.n_thin_rejects);
        assert_eq!(seq.n_bound_violations, par.n_bound_violations);
        assert_eq!(seq.final_time.to_bits(), par.final_time.to_bits());
        assert_eq!(seq.snapshots.len(), 5);
        assert_eq!(par.snapshots.len(), 5);
        for i in 0..oracle.dim() {
            assert_eq!(
                seq.inclusion_probs[i].to_bits(),
                par.inclusion_probs[i].to_bits(),
                "serial vs parallel inclusion_probs mismatch at {i}"
            );
            assert_eq!(
                seq.posterior_mean[i].to_bits(),
                par.posterior_mean[i].to_bits(),
                "serial vs parallel posterior_mean mismatch at {i}"
            );
            assert_eq!(
                seq.posterior_sd[i].to_bits(),
                par.posterior_sd[i].to_bits(),
                "serial vs parallel posterior_sd mismatch at {i}"
            );
        }
        for s in 0..5 {
            for i in 0..oracle.dim() {
                assert_eq!(
                    seq.snapshots[s][i].to_bits(),
                    par.snapshots[s][i].to_bits(),
                    "serial vs parallel snapshot[{s}][{i}] mismatch"
                );
            }
        }
        for j in 0..p_stress {
            let idx = SparsePrecisionCholeskyOracle::lower_tri_index(p_stress, j, j);
            assert!(
                seq.posterior_mean[idx].is_finite() && seq.posterior_mean[idx] > 0.0,
                "diagonal ({j},{j}) must stay finite and strictly positive"
            );
        }

        // 2. Edge dimensions p = 1, 2, 50: verify zero bound violations and serial/parallel bit-identity.
        for &p in &[1_usize, 2, 50] {
            let s = make_ill_cond_scatter(p, 1e3);
            let o = SparsePrecisionCholeskyOracle::new(p, 200, s, 2.0, 0.02);
            let c = StickyZigZagConfig {
                total_time: 10.0,
                burnin_time: 2.0,
                max_events: 1_000_000,
                seed: 100 + p as u64,
                chain_id: 0,
                n_snapshots: 2,
                init_x: None,
                init_sign: None,
            };
            let r_seq = o.run_column_factored(&c, false);
            let r_par = o.run_column_factored(&c, true);
            assert_eq!(r_seq.n_bound_violations, 0, "p={p} bound violation");
            assert_eq!(r_seq.n_events, r_par.n_events, "p={p} n_events mismatch");
            for i in 0..o.dim() {
                assert_eq!(
                    r_seq.posterior_mean[i].to_bits(),
                    r_par.posterior_mean[i].to_bits(),
                    "p={p} posterior_mean[{i}] mismatch"
                );
            }
        }
    }
}
