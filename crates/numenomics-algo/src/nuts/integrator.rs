//! Flat-slab orbit workspace (`OrbitPool`, `NutsWorkspace`), symplectic integrators (Leapfrog &
//! Omelyan MN2), step-size heuristic (`find_reasonable_step_size`), and WALNUTS dyadic
//! micro-stepping with reversibility guards.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::Substream;
use numenomics_core::simd;
use numenomics_core::special::log_add_exp;

use super::metric::LowRankDiagMetric;
use super::{LAMBDA_MN2, NutsConfig, SymplecticIntegrator, finite_zero};

/// Compact handle into [`OrbitPool`]'s contiguous flat slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OrbitId(pub(super) u32);

/// Scalar metadata and non-atomic reference count for one [`OrbitPool`] slot.
#[derive(Clone, Copy, Debug)]
pub(super) struct OrbitMeta {
    pub(super) lp: f64,
    pub(super) h: f64,
    pub(super) log_path: f64,
    pub(super) refcount: u32,
}

/// Flat-slab, non-atomic reference-counted arena for NUTS orbit endpoints and proposals.
///
/// Every slot packs `[theta | p | grad]` (diagonal `vel`-free mode, `stride = 3 * dim`) or
/// `[theta | p | grad | vel]` (non-diagonal mode, `stride = 4 * dim`) contiguously into one
/// reusable `Vec<f64>` slab, eliminating per-point `Arc` atomic refcounts and scattered
/// `Vec<f64>` heap allocations.
#[derive(Debug)]
pub(super) struct OrbitPool {
    pub(super) dim: usize,
    pub(super) store_vel: bool,
    pub(super) stride: usize,
    pub(super) slab: Vec<f64>,
    pub(super) meta: Vec<OrbitMeta>,
    pub(super) free: Vec<u32>,
}

impl OrbitPool {
    pub(super) fn new(dim: usize, store_vel: bool, max_tree_depth: usize) -> Self {
        let stride = dim * if store_vel { 4 } else { 3 };
        // Pre-reserve enough slots for a full binary tree (`3 * depth + 8`) in one allocation.
        let initial_cap = max_tree_depth.saturating_mul(3).saturating_add(8);
        let mut pool = Self {
            dim,
            store_vel,
            stride,
            slab: Vec::with_capacity(initial_cap.saturating_mul(stride)),
            meta: Vec::with_capacity(initial_cap),
            free: Vec::with_capacity(initial_cap),
        };
        let _sentinel = pool.alloc();
        pool
    }

    /// Reconfigure `store_vel` when a chain switches between diagonal and non-diagonal metrics.
    pub(super) fn reset_with_vel(&mut self, store_vel: bool) -> OrbitId {
        self.store_vel = store_vel;
        self.stride = self.dim * if store_vel { 4 } else { 3 };
        self.slab.clear();
        self.meta.clear();
        self.free.clear();
        self.alloc()
    }

    /// Allocate a fresh slot with `refcount == 1`.
    #[inline]
    pub(super) fn alloc(&mut self) -> OrbitId {
        if let Some(id) = self.free.pop() {
            let m = &mut self.meta[id as usize];
            debug_assert_eq!(m.refcount, 0);
            m.refcount = 1;
            return OrbitId(id);
        }
        #[allow(clippy::cast_possible_truncation)]
        let id = self.meta.len() as u32;
        self.slab.resize(self.slab.len() + self.stride, 0.0);
        self.meta.push(OrbitMeta {
            lp: f64::NEG_INFINITY,
            h: f64::INFINITY,
            log_path: 0.0,
            refcount: 1,
        });
        OrbitId(id)
    }

    #[inline]
    pub(super) fn retain(&mut self, id: OrbitId) {
        let m = &mut self.meta[id.0 as usize];
        debug_assert!(m.refcount > 0);
        m.refcount += 1;
    }

    #[inline]
    pub(super) fn release(&mut self, id: OrbitId) {
        let m = &mut self.meta[id.0 as usize];
        debug_assert!(m.refcount > 0);
        m.refcount -= 1;
        if m.refcount == 0 {
            self.free.push(id.0);
        }
    }

    /// Point `slot` at `state`, updating non-atomic refcounts and recycling dead slots.
    #[inline]
    pub(super) fn assign(&mut self, slot: &mut OrbitId, state: OrbitId) {
        let old = *slot;
        if old == state {
            return;
        }
        self.retain(state);
        *slot = state;
        self.release(old);
    }

    /// Move an already-owned (`refcount >= 1`) `owned` handle into `slot` without an extra
    /// retain/release pair.
    #[inline]
    pub(super) fn move_into(&mut self, slot: &mut OrbitId, owned: OrbitId) {
        let old = core::mem::replace(slot, owned);
        self.release(old);
    }

    /// Assign an owned (`refcount == 1`) leaf `owned` to all three subtree slots `(a, b, c)`.
    #[inline]
    pub(super) fn set_triple(
        &mut self,
        a: &mut OrbitId,
        b: &mut OrbitId,
        c: &mut OrbitId,
        owned: OrbitId,
    ) {
        let old_a = core::mem::replace(a, owned);
        let old_b = core::mem::replace(b, owned);
        let old_c = core::mem::replace(c, owned);
        self.meta[owned.0 as usize].refcount += 2;
        self.release(old_a);
        self.release(old_b);
        self.release(old_c);
    }

    #[inline]
    pub(super) fn meta(&self, id: OrbitId) -> OrbitMeta {
        self.meta[id.0 as usize]
    }

    #[inline]
    pub(super) fn set_meta(&mut self, id: OrbitId, lp: f64, h: f64, log_path: f64) {
        let m = &mut self.meta[id.0 as usize];
        m.lp = lp;
        m.h = h;
        m.log_path = log_path;
    }

    #[inline]
    pub(super) fn theta(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    pub(super) fn p(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride + self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    pub(super) fn grad(&self, id: OrbitId) -> &[f64] {
        let base = (id.0 as usize) * self.stride + 2 * self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    pub(super) fn vel(&self, id: OrbitId) -> &[f64] {
        debug_assert!(self.store_vel);
        let base = (id.0 as usize) * self.stride + 3 * self.dim;
        &self.slab[base..base + self.dim]
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    pub(super) fn slot_mut(
        &mut self,
        id: OrbitId,
    ) -> (&mut [f64], &mut [f64], &mut [f64], Option<&mut [f64]>) {
        let dim = self.dim;
        let base = (id.0 as usize) * self.stride;
        let slice = &mut self.slab[base..base + self.stride];
        let (theta, rest) = slice.split_at_mut(dim);
        let (p, rest) = rest.split_at_mut(dim);
        let (grad, vel_rest) = rest.split_at_mut(dim);
        let vel = if self.store_vel {
            Some(&mut vel_rest[..dim])
        } else {
            None
        };
        (theta, p, grad, vel)
    }

    /// Borrow `(p, vel)` of a non-diagonal slot simultaneously without copying.
    #[inline]
    pub(super) fn p_and_vel_mut(&mut self, id: OrbitId) -> (&[f64], &mut [f64]) {
        debug_assert!(self.store_vel);
        let dim = self.dim;
        let base = (id.0 as usize) * self.stride;
        let slice = &mut self.slab[base..base + self.stride];
        let (_, rest) = slice.split_at_mut(dim);
        let (p, rest) = rest.split_at_mut(dim);
        let (_, vel) = rest.split_at_mut(dim);
        (p, &mut vel[..dim])
    }

    /// Disjoint borrow of immutable `src` and mutable `dst` slots inside the flat slab.
    #[inline]
    pub(super) fn split_pair_mut(&mut self, src: OrbitId, dst: OrbitId) -> (&[f64], &mut [f64]) {
        assert_ne!(src, dst);
        let s = self.stride;
        let i = src.0 as usize;
        let j = dst.0 as usize;
        if i < j {
            let (lo, hi) = self.slab.split_at_mut(j * s);
            (&lo[i * s..(i + 1) * s], &mut hi[..s])
        } else {
            let (lo, hi) = self.slab.split_at_mut(i * s);
            (&hi[..s], &mut lo[j * s..(j + 1) * s])
        }
    }
}

/// Subtree of the recursive multinomial NUTS construction (reused across steps).
#[derive(Debug)]
pub(super) struct SubTree {
    pub(super) minus: OrbitId,
    pub(super) plus: OrbitId,
    pub(super) prop: OrbitId,
    pub(super) p_sum: Vec<f64>,
    pub(super) min_h: f64,
    pub(super) max_h: f64,
    pub(super) log_sum_weight: f64,
    pub(super) valid: bool,
    pub(super) divergent: bool,
    pub(super) sum_alpha: f64,
    pub(super) n_alpha: usize,
}

impl SubTree {
    pub(super) fn new(dim: usize, pool: &mut OrbitPool, origin: OrbitId) -> Self {
        pool.retain(origin);
        pool.retain(origin);
        pool.retain(origin);
        Self {
            minus: origin,
            plus: origin,
            prop: origin,
            p_sum: vec![0.0; dim],
            min_h: f64::INFINITY,
            max_h: f64::NEG_INFINITY,
            log_sum_weight: f64::NEG_INFINITY,
            valid: false,
            divergent: false,
            sum_alpha: 0.0,
            n_alpha: 0,
        }
    }

    pub(super) fn reset_handles(&mut self, pool: &mut OrbitPool, origin: OrbitId) {
        pool.retain(origin);
        pool.retain(origin);
        pool.retain(origin);
        self.minus = origin;
        self.plus = origin;
        self.prop = origin;
    }
}

/// Reusable per-chain NUTS scratch buffers eliminating per-leapfrog and per-draw heap allocations.
#[derive(Debug)]
pub(super) struct NutsWorkspace {
    pub(super) p0: Vec<f64>,
    pub(super) p_half: Vec<f64>,
    pub(super) theta_new: Vec<f64>,
    pub(super) grad_new: Vec<f64>,
    pub(super) p_new: Vec<f64>,
    pub(super) vel_new: Vec<f64>,
    pub(super) walnuts_q: Vec<f64>,
    pub(super) walnuts_p: Vec<f64>,
    pub(super) walnuts_g: Vec<f64>,
    pub(super) walnuts_q_next: Vec<f64>,
    pub(super) walnuts_p_next: Vec<f64>,
    pub(super) walnuts_g_next: Vec<f64>,
    pub(super) vel: Vec<f64>,
    pub(super) p_sum: Vec<f64>,
    pub(super) pool: OrbitPool,
    /// Point the next step starts from.
    pub(super) start: OrbitId,
    /// Edges of the main orbit.
    pub(super) minus: OrbitId,
    pub(super) plus: OrbitId,
    pub(super) n_walnuts_reversibility_rejects: u64,
    pub(super) hit_max_treedepth: bool,
    pub(super) subdivided: bool,
    pub(super) cur_sub: SubTree,
    pub(super) first_stack: Vec<SubTree>,
}

impl NutsWorkspace {
    pub(super) fn new(dim: usize, max_tree_depth: usize) -> Self {
        let mut pool = OrbitPool::new(dim, false, max_tree_depth);
        let origin = OrbitId(0);
        // `origin` starts with refcount == 1 (used for `start`); retain for `minus` and `plus`.
        pool.retain(origin);
        pool.retain(origin);
        let cur_sub = SubTree::new(dim, &mut pool, origin);
        let first_stack = (0..max_tree_depth)
            .map(|_| SubTree::new(dim, &mut pool, origin))
            .collect();
        Self {
            p0: vec![0.0; dim],
            p_half: vec![0.0; dim],
            theta_new: vec![0.0; dim],
            grad_new: vec![0.0; dim],
            p_new: vec![0.0; dim],
            vel_new: Vec::new(),
            walnuts_q: Vec::new(),
            walnuts_p: Vec::new(),
            walnuts_g: Vec::new(),
            walnuts_q_next: Vec::new(),
            walnuts_p_next: Vec::new(),
            walnuts_g_next: Vec::new(),
            vel: vec![0.0; dim],
            p_sum: vec![0.0; dim],
            pool,
            start: origin,
            minus: origin,
            plus: origin,
            n_walnuts_reversibility_rejects: 0,
            hit_max_treedepth: false,
            subdivided: false,
            cur_sub,
            first_stack,
        }
    }

    /// Ensure the flat-slab pool's `vel` storage matches `metric.is_diagonal()`.
    #[inline]
    pub(super) fn ensure_pool_for_metric(&mut self, metric: &LowRankDiagMetric) {
        let need_vel = !metric.is_diagonal();
        if self.pool.store_vel != need_vel {
            let origin = self.pool.reset_with_vel(need_vel);
            self.pool.retain(origin);
            self.pool.retain(origin);
            self.start = origin;
            self.minus = origin;
            self.plus = origin;
            self.cur_sub.reset_handles(&mut self.pool, origin);
            for sub in &mut self.first_stack {
                sub.reset_handles(&mut self.pool, origin);
            }
        }
    }

    /// Ensure `first_stack` can accommodate trees up to `max_tree_depth`.
    #[inline]
    pub(super) fn ensure_tree_depth(&mut self, max_tree_depth: usize) {
        if max_tree_depth > self.first_stack.len() {
            let dim = self.pool.dim;
            let origin = self.start;
            while self.first_stack.len() < max_tree_depth {
                self.first_stack
                    .push(SubTree::new(dim, &mut self.pool, origin));
            }
        }
    }

    /// Start the next step from a new point filled by `fill`, returning `(lp, h, log_path)`.
    pub(super) fn start_from(
        &mut self,
        fill: impl FnOnce(&mut [f64], &mut [f64], &mut [f64], Option<&mut [f64]>) -> (f64, f64, f64),
    ) {
        let id = self.pool.alloc();
        let (theta, p, grad, vel) = self.pool.slot_mut(id);
        let (lp, h, log_path) = fill(theta, p, grad, vel);
        self.pool.set_meta(id, lp, h, log_path);
        self.pool.move_into(&mut self.start, id);
    }

    /// Lazily allocate WALNUTS micro-stepping scratch buffers on first `k > 0` subdivision.
    #[cold]
    pub(super) fn ensure_walnuts_scratch(&mut self, need_vel: bool) {
        let dim = self.pool.dim;
        if self.walnuts_q.len() != dim {
            self.walnuts_q.resize(dim, 0.0);
            self.walnuts_p.resize(dim, 0.0);
            self.walnuts_g.resize(dim, 0.0);
            self.walnuts_q_next.resize(dim, 0.0);
            self.walnuts_p_next.resize(dim, 0.0);
            self.walnuts_g_next.resize(dim, 0.0);
        }
        if need_vel && self.vel_new.len() != dim {
            self.vel_new.resize(dim, 0.0);
        }
    }
}

/// Execute one symplectic leapfrog step in-place with step size `eps` (signed by direction `dir`).
///
/// Uses zero heap allocations: diagonal metrics take the fused scalar loop, while low-rank
/// metrics apply `M^{-1} p_half` into the preallocated `vel` scratch buffer in `O(k d)` time.
///
/// Returns `Ok(Some(lp_new))` on a finite step, or `Ok(None)` on divergence/outside-support.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn leapfrog_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    eps: f64,
    p_half: &mut [f64],
    vel: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    let dim = theta.len();
    assert_eq!(p.len(), dim);
    assert_eq!(grad.len(), dim);
    assert_eq!(metric.inv_mass_diag.len(), dim);
    assert_eq!(p_half.len(), dim);
    assert_eq!(vel.len(), dim);
    assert_eq!(theta_new.len(), dim);
    assert_eq!(grad_new.len(), dim);
    assert_eq!(p_new.len(), dim);

    let theta = &theta[..dim];
    let p = &p[..dim];
    let grad = &grad[..dim];
    let p_half = &mut p_half[..dim];
    let vel = &mut vel[..dim];
    let theta_new = &mut theta_new[..dim];
    let grad_new = &mut grad_new[..dim];
    let p_new = &mut p_new[..dim];

    let half_eps = 0.5 * eps;
    if metric.is_diagonal() {
        if !simd::leapfrog_diag_kick_drift(
            theta,
            p,
            grad,
            &metric.inv_mass_diag[..dim],
            half_eps,
            eps,
            p_half,
            theta_new,
        ) {
            return Ok(None);
        }
    } else {
        if !simd::affine_update_checked(p, grad, half_eps, p_half, false) {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        if !simd::affine_update_checked(theta, vel, eps, theta_new, false) {
            return Ok(None);
        }
    }

    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            if !simd::affine_update_checked(p_half, grad_new, half_eps, p_new, true) {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Exact deterministic WALNUTS micro-step outcome matching [`walnuts_leapfrog_step_with_h`]
/// when `level_rng` is `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WalnutsDeterministicVerdict {
    /// Step accepted at dyadic level `k`.
    Accepted,
    /// Rejected because a coarser reverse trial fell within `tol`.
    ReversibilityRejected,
    /// Forward error exceeded `tol` while `k < k_max`; subdivide finer.
    ContinueFiner,
}

/// Shared zero-overhead symmetric energy-error bound `abs_diff <= max_dh`.
///
/// Called by both the NUTS hot path ([`walnuts_energy_guard_f64`]) and the offline
/// integer-scaled Lean↔Rust differential checker ([`walnuts_energy_guard_int`]).
#[inline]
#[must_use]
pub fn walnuts_energy_within_bound<T: PartialOrd + Copy>(abs_diff: T, max_dh: T) -> bool {
    abs_diff <= max_dh
}

/// Production symmetric energy-error guard `|h_end - h_start| <= max_dh` for `f64`
/// Hamiltonian states (returns `false` on any non-finite energy or difference).
#[inline]
#[must_use]
pub fn walnuts_energy_guard_f64(h_start: f64, h_end: f64, max_dh: f64) -> bool {
    let step_delta_h = h_end - h_start;
    h_start.is_finite()
        && h_end.is_finite()
        && max_dh.is_finite()
        && step_delta_h.is_finite()
        && walnuts_energy_within_bound(step_delta_h.abs(), max_dh)
}

/// Overflow-free integer-scaled symmetric energy-error guard `|h_end - h_start| <= max_dh`,
/// sharing the exact [`walnuts_energy_within_bound`] comparator used on the NUTS hot path.
#[inline]
#[must_use]
pub fn walnuts_energy_guard_int(h_start: i64, h_end: i64, max_dh: u64) -> bool {
    walnuts_energy_within_bound(h_end.abs_diff(h_start), max_dh)
}

/// Shared zero-overhead deterministic WALNUTS forward-subdivision decision (`k < k_max && fwd_err > tol`).
///
/// Called directly inside [`walnuts_leapfrog_step_with_h`] and [`walnuts_deterministic_step`].
#[inline]
#[must_use]
pub fn walnuts_should_continue_finer<T: PartialOrd + Copy>(
    k: usize,
    k_max: usize,
    fwd_err: T,
    tol: T,
) -> bool {
    k < k_max && fwd_err > tol
}

/// Shared zero-overhead deterministic WALNUTS reverse-trial rejection decision (`rev_err <= tol`).
///
/// Called directly inside [`walnuts_leapfrog_step_with_h`] and [`walnuts_deterministic_step`].
#[inline]
#[must_use]
pub fn walnuts_reverse_trial_rejects<T: PartialOrd + Copy>(rev_err: T, tol: T) -> bool {
    rev_err <= tol
}

/// Shared deterministic WALNUTS micro-step verdict at dyadic level `k <= k_max`,
/// delegating to the exact production [`walnuts_should_continue_finer`] and
/// [`walnuts_reverse_trial_rejects`] helpers.
#[inline]
#[must_use]
pub fn walnuts_deterministic_step<T: PartialOrd + Copy>(
    k: usize,
    k_max: usize,
    fwd_err: T,
    tol: T,
    rev_errors: &[Option<T>],
) -> WalnutsDeterministicVerdict {
    if walnuts_should_continue_finer(k, k_max, fwd_err, tol) {
        WalnutsDeterministicVerdict::ContinueFiner
    } else if rev_errors
        .iter()
        .any(|e| matches!(*e, Some(err) if walnuts_reverse_trial_rejects(err, tol)))
    {
        WalnutsDeterministicVerdict::ReversibilityRejected
    } else {
        WalnutsDeterministicVerdict::Accepted
    }
}

/// Shared zero-overhead production admission gate for [`SymplecticIntegrator::OmelyanMn2`],
/// called both by [`validate_nuts_config`] and the offline Lean↔Rust differential checker
/// (`NumenomicsPlan.DiffRef.checkOmelyanMn2Gate`).
#[inline]
#[must_use]
#[allow(clippy::fn_params_excessive_bools)]
pub const fn check_omelyan_mn2_production_gate(
    frozen_in_production: bool,
    symmetric_dh_guard: bool,
    max_dh_positive: bool,
    num_steps: usize,
    stage_weights_sum_unity: bool,
    smooth_target: bool,
) -> bool {
    frozen_in_production
        && symmetric_dh_guard
        && max_dh_positive
        && num_steps >= 1
        && stage_weights_sum_unity
        && smooth_target
}

/// Execute one 2-stage Blanes–Casas–Sanz-Serna / Omelyan MN2 symmetric symplectic step
/// in-place with signed step `h = dir * eps` and zero heap allocations (2 gradient evaluations).
///
/// Splitting:
/// 1. Kick `p += LAMBDA_MN2 * h * grad`
/// 2. Drift `q += 0.5 * h * M^{-1} p`
/// 3. Eval `grad_mid = grad(q)`
/// 4. Kick `p += (1.0 - 2.0 * LAMBDA_MN2) * h * grad_mid`
/// 5. Drift `q += 0.5 * h * M^{-1} p`
/// 6. Eval `grad_end = grad(q)`
/// 7. Kick `p += LAMBDA_MN2 * h * grad_end`
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn omelyan_mn2_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    h: f64,
    p_half: &mut [f64],
    vel: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    let dim = theta.len();
    assert_eq!(p.len(), dim);
    assert_eq!(grad.len(), dim);
    assert_eq!(metric.inv_mass_diag.len(), dim);
    assert_eq!(p_half.len(), dim);
    assert_eq!(vel.len(), dim);
    assert_eq!(theta_new.len(), dim);
    assert_eq!(grad_new.len(), dim);
    assert_eq!(p_new.len(), dim);

    let theta = &theta[..dim];
    let p = &p[..dim];
    let grad = &grad[..dim];
    let p_half = &mut p_half[..dim];
    let vel = &mut vel[..dim];
    let theta_new = &mut theta_new[..dim];
    let grad_new = &mut grad_new[..dim];
    let p_new = &mut p_new[..dim];

    let k1 = LAMBDA_MN2 * h;
    let k2 = (1.0 - 2.0 * LAMBDA_MN2) * h;
    let half_h = 0.5 * h;
    let is_diag = metric.is_diagonal();

    // Stage 1 (kick) + Stage 2 (half-drift).
    if is_diag {
        if !simd::leapfrog_diag_kick_drift(
            theta,
            p,
            grad,
            &metric.inv_mass_diag[..dim],
            k1,
            half_h,
            p_half,
            theta_new,
        ) {
            return Ok(None);
        }
    } else {
        if !simd::affine_update_checked(p, grad, k1, p_half, false) {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        if !simd::affine_update_checked(theta, vel, half_h, theta_new, false) {
            return Ok(None);
        }
    }

    // Stage 3: evaluate midpoint gradient.
    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_mid)) => {
            if !lp_mid.is_finite() {
                return Ok(None);
            }
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
            return Ok(None);
        }
        Err(fatal) => return Err(fatal),
    }

    // Stage 4 (mid-kick) + Stage 5 (second half-drift).
    if is_diag {
        let inv_mass = &metric.inv_mass_diag[..dim];
        let mut nan_acc = 0.0_f64;
        for i in 0..dim {
            let g_mid = grad_new[i];
            let p2 = p_half[i] + k2 * g_mid;
            let q2 = theta_new[i] + half_h * inv_mass[i] * p2;
            p_half[i] = p2;
            theta_new[i] = q2;
            nan_acc += finite_zero(g_mid) + finite_zero(p2) + finite_zero(q2);
        }
        if !nan_acc.is_finite() {
            return Ok(None);
        }
    } else {
        let mut nan_acc = 0.0_f64;
        for i in 0..dim {
            let g_mid = grad_new[i];
            let p2 = p_half[i] + k2 * g_mid;
            p_half[i] = p2;
            nan_acc += finite_zero(g_mid) + finite_zero(p2);
        }
        if !nan_acc.is_finite() {
            return Ok(None);
        }
        metric.apply_inv_mass(p_half, vel);
        let mut nan_q = 0.0_f64;
        for i in 0..dim {
            let q2 = theta_new[i] + half_h * vel[i];
            theta_new[i] = q2;
            nan_q += finite_zero(q2);
        }
        if !nan_q.is_finite() {
            return Ok(None);
        }
    }

    // Stage 6 (endpoint eval) + Stage 7 (closing kick).
    match eval.log_density_grad_checked_caller(theta_new, grad_new) {
        Ok(EvalOutcome::Finite(lp_new)) => {
            if !lp_new.is_finite() {
                return Ok(None);
            }
            if !simd::affine_update_checked(p_half, grad_new, k1, p_new, true) {
                return Ok(None);
            }
            Ok(Some(lp_new))
        }
        Ok(EvalOutcome::OutsideSupport)
        | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => Ok(None),
        Err(fatal) => Err(fatal),
    }
}

/// Dispatch one symplectic step in-place according to `integrator`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn symplectic_step_in_place<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    grad: &[f64],
    metric: &LowRankDiagMetric,
    h: f64,
    integrator: SymplecticIntegrator,
    p_half: &mut [f64],
    vel: &mut [f64],
    theta_new: &mut [f64],
    grad_new: &mut [f64],
    p_new: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    match integrator {
        SymplecticIntegrator::Leapfrog => leapfrog_step_in_place(
            eval, theta, p, grad, metric, h, p_half, vel, theta_new, grad_new, p_new,
        ),
        SymplecticIntegrator::OmelyanMn2 => omelyan_mn2_step_in_place(
            eval, theta, p, grad, metric, h, p_half, vel, theta_new, grad_new, p_new,
        ),
    }
}

/// Heuristic initial step-size search (Hoffman & Gelman 2014, Algorithm 4).
#[allow(clippy::too_many_arguments)]
pub(super) fn find_reasonable_step_size<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    lp: f64,
    grad: &[f64],
    metric: &LowRankDiagMetric,
    integrator: SymplecticIntegrator,
    rng: &mut Substream,
    ws: &mut NutsWorkspace,
) -> Result<f64, OracleError> {
    metric.sample_momentum(rng, &mut ws.p0);
    let h0 = -lp + metric.kinetic_energy(&ws.p0);

    let mut eps = 1.0_f64;
    let first_log_accept = match symplectic_step_in_place(
        eval,
        theta,
        &ws.p0,
        grad,
        metric,
        eps,
        integrator,
        &mut ws.p_half,
        &mut ws.vel,
        &mut ws.theta_new,
        &mut ws.grad_new,
        &mut ws.p_new,
    )? {
        Some(lp1) => {
            let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
            h0 - h1
        }
        None => f64::NEG_INFINITY,
    };

    let target = -(2.0_f64.ln());
    let direction: f64 = if first_log_accept > target { 1.0 } else { -1.0 };

    for _ in 0..30 {
        let next_eps = if direction > 0.0 {
            eps * 2.0
        } else {
            eps * 0.5
        };
        if !(1e-6..=10.0).contains(&next_eps) {
            break;
        }
        eps = next_eps;
        let log_accept = match symplectic_step_in_place(
            eval,
            theta,
            &ws.p0,
            grad,
            metric,
            eps,
            integrator,
            &mut ws.p_half,
            &mut ws.vel,
            &mut ws.theta_new,
            &mut ws.grad_new,
            &mut ws.p_new,
        )? {
            Some(lp1) => {
                let h1 = -lp1 + metric.kinetic_energy(&ws.p_new);
                h0 - h1
            }
            None => f64::NEG_INFINITY,
        };
        if (direction > 0.0 && log_accept <= target) || (direction < 0.0 && log_accept >= target) {
            break;
        }
    }
    let max_init_eps = match integrator {
        SymplecticIntegrator::Leapfrog => 2.0,
        SymplecticIntegrator::OmelyanMn2 => 5.0,
    };
    Ok(eps.clamp(1e-5, max_init_eps))
}

/// Outcome of a single (optionally WALNUTS dyadic micro-stepped) symplectic macro-step.
pub(super) enum WalnutsStepOutcome {
    /// Accepted finite, time-reversible step with resulting `log_density`, selected
    /// dyadic halving level `halvings` (`2^halvings` micro-steps), and optional
    /// `k = 0` macro-step acceptance statistic (used for warmup dual averaging so `eps`
    /// adapts to the macro step size rather than blowing up when micro-stepping activates).
    Accepted {
        lp: f64,
        energy: Option<f64>,
        halvings: u8,
        macro_alpha: Option<f64>,
        log_ratio: f64,
    },
    /// Rejected by the WALNUTS backward coarser-level reversibility check:
    /// terminates subtree with zero weight (`valid = false`) for exact detailed balance
    /// and is counted separately from numerical divergences.
    ReversibilityRejected,
    /// Numerical divergence (non-finite state/gradient or outside support).
    Divergent,
}

/// Public diagnostic outcome for [`walnuts_step_probe`] (exact single-step involution testing).
#[derive(Clone, Debug, PartialEq)]
pub enum WalnutsProbeOutcome {
    /// Step accepted at dyadic halving level `halvings` (`2^halvings` micro-steps).
    Accepted {
        /// Resulting position `q'`.
        theta: Vec<f64>,
        /// Resulting momentum `p'`.
        p: Vec<f64>,
        /// Resulting log-density `log p(q')`.
        lp: f64,
        /// Selected dyadic halving level `k`.
        halvings: u8,
    },
    /// Step rejected by the exact backward coarser-level reversibility check (`j in 0..k`).
    ReversibilityRejected,
    /// Step diverged (non-finite state/gradient or outside support).
    Divergent,
}

/// Execute a single deterministic WALNUTS leapfrog macro-step (ignores `walnuts_randomized`) from `(theta, p)` with step size `h`,
/// returning the exact [`WalnutsProbeOutcome`] (used to verify exact involution/reversibility).
///
/// # Errors
/// Propagates any fatal [`OracleError`].
pub fn walnuts_step_probe<E: GradEvaluator>(
    eval: &mut E,
    theta: &[f64],
    p: &[f64],
    inv_mass: &[f64],
    h: f64,
    config: &NutsConfig,
) -> Result<WalnutsProbeOutcome, OracleError> {
    let dim = theta.len();
    let mut ws = NutsWorkspace::new(dim, 1);
    let mut grad = vec![0.0; dim];
    let lp0 = match eval.log_density_grad(theta, &mut grad)? {
        EvalOutcome::Finite(lp0) if lp0.is_finite() && grad.iter().all(|g| g.is_finite()) => lp0,
        _ => return Ok(WalnutsProbeOutcome::Divergent),
    };
    let metric = LowRankDiagMetric::diagonal(inv_mass);
    let h_start = -lp0 + metric.kinetic_energy(p);
    ws.start_from(|st_theta, st_p, st_grad, _| {
        st_theta.copy_from_slice(theta);
        st_p.copy_from_slice(p);
        st_grad.copy_from_slice(&grad);
        (lp0, h_start, 0.0)
    });
    let dst = ws.pool.alloc();
    let res =
        walnuts_leapfrog_step_with_h(eval, &metric, h, Some(h_start), config, None, dst, &mut ws)?;
    match res {
        WalnutsStepOutcome::Accepted { lp, halvings, .. } => {
            let out = WalnutsProbeOutcome::Accepted {
                theta: ws.pool.theta(dst).to_vec(),
                p: ws.pool.p(dst).to_vec(),
                lp,
                halvings,
            };
            ws.pool.release(dst);
            Ok(out)
        }
        WalnutsStepOutcome::ReversibilityRejected => {
            ws.pool.release(dst);
            Ok(WalnutsProbeOutcome::ReversibilityRejected)
        }
        WalnutsStepOutcome::Divergent => {
            ws.pool.release(dst);
            Ok(WalnutsProbeOutcome::Divergent)
        }
    }
}

pub(crate) use numenomics_kernels::walnuts::{walnuts_cap_halvings, walnuts_dyadic_steps};

/// Log probability of continuing past a coarse level. Work in log odds to
/// retain tiny probabilities even when the acceptance rounds to one.
pub(super) fn log_continue(error: f64, tolerance: f64) -> f64 {
    -log_add_exp(0.0, 6.0 * (tolerance.ln() - error.ln()))
}

/// Integrate one fixed level from the scratch state, in either time direction.
/// A failed trial has zero selection probability and leaves the input endpoint intact.
fn dyadic_trial<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    k: u8,
    compute_vel: bool,
    ws: &mut NutsWorkspace,
) -> Result<Option<(f64, f64)>, OracleError> {
    let steps = walnuts_dyadic_steps(k);
    let dt = h / f64::from(steps);
    let mut last_lp = f64::NEG_INFINITY;
    for _ in 0..steps {
        let Some(lp) = leapfrog_step_in_place(
            eval,
            &ws.walnuts_q,
            &ws.walnuts_p,
            &ws.walnuts_g,
            metric,
            dt,
            &mut ws.p_half,
            &mut ws.vel,
            &mut ws.walnuts_q_next,
            &mut ws.walnuts_g_next,
            &mut ws.walnuts_p_next,
        )?
        else {
            return Ok(None);
        };
        last_lp = lp;
        core::mem::swap(&mut ws.walnuts_q, &mut ws.walnuts_q_next);
        core::mem::swap(&mut ws.walnuts_p, &mut ws.walnuts_p_next);
        core::mem::swap(&mut ws.walnuts_g, &mut ws.walnuts_g_next);
    }
    let ke = if compute_vel {
        metric.apply_inv_mass(&ws.walnuts_p, &mut ws.vel_new);
        0.5 * simd::dot(&ws.walnuts_p, &ws.vel_new)
    } else {
        metric.kinetic_energy(&ws.walnuts_p)
    };
    let energy = -last_lp + ke;
    if !energy.is_finite() {
        return Ok(None);
    }
    Ok(Some((last_lp, energy)))
}

/// Use the deterministic selector when no level RNG is supplied. The selected
/// level's acceptance cancels by leapfrog reversibility, including the fallback.
#[cfg(test)]
pub(super) fn walnuts_leapfrog_step<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    config: &NutsConfig,
    level_rng: Option<&mut Substream>,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    let dst = ws.pool.alloc();
    let out = walnuts_leapfrog_step_with_h(eval, metric, h, None, config, level_rng, dst, ws)?;
    ws.pool.release(dst);
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn walnuts_leapfrog_step_with_h<E: GradEvaluator>(
    eval: &mut E,
    metric: &LowRankDiagMetric,
    h: f64,
    precomputed_start_h: Option<f64>,
    config: &NutsConfig,
    mut level_rng: Option<&mut Substream>,
    dst: OrbitId,
    ws: &mut NutsWorkspace,
) -> Result<WalnutsStepOutcome, OracleError> {
    let dim = ws.pool.dim;
    let store_vel = ws.pool.store_vel;
    // Fast path: WALNUTS disabled or k_max == 0 -> single configured symplectic macro-step
    // writing directly into the flat-slab `dst` slot with zero copies or swaps.
    if !config.enable_walnuts_microstep || config.walnuts_max_halvings == 0 {
        let (src_sl, dst_sl) = ws.pool.split_pair_mut(ws.start, dst);
        let (src_theta, src_rest) = src_sl.split_at(dim);
        let (src_p, src_rest) = src_rest.split_at(dim);
        let src_grad = &src_rest[..dim];
        let (dst_theta, dst_rest) = dst_sl.split_at_mut(dim);
        let (dst_p, dst_rest) = dst_rest.split_at_mut(dim);
        let dst_grad = &mut dst_rest[..dim];
        return Ok(
            match symplectic_step_in_place(
                eval,
                src_theta,
                src_p,
                src_grad,
                metric,
                h,
                config.integrator,
                &mut ws.p_half,
                &mut ws.vel,
                dst_theta,
                dst_grad,
                dst_p,
            )? {
                Some(lp1) => WalnutsStepOutcome::Accepted {
                    lp: lp1,
                    energy: None,
                    halvings: 0,
                    macro_alpha: None,
                    log_ratio: 0.0,
                },
                None => WalnutsStepOutcome::Divergent,
            },
        );
    }

    let tolerance = config.walnuts_delta_h;
    let k_max = walnuts_cap_halvings(config.walnuts_max_halvings);
    let h_start = precomputed_start_h.unwrap_or_else(|| {
        let m = ws.pool.meta(ws.start);
        -m.lp + metric.kinetic_energy(ws.pool.p(ws.start))
    });
    if !h_start.is_finite() {
        return Ok(WalnutsStepOutcome::Divergent);
    }
    let mut k0_alpha = 0.0;
    let mut log_forward = 0.0;
    for k in 0..=k_max {
        ws.subdivided |= k > 0;
        let u = if k < k_max {
            level_rng
                .as_deref_mut()
                .map(Substream::uniform_f64_half_open)
        } else {
            None
        };
        let (lp, h_end) = if k == 0 {
            // Zero-copy fast path for `k == 0` (1 step directly from `start` into flat-slab `dst`).
            let (src_sl, dst_sl) = ws.pool.split_pair_mut(ws.start, dst);
            let (src_theta, src_rest) = src_sl.split_at(dim);
            let (src_p, src_rest) = src_rest.split_at(dim);
            let src_grad = &src_rest[..dim];
            let (dst_theta, dst_rest) = dst_sl.split_at_mut(dim);
            let (dst_p, dst_rest) = dst_rest.split_at_mut(dim);
            let (dst_grad, dst_vel_rest) = dst_rest.split_at_mut(dim);
            let Some(lp0) = leapfrog_step_in_place(
                eval,
                src_theta,
                src_p,
                src_grad,
                metric,
                h,
                &mut ws.p_half,
                &mut ws.vel,
                dst_theta,
                dst_grad,
                dst_p,
            )?
            else {
                continue;
            };
            let ke = if store_vel {
                let dst_vel = &mut dst_vel_rest[..dim];
                metric.apply_inv_mass(dst_p, dst_vel);
                0.5 * simd::dot(dst_p, dst_vel)
            } else {
                metric.kinetic_energy(dst_p)
            };
            let e0 = -lp0 + ke;
            if !e0.is_finite() {
                continue;
            }
            (lp0, e0)
        } else {
            ws.ensure_walnuts_scratch(store_vel);
            ws.walnuts_q.copy_from_slice(ws.pool.theta(ws.start));
            ws.walnuts_p.copy_from_slice(ws.pool.p(ws.start));
            ws.walnuts_g.copy_from_slice(ws.pool.grad(ws.start));
            let Some(res) = dyadic_trial(eval, metric, h, k, store_vel, ws)? else {
                continue;
            };
            res
        };
        let error = (h_end - h_start).abs();
        if k == 0 {
            k0_alpha = (-error).exp();
        }
        if let Some(u) = u {
            if u >= 1.0 / (1.0 + (error / tolerance).powi(6)) {
                log_forward += log_continue(error, tolerance);
                continue;
            }
        } else if walnuts_should_continue_finer(
            usize::from(k),
            usize::from(k_max),
            error,
            tolerance,
        ) {
            continue;
        }
        if k > 0 {
            let (dst_theta, dst_p, dst_grad, dst_vel) = ws.pool.slot_mut(dst);
            dst_theta.copy_from_slice(&ws.walnuts_q);
            dst_p.copy_from_slice(&ws.walnuts_p);
            dst_grad.copy_from_slice(&ws.walnuts_g);
            if let Some(vel) = dst_vel {
                vel.copy_from_slice(&ws.vel_new);
            }
        }

        // Only coarser levels need a reverse trial. For k=0 the ratio is
        // exactly one and the entire step costs one gradient evaluation.
        let mut log_reverse = 0.0;
        for j in 0..k {
            ws.walnuts_q.copy_from_slice(ws.pool.theta(dst));
            ws.walnuts_p.copy_from_slice(ws.pool.p(dst));
            ws.walnuts_g.copy_from_slice(ws.pool.grad(dst));
            if let Some((_, energy)) = dyadic_trial(eval, metric, -h, j, false, ws)? {
                let reverse_error = (energy - h_end).abs();
                if level_rng.is_some() {
                    log_reverse += log_continue(reverse_error, tolerance);
                } else if walnuts_reverse_trial_rejects(reverse_error, tolerance) {
                    return Ok(WalnutsStepOutcome::ReversibilityRejected);
                }
            }
        }
        return Ok(WalnutsStepOutcome::Accepted {
            lp,
            energy: Some(h_end),
            halvings: k,
            macro_alpha: (k > 0).then_some(k0_alpha),
            log_ratio: log_reverse - log_forward,
        });
    }
    Ok(WalnutsStepOutcome::Divergent)
}
