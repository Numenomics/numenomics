//! Numenomics Cascade Phase 1: Frozen Geometry Plan & Bijective Flattening (`T_nc o T_aff o T_qtm`).
//!
//! Implements:
//! - Bounded typical-set scout (`STAGE_SCOUT`) with unit-equivariant coordinate scales
//! - Eval-capped black-box funnel non-centering (`FunnelTransform`, `STAGE_FUNNEL`) with
//!   Laplace-marginalized anchors, independent deep-neck location couplings, overflow-proof
//!   `logaddexp`/`sigmoid` scaling, and reverse-topological VJP adjoints
//! - Pulled-back multi-start L-BFGS charting (`STAGE_CHART`) with valley-barrier merging
//! - Unit-equivariant affine whitening (`AffineWhitening`, `STAGE_WHITEN`): dense SPD for
//!   `d <= 128` and diagonal whitening for `d > 128`, paired with multi-path Pathfinder
//!   typical-set starts and safe damped diagonal scale estimation
//! - Strictly isolated mode-centered ridge shear (`QuadraticShear`, `STAGE_QTM`) on post-affine
//!   `U_free` validated on held-out physical points
//! - Single-definition `FlattenedEvaluator<'a, E: GradEvaluator>`
//!
//! 100% WASM-clean (`std` only; zero OS threads, I/O, or `std::time`).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::cast_possible_truncation
)]

use faer::{Mat, Side};
use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, GradEvaluator, OracleDescriptor, OracleError,
};
use numenomics_core::rng::{PhaseDomain, Substream};
use serde::{Deserialize, Serialize};

use crate::math::{dot, log_add_exp};

// ============================================================================
// Disjoint Philox Counter-Lane Stage Tags (14 stages)
// ============================================================================

/// Stage 1: Bounded typical-set scout.
pub const STAGE_SCOUT: u32 = 1;
/// Stage 2: Black-box funnel scale & location discovery.
pub const STAGE_FUNNEL: u32 = 2;
/// Stage 3: Pulled-back L-BFGS charting.
pub const STAGE_CHART: u32 = 3;
/// Stage 4: Affine whitening / Lanczos DPLR probing.
pub const STAGE_WHITEN: u32 = 4;
/// Stage 5: Post-affine quadratic ridge shear fitting & validation.
pub const STAGE_QTM: u32 = 5;
/// Stage 6: Independent pilot routing gate (`M_gate = 128`).
pub const STAGE_GATE_PILOT: u32 = 6;
/// Stage 7: Route A fresh Tier-0 defensive IS production.
pub const STAGE_TIER0_PROD: u32 = 7;
/// Stage 8: Route B Tier-1 radial jet pilot.
pub const STAGE_TIER1_PILOT: u32 = 8;
/// Stage 9: Route B Tier-1 radial jet production.
pub const STAGE_TIER1_PROD: u32 = 9;
/// Stage 10: Route C tempered SMC pilot tuning.
pub const STAGE_SMC_PILOT: u32 = 10;
/// Stage 11: Route C tempered SMC fresh production.
pub const STAGE_SMC_PROD: u32 = 11;
/// Stage 12: Route D flattened NUTS chains.
pub const STAGE_NUTS: u32 = 12;
/// Stage 13: Optional split-half Warp-III / Meng-Wong evidence bridge.
pub const STAGE_BRIDGE: u32 = 13;
/// Stage 14: Dimension-independent basin audit (`dim <= 32`).
pub const STAGE_BASIN: u32 = 14;

/// Pack `(stage_tag, local_id)` into the disjoint `chain_id` counter lane of `Substream`,
/// keeping `root_seed` intact as the full 64-bit Philox key.
///
/// Injective on the domain `stage_tag < 2^12` (`0..4096`, upper 12 bits) and
/// `local_id < 2^20` (`0..1_048_576`, lower 20 bits). Asserts these bounds to
/// prevent silent counter-lane aliasing.
///
/// # Panics
/// Panics if `stage_tag >= 4096` or `local_id >= 1_048_576`.
#[inline]
#[must_use]
pub const fn stage_chain_id(stage_tag: u32, local_id: u32) -> u32 {
    assert!(
        stage_tag < (1 << 12),
        "stage_chain_id: stage_tag must be < 2^12 (4096)"
    );
    assert!(
        local_id < (1 << 20),
        "stage_chain_id: local_id must be < 2^20 (1048576)"
    );
    numenomics_kernels::stage::stage_chain_id(stage_tag, local_id)
}

/// 4-way unrolled dot product enabling ILP and SIMD vectorization for `n >= 32`,
/// falling back to exact sequential reduction for small vectors (`n < 32`).
#[inline]
#[must_use]
fn dot_fast(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 32 {
        return dot(&a[..n], &b[..n]);
    }
    let a = &a[..n];
    let b = &b[..n];
    let chunks = n / 4;
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in 0..chunks {
        let i = c * 4;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for i in (chunks * 4)..n {
        total += a[i] * b[i];
    }
    total
}

/// Overflow-proof logistic sigmoid `1 / (1 + exp(-x))`.
#[inline]
#[must_use]
pub(crate) fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ============================================================================
// Counting Wrapper for Eval Budgets
// ============================================================================

/// Lightweight evaluator wrapper tracking gradient/density evaluation counts and non-finite
/// domain rejections without altering `OracleError` propagation.
pub(crate) struct CountingEval<'a, E> {
    pub(crate) inner: &'a mut E,
    pub(crate) eval_count: usize,
    pub(crate) n_nonfinite: usize,
}

impl<'a, E: GradEvaluator> CountingEval<'a, E> {
    pub(crate) fn new(inner: &'a mut E) -> Self {
        Self {
            inner,
            eval_count: 0,
            n_nonfinite: 0,
        }
    }

    pub(crate) fn eval_grad(
        &mut self,
        theta: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if !theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self.inner.log_density_grad(theta, grad_out) {
            Ok(EvalOutcome::Finite(lp)) => {
                if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                    Ok(EvalOutcome::Finite(lp))
                } else {
                    self.n_nonfinite += 1;
                    Ok(EvalOutcome::OutsideSupport)
                }
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Err(e) => Err(e),
        }
    }

    pub(crate) fn eval_lp(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self.inner.log_density(theta) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => Ok(EvalOutcome::Finite(lp)),
            Ok(EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(e) => Err(e),
        }
    }
}

// ============================================================================
// T_nc: Black-Box Funnel Non-Centering Transform
// ============================================================================

/// Recovered scale + location coupling for a single funnel child coordinate `i`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunnelChild {
    /// Child coordinate index `i`.
    pub child_idx: usize,
    /// Scale-parent coordinate index `k = p(i)`.
    pub parent_idx: usize,
    /// Fitted exponential scale exponent `alpha_i` in `P_ii(theta_k) ~ A_i * exp(-2 alpha_i theta_k) + B_i`.
    pub alpha: f64,
    /// Laplace-marginalized anchor `c_k` for parent `k`.
    pub anchor_c: f64,
    /// `log(A_i)` from physical-unit precision fit (`A_i > 0`).
    pub log_a: f64,
    /// Optional `log(B_i)` when `B_i > 0`; `None` takes the exact `B_i = 0` branch.
    pub log_b: Option<f64>,
    /// Fitted `R^2` in log-precision space.
    pub fit_r2: f64,
    /// Conditional location anchor `m_i`.
    pub loc_offset: f64,
    /// Admitted deep-neck location couplings `(parent_a, w_ia, theta_a_star)` with `a in R \ {p(i)}`.
    pub loc_parents: Vec<(usize, f64, f64)>,
}

impl FunnelChild {
    /// Overflow-proof `(log_sigma_i(theta_k), d/d(theta_k) log_sigma_i(theta_k))`.
    #[inline]
    #[must_use]
    pub fn log_sigma_and_deriv(&self, theta_k: f64) -> (f64, f64) {
        match self.log_b {
            None => (self.alpha * (theta_k - self.anchor_c), self.alpha),
            Some(log_b) => {
                let num = log_add_exp(self.log_a - 2.0 * self.alpha * self.anchor_c, log_b);
                let den = log_add_exp(self.log_a - 2.0 * self.alpha * theta_k, log_b);
                let log_sig = 0.5 * (num - den);
                let d_log_sig =
                    self.alpha * sigmoid(self.log_a - log_b - 2.0 * self.alpha * theta_k);
                (log_sig, d_log_sig)
            }
        }
    }

    /// Validate numerical finiteness of this child's scale and location parameters.
    fn validate_params(&self) -> Result<(), String> {
        let c = self.child_idx;
        if !self.alpha.is_finite() {
            return Err(format!(
                "funnel child {c} has non-finite alpha {}",
                self.alpha
            ));
        }
        if !self.anchor_c.is_finite() {
            return Err(format!(
                "funnel child {c} has non-finite anchor_c {}",
                self.anchor_c
            ));
        }
        if !self.log_a.is_finite() {
            return Err(format!(
                "funnel child {c} has non-finite log_a {}",
                self.log_a
            ));
        }
        if let Some(lb) = self.log_b
            && !lb.is_finite()
        {
            return Err(format!("funnel child {c} has non-finite log_b {lb}"));
        }
        if !self.fit_r2.is_finite() {
            return Err(format!(
                "funnel child {c} has non-finite fit_r2 {}",
                self.fit_r2
            ));
        }
        if !self.loc_offset.is_finite() {
            return Err(format!(
                "funnel child {c} has non-finite loc_offset {}",
                self.loc_offset
            ));
        }
        Ok(())
    }
}

/// Frozen lower-triangular funnel non-centering bijection `T_nc: u -> theta`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunnelTransform {
    /// Ambient dimension `d`.
    pub dim: usize,
    /// Topological evaluation order with all `R = {0..d} \ C` strictly before `C`.
    pub order: Vec<usize>,
    /// Recovered funnel children (indexed by position in `children`).
    pub children: Vec<FunnelChild>,
    /// Lookup table `child_slot[i] = Some(idx)` if `i in C`, else `None`.
    child_slot: Vec<Option<usize>>,
}

impl FunnelTransform {
    /// Identity funnel transform (no scale couplings).
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            order: (0..dim).collect(),
            children: Vec::new(),
            child_slot: vec![None; dim],
        }
    }

    /// Construct and validate a `FunnelTransform` from explicit topological `order` and `children`.
    ///
    /// # Panics
    /// Panics if any structural DAG, permutation, location-parent, or finiteness invariant
    /// checked by [`Self::validate`] is violated. Use [`Self::try_from_parts`] for fallible
    /// construction.
    #[must_use]
    pub fn from_parts(dim: usize, order: Vec<usize>, children: Vec<FunnelChild>) -> Self {
        Self::try_from_parts(dim, order, children)
            .unwrap_or_else(|e| panic!("FunnelTransform::from_parts invariant violation: {e}"))
    }

    /// Construct and validate a `FunnelTransform` from explicit topological `order` and `children`.
    ///
    /// # Errors
    /// Returns an error message describing the first violated structural or numerical invariant.
    pub fn try_from_parts(
        dim: usize,
        order: Vec<usize>,
        children: Vec<FunnelChild>,
    ) -> Result<Self, String> {
        let mut child_slot = vec![None; dim];
        for (slot, ch) in children.iter().enumerate() {
            if ch.child_idx >= dim {
                return Err(format!(
                    "funnel child index {} out of bounds for dim {}",
                    ch.child_idx, dim
                ));
            }
            if child_slot[ch.child_idx].is_some() {
                return Err(format!("duplicate funnel child index {}", ch.child_idx));
            }
            child_slot[ch.child_idx] = Some(slot);
        }
        let tf = Self {
            dim,
            order,
            children,
            child_slot,
        };
        tf.validate()?;
        Ok(tf)
    }

    fn order_positions(&self) -> Result<Vec<usize>, String> {
        let d = self.dim;
        if self.order.len() != d {
            return Err(format!(
                "funnel order length {} does not match dim {d}",
                self.order.len()
            ));
        }
        let mut pos = vec![usize::MAX; d];
        for (p, &idx) in self.order.iter().enumerate() {
            if idx >= d {
                return Err(format!(
                    "funnel order entry {idx} at position {p} out of bounds for dim {d}"
                ));
            }
            if pos[idx] != usize::MAX {
                return Err(format!("duplicate coordinate {idx} in funnel order"));
            }
            pos[idx] = p;
        }
        Ok(pos)
    }

    /// Validate all structural and numerical invariants required for exact bijectivity,
    /// triangular Jacobian determinant, and reverse-topological VJP correctness.
    ///
    /// Checks:
    /// - `order.len() == dim` and `order` is a permutation of `0..dim`;
    /// - every child has `child_idx < dim`, `parent_idx < dim`, `child_idx != parent_idx`,
    ///   unique `child_idx`, and `parent_idx` strictly preceding `child_idx` in `order`;
    /// - `child_slot` matches `children`;
    /// - all scale/location parameters are finite (`log_a` finite so `A > 0`, `log_b` either `None`
    ///   for `B = 0` or `Some(lb)` with finite `lb` so `B > 0`, plus finite `alpha`, `anchor_c`,
    ///   `fit_r2`, `loc_offset`);
    /// - every location parent `(loc_idx, w, a_star)` has `loc_idx < dim`, finite `w` and
    ///   `a_star`, `loc_idx` not a scale child, `loc_idx != parent_idx`, and `loc_idx` strictly
    ///   preceding `child_idx` in `order`;
    /// - all non-child coordinates `R = {0..dim} \ C` strictly precede all children `C` in `order`.
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        let pos = self.order_positions()?;
        if self.child_slot.len() != d {
            return Err(format!(
                "funnel child_slot length {} does not match dim {d}",
                self.child_slot.len()
            ));
        }

        let mut is_child = vec![false; d];
        for (slot, ch) in self.children.iter().enumerate() {
            let (c, p) = (ch.child_idx, ch.parent_idx);
            if c >= d {
                return Err(format!("funnel child index {c} out of bounds for dim {d}"));
            }
            if p >= d {
                return Err(format!(
                    "funnel parent index {p} for child {c} out of bounds for dim {d}"
                ));
            }
            if c == p {
                return Err(format!("funnel child {c} has self-loop parent {p}"));
            }
            if is_child[c] {
                return Err(format!("duplicate funnel child index {c}"));
            }
            is_child[c] = true;
            if self.child_slot[c] != Some(slot) {
                return Err(format!(
                    "funnel child_slot[{c}] = {:?} does not match slot Some({slot})",
                    self.child_slot[c]
                ));
            }
            if pos[p] >= pos[c] {
                return Err(format!(
                    "funnel scale parent {p} (pos {}) does not strictly precede child {c} (pos {})",
                    pos[p], pos[c]
                ));
            }
            ch.validate_params()?;
        }

        for (i, &flag) in is_child.iter().enumerate() {
            if !flag && self.child_slot[i].is_some() {
                return Err(format!(
                    "funnel child_slot[{i}] is {:?} for non-child coordinate",
                    self.child_slot[i]
                ));
            }
        }

        for ch in &self.children {
            let c = ch.child_idx;
            for &(a, w, a_star) in &ch.loc_parents {
                if a >= d {
                    return Err(format!(
                        "funnel child {c} has location parent {a} out of bounds for dim {d}"
                    ));
                }
                if !w.is_finite() {
                    return Err(format!(
                        "funnel child {c} has non-finite location weight {w} for parent {a}"
                    ));
                }
                if !a_star.is_finite() {
                    return Err(format!(
                        "funnel child {c} has non-finite location anchor {a_star} for parent {a}"
                    ));
                }
                if is_child[a] {
                    return Err(format!(
                        "funnel child {c} has location parent {a} which is itself a scale child"
                    ));
                }
                if a == ch.parent_idx {
                    return Err(format!(
                        "funnel child {c} has location parent {a} equal to scale parent"
                    ));
                }
                if pos[a] >= pos[c] {
                    return Err(format!(
                        "funnel child {c} location parent {a} (pos {}) does not strictly precede child (pos {})",
                        pos[a], pos[c]
                    ));
                }
            }
        }

        let mut first_child: Option<usize> = None;
        for &i in &self.order {
            match (is_child[i], first_child) {
                (true, None) => first_child = Some(i),
                (false, Some(c)) => {
                    return Err(format!(
                        "funnel order places non-child coordinate {i} after scale child {c}"
                    ));
                }
                _ => {}
            }
        }

        Ok(())
    }

    /// Returns `true` if no funnel children were recovered.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.children.is_empty()
    }

    /// Set of coordinates involved in any scale or location coupling (`C U P_scale U P_loc`).
    #[must_use]
    pub fn coupled_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.dim];
        for ch in &self.children {
            mask[ch.child_idx] = true;
            mask[ch.parent_idx] = true;
            for &(a, _, _) in &ch.loc_parents {
                mask[a] = true;
            }
        }
        mask
    }

    /// Forward map `u -> (theta, log|det DT_nc(u)|)`.
    #[must_use]
    pub fn forward(&self, u: &[f64]) -> (Vec<f64>, f64) {
        if self.is_identity() {
            return (u.to_vec(), 0.0);
        }
        let mut theta = u.to_vec();
        let mut log_det = 0.0;
        for &i in &self.order {
            if let Some(slot) = self.child_slot[i] {
                let ch = &self.children[slot];
                let theta_k = theta[ch.parent_idx];
                let (log_sig, _) = ch.log_sigma_and_deriv(theta_k);
                let sig = log_sig.exp();
                let mut mu_hat = ch.loc_offset;
                for &(a, w, a_star) in &ch.loc_parents {
                    mu_hat += w * (theta[a] - a_star);
                }
                theta[i] = mu_hat + sig * u[i];
                log_det += log_sig;
            }
        }
        (theta, log_det)
    }

    /// Exact inverse map `theta -> u = T_nc^{-1}(theta)`.
    #[must_use]
    pub fn inverse(&self, theta: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return theta.to_vec();
        }
        let mut u = theta.to_vec();
        for ch in &self.children {
            let theta_k = theta[ch.parent_idx];
            let (log_sig, _) = ch.log_sigma_and_deriv(theta_k);
            let mut mu_hat = ch.loc_offset;
            for &(a, w, a_star) in &ch.loc_parents {
                mu_hat += w * (theta[a] - a_star);
            }
            u[ch.child_idx] = (theta[ch.child_idx] - mu_hat) * (-log_sig).exp();
        }
        u
    }

    /// Forward map `u -> theta` in-place, caching `(sig, d_log_sig)` per child for zero-recompute VJP.
    pub fn forward_into(
        &self,
        u: &[f64],
        theta_out: &mut [f64],
        sig_cache: &mut Vec<(f64, f64)>,
    ) -> f64 {
        theta_out.copy_from_slice(u);
        if self.is_identity() {
            return 0.0;
        }
        if sig_cache.len() < self.children.len() {
            sig_cache.resize(self.children.len(), (1.0, 0.0));
        }
        let mut log_det = 0.0;
        for &i in &self.order {
            if let Some(slot) = self.child_slot[i] {
                let ch = &self.children[slot];
                let theta_k = theta_out[ch.parent_idx];
                let (log_sig, d_log_sig) = ch.log_sigma_and_deriv(theta_k);
                let sig = log_sig.exp();
                sig_cache[slot] = (sig, d_log_sig);
                let mut mu_hat = ch.loc_offset;
                for &(a, w, a_star) in &ch.loc_parents {
                    mu_hat += w * (theta_out[a] - a_star);
                }
                theta_out[i] = mu_hat + sig * u[i];
                log_det += log_sig;
            }
        }
        log_det
    }

    /// Reverse-topological VJP adjoint in-place using cached `(sig, d_log_sig)` from [`Self::forward_into`].
    pub fn vjp_with_jacobian_cached_into(
        &self,
        u: &[f64],
        g_theta: &[f64],
        sig_cache: &[(f64, f64)],
        adj: &mut [f64],
        g_u_out: &mut [f64],
    ) {
        if self.is_identity() {
            g_u_out.copy_from_slice(g_theta);
            return;
        }
        adj.copy_from_slice(g_theta);
        for &i in self.order.iter().rev() {
            if let Some(slot) = self.child_slot[i] {
                let ch = &self.children[slot];
                let (sig, d_log_sig) = sig_cache[slot];
                let adj_i = adj[i];
                g_u_out[i] = adj_i * sig;
                adj[ch.parent_idx] += adj_i * (d_log_sig * sig * u[i]) + d_log_sig;
                for &(a, w, _) in &ch.loc_parents {
                    adj[a] += adj_i * w;
                }
            } else {
                g_u_out[i] = adj[i];
            }
        }
    }

    /// Reverse-topological VJP adjoint: given `(u, theta = T_nc(u), g_theta = grad_theta l_u)`,
    /// computes `g_u = DT_nc(u)^T g_theta + grad_u log|det DT_nc(u)|`.
    #[must_use]
    pub fn vjp_with_jacobian(&self, u: &[f64], theta: &[f64], g_theta: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return g_theta.to_vec();
        }
        let mut adj = g_theta.to_vec();
        let mut g_u = vec![0.0; self.dim];
        for &i in self.order.iter().rev() {
            if let Some(slot) = self.child_slot[i] {
                let ch = &self.children[slot];
                let theta_k = theta[ch.parent_idx];
                let (log_sig, d_log_sig) = ch.log_sigma_and_deriv(theta_k);
                let sig = log_sig.exp();
                let adj_i = adj[i];
                g_u[i] = adj_i * sig;
                // d(theta_i)/d(theta_k) = (d log_sig / d theta_k) * sig * u_i
                // plus Jacobian gradient d(log_sig)/d(theta_k).
                adj[ch.parent_idx] += adj_i * (d_log_sig * sig * u[i]) + d_log_sig;
                for &(a, w, _) in &ch.loc_parents {
                    adj[a] += adj_i * w;
                }
            } else {
                g_u[i] = adj[i];
            }
        }
        g_u
    }
}

/// Fit a strictly triangular, coordinate-order-invariant 1-level [`FunnelTransform`]
/// directly from warmup draws and gradients (`pos_hist`, `grad_hist`) at zero extra
/// oracle evaluations.
///
/// Requires `pos_hist.len() >= 48`, `pos_hist.len() == grad_hist.len()`, and `dim >= 2`.
/// Uses Fisher-coherent agreement between `y_pos_i = ln(x_i^2 + 1e-4)` and
/// `y_grad_i = -ln((g_i * sd_i)^2 + 1e-4)` to eliminate false positives on curved ridges
/// and correlated Gaussians.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
#[must_use]
pub fn fit_funnel_from_warmup_draws(
    pos_hist: &[Vec<f64>],
    grad_hist: &[Vec<f64>],
    dim: usize,
) -> FunnelTransform {
    const MIN_DRAWS: usize = 48;
    const R2_MIN: f64 = 0.08;
    const R2_FULL: f64 = 0.30;
    const W_CAP: f64 = 0.45;
    const W_MIN: f64 = 0.05;
    const LOG_FLOOR: f64 = 1e-4;

    if dim < 2 || pos_hist.len() < MIN_DRAWS || pos_hist.len() != grad_hist.len() {
        return FunnelTransform::identity(dim);
    }

    let valid_rows: Vec<usize> = pos_hist
        .iter()
        .zip(grad_hist.iter())
        .enumerate()
        .filter_map(|(idx, (q, g))| {
            if q.len() == dim
                && g.len() == dim
                && q.iter().all(|v| v.is_finite())
                && g.iter().all(|v| v.is_finite())
            {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    let n = valid_rows.len();
    if n < MIN_DRAWS {
        return FunnelTransform::identity(dim);
    }
    let inv_n = 1.0 / (n as f64);

    // Precompute per-coordinate means, standard deviations, centered columns q_c,
    // centered y_pos = ln(x^2 + 1e-4), and centered y_grad = -ln((g * sd)^2 + 1e-4).
    let mut mean_q = vec![0.0_f64; dim];
    let mut sd_q = vec![0.0_f64; dim];
    let mut active = vec![false; dim];
    let mut q_c = vec![0.0_f64; dim * n];
    let mut yp_c = vec![0.0_f64; dim * n];
    let mut yg_c = vec![0.0_f64; dim * n];
    let mut ss_q = vec![0.0_f64; dim];
    let mut ss_yp = vec![0.0_f64; dim];
    let mut ss_yg = vec![0.0_f64; dim];

    for i in 0..dim {
        let mut sum = 0.0_f64;
        for &r in &valid_rows {
            sum += pos_hist[r][i];
        }
        let mu = sum * inv_n;
        mean_q[i] = mu;

        let base = i * n;
        let mut ssq = 0.0_f64;
        for (t, &r) in valid_rows.iter().enumerate() {
            let d_val = pos_hist[r][i] - mu;
            q_c[base + t] = d_val;
            ssq += d_val * d_val;
        }
        let sd = (ssq * inv_n).sqrt();
        if !sd.is_finite() || sd <= 1e-12 || ssq <= 1e-24 {
            continue;
        }
        sd_q[i] = sd;
        ss_q[i] = ssq;
        let inv_sd = 1.0 / sd;

        let mut sum_yp = 0.0_f64;
        let mut sum_yg = 0.0_f64;
        for (t, &r) in valid_rows.iter().enumerate() {
            let x = q_c[base + t] * inv_sd;
            let yp = (x * x + LOG_FLOOR).ln();
            let gs = grad_hist[r][i] * sd;
            let yg = -(gs * gs + LOG_FLOOR).ln();
            yp_c[base + t] = yp;
            yg_c[base + t] = yg;
            sum_yp += yp;
            sum_yg += yg;
        }
        let mean_yp = sum_yp * inv_n;
        let mean_yg = sum_yg * inv_n;
        let mut s_yp = 0.0_f64;
        let mut s_yg = 0.0_f64;
        for t in 0..n {
            let dp = yp_c[base + t] - mean_yp;
            let dg = yg_c[base + t] - mean_yg;
            yp_c[base + t] = dp;
            yg_c[base + t] = dg;
            s_yp += dp * dp;
            s_yg += dg * dg;
        }
        if s_yp.is_finite() && s_yp > 1e-24 && s_yg.is_finite() && s_yg > 1e-24 {
            ss_yp[i] = s_yp;
            ss_yg[i] = s_yg;
            active[i] = true;
        }
    }

    // Discover Fisher-coherent candidate edges (j -> i).
    let mut outgoing = vec![0.0_f64; dim];
    let mut incoming = vec![0.0_f64; dim];
    let mut edges_from: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); dim];
    let mut edges_to: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); dim];
    let mut has_any_edge = false;

    for j in 0..dim {
        if !active[j] {
            continue;
        }
        let qj = &q_c[j * n..(j + 1) * n];
        let ss_qj = ss_q[j];
        for i in 0..dim {
            if i == j || !active[i] {
                continue;
            }
            let ypi = &yp_c[i * n..(i + 1) * n];
            let cov_pos = dot_fast(qj, ypi);
            let r2_pos = (cov_pos * cov_pos) / (ss_qj * ss_yp[i]);
            if !r2_pos.is_finite() || r2_pos < R2_MIN {
                continue;
            }

            let ygi = &yg_c[i * n..(i + 1) * n];
            let cov_grad = dot_fast(qj, ygi);
            if cov_pos * cov_grad <= 0.0 {
                continue;
            }
            let r2_grad = (cov_grad * cov_grad) / (ss_qj * ss_yg[i]);
            if !r2_grad.is_finite() || r2_grad < R2_MIN {
                continue;
            }

            let r2_eff = r2_pos.min(r2_grad);
            let b_pos = cov_pos / ss_qj;
            let b_grad = cov_grad / ss_qj;
            let w_raw = 0.25 * (b_pos + b_grad);
            let shrink = ((r2_eff - R2_MIN) / (R2_FULL - R2_MIN)).clamp(0.0, 1.0);
            let w = (shrink * w_raw).clamp(-W_CAP, W_CAP);

            outgoing[j] += r2_eff;
            incoming[i] += r2_eff;

            if w.is_finite() && w.abs() >= W_MIN {
                edges_from[j].push((i, r2_eff, w));
                edges_to[i].push((j, r2_eff, w));
                has_any_edge = true;
            }
        }
    }

    if !has_any_edge {
        return FunnelTransform::identity(dim);
    }

    // Coordinate-order-invariant ranking by net outgoing excess R^2.
    let mut net_score = vec![0.0_f64; dim];
    let mut ranked_parents: Vec<usize> = Vec::new();
    for j in 0..dim {
        net_score[j] = outgoing[j] - incoming[j];
        if net_score[j] > 0.0 && !edges_from[j].is_empty() {
            ranked_parents.push(j);
        }
    }
    if ranked_parents.is_empty() {
        return FunnelTransform::identity(dim);
    }
    ranked_parents.sort_by(|&a, &b| {
        net_score[b]
            .total_cmp(&net_score[a])
            .then_with(|| outgoing[b].total_cmp(&outgoing[a]))
            .then_with(|| a.cmp(&b))
    });

    // Strictly 1-level DAG parent selection: no parent can also be a child.
    let mut is_parent = vec![false; dim];
    for &j in &ranked_parents {
        let claimed_by_parent = edges_to[j].iter().any(|&(p, _, _)| is_parent[p]);
        if !claimed_by_parent {
            is_parent[j] = true;
        }
    }

    // Assign each non-parent child to its single strongest selected parent.
    let mut children: Vec<FunnelChild> = Vec::new();
    let mut is_child = vec![false; dim];
    for i in 0..dim {
        if is_parent[i] {
            continue;
        }
        let mut best: Option<(usize, f64, f64)> = None;
        for &(j, r2_eff, w) in &edges_to[i] {
            if !is_parent[j] {
                continue;
            }
            let replace = match best {
                None => true,
                Some((bj, br2, _)) => r2_eff
                    .total_cmp(&br2)
                    .then_with(|| net_score[j].total_cmp(&net_score[bj]))
                    .then_with(|| bj.cmp(&j))
                    .is_gt(),
            };
            if replace {
                best = Some((j, r2_eff, w));
            }
        }
        if let Some((parent_idx, r2_eff, w)) = best {
            is_child[i] = true;
            children.push(FunnelChild {
                child_idx: i,
                parent_idx,
                alpha: w,
                anchor_c: mean_q[parent_idx],
                log_a: 0.0,
                log_b: None,
                fit_r2: r2_eff,
                loc_offset: mean_q[i],
                loc_parents: Vec::new(),
            });
        }
    }

    if children.is_empty() {
        return FunnelTransform::identity(dim);
    }

    // Topological order: all non-children (roots / parents) strictly before all children.
    let mut order = Vec::with_capacity(dim);
    for (i, &child_flag) in is_child.iter().enumerate() {
        if !child_flag {
            order.push(i);
        }
    }
    for (i, &child_flag) in is_child.iter().enumerate() {
        if child_flag {
            order.push(i);
        }
    }

    FunnelTransform::from_parts(dim, order, children)
}

// ============================================================================
// T_aff: Affine Whitening (Dense SPD for d <= 128, Diagonal for d > 128)
// ============================================================================

/// Representation of the linear whitening operator `S` in `u = shift + S w`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AffineOperator {
    /// Identity `u = w` (used when `K > 1` under the Single Coordinate Contract).
    Identity,
    /// Positive diagonal scaling `S = diag(scale)`.
    Diagonal {
        /// Positive per-coordinate scale `D^{-1/2}`.
        scale: Vec<f64>,
        /// `sum_j ln(scale_j)`.
        log_det: f64,
    },
    /// Symmetric SPD dense square-root `S = V Lambda^{-1/2} V^T` (row-major `d x d`).
    DenseSpd {
        /// Row-major `d x d` symmetric factor `S`.
        s_mat: Vec<f64>,
        /// Row-major `d x d` symmetric inverse `S^{-1}`.
        s_inv: Vec<f64>,
        /// Exact `log|det S|`.
        log_det: f64,
    },
    /// Diagonal-Plus-Low-Rank (DPLR) operator for `d > 128`:
    /// `S = D^{-1/2} [ b^{-1/2} I + V_k (Lambda_k^{-1/2} - b^{-1/2} I_k) V_k^T ]`.
    Dplr {
        /// Positive diagonal scales `d_inv_sqrt = D^{-1/2}` (length `d`).
        d_inv_sqrt: Vec<f64>,
        /// Bulk precision `b > 0`.
        bulk: f64,
        /// Retained Ritz eigenvalues `lambda_k` (length `k`).
        ritz_vals: Vec<f64>,
        /// Retained Ritz vectors `V_k` flattened row-major (`k * d`, vector `j` at `j*d..(j+1)*d`).
        ritz_vecs: Vec<f64>,
        /// Exact `k x k` Gram-corrected `log|det S|`.
        log_det: f64,
        /// Precomputed `k x k` row-major symmetric Woodbury kernel `W = M_k^{-1} Delta`,
        /// where `M_k = b^{-1/2} I_k + Delta (V_k^T V_k)` and
        /// `Delta = diag(lambda_j^{-1/2} - b^{-1/2})`.
        /// If empty (e.g., deserialized from a legacy payload), computed on demand.
        #[serde(default)]
        woodbury_k: Vec<f64>,
    },
}

/// Scaled partial-pivoting Gaussian elimination solving `A W = B` for `k x k` matrices
/// while accumulating exact `log|det A|`.
fn solve_dplr_mk_system(
    k: usize,
    a: &mut [f64],
    b: &mut [f64],
    row_scale: &mut [f64],
) -> Result<(Vec<f64>, f64), String> {
    let mut log_abs_det = 0.0_f64;
    for col in 0..k {
        let mut pivot_row = col;
        let mut best_score = 0.0_f64;
        for row in col..k {
            let entry = a[row * k + col];
            if !entry.is_finite() {
                return Err(format!(
                    "DPLR M_k elimination produced non-finite entry at ({row}, {col})"
                ));
            }
            let score = entry.abs() / row_scale[row];
            if score > best_score {
                best_score = score;
                pivot_row = row;
            }
        }
        let pivot = a[pivot_row * k + col];
        let pivot_abs = pivot.abs();
        if !pivot_abs.is_finite() || pivot_abs <= 1e-13 * row_scale[pivot_row] {
            return Err(format!(
                "DPLR Gram-corrected matrix M_k is singular or ill-conditioned at pivot {col} (|pivot|={pivot_abs:.3e})"
            ));
        }
        if pivot_row != col {
            for j in col..k {
                a.swap(col * k + j, pivot_row * k + j);
            }
            for j in 0..k {
                b.swap(col * k + j, pivot_row * k + j);
            }
            row_scale.swap(col, pivot_row);
        }
        log_abs_det += pivot_abs.ln();
        let inv_pivot = pivot.recip();
        for row in (col + 1)..k {
            let factor = a[row * k + col] * inv_pivot;
            if factor == 0.0 {
                continue;
            }
            a[row * k + col] = 0.0;
            for j in (col + 1)..k {
                a[row * k + j] -= factor * a[col * k + j];
            }
            for j in 0..k {
                b[row * k + j] -= factor * b[col * k + j];
            }
        }
    }

    let mut w = vec![0.0_f64; k * k];
    for row in (0..k).rev() {
        let inv_diag = a[row * k + row].recip();
        for rhs_col in 0..k {
            let mut sum = b[row * k + rhs_col];
            for j in (row + 1)..k {
                sum -= a[row * k + j] * w[j * k + rhs_col];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return Err("DPLR Woodbury matrix contains non-finite entry".to_string());
            }
            w[row * k + rhs_col] = val;
        }
    }

    // Symmetrize W = M_k^{-1} Delta (exact identity: M_k Delta = Delta M_k^T => W^T = W).
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = f64::midpoint(w[i * k + j], w[j * k + i]);
            w[i * k + j] = avg;
            w[j * k + i] = avg;
        }
    }
    if !log_abs_det.is_finite() {
        return Err("DPLR log|det M_k| is non-finite".to_string());
    }
    Ok((w, log_abs_det))
}

/// Compute the exact `k x k` symmetric Woodbury kernel `W = M_k^{-1} Delta` (row-major)
/// and `log|det M_k|` for a DPLR operator `A = beta I + V Delta V^T`, where
/// `beta = bulk^{-1/2}`, `Delta = diag(ritz_vals_j^{-1/2} - beta)`, and
/// `M_k = beta I_k + Delta (V^T V)`.
///
/// Rejects singular or ill-conditioned `M_k` so callers can cleanly fall back to diagonal.
fn compute_dplr_woodbury(
    d: usize,
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    if !bulk.is_finite() || bulk <= 0.0 {
        return Err(format!(
            "DPLR bulk precision must be finite and > 0, got {bulk}"
        ));
    }
    let k = ritz_vals.len();
    if ritz_vecs.len() != k.saturating_mul(d) {
        return Err(format!(
            "DPLR ritz_vecs length {} does not match k * d ({} * {})",
            ritz_vecs.len(),
            k,
            d
        ));
    }
    for (j, &rv) in ritz_vals.iter().enumerate() {
        if !rv.is_finite() || rv <= 0.0 {
            return Err(format!(
                "DPLR ritz_vals[{j}] must be finite and > 0, got {rv}"
            ));
        }
    }
    if !ritz_vecs.iter().all(|v| v.is_finite()) {
        return Err("DPLR ritz_vecs contains non-finite entry".to_string());
    }
    let beta = bulk.sqrt().recip();
    if !beta.is_finite() || beta <= 0.0 {
        return Err(format!("DPLR beta = bulk^(-1/2) is invalid ({beta})"));
    }
    if k == 0 {
        return Ok((Vec::new(), 0.0));
    }

    let delta: Vec<f64> = ritz_vals
        .iter()
        .map(|&lam| lam.sqrt().recip() - beta)
        .collect();

    let mut gram = vec![0.0_f64; k * k];
    for i in 0..k {
        let vi = &ritz_vecs[i * d..(i + 1) * d];
        for j in i..k {
            let vj = &ritz_vecs[j * d..(j + 1) * d];
            let gij = dot_fast(vi, vj);
            if !gij.is_finite() {
                return Err(format!("DPLR Gram entry ({i}, {j}) is non-finite"));
            }
            gram[i * k + j] = gij;
            gram[j * k + i] = gij;
        }
    }

    let mut a = vec![0.0_f64; k * k];
    let mut b = vec![0.0_f64; k * k];
    let mut row_scale = vec![beta; k];
    for i in 0..k {
        let mut rmax = beta;
        for j in 0..k {
            let val = delta[i] * gram[i * k + j] + if i == j { beta } else { 0.0 };
            a[i * k + j] = val;
            rmax = rmax.max(val.abs());
        }
        row_scale[i] = rmax;
        b[i * k + i] = delta[i];
    }

    solve_dplr_mk_system(k, &mut a, &mut b, &mut row_scale)
}

/// Compute `(woodbury_k, log_det)` for a full DPLR operator `S = D^{-1/2} (beta I + V Delta V^T)`.
#[allow(clippy::cast_precision_loss)]
fn compute_dplr_woodbury_and_log_det(
    d_inv_sqrt: &[f64],
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
) -> Result<(Vec<f64>, f64), String> {
    let d = d_inv_sqrt.len();
    for (i, &di) in d_inv_sqrt.iter().enumerate() {
        if !di.is_finite() || di <= 0.0 {
            return Err(format!(
                "DPLR d_inv_sqrt[{i}] must be finite and > 0, got {di}"
            ));
        }
    }
    let (woodbury_k, log_abs_det_mk) = compute_dplr_woodbury(d, bulk, ritz_vals, ritz_vecs)?;
    let beta = bulk.sqrt().recip();
    let log_det_d: f64 = d_inv_sqrt.iter().map(|&x| x.ln()).sum();
    let k = ritz_vals.len();
    let log_det = log_det_d + ((d as f64) - (k as f64)) * beta.ln() + log_abs_det_mk;
    if !log_det.is_finite() {
        return Err(format!("DPLR log_det is non-finite ({log_det})"));
    }
    Ok((woodbury_k, log_det))
}

/// Apply the exact symmetric Woodbury inverse `A^{-1} x = b^{1/2} (x - V W V^T x)` for
/// `A = b^{-1/2} I + V Delta V^T` and `W = M_k^{-1} Delta = Delta M_k^{-T}`, writing into `out`.
///
/// Because `A` and `W` are symmetric (`A^{-T} = A^{-1}`), this single O(kd + k^2) kernel powers
/// exact `inverse_into`, `solve_linear_into`, and `solve_linear_transpose_into` even for
/// non-orthonormal `V`.
#[allow(clippy::too_many_arguments)]
fn apply_dplr_a_inv_into(
    d: usize,
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
    woodbury_k: &[f64],
    x: &[f64],
    out: &mut [f64],
    coeffs: &mut Vec<f64>,
) {
    let b_sqrt = bulk.sqrt();
    let k = ritz_vals.len();
    for (dst, &xi) in out[..d].iter_mut().zip(x[..d].iter()) {
        *dst = b_sqrt * xi;
    }
    if k == 0 {
        return;
    }

    let computed_w;
    let w_mat: Option<&[f64]> = if woodbury_k.len() == k * k {
        Some(woodbury_k)
    } else {
        computed_w = compute_dplr_woodbury(d, bulk, ritz_vals, ritz_vecs)
            .ok()
            .map(|(w, _)| w);
        computed_w.as_deref()
    };

    if let Some(w_mat) = w_mat {
        // coeffs[0..k] = t = V^T x; coeffs[k..2*k] = c = b^{1/2} * (W * t).
        coeffs.resize(2 * k, 0.0);
        for j in 0..k {
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            coeffs[j] = dot_fast(rv, x);
        }
        for i in 0..k {
            let row = &w_mat[i * k..(i + 1) * k];
            let mut acc = 0.0;
            for j in 0..k {
                acc += row[j] * coeffs[j];
            }
            coeffs[k + i] = b_sqrt * acc;
        }
        for j in 0..k {
            let cj = coeffs[k + j];
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                *dst -= cj * rvi;
            }
        }
    } else {
        // Fallback only for unvalidated degenerate DPLR structs with singular M_k.
        coeffs.resize(k, 0.0);
        for j in 0..k {
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            let delta = ritz_vals[j].sqrt() - b_sqrt;
            coeffs[j] = delta * dot_fast(rv, x);
        }
        for j in 0..k {
            let cj = coeffs[j];
            let rv = &ritz_vecs[j * d..(j + 1) * d];
            for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                *dst += cj * rvi;
            }
        }
    }
}

impl AffineOperator {
    /// Construct a validated [`AffineOperator::Dplr`] with exact Gram-corrected `log_det`
    /// and precomputed `k x k` Woodbury inverse kernel `woodbury_k = M_k^{-1} Delta`.
    ///
    /// # Errors
    /// Returns an error if dimensions, positivity, finiteness, or `M_k` invertibility fail.
    pub fn try_new_dplr(
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Result<Self, String> {
        let (woodbury_k, log_det) =
            compute_dplr_woodbury_and_log_det(&d_inv_sqrt, bulk, &ritz_vals, &ritz_vecs)?;
        Ok(Self::Dplr {
            d_inv_sqrt,
            bulk,
            ritz_vals,
            ritz_vecs,
            log_det,
            woodbury_k,
        })
    }
}

/// Validate a [`AffineOperator::Dplr`] payload against its exact Gram-corrected `log_det`
/// and Woodbury kernel `W = M_k^{-1} Delta`.
fn validate_dplr_operator(
    d: usize,
    d_inv_sqrt: &[f64],
    bulk: f64,
    ritz_vals: &[f64],
    ritz_vecs: &[f64],
    log_det: f64,
    woodbury_k: &[f64],
) -> Result<(), String> {
    if d_inv_sqrt.len() != d {
        return Err(format!(
            "DPLR d_inv_sqrt length {} does not match dim {d}",
            d_inv_sqrt.len()
        ));
    }
    let (w_expected, expected_log_det) =
        compute_dplr_woodbury_and_log_det(d_inv_sqrt, bulk, ritz_vals, ritz_vecs)?;
    if !log_det.is_finite() {
        return Err(format!("DPLR log_det is non-finite ({log_det})"));
    }
    let ld_tol = 1e-6 * (1.0 + expected_log_det.abs());
    if (log_det - expected_log_det).abs() > ld_tol {
        return Err(format!(
            "DPLR stored log_det ({log_det}) disagrees with exact Gram-corrected log_det ({expected_log_det})"
        ));
    }
    let k = ritz_vals.len();
    if !woodbury_k.is_empty() {
        if woodbury_k.len() != k.saturating_mul(k) {
            return Err(format!(
                "DPLR woodbury_k length {} does not match k*k ({})",
                woodbury_k.len(),
                k.saturating_mul(k)
            ));
        }
        for (idx, (&w_got, &w_ref)) in woodbury_k.iter().zip(w_expected.iter()).enumerate() {
            if !w_got.is_finite() {
                return Err(format!("DPLR woodbury_k[{idx}] is non-finite ({w_got})"));
            }
            let w_tol = 1e-6 * (1.0 + w_ref.abs());
            if (w_got - w_ref).abs() > w_tol {
                return Err(format!(
                    "DPLR woodbury_k[{idx}] ({w_got}) disagrees with exact M_k^(-1) Delta ({w_ref})"
                ));
            }
        }
    }
    Ok(())
}

/// Global affine whitening transform `T_aff(w) = shift + S w`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AffineWhitening {
    /// Ambient dimension `d`.
    pub dim: usize,
    /// Translation vector `mu_1` (zeros when `Identity`).
    pub shift: Vec<f64>,
    /// Linear whitening operator `S`.
    pub op: AffineOperator,
}

impl AffineWhitening {
    /// Identity affine transform.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            shift: vec![0.0; dim],
            op: AffineOperator::Identity,
        }
    }

    /// Construct a validated DPLR [`AffineWhitening`] with exact Gram-corrected `log_det`
    /// and precomputed Woodbury inverse kernel.
    ///
    /// # Errors
    /// Returns an error if dimensions, positivity, finiteness, or `M_k` invertibility fail.
    pub fn try_from_dplr(
        shift: Vec<f64>,
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Result<Self, String> {
        let dim = shift.len();
        if d_inv_sqrt.len() != dim {
            return Err(format!(
                "DPLR d_inv_sqrt length {} does not match shift length {}",
                d_inv_sqrt.len(),
                dim
            ));
        }
        if !shift.iter().all(|v| v.is_finite()) {
            return Err("DPLR shift contains non-finite entry".to_string());
        }
        let op = AffineOperator::try_new_dplr(d_inv_sqrt, bulk, ritz_vals, ritz_vecs)?;
        Ok(Self { dim, shift, op })
    }

    /// Construct a DPLR [`AffineWhitening`], falling back cleanly to diagonal `D^{-1/2}`
    /// whitening if the `k x k` Gram-corrected matrix `M_k` is singular or ill-conditioned.
    #[must_use]
    pub fn from_dplr_or_diagonal(
        shift: Vec<f64>,
        d_inv_sqrt: Vec<f64>,
        bulk: f64,
        ritz_vals: Vec<f64>,
        ritz_vecs: Vec<f64>,
    ) -> Self {
        let dim = shift.len();
        if d_inv_sqrt.len() == dim
            && shift.iter().all(|v| v.is_finite())
            && let Ok((woodbury_k, log_det)) =
                compute_dplr_woodbury_and_log_det(&d_inv_sqrt, bulk, &ritz_vals, &ritz_vecs)
        {
            return Self {
                dim,
                shift,
                op: AffineOperator::Dplr {
                    d_inv_sqrt,
                    bulk,
                    ritz_vals,
                    ritz_vecs,
                    log_det,
                    woodbury_k,
                },
            };
        }
        let diag_prec: Vec<f64> = if d_inv_sqrt.len() == dim {
            d_inv_sqrt
                .iter()
                .map(|&s| {
                    if s.is_finite() && s > 0.0 {
                        (s * s).recip()
                    } else {
                        1.0
                    }
                })
                .collect()
        } else {
            vec![1.0; dim]
        };
        build_diagonal_whitening(&shift, &diag_prec)
    }

    /// Validate dimensions, finiteness, positivity, and invertibility of this affine operator.
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        if self.shift.len() != d {
            return Err(format!(
                "affine shift length {} does not match dim {d}",
                self.shift.len()
            ));
        }
        if !self.shift.iter().all(|v| v.is_finite()) {
            return Err("affine shift contains non-finite entry".to_string());
        }
        match &self.op {
            AffineOperator::Identity => Ok(()),
            AffineOperator::Diagonal { scale, log_det } => {
                if scale.len() != d {
                    return Err(format!(
                        "diagonal affine scale length {} does not match dim {d}",
                        scale.len()
                    ));
                }
                for (i, &s) in scale.iter().enumerate() {
                    if !s.is_finite() || s <= 0.0 {
                        return Err(format!(
                            "diagonal affine scale[{i}] must be finite and > 0, got {s}"
                        ));
                    }
                }
                if !log_det.is_finite() {
                    return Err(format!("diagonal affine log_det is non-finite ({log_det})"));
                }
                Ok(())
            }
            AffineOperator::DenseSpd {
                s_mat,
                s_inv,
                log_det,
            } => {
                let n2 = d.saturating_mul(d);
                if s_mat.len() != n2 || s_inv.len() != n2 {
                    return Err(format!(
                        "dense affine s_mat/s_inv lengths ({}, {}) do not match d*d ({n2})",
                        s_mat.len(),
                        s_inv.len()
                    ));
                }
                if !s_mat.iter().all(|v| v.is_finite()) || !s_inv.iter().all(|v| v.is_finite()) {
                    return Err("dense affine s_mat/s_inv contains non-finite entry".to_string());
                }
                if !log_det.is_finite() {
                    return Err(format!("dense affine log_det is non-finite ({log_det})"));
                }
                Ok(())
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                log_det,
                woodbury_k,
            } => validate_dplr_operator(
                d, d_inv_sqrt, *bulk, ritz_vals, ritz_vecs, *log_det, woodbury_k,
            ),
        }
    }

    /// Constant `log|det S|`.
    #[inline]
    #[must_use]
    pub fn log_det(&self) -> f64 {
        match &self.op {
            AffineOperator::Identity => 0.0,
            AffineOperator::Diagonal { log_det, .. }
            | AffineOperator::DenseSpd { log_det, .. }
            | AffineOperator::Dplr { log_det, .. } => *log_det,
        }
    }

    /// Returns `true` when this whitening already applies a full dense `d x d` SPD Hessian factor.
    #[inline]
    #[must_use]
    pub const fn has_dense_whitening(&self) -> bool {
        matches!(self.op, AffineOperator::DenseSpd { .. })
    }

    /// Forward map `w -> u = shift + S w` written in-place into `u_out`.
    pub fn forward_into(&self, w: &[f64], u_out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => u_out.copy_from_slice(w),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, (&sh, &sc)), &wi) in u_out[..d]
                    .iter_mut()
                    .zip(self.shift[..d].iter().zip(scale[..d].iter()))
                    .zip(w[..d].iter())
                {
                    *dst = sh + sc * wi;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    u_out[i] = self.shift[i] + dot_fast(row, w);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot_fast(rv, w);
                }
                for (dst, &wi) in u_out[..d].iter_mut().zip(w[..d].iter()) {
                    *dst = b_inv_sqrt * wi;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in u_out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
                for ((dst, &sh), &di) in u_out[..d]
                    .iter_mut()
                    .zip(self.shift[..d].iter())
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = sh + di * (*dst);
                }
            }
        }
    }

    /// Forward map `w -> u = shift + S w`.
    #[must_use]
    pub fn forward(&self, w: &[f64]) -> Vec<f64> {
        let mut u = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.forward_into(w, &mut u, &mut coeffs);
        u
    }

    /// Inverse map `u -> w = S^{-1} (u - shift)` written in-place into `w_out` with zero heap allocations.
    pub fn inverse_into(
        &self,
        u: &[f64],
        w_out: &mut [f64],
        scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => w_out.copy_from_slice(u),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, (&ui, &sh)), &sc) in w_out[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                    .zip(scale[..d].iter())
                {
                    *dst = (ui - sh) / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                for (dst, (&ui, &sh)) in scratch[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                {
                    *dst = ui - sh;
                }
                let diff = &scratch[..d];
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    w_out[i] = dot_fast(row, diff);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // y = D^{1/2} (u - shift)
                for ((dst, (&ui, &sh)), &di) in scratch[..d]
                    .iter_mut()
                    .zip(u[..d].iter().zip(self.shift[..d].iter()))
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = (ui - sh) / di;
                }
                // w = A^{-1} y = beta^{-1} (I - V M_k^{-1} Delta V^T) y
                apply_dplr_a_inv_into(
                    d,
                    *bulk,
                    ritz_vals,
                    ritz_vecs,
                    woodbury_k,
                    &scratch[..d],
                    w_out,
                    coeffs,
                );
            }
        }
    }

    /// Inverse map `u -> w = S^{-1} (u - shift)`.
    #[must_use]
    pub fn inverse(&self, u: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0; self.dim];
        let mut scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.inverse_into(u, &mut w, &mut scratch, &mut coeffs);
        w
    }

    /// Adjoint VJP `g_u -> g_w = S^T g_u` written in-place into `g_w_out`.
    pub fn vjp_into(
        &self,
        g_u: &[f64],
        g_w_out: &mut [f64],
        y_scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => g_w_out.copy_from_slice(g_u),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &sc), &gi) in g_w_out[..d]
                    .iter_mut()
                    .zip(scale[..d].iter())
                    .zip(g_u[..d].iter())
                {
                    *dst = sc * gi;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                // S is symmetric, so S^T = S.
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    g_w_out[i] = dot_fast(row, g_u);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                // S^T g = [b^{-1/2} I + V_k (Lambda_k^{-1/2} - b^{-1/2} I_k) V_k^T] (D^{-1/2} g)
                for ((dst, &di), &gi) in y_scratch[..d]
                    .iter_mut()
                    .zip(d_inv_sqrt[..d].iter())
                    .zip(g_u[..d].iter())
                {
                    *dst = di * gi;
                }
                let y = &y_scratch[..d];
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot_fast(rv, y);
                }
                for (dst, &yi) in g_w_out[..d].iter_mut().zip(y.iter()) {
                    *dst = b_inv_sqrt * yi;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in g_w_out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
            }
        }
    }

    /// Adjoint VJP `g_u -> g_w = S^T g_u`.
    #[must_use]
    pub fn vjp(&self, g_u: &[f64]) -> Vec<f64> {
        let mut g_w = vec![0.0; self.dim];
        let mut y_scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.vjp_into(g_u, &mut g_w, &mut y_scratch, &mut coeffs);
        g_w
    }

    /// Apply linear factor `S * eps` without shift, written in-place into `out`.
    pub fn apply_linear_into(&self, eps: &[f64], out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(eps),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &sc), &ei) in out[..d]
                    .iter_mut()
                    .zip(scale[..d].iter())
                    .zip(eps[..d].iter())
                {
                    *dst = sc * ei;
                }
            }
            AffineOperator::DenseSpd { s_mat, .. } => {
                for i in 0..d {
                    let row = &s_mat[i * d..(i + 1) * d];
                    out[i] = dot_fast(row, eps);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                ..
            } => {
                let b_inv_sqrt = bulk.sqrt().recip();
                let k = ritz_vals.len();
                coeffs.resize(k, 0.0);
                for j in 0..k {
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    let delta = ritz_vals[j].sqrt().recip() - b_inv_sqrt;
                    coeffs[j] = delta * dot_fast(rv, eps);
                }
                for (dst, &ei) in out[..d].iter_mut().zip(eps[..d].iter()) {
                    *dst = b_inv_sqrt * ei;
                }
                for j in 0..k {
                    let cj = coeffs[j];
                    let rv = &ritz_vecs[j * d..(j + 1) * d];
                    for (dst, &rvi) in out[..d].iter_mut().zip(rv.iter()) {
                        *dst += cj * rvi;
                    }
                }
                for (dst, &di) in out[..d].iter_mut().zip(d_inv_sqrt[..d].iter()) {
                    *dst *= di;
                }
            }
        }
    }

    /// Apply linear factor `S` without shift (for sampling `L * eps` in `q_0(z)`).
    #[must_use]
    pub fn apply_linear(&self, eps: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.apply_linear_into(eps, &mut out, &mut coeffs);
        out
    }

    /// Solve `S^{-1} delta` without shift, written in-place into `out`.
    pub fn solve_linear_into(
        &self,
        delta: &[f64],
        out: &mut [f64],
        y_scratch: &mut [f64],
        coeffs: &mut Vec<f64>,
    ) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(delta),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &di), &sc) in out[..d]
                    .iter_mut()
                    .zip(delta[..d].iter())
                    .zip(scale[..d].iter())
                {
                    *dst = di / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    out[i] = dot_fast(row, delta);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // y = D^{1/2} delta
                for ((dst, &di), &inv_s) in y_scratch[..d]
                    .iter_mut()
                    .zip(delta[..d].iter())
                    .zip(d_inv_sqrt[..d].iter())
                {
                    *dst = di / inv_s;
                }
                // out = S^{-1} delta = beta^{-1} (I - V M_k^{-1} Delta V^T) y
                apply_dplr_a_inv_into(
                    d,
                    *bulk,
                    ritz_vals,
                    ritz_vecs,
                    woodbury_k,
                    &y_scratch[..d],
                    out,
                    coeffs,
                );
            }
        }
    }

    /// Solve `S^{-1} delta` without shift (for computing Mahalanobis distance in `q_0(z)`).
    #[must_use]
    pub fn solve_linear(&self, delta: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut y_scratch = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.solve_linear_into(delta, &mut out, &mut y_scratch, &mut coeffs);
        out
    }

    /// Apply `S^{-T} g` without shift, written in-place into `out`.
    pub fn solve_linear_transpose_into(&self, g: &[f64], out: &mut [f64], coeffs: &mut Vec<f64>) {
        let d = self.dim;
        match &self.op {
            AffineOperator::Identity => out.copy_from_slice(g),
            AffineOperator::Diagonal { scale, .. } => {
                for ((dst, &gi), &sc) in out[..d]
                    .iter_mut()
                    .zip(g[..d].iter())
                    .zip(scale[..d].iter())
                {
                    *dst = gi / sc;
                }
            }
            AffineOperator::DenseSpd { s_inv, .. } => {
                // S^{-1} is symmetric.
                for i in 0..d {
                    let row = &s_inv[i * d..(i + 1) * d];
                    out[i] = dot_fast(row, g);
                }
            }
            AffineOperator::Dplr {
                d_inv_sqrt,
                bulk,
                ritz_vals,
                ritz_vecs,
                woodbury_k,
                ..
            } => {
                // S^{-T} g = D^{1/2} A^{-T} g = D^{1/2} beta^{-1} (I - V Delta M_k^{-T} V^T) g
                // Since M_k Delta = Delta M_k^T, Delta M_k^{-T} = M_k^{-1} Delta = W (symmetric).
                apply_dplr_a_inv_into(d, *bulk, ritz_vals, ritz_vecs, woodbury_k, g, out, coeffs);
                for (dst, &di) in out[..d].iter_mut().zip(d_inv_sqrt[..d].iter()) {
                    *dst /= di;
                }
            }
        }
    }

    /// Apply `S^{-T} g` without shift (for exact gradient `grad_z log q_0(z)`).
    #[must_use]
    pub fn solve_linear_transpose(&self, g: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.dim];
        let mut coeffs = Vec::new();
        self.solve_linear_transpose_into(g, &mut out, &mut coeffs);
        out
    }
}

// ============================================================================
// T_qtm: Mode-Centered Ridge-Aligned Low-Rank Quadratic Shear on U_free
// ============================================================================

type ShearCoeffList = Vec<(usize, usize, usize, f64)>;

fn deserialize_shear_coeffs<'de, D>(deserializer: D) -> Result<ShearCoeffList, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum ShearCoeffWire {
        Quad(usize, usize, usize, f64),
        LegacyDiag(usize, usize, f64),
    }

    if !deserializer.is_human_readable() {
        return Vec::<(usize, usize, usize, f64)>::deserialize(deserializer);
    }

    let raw = Vec::<ShearCoeffWire>::deserialize(deserializer)?;
    Ok(raw
        .into_iter()
        .map(|entry| match entry {
            ShearCoeffWire::Quad(c, p, q, a) => (c, p, q, a),
            ShearCoeffWire::LegacyDiag(c, p, a) => (c, p, p, a),
        })
        .collect())
}

/// Volume-preserving (`log|det DT_qtm| == 0`) full strictly-lower-triangular quadratic shear on
/// post-affine `U_free`:
/// `w_free = z_free + Q_free * delta(Q_free^T z_free)` where
/// `delta_c = sum_{0 <= p <= q < c} C_{c,p,q} v_p v_q`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuadraticShear {
    /// Ambient dimension `d`.
    pub dim: usize,
    /// Indices of `U_free = {0..d} \ (C U P_scale U P_loc)`.
    pub free_indices: Vec<usize>,
    /// Orthonormal ridge-aligned basis columns `Q_free` (`r <= |U_free|` vectors of length `|U_free|`).
    pub basis: Vec<Vec<f64>>,
    /// Strictly lower-triangular shear entries `(c, p, q, coeff)` with `0 <= p <= q < c < r`,
    /// contributing `coeff * v_p * v_q` to `delta_c`. Also accepts legacy `(c, p, coeff)` triples.
    #[serde(deserialize_with = "deserialize_shear_coeffs")]
    pub coeffs: Vec<(usize, usize, usize, f64)>,
    /// Baseline score-nonlinearity `rho_aff(T_aff)` before shear.
    pub rho_before: f64,
    /// Post-shear score-nonlinearity `rho_aff(T_aff o T_qtm)`.
    pub rho_after: f64,
}

impl QuadraticShear {
    /// Identity shear.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            free_indices: Vec::new(),
            basis: Vec::new(),
            coeffs: Vec::new(),
            rho_before: 0.0,
            rho_after: 0.0,
        }
    }

    /// Returns `true` if shear is inactive.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.coeffs.is_empty()
    }

    /// Returns `true` if shear is active (has at least one nonzero quadratic term).
    #[inline]
    #[must_use]
    pub fn is_active(&self) -> bool {
        !self.is_identity()
    }

    /// Forward map `z -> w = T_qtm(z)` written in-place into `w_out` with zero heap allocations.
    pub fn forward_into(&self, z: &[f64], w_out: &mut [f64]) {
        w_out.copy_from_slice(z);
        if self.is_identity() {
            return;
        }
        let r = self.basis.len();
        let mut v_stack = [0.0_f64; 40];
        let mut delta_stack = [0.0_f64; 40];
        let mut v_heap;
        let mut delta_heap;
        let (v, delta): (&mut [f64], &mut [f64]) = if r <= 40 {
            (&mut v_stack[..r], &mut delta_stack[..r])
        } else {
            v_heap = vec![0.0; r];
            delta_heap = vec![0.0; r];
            (&mut v_heap, &mut delta_heap)
        };
        for (col, q) in self.basis.iter().enumerate() {
            let mut acc = 0.0;
            for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                acc += q_i * z[idx];
            }
            v[col] = acc;
        }
        for &(c, p, q, coeff) in &self.coeffs {
            delta[c] += coeff * v[p] * v[q];
        }
        for (col, q) in self.basis.iter().enumerate() {
            let dc = delta[col];
            if dc != 0.0 {
                for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                    w_out[idx] += q_i * dc;
                }
            }
        }
    }

    /// Forward map `z -> w = T_qtm(z)` (`log|det DT_qtm| == 0`).
    #[must_use]
    pub fn forward(&self, z: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0; self.dim];
        self.forward_into(z, &mut w);
        w
    }

    /// Exact inverse map `w -> z = T_qtm^{-1}(w)`.
    #[must_use]
    pub fn inverse(&self, w: &[f64]) -> Vec<f64> {
        if self.is_identity() {
            return w.to_vec();
        }
        let r = self.basis.len();
        let mut y = vec![0.0; r];
        for (col, q) in self.basis.iter().enumerate() {
            let mut acc = 0.0;
            for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                acc += q_i * w[idx];
            }
            y[col] = acc;
        }
        let mut v = y.clone();
        for c in 0..r {
            let mut s = 0.0;
            for &(cc, p, q, coeff) in &self.coeffs {
                if cc == c {
                    s += coeff * v[p] * v[q];
                }
            }
            v[c] = y[c] - s;
        }
        let mut z = w.to_vec();
        for (col, q) in self.basis.iter().enumerate() {
            let diff = v[col] - y[col];
            if diff != 0.0 {
                for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                    z[idx] += q_i * diff;
                }
            }
        }
        z
    }

    /// Exact VJP `g_w -> g_z = DT_qtm(z)^T g_w` written in-place into `g_z_out` with zero heap allocations.
    pub fn vjp_into(&self, z: &[f64], g_w: &[f64], g_z_out: &mut [f64]) {
        g_z_out.copy_from_slice(g_w);
        if self.is_identity() {
            return;
        }
        let r = self.basis.len();
        let mut v_stack = [0.0_f64; 40];
        let mut gy_stack = [0.0_f64; 40];
        let mut adj_stack = [0.0_f64; 40];
        let mut v_heap;
        let mut gy_heap;
        let mut adj_heap;
        let (v, g_y, adj_v): (&mut [f64], &mut [f64], &mut [f64]) = if r <= 40 {
            (&mut v_stack[..r], &mut gy_stack[..r], &mut adj_stack[..r])
        } else {
            v_heap = vec![0.0; r];
            gy_heap = vec![0.0; r];
            adj_heap = vec![0.0; r];
            (&mut v_heap, &mut gy_heap, &mut adj_heap)
        };
        for (col, q) in self.basis.iter().enumerate() {
            let mut av = 0.0;
            let mut ag = 0.0;
            for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                av += q_i * z[idx];
                ag += q_i * g_w[idx];
            }
            v[col] = av;
            g_y[col] = ag;
        }
        for &(c, p, q, coeff) in &self.coeffs {
            let g_c_val = coeff * g_y[c];
            adj_v[p] += g_c_val * v[q];
            adj_v[q] += g_c_val * v[p];
        }
        for (col, q) in self.basis.iter().enumerate() {
            let a = adj_v[col];
            if a != 0.0 {
                for (&idx, &q_i) in self.free_indices.iter().zip(q.iter()) {
                    g_z_out[idx] += q_i * a;
                }
            }
        }
    }

    /// Exact VJP `g_w -> g_z = DT_qtm(z)^T g_w`.
    #[must_use]
    pub fn vjp(&self, z: &[f64], g_w: &[f64]) -> Vec<f64> {
        let mut g_z = vec![0.0; self.dim];
        self.vjp_into(z, g_w, &mut g_z);
        g_z
    }

    /// Validate subspace bounds, basis orthonormality, and strict lower-triangularity (`p <= q < c < r`).
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        if !self.rho_before.is_finite() || !self.rho_after.is_finite() {
            return Err("quadratic shear rho_before/rho_after must be finite".to_string());
        }
        let mut seen = vec![false; d];
        for &idx in &self.free_indices {
            if idx >= d {
                return Err(format!(
                    "quadratic shear free_indices entry {idx} out of bounds for dim {d}"
                ));
            }
            if seen[idx] {
                return Err(format!(
                    "duplicate quadratic shear free_indices entry {idx}"
                ));
            }
            seen[idx] = true;
        }
        let r = self.basis.len();
        let n_free = self.free_indices.len();
        for (col, q) in self.basis.iter().enumerate() {
            if q.len() != n_free {
                return Err(format!(
                    "quadratic shear basis column {col} length {} does not match free_indices length {n_free}",
                    q.len()
                ));
            }
            if !q.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "quadratic shear basis column {col} contains non-finite entry"
                ));
            }
        }
        for i in 0..r {
            for j in i..r {
                let g = dot_fast(&self.basis[i], &self.basis[j]);
                let target = if i == j { 1.0 } else { 0.0 };
                if (g - target).abs() > 1e-6 {
                    return Err(format!(
                        "quadratic shear basis is not orthonormal at ({i}, {j}): dot = {g}"
                    ));
                }
            }
        }
        for &(c, p, q, coeff) in &self.coeffs {
            if c >= r {
                return Err(format!(
                    "quadratic shear coefficient row {c} out of bounds for basis rank {r}"
                ));
            }
            if p > q || q >= c {
                return Err(format!(
                    "quadratic shear coefficient ({c}, {p}, {q}) violates strict lower-triangularity 0 <= p <= q < c"
                ));
            }
            if !coeff.is_finite() {
                return Err(format!(
                    "quadratic shear coefficient ({c}, {p}, {q}) is non-finite ({coeff})"
                ));
            }
        }
        Ok(())
    }
}

// ============================================================================
// Chart & FrozenTransform Composition
// ============================================================================

/// Local mode chart used by `q_0(z)` (under Single Coordinate Contract: standardized
/// `(mu = 0, op = Identity)` when `K == 1`, or local `(mu_k, S_k)` when `K > 1`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocalChart {
    /// Chart center in `z`-space.
    pub center: Vec<f64>,
    /// Linear scale factor `L_k` (stored as an `AffineWhitening` with zero shift).
    pub scale: AffineWhitening,
    /// Normalized mixture weight `pi_k >= 0.05 / K`.
    pub weight: f64,
    /// Pulled-back log-density at the chart mode.
    pub mode_lp: f64,
}

impl LocalChart {
    /// Validate chart center, scale operator, weight positivity, and mode log-density finiteness.
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self, expected_dim: usize) -> Result<(), String> {
        if self.center.len() != expected_dim {
            return Err(format!(
                "chart center length {} does not match dim {expected_dim}",
                self.center.len()
            ));
        }
        if !self.center.iter().all(|v| v.is_finite()) {
            return Err("chart center contains non-finite entry".to_string());
        }
        if self.scale.dim != expected_dim {
            return Err(format!(
                "chart scale dim {} does not match dim {expected_dim}",
                self.scale.dim
            ));
        }
        self.scale
            .validate()
            .map_err(|e| format!("chart scale invalid: {e}"))?;
        if !self.weight.is_finite() || self.weight <= 0.0 {
            return Err(format!(
                "chart weight must be finite and > 0, got {}",
                self.weight
            ));
        }
        if !self.mode_lp.is_finite() {
            return Err(format!(
                "chart mode_lp must be finite, got {}",
                self.mode_lp
            ));
        }
        Ok(())
    }
}

/// Complete frozen Phase 1 geometry plan: `T(z) = T_nc(T_aff(T_qtm(z)))` plus `K` charts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrozenTransform {
    /// Ambient dimension `d`.
    pub dim: usize,
    /// Funnel non-centering bijection `T_nc`.
    pub funnel: FunnelTransform,
    /// Global affine whitening `T_aff` (`Identity` when `K > 1`).
    pub affine: AffineWhitening,
    /// Post-affine quadratic ridge shear `T_qtm` (`Identity` unless validated on `U_free`).
    pub shear: QuadraticShear,
    /// `K >= 1` local charts in `z`-space for `q_0(z)`.
    pub charts: Vec<LocalChart>,
    /// Overdispersed Pathfinder typical-set initializations in physical `theta`-space.
    #[serde(default)]
    pub pathfinder_starts: Vec<Vec<f64>>,
    /// Whether the primary L-BFGS mode optimization converged cleanly.
    pub mode_converged: bool,
    /// Total gradient/density evaluations spent building Phase 1.
    pub phase1_evals: usize,
    /// Count of non-finite evaluations encountered during Phase 1.
    pub phase1_nonfinite: usize,
}

/// Reusable scratch workspace for allocation-free [`FrozenTransform::forward_into`] and
/// [`FrozenTransform::vjp_into`] evaluations.
#[derive(Clone, Debug, Default)]
pub struct TransformWorkspace {
    w: Vec<f64>,
    u: Vec<f64>,
    theta: Vec<f64>,
    g_u: Vec<f64>,
    g_w: Vec<f64>,
    adj: Vec<f64>,
    funnel_sig_cache: Vec<(f64, f64)>,
    dplr_scratch: Vec<f64>,
    dplr_coeffs: Vec<f64>,
}

impl TransformWorkspace {
    /// Allocate a workspace sized for `transform`.
    #[must_use]
    pub fn new(transform: &FrozenTransform) -> Self {
        let d = transform.dim;
        let n_children = transform.funnel.children.len();
        let k_dplr = match &transform.affine.op {
            AffineOperator::Dplr { ritz_vals, .. } => ritz_vals.len(),
            _ => 0,
        };
        Self {
            w: vec![0.0; d],
            u: vec![0.0; d],
            theta: vec![0.0; d],
            g_u: vec![0.0; d],
            g_w: vec![0.0; d],
            adj: vec![0.0; d],
            funnel_sig_cache: vec![(1.0, 0.0); n_children],
            dplr_scratch: vec![0.0; d],
            dplr_coeffs: vec![0.0; 2 * k_dplr],
        }
    }

    /// Borrow the most recently computed `theta = T(z)`.
    #[inline]
    #[must_use]
    pub fn theta(&self) -> &[f64] {
        &self.theta
    }
}

impl FrozenTransform {
    /// Validate all structural and numerical invariants of this frozen geometry plan:
    /// `funnel`, `affine`, `shear`, `charts` (non-empty, positive weights summing to ~1,
    /// valid centers/scales), and `pathfinder_starts`.
    ///
    /// # Errors
    /// Returns an error message describing the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        let d = self.dim;
        if self.funnel.dim != d {
            return Err(format!(
                "frozen transform funnel dim {} does not match dim {d}",
                self.funnel.dim
            ));
        }
        self.funnel
            .validate()
            .map_err(|e| format!("frozen transform funnel invalid: {e}"))?;

        if self.affine.dim != d {
            return Err(format!(
                "frozen transform affine dim {} does not match dim {d}",
                self.affine.dim
            ));
        }
        self.affine
            .validate()
            .map_err(|e| format!("frozen transform affine invalid: {e}"))?;

        if self.shear.dim != d {
            return Err(format!(
                "frozen transform shear dim {} does not match dim {d}",
                self.shear.dim
            ));
        }
        self.shear
            .validate()
            .map_err(|e| format!("frozen transform shear invalid: {e}"))?;

        if self.charts.is_empty() {
            return Err("frozen transform must contain at least one chart".to_string());
        }
        let mut weight_sum = 0.0_f64;
        for (k, ch) in self.charts.iter().enumerate() {
            ch.validate(d)
                .map_err(|e| format!("frozen transform chart[{k}] invalid: {e}"))?;
            weight_sum += ch.weight;
        }
        if !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-9 {
            return Err(format!(
                "frozen transform chart weights sum to {weight_sum}, expected 1.0 within 1e-9"
            ));
        }

        for (idx, start) in self.pathfinder_starts.iter().enumerate() {
            if start.len() != d {
                return Err(format!(
                    "frozen transform pathfinder_starts[{idx}] length {} does not match dim {d}",
                    start.len()
                ));
            }
            if !start.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "frozen transform pathfinder_starts[{idx}] contains non-finite entry"
                ));
            }
        }

        Ok(())
    }
    /// Allocation-free forward map `z -> ws.theta = T(z)`, returning `log|det DT(z)|`.
    /// Also populates intermediates (`ws.w`, `ws.u`, `ws.funnel_sig_cache`) for [`Self::vjp_into`].
    pub fn forward_into(&self, z: &[f64], ws: &mut TransformWorkspace) -> f64 {
        let shear_id = self.shear.is_identity();
        let affine_id = matches!(self.affine.op, AffineOperator::Identity);
        let funnel_id = self.funnel.is_identity();

        if funnel_id {
            if affine_id {
                if shear_id {
                    ws.theta.copy_from_slice(z);
                } else {
                    self.shear.forward_into(z, &mut ws.theta);
                }
                return 0.0;
            }
            let w_ref: &[f64] = if shear_id {
                z
            } else {
                self.shear.forward_into(z, &mut ws.w);
                &ws.w
            };
            self.affine
                .forward_into(w_ref, &mut ws.theta, &mut ws.dplr_coeffs);
            return self.affine.log_det();
        }

        let w_ref: &[f64] = if shear_id {
            z
        } else {
            self.shear.forward_into(z, &mut ws.w);
            &ws.w
        };
        let u_ref: &[f64] = if affine_id {
            w_ref
        } else {
            self.affine
                .forward_into(w_ref, &mut ws.u, &mut ws.dplr_coeffs);
            &ws.u
        };
        let log_det_nc = self
            .funnel
            .forward_into(u_ref, &mut ws.theta, &mut ws.funnel_sig_cache);
        log_det_nc + self.affine.log_det()
    }

    /// Allocation-free reverse-mode VJP using intermediates populated by [`Self::forward_into`].
    pub fn vjp_into(
        &self,
        z: &[f64],
        g_theta: &[f64],
        g_z_out: &mut [f64],
        ws: &mut TransformWorkspace,
    ) {
        let shear_id = self.shear.is_identity();
        let affine_id = matches!(self.affine.op, AffineOperator::Identity);
        let funnel_id = self.funnel.is_identity();

        if shear_id {
            if affine_id {
                if funnel_id {
                    g_z_out.copy_from_slice(g_theta);
                } else {
                    self.funnel.vjp_with_jacobian_cached_into(
                        z,
                        g_theta,
                        &ws.funnel_sig_cache,
                        &mut ws.adj,
                        g_z_out,
                    );
                }
                return;
            }
            let g_u_ref: &[f64] = if funnel_id {
                g_theta
            } else {
                self.funnel.vjp_with_jacobian_cached_into(
                    &ws.u,
                    g_theta,
                    &ws.funnel_sig_cache,
                    &mut ws.adj,
                    &mut ws.g_u,
                );
                &ws.g_u
            };
            self.affine
                .vjp_into(g_u_ref, g_z_out, &mut ws.dplr_scratch, &mut ws.dplr_coeffs);
            return;
        }

        let u_ref: &[f64] = if affine_id { &ws.w } else { &ws.u };
        let g_u_ref: &[f64] = if funnel_id {
            g_theta
        } else {
            self.funnel.vjp_with_jacobian_cached_into(
                u_ref,
                g_theta,
                &ws.funnel_sig_cache,
                &mut ws.adj,
                &mut ws.g_u,
            );
            &ws.g_u
        };
        let g_w_ref: &[f64] = if affine_id {
            g_u_ref
        } else {
            self.affine.vjp_into(
                g_u_ref,
                &mut ws.g_w,
                &mut ws.dplr_scratch,
                &mut ws.dplr_coeffs,
            );
            &ws.g_w
        };
        self.shear.vjp_into(z, g_w_ref, g_z_out);
    }

    /// Forward map `z -> (theta, log|det DT(z)|)`.
    #[must_use]
    pub fn forward(&self, z: &[f64]) -> (Vec<f64>, f64) {
        let w = self.shear.forward(z);
        let u = self.affine.forward(&w);
        let (theta, log_det_nc) = self.funnel.forward(&u);
        (theta, log_det_nc + self.affine.log_det())
    }

    /// Exact inverse map `theta -> z = T^{-1}(theta)`.
    #[must_use]
    pub fn inverse(&self, theta: &[f64]) -> Vec<f64> {
        let u = self.funnel.inverse(theta);
        let w = self.affine.inverse(&u);
        self.shear.inverse(&w)
    }

    /// Forward map returning intermediates `(w, u, theta, log_det)` for exact VJP evaluation.
    #[must_use]
    pub fn forward_detailed(&self, z: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let w = self.shear.forward(z);
        let u = self.affine.forward(&w);
        let (theta, log_det_nc) = self.funnel.forward(&u);
        (w, u, theta, log_det_nc + self.affine.log_det())
    }

    /// Exact reverse-mode VJP: `g_z = DT(z)^T g_theta + grad_z log|det DT(z)|`.
    #[must_use]
    pub fn vjp_with_jacobian(
        &self,
        z: &[f64],
        u: &[f64],
        theta: &[f64],
        g_theta: &[f64],
    ) -> Vec<f64> {
        let g_u = self.funnel.vjp_with_jacobian(u, theta, g_theta);
        let g_w = self.affine.vjp(&g_u);
        self.shear.vjp(z, &g_w)
    }

    /// Map a physical point `theta` into `z`-space (`funnel.inverse -> affine.inverse -> shear.inverse`),
    /// returning `None` if dimensions mismatch or any intermediate/output coordinate is non-finite.
    #[must_use]
    pub fn physical_to_z(&self, theta: &[f64]) -> Option<Vec<f64>> {
        if theta.len() != self.dim || !theta.iter().all(|v| v.is_finite()) {
            return None;
        }
        let u = self.funnel.inverse(theta);
        if !u.iter().all(|v| v.is_finite()) {
            return None;
        }
        let w = self.affine.inverse(&u);
        if !w.iter().all(|v| v.is_finite()) {
            return None;
        }
        let z = self.shear.inverse(&w);
        if z.iter().all(|v| v.is_finite()) {
            Some(z)
        } else {
            None
        }
    }

    /// Return a clean do-no-harm `FrozenTransform` for `FlattenedNuts` when Phase 2 proved
    /// MAP dense whitening or quadratic shear failed (`Tier0DefensiveIS` rejected).
    ///
    /// Resets `affine` and `shear` to exact identity (zero MAP rotation distortion or
    /// `1e-4` eigenvalue stretch) so NUTS's own pooled Fisher metric learns exact typical-set
    /// scales and correlations. Preserves `pathfinder_starts`, `phase1_evals`, and
    /// `phase1_nonfinite`.
    #[must_use]
    pub fn with_identity_geometry_for_mcmc(&self, drop_funnel: bool) -> Self {
        let funnel = if drop_funnel {
            FunnelTransform::identity(self.dim)
        } else {
            self.funnel.clone()
        };
        let affine = AffineWhitening::identity(self.dim);
        let shear = QuadraticShear::identity(self.dim);

        let mut center = vec![0.0_f64; self.dim];
        let mut n_valid = 0_usize;
        for th in &self.pathfinder_starts {
            if th.len() != self.dim || !th.iter().all(|v| v.is_finite()) {
                continue;
            }
            let z_cand = funnel.inverse(th);
            if z_cand.iter().all(|v| v.is_finite()) {
                for (dst, &v) in center.iter_mut().zip(z_cand.iter()) {
                    *dst += v;
                }
                n_valid += 1;
            }
        }
        if n_valid > 0 {
            #[allow(clippy::cast_precision_loss)]
            let inv_n = 1.0 / (n_valid as f64);
            for v in &mut center {
                *v *= inv_n;
            }
        } else if let Some(ch0) = self.charts.first()
            && ch0.center.len() == self.dim
        {
            let (th0, _) = self.forward(&ch0.center);
            if th0.iter().all(|v| v.is_finite()) {
                let z0 = funnel.inverse(&th0);
                if z0.iter().all(|v| v.is_finite()) {
                    center = z0;
                }
            }
        }

        let mode_lp = self.charts.first().map_or(0.0, |c| c.mode_lp);
        let chart = LocalChart {
            center,
            scale: AffineWhitening::identity(self.dim),
            weight: 1.0,
            mode_lp,
        };

        Self {
            dim: self.dim,
            funnel,
            affine,
            shear,
            charts: vec![chart],
            pathfinder_starts: self.pathfinder_starts.clone(),
            mode_converged: self.mode_converged,
            phase1_evals: self.phase1_evals,
            phase1_nonfinite: self.phase1_nonfinite,
        }
    }
}

// ============================================================================
// FlattenedEvaluator: Single-Definition Measure in z-Space
// ============================================================================

/// Single-definition pulled-back target evaluator:
/// `l_tilde(z) = l_u(T(z)) + log|det DT(z)|`,
/// `grad_z l_tilde(z) = DT(z)^T grad_theta l_u(T(z)) + grad_z log|det DT(z)|`.
///
/// Any non-finite `T(z)` maps cleanly to `EvalOutcome::OutsideSupport` before calling
/// the oracle (incrementing `n_nonfinite`). Oracle `DomainError` and `NonFiniteOutput`
/// outcomes are also converted into counted `EvalOutcome::OutsideSupport` outcomes so
/// exploratory tail steps do not abort sampling; fatal errors (`DimensionMismatch`,
/// `Cancelled`, `BudgetExhausted`, `BackendFailure`, `Unsupported`) propagate immediately.
pub struct FlattenedEvaluator<'a, E> {
    inner: &'a mut E,
    transform: &'a FrozenTransform,
    ws: TransformWorkspace,
    grad_buf: Vec<f64>,
    eval_count: usize,
    n_nonfinite: usize,
}

impl<E> core::fmt::Debug for FlattenedEvaluator<'_, E> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlattenedEvaluator")
            .field("dim", &self.transform.dim)
            .field("eval_count", &self.eval_count)
            .field("n_nonfinite", &self.n_nonfinite)
            .finish()
    }
}

impl<'a, E: GradEvaluator> FlattenedEvaluator<'a, E> {
    /// Wrap a `GradEvaluator` with a frozen `FrozenTransform`.
    pub fn new(inner: &'a mut E, transform: &'a FrozenTransform) -> Self {
        let dim = transform.dim;
        Self {
            inner,
            transform,
            ws: TransformWorkspace::new(transform),
            grad_buf: vec![0.0; dim],
            eval_count: 0,
            n_nonfinite: 0,
        }
    }

    /// Wrap a `GradEvaluator` with a frozen `FrozenTransform` reusing caller-provided scratch buffers.
    #[must_use]
    pub const fn new_with_scratch(
        inner: &'a mut E,
        transform: &'a FrozenTransform,
        ws: TransformWorkspace,
        grad_buf: Vec<f64>,
    ) -> Self {
        Self {
            inner,
            transform,
            ws,
            grad_buf,
            eval_count: 0,
            n_nonfinite: 0,
        }
    }

    /// Reclaim the scratch workspace, gradient buffer, and evaluation counters for worker reuse.
    #[must_use]
    pub fn into_scratch(self) -> (TransformWorkspace, Vec<f64>, usize, usize) {
        (self.ws, self.grad_buf, self.eval_count, self.n_nonfinite)
    }

    /// Number of underlying oracle evaluations made through this wrapper.
    #[inline]
    #[must_use]
    pub const fn eval_count(&self) -> usize {
        self.eval_count
    }

    /// Number of non-finite transformed points or oracle outputs mapped to `OutsideSupport`.
    #[inline]
    #[must_use]
    pub const fn n_nonfinite(&self) -> usize {
        self.n_nonfinite
    }

    /// Reset evaluation counters (used when reusing a worker `FlattenedEvaluator` across particles).
    #[inline]
    pub fn reset_counters(&mut self) {
        self.eval_count = 0;
        self.n_nonfinite = 0;
    }

    /// Borrow the transformed `theta = T(z)` computed by the most recent `log_density` or
    /// `log_density_grad` call.
    #[inline]
    #[must_use]
    pub fn last_theta(&self) -> &[f64] {
        self.ws.theta()
    }

    /// Evaluate pulled-back `l_tilde(z)` and write `theta = T(z)` into `theta_out` in a single
    /// forward pass (eliminating redundant `transform.forward(&z)` in Tier-0 / Tier-1).
    ///
    /// # Errors
    /// Propagates any fatal [`OracleError`].
    pub fn log_density_with_theta(
        &mut self,
        z: &[f64],
        theta_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let res = self.log_density(z)?;
        theta_out.copy_from_slice(self.ws.theta());
        Ok(res)
    }
}

impl<E: GradEvaluator> DensityEvaluator for FlattenedEvaluator<'_, E> {
    fn dim(&self) -> usize {
        self.transform.dim
    }

    fn log_density(&mut self, z: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if z.len() != self.transform.dim {
            return Err(OracleError::DimensionMismatch {
                expected: self.transform.dim,
                actual: z.len(),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        let log_det = self.transform.forward_into(z, &mut self.ws);
        if !log_det.is_finite() || !self.ws.theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self.inner.log_density(&self.ws.theta) {
            Ok(EvalOutcome::Finite(lp)) if lp.is_finite() => {
                let total = lp + log_det;
                if total.is_finite() {
                    Ok(EvalOutcome::Finite(total))
                } else {
                    self.n_nonfinite += 1;
                    Ok(EvalOutcome::OutsideSupport)
                }
            }
            Ok(EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(e) => Err(e),
        }
    }
}

impl<E: GradEvaluator> GradEvaluator for FlattenedEvaluator<'_, E> {
    fn log_density_grad(
        &mut self,
        z: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        let dim = self.transform.dim;
        if z.len() != dim || grad_out.len() != dim {
            return Err(OracleError::DimensionMismatch {
                expected: dim,
                actual: z.len().min(grad_out.len()),
            });
        }
        if !z.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        let log_det = self.transform.forward_into(z, &mut self.ws);
        if !log_det.is_finite() || !self.ws.theta.iter().all(|v| v.is_finite()) {
            self.n_nonfinite += 1;
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.eval_count += 1;
        match self
            .inner
            .log_density_grad(&self.ws.theta, &mut self.grad_buf)
        {
            Ok(EvalOutcome::Finite(lp))
                if lp.is_finite() && self.grad_buf.iter().all(|g| g.is_finite()) =>
            {
                let total = lp + log_det;
                self.transform
                    .vjp_into(z, &self.grad_buf, grad_out, &mut self.ws);
                if total.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                    Ok(EvalOutcome::Finite(total))
                } else {
                    self.n_nonfinite += 1;
                    Ok(EvalOutcome::OutsideSupport)
                }
            }
            Ok(EvalOutcome::Finite(_))
            | Err(OracleError::DomainError { .. } | OracleError::NonFiniteOutput { .. }) => {
                self.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
            Ok(EvalOutcome::OutsideSupport) => Ok(EvalOutcome::OutsideSupport),
            Err(e) => Err(e),
        }
    }
}

// ============================================================================
// Phase 1 Builder: Scout -> Funnel -> Chart -> Whiten -> Shear
// ============================================================================

/// Options controlling Phase 1 geometry construction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Phase1Options {
    /// Whether to run Phase 1B black-box funnel discovery (`T_nc`).
    pub enable_funnel_transform: bool,
    /// Whether to run Phase 1C isolated ridge shear (`T_qtm`).
    pub enable_quadratic_shear: bool,
    /// Optional evaluation cap (0 = automatic budget).
    pub max_evals: usize,
}

impl Default for Phase1Options {
    fn default() -> Self {
        Self {
            enable_funnel_transform: true,
            enable_quadratic_shear: true,
            max_evals: 0,
        }
    }
}

/// Output of Phase 1A typical-set scout.
struct ScoutSummary {
    center: Vec<f64>,
    center_lp: f64,
    center_grad: Vec<f64>,
    scales: Vec<f64>,
    probe_eligible: Vec<bool>,
    starts: Vec<Vec<f64>>,
    diag_prec_est: Vec<f64>,
    init_grad_inf: f64,
}

/// Model-agnostic fallback feasible-start finder invoked ONLY when the initial origin-centered
/// scout finds zero finite points (e.g., hard-wall domain constraints or shifted priors).
///
/// 1. Coordinate-axis rays `±c * e_j` for `c in [1.0, 3.0, 6.0, 12.0]`, scanning `j = 0..dim`
///    in deterministic order and stopping immediately on the first finite point (`O(d)` evals).
/// 2. Expanding-scale isotropic Gaussian draws (`sigma in [1.0, 3.0, 8.0, 20.0]`, 16 draws each)
///    from a disjoint Philox substream.
fn find_feasible_start_fallback<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    dim: usize,
    seed: u64,
    theta_out: &mut [f64],
    grad_out: &mut [f64],
) -> Result<Option<f64>, OracleError> {
    // 1. Coordinate-axis rays ±c * e_j for c in [1.0, 3.0, 6.0, 12.0].
    theta_out.fill(0.0);
    for &c in &[1.0_f64, 3.0, 6.0, 12.0] {
        for j in 0..dim {
            theta_out[j] = c;
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
            theta_out[j] = -c;
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
            theta_out[j] = 0.0;
        }
    }

    // 2. Expanding-scale isotropic Gaussian draws (16 draws per sigma).
    let mut rng = Substream::new(
        seed,
        PhaseDomain::Pilot,
        stage_chain_id(STAGE_SCOUT, 0x000F_0000),
        0,
    );
    for &sigma in &[1.0_f64, 3.0, 8.0, 20.0] {
        for _ in 0..16 {
            for x in theta_out.iter_mut() {
                *x = rng.normal_f64() * sigma;
            }
            if let EvalOutcome::Finite(v) = eval.eval_grad(theta_out, grad_out)? {
                return Ok(Some(v));
            }
        }
    }

    Ok(None)
}

/// Phase 1A: Bounded typical-set scout (`STAGE_SCOUT`, 2-4 starts, <= 8 trust-region steps).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn run_typical_set_scout<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    dim: usize,
    seed: u64,
) -> Result<ScoutSummary, OracleError> {
    let n_starts = if dim <= 64 { 4 } else { 2 };
    let mut visited: Vec<Vec<f64>> = Vec::new();
    let mut best_lp = f64::NEG_INFINITY;
    let mut best_center: Vec<f64> = Vec::new();
    let mut best_grad: Vec<f64> = Vec::new();
    let mut max_abs_grad = vec![0.0_f64; dim];
    let mut grad_sq_sum = vec![0.0_f64; dim];
    let mut grad_count = 0_usize;
    let mut starts_out: Vec<Vec<f64>> = Vec::with_capacity(n_starts);
    let mut init_grad_inf = 1.0_f64;

    let mut grad = vec![0.0; dim];
    let mut cand = vec![0.0; dim];
    let mut cand_grad = vec![0.0; dim];

    let mut record_and_ascend = |eval: &mut CountingEval<'_, E>,
                                 theta: &mut [f64],
                                 grad: &mut [f64],
                                 mut lp: f64,
                                 record_init_grad: bool|
     -> Result<(), OracleError> {
        if record_init_grad {
            init_grad_inf = grad.iter().map(|g| g.abs()).fold(1.0_f64, f64::max);
        }

        visited.push(theta.to_vec());
        if visited.len() == 1 || lp.total_cmp(&best_lp).is_ge() {
            best_lp = lp;
            best_center.clear();
            best_center.extend_from_slice(theta);
            best_grad.clear();
            best_grad.extend_from_slice(grad);
        }
        for j in 0..dim {
            let ag = grad[j].abs();
            if ag > max_abs_grad[j] {
                max_abs_grad[j] = ag;
            }
            grad_sq_sum[j] += ag * ag;
        }
        grad_count += 1;

        // Up to 8 trust-region-capped ascent steps (never collapsing into a degenerate funnel neck).
        let mut trust_radius = 1.0_f64;
        for _step in 0..8 {
            let g_norm = dot(grad, grad).sqrt();
            if g_norm < 1e-6 || !g_norm.is_finite() {
                break;
            }
            let step_scale = (trust_radius / g_norm).min(1.0);
            let mut accepted = false;
            let mut alpha = step_scale;
            for _bt in 0..4 {
                for j in 0..dim {
                    cand[j] = theta[j] + alpha * grad[j];
                }
                if let EvalOutcome::Finite(lp_c) = eval.eval_grad(&cand, &mut cand_grad)?
                    && lp_c > lp
                {
                    theta.copy_from_slice(&cand);
                    grad.copy_from_slice(&cand_grad);
                    lp = lp_c;
                    accepted = true;
                    break;
                }
                alpha *= 0.35;
            }
            if accepted {
                visited.push(theta.to_vec());
                if lp.total_cmp(&best_lp).is_ge() {
                    best_lp = lp;
                    best_center.clear();
                    best_center.extend_from_slice(theta);
                    best_grad.clear();
                    best_grad.extend_from_slice(grad);
                }
                for j in 0..dim {
                    let ag = grad[j].abs();
                    if ag > max_abs_grad[j] {
                        max_abs_grad[j] = ag;
                    }
                    grad_sq_sum[j] += ag * ag;
                }
                grad_count += 1;
                trust_radius = (trust_radius * 1.25).min(2.0);
            } else {
                trust_radius *= 0.5;
                if trust_radius < 1e-3 {
                    break;
                }
            }
        }
        starts_out.push(theta.to_vec());
        Ok(())
    };

    let mut any_found = false;
    for s in 0..n_starts {
        let mut rng = Substream::new(
            seed,
            PhaseDomain::Pilot,
            stage_chain_id(STAGE_SCOUT, s as u32),
            0,
        );
        // Find a finite overdispersed start.
        let mut theta = vec![0.0; dim];
        let mut lp = f64::NEG_INFINITY;
        let mut found = false;
        for attempt in 0..16 {
            let spread = if s == 0 && attempt == 0 {
                // Tiny deterministic jitter off exact [0.0; d] for d <= 64 so symmetric origin
                // saddles never falsely report g_norm == 0 -> converged = true.
                if dim <= 64 { 1e-2 } else { 0.0 }
            } else if attempt < 4 {
                1.5 / ((dim as f64) / 10.0).sqrt().max(1.0)
            } else {
                0.25 / ((dim as f64) / 10.0).sqrt().max(1.0)
            };
            for x in &mut theta {
                *x = rng.normal_f64() * spread;
            }
            if let EvalOutcome::Finite(v) = eval.eval_grad(&theta, &mut grad)? {
                lp = v;
                found = true;
                break;
            }
        }
        if !found {
            continue;
        }
        any_found = true;
        record_and_ascend(eval, &mut theta, &mut grad, lp, s == 0)?;
    }

    // Fallback: ONLY when the initial scout found zero finite points.
    if !any_found {
        let mut theta = vec![0.0; dim];
        if let Some(lp) = find_feasible_start_fallback(eval, dim, seed, &mut theta, &mut grad)? {
            record_and_ascend(eval, &mut theta, &mut grad, lp, true)?;
        }
    }

    if visited.is_empty() {
        return Err(OracleError::DomainError {
            message: "Cascade Phase 1A scout failed to find any finite point".to_owned(),
        });
    }

    // Typical-set center: best visited scout point (with cached lp and gradient).
    let center = best_center;
    let center_lp = best_lp;
    let center_grad = best_grad;

    // Unit-equivariant coordinate scales s_k (NO absolute clip!).
    let n_v = visited.len() as f64;
    let mut scales = vec![1.0; dim];
    let mut probe_eligible = vec![false; dim];
    let mut diag_prec_est = vec![1.0; dim];

    for j in 0..dim {
        let mean_j = visited.iter().map(|v| v[j]).sum::<f64>() / n_v;
        let var_j = if visited.len() > 1 {
            visited
                .iter()
                .map(|v| (v[j] - mean_j) * (v[j] - mean_j))
                .sum::<f64>()
                / (n_v - 1.0)
        } else {
            0.0
        };
        let sd_j = var_j.sqrt();
        if sd_j > 0.0 && sd_j.is_finite() {
            scales[j] = sd_j;
            probe_eligible[j] = true;
            diag_prec_est[j] = 1.0 / (sd_j * sd_j);
        } else if max_abs_grad[j] > 0.0 && max_abs_grad[j].is_finite() {
            let inv_g = 1.0 / max_abs_grad[j];
            scales[j] = inv_g;
            probe_eligible[j] = true;
            diag_prec_est[j] = max_abs_grad[j] * max_abs_grad[j];
        } else {
            scales[j] = 1.0;
            probe_eligible[j] = false;
            diag_prec_est[j] = 1.0;
        }
        if grad_count > 0 && grad_sq_sum[j] > 0.0 {
            let rms_g = (grad_sq_sum[j] / (grad_count as f64)).sqrt();
            if rms_g.is_finite() && rms_g > 0.0 && !var_j.is_normal() {
                diag_prec_est[j] = rms_g * rms_g;
            }
        }
    }

    Ok(ScoutSummary {
        center,
        center_lp,
        center_grad,
        scales,
        probe_eligible,
        starts: starts_out,
        diag_prec_est,
        init_grad_inf,
    })
}

/// Fit `P_ii(x) ~ A * exp(-2 alpha x) + B` (`A > 0, B >= 0`) on 5 strictly monotonic points
/// `(xs, ys)` (`ys > 0`), returning `(alpha, log_a, log_b_opt, r2)`.
fn fit_precision_exp_plus_const(
    xs: &[f64; 5],
    ys: &[f64; 5],
) -> Option<(f64, f64, Option<f64>, f64)> {
    let mut log_ys = [0.0; 5];
    for m in 0..5 {
        if !ys[m].is_finite() || ys[m] <= 0.0 {
            return None;
        }
        log_ys[m] = ys[m].ln();
    }
    let mean_x = xs.iter().sum::<f64>() / 5.0;
    let var_x: f64 = xs.iter().map(|&x| (x - mean_x) * (x - mean_x)).sum();
    if var_x <= 0.0 || !var_x.is_finite() {
        return None;
    }
    let mean_ly = log_ys.iter().sum::<f64>() / 5.0;
    let ss_tot: f64 = log_ys
        .iter()
        .map(|&ly| (ly - mean_ly) * (ly - mean_ly))
        .sum();
    if ss_tot <= 1e-18 || !ss_tot.is_finite() {
        return None;
    }

    // Helper: given B in [0, min_y), fit log(y - B) = log_a - 2*alpha*x by OLS,
    // and return (sse_log_y, alpha, log_a).
    let eval_b = |b: f64| -> (f64, f64, f64) {
        let mut z = [0.0; 5];
        for m in 0..5 {
            let diff = ys[m] - b;
            if diff <= 0.0 || !diff.is_finite() {
                return (f64::INFINITY, 0.0, 0.0);
            }
            z[m] = diff.ln();
        }
        let mean_z = z.iter().sum::<f64>() / 5.0;
        let cov_xz: f64 = xs
            .iter()
            .zip(z.iter())
            .map(|(&x, &zm)| (x - mean_x) * (zm - mean_z))
            .sum();
        let slope = cov_xz / var_x;
        let alpha = -0.5 * slope;
        let log_a = mean_z - slope * mean_x;
        let mut sse = 0.0;
        for m in 0..5 {
            let pred_log = if b > 0.0 {
                log_add_exp(log_a - 2.0 * alpha * xs[m], b.ln())
            } else {
                log_a - 2.0 * alpha * xs[m]
            };
            let err = log_ys[m] - pred_log;
            sse += err * err;
        }
        (sse, alpha, log_a)
    };

    // 1. Exact B = 0 fit (early-exit only when machine-precision pure exponential).
    let (sse0, alpha0, log_a0) = eval_b(0.0);
    let r2_0 = 1.0 - sse0 / ss_tot;
    if sse0 <= 1e-12 * ss_tot && alpha0.is_finite() && log_a0.is_finite() {
        return Some((alpha0, log_a0, None, r2_0));
    }

    // 2. 1D golden-section search over B in [0, 0.999 * min_y].
    let min_y = ys.iter().copied().fold(f64::INFINITY, f64::min);
    let mut lo = 0.0_f64;
    let mut hi = 0.999 * min_y;
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - inv_phi * (hi - lo);
    let mut d = lo + inv_phi * (hi - lo);
    let mut fc = eval_b(c).0;
    let mut fd = eval_b(d).0;
    for _ in 0..48 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - inv_phi * (hi - lo);
            fc = eval_b(c).0;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + inv_phi * (hi - lo);
            fd = eval_b(d).0;
        }
    }
    let b_best = f64::midpoint(lo, hi);
    let (sse_b, alpha_b, log_a_b) = eval_b(b_best);
    let r2_b = 1.0 - sse_b / ss_tot;

    // Snap to exact B = 0 only if B > 0 does not meaningfully reduce SSE or is negligible.
    if sse_b >= 0.5 * sse0 || b_best <= 1e-6 * min_y {
        if alpha0.is_finite() && log_a0.is_finite() {
            Some((alpha0, log_a0, None, r2_0))
        } else {
            None
        }
    } else if alpha_b.is_finite() && log_a_b.is_finite() && b_best > 0.0 {
        Some((alpha_b, log_a_b, Some(b_best.ln()), r2_b))
    } else {
        None
    }
}

/// Estimate diagonal precision vector `P_ii(theta)` via Rademacher or coordinate central-diff.
fn estimate_diag_precision_at<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    theta: &[f64],
    scales: &[f64],
    rng: &mut Substream,
    use_exact_coords: bool,
) -> Result<Option<Vec<f64>>, OracleError> {
    let d = theta.len();
    let mut g_plus = vec![0.0; d];
    let mut g_minus = vec![0.0; d];
    let mut pt = theta.to_vec();

    if use_exact_coords {
        let mut prec = vec![0.0; d];
        for i in 0..d {
            let h = (1e-4 * scales[i].max(theta[i].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            pt[i] = theta[i] + h;
            let r_p = eval.eval_grad(&pt, &mut g_plus)?;
            pt[i] = theta[i] - h;
            let r_m = eval.eval_grad(&pt, &mut g_minus)?;
            pt[i] = theta[i];
            match (r_p, r_m) {
                (EvalOutcome::Finite(_), EvalOutcome::Finite(_)) => {
                    prec[i] = -(g_plus[i] - g_minus[i]) / (2.0 * h);
                }
                _ => return Ok(None),
            }
        }
        return Ok(Some(prec));
    }

    // Hutchinson/Rademacher diagonal estimator (4 probes = 8 grad evals).
    let n_probes = 4_usize;
    let mut acc = vec![0.0; d];
    let mut v = vec![0.0; d];
    for _ in 0..n_probes {
        for j in 0..d {
            v[j] = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
        }
        let h = 1e-4;
        for j in 0..d {
            pt[j] = theta[j] + h * v[j];
        }
        let r_p = eval.eval_grad(&pt, &mut g_plus)?;
        for j in 0..d {
            pt[j] = theta[j] - h * v[j];
        }
        let r_m = eval.eval_grad(&pt, &mut g_minus)?;
        match (r_p, r_m) {
            (EvalOutcome::Finite(_), EvalOutcome::Finite(_)) => {
                for j in 0..d {
                    let hv_j = -(g_plus[j] - g_minus[j]) / (2.0 * h);
                    acc[j] += v[j] * hv_j;
                }
            }
            _ => return Ok(None),
        }
    }
    #[allow(clippy::cast_precision_loss)]
    for x in &mut acc {
        *x /= n_probes as f64;
    }
    Ok(Some(acc))
}

/// Phase 1B: Single-budget black-box funnel discovery (`STAGE_FUNNEL`).
///
/// Charges all funnel probing work (prescreen, 5-point stencils, hub demotion, Laplace anchor
/// fitting, and deep-neck location coupling) against a single shared `funnel_budget`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn discover_funnel_transform<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    scout: &ScoutSummary,
    seed: u64,
    funnel_budget: usize,
) -> Result<FunnelTransform, OracleError> {
    let d = scout.center.len();
    if d < 2 || funnel_budget < 4 {
        return Ok(FunnelTransform::identity(d));
    }
    let start_evals = eval.eval_count;
    let prescreen_budget = (4 * d).min(256).min(funnel_budget);
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_FUNNEL, 0), 0);

    // 1. Pre-screen candidate parents (capped at top-16 scout variance when d > 32,
    // and top-8 candidate parents after 2-point curvature-variation pre-screen).
    let mut candidate_coords: Vec<usize> = (0..d).filter(|&k| scout.probe_eligible[k]).collect();
    if candidate_coords.len() > 16 {
        candidate_coords.sort_by(|&a, &b| scout.scales[b].total_cmp(&scout.scales[a]));
        candidate_coords.truncate(16);
    }

    // Fast 2-point Rademacher curvature-variation pre-screen capped at <= min(4d, 256) grad evals.
    // Uses 1 paired Rademacher probe (with v_k = 0) at +/- 1.5 * s_k (4 grad evals per parent),
    // so all d <= 64 candidates are screened within min(4d, 256) evals, and non-funnel targets
    // exit immediately without running any 5-point stencil.
    let mut prescreen_scores: Vec<(usize, f64)> = Vec::new();
    let mut g_p = vec![0.0; d];
    let mut g_m = vec![0.0; d];
    let mut pt = scout.center.clone();
    let mut p_plus = vec![0.0; d];
    let mut p_minus = vec![0.0; d];

    let mut base_rad = vec![0.0; d];
    for x in &mut base_rad {
        *x = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
    }

    for &k in &candidate_coords {
        if eval.eval_count.saturating_sub(start_evals) + 4 > prescreen_budget {
            break;
        }
        p_plus.fill(0.0);
        p_minus.fill(0.0);
        let mut ok = true;
        for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
            let h = 1e-4;
            for j in 0..d {
                let vj = if j == k { 0.0 } else { base_rad[j] };
                pt[j] = scout.center[j] + h * vj;
            }
            pt[k] = scout.center[k] + sign * scout.scales[k];
            let rp = eval.eval_grad(&pt, &mut g_p)?;
            for j in 0..d {
                let vj = if j == k { 0.0 } else { base_rad[j] };
                pt[j] = scout.center[j] - h * vj;
            }
            pt[k] = scout.center[k] + sign * scout.scales[k];
            let rm = eval.eval_grad(&pt, &mut g_m)?;
            if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                for j in 0..d {
                    if j != k {
                        target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h)) * base_rad[j];
                    }
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut max_delta = 0.0_f64;
        for i in 0..d {
            if i == k {
                continue;
            }
            if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                if delta.is_finite() && delta > max_delta {
                    max_delta = delta;
                }
            }
        }
        if max_delta > 0.5 {
            prescreen_scores.push((k, max_delta));
        }
    }

    if prescreen_scores.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }
    prescreen_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    prescreen_scores.truncate(4);

    // 2. Physical-unit 5-point stencil theta_k(t) = theta_k^(0) + t * s_k, t in {-2,-1,0,1,2}.
    // Use exact coordinate diagonal Hessian for small d <= 16, else 4-probe Rademacher.
    #[allow(clippy::items_after_statements)]
    struct CandidateEdge {
        parent: usize,
        child: usize,
        alpha: f64,
        log_a: f64,
        log_b: Option<f64>,
        r2: f64,
        strength: f64, // s_k * |d/d(theta_k) log P_ii|
    }

    let mut parent_stencils: Vec<(usize, [f64; 5], Vec<[f64; 5]>)> = Vec::new();
    let use_exact = d <= 16;

    for &(k, _) in &prescreen_scores {
        let used = eval.eval_count.saturating_sub(start_evals);
        let exact_this = use_exact && used + 10 * d <= funnel_budget;
        let est_cost = if exact_this { 10 * d } else { 40 };
        if used + est_cost > funnel_budget {
            break;
        }
        let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
        let mut xs = [0.0; 5];
        let mut p_table = vec![[0.0; 5]; d];
        let mut ok = true;
        for (m, &t) in ts.iter().enumerate() {
            let mut st = scout.center.clone();
            st[k] += t * scout.scales[k];
            xs[m] = st[k];
            let mut probe_rng = Substream::new(
                seed,
                PhaseDomain::Pilot,
                stage_chain_id(STAGE_FUNNEL, (k as u32) + 1),
                0,
            );
            if let Some(prec) =
                estimate_diag_precision_at(eval, &st, &scout.scales, &mut probe_rng, exact_this)?
            {
                for i in 0..d {
                    p_table[i][m] = prec[i];
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            parent_stencils.push((k, xs, p_table));
        }
    }

    if parent_stencils.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Lookup for reverse sensitivity s_i * |d/d(theta_i) log P_kk|.
    let sensitivity = |p_idx: usize, c_idx: usize| -> f64 {
        for (k, _xs, p_table) in &parent_stencils {
            if *k == p_idx {
                let ym = p_table[c_idx][0];
                let yp = p_table[c_idx][4];
                if ym > 0.0 && yp > 0.0 {
                    // s_k * |(log P(+2) - log P(-2)) / (4 s_k)| = |log P(+2) - log P(-2)| / 4
                    return (yp.ln() - ym.ln()).abs() * 0.25;
                }
            }
        }
        0.0
    };

    let mut edges: Vec<CandidateEdge> = Vec::new();
    for &(k, ref xs, ref p_table) in &parent_stencils {
        for i in 0..d {
            if i == k {
                continue;
            }
            let ys = &p_table[i];
            if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                continue;
            }
            // 1. Strict 5-point monotonicity.
            let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
            let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
            if !strictly_inc && !strictly_dec {
                continue;
            }
            let log_p_m2 = ys[0].ln();
            let log_p_0 = ys[2].ln();
            let log_p_p2 = ys[4].ln();
            let delta = log_p_p2 - log_p_m2;
            if delta.abs() <= 1.5 {
                continue;
            }
            // 2. One-sided non-concavity: log P(+2) + log P(-2) - 2 log P(0) >= -0.35 |delta|.
            if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
                continue;
            }
            // 3. Physical-unit fit P_ii(theta_k) ~ A_i e^{-2 alpha_i theta_k} + B_i, R^2 >= 0.90.
            let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(xs, ys) else {
                continue;
            };
            if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 {
                continue;
            }
            // 4. Unit-invariant asymmetry: s_k |d_k log P_ii| > 3 s_i |d_i log P_kk|.
            let fwd_sens = delta.abs() * 0.25;
            let rev_sens = sensitivity(i, k);
            if fwd_sens <= 3.0 * rev_sens {
                continue;
            }
            edges.push(CandidateEdge {
                parent: k,
                child: i,
                alpha,
                log_a,
                log_b,
                r2,
                strength: fwd_sens,
            });
        }
    }

    if edges.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Greedy descending cycle-free DAG selection (at most one scale parent per child).
    edges.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    let mut parent_of: Vec<Option<usize>> = vec![None; d];
    let mut selected: Vec<CandidateEdge> = Vec::new();
    for edge in edges {
        if parent_of[edge.child].is_some() {
            continue;
        }
        // Check cycle: walk ancestors of `edge.parent`; if we reach `edge.child`, reject.
        let mut cur = Some(edge.parent);
        let mut creates_cycle = false;
        while let Some(node) = cur {
            if node == edge.child {
                creates_cycle = true;
                break;
            }
            cur = parent_of[node];
        }
        if !creates_cycle {
            parent_of[edge.child] = Some(edge.parent);
            selected.push(edge);
        }
    }

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Demote shared hierarchical location hubs (e.g. group mean `mu` coupled to J >= 2 leaves
    // with H_{mu,mu} ~ sum_j |H_{mu,j}|) from C back into R so only true scale-children remain
    // in C and hubs become location parents in R.
    let mut parent_list: Vec<usize> = selected.iter().map(|e| e.parent).collect();
    parent_list.sort_unstable();
    parent_list.dedup();
    let mut demoted = vec![false; d];
    for &k in &parent_list {
        let mut ch_idx: Vec<usize> = selected
            .iter()
            .enumerate()
            .filter(|(_, e)| e.parent == k)
            .map(|(idx, _)| idx)
            .collect();
        if ch_idx.len() < 3 {
            continue;
        }
        let avg_alpha =
            ch_idx.iter().map(|&idx| selected[idx].alpha).sum::<f64>() / (ch_idx.len() as f64);
        let mut theta_neck = scout.center.clone();
        theta_neck[k] += if avg_alpha > 0.0 {
            -2.0 * scout.scales[k]
        } else {
            2.0 * scout.scales[k]
        };
        let eval_neck_prec = |e: &CandidateEdge| -> f64 {
            let log_p = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * theta_neck[k],
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * theta_neck[k], lb),
            };
            log_p.exp()
        };
        // Sort candidate children descending by deep-neck precision (a shared hub of J leaves
        // has ~J times higher precision than each leaf).
        ch_idx.sort_by(|&a, &b| {
            eval_neck_prec(&selected[b]).total_cmp(&eval_neck_prec(&selected[a]))
        });
        let n_check = ch_idx.len().min(3);
        for &cand_edge_idx in ch_idx.iter().take(n_check) {
            if eval.eval_count.saturating_sub(start_evals) + 2 > funnel_budget {
                break;
            }
            let a = selected[cand_edge_idx].child;
            let p_aa = eval_neck_prec(&selected[cand_edge_idx]);
            if !p_aa.is_finite() || p_aa <= 0.0 {
                continue;
            }
            let h = (1e-4 * scout.scales[a].max(theta_neck[a].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            let mut pt_p = theta_neck.clone();
            let mut pt_m = theta_neck.clone();
            pt_p[a] += h;
            pt_m[a] -= h;
            let rp = eval.eval_grad(&pt_p, &mut g_p)?;
            let rm = eval.eval_grad(&pt_m, &mut g_m)?;
            if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                continue;
            }
            let mut strong_neighbors = 0_usize;
            let mut sum_abs_h = 0.0_f64;
            for &other_idx in &ch_idx {
                let j = selected[other_idx].child;
                if j == a || demoted[j] {
                    continue;
                }
                let h_ja = ((g_p[j] - g_m[j]) / (2.0 * h)).abs();
                let p_jj = eval_neck_prec(&selected[other_idx]);
                if h_ja.is_finite() && p_jj > 0.0 && p_jj.is_finite() {
                    let corr = h_ja / (p_aa * p_jj).sqrt();
                    if corr > 0.20 {
                        strong_neighbors += 1;
                        sum_abs_h += h_ja;
                    }
                }
            }
            if strong_neighbors >= 2 && (sum_abs_h / p_aa) > 0.50 {
                demoted[a] = true;
            }
        }
    }
    selected.retain(|e| !demoted[e.child]);

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Rebuild parent_of after hub demotion.
    let mut parent_of_post: Vec<Option<usize>> = vec![None; d];
    for e in &selected {
        parent_of_post[e.child] = Some(e.parent);
    }

    // Pass 2 (3-level nested funnel DAG discovery, e.g. hyper_sd -> group_sd_j -> theta_jk):
    // Probe newly discovered Pass-1 children as candidate parents of unassigned coordinates
    // while reserving >= 40% of funnel_budget for Laplace anchor fitting & location discovery.
    let pass2_eval_cap = (funnel_budget * 3) / 5;
    let mut probed_parents = vec![false; d];
    for &(k, _, _) in &parent_stencils {
        probed_parents[k] = true;
    }
    let mut pass2_candidates: Vec<usize> = selected
        .iter()
        .map(|e| e.child)
        .filter(|&c| !probed_parents[c])
        .collect();
    pass2_candidates.sort_unstable();
    pass2_candidates.dedup();
    pass2_candidates.truncate(8);

    if !pass2_candidates.is_empty()
        && eval.eval_count.saturating_sub(start_evals) + 8 <= pass2_eval_cap
    {
        let mut pass2_prescreen: Vec<(usize, f64, f64)> = Vec::new();
        for &k in &pass2_candidates {
            if eval.eval_count.saturating_sub(start_evals) + 4 > pass2_eval_cap {
                break;
            }
            let eff_scale = scout.scales[k].clamp(0.5, 5.0);
            let mut p_plus = vec![0.0; d];
            let mut p_minus = vec![0.0; d];
            let mut ok = true;
            for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
                let h = 1e-4;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { base_rad[j] };
                    pt[j] = scout.center[j] + h * vj;
                }
                pt[k] = scout.center[k] + sign * eff_scale;
                let rp = eval.eval_grad(&pt, &mut g_p)?;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { base_rad[j] };
                    pt[j] = scout.center[j] - h * vj;
                }
                pt[k] = scout.center[k] + sign * eff_scale;
                let rm = eval.eval_grad(&pt, &mut g_m)?;
                if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                    for j in 0..d {
                        if j != k {
                            target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h)) * base_rad[j];
                        }
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut max_delta = 0.0_f64;
            for i in 0..d {
                if i == k || parent_of_post[i].is_some() || demoted[i] {
                    continue;
                }
                if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                    let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                    if delta.is_finite() && delta > max_delta {
                        max_delta = delta;
                    }
                }
            }
            if max_delta > 1.2 {
                pass2_prescreen.push((k, max_delta, eff_scale));
            }
        }

        pass2_prescreen.sort_by(|a, b| b.1.total_cmp(&a.1));
        pass2_prescreen.truncate(2);

        let mut pass2_stencils: Vec<(usize, [f64; 5], Vec<[f64; 5]>)> = Vec::new();
        for &(k, _, eff_scale) in &pass2_prescreen {
            let used = eval.eval_count.saturating_sub(start_evals);
            let exact_this = false;
            let est_cost = 40;
            if used + est_cost > pass2_eval_cap {
                break;
            }
            let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
            let mut xs = [0.0; 5];
            let mut p_table = vec![[0.0; 5]; d];
            let mut ok = true;
            for (m, &t) in ts.iter().enumerate() {
                let mut st = scout.center.clone();
                st[k] += t * eff_scale;
                xs[m] = st[k];
                let mut probe_rng = Substream::new(
                    seed,
                    PhaseDomain::Pilot,
                    stage_chain_id(STAGE_FUNNEL, (d + k) as u32 + 1),
                    0,
                );
                if let Some(prec) = estimate_diag_precision_at(
                    eval,
                    &st,
                    &scout.scales,
                    &mut probe_rng,
                    exact_this,
                )? {
                    for i in 0..d {
                        p_table[i][m] = prec[i];
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                pass2_stencils.push((k, xs, p_table));
            }
        }

        if !pass2_stencils.is_empty() {
            let all_stencils_sensitivity = |p_idx: usize, c_idx: usize| -> f64 {
                for (k, _xs, p_table) in parent_stencils.iter().chain(pass2_stencils.iter()) {
                    if *k == p_idx {
                        let ym = p_table[c_idx][0];
                        let yp = p_table[c_idx][4];
                        if ym > 0.0 && yp > 0.0 {
                            return (yp.ln() - ym.ln()).abs() * 0.25;
                        }
                    }
                }
                0.0
            };

            let mut pass2_edges: Vec<CandidateEdge> = Vec::new();
            for &(k, ref xs, ref p_table) in &pass2_stencils {
                for i in 0..d {
                    if i == k || parent_of_post[i].is_some() || demoted[i] {
                        continue;
                    }
                    let ys = &p_table[i];
                    if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                        continue;
                    }
                    let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
                    let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
                    if !strictly_inc && !strictly_dec {
                        continue;
                    }
                    let log_p_m2 = ys[0].ln();
                    let log_p_0 = ys[2].ln();
                    let log_p_p2 = ys[4].ln();
                    let delta = log_p_p2 - log_p_m2;
                    if delta.abs() <= 1.5 {
                        continue;
                    }
                    if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
                        continue;
                    }
                    let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(xs, ys)
                    else {
                        continue;
                    };
                    if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 {
                        continue;
                    }
                    let fwd_sens = delta.abs() * 0.25;
                    let rev_sens = all_stencils_sensitivity(i, k);
                    if fwd_sens <= 3.0 * rev_sens {
                        continue;
                    }
                    pass2_edges.push(CandidateEdge {
                        parent: k,
                        child: i,
                        alpha,
                        log_a,
                        log_b,
                        r2,
                        strength: fwd_sens,
                    });
                }
            }

            pass2_edges.sort_by(|a, b| b.strength.total_cmp(&a.strength));
            for edge in pass2_edges {
                if parent_of_post[edge.child].is_some() {
                    continue;
                }
                let mut cur = Some(edge.parent);
                let mut creates_cycle = false;
                while let Some(node) = cur {
                    if node == edge.child {
                        creates_cycle = true;
                        break;
                    }
                    cur = parent_of_post[node];
                }
                if !creates_cycle {
                    parent_of_post[edge.child] = Some(edge.parent);
                    selected.push(edge);
                }
            }
        }
    }

    // Track scale children `C` so R = {0..d} \ C is fixed during Laplace anchor & neck probing.
    let mut is_child = vec![false; d];
    for e in &selected {
        is_child[e.child] = true;
    }

    // Group children by parent for 1D Laplace-marginalized anchor c_k.
    let mut unique_parents: Vec<usize> = selected.iter().map(|e| e.parent).collect();
    unique_parents.sort_unstable();
    unique_parents.dedup();

    let mut parent_anchors = vec![0.0_f64; d];
    let mut parent_r_modes = scout.center.clone();
    let mut child_cond_modes = scout.center.clone();

    for &k in &unique_parents {
        let ch_edges: Vec<&CandidateEdge> = selected.iter().filter(|e| e.parent == k).collect();
        let step_k = scout.scales[k].max(0.5);
        let mut lo_k = scout.center[k] - 4.0 * step_k;
        let mut hi_k = scout.center[k] + 4.0 * step_k;

        // Evaluate 1D Laplace-marginalized objective:
        // g_k(theta_k) = l_u(theta_hat(theta_k)) - 0.5 * sum_{i in ch(k)} log P_ii(theta_k)
        // solving the conditional mode over both ch(k) and non-child coordinates R \ {k}.
        let non_k_r: Vec<usize> = (0..d).filter(|&i| !is_child[i] && i != k).collect();
        let optimize_cond_at = |eval: &mut CountingEval<'_, E>,
                                tk: f64|
         -> Result<(Vec<f64>, f64, f64), OracleError> {
            let mut pt_k = scout.center.clone();
            pt_k[k] = tk;
            let mut g = vec![0.0; d];
            let mut sum_log_p = 0.0;
            let mut p_ch = Vec::with_capacity(ch_edges.len());
            for e in &ch_edges {
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * tk,
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * tk, lb),
                };
                sum_log_p += log_p_ii;
                p_ch.push((e.child, log_p_ii.exp()));
            }

            // First solve children given initial R, then optimize R \ {k} + ch(k) jointly via
            // damped coordinate Newton with Barzilai-Borwein secant steps on R \ {k}.
            let mut prev_r: Option<(Vec<f64>, Vec<f64>)> = None;
            let mut best_lp = f64::NEG_INFINITY;
            let mut best_pt = pt_k.clone();

            let n_iters = if !non_k_r.is_empty() && non_k_r.len() <= 16 {
                8
            } else {
                2
            };
            for iter in 0..n_iters {
                if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                    break;
                }
                let lp_cur = match eval.eval_grad(&pt_k, &mut g)? {
                    EvalOutcome::Finite(v) => v,
                    EvalOutcome::OutsideSupport => {
                        return Ok((best_pt, f64::NEG_INFINITY, sum_log_p));
                    }
                };
                if lp_cur > best_lp {
                    best_lp = lp_cur;
                    best_pt.clone_from(&pt_k);
                }
                if iter + 1 == n_iters {
                    break;
                }
                // Exact 1-step conditional Newton on children given current R.
                for &(ci, p_ii) in &p_ch {
                    if p_ii > 0.0 && p_ii.is_finite() {
                        let step =
                            (g[ci] / p_ii).clamp(-50.0 * scout.scales[ci], 50.0 * scout.scales[ci]);
                        pt_k[ci] += step;
                    }
                }
                if !non_k_r.is_empty() && non_k_r.len() <= 16 {
                    if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                        break;
                    }
                    // Re-evaluate gradient at updated children so g[ri] is the exact profile gradient
                    // d/d(theta_r) l_u(theta_r, theta_hat_C(theta_r)) by the Envelope Theorem!
                    let EvalOutcome::Finite(lp_after_c) = eval.eval_grad(&pt_k, &mut g)? else {
                        break;
                    };
                    if lp_after_c > best_lp {
                        best_lp = lp_after_c;
                        best_pt.clone_from(&pt_k);
                    }
                    let cur_r: Vec<f64> = non_k_r.iter().map(|&ri| pt_k[ri]).collect();
                    let cur_gr: Vec<f64> = non_k_r.iter().map(|&ri| g[ri]).collect();
                    let step_scale = if let Some((ref pr, ref pgr)) = prev_r {
                        let mut ss = 0.0;
                        let mut sy = 0.0;
                        for idx in 0..non_k_r.len() {
                            let dr = cur_r[idx] - pr[idx];
                            let dg = pgr[idx] - cur_gr[idx];
                            ss += dr * dr;
                            sy += dr * dg;
                        }
                        if sy > 1e-12 && ss > 1e-18 {
                            (ss / sy).clamp(1e-3, 100.0)
                        } else {
                            1.0
                        }
                    } else {
                        1.0
                    };
                    prev_r = Some((cur_r, cur_gr.clone()));
                    let mut max_step = 0.0_f64;
                    for (idx, &ri) in non_k_r.iter().enumerate() {
                        let delta = (step_scale * cur_gr[idx])
                            .clamp(-25.0 * scout.scales[ri], 25.0 * scout.scales[ri]);
                        pt_k[ri] += delta;
                        max_step = max_step.max(delta.abs());
                    }
                    if max_step < 1e-5 {
                        break;
                    }
                }
            }
            Ok((best_pt, best_lp, sum_log_p))
        };

        let eval_laplace = |eval: &mut CountingEval<'_, E>, tk: f64| -> Result<f64, OracleError> {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                return Ok(f64::NEG_INFINITY);
            }
            let (_pt, best_lp, sum_log_p) = optimize_cond_at(eval, tk)?;
            if !best_lp.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            Ok(best_lp - 0.5 * sum_log_p)
        };

        // If shared funnel budget is already exhausted, anchor at scout center without extra probes.
        if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
            parent_anchors[k] = scout.center[k];
            continue;
        }

        // Expand bracket if scout drifted into the funnel neck so the marginal mode is interior.
        let mut f_lo = eval_laplace(eval, lo_k)?;
        let mut f_mid = eval_laplace(eval, f64::midpoint(lo_k, hi_k))?;
        let mut f_hi = eval_laplace(eval, hi_k)?;
        for _ in 0..6 {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                break;
            }
            let span = hi_k - lo_k;
            if f_hi > f_mid && f_hi >= f_lo {
                lo_k = f64::midpoint(lo_k, hi_k);
                f_lo = f_mid;
                f_mid = f_hi;
                hi_k += span;
                f_hi = eval_laplace(eval, hi_k)?;
            } else if f_lo > f_mid && f_lo > f_hi {
                hi_k = f64::midpoint(lo_k, hi_k);
                f_hi = f_mid;
                f_mid = f_lo;
                lo_k -= span;
                f_lo = eval_laplace(eval, lo_k)?;
            } else {
                break;
            }
        }

        // Golden-section maximization of g_k(theta_k) on [lo_k, hi_k].
        let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
        let mut a = lo_k;
        let mut b = hi_k;
        let mut c = b - inv_phi * (b - a);
        let mut d_pt = a + inv_phi * (b - a);
        let mut fc = eval_laplace(eval, c)?;
        let mut fd = eval_laplace(eval, d_pt)?;
        for _ in 0..16 {
            if eval.eval_count.saturating_sub(start_evals) >= funnel_budget {
                break;
            }
            if fc > fd {
                b = d_pt;
                d_pt = c;
                fd = fc;
                c = b - inv_phi * (b - a);
                fc = eval_laplace(eval, c)?;
            } else {
                a = c;
                c = d_pt;
                fc = fd;
                d_pt = a + inv_phi * (b - a);
                fd = eval_laplace(eval, d_pt)?;
            }
        }
        let c_k = f64::midpoint(a, b);
        parent_anchors[k] = c_k;

        // Record conditional mode of R at c_k as location anchor theta_a^*.
        if eval.eval_count.saturating_sub(start_evals) < funnel_budget {
            let (pt_at_ck, _, _) = optimize_cond_at(eval, c_k)?;
            for &ri in &non_k_r {
                parent_r_modes[ri] = pt_at_ck[ri];
            }
        }

        // Compute conditional child modes at deep neck (eliminates O(1) offset in the narrow neck).
        let avg_alpha = ch_edges.iter().map(|e| e.alpha).sum::<f64>() / (ch_edges.len() as f64);
        let mut pt_neck = parent_r_modes.clone();
        pt_neck[k] = c_k
            + if avg_alpha > 0.0 {
                -5.0 * step_k
            } else {
                5.0 * step_k
            };
        let mut g = vec![0.0; d];
        if eval.eval_count.saturating_sub(start_evals) < funnel_budget
            && let EvalOutcome::Finite(_) = eval.eval_grad(&pt_neck, &mut g)?
        {
            for e in &ch_edges {
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
                };
                let p_ii = log_p_ii.exp();
                if p_ii > 0.0 && p_ii.is_finite() {
                    let step = (g[e.child] / p_ii)
                        .clamp(-50.0 * scout.scales[e.child], 50.0 * scout.scales[e.child]);
                    child_cond_modes[e.child] = pt_neck[e.child] + step;
                }
            }
        }
    }

    // Independent deep-neck location-parent discovery for a in R \ {p(i)}.
    let r_coords: Vec<usize> = (0..d).filter(|&i| !is_child[i]).collect();
    let mut loc_map: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); d];

    // Probe columns of H(theta_neck) for candidate location parents a in R (capped at 16).
    for &k in &unique_parents {
        let ch_edges: Vec<&CandidateEdge> = selected.iter().filter(|e| e.parent == k).collect();
        if ch_edges.is_empty() {
            continue;
        }
        let step_k = scout.scales[k].max(0.5);
        let avg_alpha = ch_edges.iter().map(|e| e.alpha).sum::<f64>() / (ch_edges.len() as f64);
        let mut theta_neck = parent_r_modes.clone();
        // Move parent k deep into the narrow neck (high precision side).
        theta_neck[k] = parent_anchors[k]
            + if avg_alpha > 0.0 {
                -5.0 * step_k
            } else {
                5.0 * step_k
            };

        let loc_candidates: Vec<usize> = r_coords
            .iter()
            .copied()
            .filter(|&a| a != k)
            .take(16)
            .collect();

        for a in loc_candidates {
            if eval.eval_count.saturating_sub(start_evals) + 2 > funnel_budget {
                break;
            }
            let h = (1e-4 * scout.scales[a].max(theta_neck[a].abs()).max(1e-2)).clamp(1e-6, 1e-2);
            let mut pt_p = theta_neck.clone();
            let mut pt_m = theta_neck.clone();
            pt_p[a] += h;
            pt_m[a] -= h;
            let rp = eval.eval_grad(&pt_p, &mut g_p)?;
            let rm = eval.eval_grad(&pt_m, &mut g_m)?;
            if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                continue;
            }
            for e in &ch_edges {
                let i = e.child;
                let h_ia = (g_p[i] - g_m[i]) / (2.0 * h); // d^2 l / d(theta_i) d(theta_a)
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * theta_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * theta_neck[k], lb),
                };
                let p_ii = log_p_ii.exp(); // = -H_ii
                if p_ii > 0.0 && p_ii.is_finite() && h_ia.is_finite() {
                    let w_ia = h_ia / p_ii; // = -H_ia / H_ii
                    if w_ia.is_finite()
                        && w_ia.abs() * (scout.scales[a] / scout.scales[i].max(1e-12)) > 0.10
                    {
                        loc_map[i].push((a, w_ia, parent_r_modes[a]));
                    }
                }
            }
        }
    }

    // Topological sort over both scale-parent and location-parent DAG edges, with R strictly before C.
    let mut edge_pairs = Vec::with_capacity(selected.len());
    for e in &selected {
        edge_pairs.push((e.parent, e.child));
        for &(a, _, _) in &loc_map[e.child] {
            edge_pairs.push((a, e.child));
        }
    }
    let order = funnel_topological_order(d, &edge_pairs);

    let mut children = Vec::with_capacity(selected.len());
    for e in selected {
        children.push(FunnelChild {
            child_idx: e.child,
            parent_idx: e.parent,
            alpha: e.alpha,
            anchor_c: parent_anchors[e.parent],
            log_a: e.log_a,
            log_b: e.log_b,
            fit_r2: e.r2,
            loc_offset: child_cond_modes[e.child],
            loc_parents: std::mem::take(&mut loc_map[e.child]),
        });
    }

    Ok(FunnelTransform::from_parts(d, order, children))
}

/// Partition `{0..d}` with all roots `R = {0..d} \ C` strictly before children `C`,
/// followed by `C` in parent-before-child topological order via `O(d + E)` Kahn's queue
/// over all scale-parent and location-parent edges.
fn funnel_topological_order(d: usize, edges: &[(usize, usize)]) -> Vec<usize> {
    let mut in_deg = vec![0_usize; d];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); d];
    for &(parent, child) in edges {
        if parent < d && child < d && !adj[parent].contains(&child) {
            in_deg[child] += 1;
            adj[parent].push(child);
        }
    }
    let mut order = Vec::with_capacity(d);
    let mut queue = std::collections::VecDeque::with_capacity(d);
    for (i, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            order.push(i);
            queue.push_back(i);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &ch in &adj[u] {
            in_deg[ch] = in_deg[ch].saturating_sub(1);
            if in_deg[ch] == 0 {
                order.push(ch);
                queue.push_back(ch);
            }
        }
    }
    order
}

/// Phase 1B (High-D, `dim >= 256`): `O(1)`-budget (`<= 40` evals) black-box funnel detector.
///
/// Uses a 4-stage pipeline with strictly linear `O(d)` flops and memory:
/// - Stage 1 (8 evals): 3rd-order Hutchinson trace-gradient (`R = 4`, `h = 1e-3`) + Gate #1
///   (`max_k score[k] < 0.5` exits in 8 evals on any correlated Gaussian).
/// - Stage 2 (4 evals): 1 shared Rademacher central-diff pair at `theta^(0) +/- 1.5 s_k e_k` +
///   Gate #2 (`n_strong < 2 && max_score < 5.0 * median_score` exits in 12 evals on uniform
///   coordinatewise non-Gaussian targets such as Sinh-Arcsinh).
/// - Stage 3 (19 evals): Hub exclusion (`score[runner_up] > 15.0 * median_score` -> `v[hub] = 0`)
///   and `R_f = 3` matched forward-difference probes at `t in {-2, -1, 0, +1, +2}` reusing cached
///   `g_0` at `t = 0`, followed by strict 5-point monotonicity, `|Delta log P| > 1.5`,
///   one-sided non-concavity, and `fit_precision_exp_plus_const` (`R^2 >= 0.90`).
/// - Stage 4 (<= 9 evals): 1D Laplace anchor `c_k` at `t in {-2, 0, +2}` with 1 Newton step on
///   children + deep-neck `loc_offset` and optional `hub_suspect` location coupling `w_{i, hub}`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn discover_funnel_transform_highd<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    scout: &ScoutSummary,
    seed: u64,
    budget: usize,
) -> Result<FunnelTransform, OracleError> {
    let d = scout.center.len();
    let max_budget = budget.min(40);
    if d < 2 || max_budget < 8 {
        return Ok(FunnelTransform::identity(d));
    }
    let start_evals = eval.eval_count;
    let mut rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_FUNNEL, 0), 0);

    let safe_scale = |j: usize| -> f64 {
        let s = scout.scales[j];
        if s.is_finite() && s > 0.0 { s } else { 1.0 }
    };

    // Reuse cached scout gradient at `scout.center` (0 extra evals).
    let mut g0 = vec![0.0_f64; d];
    let mut lp0 = scout.center_lp;
    if scout.center_grad.len() == d {
        g0.copy_from_slice(&scout.center_grad);
    } else {
        if eval.eval_count.saturating_sub(start_evals) + 1 > max_budget {
            return Ok(FunnelTransform::identity(d));
        }
        match eval.eval_grad(&scout.center, &mut g0)? {
            EvalOutcome::Finite(v) => lp0 = v,
            EvalOutcome::OutsideSupport => return Ok(FunnelTransform::identity(d)),
        }
    }

    // =========================================================================
    // Stage 1 (8 grad evals): 3rd-order Hutchinson trace-gradient (R = 4, h = 1e-3).
    // =========================================================================
    if eval.eval_count.saturating_sub(start_evals) + 8 > max_budget {
        return Ok(FunnelTransform::identity(d));
    }
    let r_stage1 = 4_usize;
    let h1 = 1e-3_f64;
    let inv_h1_sq = 1.0 / (h1 * h1);
    let mut t_acc = vec![0.0_f64; d];
    let mut v_tilde = vec![0.0_f64; d];
    let mut pt = vec![0.0_f64; d];
    let mut g_p = vec![0.0_f64; d];
    let mut g_m = vec![0.0_f64; d];

    for _ in 0..r_stage1 {
        for j in 0..d {
            let sign = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
            v_tilde[j] = sign * safe_scale(j);
        }
        for j in 0..d {
            pt[j] = scout.center[j] + h1 * v_tilde[j];
        }
        let rp = eval.eval_grad(&pt, &mut g_p)?;
        for j in 0..d {
            pt[j] = scout.center[j] - h1 * v_tilde[j];
        }
        let rm = eval.eval_grad(&pt, &mut g_m)?;
        if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            return Ok(FunnelTransform::identity(d));
        }
        for k in 0..d {
            t_acc[k] += (g_p[k] + g_m[k] - 2.0 * g0[k]) * inv_h1_sq;
        }
    }

    let mut scores = vec![0.0_f64; d];
    let mut max_score = 0.0_f64;
    for k in 0..d {
        let t_k = t_acc[k] / (r_stage1 as f64);
        let sc = safe_scale(k) * t_k.abs();
        if sc.is_finite() && scout.probe_eligible[k] {
            scores[k] = sc;
            if sc > max_score {
                max_score = sc;
            }
        }
    }

    // False-Positive Gate #1 (at 8 evals): any correlated Gaussian exits here.
    if max_score < 0.5 {
        return Ok(FunnelTransform::identity(d));
    }

    // True O(d) selection for the median and top-3 parent candidates (no O(d log d) full sort).
    let mut ranked: Vec<usize> = (0..d).collect();
    let mid = d / 2;
    let (_, &mut med_hi_idx, _) =
        ranked.select_nth_unstable_by(mid, |&a, &b| scores[b].total_cmp(&scores[a]));
    let median_score = if d.is_multiple_of(2) {
        let mut med_lo = f64::INFINITY;
        for &idx in &ranked[..mid] {
            if scores[idx] < med_lo {
                med_lo = scores[idx];
            }
        }
        f64::midpoint(med_lo, scores[med_hi_idx])
    } else {
        scores[med_hi_idx]
    };

    // =========================================================================
    // Stage 2 (4 grad evals): top_m <= 3 candidates, shared Rademacher pair on cands[0].
    // =========================================================================
    let top_m = d.min(3);
    let mut top_cands = [0_usize; 3];
    let mut top_scores = [f64::NEG_INFINITY; 3];
    for (idx, &sc) in scores.iter().enumerate() {
        for slot in 0..top_m {
            if sc > top_scores[slot] {
                for shift in (slot + 1..top_m).rev() {
                    top_scores[shift] = top_scores[shift - 1];
                    top_cands[shift] = top_cands[shift - 1];
                }
                top_scores[slot] = sc;
                top_cands[slot] = idx;
                break;
            }
        }
    }
    let cands = &top_cands[..top_m];
    let mut rad_s2 = vec![0.0_f64; d];
    for x in &mut rad_s2 {
        *x = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
    }

    let mut count_strong_for_parent =
        |eval: &mut CountingEval<'_, E>, k: usize| -> Result<Option<usize>, OracleError> {
            if eval.eval_count.saturating_sub(start_evals) + 4 > max_budget {
                return Ok(None);
            }
            let s_k = safe_scale(k);
            let h2 = 1e-4_f64;
            let mut p_plus = vec![0.0_f64; d];
            let mut p_minus = vec![0.0_f64; d];
            for (sign, target) in [(1.5_f64, &mut p_plus), (-1.5_f64, &mut p_minus)] {
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { rad_s2[j] };
                    pt[j] = scout.center[j] + h2 * vj;
                }
                pt[k] = scout.center[k] + sign * s_k;
                let rp = eval.eval_grad(&pt, &mut g_p)?;
                for j in 0..d {
                    let vj = if j == k { 0.0 } else { rad_s2[j] };
                    pt[j] = scout.center[j] - h2 * vj;
                }
                pt[k] = scout.center[k] + sign * s_k;
                let rm = eval.eval_grad(&pt, &mut g_m)?;
                if !matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
                    return Ok(None);
                }
                for j in 0..d {
                    if j != k {
                        target[j] = (-(g_p[j] - g_m[j]) / (2.0 * h2)) * rad_s2[j];
                    }
                }
            }
            let mut n_strong = 0_usize;
            for i in 0..d {
                if i == k {
                    continue;
                }
                if p_plus[i] > 0.0 && p_minus[i] > 0.0 {
                    let delta = (p_plus[i].ln() - p_minus[i].ln()).abs();
                    if delta.is_finite() && delta > 1.0 {
                        n_strong += 1;
                    }
                }
            }
            Ok(Some(n_strong))
        };

    let Some(n_strong_0) = count_strong_for_parent(eval, cands[0])? else {
        return Ok(FunnelTransform::identity(d));
    };

    let chosen_parent = if n_strong_0 >= 2 {
        Some(cands[0])
    } else {
        // False-Positive Gate #2 (at 12 evals): uniform coordinatewise non-Gaussian targets exit here.
        if max_score < 5.0 * median_score {
            return Ok(FunnelTransform::identity(d));
        }
        // Only if a candidate is a strong outlier (> 5x median) do we test remaining top_m candidates
        // (e.g., if a hierarchical location hub briefly outranked the scale parent in Stage 1).
        let mut found_parent = None;
        for &cand in &cands[1..] {
            if scores[cand] < 5.0 * median_score || scores[cand] < 0.5 {
                break;
            }
            if let Some(n_strong) = count_strong_for_parent(eval, cand)?
                && n_strong >= 2
            {
                found_parent = Some(cand);
                break;
            }
        }
        found_parent
    };

    let Some(k) = chosen_parent else {
        return Ok(FunnelTransform::identity(d));
    };

    // =========================================================================
    // Stage 3 (19 grad evals): Hub exclusion + R_f = 3 matched forward-diff 5-point stencil.
    // =========================================================================
    // Select the top two non-parent coordinates from strictly ordered `top_cands`.
    let mut non_parent_scores = [0.0_f64; 2];
    let mut runner_up = None;
    let mut np_count = 0_usize;
    for &idx in cands {
        if idx == k {
            continue;
        }
        if np_count == 0 {
            runner_up = Some(idx);
        }
        if np_count < 2 {
            non_parent_scores[np_count] = scores[idx];
            np_count += 1;
        }
    }
    let third_score = non_parent_scores[1];
    let hub_suspect = match runner_up {
        Some(ru)
            if scores[ru] > 15.0 * median_score
                && scores[ru] > 5.0 * third_score
                && scores[ru] > 0.5 =>
        {
            Some(ru)
        }
        _ => None,
    };

    if eval.eval_count.saturating_sub(start_evals) + 19 > max_budget {
        return Ok(FunnelTransform::identity(d));
    }

    let r_f = 3_usize;
    let mut probes: Vec<Vec<f64>> = Vec::with_capacity(r_f);
    for _ in 0..r_f {
        let mut pv = vec![0.0_f64; d];
        for j in 0..d {
            if j == k || hub_suspect == Some(j) {
                pv[j] = 0.0;
            } else {
                pv[j] = if rng.uniform_f64() < 0.5 { 1.0 } else { -1.0 };
            }
        }
        probes.push(pv);
    }

    let s_k = safe_scale(k);
    let ts = [-2.0_f64, -1.0, 0.0, 1.0, 2.0];
    let mut xs = [0.0_f64; 5];
    let mut p_table = vec![[0.0_f64; 5]; d];
    let h_f = 1e-4_f64;
    let mut st = scout.center.clone();
    let mut g_base = vec![0.0_f64; d];

    for (m, &t) in ts.iter().enumerate() {
        st.copy_from_slice(&scout.center);
        st[k] = scout.center[k] + t * s_k;
        xs[m] = st[k];

        if m == 2 {
            // Reuse cached g_0 at t = 0 (saves 1 eval: 3 + 4 * 4 = 19 evals total).
            g_base.copy_from_slice(&g0);
        } else {
            let EvalOutcome::Finite(_) = eval.eval_grad(&st, &mut g_base)? else {
                return Ok(FunnelTransform::identity(d));
            };
        }

        for pv in &probes {
            for j in 0..d {
                pt[j] = st[j] + h_f * pv[j];
            }
            let EvalOutcome::Finite(_) = eval.eval_grad(&pt, &mut g_p)? else {
                return Ok(FunnelTransform::identity(d));
            };
            for j in 0..d {
                if j == k || hub_suspect == Some(j) {
                    continue;
                }
                let hv_j = -(g_p[j] - g_base[j]) / h_f;
                p_table[j][m] += pv[j] * hv_j;
            }
        }
        let inv_rf = 1.0 / (r_f as f64);
        for j in 0..d {
            p_table[j][m] *= inv_rf;
        }
    }

    #[allow(clippy::items_after_statements)]
    struct HighdEdge {
        child: usize,
        alpha: f64,
        log_a: f64,
        log_b: Option<f64>,
        r2: f64,
    }

    let mut selected: Vec<HighdEdge> = Vec::new();
    for i in 0..d {
        if i == k || hub_suspect == Some(i) {
            continue;
        }
        let ys = &p_table[i];
        if ys.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            continue;
        }
        // 1. Strict 5-point monotonicity.
        let strictly_inc = ys.windows(2).all(|w| w[1] > w[0]);
        let strictly_dec = ys.windows(2).all(|w| w[1] < w[0]);
        if !strictly_inc && !strictly_dec {
            continue;
        }
        let log_p_m2 = ys[0].ln();
        let log_p_0 = ys[2].ln();
        let log_p_p2 = ys[4].ln();
        let delta = log_p_p2 - log_p_m2;
        if delta.abs() <= 1.5 {
            continue;
        }
        // 2. One-sided non-concavity: log P(+2) + log P(-2) - 2 log P(0) >= -0.35 |delta|.
        if log_p_p2 + log_p_m2 - 2.0 * log_p_0 < -0.35 * delta.abs() {
            continue;
        }
        // 3. Physical-unit fit P_ii(theta_k) ~ A_i e^{-2 alpha_i theta_k} + B_i, R^2 >= 0.90.
        let Some((alpha, log_a, log_b, r2)) = fit_precision_exp_plus_const(&xs, ys) else {
            continue;
        };
        if r2 < 0.90 || !alpha.is_finite() || alpha.abs() < 1e-4 || alpha.abs() > 1.25 {
            continue;
        }
        // Reject heteroscedastic likelihood precision terms where a strong constant precision
        // `B_i` dominates the supposed exponential prior-funnel term `A_i`.
        if log_b.is_some_and(|lb| lb > 1.5 && lb > log_a - 1.0) {
            continue;
        }
        selected.push(HighdEdge {
            child: i,
            alpha,
            log_a,
            log_b,
            r2,
        });
    }

    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // =========================================================================
    // Stage 4 (<= 9 evals): 1D Laplace anchor c_k (<= 6 evals) + deep-neck
    // loc_offset & optional hub_suspect location coupling w_{i, hub} (<= 3 evals).
    // =========================================================================
    let mut eval_laplace_1step = |eval: &mut CountingEval<'_, E>,
                                  tk: f64,
                                  use_cached_t0: bool|
     -> Result<f64, OracleError> {
        let mut sum_log_p = 0.0_f64;
        let mut p_ch = Vec::with_capacity(selected.len());
        for e in &selected {
            let log_p_ii = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * tk,
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * tk, lb),
            };
            sum_log_p += log_p_ii;
            p_ch.push((e.child, log_p_ii.exp()));
        }
        let mut pt_k = scout.center.clone();
        pt_k[k] = tk;
        let lp_base = if use_cached_t0 && lp0.is_finite() {
            g_base.copy_from_slice(&g0);
            lp0
        } else {
            if eval.eval_count.saturating_sub(start_evals) + 1 > max_budget {
                return Ok(f64::NEG_INFINITY);
            }
            match eval.eval_grad(&pt_k, &mut g_base)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => return Ok(f64::NEG_INFINITY),
            }
        };
        for &(ci, p_ii) in &p_ch {
            if p_ii > 0.0 && p_ii.is_finite() {
                let s_ci = safe_scale(ci);
                let step_ci = (g_base[ci] / p_ii).clamp(-50.0 * s_ci, 50.0 * s_ci);
                pt_k[ci] += step_ci;
            }
        }
        let lp_after = if eval.eval_count.saturating_sub(start_evals) < max_budget {
            match eval.eval_lp(&pt_k)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
            }
        } else {
            f64::NEG_INFINITY
        };
        let best_lp = lp_base.max(lp_after);
        if best_lp.is_finite() {
            Ok(best_lp - 0.5 * sum_log_p)
        } else {
            Ok(f64::NEG_INFINITY)
        }
    };

    let x_m = xs[0];
    let x_0 = xs[2];
    let x_p = xs[4];
    let step_2 = 2.0 * s_k;
    let f_m = eval_laplace_1step(eval, x_m, false)?;
    let f_0 = eval_laplace_1step(eval, x_0, true)?;
    let f_p = eval_laplace_1step(eval, x_p, false)?;

    let c_k = if f_m.is_finite() && f_0.is_finite() && f_p.is_finite() {
        let denom = f_p - 2.0 * f_0 + f_m;
        if denom < -1e-12 {
            let raw_c = x_0 - 0.5 * step_2 * (f_p - f_m) / denom;
            raw_c.clamp(x_0 - 10.0 * step_2, x_0 + 10.0 * step_2)
        } else if f_p >= f_0 && f_p >= f_m {
            x_p
        } else if f_m >= f_0 && f_m >= f_p {
            x_m
        } else {
            x_0
        }
    } else {
        let mut best_x = x_0;
        let mut best_f = f_0;
        if f_m > best_f {
            best_f = f_m;
            best_x = x_m;
        }
        if f_p > best_f {
            best_x = x_p;
        }
        best_x
    };

    // Deep-neck conditional child modes `loc_offset` (1 eval).
    let avg_alpha = selected.iter().map(|e| e.alpha).sum::<f64>() / (selected.len() as f64);
    let step_k = s_k.max(0.5);
    let neck_shift = (5.0 * step_k).min(20.0 / avg_alpha.abs().max(1e-6));
    let mut pt_neck = scout.center.clone();
    pt_neck[k] = c_k
        + if avg_alpha > 0.0 {
            -neck_shift
        } else {
            neck_shift
        };
    let mut child_cond_modes = scout.center.clone();
    if eval.eval_count.saturating_sub(start_evals) < max_budget
        && let EvalOutcome::Finite(_) = eval.eval_grad(&pt_neck, &mut g_base)?
    {
        for e in &selected {
            let log_p_ii = match e.log_b {
                None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
            };
            let p_ii = log_p_ii.exp();
            if p_ii > 0.0 && p_ii.is_finite() {
                let s_ci = safe_scale(e.child);
                let step_ci = (g_base[e.child] / p_ii).clamp(-50.0 * s_ci, 50.0 * s_ci);
                child_cond_modes[e.child] = pt_neck[e.child] + step_ci;
            }
        }
    }

    // Reject linear-extrapolation explosions where the deep-neck conditional mode shifts
    // unreasonably far from `scout.center[child]` relative to the local coordinate scale.
    selected.retain(|e| {
        let local_scale = safe_scale(e.child).max(1.0);
        (child_cond_modes[e.child] - scout.center[e.child]).abs() <= 5.0 * local_scale
    });
    if selected.is_empty() {
        return Ok(FunnelTransform::identity(d));
    }

    // Optional `hub_suspect` location coupling `w_{i, hub}` at deep neck (2 evals).
    // Guard `!selected.iter().any(|e| e.child == hub)` (M2-F4) so a scale child is
    // never attached as a location parent.
    let mut loc_map: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); d];
    if let Some(hub) = hub_suspect
        && hub != k
        && !selected.iter().any(|e| e.child == hub)
        && eval.eval_count.saturating_sub(start_evals) + 2 <= max_budget
    {
        let s_hub = safe_scale(hub);
        let h_hub = (1e-4 * s_hub.max(pt_neck[hub].abs()).max(1e-2)).clamp(1e-6, 1e-2);
        let mut pt_p = pt_neck.clone();
        let mut pt_m = pt_neck.clone();
        pt_p[hub] += h_hub;
        pt_m[hub] -= h_hub;
        let rp = eval.eval_grad(&pt_p, &mut g_p)?;
        let rm = eval.eval_grad(&pt_m, &mut g_m)?;
        if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            for e in &selected {
                let i = e.child;
                let h_ia = (g_p[i] - g_m[i]) / (2.0 * h_hub);
                let log_p_ii = match e.log_b {
                    None => e.log_a - 2.0 * e.alpha * pt_neck[k],
                    Some(lb) => log_add_exp(e.log_a - 2.0 * e.alpha * pt_neck[k], lb),
                };
                let p_ii = log_p_ii.exp();
                if p_ii > 0.0 && p_ii.is_finite() && h_ia.is_finite() {
                    let w_ia = h_ia / p_ii;
                    if w_ia.is_finite() && w_ia.abs() * (s_hub / safe_scale(i).max(1e-12)) > 0.10 {
                        loc_map[i].push((hub, w_ia, pt_neck[hub]));
                    }
                }
            }
        }
    }

    // Build FunnelTransform using O(d + E) Kahn's topological order over both scale-parent
    // and location-parent edges.
    let mut edge_pairs: Vec<(usize, usize)> = Vec::with_capacity(selected.len() * 2);
    for e in &selected {
        edge_pairs.push((k, e.child));
        for &(a, _, _) in &loc_map[e.child] {
            edge_pairs.push((a, e.child));
        }
    }
    let order = funnel_topological_order(d, &edge_pairs);
    let mut children = Vec::with_capacity(selected.len());
    for e in selected {
        children.push(FunnelChild {
            child_idx: e.child,
            parent_idx: k,
            alpha: e.alpha,
            anchor_c: c_k,
            log_a: e.log_a,
            log_b: e.log_b,
            fit_r2: e.r2,
            loc_offset: child_cond_modes[e.child],
            loc_parents: std::mem::take(&mut loc_map[e.child]),
        });
    }

    Ok(FunnelTransform::from_parts(d, order, children))
}

// ============================================================================
// Pulled-Back L-BFGS Charting (STAGE_CHART)
// ============================================================================

/// Reusable scratch buffers for allocation-free `eval_pulled_back_u_with_scratch`
/// and `eval_pulled_back_u_lp_with_scratch`.
struct FunnelScratch {
    theta: Vec<f64>,
    g_theta: Vec<f64>,
    adj: Vec<f64>,
    sig_cache: Vec<(f64, f64)>,
}

impl FunnelScratch {
    fn new(funnel: &FunnelTransform) -> Self {
        if funnel.is_identity() {
            Self {
                theta: Vec::new(),
                g_theta: Vec::new(),
                adj: Vec::new(),
                sig_cache: Vec::new(),
            }
        } else {
            let d = funnel.dim;
            Self {
                theta: vec![0.0; d],
                g_theta: vec![0.0; d],
                adj: vec![0.0; d],
                sig_cache: vec![(1.0, 0.0); funnel.children.len()],
            }
        }
    }
}

/// Evaluate pulled-back `l_tilde_u(u) = l_u(T_nc(u)) + log|det DT_nc(u)|` and gradient
/// with zero heap allocations.
fn eval_pulled_back_u_with_scratch<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    u: &[f64],
    g_u_out: &mut [f64],
    scratch: &mut FunnelScratch,
) -> Result<EvalOutcome<f64>, OracleError> {
    if funnel.is_identity() {
        return eval.eval_grad(u, g_u_out);
    }
    let log_det = funnel.forward_into(u, &mut scratch.theta, &mut scratch.sig_cache);
    if !log_det.is_finite() || !scratch.theta.iter().all(|v| v.is_finite()) {
        eval.n_nonfinite += 1;
        return Ok(EvalOutcome::OutsideSupport);
    }
    match eval.eval_grad(&scratch.theta, &mut scratch.g_theta)? {
        EvalOutcome::Finite(lp) => {
            let total = lp + log_det;
            funnel.vjp_with_jacobian_cached_into(
                u,
                &scratch.g_theta,
                &scratch.sig_cache,
                &mut scratch.adj,
                g_u_out,
            );
            if total.is_finite() && g_u_out.iter().all(|g| g.is_finite()) {
                Ok(EvalOutcome::Finite(total))
            } else {
                eval.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
        }
        EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
    }
}

/// Evaluate pulled-back scalar `l_tilde_u(u)` with zero heap allocations.
fn eval_pulled_back_u_lp_with_scratch<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    u: &[f64],
    scratch: &mut FunnelScratch,
) -> Result<EvalOutcome<f64>, OracleError> {
    if funnel.is_identity() {
        return eval.eval_lp(u);
    }
    let log_det = funnel.forward_into(u, &mut scratch.theta, &mut scratch.sig_cache);
    if !log_det.is_finite() || !scratch.theta.iter().all(|v| v.is_finite()) {
        eval.n_nonfinite += 1;
        return Ok(EvalOutcome::OutsideSupport);
    }
    match eval.eval_lp(&scratch.theta)? {
        EvalOutcome::Finite(lp) => {
            let total = lp + log_det;
            if total.is_finite() {
                Ok(EvalOutcome::Finite(total))
            } else {
                eval.n_nonfinite += 1;
                Ok(EvalOutcome::OutsideSupport)
            }
        }
        EvalOutcome::OutsideSupport => Ok(EvalOutcome::OutsideSupport),
    }
}

/// Evaluate pulled-back scalar `l_tilde_u(u)`.
fn eval_pulled_back_u_lp<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    u: &[f64],
) -> Result<EvalOutcome<f64>, OracleError> {
    let mut scratch = FunnelScratch::new(funnel);
    eval_pulled_back_u_lp_with_scratch(eval, funnel, u, &mut scratch)
}

/// Winning Pathfinder typical-set pick along a single L-BFGS trajectory in `u`-space.
struct PathfinderPick {
    /// Highest importance-weight finite draw `u_typ` from the best-ELBO checkpoint.
    u_typ: Vec<f64>,
    /// Pulled-back log-density `l_tilde_u(u_typ)`.
    lp_typ: f64,
    /// Checkpoint center `x_best` (mean of the best-ELBO Gaussian).
    x_best: Vec<f64>,
    /// Pulled-back log-density `l_tilde_u(x_best)`.
    lp_x_best: f64,
    /// Estimated ELBO of the winning checkpoint.
    elbo: f64,
}

/// Compact Pathfinder typical-set tuple `(u_typ, lp_typ)`.
type PathfinderTuple = (Vec<f64>, f64);

/// Evaluate Pathfinder ELBO across up to 6 evenly spaced L-BFGS trajectory checkpoints
/// (always including the final iterate) using `K = 3` cheap scalar `eval_pulled_back_u_lp`
/// draws per checkpoint.
#[allow(clippy::cast_precision_loss)]
fn evaluate_pathfinder_checkpoints<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    checkpoints: &[(Vec<f64>, f64, Vec<f64>)],
    eval_cap: Option<usize>,
    rng: &mut Substream,
    elbo_eval_budget: usize,
    f_scratch: &mut FunnelScratch,
) -> Result<Option<PathfinderPick>, OracleError> {
    const MAX_CKPTS: usize = 6;
    const K_DRAWS: usize = 3;

    if checkpoints.is_empty() || elbo_eval_budget < K_DRAWS {
        return Ok(None);
    }
    let cap_rem = eval_cap.map_or(usize::MAX, |cap| cap.saturating_sub(eval.eval_count));
    let budget = elbo_eval_budget.min(cap_rem);
    let max_ckpts = (budget / K_DRAWS).min(MAX_CKPTS);
    if max_ckpts == 0 {
        return Ok(None);
    }

    let n_ckpts = checkpoints.len();
    let m = n_ckpts.min(max_ckpts);
    let d = checkpoints[0].0.len();

    let log_tau = std::f64::consts::TAU.ln();
    let half_d_log_tau = 0.5 * (d as f64) * log_tau;
    let entropy_const = 0.5 * (d as f64) * (1.0 + log_tau);

    let mut s_l = vec![1.0_f64; d];
    let mut u_draw = vec![0.0_f64; d];
    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_pick: Option<PathfinderPick> = None;

    for slot in 0..m {
        if eval_cap.is_some_and(|cap| eval.eval_count + K_DRAWS > cap) {
            break;
        }
        let idx = if m == 1 {
            n_ckpts - 1
        } else {
            (slot * (n_ckpts - 1)) / (m - 1)
        };
        let (ref x_l, lp_l, ref dprec_l) = checkpoints[idx];
        if !lp_l.is_finite() || !x_l.iter().all(|v| v.is_finite()) {
            continue;
        }

        let mut sum_log_s = 0.0_f64;
        for j in 0..d {
            let p = dprec_l[j];
            let s = if p.is_finite() && p > 0.0 {
                (1.0 / p).sqrt().clamp(0.05, 5.0)
            } else {
                1.0
            };
            s_l[j] = s;
            sum_log_s += s.ln();
        }
        if !sum_log_s.is_finite() {
            continue;
        }

        let mut sum_lp = 0.0_f64;
        let mut n_valid = 0_usize;
        let mut ckpt_best_lw = f64::NEG_INFINITY;
        let mut ckpt_best_u = Vec::new();
        let mut ckpt_best_lp = f64::NEG_INFINITY;

        for _k in 0..K_DRAWS {
            if eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            let mut eps_sq = 0.0_f64;
            for j in 0..d {
                let eps = rng.normal_f64();
                eps_sq += eps * eps;
                u_draw[j] = x_l[j] + s_l[j] * eps;
            }
            let log_q = -half_d_log_tau - sum_log_s - 0.5 * eps_sq;
            if let EvalOutcome::Finite(lp_k) =
                eval_pulled_back_u_lp_with_scratch(eval, funnel, &u_draw, f_scratch)?
                && lp_k.is_finite()
            {
                sum_lp += lp_k;
                n_valid += 1;
                let lw = lp_k - log_q;
                if lw.is_finite() && lw > ckpt_best_lw {
                    ckpt_best_lw = lw;
                    ckpt_best_lp = lp_k;
                    ckpt_best_u.clear();
                    ckpt_best_u.extend_from_slice(&u_draw);
                }
            }
        }

        if n_valid == K_DRAWS && !ckpt_best_u.is_empty() {
            let elbo = (sum_lp / (K_DRAWS as f64)) + sum_log_s + entropy_const;
            if elbo.is_finite() && elbo > best_elbo {
                best_elbo = elbo;
                best_pick = Some(PathfinderPick {
                    u_typ: ckpt_best_u,
                    lp_typ: ckpt_best_lp,
                    x_best: x_l.clone(),
                    lp_x_best: lp_l,
                    elbo,
                });
            }
        }
    }

    Ok(best_pick)
}

/// Core L-BFGS ascent on `l_tilde_u(u)` with optional Pathfinder ELBO checkpoint evaluation.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::type_complexity
)]
fn lbfgs_ascent_u_core<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    lbfgs_eval_cap: Option<usize>,
    total_eval_cap: Option<usize>,
    pf_rng: Option<&mut Substream>,
    elbo_eval_budget: usize,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>, Option<PathfinderPick>), OracleError> {
    const M_HIST: usize = 8;
    let d = start.len();
    let mut x = start.to_vec();
    if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
        return Ok((x, f64::NEG_INFINITY, false, vec![1.0; d], None));
    }
    let mut f_scratch = FunnelScratch::new(funnel);
    let mut g = vec![0.0; d];
    let mut fx = match eval_pulled_back_u_with_scratch(eval, funnel, &x, &mut g, &mut f_scratch)? {
        EvalOutcome::Finite(v) => v,
        EvalOutcome::OutsideSupport => {
            return Ok((x, f64::NEG_INFINITY, false, vec![1.0; d], None));
        }
    };

    let capture_pf = pf_rng.is_some() && elbo_eval_budget >= 3;
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(M_HIST);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(M_HIST);
    let mut diag_prec = vec![1.0_f64; d];
    let mut converged = false;

    let mut checkpoints: Vec<(Vec<f64>, f64, Vec<f64>)> = Vec::new();
    if capture_pf {
        checkpoints.push((x.clone(), fx, diag_prec.clone()));
    }

    let grad_tol = 1e-4 * init_grad_inf.max(1.0);
    let mut x_new = vec![0.0; d];
    let mut g_new = vec![0.0; d];
    let mut probe_v = vec![0.0; d];
    let mut q = vec![0.0; d];
    let mut dir = vec![0.0; d];
    let mut s_buf = vec![0.0; d];
    let mut y_buf = vec![0.0; d];
    let mut saddle_escapes = 0_usize;
    let mut unbounded = false;

    for _iter in 0..max_iters {
        let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if g_inf < grad_tol {
            // Verify negative-semidefinite directional curvature along up to 4 probe directions
            // so symmetric saddles / local minima are rejected or escaped rather than marked converged.
            let mut escape_dir_found = false;
            let mut is_saddle = false;
            let n_probes = if d == 1 { 1 } else { 4 };
            let h_probe = 1e-3_f64;
            for p_idx in 0..n_probes {
                if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                probe_v.fill(0.0);
                match p_idx {
                    0 => probe_v[0] = 1.0,
                    1 => probe_v[1.min(d - 1)] = 1.0,
                    2 => {
                        let inv = 1.0 / (d as f64).sqrt();
                        probe_v.fill(inv);
                    }
                    _ => {
                        let inv = 1.0 / (d as f64).sqrt();
                        for (j, vj) in probe_v.iter_mut().enumerate() {
                            *vj = if j.is_multiple_of(2) { inv } else { -inv };
                        }
                    }
                }
                for j in 0..d {
                    x_new[j] = x[j] + h_probe * probe_v[j];
                }
                if let EvalOutcome::Finite(_) = eval_pulled_back_u_with_scratch(
                    eval,
                    funnel,
                    &x_new,
                    &mut g_new,
                    &mut f_scratch,
                )? {
                    let mut dg_v = 0.0;
                    for j in 0..d {
                        dg_v += (g_new[j] - g[j]) * probe_v[j];
                    }
                    let curv = dg_v / h_probe;
                    if curv.is_finite() && curv > 1e-3 {
                        is_saddle = true;
                        if saddle_escapes < 2 {
                            // Perturb along +/- probe_v to escape the saddle toward higher log-density.
                            for &sign in &[0.25_f64, -0.25_f64] {
                                if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                                    break;
                                }
                                for j in 0..d {
                                    x_new[j] = x[j] + sign * probe_v[j];
                                }
                                if let EvalOutcome::Finite(lp_esc) =
                                    eval_pulled_back_u_with_scratch(
                                        eval,
                                        funnel,
                                        &x_new,
                                        &mut g_new,
                                        &mut f_scratch,
                                    )?
                                    && lp_esc > fx
                                {
                                    x.copy_from_slice(&x_new);
                                    g.copy_from_slice(&g_new);
                                    fx = lp_esc;
                                    s_hist.clear();
                                    y_hist.clear();
                                    rho_hist.clear();
                                    saddle_escapes += 1;
                                    if capture_pf {
                                        checkpoints.push((x.clone(), fx, diag_prec.clone()));
                                    }
                                    escape_dir_found = true;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            if escape_dir_found {
                continue;
            }
            converged = !is_saddle;
            break;
        }

        // Two-loop L-BFGS direction for maximization (minimizing -f, so y_k = -(g_{k+1} - g_k)).
        q.copy_from_slice(&g);
        let k_len = s_hist.len();
        let mut alphas = [0.0_f64; M_HIST];
        for i in (0..k_len).rev() {
            let a_i = rho_hist[i] * dot_fast(&s_hist[i], &q);
            alphas[i] = a_i;
            for (qj, &yj) in q.iter_mut().zip(y_hist[i].iter()) {
                *qj -= a_i * yj;
            }
        }
        let gamma = if let (Some(sl), Some(yl)) = (s_hist.last(), y_hist.last()) {
            let yy = dot_fast(yl, yl);
            if yy > 1e-20 {
                (dot_fast(sl, yl) / yy).clamp(1e-6, 1e6)
            } else {
                1.0
            }
        } else {
            (1.0 / g_inf.max(1.0)).min(1.0)
        };
        for (dj, &qj) in dir.iter_mut().zip(q.iter()) {
            *dj = gamma * qj;
        }
        for i in 0..k_len {
            let beta = rho_hist[i] * dot_fast(&y_hist[i], &dir);
            let coef = alphas[i] - beta;
            for (dj, &sj) in dir.iter_mut().zip(s_hist[i].iter()) {
                *dj += sj * coef;
            }
        }

        // Ensure ascent direction.
        let mut dg = dot_fast(&dir, &g);
        if dg <= 0.0 || !dg.is_finite() {
            dir.copy_from_slice(&g);
            let gn = dot_fast(&dir, &dir).sqrt();
            if gn > 1.0 {
                let inv_gn = 1.0 / gn;
                for v in &mut dir {
                    *v *= inv_gn;
                }
            }
            dg = dot_fast(&dir, &g);
        }

        // Cap step norm to prevent unbounded jumps.
        let d_norm = dot_fast(&dir, &dir).sqrt();
        if d_norm > 20.0 {
            let sc = 20.0 / d_norm;
            for v in &mut dir {
                *v *= sc;
            }
            dg *= sc;
        }

        let mut step = 1.0_f64;
        let mut accepted = false;
        for _bt in 0..10 {
            if lbfgs_eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            for ((xn, &xj), &dj) in x_new.iter_mut().zip(x.iter()).zip(dir.iter()) {
                *xn = xj + step * dj;
            }
            if let EvalOutcome::Finite(f_new) =
                eval_pulled_back_u_with_scratch(eval, funnel, &x_new, &mut g_new, &mut f_scratch)?
                && f_new >= fx + 1e-4 * step * dg
            {
                for j in 0..d {
                    s_buf[j] = x_new[j] - x[j];
                    y_buf[j] = g[j] - g_new[j];
                }
                let sy = dot_fast(&s_buf, &y_buf);
                if sy > 1e-12 * dot_fast(&s_buf, &s_buf).sqrt() * dot_fast(&y_buf, &y_buf).sqrt() {
                    if s_hist.len() == M_HIST {
                        let mut recycled_s = s_hist.remove(0);
                        let mut recycled_y = y_hist.remove(0);
                        rho_hist.remove(0);
                        recycled_s.copy_from_slice(&s_buf);
                        recycled_y.copy_from_slice(&y_buf);
                        s_hist.push(recycled_s);
                        y_hist.push(recycled_y);
                    } else {
                        s_hist.push(s_buf.clone());
                        y_hist.push(y_buf.clone());
                    }
                    rho_hist.push(1.0 / sy);
                    for j in 0..d {
                        if s_buf[j].abs() > 1e-8 && (y_buf[j] / s_buf[j]) > 0.0 {
                            let est = (y_buf[j] / s_buf[j]).clamp(1e-6, 1e6);
                            diag_prec[j] = 0.5 * diag_prec[j] + 0.5 * est;
                        }
                    }
                }
                x.copy_from_slice(&x_new);
                g.copy_from_slice(&g_new);
                fx = f_new;
                accepted = true;
                break;
            }
            step *= 0.4;
        }
        if !accepted {
            break;
        }
        // Guard against unbounded ascent (evaluate earlier valid checkpoints for Pathfinder).
        if dot_fast(&x, &x).sqrt() > 1e4 {
            unbounded = true;
            break;
        }
        if capture_pf {
            checkpoints.push((x.clone(), fx, diag_prec.clone()));
        }
    }

    let pf_pick = if let Some(rng) = pf_rng {
        evaluate_pathfinder_checkpoints(
            eval,
            funnel,
            &checkpoints,
            total_eval_cap,
            rng,
            elbo_eval_budget,
            &mut f_scratch,
        )?
    } else {
        None
    };

    if unbounded {
        return Ok((
            start.to_vec(),
            f64::NEG_INFINITY,
            false,
            vec![1.0; d],
            pf_pick,
        ));
    }

    let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if g_inf < 1e-3 * init_grad_inf.max(1.0) {
        converged = true;
    }

    Ok((x, fx, converged, diag_prec, pf_pick))
}

/// Compact L-BFGS ascent on `l_tilde_u(u)` with Pathfinder ELBO typical-set selection.
///
/// Captures up to 6 evenly spaced trajectory checkpoints (including the final iterate),
/// scores each local diagonal Gaussian `N(x_l, diag(s_l^2))` using `K = 3` cheap scalar
/// `eval_pulled_back_u_lp` draws, and returns `(x_end, fx_end, converged, diag_prec, Option<(u_typ, lp_typ)>)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn lbfgs_ascent_pathfinder_u<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    eval_cap: Option<usize>,
    rng: &mut Substream,
    elbo_eval_budget: usize,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>, Option<PathfinderTuple>), OracleError> {
    let (x, fx, conv, dprec, pick) = lbfgs_ascent_u_core(
        eval,
        funnel,
        start,
        max_iters,
        init_grad_inf,
        eval_cap,
        eval_cap,
        Some(rng),
        elbo_eval_budget,
    )?;
    let tuple = pick.map(|p| (p.u_typ, p.lp_typ));
    Ok((x, fx, conv, dprec, tuple))
}

/// Compact L-BFGS ascent on `l_tilde_u(u)` with two-loop recursion and Armijo backtracking.
fn lbfgs_ascent_u<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    start: &[f64],
    max_iters: usize,
    init_grad_inf: f64,
    eval_cap: Option<usize>,
) -> Result<(Vec<f64>, f64, bool, Vec<f64>), OracleError> {
    let (x, fx, conv, dprec, _) = lbfgs_ascent_u_core(
        eval,
        funnel,
        start,
        max_iters,
        init_grad_inf,
        eval_cap,
        eval_cap,
        None,
        0,
    )?;
    Ok((x, fx, conv, dprec))
}

/// Filter and deterministically order multi-path Pathfinder typical-set picks into physical
/// `pathfinder_starts` (up to 4).
#[allow(clippy::cast_precision_loss)]
fn finalize_pathfinder_tuples(
    candidates: &[(usize, Vec<f64>, f64)],
    funnel: &FunnelTransform,
    dim: usize,
) -> Vec<Vec<f64>> {
    let mut valid: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    for (path_idx, u_typ, lp_typ) in candidates {
        if !lp_typ.is_finite() || u_typ.len() != dim || !u_typ.iter().all(|v| v.is_finite()) {
            continue;
        }
        let (theta, _) = funnel.forward(u_typ);
        if theta.len() == dim && theta.iter().all(|v| v.is_finite()) {
            valid.push((*path_idx, theta, *lp_typ));
        }
    }
    if valid.is_empty() {
        return Vec::new();
    }

    let best_typ_lp = valid.iter().map(|v| v.2).fold(f64::NEG_INFINITY, f64::max);
    let min_lp = best_typ_lp - (2.0 * (dim as f64)).max(50.0);
    valid.retain(|v| v.2 >= min_lp);
    if valid.is_empty() {
        return Vec::new();
    }

    // If more than 4 paths passed, keep the 4 highest-density typical-set draws,
    // then sort deterministically by path index.
    if valid.len() > 4 {
        valid.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        valid.truncate(4);
    }
    valid.sort_by_key(|v| v.0);

    valid.into_iter().map(|v| v.1).collect()
}

// ============================================================================
// Metric Whitening: Dense SPD (d <= 128) & Diagonal (d > 128)
// ============================================================================

/// Compute median of strictly positive finite values.
fn median_positive(vals: &[f64]) -> Option<f64> {
    let mut pos: Vec<f64> = vals
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    if pos.is_empty() {
        return None;
    }
    pos.sort_by(f64::total_cmp);
    let m = pos.len();
    Some(if m % 2 == 1 {
        pos[m / 2]
    } else {
        f64::midpoint(pos[m / 2 - 1], pos[m / 2])
    })
}

/// Build dense SPD affine whitening `S = V Lambda^{-1/2} V^T` for `d <= 128`.
#[allow(clippy::too_many_lines)]
fn build_dense_whitening<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    center: &[f64],
    fallback_diag_prec: &[f64],
) -> Result<AffineWhitening, OracleError> {
    let d = center.len();
    let mut prec = Mat::zeros(d, d);
    let mut g_p = vec![0.0; d];
    let mut g_m = vec![0.0; d];
    let mut pt = center.to_vec();
    let mut f_scratch = FunnelScratch::new(funnel);
    let mut ok = true;

    for j in 0..d {
        let h = (1e-4 * center[j].abs().max(1.0)).clamp(1e-5, 1e-3);
        pt[j] = center[j] + h;
        let rp = eval_pulled_back_u_with_scratch(eval, funnel, &pt, &mut g_p, &mut f_scratch)?;
        pt[j] = center[j] - h;
        let rm = eval_pulled_back_u_with_scratch(eval, funnel, &pt, &mut g_m, &mut f_scratch)?;
        pt[j] = center[j];
        if matches!((rp, rm), (EvalOutcome::Finite(_), EvalOutcome::Finite(_))) {
            let inv_2h = 0.5 / h;
            for i in 0..d {
                prec[(i, j)] = -(g_p[i] - g_m[i]) * inv_2h;
            }
        } else {
            ok = false;
            break;
        }
    }

    if !ok {
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    }

    // Symmetrize negative Hessian.
    for i in 0..d {
        for j in (i + 1)..d {
            let avg = f64::midpoint(prec[(i, j)], prec[(j, i)]);
            prec[(i, j)] = avg;
            prec[(j, i)] = avg;
        }
    }

    let Ok(evd) = prec.self_adjoint_eigen(Side::Lower) else {
        numenomics_core::simd::vzeroupper();
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    };
    numenomics_core::simd::vzeroupper();
    let s_diag = evd.S().column_vector();
    let eigvals: Vec<f64> = (0..d).map(|i| s_diag[i]).collect();
    let Some(med_pos) = median_positive(&eigvals) else {
        return Ok(build_diagonal_whitening(center, fallback_diag_prec));
    };
    // Purely relative SPD floor: lambda_safe = 1e-4 * med(lambda_+).
    let lambda_safe = 1e-4 * med_pos;
    let u_mat = evd.U();

    let mut s_mat = vec![0.0; d * d];
    let mut s_inv = vec![0.0; d * d];
    let mut log_det = 0.0;
    let mut lam_inv_sqrt = vec![0.0; d];
    let mut lam_sqrt = vec![0.0; d];
    for k in 0..d {
        let lam = eigvals[k].max(lambda_safe);
        lam_inv_sqrt[k] = lam.sqrt().recip();
        lam_sqrt[k] = lam.sqrt();
        log_det -= 0.5 * lam.ln();
    }

    // Reconstruct S = U diag(lam^{-1/2}) U^T and S^{-1} = U diag(lam^{1/2}) U^T via BLAS-3 matmul
    // (Par::Seq guarantees identical SIMD reduction across 1-thread and N-thread Rayon).
    let mut u_scaled_s = Mat::zeros(d, d);
    let mut u_scaled_inv = Mat::zeros(d, d);
    for k in 0..d {
        let ls = lam_inv_sqrt[k];
        let li = lam_sqrt[k];
        for i in 0..d {
            let uik = u_mat[(i, k)];
            u_scaled_s[(i, k)] = uik * ls;
            u_scaled_inv[(i, k)] = uik * li;
        }
    }
    let mut s_faer = Mat::zeros(d, d);
    let mut s_inv_faer = Mat::zeros(d, d);
    faer::linalg::matmul::matmul(
        s_faer.as_mut(),
        faer::Accum::Replace,
        u_scaled_s.as_ref(),
        u_mat.transpose(),
        1.0,
        faer::Par::Seq,
    );
    faer::linalg::matmul::matmul(
        s_inv_faer.as_mut(),
        faer::Accum::Replace,
        u_scaled_inv.as_ref(),
        u_mat.transpose(),
        1.0,
        faer::Par::Seq,
    );
    numenomics_core::simd::vzeroupper();
    for i in 0..d {
        for j in 0..=i {
            let acc_s = f64::midpoint(s_faer[(i, j)], s_faer[(j, i)]);
            let acc_inv = f64::midpoint(s_inv_faer[(i, j)], s_inv_faer[(j, i)]);
            s_mat[i * d + j] = acc_s;
            s_mat[j * d + i] = acc_s;
            s_inv[i * d + j] = acc_inv;
            s_inv[j * d + i] = acc_inv;
        }
    }

    Ok(AffineWhitening {
        dim: d,
        shift: center.to_vec(),
        op: AffineOperator::DenseSpd {
            s_mat,
            s_inv,
            log_det,
        },
    })
}

/// Clean positive diagonal fallback `S = D^{-1/2}`.
fn build_diagonal_whitening(center: &[f64], diag_prec: &[f64]) -> AffineWhitening {
    let d = center.len();
    let med = median_positive(diag_prec).unwrap_or(1.0);
    let lam_safe = 1e-4 * med;
    let mut scale = Vec::with_capacity(d);
    let mut log_det = 0.0;
    for &p in diag_prec {
        let safe_p = if p.is_finite() && p > 0.0 {
            p.max(lam_safe)
        } else {
            med
        };
        let sc = safe_p.sqrt().recip();
        scale.push(sc);
        log_det += sc.ln();
    }
    AffineWhitening {
        dim: d,
        shift: center.to_vec(),
        op: AffineOperator::Diagonal { scale, log_det },
    }
}

// ============================================================================
// Phase 1C: Isolated Mode-Centered Quadratic Ridge Shear (STAGE_QTM)
// ============================================================================

/// Compute score-nonlinearity `rho_aff(T)` over fixed held-out physical points `V`,
/// evaluating each candidate `T` at its own preimage `z_T = T^{-1}(x)`.
fn compute_rho_aff<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    affine: &AffineWhitening,
    shear: &QuadraticShear,
    val_physical: &[Vec<f64>],
    eval_cap: Option<usize>,
) -> Result<Option<f64>, OracleError> {
    let d = funnel.dim;
    let mut ratios = Vec::with_capacity(val_physical.len());
    let mut g_theta = vec![0.0; d];
    let mut w = vec![0.0; d];
    let mut theta = vec![0.0; d];
    let mut g_u = vec![0.0; d];
    let mut g_w = vec![0.0; d];
    let mut g_z = vec![0.0; d];
    let mut adj = vec![0.0; d];
    let mut aff_scratch = vec![0.0; d];
    let mut aff_coeffs = Vec::new();
    let mut sig_cache = vec![(1.0, 0.0); funnel.children.len()];

    for x_phys in val_physical {
        if eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
            return Ok(None);
        }
        let u_owned;
        let u_ref: &[f64] = if funnel.is_identity() {
            x_phys
        } else {
            u_owned = funnel.inverse(x_phys);
            &u_owned
        };
        affine.inverse_into(u_ref, &mut w, &mut aff_scratch, &mut aff_coeffs);
        let z_owned;
        let z_ref: &[f64] = if shear.is_identity() {
            &w
        } else {
            z_owned = shear.inverse(&w);
            &z_owned
        };
        if !z_ref.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        let theta_ref: &[f64] = if funnel.is_identity() {
            u_ref
        } else {
            let log_det_nc = funnel.forward_into(u_ref, &mut theta, &mut sig_cache);
            if !log_det_nc.is_finite() {
                return Ok(None);
            }
            &theta
        };
        let EvalOutcome::Finite(_) = eval.eval_grad(theta_ref, &mut g_theta)? else {
            return Ok(None);
        };
        let g_u_ref: &[f64] = if funnel.is_identity() {
            &g_theta
        } else {
            funnel.vjp_with_jacobian_cached_into(u_ref, &g_theta, &sig_cache, &mut adj, &mut g_u);
            &g_u
        };
        affine.vjp_into(g_u_ref, &mut g_w, &mut aff_scratch, &mut aff_coeffs);
        let g_z_ref: &[f64] = if shear.is_identity() {
            &g_w
        } else {
            shear.vjp_into(z_ref, &g_w, &mut g_z);
            &g_z
        };
        if !g_z_ref.iter().all(|g| g.is_finite()) {
            return Ok(None);
        }
        let mut num_sq = 0.0;
        let mut g_sq = 0.0;
        let mut z_sq = 0.0;
        for j in 0..d {
            let r = g_z_ref[j] + z_ref[j];
            num_sq += r * r;
            g_sq += g_z_ref[j] * g_z_ref[j];
            z_sq += z_ref[j] * z_ref[j];
        }
        let ratio = num_sq.sqrt() / (g_sq.sqrt() + z_sq.sqrt() + 1e-12);
        if !ratio.is_finite() {
            return Ok(None);
        }
        ratios.push(ratio);
    }

    if ratios.is_empty() {
        return Ok(None);
    }
    ratios.sort_by(f64::total_cmp);
    let m = ratios.len();
    let med = if m % 2 == 1 {
        ratios[m / 2]
    } else {
        f64::midpoint(ratios[m / 2 - 1], ratios[m / 2])
    };
    Ok(Some(med))
}

/// Phase 1C: Fit & validate mode-centered ridge-aligned `T_qtm` on post-affine `U_free`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn try_fit_quadratic_shear<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    affine: &AffineWhitening,
    seed: u64,
    eval_cap: Option<usize>,
) -> Result<QuadraticShear, OracleError> {
    let d = funnel.dim;
    let coupled = funnel.coupled_mask();
    let free_indices: Vec<usize> = (0..d).filter(|&i| !coupled[i]).collect();
    let n_free = free_indices.len();
    if !(2..=40).contains(&n_free) || eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
        return Ok(QuadraticShear::identity(d));
    }

    let mut rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_QTM, 0), 0);

    // 1. Empirical 2sigma-vs-4sigma radial quadratic-decay check on U_free (reject polynomial tails).
    let lp0 = {
        let z0 = vec![0.0; d];
        let u0 = affine.forward(&z0);
        match eval_pulled_back_u_lp(eval, funnel, &u0)? {
            EvalOutcome::Finite(v) => v + affine.log_det(),
            EvalOutcome::OutsideSupport => return Ok(QuadraticShear::identity(d)),
        }
    };
    let mut decay_ratios = Vec::new();
    for _ in 0..8 {
        if eval_cap.is_some_and(|cap| eval.eval_count.saturating_add(2) > cap) {
            return Ok(QuadraticShear::identity(d));
        }
        let mut dir = vec![0.0; d];
        let mut norm_sq = 0.0;
        for &idx in &free_indices {
            let g = rng.normal_f64();
            dir[idx] = g;
            norm_sq += g * g;
        }
        let inv_n = norm_sq.sqrt().max(1e-12).recip();
        for &idx in &free_indices {
            dir[idx] *= inv_n;
        }
        let z2: Vec<f64> = dir.iter().map(|&v| 2.0 * v).collect();
        let z4: Vec<f64> = dir.iter().map(|&v| 4.0 * v).collect();
        let u2 = affine.forward(&z2);
        let u4 = affine.forward(&z4);
        let lp2 = match eval_pulled_back_u_lp(eval, funnel, &u2)? {
            EvalOutcome::Finite(v) => v + affine.log_det(),
            EvalOutcome::OutsideSupport => continue,
        };
        let lp4 = match eval_pulled_back_u_lp(eval, funnel, &u4)? {
            EvalOutcome::Finite(v) => v + affine.log_det(),
            EvalOutcome::OutsideSupport => continue,
        };
        let d2 = (lp0 - lp2) / 4.0;
        let d4 = (lp0 - lp4) / 16.0;
        if d2 > 1e-6 && d4.is_finite() {
            decay_ratios.push(d4 / d2);
        }
    }
    if decay_ratios.len() >= 4 {
        decay_ratios.sort_by(f64::total_cmp);
        let med_ratio = decay_ratios[decay_ratios.len() / 2];
        // Polynomial tails drop > 50% in quadratic curvature between 2sigma and 4sigma.
        if med_ratio < 0.50 {
            return Ok(QuadraticShear::identity(d));
        }
    }

    // 2. Generate M_val >= 64 (and >= 4 * r_cap) fixed held-out physical validation points in
    // antithetic pairs (+z, -z) spanning 1sigma-3sigma shells.
    // Exact parity decomposition on quadratic ridges log p(w) = -0.5||Pw||^2 - 0.5||Cw - Q(Pw)||^2:
    //   r_odd(z)  = 0.5 * (r(+z) - r(-z)) = -(DQ(Pz))^T Q(Pz)  in P  (identically 0 in C!)
    //   r_even(z) = 0.5 * (r(+z) + r(-z)) = Q(Pz) + (DQ(Pz))^T (Cz)  -> (I - P_P) r_even in C!
    let r_cap = n_free;
    let m_val = 64_usize.max(4 * r_cap);
    let n_pairs = m_val / 2;
    let mut val_physical: Vec<Vec<f64>> = Vec::with_capacity(m_val);
    let mut residuals: Vec<Vec<f64>> = Vec::with_capacity(m_val);
    let mut odd_residuals: Vec<Vec<f64>> = Vec::with_capacity(n_pairs);
    let mut even_residuals: Vec<Vec<f64>> = Vec::with_capacity(n_pairs);
    let mut g_theta = vec![0.0; d];

    for pair_idx in 0..n_pairs {
        if eval_cap.is_some_and(|cap| eval.eval_count.saturating_add(2) > cap) {
            return Ok(QuadraticShear::identity(d));
        }
        let mut z_pos = vec![0.0; d];
        let mut z_neg = vec![0.0; d];
        let mut norm_sq = 0.0;
        for &idx in &free_indices {
            let v = rng.normal_f64();
            z_pos[idx] = v;
            norm_sq += v * v;
        }
        let shell_r = 1.0 + 2.0 * ((pair_idx as f64) + 0.5) / (n_pairs as f64);
        let scale = shell_r * (n_free as f64).sqrt() / norm_sq.sqrt().max(1e-12);
        for &idx in &free_indices {
            z_pos[idx] *= scale;
            z_neg[idx] = -z_pos[idx];
        }

        let mut res_pos: Option<Vec<f64>> = None;
        let u_pos = affine.forward(&z_pos);
        let (theta_pos, _) = funnel.forward(&u_pos);
        if let EvalOutcome::Finite(_) = eval.eval_grad(&theta_pos, &mut g_theta)? {
            let g_u = funnel.vjp_with_jacobian(&u_pos, &theta_pos, &g_theta);
            let g_z = affine.vjp(&g_u);
            if g_z.iter().all(|g| g.is_finite()) {
                let res: Vec<f64> = free_indices
                    .iter()
                    .map(|&idx| g_z[idx] + z_pos[idx])
                    .collect();
                residuals.push(res.clone());
                val_physical.push(theta_pos);
                res_pos = Some(res);
            }
        }

        let mut res_neg: Option<Vec<f64>> = None;
        let u_neg = affine.forward(&z_neg);
        let (theta_neg, _) = funnel.forward(&u_neg);
        if let EvalOutcome::Finite(_) = eval.eval_grad(&theta_neg, &mut g_theta)? {
            let g_u = funnel.vjp_with_jacobian(&u_neg, &theta_neg, &g_theta);
            let g_z = affine.vjp(&g_u);
            if g_z.iter().all(|g| g.is_finite()) {
                let res: Vec<f64> = free_indices
                    .iter()
                    .map(|&idx| g_z[idx] + z_neg[idx])
                    .collect();
                residuals.push(res.clone());
                val_physical.push(theta_neg);
                res_neg = Some(res);
            }
        }

        if let (Some(rp), Some(rm)) = (res_pos, res_neg) {
            let ro: Vec<f64> = rp
                .iter()
                .zip(rm.iter())
                .map(|(&a, &b)| 0.5 * (a - b))
                .collect();
            let re: Vec<f64> = rp
                .iter()
                .zip(rm.iter())
                .map(|(&a, &b)| f64::midpoint(a, b))
                .collect();
            odd_residuals.push(ro);
            even_residuals.push(re);
        }
    }
    if val_physical.len() < 16 {
        return Ok(QuadraticShear::identity(d));
    }

    let id_shear = QuadraticShear::identity(d);
    let Some(rho_base) = compute_rho_aff(eval, funnel, affine, &id_shear, &val_physical, eval_cap)?
    else {
        return Ok(QuadraticShear::identity(d));
    };
    if rho_base <= 0.20 || !rho_base.is_finite() {
        return Ok(QuadraticShear::identity(d));
    }

    // 3. Ridge-aligned Q_free: first attempt exact antithetic parity separation
    //    (P = span(r_odd), C = span((I - P_P) r_even)) to eliminate Davis-Kahan mixing between
    //    predictors and curved children; fall back to total residual covariance EVD otherwise.
    let build_weighted_cov = |vecs: &[Vec<f64>]| -> Mat<f64> {
        let mut cov: Mat<f64> = Mat::zeros(n_free, n_free);
        for res in vecs {
            let r_norm = dot(res, res).sqrt().max(1e-12);
            let w = 1.0 / (1.0 + r_norm);
            for i in 0..n_free {
                for j in 0..=i {
                    let v = w * res[i] * res[j];
                    cov[(i, j)] += v;
                    if i != j {
                        cov[(j, i)] += v;
                    }
                }
            }
        }
        cov
    };

    let mut raw_basis: Vec<Vec<f64>> = Vec::with_capacity(r_cap);
    if odd_residuals.len() >= 8 {
        let cov_odd = build_weighted_cov(&odd_residuals);
        let evd_odd_res = cov_odd.self_adjoint_eigen(Side::Lower);
        numenomics_core::simd::vzeroupper();
        if let Ok(evd_odd) = evd_odd_res {
            let s_odd = evd_odd.S().column_vector();
            let eig_odd: Vec<f64> = (0..n_free).map(|i| s_odd[i]).collect();
            let u_odd = evd_odd.U();
            let mut order_odd: Vec<usize> = (0..n_free).collect();
            order_odd.sort_by(|&a, &b| eig_odd[b].total_cmp(&eig_odd[a]));
            let lam_max = eig_odd[order_odd[0]];
            if lam_max > 1e-12 {
                let k_odd = order_odd
                    .iter()
                    .take_while(|&&idx| eig_odd[idx] > 1e-6 * lam_max)
                    .count();
                if k_odd >= 1 && k_odd < n_free && k_odd < r_cap {
                    let mut q_p: Vec<Vec<f64>> = Vec::with_capacity(k_odd);
                    for &col in &order_odd[..k_odd] {
                        let mut q: Vec<f64> = (0..n_free).map(|i| u_odd[(i, col)]).collect();
                        let qn = dot(&q, &q).sqrt();
                        if qn > 1e-12 {
                            for x in &mut q {
                                *x /= qn;
                            }
                            q_p.push(q);
                        }
                    }
                    // Project r_even onto P^\perp to isolate pure curved child directions C.
                    let even_perp: Vec<Vec<f64>> = even_residuals
                        .iter()
                        .map(|re| {
                            let mut v = re.clone();
                            for qp in &q_p {
                                let proj = dot(&v, qp);
                                for (x, &q_i) in v.iter_mut().zip(qp.iter()) {
                                    *x -= proj * q_i;
                                }
                            }
                            v
                        })
                        .collect();
                    let cov_even = build_weighted_cov(&even_perp);
                    let evd_even_res = cov_even.self_adjoint_eigen(Side::Lower);
                    numenomics_core::simd::vzeroupper();
                    if let Ok(evd_even) = evd_even_res {
                        let s_even = evd_even.S().column_vector();
                        let eig_even: Vec<f64> = (0..n_free).map(|i| s_even[i]).collect();
                        let u_even = evd_even.U();
                        let mut order_even: Vec<usize> = (0..n_free).collect();
                        order_even.sort_by(|&a, &b| eig_even[b].total_cmp(&eig_even[a]));
                        let lam_e_max = eig_even[order_even[0]];
                        if lam_e_max > 1e-12 {
                            let max_c = r_cap - q_p.len();
                            let mut q_c: Vec<Vec<f64>> = Vec::with_capacity(max_c);
                            for &col in &order_even {
                                if q_c.len() >= max_c || eig_even[col] <= 1e-6 * lam_e_max {
                                    break;
                                }
                                let mut q: Vec<f64> =
                                    (0..n_free).map(|i| u_even[(i, col)]).collect();
                                // Modified Gram-Schmidt against q_p and existing q_c.
                                for prev in q_p.iter().chain(q_c.iter()) {
                                    let proj = dot(&q, prev);
                                    for (x, &p_i) in q.iter_mut().zip(prev.iter()) {
                                        *x -= proj * p_i;
                                    }
                                }
                                let qn = dot(&q, &q).sqrt();
                                if qn > 1e-6 {
                                    for x in &mut q {
                                        *x /= qn;
                                    }
                                    q_c.push(q);
                                }
                            }
                            if !q_c.is_empty() {
                                raw_basis.extend(q_p);
                                raw_basis.extend(q_c);
                            }
                        }
                    }
                }
            }
        }
    }

    // Fallback: top r <= 16 eigenvectors of total residual covariance sum_m w_m r_m r_m^T.
    if raw_basis.len() < 2 {
        raw_basis.clear();
        let cov = build_weighted_cov(&residuals);
        let evd_res = cov.self_adjoint_eigen(Side::Lower);
        numenomics_core::simd::vzeroupper();
        let Ok(evd) = evd_res else {
            return Ok(QuadraticShear::identity(d));
        };
        let s_vec = evd.S().column_vector();
        let eig_vals: Vec<f64> = (0..n_free).map(|i| s_vec[i]).collect();
        let u_mat = evd.U();

        let mut order_eigs: Vec<usize> = (0..n_free).collect();
        order_eigs.sort_by(|&a, &b| eig_vals[b].total_cmp(&eig_vals[a]));
        order_eigs.truncate(r_cap);

        for &col in &order_eigs {
            let mut q: Vec<f64> = (0..n_free).map(|i| u_mat[(i, col)]).collect();
            let qn = dot(&q, &q).sqrt();
            if qn > 1e-12 {
                for x in &mut q {
                    *x /= qn;
                }
                raw_basis.push(q);
            }
        }
    }
    let r = raw_basis.len();
    if r < 2 {
        return Ok(QuadraticShear::identity(d));
    }

    // 4. Compute exact central-diff 3rd-order tensor C_{c, p} = 0.5 * d^3/(dv_p^2 dv_c) l_tilde(0)
    // via central gradient differences (only 2r + 1 grad evals!).
    let mut eval_grad_z = |z: &[f64]| -> Result<Option<Vec<f64>>, OracleError> {
        if eval_cap.is_some_and(|cap| eval.eval_count >= cap) {
            return Ok(None);
        }
        let u = affine.forward(z);
        let (theta, log_det_nc) = funnel.forward(&u);
        if !log_det_nc.is_finite() {
            return Ok(None);
        }
        let EvalOutcome::Finite(_) = eval.eval_grad(&theta, &mut g_theta)? else {
            return Ok(None);
        };
        let g_u = funnel.vjp_with_jacobian(&u, &theta, &g_theta);
        Ok(Some(affine.vjp(&g_u)))
    };

    let z0 = vec![0.0; d];
    let Some(g0) = eval_grad_z(&z0)? else {
        return Ok(QuadraticShear::identity(d));
    };

    let h = 1e-3;
    let mut c_mat = vec![vec![0.0; r]; r];
    let mut gp_cache: Vec<Vec<f64>> = Vec::with_capacity(r);
    let mut gm_cache: Vec<Vec<f64>> = Vec::with_capacity(r);
    for p in 0..r {
        let mut zp = vec![0.0; d];
        let mut zm = vec![0.0; d];
        for (&idx, &q_i) in free_indices.iter().zip(raw_basis[p].iter()) {
            zp[idx] = h * q_i;
            zm[idx] = -h * q_i;
        }
        let (Some(gp), Some(gm)) = (eval_grad_z(&zp)?, eval_grad_z(&zm)?) else {
            return Ok(QuadraticShear::identity(d));
        };
        // d^2/dv_p^2 grad_z(0) = (gp + gm - 2*g0) / h^2
        for c in 0..r {
            if c == p {
                continue;
            }
            let mut proj = 0.0;
            for (&idx, &q_i) in free_indices.iter().zip(raw_basis[c].iter()) {
                proj += q_i * (gp[idx] + gm[idx] - 2.0 * g0[idx]) / (h * h);
            }
            c_mat[c][p] = 0.5 * proj;
        }
        gp_cache.push(gp);
        gm_cache.push(gm);
    }

    // Order basis vectors so strongest driving predictors `p` precede curved children `c`:
    // sort descending by out_strength(p) - in_strength(p).
    let mut perm: Vec<usize> = (0..r).collect();
    perm.sort_by(|&a, &b| {
        let score = |idx: usize| -> f64 {
            let out_s: f64 = (0..r).map(|c| c_mat[c][idx].abs()).sum();
            let in_s: f64 = (0..r).map(|p| c_mat[idx][p].abs()).sum();
            out_s - in_s
        };
        score(b).total_cmp(&score(a))
    });

    let basis: Vec<Vec<f64>> = perm.iter().map(|&idx| raw_basis[idx].clone()).collect();
    let mut coeffs: Vec<(usize, usize, usize, f64)> = Vec::new();
    for new_c in 1..r {
        for new_p in 0..new_c {
            let val = c_mat[perm[new_c]][perm[new_p]];
            if val.is_finite() && val.abs() > 1e-4 {
                coeffs.push((new_c, new_p, new_p, val));
            }
        }
    }

    // Identify active driving predictors in the sorted basis and probe symmetric 2nd-order mixed
    // derivatives C_{c,p,q} = d^3/(dv_p dv_q dv_c) l_tilde(0) for rotation-invariant cross-terms
    // v_p * v_q (0 <= p < q < c).
    let active_preds: Vec<usize> = (0..r)
        .filter(|&new_p| {
            let orig_p = perm[new_p];
            let out_s: f64 = (new_p + 1..r)
                .map(|new_c| c_mat[perm[new_c]][orig_p].abs())
                .sum();
            out_s > 1e-3
        })
        .collect();

    if (2..=10).contains(&active_preds.len()) {
        let mut zpp = vec![0.0; d];
        let mut zmm = vec![0.0; d];
        let inv_2h2 = 0.5 / (h * h);
        'cross_pairs: for (idx_a, &new_p) in active_preds.iter().enumerate() {
            let orig_p = perm[new_p];
            let qp = &raw_basis[orig_p];
            let gp_p = &gp_cache[orig_p];
            let gm_p = &gm_cache[orig_p];
            for &new_q in &active_preds[idx_a + 1..] {
                if new_q + 1 >= r {
                    continue;
                }
                let orig_q = perm[new_q];
                let qq = &raw_basis[orig_q];
                let gp_q = &gp_cache[orig_q];
                let gm_q = &gm_cache[orig_q];

                zpp.fill(0.0);
                zmm.fill(0.0);
                for (&idx, (&qp_i, &qq_i)) in free_indices.iter().zip(qp.iter().zip(qq.iter())) {
                    let step = h * (qp_i + qq_i);
                    zpp[idx] = step;
                    zmm[idx] = -step;
                }
                let (Some(gpp), Some(gmm)) = (eval_grad_z(&zpp)?, eval_grad_z(&zmm)?) else {
                    break 'cross_pairs;
                };
                for new_c in (new_q + 1)..r {
                    let mut val = 0.0;
                    for (&idx, &qc_i) in free_indices.iter().zip(basis[new_c].iter()) {
                        let d2g_i =
                            (gpp[idx] + gmm[idx] - gp_p[idx] - gm_p[idx] - gp_q[idx] - gm_q[idx]
                                + 2.0 * g0[idx])
                                * inv_2h2;
                        val += qc_i * d2g_i;
                    }
                    if val.is_finite() && val.abs() > 1e-4 {
                        coeffs.push((new_c, new_p, new_q, val));
                    }
                }
            }
        }
    }

    if coeffs.is_empty() {
        return Ok(QuadraticShear::identity(d));
    }

    let candidate = QuadraticShear {
        dim: d,
        free_indices,
        basis,
        coeffs,
        rho_before: rho_base,
        rho_after: rho_base,
    };

    // 5. Validation gate: accept ONLY if rho_aff drops by >= 25% on exact same held-out physical points.
    let Some(rho_after) =
        compute_rho_aff(eval, funnel, affine, &candidate, &val_physical, eval_cap)?
    else {
        return Ok(QuadraticShear::identity(d));
    };
    if rho_after.is_finite() && rho_after <= 0.75 * rho_base {
        Ok(QuadraticShear {
            rho_after,
            ..candidate
        })
    } else {
        Ok(QuadraticShear::identity(d))
    }
}

// ============================================================================
// Top-Level Phase 1 Entry Point
// ============================================================================

/// Phase 1D: Dimension-independent basin audit (`STAGE_BASIN`, `dim <= 32`).
///
/// Draws `n_a` antithetic starts (16 when capped, 24 when uncapped) from elliptical
/// `t_1(0, 2^2 I)` (`w = 2 * g / |g_0|`) in chart-whitened coordinates around known charts
/// and ascends with capped trust radius `R = 4.0` (up to 6 backtracking steps `x 0.35`).
/// Exits early as soon as `min_j ||L_j^{-1}(z - mu_j)|| < 1.5`. Starts that do not return
/// within 8 trust-radius steps run `lbfgs_ascent_u` to convergence and pass through the exact
/// mode-admission filters (25-nat height cut, Mahalanobis distance `>= 1.5`, chord barrier `> 0.35`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss
)]
fn run_basin_audit<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    kept_modes: &mut Vec<(Vec<f64>, f64, bool, Vec<f64>)>,
    chart_affines: &mut Vec<Option<AffineWhitening>>,
    seed: u64,
    max_lbfgs_iters: usize,
    init_grad_inf: f64,
    phase1_cap: Option<usize>,
) -> Result<(), OracleError> {
    let dim = funnel.dim;
    if kept_modes.is_empty()
        || kept_modes.len() >= 8
        || phase1_cap.is_some_and(|cap| eval.eval_count >= cap)
    {
        return Ok(());
    }

    let n_a: usize = if phase1_cap.is_some() { 16 } else { 24 };
    let n_pairs = n_a / 2;
    let mut basin_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_BASIN, 0), 0);
    let mut best_lp = kept_modes
        .iter()
        .map(|m| m.1)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut w_base = vec![0.0_f64; dim];
    let mut w = vec![0.0_f64; dim];
    let mut w_cand = vec![0.0_f64; dim];
    let mut z = vec![0.0_f64; dim];
    let mut z_cand = vec![0.0_f64; dim];
    let mut g_z = vec![0.0_f64; dim];
    let mut g_z_cand = vec![0.0_f64; dim];
    let mut g_w = vec![0.0_f64; dim];
    let mut w_tmp = vec![0.0_f64; dim];
    let mut aff_scratch = vec![0.0_f64; dim];
    let mut aff_coeffs = Vec::new();
    let mut pt_chord = vec![0.0_f64; dim];
    let mut f_scratch = FunnelScratch::new(funnel);

    let min_whitened_dist = |z: &[f64],
                             modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                             affs: &[Option<AffineWhitening>],
                             w_tmp: &mut [f64],
                             aff_scratch: &mut [f64],
                             aff_coeffs: &mut Vec<f64>|
     -> f64 {
        let mut min_d = f64::INFINITY;
        for (j, existing) in modes.iter().enumerate() {
            let dist = if let Some(ref aff_j) = affs[j] {
                aff_j.inverse_into(z, w_tmp, aff_scratch, aff_coeffs);
                dot_fast(w_tmp, w_tmp).sqrt()
            } else {
                let mut d_sq = 0.0;
                for i in 0..dim {
                    let diff = z[i] - existing.0[i];
                    d_sq += existing.3[i].max(1e-4) * diff * diff;
                }
                d_sq.sqrt()
            };
            if dist < min_d {
                min_d = dist;
            }
        }
        min_d
    };

    let forward_host_into = |host_k: usize,
                             w: &[f64],
                             z_out: &mut [f64],
                             modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                             affs: &[Option<AffineWhitening>],
                             aff_coeffs: &mut Vec<f64>| {
        if let Some(ref aff_k) = affs[host_k] {
            aff_k.forward_into(w, z_out, aff_coeffs);
        } else {
            for i in 0..dim {
                z_out[i] = modes[host_k].0[i] + w[i] / modes[host_k].3[i].max(1e-4).sqrt();
            }
        }
    };

    let vjp_host_into = |host_k: usize,
                         g_z: &[f64],
                         g_w_out: &mut [f64],
                         modes: &[(Vec<f64>, f64, bool, Vec<f64>)],
                         affs: &[Option<AffineWhitening>],
                         aff_scratch: &mut [f64],
                         aff_coeffs: &mut Vec<f64>| {
        if let Some(ref aff_k) = affs[host_k] {
            aff_k.vjp_into(g_z, g_w_out, aff_scratch, aff_coeffs);
        } else {
            for i in 0..dim {
                g_w_out[i] = g_z[i] / modes[host_k].3[i].max(1e-4).sqrt();
            }
        }
    };

    for pair_idx in 0..n_pairs {
        if kept_modes.len() >= 8 || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
            break;
        }
        let host_k = pair_idx % kept_modes.len();
        for x in &mut w_base {
            *x = basin_rng.normal_f64();
        }
        let g0 = basin_rng.normal_f64();
        let scale = 2.0 / g0.abs().max(1e-6);
        for x in &mut w_base {
            *x *= scale;
        }

        for sign in [1.0_f64, -1.0_f64] {
            if kept_modes.len() >= 8 || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                break;
            }
            for i in 0..dim {
                w[i] = sign * w_base[i];
            }
            forward_host_into(
                host_k,
                &w,
                &mut z,
                kept_modes,
                chart_affines,
                &mut aff_coeffs,
            );
            if min_whitened_dist(
                &z,
                kept_modes,
                chart_affines,
                &mut w_tmp,
                &mut aff_scratch,
                &mut aff_coeffs,
            ) < 1.5
            {
                continue;
            }

            let EvalOutcome::Finite(mut lp) =
                eval_pulled_back_u_with_scratch(eval, funnel, &z, &mut g_z, &mut f_scratch)?
            else {
                continue;
            };
            vjp_host_into(
                host_k,
                &g_z,
                &mut g_w,
                kept_modes,
                chart_affines,
                &mut aff_scratch,
                &mut aff_coeffs,
            );

            // Capped trust-radius ascent in chart-whitened coordinates (R = 4.0, <= 8 steps).
            let mut returned = false;
            for _step in 0..8 {
                if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                let g_norm = dot_fast(&g_w, &g_w).sqrt();
                if !g_norm.is_finite() || g_norm < 1e-6 {
                    break;
                }
                let mut alpha = (4.0 / g_norm).min(1.0);
                let mut accepted = false;
                for _bt in 0..6 {
                    if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                        break;
                    }
                    for i in 0..dim {
                        w_cand[i] = w[i] + alpha * g_w[i];
                    }
                    forward_host_into(
                        host_k,
                        &w_cand,
                        &mut z_cand,
                        kept_modes,
                        chart_affines,
                        &mut aff_coeffs,
                    );
                    if let EvalOutcome::Finite(lp_c) = eval_pulled_back_u_with_scratch(
                        eval,
                        funnel,
                        &z_cand,
                        &mut g_z_cand,
                        &mut f_scratch,
                    )? && lp_c > lp
                    {
                        w.copy_from_slice(&w_cand);
                        z.copy_from_slice(&z_cand);
                        lp = lp_c;
                        g_z.copy_from_slice(&g_z_cand);
                        vjp_host_into(
                            host_k,
                            &g_z,
                            &mut g_w,
                            kept_modes,
                            chart_affines,
                            &mut aff_scratch,
                            &mut aff_coeffs,
                        );
                        accepted = true;
                        break;
                    }
                    alpha *= 0.35;
                }
                if !accepted {
                    break;
                }
                if min_whitened_dist(
                    &z,
                    kept_modes,
                    chart_affines,
                    &mut w_tmp,
                    &mut aff_scratch,
                    &mut aff_coeffs,
                ) < 1.5
                {
                    returned = true;
                    break;
                }
            }

            if returned || phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                continue;
            }

            // Did not return within 8 trust-radius steps: refine via L-BFGS to convergence.
            let (mu_new, lp_new, conv_new, dprec_new) =
                lbfgs_ascent_u(eval, funnel, &z, max_lbfgs_iters, init_grad_inf, phase1_cap)?;
            if !lp_new.is_finite() || !conv_new {
                continue;
            }
            if best_lp - lp_new > 25.0 {
                continue;
            }

            // Exact mode-admission filters: Mahalanobis distance >= 1.5 and chord barrier > 0.35.
            let mut merged = false;
            let mut cap_exhausted = false;
            for (j, existing) in kept_modes.iter().enumerate() {
                let dm = if let Some(ref aff_j) = chart_affines[j] {
                    aff_j.inverse_into(&mu_new, &mut w_tmp, &mut aff_scratch, &mut aff_coeffs);
                    dot_fast(&w_tmp, &w_tmp).sqrt()
                } else {
                    let mut dm_sq = 0.0;
                    for i in 0..dim {
                        let diff = mu_new[i] - existing.0[i];
                        let prec_i = existing.3[i].max(1e-4);
                        dm_sq += prec_i * diff * diff;
                    }
                    dm_sq.sqrt()
                };
                if dm < 1.5 {
                    merged = true;
                    break;
                }
                if phase1_cap.is_some_and(|cap| eval.eval_count + 4 > cap) {
                    cap_exhausted = true;
                    break;
                }
                let min_end = lp_new.min(existing.1);
                let mut max_barrier = 0.0_f64;
                for t_idx in 1..=4 {
                    let t = f64::from(t_idx) * 0.2;
                    for i in 0..dim {
                        pt_chord[i] = (1.0 - t) * existing.0[i] + t * mu_new[i];
                    }
                    let lp_t = match eval_pulled_back_u_lp_with_scratch(
                        eval,
                        funnel,
                        &pt_chord,
                        &mut f_scratch,
                    )? {
                        EvalOutcome::Finite(v) => v,
                        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
                    };
                    let barrier = min_end - lp_t;
                    if barrier > max_barrier {
                        max_barrier = barrier;
                    }
                }
                if max_barrier <= 0.35 {
                    merged = true;
                    break;
                }
            }
            if cap_exhausted {
                break;
            }
            if !merged {
                if lp_new > best_lp {
                    best_lp = lp_new;
                }
                let new_aff = if phase1_cap.is_none_or(|cap| eval.eval_count + 2 * dim <= cap) {
                    Some(build_dense_whitening(eval, funnel, &mu_new, &dprec_new)?)
                } else {
                    None
                };
                kept_modes.push((mu_new, lp_new, conv_new, dprec_new));
                chart_affines.push(new_aff);
            }
        }
    }

    Ok(())
}

/// Build the complete frozen Phase 1 geometry plan (`T_nc o T_aff o T_qtm` + `K` charts).
///
/// # Errors
/// Returns [`OracleError`] if the oracle fails fatally or no finite point can be located.
#[allow(
    clippy::cast_precision_loss,
    clippy::missing_panics_doc,
    clippy::too_many_lines
)]
pub fn build_frozen_transform<E: GradEvaluator>(
    eval_inner: &mut E,
    _desc: &OracleDescriptor,
    seed: u64,
    options: &Phase1Options,
) -> Result<FrozenTransform, OracleError> {
    let dim = eval_inner.dim();
    let mut eval = CountingEval::new(eval_inner);

    // Phase 1A: Bounded typical-set scout.
    let scout = run_typical_set_scout(&mut eval, dim, seed)?;

    // Optional Phase 1 soft evaluation cap when `options.max_evals > 0`.
    let phase1_cap = if options.max_evals > 0 {
        Some((options.max_evals / 2).max(1))
    } else {
        None
    };

    // Zero-Overhead High-D Fast Path (dim >= 256):
    // Avoid O(d^2) finite-difference sweeps, dense d x d matrix factorizations, multi-chart
    // searches, and noisy Rademacher diagonal probes. Run up to 4 dispersed short
    // Pathfinder-L-BFGS paths (`max_iters = 16`, tightly capped so total Phase 1 evals stay
    // ~100-145), collect overdispersed typical-set `pathfinder_starts`, center `affine` at the
    // best typical-set checkpoint (never an uncalibrated MAP endpoint), and leave heavy metric
    // lifting to NUTS Fisher adaptation.
    if dim >= 256 {
        const HIGHD_PATHS: usize = 4;
        const HIGHD_MAX_ITERS: usize = 16;
        let funnel = if options.enable_funnel_transform {
            let highd_budget = match phase1_cap {
                Some(cap) => 48_usize.min(cap.saturating_sub(eval.eval_count)),
                None => 48,
            };
            discover_funnel_transform_highd(&mut eval, &scout, seed, highd_budget)?
        } else {
            FunnelTransform::identity(dim)
        };
        let u_start = if funnel.is_identity() {
            scout.center.clone()
        } else {
            funnel.inverse(&scout.center)
        };
        let lp_start_floor = if funnel.is_identity() {
            scout.center_lp
        } else {
            let (_, ld) = funnel.forward(&u_start);
            scout.center_lp + ld
        };

        let highd_total_cap = phase1_cap.unwrap_or(140);
        let mut pf_rng =
            Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 1), 0);
        let mut jitter_rng =
            Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 2), 0);

        let mut pf_tuples: Vec<(usize, Vec<f64>, f64)> = Vec::with_capacity(HIGHD_PATHS);
        let mut pf_centers: Vec<(usize, Vec<f64>, f64, f64)> = Vec::with_capacity(HIGHD_PATHS);
        let mut best_mode: Option<(Vec<f64>, f64, bool, Vec<f64>)> = None;

        for p in 0..HIGHD_PATHS {
            let rem = highd_total_cap.saturating_sub(eval.eval_count);
            if rem == 0 {
                break;
            }
            let paths_left = HIGHD_PATHS - p;
            let per_path_share = if rem < 12 * paths_left {
                rem.min(18)
            } else {
                rem / paths_left
            };
            let elbo_reserve = if per_path_share >= 24 {
                12
            } else if per_path_share >= 15 {
                9
            } else if per_path_share >= 8 {
                3
            } else {
                0
            };
            let path_start_evals = eval.eval_count;
            let lbfgs_cap = (path_start_evals + per_path_share.saturating_sub(elbo_reserve).max(4))
                .min(highd_total_cap);
            let path_total_cap = (path_start_evals + per_path_share).min(highd_total_cap);

            let (sp, delta_opt) = if p == 0 {
                (u_start.clone(), None)
            } else {
                let delta: Vec<f64> = (0..dim)
                    .map(|_| (0.5 * jitter_rng.normal_f64()).clamp(-1.5, 1.5))
                    .collect();
                let pt: Vec<f64> = u_start
                    .iter()
                    .zip(delta.iter())
                    .map(|(&u, &d_j)| u + d_j)
                    .collect();
                (pt, Some(delta))
            };

            let (mut mu_p, mut lp_p, mut conv_p, mut dprec_p, mut pick_p) = lbfgs_ascent_u_core(
                &mut eval,
                &funnel,
                &sp,
                HIGHD_MAX_ITERS,
                scout.init_grad_inf,
                Some(lbfgs_cap),
                Some(path_total_cap),
                Some(&mut pf_rng),
                18,
            )?;

            // Clean fallback if a jittered start landed outside support: retry once with 0.1x jitter.
            if let Some(ref delta) = delta_opt
                && !lp_p.is_finite()
                && pick_p.is_none()
                && eval.eval_count + 4 <= lbfgs_cap
            {
                let sp_small: Vec<f64> = u_start
                    .iter()
                    .zip(delta.iter())
                    .map(|(&u, &d_j)| u + 0.1 * d_j)
                    .collect();
                let retry = lbfgs_ascent_u_core(
                    &mut eval,
                    &funnel,
                    &sp_small,
                    HIGHD_MAX_ITERS,
                    scout.init_grad_inf,
                    Some(lbfgs_cap),
                    Some(path_total_cap),
                    Some(&mut pf_rng),
                    18,
                )?;
                mu_p = retry.0;
                lp_p = retry.1;
                conv_p = retry.2;
                dprec_p = retry.3;
                pick_p = retry.4;
            }

            if lp_p.is_finite() {
                let replace = match &best_mode {
                    None => true,
                    Some((_, best_lp, best_conv, _)) => {
                        (conv_p && !*best_conv) || (conv_p == *best_conv && lp_p > *best_lp)
                    }
                };
                if replace {
                    best_mode = Some((mu_p, lp_p, conv_p, dprec_p));
                }
            }
            if let Some(pick) = pick_p {
                pf_centers.push((p, pick.x_best, pick.lp_x_best, pick.elbo));
                pf_tuples.push((p, pick.u_typ, pick.lp_typ));
            }
        }

        let pathfinder_starts = finalize_pathfinder_tuples(&pf_tuples, &funnel, dim);

        // Prefer the highest-ELBO typical-set checkpoint center that does not regress below
        // `u_start`, avoiding uncalibrated MAP endpoints while preserving monotonic centering.
        let best_pf_center = pf_centers
            .iter()
            .filter(|(_, x, lp_x, elbo)| {
                lp_x.is_finite()
                    && elbo.is_finite()
                    && x.iter().all(|v| v.is_finite())
                    && (!lp_start_floor.is_finite() || *lp_x >= lp_start_floor - 1e-6)
            })
            .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)))
            .cloned()
            .or_else(|| {
                pf_centers
                    .into_iter()
                    .filter(|(_, x, lp_x, elbo)| {
                        lp_x.is_finite() && elbo.is_finite() && x.iter().all(|v| v.is_finite())
                    })
                    .max_by(|a, b| a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)))
            });

        let (mode_converged, lbfgs_dprec) = match &best_mode {
            Some((_, _, conv, dprec)) => (*conv, dprec.clone()),
            None => (false, vec![1.0; dim]),
        };

        let (center_pt, mode_lp, mode_converged) = if let Some((_, x_pf, lp_pf, _)) = best_pf_center
        {
            (x_pf, lp_pf, mode_converged)
        } else if let Some((mu1, lp1, conv1, _)) = best_mode {
            (mu1, lp1, conv1)
        } else {
            let lp0 = match eval_pulled_back_u_lp(&mut eval, &funnel, &u_start)? {
                EvalOutcome::Finite(v) => v,
                EvalOutcome::OutsideSupport => 0.0,
            };
            (u_start, lp0, false)
        };

        let use_damped_lbfgs = mode_converged && !lbfgs_dprec.is_empty() && {
            let mut min_p = f64::INFINITY;
            let mut max_p = 0.0_f64;
            let mut all_ok = true;
            for &p in &lbfgs_dprec {
                if !p.is_finite() || !(1e-2..=1e2).contains(&p) {
                    all_ok = false;
                    break;
                }
                min_p = min_p.min(p);
                max_p = max_p.max(p);
            }
            all_ok && min_p > 0.0 && (max_p / min_p) <= 100.0
        };
        let diag_prec: Vec<f64> = if use_damped_lbfgs {
            lbfgs_dprec
                .iter()
                .map(|&p| p.sqrt().clamp(0.1, 10.0))
                .collect()
        } else {
            vec![1.0; dim]
        };
        let affine = build_diagonal_whitening(&center_pt, &diag_prec);
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: mode_lp + affine.log_det(),
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear: QuadraticShear::identity(dim),
            charts: vec![chart],
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (high-d) produced an invalid FrozenTransform"
        );
        return Ok(tf);
    }

    // Phase 1B: Black-box funnel non-centering (T_nc), charged against a single shared budget.
    let funnel = if options.enable_funnel_transform {
        let default_funnel_budget = (64 * dim).clamp(384, 1536);
        let funnel_budget = match phase1_cap {
            Some(cap) => default_funnel_budget.min(cap.saturating_sub(eval.eval_count)),
            None => default_funnel_budget,
        };
        discover_funnel_transform(&mut eval, &scout, seed, funnel_budget)?
    } else {
        FunnelTransform::identity(dim)
    };

    // Phase 1C: Pulled-back multi-start L-BFGS charting (STAGE_CHART).
    let mut start_points: Vec<Vec<f64>> =
        scout.starts.iter().map(|th| funnel.inverse(th)).collect();
    // Ensure overdispersed antithetic starts around both origin and u_center so isolated
    // opposite-quadrant modes (e.g. symmetric 4-mode mixtures) are reliably discovered.
    let target_starts = if dim <= 32 {
        8
    } else if dim <= 128 {
        4
    } else {
        2
    };
    let mut chart_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 0), 0);
    let u_center = funnel.inverse(&scout.center);
    let mut pair_idx = 0_usize;
    while start_points.len() < target_starts {
        let around_origin = pair_idx.is_multiple_of(2);
        let spread = if pair_idx < 2 { 3.5 } else { 6.0 };
        let delta: Vec<f64> = (0..dim)
            .map(|j| chart_rng.normal_f64() * scout.scales[j].max(0.5) * spread)
            .collect();
        let pt_pos: Vec<f64> = (0..dim)
            .map(|j| {
                if around_origin {
                    delta[j]
                } else {
                    u_center[j] + delta[j]
                }
            })
            .collect();
        start_points.push(pt_pos);
        if start_points.len() < target_starts {
            let pt_neg: Vec<f64> = (0..dim)
                .map(|j| {
                    if around_origin {
                        -delta[j]
                    } else {
                        u_center[j] - delta[j]
                    }
                })
                .collect();
            start_points.push(pt_neg);
        }
        pair_idx += 1;
    }

    let max_lbfgs_iters = if dim <= 32 {
        80
    } else if dim <= 64 {
        50
    } else {
        30
    };
    let mut pf_rng = Substream::new(seed, PhaseDomain::Pilot, stage_chain_id(STAGE_CHART, 1), 0);
    let mut pf_tuples: Vec<(usize, Vec<f64>, f64)> = Vec::new();
    let per_path_elbo_default = if start_points.len() <= 4 { 18 } else { 12 };
    let mut raw_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = Vec::new();
    for (path_idx, sp) in start_points.iter().enumerate() {
        let elbo_budget = match phase1_cap {
            None => per_path_elbo_default,
            Some(cap) => {
                // Keep enough budget reserved for downstream dense whitening when max_evals is tight.
                let reserve = 2 * dim;
                let spare = cap.saturating_sub(eval.eval_count.saturating_add(reserve));
                if spare >= 18 {
                    per_path_elbo_default.min(spare)
                } else {
                    0
                }
            }
        };
        let (mu, lp, conv, dprec, pf_pick) = lbfgs_ascent_pathfinder_u(
            &mut eval,
            &funnel,
            sp,
            max_lbfgs_iters,
            scout.init_grad_inf,
            phase1_cap,
            &mut pf_rng,
            elbo_budget,
        )?;
        if lp.is_finite() {
            raw_modes.push((mu, lp, conv, dprec));
        }
        if let Some((u_typ, lp_typ)) = pf_pick {
            pf_tuples.push((path_idx, u_typ, lp_typ));
        }
    }
    let pathfinder_starts = finalize_pathfinder_tuples(&pf_tuples, &funnel, dim);

    // Check if multiple distinct converged basins were discovered; if so, expand with
    // reflections of discovered modes plus antithetic spread starts around origin & u_center.
    if raw_modes.len() >= 2 && dim <= 64 {
        let mut has_separated = false;
        'outer: for i in 0..raw_modes.len() {
            if !raw_modes[i].2 {
                continue;
            }
            for j in (i + 1)..raw_modes.len() {
                if !raw_modes[j].2 {
                    continue;
                }
                let d_sq: f64 = raw_modes[i]
                    .0
                    .iter()
                    .zip(raw_modes[j].0.iter())
                    .map(|(&a, &b)| (a - b) * (a - b))
                    .sum();
                if d_sq.sqrt() > 1.5 {
                    has_separated = true;
                    break 'outer;
                }
            }
        }
        let within_cap = phase1_cap.is_none_or(|cap| eval.eval_count < cap);
        if has_separated && within_cap {
            let mut extra_starts: Vec<Vec<f64>> = Vec::with_capacity(8);
            // First, add origin-reflected probes `-mu` of distinct converged modes to catch
            // opposite-quadrant symmetric basins.
            for m in raw_modes.iter().filter(|m| m.2).take(4) {
                let reflected: Vec<f64> = m.0.iter().map(|&v| -v).collect();
                let already_near = raw_modes.iter().any(|existing| {
                    let d_sq: f64 = existing
                        .0
                        .iter()
                        .zip(reflected.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum();
                    d_sq.sqrt() < 1.5
                });
                if !already_near {
                    extra_starts.push(reflected);
                }
            }
            let mut extra_pair = 0_usize;
            while extra_starts.len() < 8 {
                let around_origin = extra_pair.is_multiple_of(2);
                let spread = 3.5 + (extra_pair as f64) * 1.5;
                let delta: Vec<f64> = (0..dim)
                    .map(|j| chart_rng.normal_f64() * scout.scales[j].max(0.5) * spread)
                    .collect();
                let pt_pos: Vec<f64> = (0..dim)
                    .map(|j| {
                        if around_origin {
                            delta[j]
                        } else {
                            u_center[j] + delta[j]
                        }
                    })
                    .collect();
                extra_starts.push(pt_pos);
                if extra_starts.len() < 8 {
                    let pt_neg: Vec<f64> = (0..dim)
                        .map(|j| {
                            if around_origin {
                                -delta[j]
                            } else {
                                u_center[j] - delta[j]
                            }
                        })
                        .collect();
                    extra_starts.push(pt_neg);
                }
                extra_pair += 1;
            }
            for pt in &extra_starts {
                if phase1_cap.is_some_and(|cap| eval.eval_count >= cap) {
                    break;
                }
                let (mu, lp, conv, dprec) = lbfgs_ascent_u(
                    &mut eval,
                    &funnel,
                    pt,
                    max_lbfgs_iters,
                    scout.init_grad_inf,
                    phase1_cap,
                )?;
                if lp.is_finite() && (conv || phase1_cap.is_none_or(|cap| eval.eval_count < cap)) {
                    raw_modes.push((mu, lp, conv, dprec));
                }
            }
        }
    }

    // Fallback if all L-BFGS runs failed/diverged.
    if raw_modes.is_empty() {
        let lp0 = match eval_pulled_back_u_lp(&mut eval, &funnel, &u_center)? {
            EvalOutcome::Finite(v) => v,
            EvalOutcome::OutsideSupport => 0.0,
        };
        let affine = build_diagonal_whitening(&u_center, &scout.diag_prec_est);
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: lp0,
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear: QuadraticShear::identity(dim),
            charts: vec![chart],
            pathfinder_starts,
            mode_converged: false,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (fallback) produced an invalid FrozenTransform"
        );
        return Ok(tf);
    }

    // Sort modes descending by log-density. Only converged stationary points (`conv == true`)
    // may create multiple charts; if no L-BFGS run converged, keep only the single highest-lp
    // point (`K = 1`, `mode_converged = false`) so unconverged iterates along a curved ridge
    // never spawn spurious multimodal charts.
    raw_modes.sort_by(|a, b| b.1.total_cmp(&a.1));
    let any_converged = raw_modes.iter().any(|m| m.2);
    let candidate_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = if any_converged {
        raw_modes.into_iter().filter(|m| m.2).collect()
    } else {
        raw_modes.into_iter().take(1).collect()
    };
    let best_lp = candidate_modes[0].1;

    let mut kept_modes: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = Vec::new();
    for mode in candidate_modes {
        if best_lp - mode.1 > 25.0 {
            continue;
        }
        let mut merged = false;
        for existing in &kept_modes {
            // Diagonal Mahalanobis distance using existing diag_prec.
            let mut dm_sq = 0.0;
            for j in 0..dim {
                let diff = mode.0[j] - existing.0[j];
                let prec_j = existing.3[j].max(1e-4);
                dm_sq += prec_j * diff * diff;
            }
            let dm = dm_sq.sqrt();
            if dm < 1.5 {
                // 5-point chord valley barrier check.
                let min_end = mode.1.min(existing.1);
                let mut max_barrier = 0.0_f64;
                for t_idx in 1..=4 {
                    let t = f64::from(t_idx) * 0.2;
                    let pt: Vec<f64> = (0..dim)
                        .map(|j| (1.0 - t) * existing.0[j] + t * mode.0[j])
                        .collect();
                    let lp_t = match eval_pulled_back_u_lp(&mut eval, &funnel, &pt)? {
                        EvalOutcome::Finite(v) => v,
                        EvalOutcome::OutsideSupport => f64::NEG_INFINITY,
                    };
                    let barrier = min_end - lp_t;
                    if barrier > max_barrier {
                        max_barrier = barrier;
                    }
                }
                if max_barrier <= 0.35 {
                    merged = true;
                    break;
                }
            }
        }
        if !merged {
            kept_modes.push(mode);
            if kept_modes.len() >= 8 {
                break;
            }
        }
    }

    let mode_converged = kept_modes[0].2;

    // Phase 1D: Dimension-independent basin audit (`STAGE_BASIN`, `dim <= 32`).
    // Pre-build & cache chart dense SPD whitenings so the audit runs in exact chart-whitened
    // coordinates with zero duplicate Hessian evaluations.
    let mut chart_affines: Vec<Option<AffineWhitening>> = vec![None; kept_modes.len()];
    if dim <= 32
        && mode_converged
        && kept_modes.len() < 8
        && phase1_cap.is_none_or(|cap| eval.eval_count + 2 * dim * kept_modes.len() < cap)
    {
        for (idx, (mu_k, _, _, dprec_k)) in kept_modes.iter().enumerate() {
            chart_affines[idx] = Some(build_dense_whitening(&mut eval, &funnel, mu_k, dprec_k)?);
        }
        run_basin_audit(
            &mut eval,
            &funnel,
            &mut kept_modes,
            &mut chart_affines,
            seed,
            max_lbfgs_iters,
            scout.init_grad_inf,
            phase1_cap,
        )?;
        // Re-sort modes and cached chart whitenings by descending log-density in case Phase 1D
        // discovered a higher-density mode.
        if kept_modes.len() > 1 {
            let mut paired: Vec<_> = kept_modes.into_iter().zip(chart_affines).collect();
            paired.sort_by(|a, b| b.0.1.total_cmp(&a.0.1));
            let (modes_sorted, affs_sorted): (Vec<_>, Vec<_>) = paired.into_iter().unzip();
            kept_modes = modes_sorted;
            chart_affines = affs_sorted;
        }
    }

    let mode_converged = kept_modes[0].2;
    let k_charts = kept_modes.len();

    if k_charts == 1 {
        // Single Coordinate Contract (K = 1):
        // Global T_aff(w) = mu_1 + S w, standardized chart (mu_tilde = 0, L_tilde = I) in q_0(z).
        let (ref mu1, lp1, _, ref dprec1) = kept_modes[0];
        let affine = if let Some(cached) = chart_affines[0].take() {
            cached
        } else if dim <= 128 {
            build_dense_whitening(&mut eval, &funnel, mu1, dprec1)?
        } else {
            build_diagonal_whitening(mu1, dprec1)
        };
        let allow_shear = options.enable_quadratic_shear
            && mode_converged
            && phase1_cap.is_none_or(|cap| eval.eval_count < cap);
        let shear = if allow_shear {
            try_fit_quadratic_shear(&mut eval, &funnel, &affine, seed, phase1_cap)?
        } else {
            QuadraticShear::identity(dim)
        };
        let chart = LocalChart {
            center: vec![0.0; dim],
            scale: AffineWhitening::identity(dim),
            weight: 1.0,
            mode_lp: lp1 + affine.log_det(),
        };
        let tf = FrozenTransform {
            dim,
            funnel,
            affine,
            shear,
            charts: vec![chart],
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (K=1) produced an invalid FrozenTransform"
        );
        Ok(tf)
    } else {
        // Single Coordinate Contract (K > 1):
        // Global T_aff = Id, T_qtm = Id; each chart retains its own (mu_k, L_k) in q_0(z).
        let mut charts = Vec::with_capacity(k_charts);
        let mut raw_log_w = Vec::with_capacity(k_charts);
        for (idx, (mu_k, lp_k, _, dprec_k)) in kept_modes.iter().enumerate() {
            let mut local_aff = if let Some(cached) = chart_affines[idx].take() {
                cached
            } else if dim <= 128 {
                build_dense_whitening(&mut eval, &funnel, mu_k, dprec_k)?
            } else {
                build_diagonal_whitening(mu_k, dprec_k)
            };
            // Store linear factor with zero shift inside `chart.scale` and center in `chart.center`.
            let center = local_aff.shift.clone();
            local_aff.shift.fill(0.0);
            let laplace_log_mass = lp_k + local_aff.log_det();
            raw_log_w.push(laplace_log_mass);
            charts.push(LocalChart {
                center,
                scale: local_aff,
                weight: 1.0 / (k_charts as f64),
                mode_lp: *lp_k,
            });
        }

        // Normalize chart weights with defensive floor pi_k >= 0.05 / K.
        let max_lw = raw_log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = raw_log_w.iter().map(|&lw| (lw - max_lw).exp()).sum();
        let floor_w = 0.05 / (k_charts as f64);
        let mut total_w = 0.0;
        for (ch, &lw) in charts.iter_mut().zip(raw_log_w.iter()) {
            let w_raw = if sum_e > 0.0 && sum_e.is_finite() {
                (lw - max_lw).exp() / sum_e
            } else {
                1.0 / (k_charts as f64)
            };
            ch.weight = w_raw.max(floor_w);
            total_w += ch.weight;
        }
        for ch in &mut charts {
            ch.weight /= total_w;
        }

        let tf = FrozenTransform {
            dim,
            funnel,
            affine: AffineWhitening::identity(dim),
            shear: QuadraticShear::identity(dim),
            charts,
            pathfinder_starts,
            mode_converged,
            phase1_evals: eval.eval_count,
            phase1_nonfinite: eval.n_nonfinite,
        };
        assert_eq!(
            tf.validate(),
            Ok(()),
            "build_frozen_transform (K>1) produced an invalid FrozenTransform"
        );
        Ok(tf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::oracle::{
        CapabilitySet, DensityEvaluator, DensitySemantics, DerivativeSource, ExecutionAffinity,
        OracleDescriptor, OracleKind,
    };

    /// Coupled 300D hierarchical Gaussian:
    /// `mu = theta[0] ~ N(2.5, 1.0)`, `theta[j] | mu ~ N(mu, sigma_j^2)` with tight
    /// off-diagonal coupling across all 299 children (`sigma_j = 0.05` on half, `0.2` on half).
    /// Under 8 Rademacher probes, off-diagonal coupling produces wildly noisy scales;
    /// the high-D fast path must NOT freeze Rademacher noise into `affine`.
    struct CoupledHierarchicalGaussian {
        dim: usize,
        mu_prior_mean: f64,
        child_prec: Vec<f64>,
    }

    impl CoupledHierarchicalGaussian {
        fn new(dim: usize) -> Self {
            let mut child_prec = vec![1.0; dim];
            for (j, slot) in child_prec.iter_mut().enumerate().skip(1) {
                let sigma = if j % 2 == 0 { 0.05 } else { 0.2 };
                *slot = 1.0 / (sigma * sigma);
            }
            Self {
                dim,
                mu_prior_mean: 2.5,
                child_prec,
            }
        }
    }

    impl DensityEvaluator for CoupledHierarchicalGaussian {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mu = theta[0];
            let d_mu = mu - self.mu_prior_mean;
            let mut lp = -0.5 * d_mu * d_mu;
            for j in 1..self.dim {
                let diff = theta[j] - mu;
                lp -= 0.5 * self.child_prec[j] * diff * diff;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for CoupledHierarchicalGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mu = theta[0];
            let d_mu = mu - self.mu_prior_mean;
            let mut lp = -0.5 * d_mu * d_mu;
            let mut g0 = -d_mu;
            for j in 1..self.dim {
                let diff = theta[j] - mu;
                let prec = self.child_prec[j];
                lp -= 0.5 * prec * diff * diff;
                let gj = -prec * diff;
                grad_out[j] = gj;
                g0 -= gj;
            }
            grad_out[0] = g0;
            Ok(EvalOutcome::Finite(lp))
        }
    }

    fn make_desc(dim: usize) -> OracleDescriptor {
        OracleDescriptor {
            name: format!("test_highd_{dim}"),
            dim,
            kind: OracleKind::Density(DensitySemantics::unnormalized_lebesgue()),
            affinity: ExecutionAffinity::ConcurrentWorkers,
            capabilities: CapabilitySet::LOG_DENSITY | CapabilitySet::GRAD,
            grad_source: Some(DerivativeSource::Analytical),
            hessian_source: None,
            param_names: (0..dim).map(|j| format!("theta_{j}")).collect(),
        }
    }

    #[test]
    fn highd_coupled_hierarchical_gaussian_avoids_noisy_rademacher_whitening() {
        let dim = 300;
        let mut eval = CoupledHierarchicalGaussian::new(dim);
        let desc = make_desc(dim);
        let opts = Phase1Options::default();

        let tf = build_frozen_transform(&mut eval, &desc, 2026_0504, &opts)
            .expect("high-D build_frozen_transform must succeed");

        assert_eq!(tf.dim, dim);
        assert_eq!(tf.charts.len(), 1);

        // Verify affine scales are never frozen with wild Rademacher noise:
        // either exact identity (1.0) or strictly bounded damped [1/sqrt(10), 1/sqrt(0.1)].
        let min_allowed_scale = 10.0_f64.sqrt().recip() - 1e-12;
        let max_allowed_scale = 0.1_f64.sqrt().recip() + 1e-12;
        match &tf.affine.op {
            AffineOperator::Diagonal { scale, log_det } => {
                assert_eq!(scale.len(), dim);
                assert!(log_det.is_finite());
                if tf.mode_converged {
                    for &s in scale {
                        assert!(
                            (min_allowed_scale..=max_allowed_scale).contains(&s),
                            "high-D scale {s} outside conservative damped bounds [{min_allowed_scale}, {max_allowed_scale}]"
                        );
                    }
                } else {
                    for &s in scale {
                        assert!(
                            (s - 1.0).abs() < 1e-12,
                            "unconverged high-D transform must freeze identity scale, got {s}"
                        );
                    }
                    assert!(log_det.abs() < 1e-12);
                }
                // Ratio max/min scale must remain tame (<= 10.0), unlike noisy Rademacher (> 50x).
                let s_min = scale.iter().copied().fold(f64::INFINITY, f64::min);
                let s_max = scale.iter().copied().fold(0.0_f64, f64::max);
                assert!(
                    s_max / s_min <= 10.0 + 1e-9,
                    "high-D scale spread too wide: max={s_max}, min={s_min}"
                );
            }
            other => panic!("expected Diagonal affine whitening for dim >= 256, got {other:?}"),
        }

        // Verify L-BFGS warm-start actually moved center into higher density than the origin.
        let mut g_buf = vec![0.0; dim];
        let origin = vec![0.0; dim];
        let lp_origin = match eval.log_density_grad(&origin, &mut g_buf).unwrap() {
            EvalOutcome::Finite(v) => v,
            EvalOutcome::OutsideSupport => panic!("origin must be finite"),
        };
        let lp_center = match eval.log_density_grad(&tf.affine.shift, &mut g_buf).unwrap() {
            EvalOutcome::Finite(v) => v,
            EvalOutcome::OutsideSupport => panic!("center must be finite"),
        };
        assert!(
            lp_center >= lp_origin,
            "warm-start center lp ({lp_center}) should be >= origin lp ({lp_origin})"
        );
    }

    /// Well-conditioned 260D diagonal Gaussian to exercise the converged damped L-BFGS branch
    /// and bounded `phase1_cap` budget compliance at `dim >= 256`.
    struct WellConditionedDiagGaussian {
        mean: Vec<f64>,
        prec: Vec<f64>,
    }

    impl DensityEvaluator for WellConditionedDiagGaussian {
        fn dim(&self) -> usize {
            self.mean.len()
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for j in 0..self.mean.len() {
                let d = theta[j] - self.mean[j];
                lp -= 0.5 * self.prec[j] * d * d;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for WellConditionedDiagGaussian {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for j in 0..self.mean.len() {
                let d = theta[j] - self.mean[j];
                lp -= 0.5 * self.prec[j] * d * d;
                grad_out[j] = -self.prec[j] * d;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn highd_well_conditioned_gaussian_centers_cleanly_and_bounds_scales() {
        let dim = 260;
        let mean = vec![1.5; dim];
        let prec: Vec<f64> = (0..dim)
            .map(|j| if j % 2 == 0 { 0.5 } else { 4.0 })
            .collect();
        let mut eval = WellConditionedDiagGaussian { mean, prec };
        let desc = make_desc(dim);
        let opts = Phase1Options {
            max_evals: 80,
            ..Phase1Options::default()
        };

        let tf = build_frozen_transform(&mut eval, &desc, 2026_0505, &opts)
            .expect("high-D well-conditioned transform must succeed");

        assert_eq!(tf.dim, dim);
        assert!(
            tf.phase1_evals <= 50,
            "high-D fast path should respect bounded O(d) budget, used {} evals",
            tf.phase1_evals
        );
        let min_allowed_scale = 10.0_f64.sqrt().recip() - 1e-12;
        let max_allowed_scale = 0.1_f64.sqrt().recip() + 1e-12;
        match &tf.affine.op {
            AffineOperator::Diagonal { scale, .. } => {
                for &s in scale {
                    assert!(
                        (min_allowed_scale..=max_allowed_scale).contains(&s),
                        "damped scale {s} outside bounds"
                    );
                }
            }
            other => panic!("expected Diagonal affine whitening, got {other:?}"),
        }
    }

    /// 1,000D block-correlated Gaussian (`rho = 0.85`, heterogeneous scales, shifted mean).
    struct CorrGauss1000 {
        dim: usize,
        rho: f64,
    }

    impl DensityEvaluator for CorrGauss1000 {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let inv_det = 1.0 / (1.0 - self.rho * self.rho);
            let mut lp = 0.0;
            for b in 0..(self.dim / 2) {
                let i = 2 * b;
                let j = i + 1;
                let xi = (theta[i] - 0.5) / 0.5;
                let xj = f64::midpoint(theta[j], 1.0);
                lp -= 0.5 * inv_det * (xi * xi - 2.0 * self.rho * xi * xj + xj * xj);
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for CorrGauss1000 {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let inv_det = 1.0 / (1.0 - self.rho * self.rho);
            let mut lp = 0.0;
            for b in 0..(self.dim / 2) {
                let i = 2 * b;
                let j = i + 1;
                let xi = (theta[i] - 0.5) / 0.5;
                let xj = f64::midpoint(theta[j], 1.0);
                lp -= 0.5 * inv_det * (xi * xi - 2.0 * self.rho * xi * xj + xj * xj);
                grad_out[i] = -inv_det * (xi - self.rho * xj) / 0.5;
                grad_out[j] = -inv_det * (xj - self.rho * xi) / 2.0;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    /// 1,000D independent Sinh-Arcsinh non-Gaussian target (`delta = 0.7, eps = 0.5`).
    struct SinhArcsinh1000 {
        dim: usize,
        delta: f64,
        eps: f64,
    }

    impl DensityEvaluator for SinhArcsinh1000 {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for &x in theta {
                let u = self.delta * x.asinh() - self.eps;
                let z = u.sinh();
                let ch = u.cosh();
                lp += -0.5 * z * z + ch.ln() - 0.5 * (1.0 + x * x).ln();
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for SinhArcsinh1000 {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for (j, &x) in theta.iter().enumerate() {
                let u = self.delta * x.asinh() - self.eps;
                let z = u.sinh();
                let ch = u.cosh();
                let s2 = 1.0 + x * x;
                let du_dx = self.delta / s2.sqrt();
                lp += -0.5 * z * z + ch.ln() - 0.5 * s2.ln();
                grad_out[j] = (-z * ch + u.tanh()) * du_dx - x / s2;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    /// 1,000D Neal's Funnel: `theta[0] ~ N(0, 3^2)`, `theta[i] | theta[0] ~ N(0, exp(theta[0]))`.
    struct NealFunnel1000 {
        dim: usize,
    }

    impl DensityEvaluator for NealFunnel1000 {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let v = theta[0];
            let inv_var = (-v).exp();
            if !inv_var.is_finite() {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let sum_sq: f64 = theta[1..].iter().map(|&x| x * x).sum();
            #[allow(clippy::cast_precision_loss)]
            let n_ch = (self.dim - 1) as f64;
            let lp = -(v * v) / 18.0 - 0.5 * n_ch * v - 0.5 * inv_var * sum_sq;
            if lp.is_finite() {
                Ok(EvalOutcome::Finite(lp))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }

    impl GradEvaluator for NealFunnel1000 {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let v = theta[0];
            let inv_var = (-v).exp();
            if !inv_var.is_finite() {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let mut sum_sq = 0.0;
            for j in 1..self.dim {
                let x = theta[j];
                sum_sq += x * x;
                grad_out[j] = -inv_var * x;
            }
            #[allow(clippy::cast_precision_loss)]
            let n_ch = (self.dim - 1) as f64;
            grad_out[0] = -v / 9.0 - 0.5 * n_ch + 0.5 * inv_var * sum_sq;
            let lp = -(v * v) / 18.0 - 0.5 * n_ch * v - 0.5 * inv_var * sum_sq;
            if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                Ok(EvalOutcome::Finite(lp))
            } else {
                Ok(EvalOutcome::OutsideSupport)
            }
        }
    }

    #[test]
    fn highd_funnel_detector_zero_fp_on_1000d_gauss_and_sinh_arcsinh() {
        let dim = 1000;
        let seed = 2026_0510;

        // 1. CorrGauss1000 must exit via Gate #1 in <= 12 evals with 0 edges.
        let mut gauss = CorrGauss1000 { dim, rho: 0.85 };
        let mut eval_g = CountingEval::new(&mut gauss);
        let scout_g = run_typical_set_scout(&mut eval_g, dim, seed)
            .expect("scout on CorrGauss1000 must succeed");
        let before_g = eval_g.eval_count;
        let funnel_g = discover_funnel_transform_highd(&mut eval_g, &scout_g, seed, 40)
            .expect("high-D funnel detector on CorrGauss1000 must succeed");
        let used_g = eval_g.eval_count - before_g;
        assert!(
            funnel_g.is_identity() && funnel_g.children.is_empty(),
            "CorrGauss1000 must produce 0 funnel edges, got {}",
            funnel_g.children.len()
        );
        assert!(
            used_g <= 12,
            "CorrGauss1000 must exit in <= 12 evals via Gate #1, used {used_g}"
        );

        // 2. SinhArcsinh1000 must exit via Gate #2 in <= 16 evals with 0 edges.
        let mut sas = SinhArcsinh1000 {
            dim,
            delta: 0.7,
            eps: 0.5,
        };
        let mut eval_s = CountingEval::new(&mut sas);
        let scout_s = run_typical_set_scout(&mut eval_s, dim, seed)
            .expect("scout on SinhArcsinh1000 must succeed");
        let before_s = eval_s.eval_count;
        let funnel_s = discover_funnel_transform_highd(&mut eval_s, &scout_s, seed, 40)
            .expect("high-D funnel detector on SinhArcsinh1000 must succeed");
        let used_s = eval_s.eval_count - before_s;
        assert!(
            funnel_s.is_identity() && funnel_s.children.is_empty(),
            "SinhArcsinh1000 must produce 0 funnel edges, got {}",
            funnel_s.children.len()
        );
        assert!(
            used_s <= 16,
            "SinhArcsinh1000 must exit in <= 16 evals via Gate #2, used {used_s}"
        );
    }

    #[test]
    fn highd_funnel_detector_recovers_1000d_neal_funnel_within_40_evals() {
        let dim = 1000;
        let seed = 2026_0511;
        let mut neal = NealFunnel1000 { dim };
        let mut eval = CountingEval::new(&mut neal);
        let scout = run_typical_set_scout(&mut eval, dim, seed)
            .expect("scout on NealFunnel1000 must succeed");
        let before = eval.eval_count;
        let funnel = discover_funnel_transform_highd(&mut eval, &scout, seed, 40)
            .expect("high-D funnel detector on NealFunnel1000 must succeed");
        let used = eval.eval_count - before;

        assert!(
            used <= 45,
            "1000D Neal funnel detection must stay within budget (<= 45 evals), used {used}"
        );
        assert!(
            funnel.children.len() >= 950,
            "expected >= 950/999 funnel children on 1000D Neal funnel, got {}",
            funnel.children.len()
        );
        assert_eq!(funnel.order.len(), dim);
        let pos_parent = funnel
            .order
            .iter()
            .position(|&idx| idx == 0)
            .expect("parent 0 must appear in topological order");
        for ch in &funnel.children {
            assert_eq!(ch.parent_idx, 0, "expected parent_idx == 0");
            assert!(
                (ch.alpha - 0.5).abs() < 0.05,
                "expected alpha ~ 0.5, got {}",
                ch.alpha
            );
            assert!(
                ch.anchor_c.abs() < 0.5,
                "expected Laplace anchor c_0 ~ 0.0, got {}",
                ch.anchor_c
            );
            let pos_child = funnel
                .order
                .iter()
                .position(|&idx| idx == ch.child_idx)
                .expect("child must appear in topological order");
            assert!(
                pos_parent < pos_child,
                "parent must precede child in topological order"
            );
        }

        // Also verify end-to-end build_frozen_transform wires the high-D funnel detector cleanly.
        let mut neal_e2e = NealFunnel1000 { dim };
        let desc = make_desc(dim);
        let tf = build_frozen_transform(&mut neal_e2e, &desc, seed, &Phase1Options::default())
            .expect("build_frozen_transform on 1000D Neal funnel must succeed");
        assert!(
            tf.funnel.children.len() >= 950,
            "end-to-end 1000D Neal funnel should recover >= 950 children, got {}",
            tf.funnel.children.len()
        );
    }

    /// Rotated 12D 2-mode Gaussian mixture (`90/10` weights, Mahalanobis separation `sep = 8.0`).
    struct Rotated12dMixture {
        dim: usize,
        q_rows: Vec<Vec<f64>>,
        eig_vars: Vec<f64>,
        mu0: Vec<f64>,
        mu1: Vec<f64>,
        log_w0: f64,
        log_w1: f64,
    }

    impl Rotated12dMixture {
        fn new() -> Self {
            let dim = 12;
            // Deterministic dense Householder reflection Q = I - 2 v v^T / ||v||^2.
            let mut v = vec![0.0_f64; dim];
            for (j, slot) in v.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let x = (j as f64) + 1.0;
                *slot = if j % 2 == 0 { x } else { -0.7 * x };
            }
            let v_norm_sq: f64 = v.iter().map(|&x| x * x).sum();
            let mut q_rows = vec![vec![0.0_f64; dim]; dim];
            for i in 0..dim {
                for j in 0..dim {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    q_rows[i][j] = delta - 2.0 * v[i] * v[j] / v_norm_sq;
                }
            }
            // Anisotropic eigenvalues spanning [0.25, 4.0] in rotated eigenbasis.
            let eig_vars: Vec<f64> = (0..dim)
                .map(|j| {
                    #[allow(clippy::cast_precision_loss)]
                    let t = (j as f64) / ((dim - 1) as f64);
                    0.25_f64 * 16.0_f64.powf(t)
                })
                .collect();
            let mu0 = vec![0.0_f64; dim];
            // Place second mode at exact whitened Mahalanobis separation sep = 8.0 along rotated
            // eigen-direction `q_col_0`: mu1 = 8.0 * sqrt(eig_vars[0]) * Q e_0.
            let sep = 8.0;
            let mu1: Vec<f64> = (0..dim)
                .map(|i| sep * eig_vars[0].sqrt() * q_rows[i][0])
                .collect();
            Self {
                dim,
                q_rows,
                eig_vars,
                mu0,
                mu1,
                log_w0: 0.90_f64.ln(),
                log_w1: 0.10_f64.ln(),
            }
        }

        fn comp_lp_grad(&self, theta: &[f64], mu: &[f64]) -> (f64, Vec<f64>) {
            let mut y = vec![0.0_f64; self.dim];
            // y = Q^T (theta - mu)
            for k in 0..self.dim {
                let mut acc = 0.0;
                for i in 0..self.dim {
                    acc += self.q_rows[i][k] * (theta[i] - mu[i]);
                }
                y[k] = acc;
            }
            let mut lp = 0.0;
            let mut scaled = vec![0.0_f64; self.dim];
            for k in 0..self.dim {
                let inv_v = 1.0 / self.eig_vars[k];
                lp -= 0.5 * y[k] * y[k] * inv_v;
                scaled[k] = -y[k] * inv_v;
            }
            // grad = Q * scaled
            let mut grad = vec![0.0_f64; self.dim];
            for i in 0..self.dim {
                let mut acc = 0.0;
                for k in 0..self.dim {
                    acc += self.q_rows[i][k] * scaled[k];
                }
                grad[i] = acc;
            }
            (lp, grad)
        }
    }

    impl DensityEvaluator for Rotated12dMixture {
        fn dim(&self) -> usize {
            self.dim
        }

        fn log_density(&mut self, theta: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let (lp0, _) = self.comp_lp_grad(theta, &self.mu0);
            let (lp1, _) = self.comp_lp_grad(theta, &self.mu1);
            Ok(EvalOutcome::Finite(log_add_exp(
                self.log_w0 + lp0,
                self.log_w1 + lp1,
            )))
        }
    }

    impl GradEvaluator for Rotated12dMixture {
        fn log_density_grad(
            &mut self,
            theta: &[f64],
            grad_out: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let (lp0, g0) = self.comp_lp_grad(theta, &self.mu0);
            let (lp1, g1) = self.comp_lp_grad(theta, &self.mu1);
            let a0 = self.log_w0 + lp0;
            let a1 = self.log_w1 + lp1;
            let lp = log_add_exp(a0, a1);
            let r0 = (a0 - lp).exp();
            let r1 = (a1 - lp).exp();
            for j in 0..self.dim {
                grad_out[j] = r0 * g0[j] + r1 * g1[j];
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn basin_audit_discovers_missed_rotated_12d_mode() {
        let seed = 2026_0512;
        let mut target = Rotated12dMixture::new();
        let dim = target.dim;
        let mu0 = target.mu0.clone();
        let mu1 = target.mu1.clone();

        // 1. Direct Phase 1D basin audit test: start with ONLY Mode 0 known (simulating a missed
        //    rotated minor mode) and verify `run_basin_audit` discovers Mode 1.
        {
            let mut eval = CountingEval::new(&mut target);
            let funnel = FunnelTransform::identity(dim);
            let mut g_tmp = vec![0.0; dim];
            let EvalOutcome::Finite(lp0) = eval.eval_grad(&mu0, &mut g_tmp).unwrap() else {
                panic!("mu0 must be finite");
            };
            let dprec0 = vec![1.0; dim];
            let aff0 = build_dense_whitening(&mut eval, &funnel, &mu0, &dprec0)
                .expect("dense whitening at mu0 must succeed");
            let mut kept_modes = vec![(mu0.clone(), lp0, true, dprec0)];
            let mut chart_affines = vec![Some(aff0)];

            run_basin_audit(
                &mut eval,
                &funnel,
                &mut kept_modes,
                &mut chart_affines,
                seed,
                80,
                1.0,
                None,
            )
            .expect("basin audit must succeed");

            assert!(
                kept_modes.len() >= 2,
                "Phase 1D basin audit must discover the missed rotated 12D mode, kept {}",
                kept_modes.len()
            );
            let found_mu1 = kept_modes.iter().any(|m| {
                let d_sq: f64 =
                    m.0.iter()
                        .zip(mu1.iter())
                        .map(|(&a, &b)| (a - b) * (a - b))
                        .sum();
                d_sq.sqrt() < 0.25
            });
            assert!(found_mu1, "basin audit did not locate Mode 1 near mu1");
        }

        // 2. End-to-end `build_frozen_transform` on the rotated 12D 90/10 mixture finds BOTH modes.
        let mut target_e2e = Rotated12dMixture::new();
        let desc = make_desc(dim);
        let opts = Phase1Options {
            enable_funnel_transform: false,
            ..Phase1Options::default()
        };
        let tf = build_frozen_transform(&mut target_e2e, &desc, seed, &opts)
            .expect("build_frozen_transform on rotated 12D mixture must succeed");
        assert!(
            tf.charts.len() >= 2,
            "expected >= 2 charts on rotated 12D 2-mode mixture, got {}",
            tf.charts.len()
        );
        let near_mu0 = tf.charts.iter().any(|ch| {
            let d_sq: f64 = ch
                .center
                .iter()
                .zip(mu0.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            d_sq.sqrt() < 0.25
        });
        let near_mu1 = tf.charts.iter().any(|ch| {
            let d_sq: f64 = ch
                .center
                .iter()
                .zip(mu1.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            d_sq.sqrt() < 0.25
        });
        assert!(
            near_mu0 && near_mu1,
            "expected charts covering both mu0 (found={near_mu0}) and mu1 (found={near_mu1})"
        );
    }

    #[test]
    fn quadratic_shear_full_lower_triangular_roundtrip_and_vjp_exact() {
        // 4D orthonormal basis (Householder reflection) on free_indices = [0, 1, 2, 3]
        // with diagonal AND off-diagonal cross-terms across multiple rows c = 1, 2, 3.
        let v_h = [0.5_f64, -0.3, 0.7, -0.4];
        let v_n2: f64 = v_h.iter().map(|x| x * x).sum();
        let mut basis = vec![vec![0.0_f64; 4]; 4];
        for col in 0..4 {
            for row in 0..4 {
                let d = if row == col { 1.0 } else { 0.0 };
                basis[col][row] = d - 2.0 * v_h[row] * v_h[col] / v_n2;
            }
        }
        let shear = QuadraticShear {
            dim: 5,
            free_indices: vec![0, 2, 3, 4],
            basis,
            coeffs: vec![
                (1, 0, 0, 0.42),
                (2, 0, 0, -0.31),
                (2, 0, 1, 0.67),
                (2, 1, 1, 0.25),
                (3, 0, 1, -0.55),
                (3, 0, 2, 0.38),
                (3, 1, 2, -0.44),
                (3, 2, 2, 0.19),
            ],
            rho_before: 0.8,
            rho_after: 0.01,
        };
        assert!(shear.is_active());
        assert!(!shear.is_identity());

        let z = [0.65_f64, -1.2, -0.48, 0.91, -0.33];
        let w = shear.forward(&z);
        let z_rt = shear.inverse(&w);
        for j in 0..5 {
            assert!(
                (z[j] - z_rt[j]).abs() < 1e-12,
                "roundtrip mismatch at {j}: {} vs {}",
                z[j],
                z_rt[j]
            );
        }

        // Exact VJP check against central finite differences.
        let g_w = [0.7_f64, -0.5, 1.1, -0.8, 0.4];
        let g_z = shear.vjp(&z, &g_w);
        let eps = 1e-6;
        for j in 0..5 {
            let mut zp = z;
            let mut zm = z;
            zp[j] += eps;
            zm[j] -= eps;
            let wp = shear.forward(&zp);
            let wm = shear.forward(&zm);
            let fp: f64 = wp.iter().zip(g_w.iter()).map(|(a, b)| a * b).sum();
            let fm: f64 = wm.iter().zip(g_w.iter()).map(|(a, b)| a * b).sum();
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (g_z[j] - fd).abs() < 1e-8,
                "VJP mismatch at {j}: analytic={} vs fd={fd}",
                g_z[j]
            );
        }
    }

    struct Rotated3dParabola {
        alpha: f64,
    }

    impl DensityEvaluator for Rotated3dParabola {
        fn dim(&self) -> usize {
            3
        }
        fn log_density(&mut self, th: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let inv_s2 = 2.0_f64.sqrt().recip();
            let x1 = inv_s2 * (th[0] + th[1]);
            let r = th[2] - self.alpha * x1 * x1;
            Ok(EvalOutcome::Finite(
                -0.5 * th[0] * th[0] - 0.5 * th[1] * th[1] - 0.5 * r * r,
            ))
        }
    }

    impl GradEvaluator for Rotated3dParabola {
        fn log_density_grad(
            &mut self,
            th: &[f64],
            g: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let inv_s2 = 2.0_f64.sqrt().recip();
            let x1 = inv_s2 * (th[0] + th[1]);
            let r = th[2] - self.alpha * x1 * x1;
            let dr_dx = -2.0 * self.alpha * x1 * inv_s2;
            g[0] = -th[0] - r * dr_dx;
            g[1] = -th[1] - r * dr_dx;
            g[2] = -r;
            Ok(EvalOutcome::Finite(
                -0.5 * th[0] * th[0] - 0.5 * th[1] * th[1] - 0.5 * r * r,
            ))
        }
    }

    #[test]
    fn quadratic_shear_deserializes_legacy_3tuple_format() {
        let legacy_json = r#"{
            "dim": 2,
            "free_indices": [0, 1],
            "basis": [[1.0, 0.0], [0.0, 1.0]],
            "coeffs": [[1, 0, 0.75]],
            "rho_before": 0.9,
            "rho_after": 0.1
        }"#;
        let shear: QuadraticShear = serde_json::from_str(legacy_json)
            .expect("legacy 3-tuple QuadraticShear must deserialize");
        assert_eq!(shear.coeffs, vec![(1, 0, 0, 0.75)]);
        assert!(shear.is_active());
        let w = shear.forward(&[2.0, 1.0]);
        assert!((w[0] - 2.0).abs() < 1e-12 && (w[1] - 4.0).abs() < 1e-12);
    }

    #[test]
    fn quadratic_shear_recovers_exact_rotated_3d_parabola() {
        let mut target = Rotated3dParabola { alpha: 3.0 };
        let mut eval = CountingEval::new(&mut target);
        let funnel = FunnelTransform::identity(3);
        let affine = AffineWhitening::identity(3);
        let shear = try_fit_quadratic_shear(&mut eval, &funnel, &affine, 42, None)
            .expect("try_fit_quadratic_shear");
        assert!(
            shear.is_active(),
            "expected shear active on rotated 3D parabola"
        );
        assert!(
            shear.rho_after < 1e-3,
            "expected near-exact flattening (rho_after < 1e-3), got {}",
            shear.rho_after
        );
    }

    struct Rosenbrock5Pair10d {
        b: f64,
    }

    impl DensityEvaluator for Rosenbrock5Pair10d {
        fn dim(&self) -> usize {
            10
        }
        fn log_density(&mut self, th: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for k in 0..5 {
                let x0 = th[2 * k];
                let x1 = th[2 * k + 1];
                let r = x1 - x0 * x0;
                lp += -0.5 * (x0 - 1.0).powi(2) - self.b * r * r;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    impl GradEvaluator for Rosenbrock5Pair10d {
        fn log_density_grad(
            &mut self,
            th: &[f64],
            g: &mut [f64],
        ) -> Result<EvalOutcome<f64>, OracleError> {
            let mut lp = 0.0;
            for k in 0..5 {
                let x0 = th[2 * k];
                let x1 = th[2 * k + 1];
                let r = x1 - x0 * x0;
                lp += -0.5 * (x0 - 1.0).powi(2) - self.b * r * r;
                g[2 * k] = -(x0 - 1.0) + 4.0 * self.b * x0 * r;
                g[2 * k + 1] = -2.0 * self.b * r;
            }
            Ok(EvalOutcome::Finite(lp))
        }
    }

    #[test]
    fn quadratic_shear_recovers_5pair_10d_rosenbrock() {
        let mut target = Rosenbrock5Pair10d { b: 50.0 };
        let desc = make_desc(10);
        let tf = build_frozen_transform(&mut target, &desc, 42, &Phase1Options::default())
            .expect("build_frozen_transform");
        assert!(
            tf.shear.is_active(),
            "expected shear active on 5-pair 10D Rosenbrock"
        );
        assert!(
            tf.shear.rho_after < 1e-3,
            "expected near-exact flattening (rho_after < 1e-3) on 5-pair 10D Rosenbrock, got {}",
            tf.shear.rho_after
        );
        assert!(
            !tf.pathfinder_starts.is_empty() && tf.pathfinder_starts.len() <= 4,
            "expected 1..=4 Pathfinder starts on 10D Rosenbrock, got {}",
            tf.pathfinder_starts.len()
        );
    }

    #[test]
    fn highd_and_mid_d_pathfinder_starts_and_identity_fallback_contract() {
        // 1. High-D (dim = 300): multi-path Pathfinder populates 1..=4 finite starts
        //    and keeps total Phase 1 evals <= 145.
        let dim = 300;
        let mut eval = CoupledHierarchicalGaussian::new(dim);
        let desc = make_desc(dim);
        let tf = build_frozen_transform(&mut eval, &desc, 2026_0520, &Phase1Options::default())
            .expect("high-D build_frozen_transform must succeed");
        assert!(
            tf.phase1_evals <= 145,
            "high-D multi-path Pathfinder Phase 1 evals should stay <= 145, got {}",
            tf.phase1_evals
        );
        assert!(
            !tf.pathfinder_starts.is_empty() && tf.pathfinder_starts.len() <= 4,
            "expected 1..=4 Pathfinder starts in high-D, got {}",
            tf.pathfinder_starts.len()
        );

        // 2. Do-no-harm identity geometry fallback (`drop_funnel = true` and `false`) + `physical_to_z`.
        let id_drop = tf.with_identity_geometry_for_mcmc(true);
        assert!(id_drop.funnel.is_identity());
        assert_eq!(id_drop.affine.op, AffineOperator::Identity);
        assert!(id_drop.shear.is_identity());
        assert_eq!(id_drop.charts.len(), 1);
        assert_eq!(id_drop.charts[0].scale.op, AffineOperator::Identity);
        assert_eq!(id_drop.pathfinder_starts, tf.pathfinder_starts);
        assert_eq!(id_drop.phase1_evals, tf.phase1_evals);
        assert_eq!(id_drop.phase1_nonfinite, tf.phase1_nonfinite);

        let th0 = &id_drop.pathfinder_starts[0];
        let z0 = id_drop
            .physical_to_z(th0)
            .expect("physical_to_z must succeed on finite start");
        assert_eq!(z0, *th0);
        let (th0_rt, ld0) = id_drop.forward(&z0);
        assert_eq!(th0_rt, *th0);
        assert!(ld0.abs() < 1e-12);
        assert!(id_drop.physical_to_z(&[f64::NAN; 300]).is_none());
        assert!(id_drop.physical_to_z(&[0.0; 10]).is_none());

        let id_keep = tf.with_identity_geometry_for_mcmc(false);
        assert_eq!(id_keep.funnel, tf.funnel);
        assert_eq!(id_keep.affine.op, AffineOperator::Identity);
        assert!(id_keep.shear.is_identity());

        // 3. Mid-D (128 < dim < 256): uses Diagonal whitening (no Lanczos DPLR) and collects Pathfinder starts.
        let mid_dim = 160;
        let mean = vec![0.75; mid_dim];
        let prec: Vec<f64> = (0..mid_dim)
            .map(|j| if j % 2 == 0 { 0.5 } else { 2.0 })
            .collect();
        let mut mid_eval = WellConditionedDiagGaussian { mean, prec };
        let mid_desc = make_desc(mid_dim);
        let mid_opts = Phase1Options {
            enable_funnel_transform: false,
            ..Phase1Options::default()
        };
        let mid_tf = build_frozen_transform(&mut mid_eval, &mid_desc, 2026_0521, &mid_opts)
            .expect("mid-D build_frozen_transform must succeed");
        assert!(
            matches!(mid_tf.affine.op, AffineOperator::Diagonal { .. }),
            "expected Diagonal whitening for 128 < dim < 256, got {:?}",
            mid_tf.affine.op
        );
        assert_ne!(
            mid_tf.pathfinder_starts.len(),
            0,
            "expected non-empty mid-D Pathfinder starts"
        );
    }

    fn sample_10d_neal_funnel_draws(n_draws: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let dim = 10;
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 7, 0);
        let mut pos_hist = Vec::with_capacity(n_draws);
        let mut grad_hist = Vec::with_capacity(n_draws);
        for _ in 0..n_draws {
            let v = 3.0 * rng.normal_f64();
            let sd_child = (0.5 * v).exp();
            let inv_var = (-v).exp();
            let mut q = vec![0.0_f64; dim];
            let mut g = vec![0.0_f64; dim];
            q[0] = v;
            let mut sum_sq = 0.0;
            for i in 1..dim {
                let x = sd_child * rng.normal_f64();
                q[i] = x;
                sum_sq += x * x;
                g[i] = -inv_var * x;
            }
            #[allow(clippy::cast_precision_loss)]
            let n_ch = (dim - 1) as f64;
            g[0] = -v / 9.0 - 0.5 * n_ch + 0.5 * inv_var * sum_sq;
            pos_hist.push(q);
            grad_hist.push(g);
        }
        (pos_hist, grad_hist)
    }

    #[test]
    fn fit_funnel_from_warmup_draws_recovers_10d_neal_funnel_and_permuted() {
        let dim = 10;
        let (pos_hist, grad_hist) = sample_10d_neal_funnel_draws(300, 2026_0530);

        // 1. Canonical ordering (parent at index 0).
        let funnel = fit_funnel_from_warmup_draws(&pos_hist, &grad_hist, dim);
        assert_eq!(
            funnel.children.len(),
            dim - 1,
            "expected all 9 children recovered, got {}",
            funnel.children.len()
        );
        for ch in &funnel.children {
            assert_eq!(ch.parent_idx, 0, "expected parent_idx == 0");
            assert!(
                (0.35..=0.45 + 1e-12).contains(&ch.alpha),
                "expected accurate funnel slope near 0.45 cap, got {}",
                ch.alpha
            );
            assert!(ch.log_b.is_none());
        }

        // 2. Permuted coordinates (move parent v from index 0 to index 7).
        let perm = [3_usize, 8, 1, 9, 4, 2, 6, 0, 5, 7];
        let pos_perm: Vec<Vec<f64>> = pos_hist
            .iter()
            .map(|q| perm.iter().map(|&old| q[old]).collect())
            .collect();
        let grad_perm: Vec<Vec<f64>> = grad_hist
            .iter()
            .map(|g| perm.iter().map(|&old| g[old]).collect())
            .collect();
        let funnel_perm = fit_funnel_from_warmup_draws(&pos_perm, &grad_perm, dim);
        assert_eq!(
            funnel_perm.children.len(),
            dim - 1,
            "expected all 9 children recovered under coordinate permutation, got {}",
            funnel_perm.children.len()
        );
        let pos_p = funnel_perm
            .order
            .iter()
            .position(|&idx| idx == 7)
            .expect("permuted parent 7 must be in order");
        for ch in &funnel_perm.children {
            assert_eq!(
                ch.parent_idx, 7,
                "expected permuted parent_idx == 7, got {}",
                ch.parent_idx
            );
            assert!(
                (0.35..=0.45 + 1e-12).contains(&ch.alpha),
                "expected permuted slope near 0.45 cap, got {}",
                ch.alpha
            );
            let pos_c = funnel_perm
                .order
                .iter()
                .position(|&idx| idx == ch.child_idx)
                .expect("child must be in order");
            assert!(
                pos_p < pos_c,
                "parent must precede child in topological order"
            );
        }
    }

    #[test]
    fn fit_funnel_from_warmup_draws_roundtrip_and_vjp_exact() {
        let dim = 10;
        let (pos_hist, grad_hist) = sample_10d_neal_funnel_draws(300, 2026_0532);
        let perm = [3_usize, 8, 1, 9, 4, 2, 6, 0, 5, 7];
        let pos_perm: Vec<Vec<f64>> = pos_hist
            .iter()
            .map(|q| perm.iter().map(|&old| q[old]).collect())
            .collect();
        let grad_perm: Vec<Vec<f64>> = grad_hist
            .iter()
            .map(|g| perm.iter().map(|&old| g[old]).collect())
            .collect();
        let funnel_perm = fit_funnel_from_warmup_draws(&pos_perm, &grad_perm, dim);
        assert_eq!(funnel_perm.children.len(), dim - 1);

        let u_test = [0.7_f64, -0.4, 1.1, -0.8, 0.3, 0.9, -1.2, 1.4, -0.5, 0.2];
        let (theta, log_det) = funnel_perm.forward(&u_test);
        let u_rt = funnel_perm.inverse(&theta);
        for j in 0..dim {
            assert!(
                (u_test[j] - u_rt[j]).abs() < 1e-12,
                "forward/inverse roundtrip mismatch at {j}: {} vs {}",
                u_test[j],
                u_rt[j]
            );
        }
        assert!(log_det.is_finite());

        // Check VJP with Jacobian against central finite differences of f(u) = g_theta . T(u) + log|det DT(u)|.
        let g_theta = [0.5_f64, -0.9, 0.3, 1.2, -0.4, 0.8, -0.6, 0.7, -1.1, 0.25];
        let g_u = funnel_perm.vjp_with_jacobian(&u_test, &theta, &g_theta);
        let eps = 1e-6;
        for j in 0..dim {
            let mut up = u_test;
            let mut um = u_test;
            up[j] += eps;
            um[j] -= eps;
            let (tp, ldp) = funnel_perm.forward(&up);
            let (tm, ldm) = funnel_perm.forward(&um);
            let fp = dot(&tp, &g_theta) + ldp;
            let fm = dot(&tm, &g_theta) + ldm;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (g_u[j] - fd).abs() < 1e-7,
                "VJP mismatch at {j}: analytic={} vs fd={fd}",
                g_u[j]
            );
        }
    }

    #[test]
    fn fit_funnel_from_warmup_draws_zero_fp_on_20d_correlated_gaussian() {
        let dim = 20;
        let n_draws = 300;
        let rho = 0.85_f64;
        let mut rng = Substream::new(2026_0531, PhaseDomain::Pilot, 8, 0);

        // AR(1) correlated 20D Gaussian: q_0 ~ N(0, 1), q_j = rho * q_{j-1} + sqrt(1 - rho^2) * z_j,
        // with heterogeneous coordinate scales and exact precision-matrix gradients.
        let scales: Vec<f64> = (0..dim)
            .map(|j| {
                #[allow(clippy::cast_precision_loss)]
                let t = (j as f64) / ((dim - 1) as f64);
                0.3 * 10.0_f64.powf(t)
            })
            .collect();
        let means: Vec<f64> = (0..dim)
            .map(|j| {
                #[allow(clippy::cast_precision_loss)]
                let x = (j as f64) - 5.0;
                0.5 * x
            })
            .collect();

        // Exact tridiagonal precision matrix for standardized AR(1) process.
        let inv_omr2 = 1.0 / (1.0 - rho * rho);
        let mut pos_hist = Vec::with_capacity(n_draws);
        let mut grad_hist = Vec::with_capacity(n_draws);
        let noise_sd = (1.0 - rho * rho).sqrt();

        for _ in 0..n_draws {
            let mut z = vec![0.0_f64; dim];
            z[0] = rng.normal_f64();
            for j in 1..dim {
                z[j] = rho * z[j - 1] + noise_sd * rng.normal_f64();
            }
            let q: Vec<f64> = (0..dim).map(|j| means[j] + scales[j] * z[j]).collect();
            let mut g = vec![0.0_f64; dim];
            for j in 0..dim {
                let mut pz = if j == 0 || j == dim - 1 {
                    inv_omr2 * z[j]
                } else {
                    (1.0 + rho * rho) * inv_omr2 * z[j]
                };
                if j > 0 {
                    pz -= rho * inv_omr2 * z[j - 1];
                }
                if j + 1 < dim {
                    pz -= rho * inv_omr2 * z[j + 1];
                }
                g[j] = -pz / scales[j];
            }
            pos_hist.push(q);
            grad_hist.push(g);
        }

        let funnel = fit_funnel_from_warmup_draws(&pos_hist, &grad_hist, dim);
        assert!(
            funnel.is_identity() && funnel.children.is_empty(),
            "expected zero false positives on 20D correlated Gaussian, got {} children: {:?}",
            funnel.children.len(),
            funnel.children
        );
    }

    // =========================================================================
    // Formal Verification Finding F-2: Exact DPLR Woodbury Inverse & Transpose
    // =========================================================================

    fn make_non_orthonormal_dplr_fixture() -> (Vec<f64>, Vec<f64>, f64, Vec<f64>, Vec<f64>) {
        let shift = vec![1.2, -0.7, 0.4, -1.5, 2.1, -0.3];
        let d_inv_sqrt = vec![0.45, 1.35, 0.8, 2.2, 0.6, 1.75];
        let bulk = 1.6_f64;
        // Include > bulk, < bulk, and == bulk (Delta_j = 0) eigenvalues.
        let ritz_vals = vec![0.25, 6.25, 1.6, 0.09];
        // Deliberately non-orthonormal V: non-unit column norms (0.7..1.4) and off-diagonal
        // Gram entries ~0.3+.
        let v_cols: [[f64; 6]; 4] = [
            [0.85, 0.35, -0.25, 0.40, 0.15, -0.20],
            [0.45, 0.70, 0.30, -0.15, 0.25, 0.10],
            [-0.20, 0.30, 0.90, 0.45, -0.35, 0.25],
            [0.35, -0.10, 0.25, 0.65, 0.55, 0.40],
        ];
        let g01 = dot(&v_cols[0], &v_cols[1]);
        let g00 = dot(&v_cols[0], &v_cols[0]);
        assert!(
            g01.abs() > 0.25 && (g00 - 1.0).abs() > 0.05,
            "test fixture V must be strongly non-orthonormal (g00={g00}, g01={g01})"
        );
        let mut ritz_vecs = Vec::with_capacity(24);
        for col in &v_cols {
            ritz_vecs.extend_from_slice(col);
        }
        (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs)
    }

    #[test]
    fn dplr_woodbury_exact_for_non_orthonormal_v() {
        let d = 6;
        let (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs) = make_non_orthonormal_dplr_fixture();
        let aff = AffineWhitening::try_from_dplr(shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs)
            .expect("non-singular non-orthonormal DPLR must succeed");
        assert_eq!(aff.validate(), Ok(()));

        let x = [0.73, -1.41, 0.29, 2.05, -0.88, 1.17];
        let y = [-0.52, 0.94, 1.63, -0.31, 0.47, -1.28];
        let g = [1.1, -0.6, 0.85, -1.9, 0.22, 0.64];

        // 1. forward(inverse(u)) == u and inverse(forward(w)) == w
        let x_rt = aff.inverse(&aff.forward(&x));
        let y_rt = aff.forward(&aff.inverse(&y));
        // 2. apply_linear(solve_linear(x)) == x and solve_linear(apply_linear(x)) == x
        let sx = aff.apply_linear(&x);
        let x_lin_rt = aff.solve_linear(&sx);
        let y_lin_rt = aff.apply_linear(&aff.solve_linear(&y));
        // 3. vjp(solve_linear_transpose(g)) == g and solve_linear_transpose(vjp(g)) == g
        let g_rt1 = aff.vjp(&aff.solve_linear_transpose(&g));
        let g_rt2 = aff.solve_linear_transpose(&aff.vjp(&g));
        for i in 0..d {
            assert!((x[i] - x_rt[i]).abs() < 1e-12);
            assert!((y[i] - y_rt[i]).abs() < 1e-12);
            assert!((x[i] - x_lin_rt[i]).abs() < 1e-12);
            assert!((y[i] - y_lin_rt[i]).abs() < 1e-12);
            assert!((g[i] - g_rt1[i]).abs() < 1e-12);
            assert!((g[i] - g_rt2[i]).abs() < 1e-12);
        }

        // 4. Adjoint identities: <S x, y> == <x, S^T y> and <S^{-1} x, y> == <x, S^{-T} y>
        assert!((dot(&sx, &y) - dot(&x, &aff.vjp(&y))).abs() < 1e-12);
        assert!(
            (dot(&aff.solve_linear(&x), &y) - dot(&x, &aff.solve_linear_transpose(&y))).abs()
                < 1e-12
        );

        // 5. Verify exact log|det S| against both explicit dense matrix determinant
        //    and central-difference numerical Jacobian of forward(x).
        let mut s_dense = Mat::<f64>::zeros(d, d);
        let mut j_num = Mat::<f64>::zeros(d, d);
        // Exact binary step 2^-18 eliminates step-size representation error on affine forward(x).
        let eps = 2.0_f64.powi(-18);
        for j in 0..d {
            let mut ej = vec![0.0; d];
            ej[j] = 1.0;
            let col = aff.apply_linear(&ej);
            let mut xp = x;
            let mut xm = x;
            xp[j] += eps;
            xm[j] -= eps;
            let fp = aff.forward(&xp);
            let fm = aff.forward(&xm);
            for i in 0..d {
                s_dense[(i, j)] = col[i];
                j_num[(i, j)] = (fp[i] - fm[i]) / (2.0 * eps);
            }
        }
        let dense_log_det = s_dense.determinant().abs().ln();
        let num_jac_log_det = j_num.determinant().abs().ln();
        assert!(
            (aff.log_det() - dense_log_det).abs() < 1e-12,
            "stored={} vs dense={dense_log_det}",
            aff.log_det()
        );
        assert!(
            (aff.log_det() - num_jac_log_det).abs() < 1e-9,
            "stored={} vs num_jac={num_jac_log_det}",
            aff.log_det()
        );
    }

    #[test]
    fn dplr_woodbury_legacy_json_and_defensive_mixture_grad() {
        let d = 6;
        let (shift, d_inv_sqrt, bulk, ritz_vals, ritz_vecs) = make_non_orthonormal_dplr_fixture();
        let aff = AffineWhitening::try_from_dplr(
            shift.clone(),
            d_inv_sqrt.clone(),
            bulk,
            ritz_vals.clone(),
            ritz_vecs.clone(),
        )
        .expect("valid DPLR");
        let x = [0.73, -1.41, 0.29, 2.05, -0.88, 1.17];
        let g = [1.1, -0.6, 0.85, -1.9, 0.22, 0.64];
        let u = aff.forward(&x);

        // Legacy JSON deserialization without `woodbury_k` still produces exact Woodbury inverse.
        let legacy_json = serde_json::json!({
            "dim": d,
            "shift": shift,
            "op": {
                "Dplr": {
                    "d_inv_sqrt": d_inv_sqrt,
                    "bulk": bulk,
                    "ritz_vals": ritz_vals,
                    "ritz_vecs": ritz_vecs,
                    "log_det": aff.log_det()
                }
            }
        });
        let legacy_aff: AffineWhitening =
            serde_json::from_value(legacy_json).expect("legacy DPLR JSON must deserialize");
        assert_eq!(legacy_aff.validate(), Ok(()));
        let legacy_inv = legacy_aff.inverse(&u);
        let legacy_st = legacy_aff.solve_linear_transpose(&g);
        let exact_st = aff.solve_linear_transpose(&g);
        for i in 0..d {
            assert!((x[i] - legacy_inv[i]).abs() < 1e-12);
            assert!((exact_st[i] - legacy_st[i]).abs() < 1e-12);
        }

        // End-to-end DefensiveMixture gradient check with a non-orthonormal DPLR chart.
        let mut chart_scale = aff;
        chart_scale.shift.fill(0.0);
        let tf = FrozenTransform {
            dim: d,
            funnel: FunnelTransform::identity(d),
            affine: AffineWhitening::identity(d),
            shear: QuadraticShear::identity(d),
            charts: vec![LocalChart {
                center: shift,
                scale: chart_scale,
                weight: 1.0,
                mode_lp: -1.0,
            }],
            pathfinder_starts: Vec::new(),
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };
        assert_eq!(tf.validate(), Ok(()));
        let q0 = crate::cascade::DefensiveMixture::new(&tf);
        let z_pt = [0.5, -0.8, 0.3, -1.1, 1.4, -0.2];
        let (_lp, grad) = q0.log_density_and_grad(&z_pt);
        let eps = 1e-6;
        for j in 0..d {
            let mut zp = z_pt;
            let mut zm = z_pt;
            zp[j] += eps;
            zm[j] -= eps;
            let fd = (q0.log_density(&zp) - q0.log_density(&zm)) / (2.0 * eps);
            assert!(
                (grad[j] - fd).abs() < 1e-6,
                "DefensiveMixture DPLR grad[{j}] mismatch: analytic={} vs fd={fd}",
                grad[j]
            );
        }
    }

    #[test]
    fn dplr_rejects_singular_mk_and_falls_back_to_diagonal() {
        // beta = 1.0, ritz_val = 4.0 => delta = 0.5 - 1.0 = -0.5.
        // With ||v||^2 = 2.0, M_1 = 1.0 + (-0.5) * 2.0 = 0.0 (exact singularity).
        let shift = vec![0.0, 0.0];
        let d_inv_sqrt = vec![1.5, 0.75];
        let ritz_vals = vec![4.0];
        let ritz_vecs = vec![1.0, 1.0]; // ||v||^2 = 2.0

        let err = AffineWhitening::try_from_dplr(
            shift.clone(),
            d_inv_sqrt.clone(),
            1.0,
            ritz_vals.clone(),
            ritz_vecs.clone(),
        );
        assert!(
            err.is_err(),
            "expected singular M_k to be rejected, got {err:?}"
        );

        let fallback =
            AffineWhitening::from_dplr_or_diagonal(shift, d_inv_sqrt, 1.0, ritz_vals, ritz_vecs);
        assert!(
            matches!(fallback.op, AffineOperator::Diagonal { .. }),
            "expected Diagonal fallback for singular M_k, got {:?}",
            fallback.op
        );
        assert_eq!(fallback.validate(), Ok(()));

        // Also test k == 0 DPLR edge case.
        let empty_k =
            AffineWhitening::try_from_dplr(vec![0.5, -0.5], vec![2.0, 0.5], 4.0, vec![], vec![])
                .expect("k == 0 DPLR must succeed");
        assert_eq!(empty_k.validate(), Ok(()));
        let u = empty_k.forward(&[1.0, -2.0]);
        let rt = empty_k.inverse(&u);
        assert!((rt[0] - 1.0).abs() < 1e-12 && (rt[1] + 2.0).abs() < 1e-12);
    }

    // =========================================================================
    // Formal Verification Finding F-1 & M2-F4: FunnelTransform & Topological Sort
    // =========================================================================

    fn make_valid_funnel_child(
        c: usize,
        p: usize,
        loc_parents: Vec<(usize, f64, f64)>,
    ) -> FunnelChild {
        FunnelChild {
            child_idx: c,
            parent_idx: p,
            alpha: 0.5,
            anchor_c: 0.0,
            log_a: 0.0,
            log_b: Some(-1.0),
            fit_r2: 0.98,
            loc_offset: 0.25,
            loc_parents,
        }
    }

    fn make_valid_plan() -> FrozenTransform {
        // Eight-schools-like 5D plan: R = {0, 1, 2}, C = {3, 4}, order = [2, 0, 1, 4, 3].
        let funnel = FunnelTransform::try_from_parts(
            5,
            vec![2, 0, 1, 4, 3],
            vec![
                make_valid_funnel_child(3, 0, vec![(1, 0.5, 0.0)]),
                make_valid_funnel_child(4, 0, vec![(1, -0.3, 0.1), (2, 0.2, -0.4)]),
            ],
        )
        .expect("valid funnel");
        let inv_s2 = 2.0_f64.sqrt().recip();
        let shear = QuadraticShear {
            dim: 5,
            free_indices: vec![1, 2],
            basis: vec![vec![inv_s2, inv_s2], vec![-inv_s2, inv_s2]],
            coeffs: vec![(1, 0, 0, 0.25)],
            rho_before: 0.5,
            rho_after: 0.1,
        };
        FrozenTransform {
            dim: 5,
            funnel,
            affine: AffineWhitening::identity(5),
            shear,
            charts: vec![
                LocalChart {
                    center: vec![0.0; 5],
                    scale: AffineWhitening::identity(5),
                    weight: 0.5,
                    mode_lp: -2.0,
                },
                LocalChart {
                    center: vec![1.0; 5],
                    scale: AffineWhitening::identity(5),
                    weight: 0.3,
                    mode_lp: -2.5,
                },
                LocalChart {
                    center: vec![-1.0; 5],
                    scale: AffineWhitening::identity(5),
                    weight: 0.2,
                    mode_lp: -3.0,
                },
            ],
            pathfinder_starts: vec![vec![0.1; 5]],
            mode_converged: true,
            phase1_evals: 42,
            phase1_nonfinite: 0,
        }
    }

    #[test]
    fn plan_validation_accepts_valid_and_empty_plans() {
        let plan = make_valid_plan();
        assert_eq!(plan.validate(), Ok(()));

        let empty_funnel =
            FunnelTransform::try_from_parts(0, vec![], vec![]).expect("empty funnel");
        assert_eq!(empty_funnel.validate(), Ok(()));
        let empty_plan = FrozenTransform {
            dim: 0,
            funnel: empty_funnel,
            affine: AffineWhitening::identity(0),
            shear: QuadraticShear::identity(0),
            charts: vec![LocalChart {
                center: vec![],
                scale: AffineWhitening::identity(0),
                weight: 1.0,
                mode_lp: 0.0,
            }],
            pathfinder_starts: vec![],
            mode_converged: true,
            phase1_evals: 0,
            phase1_nonfinite: 0,
        };
        assert_eq!(empty_plan.validate(), Ok(()));

        // Verify funnel_topological_order includes location-parent edges cleanly.
        let order = funnel_topological_order(5, &[(0, 3), (1, 3), (0, 4), (2, 4), (1, 4)]);
        let tf = FunnelTransform::from_parts(
            5,
            order,
            vec![
                make_valid_funnel_child(3, 0, vec![(1, 0.5, 0.0)]),
                make_valid_funnel_child(4, 0, vec![(1, -0.3, 0.1), (2, 0.2, -0.4)]),
            ],
        );
        assert_eq!(tf.validate(), Ok(()));
    }

    #[test]
    fn funnel_validation_rejects_all_pudding_mutants() {
        // Mutant 1: order length mismatch
        let mut f = make_valid_plan().funnel;
        f.order = vec![2, 0, 1, 4];
        assert!(f.validate().is_err());
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4], f.children.clone()).is_err());

        // Mutant 2: order index out of range
        let mut f = make_valid_plan().funnel;
        f.order = vec![2, 0, 1, 4, 5];
        assert!(f.validate().is_err());

        // Mutant 3: duplicate index in order
        let mut f = make_valid_plan().funnel;
        f.order = vec![2, 0, 1, 4, 4];
        assert!(f.validate().is_err());

        // Mutant 4: duplicate child_idx
        let mut children = make_valid_plan().funnel.children;
        children.push(make_valid_funnel_child(3, 1, vec![]));
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children.clone()).is_err());
        let mut dup_f = make_valid_plan().funnel;
        dup_f.children = children;
        assert!(dup_f.validate().is_err());

        // Mutant 5: out-of-range child_idx / parent_idx / loc_idx
        let mut children = make_valid_plan().funnel.children;
        children[0].parent_idx = 7;
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        let mut children = make_valid_plan().funnel.children;
        children[0].child_idx = 9;
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        let mut children = make_valid_plan().funnel.children;
        children[0].loc_parents = vec![(5, 0.1, 0.0)];
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        // Mutant 6: self-loop and 2-cycle / parent not before child in order
        let mut children = make_valid_plan().funnel.children;
        children[0].parent_idx = 3;
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        let cycle_children = vec![
            make_valid_funnel_child(3, 4, vec![]),
            make_valid_funnel_child(4, 3, vec![]),
        ];
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], cycle_children).is_err());

        // Mutant 7: location parent is a scale child (M2-F4), or equals scale parent, or non-finite weight
        let mut children = make_valid_plan().funnel.children;
        children[0].loc_parents = vec![(4, 0.2, 0.0)];
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        let mut children = make_valid_plan().funnel.children;
        children[0].loc_parents = vec![(0, 0.2, 0.0)];
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        let mut children = make_valid_plan().funnel.children;
        children[0].loc_parents = vec![(1, f64::NAN, 0.0)];
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err());

        // Mutant 8: R after C in order
        let children = make_valid_plan().funnel.children;
        assert!(FunnelTransform::try_from_parts(5, vec![2, 0, 4, 1, 3], children).is_err());

        // Numerical parameter mutants (non-finite alpha, anchor_c, log_a, log_b, loc_offset)
        for mutate in [
            |c: &mut FunnelChild| c.alpha = f64::NAN,
            |c: &mut FunnelChild| c.anchor_c = f64::INFINITY,
            |c: &mut FunnelChild| c.log_a = f64::NEG_INFINITY,
            |c: &mut FunnelChild| c.log_b = Some(f64::NAN),
            |c: &mut FunnelChild| c.loc_offset = f64::INFINITY,
            |c: &mut FunnelChild| c.fit_r2 = f64::NAN,
        ] {
            let mut children = make_valid_plan().funnel.children;
            mutate(&mut children[0]);
            assert!(
                FunnelTransform::try_from_parts(5, vec![2, 0, 1, 4, 3], children).is_err(),
                "expected non-finite FunnelChild parameter to be rejected"
            );
        }
    }

    #[test]
    #[should_panic(expected = "FunnelTransform::from_parts invariant violation")]
    fn funnel_from_parts_enforces_validation_on_construction() {
        let mut children = make_valid_plan().funnel.children;
        // Attach scale child 4 as a location parent of scale child 3 (violates M2-F4 / F-1).
        children[0].loc_parents = vec![(4, 0.2, 0.0)];
        let _ = FunnelTransform::from_parts(5, vec![2, 0, 1, 4, 3], children);
    }

    #[test]
    fn frozen_transform_validation_rejects_bad_affine_shear_and_charts() {
        // Empty charts
        let mut p = make_valid_plan();
        p.charts.clear();
        assert!(p.validate().is_err());

        // Non-positive and NaN chart weight
        let mut p = make_valid_plan();
        p.charts[1].weight = 0.0;
        p.charts[0].weight = 0.8;
        assert!(p.validate().is_err());

        let mut p = make_valid_plan();
        p.charts[1].weight = f64::NAN;
        assert!(p.validate().is_err());

        // Weights not summing to 1
        let mut p = make_valid_plan();
        p.charts[2].weight = 0.1;
        assert!(p.validate().is_err());

        // Bad chart center dimension
        let mut p = make_valid_plan();
        p.charts[0].center.pop();
        assert!(p.validate().is_err());

        // Bad shear: p >= c (violates strict lower-triangularity)
        let mut p = make_valid_plan();
        p.shear.coeffs = vec![(1, 1, 1, 0.2)];
        assert!(p.validate().is_err());

        // Bad shear: p > q
        let mut p = make_valid_plan();
        p.shear.coeffs = vec![(1, 1, 0, 0.2)];
        assert!(p.validate().is_err());

        // Bad shear: out-of-bounds free_indices
        let mut p = make_valid_plan();
        p.shear.free_indices = vec![1, 5];
        assert!(p.validate().is_err());

        // Bad shear: non-orthonormal basis
        let mut p = make_valid_plan();
        p.shear.basis = vec![vec![1.0, 0.0], vec![0.5, 0.5]];
        assert!(p.validate().is_err());

        // Bad affine: non-positive diagonal scale
        let mut p = make_valid_plan();
        p.affine = AffineWhitening {
            dim: 5,
            shift: vec![0.0; 5],
            op: AffineOperator::Diagonal {
                scale: vec![1.0, 0.0, 1.0, 1.0, 1.0],
                log_det: 0.0,
            },
        };
        assert!(p.validate().is_err());

        // Bad affine: stale DPLR log_det
        let mut p = make_valid_plan();
        let mut dplr = AffineWhitening::try_from_dplr(
            vec![0.0; 5],
            vec![1.0; 5],
            1.0,
            vec![2.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0],
        )
        .expect("valid dplr");
        if let AffineOperator::Dplr { log_det, .. } = &mut dplr.op {
            *log_det += 1.0;
        }
        p.affine = dplr;
        assert!(p.validate().is_err());
    }

    // =========================================================================
    // Formal Verification Finding F-6: stage_chain_id Range Guard & Injectivity
    // =========================================================================

    #[test]
    fn stage_chain_id_const_valid_for_all_14_stages() {
        const STAGES: [u32; 14] = [
            STAGE_SCOUT,
            STAGE_FUNNEL,
            STAGE_CHART,
            STAGE_WHITEN,
            STAGE_QTM,
            STAGE_GATE_PILOT,
            STAGE_TIER0_PROD,
            STAGE_TIER1_PILOT,
            STAGE_TIER1_PROD,
            STAGE_SMC_PILOT,
            STAGE_SMC_PROD,
            STAGE_NUTS,
            STAGE_BRIDGE,
            STAGE_BASIN,
        ];
        const MAX_LOCAL: u32 = (1 << 20) - 1;
        const FIRST_ID: u32 = stage_chain_id(STAGE_SCOUT, 0);
        const LAST_ID: u32 = stage_chain_id(STAGE_BASIN, MAX_LOCAL);
        assert_eq!(FIRST_ID, 1 << 20);
        assert_eq!(LAST_ID, (14 << 20) | MAX_LOCAL);

        let mut seen = std::collections::HashSet::new();
        for &stage in &STAGES {
            assert!((1..=14).contains(&stage));
            for local in [0, 1, 0x000F_0000, MAX_LOCAL] {
                let id = stage_chain_id(stage, local);
                assert_eq!(id >> 20, stage);
                assert_eq!(id & 0x000F_FFFF, local);
                assert!(seen.insert(id), "duplicate stage_chain_id {id}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "stage_tag must be < 2^12")]
    fn stage_chain_id_rejects_stage_tag_overflow() {
        let _ = stage_chain_id(1 << 12, 0);
    }

    #[test]
    #[should_panic(expected = "local_id must be < 2^20")]
    fn stage_chain_id_rejects_local_id_overflow() {
        let _ = stage_chain_id(STAGE_FUNNEL, 1 << 20);
    }
}
