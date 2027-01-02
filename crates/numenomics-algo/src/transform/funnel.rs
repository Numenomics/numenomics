//! Black-box funnel non-centering bijector (`T_nc`) and pulled-back `u`-space evaluation.
//!
//! Owns [`FunnelChild`], [`FunnelTransform`], warmup-draw funnel fitting
//! ([`fit_funnel_from_warmup_draws`]), and the zero-allocation [`FunnelScratch`]
//! pulled-back evaluation helpers shared by Phase 1 charting, whitening, and shear fitting.

use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::simd::dot;
use numenomics_core::special::{log_add_exp, sigmoid};
use serde::{Deserialize, Serialize};

use super::CountingEval;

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
            let cov_pos = dot(qj, ypi);
            let r2_pos = (cov_pos * cov_pos) / (ss_qj * ss_yp[i]);
            if !r2_pos.is_finite() || r2_pos < R2_MIN {
                continue;
            }

            let ygi = &yg_c[i * n..(i + 1) * n];
            let cov_grad = dot(qj, ygi);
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

/// Reusable scratch buffers for allocation-free `eval_pulled_back_u_with_scratch`
/// and `eval_pulled_back_u_lp_with_scratch`.
pub(super) struct FunnelScratch {
    theta: Vec<f64>,
    g_theta: Vec<f64>,
    adj: Vec<f64>,
    sig_cache: Vec<(f64, f64)>,
}

impl FunnelScratch {
    pub(super) fn new(funnel: &FunnelTransform) -> Self {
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
pub(super) fn eval_pulled_back_u_with_scratch<E: GradEvaluator>(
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
pub(super) fn eval_pulled_back_u_lp_with_scratch<E: GradEvaluator>(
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
pub(super) fn eval_pulled_back_u_lp<E: GradEvaluator>(
    eval: &mut CountingEval<'_, E>,
    funnel: &FunnelTransform,
    u: &[f64],
) -> Result<EvalOutcome<f64>, OracleError> {
    let mut scratch = FunnelScratch::new(funnel);
    eval_pulled_back_u_lp_with_scratch(eval, funnel, u, &mut scratch)
}
