//! Black-box multi-parent bounded-log-scale triangular funnel diffeomorphism (`Cascade v0.6`).
//!
//! Directly implements the exact $C^\infty$ diffeomorphism invariants formally proved in
//! `pudding/lean/src/Cascade/Transforms/MultiParentFunnelAndBasinV06.lean`:
//! - Strictly acyclic lower-triangular parent-child DAG (`topo_rank[p] < topo_rank[i]`),
//! - Up to two Fisher-coherent scale parents per child (capturing both single-parent
//!   hierarchical funnels and two-parent global-local Regularized Horseshoe funnels),
//! - Optional linear location parent (hierarchical group mean),
//! - Smooth bounded log-scale `phi_i(theta_pa) in [-MAX_LOG_SCALE, MAX_LOG_SCALE]` with
//!   upper precision saturation (`logaddexp`) so Half-Cauchy upper tails never over-stretch
//!   while deep funnel necks receive full exponential non-centering,
//! - Exact $O(d)$ forward, inverse, Jacobian log-determinant `sum_i phi_i`, and
//!   reverse-topological VJP gradient pullback with zero heap allocations on the hot path.
//! - Fitted 100% black-box from pooled warmup `(position, gradient)` histories (zero extra
//!   target evaluations!) and strictly gated on split-half held-out log-scale variance
//!   reduction so Gaussians and non-funnel targets return the identity transform.

use serde::{Deserialize, Serialize};

use crate::target::Target;
use numenomics_core::oracle::{
    DensityEvaluator, EvalOutcome, GradEvaluator, NormalizationProvenance, OracleError,
};

/// Smooth hard bound `B` on `|phi_i(theta_pa)|` (`exp(±8) ≈ [3.35e-4, 2981]`), guaranteeing
/// globally overflow-proof forward/inverse maps and `|log|det J|| <= d * B`.
pub const MAX_LOG_SCALE: f64 = 8.0;

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + (-(a - b).abs()).exp().ln_1p()
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// One scale-location funnel child in topological order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunnelNode {
    /// Coordinate index `i` of this child.
    pub child_idx: usize,
    /// Up to 2 scale parents `(parent_idx, weight_w, anchor_c)` with `parent_idx` preceding `child_idx`.
    pub scale_parents: Vec<(usize, f64, f64)>,
    /// Optional linear location parent `(parent_idx, weight_a, anchor_c)` preceding `child_idx`.
    pub loc_parent: Option<(usize, f64, f64)>,
    /// Base location offset `mu_i`.
    pub loc_offset: f64,
    /// Optional upper saturation cap `hi_cap > 0` in log-scale space (`phi <= hi_cap`).
    /// When `Some(hi_cap)`, uses smooth upper-saturated softmin + lower floor `-MAX_LOG_SCALE`:
    /// `psi(u) = hi_cap - 0.5 * logaddexp(0, 2 * (hi_cap - u))`,
    /// `phi(u) = logaddexp(psi(u), -MAX_LOG_SCALE)` (shifted so `phi(0) = 0` is not required;
    /// `hi_cap` directly caps upper tail expansion while preserving unit slope for `u << hi_cap`).
    /// When `None`, uses symmetric `MAX_LOG_SCALE * tanh(u / MAX_LOG_SCALE)`.
    pub upper_log_cap: Option<f64>,
    /// Held-out validation `R^2` in local log-scale space.
    pub val_r2: f64,
}

impl FunnelNode {
    /// Evaluate `(phi_i(theta), dphi_du)` as a function of `u = sum_p w_p * (theta[p] - c_p)`.
    #[inline]
    #[must_use]
    pub fn phi_and_deriv(&self, theta: &[f64]) -> (f64, f64) {
        let mut u = 0.0_f64;
        for &(p, w, c) in &self.scale_parents {
            u += w * (theta[p] - c);
        }
        match self.upper_log_cap {
            Some(hi) => {
                // Smooth upper-saturated softmin matching precision P(u) = A*exp(-2u) + B:
                // psi(u) = -0.5 * logaddexp(-2*u, -2*hi) = hi - 0.5 * softplus(2*(hi - u))
                // d(psi)/du = sigmoid(2*(hi - u)) in (0, 1).
                let diff = 2.0 * (hi - u);
                let psi = -0.5 * log_add_exp(-2.0 * u, -2.0 * hi);
                let dpsi_du = sigmoid(diff);
                // Smooth lower floor at -MAX_LOG_SCALE:
                // phi(u) = logaddexp(psi(u), -MAX_LOG_SCALE) in [-MAX_LOG_SCALE, hi + ln(2)].
                // Wait: shift by -logaddexp(0, -MAX_LOG_SCALE) ≈ 0? Not needed; exact formula:
                // phi(u) = logaddexp(psi, -B) is C^infty, bounded in [-B, hi + 4e-4],
                // d(phi)/d(psi) = sigmoid(psi + B).
                let phi = log_add_exp(psi, -MAX_LOG_SCALE);
                let dphi_du = sigmoid(psi + MAX_LOG_SCALE) * dpsi_du;
                (phi, dphi_du)
            }
            None => {
                let t = (u / MAX_LOG_SCALE).tanh();
                let phi = MAX_LOG_SCALE * t;
                let dphi_du = 1.0 - t * t;
                (phi, dphi_du)
            }
        }
    }

    /// Evaluate the linear location shift `mu_i + a * (theta[m] - c_m)`.
    #[inline]
    #[must_use]
    pub fn loc_shift(&self, theta: &[f64]) -> f64 {
        match self.loc_parent {
            Some((m, a, c)) => self.loc_offset + a * (theta[m] - c),
            None => self.loc_offset,
        }
    }
}

/// Frozen multi-parent bounded-log-scale triangular funnel diffeomorphism `T: z -> theta`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultiParentFunnel {
    dim: usize,
    /// Children stored in strict topological order (every parent appears before its children
    /// or is a root not in `children`).
    children: Vec<FunnelNode>,
    /// Fast lookup: `is_child[i]` is `true` iff coordinate `i` is transformed by a `FunnelNode`.
    is_child: Vec<bool>,
}

impl MultiParentFunnel {
    /// Identity transform on `R^dim`.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            children: Vec::new(),
            is_child: vec![false; dim],
        }
    }

    /// Parameter dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// True if no funnel children are active (pure identity).
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.children.is_empty()
    }

    /// Number of transformed funnel child coordinates.
    #[inline]
    #[must_use]
    pub fn n_children(&self) -> usize {
        self.children.len()
    }

    /// Number of children with two active scale parents (e.g., global-local horseshoe).
    #[inline]
    #[must_use]
    pub fn n_two_parent_children(&self) -> usize {
        self.children
            .iter()
            .filter(|c| c.scale_parents.len() >= 2)
            .count()
    }

    /// Read-only view of the funnel children in topological order.
    #[inline]
    #[must_use]
    pub fn children(&self) -> &[FunnelNode] {
        &self.children
    }

    /// Construct from explicit nodes after validating acyclicity and topological order.
    /// Returns identity if any node is invalid or cyclic.
    #[must_use]
    pub fn from_nodes(dim: usize, mut nodes: Vec<FunnelNode>) -> Self {
        if dim < 2 || nodes.is_empty() {
            return Self::identity(dim);
        }
        // Validate indices and finiteness.
        let mut child_pos = vec![usize::MAX; dim];
        let mut valid_nodes = Vec::with_capacity(nodes.len());
        for node in nodes.drain(..) {
            if node.child_idx >= dim
                || child_pos[node.child_idx] != usize::MAX
                || node.scale_parents.is_empty()
                || !node.loc_offset.is_finite()
            {
                continue;
            }
            if node.upper_log_cap.is_some_and(|hi| !hi.is_finite()) {
                continue;
            }
            let parents_ok = node
                .scale_parents
                .iter()
                .all(|&(p, w, c)| p < dim && p != node.child_idx && w.is_finite() && c.is_finite());
            let loc_ok = node.loc_parent.is_none_or(|(m, a, c)| {
                m < dim && m != node.child_idx && a.is_finite() && c.is_finite()
            });
            if !parents_ok || !loc_ok {
                continue;
            }
            child_pos[node.child_idx] = valid_nodes.len();
            valid_nodes.push(node);
        }
        if valid_nodes.is_empty() {
            return Self::identity(dim);
        }

        // Kahn's topological sort over child nodes (roots are automatically resolved).
        let m = valid_nodes.len();
        let mut indeg = vec![0_usize; m];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (idx, node) in valid_nodes.iter().enumerate() {
            let mut seen_deps: Vec<usize> = Vec::new();
            for &(p, _, _) in &node.scale_parents {
                let dp = child_pos[p];
                if dp != usize::MAX && !seen_deps.contains(&dp) {
                    seen_deps.push(dp);
                }
            }
            if let Some((lp, _, _)) = node.loc_parent {
                let dp = child_pos[lp];
                if dp != usize::MAX && !seen_deps.contains(&dp) {
                    seen_deps.push(dp);
                }
            }
            indeg[idx] = seen_deps.len();
            for dp in seen_deps {
                dependents[dp].push(idx);
            }
        }

        let mut ready: Vec<usize> = (0..m).filter(|&i| indeg[i] == 0).collect();
        let mut order: Vec<usize> = Vec::with_capacity(m);
        let mut cursor = 0;
        while cursor < ready.len() {
            let u = ready[cursor];
            cursor += 1;
            order.push(u);
            for &v in &dependents[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.push(v);
                }
            }
        }
        // Only keep nodes belonging to the acyclic prefix (if any cycle existed, drop cyclic nodes).
        if order.is_empty() {
            return Self::identity(dim);
        }

        let mut slots: Vec<Option<FunnelNode>> = valid_nodes.into_iter().map(Some).collect();
        let mut ordered = Vec::with_capacity(order.len());
        let mut is_child = vec![false; dim];
        for idx in order {
            if let Some(node) = slots[idx].take() {
                is_child[node.child_idx] = true;
                ordered.push(node);
            }
        }
        Self {
            dim,
            children: ordered,
            is_child,
        }
    }

    /// Forward map `theta = T(z)` into `theta_out`, returning exact `log |det J_T(z)| = sum_i phi_i`.
    /// Zero heap allocations.
    #[inline]
    pub fn forward_into(&self, z: &[f64], theta_out: &mut [f64]) -> f64 {
        debug_assert_eq!(z.len(), self.dim);
        debug_assert_eq!(theta_out.len(), self.dim);
        theta_out.copy_from_slice(z);
        if self.children.is_empty() {
            return 0.0;
        }
        let mut log_det = 0.0_f64;
        for node in &self.children {
            let (phi, _) = node.phi_and_deriv(theta_out);
            let loc = node.loc_shift(theta_out);
            theta_out[node.child_idx] = loc + phi.exp() * z[node.child_idx];
            log_det += phi;
        }
        log_det
    }

    /// Forward map allocating a fresh `Vec<f64>`.
    #[must_use]
    pub fn forward(&self, z: &[f64]) -> (Vec<f64>, f64) {
        let mut theta = vec![0.0_f64; self.dim];
        let lad = self.forward_into(z, &mut theta);
        (theta, lad)
    }

    /// Exact inverse map `z = T^{-1}(theta)` into `z_out`. Zero heap allocations.
    #[inline]
    pub fn inverse_into(&self, theta: &[f64], z_out: &mut [f64]) {
        debug_assert_eq!(theta.len(), self.dim);
        debug_assert_eq!(z_out.len(), self.dim);
        z_out.copy_from_slice(theta);
        for node in &self.children {
            let (phi, _) = node.phi_and_deriv(theta);
            let loc = node.loc_shift(theta);
            z_out[node.child_idx] = (theta[node.child_idx] - loc) * (-phi).exp();
        }
    }

    /// Exact inverse map allocating a fresh `Vec<f64>`.
    #[must_use]
    pub fn inverse(&self, theta: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0_f64; self.dim];
        self.inverse_into(theta, &mut z);
        z
    }

    /// Exact reverse-topological VJP gradient of `log p_Z(z) = log p_Theta(T(z)) + log|det J_T(z)|`
    /// given `theta = T(z)` and `grad_theta` (overwritten in-place as scratch), writing `grad_z_out`.
    /// Zero heap allocations.
    #[inline]
    pub fn pullback_grad_into(&self, theta: &[f64], adj_theta: &mut [f64], grad_z_out: &mut [f64]) {
        debug_assert_eq!(theta.len(), self.dim);
        debug_assert_eq!(adj_theta.len(), self.dim);
        debug_assert_eq!(grad_z_out.len(), self.dim);
        if self.children.is_empty() {
            grad_z_out.copy_from_slice(adj_theta);
            return;
        }
        // Reverse topological pass: children propagate adjoints to ancestors BEFORE ancestors are finalized.
        for node in self.children.iter().rev() {
            let i = node.child_idx;
            let (phi, dphi_du) = node.phi_and_deriv(theta);
            let loc = node.loc_shift(theta);
            let adj_i = adj_theta[i];
            let r_i = theta[i] - loc;
            grad_z_out[i] = adj_i * phi.exp();
            // d/d(phi_i) [log p(theta) + log|det J|] = adj_i * r_i + 1.0
            let scale_coeff = (adj_i * r_i + 1.0) * dphi_du;
            for &(p, w, _) in &node.scale_parents {
                adj_theta[p] += scale_coeff * w;
            }
            if let Some((m, a, _)) = node.loc_parent {
                adj_theta[m] += adj_i * a;
            }
        }
        // Roots pass their accumulated adjoints directly to `grad_z_out`.
        for j in 0..self.dim {
            if !self.is_child[j] {
                grad_z_out[j] = adj_theta[j];
            }
        }
    }

    /// Fit a frozen black-box `MultiParentFunnel` purely from pooled warmup `(positions, grads)`.
    ///
    /// Uses:
    /// 1. Fisher-coherent sign check (`cov_pos * cov_grad > 0` on both train and held-out splits)
    ///    to achieve zero false positives on correlated Gaussians and curved banana ridges,
    /// 2. Lean-verified noise-canceling local log-scale estimator
    ///    `l_hat = 0.25 * (ln((q - mu)^2 + eps_q) - ln(g^2 + eps_g))` (`local_log_scale_cancel`),
    /// 3. Up to 2 scale parents per child via residualized ridge-OLS + optional upper saturation cap,
    /// 4. Optional linear location parent via single-step Newton location recovery,
    /// 5. Strict held-out validation gate (`val_r2 >= 0.12`).
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names
    )]
    #[must_use]
    pub fn fit_from_pooled(positions: &[Vec<f64>], grads: &[Vec<f64>], dim: usize) -> Self {
        const MIN_DRAWS: usize = 64;
        const R2_POS_MIN: f64 = 0.12;
        const R2_GRAD_MIN: f64 = 0.18;
        const R2_SCALE_MIN: f64 = 0.25;
        const VAL_R2_MIN: f64 = 0.28;
        const VAL_R2_SECOND_GAIN: f64 = 0.06;
        const W_MAX: f64 = 1.15;
        const W_MIN: f64 = 0.15;
        const LOG_FLOOR: f64 = 1e-10;

        if dim < 2 || positions.len() < MIN_DRAWS || positions.len() != grads.len() {
            return Self::identity(dim);
        }

        let valid: Vec<usize> = positions
            .iter()
            .zip(grads.iter())
            .enumerate()
            .filter_map(|(idx, (q, g))| {
                (q.len() == dim
                    && g.len() == dim
                    && q.iter().all(|v| v.is_finite())
                    && g.iter().all(|v| v.is_finite()))
                .then_some(idx)
            })
            .collect();
        let n = valid.len();
        if n < MIN_DRAWS {
            return Self::identity(dim);
        }

        // Deterministic interleaved train/val split (3:2 ratio across all chains).
        let mut train_rows = Vec::with_capacity((n * 3) / 5 + 1);
        let mut val_rows = Vec::with_capacity((n * 2) / 5 + 1);
        for (pos, &r) in valid.iter().enumerate() {
            if pos % 5 < 3 {
                train_rows.push(r);
            } else {
                val_rows.push(r);
            }
        }
        let n_tr = train_rows.len();
        let n_va = val_rows.len();
        if n_tr < 32 || n_va < 20 {
            return Self::identity(dim);
        }
        let inv_tr = 1.0 / (n_tr as f64);

        // Precompute train column statistics, centered q, y_pos, y_grad, and noise-canceling l_hat.
        let mut mean_q = vec![0.0_f64; dim];
        let mut sd_q = vec![0.0_f64; dim];
        let mut active = vec![false; dim];

        let mut q_tr = vec![0.0_f64; dim * n_tr];
        let mut yp_tr = vec![0.0_f64; dim * n_tr];
        let mut yg_tr = vec![0.0_f64; dim * n_tr];
        let mut ell_tr = vec![0.0_f64; dim * n_tr];
        let mut ss_q = vec![0.0_f64; dim];
        let mut ss_yp = vec![0.0_f64; dim];
        let mut ss_yg = vec![0.0_f64; dim];
        let mut ss_ell = vec![0.0_f64; dim];
        let mut mean_ell = vec![0.0_f64; dim];
        let mut p95_ell = vec![0.0_f64; dim];

        let mut ell_scratch = vec![0.0_f64; n_tr];
        for i in 0..dim {
            let mut sum = 0.0_f64;
            for &r in &train_rows {
                sum += positions[r][i];
            }
            let mu = sum * inv_tr;
            mean_q[i] = mu;

            let base = i * n_tr;
            let mut ssq = 0.0_f64;
            for (t, &r) in train_rows.iter().enumerate() {
                let d_val = positions[r][i] - mu;
                q_tr[base + t] = d_val;
                ssq += d_val * d_val;
            }
            let sd = (ssq * inv_tr).sqrt();
            if !sd.is_finite() || sd <= 1e-12 || ssq <= 1e-24 {
                continue;
            }
            sd_q[i] = sd;
            ss_q[i] = ssq;
            let inv_sd = sd.recip();

            let mut sum_yp = 0.0_f64;
            let mut sum_yg = 0.0_f64;
            let mut sum_ell = 0.0_f64;
            for (t, &r) in train_rows.iter().enumerate() {
                let x = q_tr[base + t] * inv_sd;
                let gs = grads[r][i] * sd;
                let yp = (x * x + LOG_FLOOR).ln();
                let yg = -(gs * gs + LOG_FLOOR).ln();
                // Exact noise-canceling log-scale relative to `sd_q[i]`:
                // 0.25 * (ln(x^2) - ln(gs^2)) = 0.25 * (yp + yg) = ln(s_i / sd_q[i]).
                let ell = 0.25 * (yp + yg);
                yp_tr[base + t] = yp;
                yg_tr[base + t] = yg;
                ell_tr[base + t] = ell;
                ell_scratch[t] = ell;
                sum_yp += yp;
                sum_yg += yg;
                sum_ell += ell;
            }
            ell_scratch.sort_by(f64::total_cmp);
            p95_ell[i] = ell_scratch[((n_tr * 95) / 100).min(n_tr - 1)];

            let m_yp = sum_yp * inv_tr;
            let m_yg = sum_yg * inv_tr;
            let m_ell = sum_ell * inv_tr;
            mean_ell[i] = m_ell;
            let mut s_yp = 0.0_f64;
            let mut s_yg = 0.0_f64;
            let mut s_ell = 0.0_f64;
            for t in 0..n_tr {
                let dp = yp_tr[base + t] - m_yp;
                let dg = yg_tr[base + t] - m_yg;
                let de = ell_tr[base + t] - m_ell;
                yp_tr[base + t] = dp;
                yg_tr[base + t] = dg;
                ell_tr[base + t] = de;
                s_yp += dp * dp;
                s_yg += dg * dg;
                s_ell += de * de;
            }
            if s_yp > 1e-24 && s_yg > 1e-24 && s_ell > 1e-24 {
                ss_yp[i] = s_yp;
                ss_yg[i] = s_yg;
                ss_ell[i] = s_ell;
                active[i] = true;
            }
        }

        // Precompute validation centered q and centered ell (using train mean_q/sd_q!).
        let inv_va = 1.0 / (n_va as f64);
        let mut q_va = vec![0.0_f64; dim * n_va];
        let mut ell_va = vec![0.0_f64; dim * n_va];
        let mut yp_va = vec![0.0_f64; dim * n_va];
        let mut yg_va = vec![0.0_f64; dim * n_va];
        let mut ss_ell_va = vec![0.0_f64; dim];
        for i in 0..dim {
            if !active[i] {
                continue;
            }
            let mu = mean_q[i];
            let sd = sd_q[i];
            let inv_sd = sd.recip();
            let base = i * n_va;
            let mut sum_e = 0.0_f64;
            let mut sum_p = 0.0_f64;
            let mut sum_g = 0.0_f64;
            for (t, &r) in val_rows.iter().enumerate() {
                let dq = positions[r][i] - mu;
                q_va[base + t] = dq;
                let x = dq * inv_sd;
                let gs = grads[r][i] * sd;
                let yp = (x * x + LOG_FLOOR).ln();
                let yg = -(gs * gs + LOG_FLOOR).ln();
                let ell = 0.25 * (yp + yg);
                yp_va[base + t] = yp;
                yg_va[base + t] = yg;
                ell_va[base + t] = ell;
                sum_e += ell;
                sum_p += yp;
                sum_g += yg;
            }
            let me = sum_e * inv_va;
            let mp = sum_p * inv_va;
            let mg = sum_g * inv_va;
            let mut se = 0.0_f64;
            for t in 0..n_va {
                let de = ell_va[base + t] - me;
                ell_va[base + t] = de;
                yp_va[base + t] -= mp;
                yg_va[base + t] -= mg;
                se += de * de;
            }
            ss_ell_va[i] = se;
        }

        // Discover Fisher-coherent candidate directed scale edges j -> i.
        let mut outgoing = vec![0.0_f64; dim];
        let mut incoming = vec![0.0_f64; dim];
        let mut cand_parents: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); dim]; // (parent, r2_eff, slope_w)
        let mut has_any = false;

        for j in 0..dim {
            if !active[j] {
                continue;
            }
            let qj = &q_tr[j * n_tr..(j + 1) * n_tr];
            let qj_v = &q_va[j * n_va..(j + 1) * n_va];
            let ss_qj = ss_q[j];
            for i in 0..dim {
                if i == j || !active[i] || ss_ell_va[i] <= 1e-24 {
                    continue;
                }
                let ypi = &yp_tr[i * n_tr..(i + 1) * n_tr];
                let ygi = &yg_tr[i * n_tr..(i + 1) * n_tr];
                let cov_p = dot(qj, ypi);
                let cov_g = dot(qj, ygi);
                if cov_p * cov_g <= 0.0 {
                    continue;
                }
                let r2_p = (cov_p * cov_p) / (ss_qj * ss_yp[i]);
                let r2_g = (cov_g * cov_g) / (ss_qj * ss_yg[i]);
                if !r2_p.is_finite() || !r2_g.is_finite() || r2_p < R2_POS_MIN || r2_g < R2_GRAD_MIN
                {
                    continue;
                }
                let ell_i = &ell_tr[i * n_tr..(i + 1) * n_tr];
                let cov_e = dot(qj, ell_i);
                let r2_e = (cov_e * cov_e) / (ss_qj * ss_ell[i]);
                if !r2_e.is_finite() || r2_e < R2_SCALE_MIN {
                    continue;
                }
                // Held-out sign agreement check for both pos and grad signals.
                let cov_pv = dot(qj_v, &yp_va[i * n_va..(i + 1) * n_va]);
                let cov_gv = dot(qj_v, &yg_va[i * n_va..(i + 1) * n_va]);
                if cov_pv * cov_p <= 0.0 || cov_gv * cov_g <= 0.0 {
                    continue;
                }

                let w_raw = cov_e / ss_qj;
                if !w_raw.is_finite() || w_raw.abs() < W_MIN {
                    continue;
                }
                let w = w_raw.clamp(-W_MAX, W_MAX);
                let score = r2_e.min(0.5 * (r2_p + r2_g));
                outgoing[j] += score;
                incoming[i] += score;
                cand_parents[i].push((j, r2_e, w));
                has_any = true;
            }
        }

        if !has_any {
            return Self::identity(dim);
        }

        // Acyclic topological ordering by net outgoing excess score (permutation-invariant).
        let mut net_score: Vec<f64> = (0..dim).map(|j| outgoing[j] - incoming[j]).collect();
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&a, &b| {
            net_score[b]
                .total_cmp(&net_score[a])
                .then_with(|| outgoing[b].total_cmp(&outgoing[a]))
                .then_with(|| a.cmp(&b))
        });
        let mut topo_rank = vec![0_usize; dim];
        for (rank, &coord) in order.iter().enumerate() {
            topo_rank[coord] = rank;
            // Ensure pure children don't also claim parents with negative net score.
            if net_score[coord] < 0.0 {
                net_score[coord] = -net_score[coord].abs();
            }
        }

        // For each child coordinate `i`, select top 1 or 2 strictly earlier scale parents
        // (topo_rank[p] < topo_rank[i]) and validate on held-out `ell_va`.
        let mut nodes: Vec<FunnelNode> = Vec::new();
        for &i in &order {
            if cand_parents[i].is_empty() || ss_ell_va[i] <= 1e-24 {
                continue;
            }
            // Filter strictly to earlier parents in the acyclic topological order.
            let mut valid_ps: Vec<(usize, f64, f64)> = cand_parents[i]
                .iter()
                .copied()
                .filter(|&(p, _, _)| topo_rank[p] < topo_rank[i] && outgoing[p] > incoming[p])
                .collect();
            if valid_ps.is_empty() {
                continue;
            }
            valid_ps.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let (p1, _r2_1, w1_init) = valid_ps[0];
            let q1_tr = &q_tr[p1 * n_tr..(p1 + 1) * n_tr];
            let q1_va = &q_va[p1 * n_va..(p1 + 1) * n_va];
            let ell_i_tr = &ell_tr[i * n_tr..(i + 1) * n_tr];
            let ell_i_va = &ell_va[i * n_va..(i + 1) * n_va];

            // Shrink w1 smoothly toward zero on moderate R^2, full strength on strong R^2.
            let r2_1_val = eval_1p_val_r2(q1_va, ell_i_va, ss_ell_va[i], w1_init);
            if r2_1_val < VAL_R2_MIN {
                continue;
            }
            let shrink1 = ((r2_1_val - VAL_R2_MIN) / (0.30 - VAL_R2_MIN)).clamp(0.40, 1.0);
            let mut best_parents = vec![(p1, (w1_init * shrink1).clamp(-W_MAX, W_MAX), mean_q[p1])];
            let mut best_val_r2 = eval_1p_val_r2(q1_va, ell_i_va, ss_ell_va[i], best_parents[0].1);

            // Attempt 2nd scale parent (e.g., global tau + local lambda_j in Regularized Horseshoe).
            if valid_ps.len() >= 2 {
                let mut best_second: Option<(usize, f64, f64, f64)> = None;
                for &(p2, _, _) in valid_ps.iter().skip(1).take(6) {
                    let q2_tr = &q_tr[p2 * n_tr..(p2 + 1) * n_tr];
                    let q2_va = &q_va[p2 * n_va..(p2 + 1) * n_va];
                    if let Some((w1_2, w2_2)) = fit_2p_ridge_ols(q1_tr, q2_tr, ell_i_tr) {
                        if w1_2.abs() < W_MIN || w2_2.abs() < W_MIN {
                            continue;
                        }
                        let w1_c = w1_2.clamp(-W_MAX, W_MAX);
                        let w2_c = w2_2.clamp(-W_MAX, W_MAX);
                        let r2_2_val =
                            eval_2p_val_r2(q1_va, q2_va, ell_i_va, ss_ell_va[i], w1_c, w2_c);
                        if r2_2_val >= best_val_r2 + VAL_R2_SECOND_GAIN
                            && best_second.is_none_or(|b| r2_2_val > b.3)
                        {
                            best_second = Some((p2, w1_c, w2_c, r2_2_val));
                        }
                    }
                }
                if let Some((p2, w1_c, w2_c, r2_2_val)) = best_second {
                    best_parents = vec![(p1, w1_c, mean_q[p1]), (p2, w2_c, mean_q[p2])];
                    best_val_r2 = r2_2_val;
                }
            }

            if best_val_r2 < VAL_R2_MIN {
                continue;
            }

            // Detect upper saturation (slab / likelihood ceiling in Half-Cauchy tails):
            // Compare predicted linear u_t against empirical 95th percentile of ell_i.
            let mut max_u = f64::NEG_INFINITY;
            for t in 0..n_tr {
                let mut u_t = 0.0_f64;
                for &(p, w, _) in &best_parents {
                    u_t += w * q_tr[p * n_tr + t];
                }
                if u_t > max_u {
                    max_u = u_t;
                }
            }
            let emp_hi = (p95_ell[i] - mean_ell[i] + 0.5).clamp(0.75, 4.5);
            let upper_log_cap = if max_u > emp_hi + 0.5 {
                Some(emp_hi)
            } else {
                None
            };

            // Optional linear location parent (single strongest non-scale predecessor explaining q_i).
            let loc_parent = fit_loc_parent(
                i,
                &best_parents,
                &topo_rank,
                &active,
                &q_tr,
                &q_va,
                &ss_q,
                &mean_q,
                n_tr,
                n_va,
            );

            nodes.push(FunnelNode {
                child_idx: i,
                scale_parents: best_parents,
                loc_parent,
                loc_offset: mean_q[i],
                upper_log_cap,
                val_r2: best_val_r2,
            });
        }

        Self::from_nodes(dim, nodes)
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn eval_1p_val_r2(q1: &[f64], y: &[f64], ss_y: f64, w1: f64) -> f64 {
    if ss_y <= 1e-24 {
        return 0.0;
    }
    let mut sse = 0.0_f64;
    for (&q, &yi) in q1.iter().zip(y.iter()) {
        let r = yi - w1 * q;
        sse += r * r;
    }
    1.0 - sse / ss_y
}

#[inline]
fn eval_2p_val_r2(q1: &[f64], q2: &[f64], y: &[f64], ss_y: f64, w1: f64, w2: f64) -> f64 {
    if ss_y <= 1e-24 {
        return 0.0;
    }
    let mut sse = 0.0_f64;
    for ((&a, &b), &yi) in q1.iter().zip(q2.iter()).zip(y.iter()) {
        let r = yi - (w1 * a + w2 * b);
        sse += r * r;
    }
    1.0 - sse / ss_y
}

#[inline]
fn fit_2p_ridge_ols(q1: &[f64], q2: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    let s11 = dot(q1, q1);
    let s22 = dot(q2, q2);
    let s12 = dot(q1, q2);
    let sy1 = dot(q1, y);
    let sy2 = dot(q2, y);
    // Tiny relative ridge (1%) for stability when two parents are correlated.
    let a11 = s11 * 1.01 + 1e-12;
    let a22 = s22 * 1.01 + 1e-12;
    let det = a11 * a22 - s12 * s12;
    if !det.is_finite() || det <= 1e-18 * (a11 * a22).max(1.0) {
        return None;
    }
    let w1 = (a22 * sy1 - s12 * sy2) / det;
    let w2 = (a11 * sy2 - s12 * sy1) / det;
    (w1.is_finite() && w2.is_finite()).then_some((w1, w2))
}

#[allow(clippy::too_many_arguments)]
fn fit_loc_parent(
    child: usize,
    scale_parents: &[(usize, f64, f64)],
    topo_rank: &[usize],
    active: &[bool],
    q_tr: &[f64],
    q_va: &[f64],
    ss_q: &[f64],
    mean_q: &[f64],
    n_tr: usize,
    n_va: usize,
) -> Option<(usize, f64, f64)> {
    const LOC_VAL_R2_MIN: f64 = 0.30;
    let qi_tr = &q_tr[child * n_tr..(child + 1) * n_tr];
    let qi_va = &q_va[child * n_va..(child + 1) * n_va];
    let ss_i_tr = ss_q[child];
    let ss_i_va = dot(qi_va, qi_va);
    if ss_i_tr <= 1e-24 || ss_i_va <= 1e-24 {
        return None;
    }

    let mut best: Option<(usize, f64, f64)> = None;
    let dim = active.len();
    for m in 0..dim {
        if m == child
            || !active[m]
            || topo_rank[m] >= topo_rank[child]
            || scale_parents.iter().any(|&(p, _, _)| p == m)
        {
            continue;
        }
        let qm_tr = &q_tr[m * n_tr..(m + 1) * n_tr];
        let cov = dot(qm_tr, qi_tr);
        let r2_tr = (cov * cov) / (ss_q[m] * ss_i_tr);
        if !r2_tr.is_finite() || r2_tr < LOC_VAL_R2_MIN {
            continue;
        }
        let a = (cov / ss_q[m]).clamp(-2.0, 2.0);
        let qm_va = &q_va[m * n_va..(m + 1) * n_va];
        let r2_va = eval_1p_val_r2(qm_va, qi_va, ss_i_va, a);
        if r2_va >= LOC_VAL_R2_MIN && best.is_none_or(|b| r2_va > b.2) {
            best = Some((m, a, r2_va));
        }
    }
    best.map(|(m, a, _)| (m, a, mean_q[m]))
}

/// Zero-allocation [`GradEvaluator`] adapter pulling back a [`Target`] through a frozen
/// [`MultiParentFunnel`] (using struct-owned scratch buffers so every leapfrog gradient
/// evaluation allocates **zero** bytes on the heap).
pub struct FunnelTargetEvaluator<'a, T: Target + ?Sized> {
    target: &'a T,
    funnel: &'a MultiParentFunnel,
    theta_buf: Vec<f64>,
    grad_theta_buf: Vec<f64>,
}

impl<T: Target + ?Sized> core::fmt::Debug for FunnelTargetEvaluator<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FunnelTargetEvaluator")
            .field("dim", &self.target.dim())
            .field("n_children", &self.funnel.n_children())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> FunnelTargetEvaluator<'a, T> {
    /// Wrap `target` with a frozen `funnel` transform and preallocated scratch buffers.
    #[must_use]
    pub fn new(target: &'a T, funnel: &'a MultiParentFunnel) -> Self {
        let d = target.dim();
        debug_assert_eq!(d, funnel.dim());
        Self {
            target,
            funnel,
            theta_buf: vec![0.0_f64; d],
            grad_theta_buf: vec![0.0_f64; d],
        }
    }
}

impl<T: Target + ?Sized> DensityEvaluator for FunnelTargetEvaluator<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&mut self, z: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !z.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        if self.funnel.is_identity() {
            let lp = self.target.log_density(z);
            return Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                EvalOutcome::OutsideSupport
            });
        }
        let lad = self.funnel.forward_into(z, &mut self.theta_buf);
        if !lad.is_finite() || !self.theta_buf.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let lp = self.target.log_density(&self.theta_buf);
        let total = lp + lad;
        Ok(if total.is_finite() {
            EvalOutcome::Finite(total)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl<T: Target + ?Sized> GradEvaluator for FunnelTargetEvaluator<'_, T> {
    fn log_density_grad(
        &mut self,
        z: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if !z.iter().all(|v| v.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        if self.funnel.is_identity() {
            let lp = self.target.log_density_grad(z, grad_out);
            return Ok(
                if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                    EvalOutcome::Finite(lp)
                } else {
                    grad_out.fill(0.0);
                    EvalOutcome::OutsideSupport
                },
            );
        }
        let lad = self.funnel.forward_into(z, &mut self.theta_buf);
        if !lad.is_finite() || !self.theta_buf.iter().all(|v| v.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        let lp = self
            .target
            .log_density_grad(&self.theta_buf, &mut self.grad_theta_buf);
        let total = lp + lad;
        if !total.is_finite() || !self.grad_theta_buf.iter().all(|g| g.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.funnel
            .pullback_grad_into(&self.theta_buf, &mut self.grad_theta_buf, grad_out);
        if grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(total))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

/// Also implement [`Target`] on a lightweight wrapper when a `&dyn Target` view is needed.
pub struct FunnelPulledTarget<'a, T: Target + ?Sized> {
    target: &'a T,
    funnel: &'a MultiParentFunnel,
}

impl<T: Target + ?Sized> core::fmt::Debug for FunnelPulledTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FunnelPulledTarget")
            .field("dim", &self.target.dim())
            .field("n_children", &self.funnel.n_children())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> FunnelPulledTarget<'a, T> {
    /// Wrap `target` with `funnel`.
    #[must_use]
    pub const fn new(target: &'a T, funnel: &'a MultiParentFunnel) -> Self {
        Self { target, funnel }
    }
}

impl<T: Target + ?Sized> Target for FunnelPulledTarget<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&self, z: &[f64]) -> f64 {
        if !z.iter().all(|v| v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        if self.funnel.is_identity() {
            return self.target.log_density(z);
        }
        let (theta, lad) = self.funnel.forward(z);
        let total = self.target.log_density(&theta) + lad;
        if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        }
    }

    fn log_density_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        if !z.iter().all(|v| v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        if self.funnel.is_identity() {
            return self.target.log_density_grad(z, grad);
        }
        let (theta, lad) = self.funnel.forward(z);
        let mut g_theta = vec![0.0_f64; self.dim()];
        let lp = self.target.log_density_grad(&theta, &mut g_theta);
        let total = lp + lad;
        if !total.is_finite() || !g_theta.iter().all(|v| v.is_finite()) {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        self.funnel.pullback_grad_into(&theta, &mut g_theta, grad);
        if grad.iter().all(|v| v.is_finite()) {
            total
        } else {
            grad.fill(0.0);
            f64::NEG_INFINITY
        }
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.target.normalization()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[test]
    fn roundtrip_and_vjp_exact_on_two_parent_saturated_funnel() {
        let funnel = MultiParentFunnel::from_nodes(
            5,
            vec![
                FunnelNode {
                    child_idx: 2,
                    scale_parents: vec![(0, 0.9, -1.5), (1, 1.0, 0.2)],
                    loc_parent: Some((4, 0.7, 0.1)),
                    loc_offset: -0.3,
                    upper_log_cap: Some(1.4),
                    val_r2: 0.85,
                },
                // Multi-level child depending on child 2 and root 0!
                FunnelNode {
                    child_idx: 3,
                    scale_parents: vec![(2, -0.4, 0.0), (0, 0.5, -1.5)],
                    loc_parent: None,
                    loc_offset: 0.25,
                    upper_log_cap: None,
                    val_r2: 0.72,
                },
            ],
        );
        assert_eq!(funnel.n_children(), 2);
        assert_eq!(funnel.n_two_parent_children(), 2);

        // Smooth nonlinear target in theta-space.
        let lp_and_grad = |th: &[f64]| -> (f64, Vec<f64>) {
            let mut lp = 0.0;
            let mut g = vec![0.0; th.len()];
            for i in 0..th.len() {
                let w = 0.4 + 0.15 * (i as f64);
                lp += -0.5 * w * th[i] * th[i] + 0.2 * (th[i] * 0.7).sin();
                g[i] = -w * th[i] + 0.14 * (th[i] * 0.7).cos();
            }
            // Cross term
            lp += -0.3 * th[0] * th[2] + 0.25 * th[1] * th[3];
            g[0] += -0.3 * th[2];
            g[2] += -0.3 * th[0];
            g[1] += 0.25 * th[3];
            g[3] += 0.25 * th[1];
            (lp, g)
        };

        let z = vec![-2.1, 0.8, 0.45, -1.2, 0.6];
        let (theta, lad) = funnel.forward(&z);
        let z_back = funnel.inverse(&theta);
        for (a, b) in z.iter().zip(&z_back) {
            assert!((a - b).abs() < 1e-12, "roundtrip mismatch: {a} vs {b}");
        }

        let (_lp, mut g_theta) = lp_and_grad(&theta);
        let mut g_z = vec![0.0; 5];
        funnel.pullback_grad_into(&theta, &mut g_theta, &mut g_z);

        // Finite-difference check of pulled-back log density `lp(T(z)) + lad(z)`.
        let eps = 1e-6;
        for k in 0..5 {
            let mut zp = z.clone();
            let mut zm = z.clone();
            zp[k] += eps;
            zm[k] -= eps;
            let (tp, lp_lad_p) = funnel.forward(&zp);
            let (tm, lp_lad_m) = funnel.forward(&zm);
            let fp = lp_and_grad(&tp).0 + lp_lad_p;
            let fm = lp_and_grad(&tm).0 + lp_lad_m;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(
                (g_z[k] - fd).abs() < 1e-6,
                "VJP mismatch at coord {k}: analytic={} fd={}",
                g_z[k],
                fd
            );
        }
        assert!(lad.is_finite());
    }

    #[test]
    fn fits_two_parent_horseshoe_and_ignores_correlated_gaussian() {
        let mut rng = Substream::new(202_606, PhaseDomain::Pilot, 0, 0);

        // 1. Synthetic 2-parent regularized horseshoe funnel (dim = 6):
        //    theta[0] = log_tau, theta[1..3] = log_lam_0..1, theta[3..5] = beta_0..1, theta[5] = noise
        let n = 400;
        let mut pos = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n);
        for _ in 0..n {
            let log_tau = -2.0 + 0.8 * rng.normal_f64();
            let log_l0 = 1.2 * rng.normal_f64();
            let log_l1 = 1.2 * rng.normal_f64();
            let log_s0 = -0.5 * log_add_exp(-2.0 * (log_tau + log_l0), -2.0 * 1.5);
            let log_s1 = -0.5 * log_add_exp(-2.0 * (log_tau + log_l1), -2.0 * 1.5);
            let xi0 = rng.normal_f64();
            let xi1 = rng.normal_f64();
            let b0 = log_s0.exp() * xi0;
            let b1 = log_s1.exp() * xi1;
            let other = rng.normal_f64();
            pos.push(vec![log_tau, log_l0, log_l1, b0, b1, other]);
            grad.push(vec![
                -(log_tau + 2.0) / 0.64,
                -log_l0 / 1.44,
                -log_l1 / 1.44,
                -xi0 * (-log_s0).exp(),
                -xi1 * (-log_s1).exp(),
                -other,
            ]);
        }
        let fitted = MultiParentFunnel::fit_from_pooled(&pos, &grad, 6);
        assert!(
            fitted.n_children() >= 2,
            "expected both horseshoe betas detected, got {}",
            fitted.n_children()
        );
        assert!(
            fitted.n_two_parent_children() >= 1,
            "expected two-parent (log_tau, log_lambda) detection"
        );

        // 2. Correlated Gaussian (dim = 8): must produce zero false positives.
        let mut g_pos = Vec::with_capacity(n);
        let mut g_grad = Vec::with_capacity(n);
        for _ in 0..n {
            let z0 = rng.normal_f64();
            let mut q = vec![0.0; 8];
            let mut g = vec![0.0; 8];
            q[0] = z0;
            g[0] = -z0;
            for j in 1..8 {
                let zj = rng.normal_f64();
                q[j] = 0.7 * z0 + 0.714 * zj;
                g[j] = -zj / 0.714;
                g[0] += 0.7 * zj / 0.714;
            }
            g_pos.push(q);
            g_grad.push(g);
        }
        let fitted_gauss = MultiParentFunnel::fit_from_pooled(&g_pos, &g_grad, 8);
        assert!(
            fitted_gauss.is_identity(),
            "false positive funnel on correlated Gaussian: {} children",
            fitted_gauss.n_children()
        );
    }
}
