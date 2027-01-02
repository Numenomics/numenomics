//! Mode-centered ridge-aligned low-rank quadratic shear (`T_qtm`) and Phase 1C validation.
//!
//! Owns [`QuadraticShear`] (including legacy 3-tuple deserialization) and the held-out
//! physical-point score-nonlinearity fitter (`compute_rho_aff`, `try_fit_quadratic_shear`).

use faer::Mat;
use numenomics_core::oracle::{EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::{PhaseDomain, Substream};
use numenomics_core::simd::dot;
use numenomics_core::stats;
use serde::{Deserialize, Serialize};

use super::CountingEval;
use super::affine::{AffineWhitening, self_adjoint_evd_seq};
use super::funnel::{FunnelTransform, eval_pulled_back_u_lp};
use super::{STAGE_QTM, stage_chain_id};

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
                let g = dot(&self.basis[i], &self.basis[j]);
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
// Phase 1C: Isolated Mode-Centered Quadratic Ridge Shear (STAGE_QTM)
// ============================================================================

/// Compute score-nonlinearity `rho_aff(T)` over fixed held-out physical points `V`,
/// evaluating each candidate `T` at its own preimage `z_T = T^{-1}(x)`.
pub(super) fn compute_rho_aff<E: GradEvaluator>(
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

    Ok(stats::median(&mut ratios))
}

/// Phase 1C: Fit & validate mode-centered ridge-aligned `T_qtm` on post-affine `U_free`.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub(super) fn try_fit_quadratic_shear<E: GradEvaluator>(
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
        let evd_odd_res = self_adjoint_evd_seq(&cov_odd);
        numenomics_core::simd::vzeroupper();
        if let Some((eig_odd, u_odd)) = evd_odd_res {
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
                    let evd_even_res = self_adjoint_evd_seq(&cov_even);
                    numenomics_core::simd::vzeroupper();
                    if let Some((eig_even, u_even)) = evd_even_res {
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
        let evd_res = self_adjoint_evd_seq(&cov);
        numenomics_core::simd::vzeroupper();
        let Some((eig_vals, u_mat)) = evd_res else {
            return Ok(QuadraticShear::identity(d));
        };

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
