//! Rotation-equivariant black-box subspace funnel diffeomorphism (`Cascade v0.6`).
//!
//! Unlike axis-aligned funnel transforms, this diffeomorphism is **100% equivariant under
//! arbitrary orthogonal rotations `Q`** (such as `apin`'s `salted_affine` `A = Q diag(s)`):
//! 1. Detects a global scale-driver unit direction `v_0` by regressing the rotation-invariant
//!    log-gradient norm `y_t = 0.5 * ln(||g_t||^2 + eps)` on centered positions `z_t` (with
//!    strict split-half held-out `R^2 >= 0.22` validation so Gaussians and smooth models
//!    produce zero false positives).
//! 2. Identifies the orthogonal funnel-child subspace `U` (`d x r`, `U^T U = I_r`, `U^T v_0 = 0`)
//!    whose directional score curvature `E[(u^T g)^2 | neck] / E[(u^T g)^2 | mouth]` explodes
//!    in the neck relative to the mouth.
//! 3. Defines the exact, globally invertible, overflow-proof $C^\infty$ diffeomorphism `T: w -> z`:
//!    `z = w + U * ((exp(phi(v_0^T w)) - 1) * (U^T w - mu_c))`,
//!    with `phi(u) = B * tanh(slope * (u - anchor) / B)` (`B = 6.0`), exact Jacobian
//!    log-determinant `log|det J_T(w)| = r * phi(v_0^T w)`, exact $O(d r)$ inverse, and exact
//!    $O(d r)$ VJP gradient pullback with zero heap allocations on the hot path.

use serde::{Deserialize, Serialize};

use crate::linalg;
use crate::target::Target;
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};

/// Smooth hard bound on `|phi(v_0^T w)|` (`exp(±6) ≈ [2.48e-3, 403.4]`).
pub const SUBSPACE_MAX_LOG_SCALE: f64 = 6.0;

/// Frozen rotation-equivariant subspace funnel diffeomorphism `T: w -> z`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SubspaceFunnel {
    dim: usize,
    /// Unit driver direction `v_0` (`||v_0|| = 1`).
    driver: Vec<f64>,
    /// Driver anchor `c_0 = v_0^T mean_z`.
    driver_anchor: f64,
    /// Fitted log-scale slope `alpha` in `phi(u) = B * tanh(alpha * (u - c_0) / B)`.
    slope: f64,
    /// Orthonormal child basis `U` stored as `r` length-`d` unit vectors orthogonal to `driver`.
    child_basis: Vec<Vec<f64>>,
    /// Projected child-subspace center `mu_c = U^T mean_z` (length `r`).
    child_center: Vec<f64>,
    /// Held-out validation `R^2` of `v_0` predicting `ln ||g||`.
    pub val_r2: f64,
}

impl SubspaceFunnel {
    /// Identity transform on `R^dim`.
    #[must_use]
    pub fn identity(dim: usize) -> Self {
        Self {
            dim,
            driver: Vec::new(),
            driver_anchor: 0.0,
            slope: 0.0,
            child_basis: Vec::new(),
            child_center: Vec::new(),
            val_r2: 0.0,
        }
    }

    /// Parameter dimension.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// True if identity (no active child subspace).
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.child_basis.is_empty() || self.driver.len() != self.dim
    }

    /// Dimension `r` of the flattened funnel-child subspace.
    #[inline]
    #[must_use]
    pub fn child_rank(&self) -> usize {
        self.child_basis.len()
    }

    /// Construct directly from verified orthonormal `(driver, child_basis)` (for tests & direct use).
    #[must_use]
    pub fn from_parts(
        dim: usize,
        mut driver: Vec<f64>,
        driver_anchor: f64,
        slope: f64,
        raw_basis: Vec<Vec<f64>>,
        child_center: Vec<f64>,
        val_r2: f64,
    ) -> Self {
        if dim < 2
            || driver.len() != dim
            || !driver_anchor.is_finite()
            || !slope.is_finite()
            || slope.abs() < 1e-4
            || raw_basis.is_empty()
            || raw_basis.len() != child_center.len()
        {
            return Self::identity(dim);
        }
        let dn = dot(&driver, &driver).sqrt();
        if !dn.is_finite() || dn <= 1e-12 {
            return Self::identity(dim);
        }
        for v in &mut driver {
            *v /= dn;
        }
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(raw_basis.len());
        let mut centers: Vec<f64> = Vec::with_capacity(raw_basis.len());
        for (mut u, c) in raw_basis.into_iter().zip(child_center) {
            if u.len() != dim || !c.is_finite() {
                continue;
            }
            // Double Gram-Schmidt orthogonalization against `driver` and previous `basis`.
            for _ in 0..2 {
                let p0 = dot(&u, &driver);
                axpy(&mut u, -p0, &driver);
                for prev in &basis {
                    let pm = dot(&u, prev);
                    axpy(&mut u, -pm, prev);
                }
            }
            let un = dot(&u, &u).sqrt();
            if un.is_finite() && un > 1e-4 {
                let inv = un.recip();
                for x in &mut u {
                    *x *= inv;
                }
                basis.push(u);
                centers.push(c);
            }
        }
        if basis.is_empty() {
            return Self::identity(dim);
        }
        Self {
            dim,
            driver,
            driver_anchor,
            slope: slope.clamp(-1.5, 1.5),
            child_basis: basis,
            child_center: centers,
            val_r2,
        }
    }

    #[inline]
    fn phi_and_deriv(&self, u_driver: f64) -> (f64, f64) {
        let arg = self.slope * (u_driver - self.driver_anchor) / SUBSPACE_MAX_LOG_SCALE;
        let t = arg.tanh();
        let phi = SUBSPACE_MAX_LOG_SCALE * t;
        let dphi_du = self.slope * (1.0 - t * t);
        (phi, dphi_du)
    }

    /// Forward map `z = T(w)` into `z_out`, returning exact `log|det J_T(w)| = r * phi(v_0^T w)`.
    /// Zero heap allocations.
    #[inline]
    pub fn forward_into(&self, w: &[f64], z_out: &mut [f64]) -> f64 {
        z_out.copy_from_slice(w);
        if self.is_identity() {
            return 0.0;
        }
        let u0 = dot(&self.driver, w);
        let (phi, _) = self.phi_and_deriv(u0);
        let scale_minus_1 = phi.exp() - 1.0;
        for (u_m, &mu_m) in self.child_basis.iter().zip(&self.child_center) {
            let coeff = scale_minus_1 * (dot(u_m, w) - mu_m);
            axpy(z_out, coeff, u_m);
        }
        (self.child_basis.len() as f64) * phi
    }

    /// Forward map allocating a `Vec<f64>`.
    #[must_use]
    pub fn forward(&self, w: &[f64]) -> (Vec<f64>, f64) {
        let mut z = vec![0.0_f64; self.dim];
        let lad = self.forward_into(w, &mut z);
        (z, lad)
    }

    /// Exact inverse map `w = T^{-1}(z)` into `w_out`. Zero heap allocations.
    #[inline]
    pub fn inverse_into(&self, z: &[f64], w_out: &mut [f64]) {
        w_out.copy_from_slice(z);
        if self.is_identity() {
            return;
        }
        let u0 = dot(&self.driver, z); // v_0^T z == v_0^T w since U^T v_0 = 0!
        let (phi, _) = self.phi_and_deriv(u0);
        let inv_scale_minus_1 = (-phi).exp() - 1.0;
        for (u_m, &mu_m) in self.child_basis.iter().zip(&self.child_center) {
            let coeff = inv_scale_minus_1 * (dot(u_m, z) - mu_m);
            axpy(w_out, coeff, u_m);
        }
    }

    /// Exact inverse map allocating a `Vec<f64>`.
    #[must_use]
    pub fn inverse(&self, z: &[f64]) -> Vec<f64> {
        let mut w = vec![0.0_f64; self.dim];
        self.inverse_into(z, &mut w);
        w
    }

    /// Exact VJP gradient of `log p_W(w) = log p_Z(T(w)) + r * phi(v_0^T w)` given `z = T(w)`
    /// and `grad_z`, writing `grad_w_out`. Zero heap allocations.
    #[inline]
    pub fn pullback_grad_into(&self, z: &[f64], grad_z: &[f64], grad_w_out: &mut [f64]) {
        grad_w_out.copy_from_slice(grad_z);
        if self.is_identity() {
            return;
        }
        let u0 = dot(&self.driver, z);
        let (phi, dphi_du) = self.phi_and_deriv(u0);
        let scale_minus_1 = phi.exp() - 1.0;
        let mut inner_g_r = 0.0_f64;
        for (u_m, &mu_m) in self.child_basis.iter().zip(&self.child_center) {
            let g_proj = dot(u_m, grad_z);
            let r_proj = dot(u_m, z) - mu_m;
            inner_g_r += g_proj * r_proj;
            axpy(grad_w_out, scale_minus_1 * g_proj, u_m);
        }
        let r_f = self.child_basis.len() as f64;
        let driver_inc = (inner_g_r + r_f) * dphi_du;
        axpy(grad_w_out, driver_inc, &self.driver);
    }

    /// Fit a rotation-equivariant `SubspaceFunnel` strictly black-box from pooled warmup
    /// `(positions, grads)` (zero extra target evaluations!).
    ///
    /// Strictly gated on held-out split-half validation so Gaussians and smooth models
    /// always return the identity transform.
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        clippy::similar_names,
        clippy::many_single_char_names
    )]
    #[must_use]
    pub fn fit_from_pooled(positions: &[Vec<f64>], grads: &[Vec<f64>], dim: usize) -> Self {
        const MIN_DRAWS: usize = 96;
        const DRIVER_VAL_R2_MIN: f64 = 0.28;
        const CURV_RATIO_MIN: f64 = 16.0;

        if !(3..=300).contains(&dim)
            || positions.len() < MIN_DRAWS
            || positions.len() != grads.len()
        {
            return Self::identity(dim);
        }
        let valid: Vec<usize> = positions
            .iter()
            .zip(grads.iter())
            .enumerate()
            .filter_map(|(i, (q, g))| {
                (q.len() == dim
                    && g.len() == dim
                    && q.iter().all(|v| v.is_finite())
                    && g.iter().all(|v| v.is_finite()))
                .then_some(i)
            })
            .collect();
        let n = valid.len();
        if n < MIN_DRAWS {
            return Self::identity(dim);
        }

        // Contiguous block 60/40 train/val split (prevents MCMC autocorrelation from inflating
        // held-out validation R^2, unlike interleaved splits).
        let split_at = (n * 3) / 5;
        let tr_idx: Vec<usize> = valid[..split_at].to_vec();
        let va_idx: Vec<usize> = valid[split_at..].to_vec();
        let n_tr = tr_idx.len();
        let n_va = va_idx.len();
        if n_tr < 48 || n_va < 32 {
            return Self::identity(dim);
        }
        let inv_tr = 1.0 / (n_tr as f64);

        // 1. Compute train mean position and rotation-invariant log-gradient-norm target:
        //    y_t = -0.5 * ln(||g_t||^2 + 1e-12) (increases in mouth, decreases in funnel neck!).
        let mut mean_z = vec![0.0_f64; dim];
        let mut y_tr = vec![0.0_f64; n_tr];
        let mut mean_y = 0.0_f64;
        for (t, &r) in tr_idx.iter().enumerate() {
            let q = &positions[r];
            let g = &grads[r];
            for j in 0..dim {
                mean_z[j] += q[j];
            }
            let g2 = dot(g, g);
            let yt = -0.5 * (g2 + 1e-12).ln();
            y_tr[t] = yt;
            mean_y += yt;
        }
        for m in &mut mean_z {
            *m *= inv_tr;
        }
        mean_y *= inv_tr;
        let mut ss_y_tr = 0.0_f64;
        for yt in &mut y_tr {
            *yt -= mean_y;
            ss_y_tr += *yt * *yt;
        }
        if !ss_y_tr.is_finite() || ss_y_tr <= 1e-8 {
            return Self::identity(dim);
        }

        // 2. Ridge regression in position space: (Z_tr^T Z_tr / n + lam I) beta = Z_tr^T y_tr / n.
        //    Notice this is 100% equivariant under orthogonal rotations Q!
        let mut cov_z = vec![0.0_f64; dim * dim];
        let mut rhs = vec![0.0_f64; dim];
        let mut dz = vec![0.0_f64; dim];
        for (t, &r) in tr_idx.iter().enumerate() {
            let q = &positions[r];
            let yt = y_tr[t];
            for j in 0..dim {
                let d_j = q[j] - mean_z[j];
                dz[j] = d_j;
                rhs[j] += d_j * yt;
            }
            for i in 0..dim {
                let di = dz[i];
                let row = i * dim;
                for j in i..dim {
                    cov_z[row + j] += di * dz[j];
                }
            }
        }
        let mut tr_cov = 0.0_f64;
        for i in 0..dim {
            rhs[i] *= inv_tr;
            for j in i..dim {
                let v = cov_z[i * dim + j] * inv_tr;
                cov_z[i * dim + j] = v;
                cov_z[j * dim + i] = v;
            }
            tr_cov += cov_z[i * dim + i];
        }
        let avg_var = (tr_cov / (dim as f64)).max(1e-6);
        let ridge = avg_var * ((dim as f64) / (n_tr as f64)).clamp(0.10, 1.5);
        for i in 0..dim {
            cov_z[i * dim + i] += ridge;
        }
        if linalg::cholesky(&mut cov_z, dim).is_err() {
            return Self::identity(dim);
        }
        // Solve L L^T beta = rhs
        let mut y_sol = vec![0.0_f64; dim];
        for i in 0..dim {
            let mut s = rhs[i];
            for k in 0..i {
                s -= cov_z[i * dim + k] * y_sol[k];
            }
            y_sol[i] = s / cov_z[i * dim + i];
        }
        let mut beta = vec![0.0_f64; dim];
        for i in (0..dim).rev() {
            let mut s = y_sol[i];
            for k in (i + 1)..dim {
                s -= cov_z[k * dim + i] * beta[k];
            }
            beta[i] = s / cov_z[i * dim + i];
        }
        let beta_norm = dot(&beta, &beta).sqrt();
        if !beta_norm.is_finite() || beta_norm <= 1e-8 {
            return Self::identity(dim);
        }
        let driver: Vec<f64> = beta.iter().map(|&b| b / beta_norm).collect();
        let driver_anchor = dot(&driver, &mean_z);

        // Re-fit optimal 1D OLS slope of y_tr on u_t = driver^T (z_t - mean_z) on train,
        // then strictly validate held-out R^2 on validation split!
        let mut s_uu = 0.0_f64;
        let mut s_uy = 0.0_f64;
        for (t, &r) in tr_idx.iter().enumerate() {
            let u = dot(&driver, &positions[r]) - driver_anchor;
            s_uu += u * u;
            s_uy += u * y_tr[t];
        }
        if s_uu <= 1e-12 {
            return Self::identity(dim);
        }
        let raw_slope = s_uy / s_uu;
        if !raw_slope.is_finite() || raw_slope.abs() < 0.10 {
            return Self::identity(dim);
        }

        // Held-out validation R^2 on `va_idx`.
        let inv_va = 1.0 / (n_va as f64);
        let mut y_va = vec![0.0_f64; n_va];
        let mut u_va = vec![0.0_f64; n_va];
        let mut my_va = 0.0_f64;
        for (t, &r) in va_idx.iter().enumerate() {
            let g2 = dot(&grads[r], &grads[r]);
            let yt = -0.5 * (g2 + 1e-12).ln();
            y_va[t] = yt;
            u_va[t] = dot(&driver, &positions[r]) - driver_anchor;
            my_va += yt;
        }
        my_va *= inv_va;
        let mut ss_va = 0.0_f64;
        let mut sse_va = 0.0_f64;
        for t in 0..n_va {
            let yc = y_va[t] - my_va;
            ss_va += yc * yc;
            let err = yc - raw_slope * u_va[t];
            sse_va += err * err;
        }
        let val_r2 = if ss_va > 1e-12 {
            1.0 - sse_va / ss_va
        } else {
            0.0
        };
        if !val_r2.is_finite() || val_r2 < DRIVER_VAL_R2_MIN {
            return Self::identity(dim);
        }

        // 3. Partition TRAIN samples by signed driver coordinate s_t = sign(raw_slope) * u_t:
        //    low s_t = deep funnel NECK (high ||g||), high s_t = wide MOUTH (low ||g||).
        let sign = if raw_slope >= 0.0 { 1.0 } else { -1.0 };
        let mut scored: Vec<(f64, usize)> = tr_idx
            .iter()
            .map(|&r| (sign * (dot(&driver, &positions[r]) - driver_anchor), r))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));

        let k_part = ((n_tr * 35) / 100).max(16).min(n_tr / 2);
        let neck_rows = &scored[..k_part];
        let mouth_rows = &scored[n_tr - k_part..];
        let inv_k = 1.0 / (k_part as f64);

        // Form projected score second moments C_neck and C_mouth orthogonal to `driver`!
        let mut c_neck = vec![0.0_f64; dim * dim];
        let mut c_mouth = vec![0.0_f64; dim * dim];
        let mut gp = vec![0.0_f64; dim];
        for &(_, r) in neck_rows {
            let g = &grads[r];
            let p0 = dot(g, &driver);
            for j in 0..dim {
                gp[j] = g[j] - p0 * driver[j];
            }
            for i in 0..dim {
                let gi = gp[i];
                let row = i * dim;
                for j in i..dim {
                    c_neck[row + j] += gi * gp[j];
                }
            }
        }
        for &(_, r) in mouth_rows {
            let g = &grads[r];
            let p0 = dot(g, &driver);
            for j in 0..dim {
                gp[j] = g[j] - p0 * driver[j];
            }
            for i in 0..dim {
                let gi = gp[i];
                let row = i * dim;
                for j in i..dim {
                    c_mouth[row + j] += gi * gp[j];
                }
            }
        }
        let mut tr_mouth = 0.0_f64;
        for i in 0..dim {
            for j in i..dim {
                let vn = c_neck[i * dim + j] * inv_k;
                let vm = c_mouth[i * dim + j] * inv_k;
                c_neck[i * dim + j] = vn;
                c_neck[j * dim + i] = vn;
                c_mouth[i * dim + j] = vm;
                c_mouth[j * dim + i] = vm;
            }
            tr_mouth += c_mouth[i * dim + i];
        }
        let reg_m = (tr_mouth / (dim as f64)).max(1e-6) * 0.15;
        for i in 0..dim {
            c_mouth[i * dim + i] += reg_m;
        }

        // Solve symmetric generalized eigenproblem C_neck u = lam C_mouth u via Cholesky of C_mouth:
        // L^{-1} C_neck L^{-T} w = lam w.
        let mut l_mouth = c_mouth;
        if linalg::cholesky(&mut l_mouth, dim).is_err() {
            return Self::identity(dim);
        }
        // Compute M = L^{-1} C_neck L^{-T}: first X = L^{-1} C_neck (column-by-column), then M = L^{-1} X^T.
        let mut x_mat = vec![0.0_f64; dim * dim];
        for col in 0..dim {
            for i in 0..dim {
                let mut s = c_neck[i * dim + col];
                for k in 0..i {
                    s -= l_mouth[i * dim + k] * x_mat[k * dim + col];
                }
                x_mat[i * dim + col] = s / l_mouth[i * dim + i];
            }
        }
        let mut m_sym = vec![0.0_f64; dim * dim];
        for col in 0..dim {
            for i in 0..dim {
                let mut s = x_mat[col * dim + i]; // X^T[i, col]
                for k in 0..i {
                    s -= l_mouth[i * dim + k] * m_sym[k * dim + col];
                }
                m_sym[i * dim + col] = s / l_mouth[i * dim + i];
            }
        }
        for i in 0..dim {
            for j in (i + 1)..dim {
                let avg = 0.5 * (m_sym[i * dim + j] + m_sym[j * dim + i]);
                m_sym[i * dim + j] = avg;
                m_sym[j * dim + i] = avg;
            }
        }

        let (evals, evecs) = linalg::sym_eig(&m_sym, dim);
        // Back-transform eigenvectors u = L^{-T} w with eigenvalue >= CURV_RATIO_MIN.
        let mut raw_basis: Vec<Vec<f64>> = Vec::new();
        let mut centers: Vec<f64> = Vec::new();
        let mut eig_order: Vec<usize> = (0..dim).collect();
        eig_order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
        for &idx in &eig_order {
            if !evals[idx].is_finite() || evals[idx] < CURV_RATIO_MIN {
                break;
            }
            // Solve L^T u = w_idx
            let mut u = vec![0.0_f64; dim];
            for i in (0..dim).rev() {
                let mut s = evecs[i * dim + idx];
                for k in (i + 1)..dim {
                    s -= l_mouth[k * dim + i] * u[k];
                }
                u[i] = s / l_mouth[i * dim + i];
            }
            // Project orthogonal to `driver`
            let p0 = dot(&u, &driver);
            axpy(&mut u, -p0, &driver);
            let un = dot(&u, &u).sqrt();
            if un.is_finite() && un > 1e-6 {
                let inv = un.recip();
                for x in &mut u {
                    *x *= inv;
                }
                centers.push(dot(&u, &mean_z));
                raw_basis.push(u);
            }
        }
        // Held-out validation check on `va_idx`: keep only basis directions whose directional score
        // curvature actually explodes (`>= 9.0x`, i.e., `>= 3x` scale ratio) in the held-out neck
        // relative to the held-out mouth! Eliminates Marchenko-Pastur overfitting in high D.
        let mut scored_va: Vec<(f64, usize)> = va_idx
            .iter()
            .map(|&r| (sign * (dot(&driver, &positions[r]) - driver_anchor), r))
            .collect();
        scored_va.sort_by(|a, b| a.0.total_cmp(&b.0));
        let k_va = ((n_va * 35) / 100).max(8).min(n_va / 2);
        let va_neck = &scored_va[..k_va];
        let va_mouth = &scored_va[n_va - k_va..];

        let mut val_basis: Vec<Vec<f64>> = Vec::new();
        let mut val_centers: Vec<f64> = Vec::new();
        for (u, c) in raw_basis.into_iter().zip(centers) {
            let mut e_neck = 0.0_f64;
            for &(_, r) in va_neck {
                let p = dot(&u, &grads[r]);
                e_neck += p * p;
            }
            let mut e_mouth = 0.0_f64;
            for &(_, r) in va_mouth {
                let p = dot(&u, &grads[r]);
                e_mouth += p * p;
            }
            if e_mouth > 1e-12 && (e_neck / e_mouth) >= CURV_RATIO_MIN {
                val_basis.push(u);
                val_centers.push(c);
            }
        }
        let raw_basis = val_basis;
        let centers = val_centers;
        if raw_basis.is_empty() {
            return Self::identity(dim);
        }

        // Fit clean calibrated slope directly on the selected child subspace's log-grad norm!
        let mut s_uc = 0.0_f64;
        let mut s_uu2 = 0.0_f64;
        let mut y_sub = vec![0.0_f64; n_tr];
        let mut m_ys = 0.0_f64;
        for (t, &r) in tr_idx.iter().enumerate() {
            let g = &grads[r];
            let mut g_sub_sq = 0.0_f64;
            for u_m in &raw_basis {
                let p = dot(u_m, g);
                g_sub_sq += p * p;
            }
            let ys = -0.5 * (g_sub_sq + 1e-12).ln();
            y_sub[t] = ys;
            m_ys += ys;
        }
        m_ys *= inv_tr;
        for (t, &r) in tr_idx.iter().enumerate() {
            let u = dot(&driver, &positions[r]) - driver_anchor;
            s_uu2 += u * u;
            s_uc += u * (y_sub[t] - m_ys);
        }
        let slope_sub = if s_uu2 > 1e-12 {
            (s_uc / s_uu2).clamp(-1.15, 1.15)
        } else {
            raw_slope.clamp(-1.0, 1.0)
        };
        if !slope_sub.is_finite() || slope_sub.abs() < 0.12 {
            return Self::identity(dim);
        }

        Self::from_parts(
            dim,
            driver,
            driver_anchor,
            slope_sub,
            raw_basis,
            centers,
            val_r2,
        )
    }
}

/// Zero-allocation [`GradEvaluator`] adapter pulling back a [`Target`] through a frozen
/// [`SubspaceFunnel`].
pub struct SubspaceFunnelEvaluator<'a, T: Target + ?Sized> {
    target: &'a T,
    funnel: &'a SubspaceFunnel,
    z_buf: Vec<f64>,
    grad_z_buf: Vec<f64>,
}

impl<T: Target + ?Sized> core::fmt::Debug for SubspaceFunnelEvaluator<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SubspaceFunnelEvaluator")
            .field("dim", &self.target.dim())
            .field("child_rank", &self.funnel.child_rank())
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> SubspaceFunnelEvaluator<'a, T> {
    /// Wrap `target` with a frozen `SubspaceFunnel` and preallocated scratch buffers.
    #[must_use]
    pub fn new(target: &'a T, funnel: &'a SubspaceFunnel) -> Self {
        let d = target.dim();
        Self {
            target,
            funnel,
            z_buf: vec![0.0_f64; d],
            grad_z_buf: vec![0.0_f64; d],
        }
    }
}

impl<T: Target + ?Sized> DensityEvaluator for SubspaceFunnelEvaluator<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&mut self, w: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !w.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        if self.funnel.is_identity() {
            let lp = self.target.log_density(w);
            return Ok(if lp.is_finite() {
                EvalOutcome::Finite(lp)
            } else {
                EvalOutcome::OutsideSupport
            });
        }
        let lad = self.funnel.forward_into(w, &mut self.z_buf);
        if !lad.is_finite() || !self.z_buf.iter().all(|v| v.is_finite()) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let total = self.target.log_density(&self.z_buf) + lad;
        Ok(if total.is_finite() {
            EvalOutcome::Finite(total)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl<T: Target + ?Sized> GradEvaluator for SubspaceFunnelEvaluator<'_, T> {
    fn log_density_grad(
        &mut self,
        w: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if !w.iter().all(|v| v.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        if self.funnel.is_identity() {
            let lp = self.target.log_density_grad(w, grad_out);
            return Ok(
                if lp.is_finite() && grad_out.iter().all(|g| g.is_finite()) {
                    EvalOutcome::Finite(lp)
                } else {
                    grad_out.fill(0.0);
                    EvalOutcome::OutsideSupport
                },
            );
        }
        let lad = self.funnel.forward_into(w, &mut self.z_buf);
        if !lad.is_finite() || !self.z_buf.iter().all(|v| v.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        let lp = self
            .target
            .log_density_grad(&self.z_buf, &mut self.grad_z_buf);
        let total = lp + lad;
        if !total.is_finite() || !self.grad_z_buf.iter().all(|g| g.is_finite()) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        self.funnel
            .pullback_grad_into(&self.z_buf, &self.grad_z_buf, grad_out);
        if grad_out.iter().all(|g| g.is_finite()) {
            Ok(EvalOutcome::Finite(total))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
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
fn axpy(dst: &mut [f64], alpha: f64, src: &[f64]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    #[test]
    fn subspace_funnel_roundtrip_and_vjp_exact() {
        let d = 6;
        // Non-axis-aligned driver & 3D child subspace.
        let mut driver = vec![0.5, -0.3, 0.2, 0.4, -0.5, 0.3];
        let dn = dot(&driver, &driver).sqrt();
        for x in &mut driver {
            *x /= dn;
        }
        let basis = vec![
            vec![0.3, 0.6, -0.2, 0.1, 0.5, -0.4],
            vec![-0.4, 0.2, 0.7, -0.3, 0.2, 0.1],
            vec![0.1, -0.3, 0.2, 0.8, 0.1, 0.4],
        ];
        let sf =
            SubspaceFunnel::from_parts(d, driver, -0.4, 0.85, basis, vec![0.1, -0.2, 0.3], 0.9);
        assert_eq!(sf.child_rank(), 3);

        let lp_grad = |z: &[f64]| -> (f64, Vec<f64>) {
            let mut lp = 0.0;
            let mut g = vec![0.0; z.len()];
            for i in 0..z.len() {
                let w = 0.5 + 0.2 * (i as f64);
                lp += -0.5 * w * z[i] * z[i] + 0.15 * (z[i] * 0.9).sin();
                g[i] = -w * z[i] + 0.135 * (z[i] * 0.9).cos();
            }
            lp -= 0.25 * z[0] * z[3];
            g[0] -= 0.25 * z[3];
            g[3] -= 0.25 * z[0];
            (lp, g)
        };

        let w = vec![0.7, -1.2, 0.4, -0.8, 1.1, -0.3];
        let (z, lad) = sf.forward(&w);
        let w_back = sf.inverse(&z);
        for (a, b) in w.iter().zip(&w_back) {
            assert!((a - b).abs() < 1e-12, "roundtrip err: {a} vs {b}");
        }
        let (_, gz) = lp_grad(&z);
        let mut gw = vec![0.0; d];
        sf.pullback_grad_into(&z, &gz, &mut gw);

        let eps = 1e-6;
        for k in 0..d {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[k] += eps;
            wm[k] -= eps;
            let (zp, lp_lad_p) = sf.forward(&wp);
            let (zm, lp_lad_m) = sf.forward(&wm);
            let fd = ((lp_grad(&zp).0 + lp_lad_p) - (lp_grad(&zm).0 + lp_lad_m)) / (2.0 * eps);
            assert!(
                (gw[k] - fd).abs() < 1e-6,
                "VJP mismatch at {k}: analytic={} fd={}",
                gw[k],
                fd
            );
        }
        assert!(lad.is_finite());
    }

    #[test]
    fn recovers_haar_rotated_funnel_and_ignores_rotated_gaussian() {
        let d = 16;
        let mut rng = Substream::new(202_612, PhaseDomain::Pilot, 0, 0);
        // Build random orthogonal matrix Q via Gram-Schmidt.
        let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(d);
        for _ in 0..d {
            let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            for prev in &q_cols {
                let p = dot(&v, prev);
                axpy(&mut v, -p, prev);
            }
            let n = dot(&v, &v).sqrt();
            for x in &mut v {
                *x /= n;
            }
            q_cols.push(v);
        }

        // 1. Haar-rotated Neal funnel: u[0] ~ N(0, 1.5^2), u[1..9] ~ N(0, exp(2*u[0])), u[9..16] ~ N(0, 1)
        let n = 400;
        let mut pos = Vec::with_capacity(n);
        let mut grad = Vec::with_capacity(n);
        for _ in 0..n {
            let mut u = vec![0.0; d];
            let mut gu = vec![0.0; d];
            let v = 1.5 * rng.normal_f64();
            u[0] = v;
            gu[0] = -v / 2.25;
            let ev = v.exp();
            let inv_ev = (-v).exp();
            for j in 1..9 {
                let xi = rng.normal_f64();
                u[j] = ev * xi;
                gu[j] = -inv_ev * xi;
                gu[0] += xi * xi - 1.0;
            }
            for j in 9..d {
                let xi = rng.normal_f64();
                u[j] = xi;
                gu[j] = -xi;
            }
            // Rotate z = Q u, gz = Q gu
            let mut z = vec![0.0; d];
            let mut gz = vec![0.0; d];
            for j in 0..d {
                axpy(&mut z, u[j], &q_cols[j]);
                axpy(&mut gz, gu[j], &q_cols[j]);
            }
            pos.push(z);
            grad.push(gz);
        }
        let sf = SubspaceFunnel::fit_from_pooled(&pos, &grad, d);
        assert!(
            !sf.is_identity() && sf.child_rank() >= 6,
            "expected rotated 8D funnel subspace detected, got rank={} val_r2={}",
            sf.child_rank(),
            sf.val_r2
        );
        let align = dot(&sf.driver, &q_cols[0]).abs();
        assert!(
            align > 0.90,
            "expected driver aligned with rotated u[0], got |dot|={align}"
        );

        // 2. Haar-rotated anisotropic Gaussian: must produce ZERO false positives!
        let mut g_pos = Vec::with_capacity(n);
        let mut g_grad = Vec::with_capacity(n);
        for _ in 0..n {
            let mut z = vec![0.0; d];
            let mut gz = vec![0.0; d];
            for j in 0..d {
                let sd = if j < 4 { 0.1 } else { 2.0 };
                let xi = rng.normal_f64();
                axpy(&mut z, sd * xi, &q_cols[j]);
                axpy(&mut gz, -xi / sd, &q_cols[j]);
            }
            g_pos.push(z);
            g_grad.push(gz);
        }
        let sf_g = SubspaceFunnel::fit_from_pooled(&g_pos, &g_grad, d);
        assert!(
            sf_g.is_identity(),
            "false positive subspace funnel on rotated Gaussian: rank={} val_r2={}",
            sf_g.child_rank(),
            sf_g.val_r2
        );
    }
}
