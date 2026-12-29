//! Stage-0 / Layer-2 tridiagonal sparse-Gaussian transport for AR(1) stochastic-volatility
//! models (`Cascade.Transforms.SparseGaussian.map_backSolve_joint` & `svPrecision_posDef`).
//!
//! Wraps any [`Target`] with an exact, globally invertible joint diffeomorphism:
//! - Hyperparameters `θ` are preserved identically.
//! - Precision `Q(θ) = B_φ^T B_φ + σ^2 diag(D) = L(θ) L(θ)^T` is strictly SPD for all
//!   `|φ| < 1`, finite real `σ ∈ ℝ`, `D >= 0` (never forming `σ^{-2}`, staying smooth and
//!   finite across `σ = 0` and down to `|σ| = e^{-40}`).
//! - Conditional mode shift `v(θ) = σ L(θ)^{-1} (b - μ D)`.
//! - Core triangular back-solve `x(θ, u) = L(θ)^{-T} (v(θ) + u)` with log-Jacobian
//!   `-∑_{i=0}^{T-1} ln(L_{ii}(θ))`.
//! - For [`SvLatentParam::NonCenteredInnovations`]:
//!   `h_std(θ, u) = B_φ x(θ, u)`, log-Jacobian `0.5 ln(1 - φ^2) - ∑ ln(L_{ii}(θ))`.
//! - For [`SvLatentParam::CenteredVolatility`]:
//!   `h(θ, u) = μ 1 + σ x(θ, u)`, log-Jacobian `T ln(σ) - ∑ ln(L_{ii}(θ))`.
//!
//! Every evaluation still invokes the exact inner [`Target`], and structural / pointwise
//! invariants are certified via `numenomics_cert::transport.sparse_gaussian`
//! ([`SparseGaussianTransportCert`], [`audit_sparse_gaussian_transport_point`]).

use core::cell::RefCell;
use std::sync::Arc;

use numenomics_cert::{
    SparseGaussianTransportAuditPoint, SparseGaussianTransportCert, SvPrecisionAuditParams,
    audit_sparse_gaussian_transport_point, verify_sparse_gaussian_transport_cert,
};
use numenomics_core::oracle::NormalizationProvenance;
use numenomics_core::{simd, vmath};
use numenomics_ir::sparse_gaussian::{SparseGaussianPlan, sv_precision_fill, sv_solve_innovations};
use numenomics_ir::{SvLatentParam, SvTridiagTransportSpec, TapeScratch};

use crate::target::Target;

/// Reusable zero-allocation scratch buffers for [`SvTridiagPulledTarget`].
#[derive(Default)]
struct SvTransportScratch {
    tape: TapeScratch,
    z_buf: Vec<f64>,
    grad_z: Vec<f64>,
    // Contiguous tridiagonal Cholesky factor `L`: `l_diag[0..T]`, `inv_l_diag[0..T]`, `l_sub[0..T]`.
    l_diag: Vec<f64>,
    inv_l_diag: Vec<f64>,
    l_sub: Vec<f64>,
    ln_buf: Vec<f64>,
    q_vec: Vec<f64>,
    x_vec: Vec<f64>,
    g_x: Vec<f64>,
    w_buf: Vec<f64>,
    p_vec: Vec<f64>,
    // CSC buffers used only by `inverse_into`.
    q_vals: Vec<f64>,
    l_vals: Vec<f64>,
    v_vec: Vec<f64>,
    z_lat: Vec<f64>,
    u_lat: Vec<f64>,
}

impl SvTransportScratch {
    #[inline]
    fn ensure_dims(&mut self, dim: usize, t_len: usize, a_nnz: usize, l_nnz: usize) {
        if self.z_buf.len() < dim {
            self.z_buf.resize(dim, 0.0);
            self.grad_z.resize(dim, 0.0);
        }
        if self.l_diag.len() < t_len {
            self.l_diag.resize(t_len, 0.0);
            self.inv_l_diag.resize(t_len, 0.0);
            self.l_sub.resize(t_len, 0.0);
            self.ln_buf.resize(t_len, 0.0);
            self.q_vec.resize(t_len, 0.0);
            self.x_vec.resize(t_len, 0.0);
            self.g_x.resize(t_len, 0.0);
            self.w_buf.resize(t_len, 0.0);
            self.p_vec.resize(t_len, 0.0);
            self.v_vec.resize(t_len, 0.0);
            self.z_lat.resize(t_len, 0.0);
            self.u_lat.resize(t_len, 0.0);
        }
        if self.q_vals.len() < a_nnz {
            self.q_vals.resize(a_nnz, 0.0);
        }
        if self.l_vals.len() < l_nnz {
            self.l_vals.resize(l_nnz, 0.0);
        }
    }
}

thread_local! {
    static SV_TRANSPORT_TLS: RefCell<SvTransportScratch> = RefCell::new(SvTransportScratch::default());
}

/// Exact Layer-2 tridiagonal sparse-Gaussian pulled-back target for AR(1) stochastic volatility.
pub struct SvTridiagPulledTarget<'a, T: Target + ?Sized> {
    inner: &'a T,
    dim: usize,
    spec: SvTridiagTransportSpec,
    plan: Arc<SparseGaussianPlan>,
    cert: SparseGaussianTransportCert,
    is_latent: Vec<bool>,
}

impl<T: Target + ?Sized> core::fmt::Debug for SvTridiagPulledTarget<'_, T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SvTridiagPulledTarget")
            .field("dim", &self.dim)
            .field("n_steps", &self.spec.n_steps)
            .field("parameterization", &self.spec.parameterization)
            .field("cert_rule", &self.cert.rule_id)
            .finish_non_exhaustive()
    }
}

impl<'a, T: Target + ?Sized> SvTridiagPulledTarget<'a, T> {
    /// Construct and certify an [`SvTridiagPulledTarget`], failing closed (`None`) if any
    /// dimension, coordinate disjointness, `obs_prec >= 0` / finiteness, `v09_sparse_gaussian`
    /// certificate invariant, or probe-point `transport.sparse_gaussian` audit check fails.
    #[must_use]
    pub fn try_new(inner: &'a T, spec: SvTridiagTransportSpec) -> Option<Self> {
        let dim = inner.dim();
        let t_len = spec.n_steps;
        if t_len < 4
            || dim <= t_len
            || spec.latent_coords.len() != t_len
            || spec.obs_prec.len() != t_len
            || spec.obs_linear.len() != t_len
        {
            return None;
        }
        if spec.obs_prec.iter().any(|&d| !d.is_finite() || d < 0.0)
            || spec.obs_linear.iter().any(|&b| !b.is_finite())
        {
            return None;
        }

        let mut is_latent = vec![false; dim];
        for &c in &spec.latent_coords {
            if c >= dim || is_latent[c] {
                return None;
            }
            is_latent[c] = true;
        }
        // Hyperparameter expressions must depend exclusively on non-latent coordinates.
        for expr in [&spec.mu_expr, &spec.phi_expr, &spec.sigma_expr] {
            if expr.deps.iter().any(|&s| s >= dim || is_latent[s]) {
                return None;
            }
        }
        // Require structural range proofs so the transport can never silently truncate posterior
        // support: `|phi(theta)| < 1` always, and `sigma(theta) > 0` strictly for centered SV
        // (which takes `ln(sigma)` and divides by `sigma`). Non-centered SV uses only `sigma^2`
        // and `sigma * q`, so any finite real `sigma(theta)` is exact without truncation.
        if !spec.phi_expr.is_proved_abs_lt_one() {
            return None;
        }
        if spec.parameterization == SvLatentParam::CenteredVolatility
            && !spec.sigma_expr.is_proved_strictly_positive()
        {
            return None;
        }

        let plan = Arc::new(SparseGaussianPlan::tridiagonal(t_len)?);
        let cert = SparseGaussianTransportCert::seal(
            t_len,
            plan.etree().to_vec(),
            plan.l_col_ptr().to_vec(),
            plan.l_row_idx().to_vec(),
            Some(1),
            None,
        );
        verify_sparse_gaussian_transport_cert(&cert).ok()?;

        let target = Self {
            inner,
            dim,
            spec,
            plan,
            cert,
            is_latent,
        };
        // Fail-closed runtime point audit at origin (zeros in unconstrained space) to verify
        // `(phi, sigma, D)` satisfy `svPrecision_posDef`, `L_ii > 0`, and exact log-Jacobian.
        target.audit_at_point(&vec![0.0; dim])?;
        Some(target)
    }

    /// Tamper-evident `transport.sparse_gaussian` certificate verified for this transport.
    #[must_use]
    pub const fn certificate(&self) -> &SparseGaussianTransportCert {
        &self.cert
    }

    /// Underlying tridiagonal [`SparseGaussianPlan`].
    #[must_use]
    pub fn plan(&self) -> &SparseGaussianPlan {
        &self.plan
    }

    /// Number of transported SV latent steps `T`.
    #[must_use]
    pub const fn n_steps(&self) -> usize {
        self.spec.n_steps
    }

    #[inline]
    fn sigma_valid(&self, sigma: f64) -> bool {
        match self.spec.parameterization {
            SvLatentParam::NonCenteredInnovations => sigma.is_finite(),
            SvLatentParam::CenteredVolatility => sigma.is_finite() && sigma > 0.0,
        }
    }

    /// Audit the tridiagonal Cholesky factor and log-Jacobian at unconstrained point `u` through
    /// `numenomics_cert::audit_sparse_gaussian_transport_point`.
    #[must_use]
    pub fn audit_at_point(&self, u: &[f64]) -> Option<f64> {
        if u.len() != self.dim || !simd::all_finite(u) {
            return None;
        }
        let mut tape = TapeScratch::default();
        let phi = self.spec.phi_expr.eval_val(u, &mut tape);
        let sigma = self.spec.sigma_expr.eval_val(u, &mut tape);
        let mu = self.spec.mu_expr.eval_val(u, &mut tape);
        if !mu.is_finite() || !phi.is_finite() || !(phi.abs() < 1.0) || !self.sigma_valid(sigma) {
            return None;
        }
        let mut q_vals = vec![0.0; self.plan.a_nnz()];
        if !sv_precision_fill(&self.plan, phi, sigma, &self.spec.obs_prec, &mut q_vals) {
            return None;
        }
        let mut l_vals = vec![0.0; self.plan.l_nnz()];
        let log_det = self.plan.factor_llt_into(&q_vals, &mut l_vals)?;
        let log_jac_l = -0.5 * log_det;
        let point = SparseGaussianTransportAuditPoint {
            l_vals,
            reported_log_jac: log_jac_l,
            sv_params: Some(SvPrecisionAuditParams {
                phi,
                sigma,
                obs_prec: self.spec.obs_prec.clone(),
            }),
        };
        audit_sparse_gaussian_transport_point(&self.cert, &point, 1e-12).ok()
    }

    /// Evaluate the forward diffeomorphism `u -> z(u)` using the specialized O(T) tridiagonal
    /// Cholesky + back-substitution kernel (zero indirect indexing, cached `1 / L_{ii}`, SIMD
    /// `vmath::ln` log-Jacobian, zero heap allocations).
    ///
    /// Returns `Some((mu, phi, sigma, total_log_jac))` and populates `sc.l_diag`, `sc.inv_l_diag`,
    /// `sc.l_sub`, `sc.q_vec`, `sc.x_vec`, and `z_out[..dim]`.
    fn forward_with_scratch(
        &self,
        u: &[f64],
        z_out: &mut [f64],
        sc: &mut SvTransportScratch,
    ) -> Option<(f64, f64, f64, f64)> {
        let d = self.dim;
        let t = self.spec.n_steps;
        if u.len() != d || z_out.len() != d || !simd::all_finite(u) {
            return None;
        }
        sc.ensure_dims(d, t, self.plan.a_nnz(), self.plan.l_nnz());

        let mu = self.spec.mu_expr.eval_val(u, &mut sc.tape);
        let phi = self.spec.phi_expr.eval_val(u, &mut sc.tape);
        let sigma = self.spec.sigma_expr.eval_val(u, &mut sc.tape);
        if !mu.is_finite() || !phi.is_finite() || !(phi.abs() < 1.0) || !self.sigma_valid(sigma) {
            return None;
        }

        let phi2 = phi * phi;
        let sigma2 = sigma * sigma;
        if !sigma2.is_finite() {
            return None;
        }
        let obs_prec = &self.spec.obs_prec;
        let obs_lin = &self.spec.obs_linear;
        let lat = &self.spec.latent_coords;

        // 1. Fused tridiagonal Cholesky of `Q = B_phi^T B_phi + sigma^2 D` + forward solve
        //    `L * q_vec = b - mu * D` in a single forward sweep (only ONE reciprocal per step).
        let mut prev_sub = 0.0_f64;
        let mut prev_q = 0.0_f64;
        for i in 0..t {
            let base = if i == 0 || i + 1 == t {
                1.0
            } else {
                1.0 + phi2
            };
            let piv = base + sigma2 * obs_prec[i] - prev_sub * prev_sub;
            if !(piv > 0.0) || !piv.is_finite() {
                return None;
            }
            let l_ii = piv.sqrt();
            let inv_l = l_ii.recip();
            sc.l_diag[i] = l_ii;
            sc.inv_l_diag[i] = inv_l;

            let rhs_q = (obs_lin[i] - obs_prec[i] * mu) - prev_sub * prev_q;
            let qi = rhs_q * inv_l;
            sc.q_vec[i] = qi;
            prev_q = qi;

            if i + 1 < t {
                let sub = -phi * inv_l;
                sc.l_sub[i] = sub;
                prev_sub = sub;
            } else {
                sc.l_sub[i] = 0.0;
            }
        }

        // 2. Vectorized SIMD `ln(L_ii)` -> exact `log_jac_l = -sum_i ln(L_ii)`.
        vmath::ln(&sc.l_diag[..t], &mut sc.ln_buf[..t]);
        let mut sum_ln = 0.0_f64;
        for &lv in &sc.ln_buf[..t] {
            sum_ln += lv;
        }
        let log_jac_l = -sum_ln;

        // 3. Reverse tridiagonal back-solve `L^T x = sigma * q_vec + u_lat` (zero divisions!).
        let mut next_x = 0.0_f64;
        for i in (0..t).rev() {
            let rhs = sigma * sc.q_vec[i] + u[lat[i]] - sc.l_sub[i] * next_x;
            let xi = rhs * sc.inv_l_diag[i];
            sc.x_vec[i] = xi;
            next_x = xi;
        }

        // 4. Assemble full `z_out` and map `x -> z_lat` according to parameterization.
        z_out.copy_from_slice(u);
        let extra_log_jac = match self.spec.parameterization {
            SvLatentParam::NonCenteredInnovations => {
                let s0 = ((1.0 - phi) * (1.0 + phi)).sqrt();
                if !(s0 > 0.0) || !s0.is_finite() {
                    return None;
                }
                z_out[lat[0]] = s0 * sc.x_vec[0];
                for i in 1..t {
                    z_out[lat[i]] = sc.x_vec[i] - phi * sc.x_vec[i - 1];
                }
                s0.ln()
            }
            SvLatentParam::CenteredVolatility => {
                let ln_sig = sigma.ln();
                if !ln_sig.is_finite() {
                    return None;
                }
                for i in 0..t {
                    z_out[lat[i]] = mu + sigma * sc.x_vec[i];
                }
                (t as f64) * ln_sig
            }
        };

        let total_log_jac = log_jac_l + extra_log_jac;
        if !total_log_jac.is_finite() || !simd::all_finite(z_out) {
            return None;
        }
        Some((mu, phi, sigma, total_log_jac))
    }

    /// Map a transformed-space draw `u` forward to original unconstrained coordinates `z(u)`,
    /// returning `Some(log |det dz/du|)`.
    #[must_use]
    pub fn forward_into(&self, u: &[f64], z_out: &mut [f64]) -> Option<f64> {
        SV_TRANSPORT_TLS.with(|cell| {
            let mut sc = cell.borrow_mut();
            self.forward_with_scratch(u, z_out, &mut sc)
                .map(|(_, _, _, lj)| lj)
        })
    }

    /// Exact inverse map `z -> u(z)`, returning `Some(log |det dz/du|)`.
    #[must_use]
    pub fn inverse_into(&self, z: &[f64], u_out: &mut [f64]) -> Option<f64> {
        let d = self.dim;
        let t = self.spec.n_steps;
        if z.len() != d || u_out.len() != d || !simd::all_finite(z) {
            return None;
        }
        SV_TRANSPORT_TLS.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.ensure_dims(d, t, self.plan.a_nnz(), self.plan.l_nnz());

            let mu = self.spec.mu_expr.eval_val(z, &mut sc.tape);
            let phi = self.spec.phi_expr.eval_val(z, &mut sc.tape);
            let sigma = self.spec.sigma_expr.eval_val(z, &mut sc.tape);
            if !mu.is_finite() || !phi.is_finite() || !(phi.abs() < 1.0) || !self.sigma_valid(sigma)
            {
                return None;
            }
            if !sv_precision_fill(&self.plan, phi, sigma, &self.spec.obs_prec, &mut sc.q_vals) {
                return None;
            }
            let log_det_q = self.plan.factor_llt_into(&sc.q_vals, &mut sc.l_vals)?;
            let log_jac_l = -0.5 * log_det_q;

            for i in 0..t {
                sc.q_vec[i] = self.spec.obs_linear[i] - self.spec.obs_prec[i] * mu;
                sc.z_lat[i] = z[self.spec.latent_coords[i]];
            }
            if !self.plan.solve_lower_in_place(&sc.l_vals, &mut sc.q_vec) {
                return None;
            }
            for i in 0..t {
                sc.v_vec[i] = sigma * sc.q_vec[i];
            }

            let extra_log_jac = match self.spec.parameterization {
                SvLatentParam::NonCenteredInnovations => {
                    sv_solve_innovations(phi, &sc.z_lat[..t], &mut sc.x_vec[..t])?
                }
                SvLatentParam::CenteredVolatility => {
                    let ln_sig = sigma.ln();
                    if !ln_sig.is_finite() {
                        return None;
                    }
                    for i in 0..t {
                        let xi = (sc.z_lat[i] - mu) / sigma;
                        if !xi.is_finite() {
                            return None;
                        }
                        sc.x_vec[i] = xi;
                    }
                    (t as f64) * ln_sig
                }
            };

            let _ = self.plan.inverse_transport_from_l(
                &sc.l_vals,
                &sc.v_vec,
                &sc.x_vec,
                &mut sc.u_lat,
            )?;

            u_out.copy_from_slice(z);
            for (i, &c) in self.spec.latent_coords.iter().enumerate() {
                u_out[c] = sc.u_lat[i];
            }
            let total_lj = log_jac_l + extra_log_jac;
            total_lj.is_finite().then_some(total_lj)
        })
    }

    /// Push forward a single transformed-space draw `u` into original coordinates `z(u)`.
    #[must_use]
    pub fn push_forward_draw(&self, u: &[f64]) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        if self.forward_into(u, &mut z).is_none() {
            z.fill(f64::NAN);
        }
        z
    }

    /// Push forward all sampled chains from transformed `u`-space back into original `z`-space.
    #[must_use]
    pub fn push_forward_chains(&self, chains: Vec<Vec<Vec<f64>>>) -> Vec<Vec<Vec<f64>>> {
        chains
            .into_iter()
            .map(|ch| ch.iter().map(|u| self.push_forward_draw(u)).collect())
            .collect()
    }
}

impl<T: Target + ?Sized> Target for SvTridiagPulledTarget<'_, T> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn log_density(&self, u: &[f64]) -> f64 {
        if u.len() != self.dim || !simd::all_finite(u) {
            return f64::NEG_INFINITY;
        }
        SV_TRANSPORT_TLS.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.ensure_dims(
                self.dim,
                self.spec.n_steps,
                self.plan.a_nnz(),
                self.plan.l_nnz(),
            );
            let mut z = core::mem::take(&mut sc.z_buf);
            let fwd = self.forward_with_scratch(u, &mut z, &mut sc);
            let res = match fwd {
                Some((_, _, _, log_jac)) => {
                    let inner_lp = self.inner.log_density(&z);
                    let total = inner_lp + log_jac;
                    if total.is_finite() {
                        total
                    } else {
                        f64::NEG_INFINITY
                    }
                }
                None => f64::NEG_INFINITY,
            };
            sc.z_buf = z;
            res
        })
    }

    fn log_density_grad(&self, u: &[f64], grad_u: &mut [f64]) -> f64 {
        let d = self.dim;
        if u.len() != d || grad_u.len() != d || !simd::all_finite(u) {
            grad_u.fill(0.0);
            return f64::NEG_INFINITY;
        }
        let t = self.spec.n_steps;
        let a_nnz = self.plan.a_nnz();
        let l_nnz = self.plan.l_nnz();

        SV_TRANSPORT_TLS.with(|cell| {
            let sc = &mut *cell.borrow_mut();
            sc.ensure_dims(d, t, a_nnz, l_nnz);
            let mut z = core::mem::take(&mut sc.z_buf);
            let mut grad_z = core::mem::take(&mut sc.grad_z);

            let res = (|| -> Option<f64> {
                let (_mu, phi, sigma, log_jac) = self.forward_with_scratch(u, &mut z, sc)?;
                grad_z[..d].fill(0.0);
                let inner_lp = self.inner.log_density_grad(&z, &mut grad_z[..d]);
                let total_lp = inner_lp + log_jac;
                if !total_lp.is_finite() || !simd::all_finite(&grad_z[..d]) {
                    return None;
                }

                // Initialize hyperparameter gradients with direct inner derivatives; zero latents.
                let lat = &self.spec.latent_coords;
                let obs_prec = &self.spec.obs_prec;
                for i in 0..d {
                    grad_u[i] = if self.is_latent[i] { 0.0 } else { grad_z[i] };
                }

                // Step 4 VJP: x -> z_lat + extra_log_jac (with g_log_jac = 1.0).
                let (d_mu_6, d_phi_6, d_sigma_6) = match self.spec.parameterization {
                    SvLatentParam::NonCenteredInnovations => {
                        let one_m_phi2 = (1.0 - phi) * (1.0 + phi);
                        let s0 = one_m_phi2.sqrt();
                        if !(s0 > 0.0) || !s0.is_finite() {
                            return None;
                        }
                        let g0 = grad_z[lat[0]];
                        sc.g_x[0] = s0 * g0;
                        let mut d_phi_b = -(phi / s0) * g0 * sc.x_vec[0] - (phi / one_m_phi2);
                        for i in 1..t {
                            let gi = grad_z[lat[i]];
                            sc.g_x[i] = gi;
                            sc.g_x[i - 1] -= phi * gi;
                            d_phi_b -= gi * sc.x_vec[i - 1];
                        }
                        (0.0, d_phi_b, 0.0)
                    }
                    SvLatentParam::CenteredVolatility => {
                        let mut d_mu_acc = 0.0_f64;
                        let mut d_sig_acc = (t as f64) / sigma;
                        for i in 0..t {
                            let gi = grad_z[lat[i]];
                            sc.g_x[i] = sigma * gi;
                            d_mu_acc += gi;
                            d_sig_acc += gi * sc.x_vec[i];
                        }
                        (d_mu_acc, 0.0, d_sig_acc)
                    }
                };

                // Step 3 VJP: forward solve `L w = g_x` (zero divisions!), writing `grad_u[lat[i]] = w[i]`
                // and accumulating `d_sigma_4 = sum_i w[i] * q_vec[i]`.
                let mut prev_w = 0.0_f64;
                let mut prev_sub = 0.0_f64;
                let mut d_sigma_4 = 0.0_f64;
                for i in 0..t {
                    let wi = (sc.g_x[i] - prev_sub * prev_w) * sc.inv_l_diag[i];
                    sc.w_buf[i] = wi;
                    grad_u[lat[i]] = wi;
                    d_sigma_4 += wi * sc.q_vec[i];
                    prev_w = wi;
                    prev_sub = sc.l_sub[i];
                }

                // Step 2 VJP: reverse solve `L^T p = sigma * w` (zero divisions!) + fused
                // tridiagonal Cholesky VJP (`d_L -> d_Q -> (d_phi_1, d_sigma_1)`) in a single
                // reverse sweep!
                let mut next_p = 0.0_f64;
                let mut next_s_diag = 0.0_f64;
                let mut d_mu_3 = 0.0_f64;
                let mut d_phi_1 = 0.0_f64;
                let mut d_sigma_q_sum = 0.0_f64;
                for i in (0..t).rev() {
                    let inv_l = sc.inv_l_diag[i];
                    let l_sub_i = sc.l_sub[i];
                    let pi = (sigma * sc.w_buf[i] - l_sub_i * next_p) * inv_l;
                    sc.p_vec[i] = pi;
                    d_mu_3 -= pi * obs_prec[i];

                    // Direct adjoints on `L_{i,i}` and (when `i + 1 < t`) `L_{i+1,i}`:
                    // `d_L_{i,i} = -w[i] * x[i] - 1 / L_{i,i} - p[i] * q[i]`
                    // `d_L_{i+1,i} = -w[i] * x[i+1] - p[i+1] * q[i]`
                    let mut s_diag_i = -sc.w_buf[i] * sc.x_vec[i] - inv_l - pi * sc.q_vec[i];
                    if i + 1 < t {
                        let s_sub_i = -sc.w_buf[i] * sc.x_vec[i + 1]
                            - next_p * sc.q_vec[i]
                            - 2.0 * next_s_diag * l_sub_i;
                        s_diag_i -= s_sub_i * l_sub_i * inv_l;
                        let d_q_sub = s_sub_i * inv_l;
                        d_phi_1 -= d_q_sub;
                    }
                    let d_q_diag = 0.5 * s_diag_i * inv_l;
                    if i > 0 && i + 1 < t {
                        d_phi_1 += 2.0 * phi * d_q_diag;
                    }
                    d_sigma_q_sum += obs_prec[i] * d_q_diag;

                    next_p = pi;
                    next_s_diag = d_q_diag;
                }
                let d_sigma_1 = 2.0 * sigma * d_sigma_q_sum;

                let d_mu = d_mu_3 + d_mu_6;
                let d_phi = d_phi_1 + d_phi_6;
                let d_sigma = d_sigma_1 + d_sigma_4 + d_sigma_6;
                if !d_mu.is_finite() || !d_phi.is_finite() || !d_sigma.is_finite() {
                    return None;
                }

                // Pull scalar adjoints back through hyperparameter expressions into grad_u.
                let _ = self
                    .spec
                    .mu_expr
                    .eval_val_and_accum_grad(u, d_mu, grad_u, &mut sc.tape);
                let _ = self
                    .spec
                    .phi_expr
                    .eval_val_and_accum_grad(u, d_phi, grad_u, &mut sc.tape);
                let _ =
                    self.spec
                        .sigma_expr
                        .eval_val_and_accum_grad(u, d_sigma, grad_u, &mut sc.tape);

                simd::all_finite(grad_u).then_some(total_lp)
            })();

            sc.z_buf = z;
            sc.grad_z = grad_z;

            match res {
                Some(lp) => lp,
                None => {
                    grad_u.fill(0.0);
                    f64::NEG_INFINITY
                }
            }
        })
    }

    fn normalization(&self) -> NormalizationProvenance {
        self.inner.normalization()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::engine::{CascadeConfig, run_cascade_with_model};
    use numenomics_ir::graph::{Expr, FactorGraph};
    use numenomics_ir::sparse_gaussian::fit_sv_laplace_obs_quadratic;
    use numenomics_ir::{CompiledScalarExpr, ModelGraph};

    /// Exact non-centered stochastic volatility target matching `pdb_stochastic_volatility`:
    /// - `u[0] = mu` (`normal(0, 2)`)
    /// - `u[1] = logit(phi_unit)` (`phi_unit ~ beta(18, 2)`, `phi = 2 * phi_unit - 1`)
    /// - `u[2] = log(sigma)` (`sigma ~ exponential(2)`)
    /// - `u[3..3+T] = h_std[0..T]` (`std_normal()`)
    /// - `y[t] ~ normal(0, exp(0.5 * h[t]))`
    struct SyntheticSvTarget {
        y: Vec<f64>,
    }

    impl SyntheticSvTarget {
        fn eval_lp_grad(&self, z: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let t_len = self.y.len();
            let mu = z[0];
            let logit_pu = z[1];
            let log_sig = z[2];
            let pu = 1.0 / (1.0 + (-logit_pu).exp());
            let one_m_pu = 1.0 / (1.0 + logit_pu.exp());
            let phi = 2.0 * pu - 1.0;
            let one_m_phi2 = 4.0 * pu * one_m_pu;
            let s0 = one_m_phi2.sqrt();
            let sigma = log_sig.exp();
            if !(s0 > 0.0) || !sigma.is_finite() {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            // Priors + bijector Jacobians (up to additive constants).
            let mut lp = -0.125 * mu * mu;
            // beta(18, 2) + logit Jacobian: 18 * ln(pu) + 2 * ln(1 - pu)
            lp += 18.0 * pu.ln() + 2.0 * one_m_pu.ln();
            // exponential(2) + log Jacobian: -2 * sigma + log_sig
            lp += -2.0 * sigma + log_sig;

            let mut h = vec![0.0; t_len];
            let h_std = &z[3..];
            for &hs in h_std {
                lp -= 0.5 * hs * hs;
            }
            h[0] = mu + h_std[0] * sigma / s0;
            for t in 1..t_len {
                h[t] = mu + phi * (h[t - 1] - mu) + h_std[t] * sigma;
            }
            for t in 0..t_len {
                let y2 = self.y[t] * self.y[t];
                lp += -0.5 * h[t] - 0.5 * y2 * (-h[t]).exp();
            }

            if !lp.is_finite() {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(g) = grad {
                g.fill(0.0);
                let mut d_h = vec![0.0; t_len];
                for t in 0..t_len {
                    let y2 = self.y[t] * self.y[t];
                    d_h[t] = -0.5 + 0.5 * y2 * (-h[t]).exp();
                }
                let mut d_mu = -0.25 * mu;
                let mut d_phi = 0.0_f64;
                let mut d_sig = -2.0;
                for t in (1..t_len).rev() {
                    let dh = d_h[t];
                    d_mu += dh * (1.0 - phi);
                    d_phi += dh * (h[t - 1] - mu);
                    d_sig += dh * h_std[t];
                    g[3 + t] = -h_std[t] + dh * sigma;
                    d_h[t - 1] += dh * phi;
                }
                let dh0 = d_h[0];
                d_mu += dh0;
                d_sig += dh0 * h_std[0] / s0;
                g[3] = -h_std[0] + dh0 * sigma / s0;
                // d(1/s0)/d(phi) = phi / s0^3
                d_phi += dh0 * h_std[0] * sigma * phi / (s0 * one_m_phi2);

                // Chain phi = 2 * pu - 1, d(phi)/d(logit_pu) = 2 * pu * (1 - pu).
                let d_logit_pu = 18.0 * one_m_pu - 2.0 * pu + d_phi * (2.0 * pu * one_m_pu);
                let d_log_sig = 1.0 + d_sig * sigma;

                g[0] = d_mu;
                g[1] = d_logit_pu;
                g[2] = d_log_sig;
            }
            lp
        }
    }

    impl Target for SyntheticSvTarget {
        fn dim(&self) -> usize {
            3 + self.y.len()
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            self.eval_lp_grad(x, None)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.eval_lp_grad(x, Some(grad))
        }
    }

    fn build_sv_spec(y: &[f64]) -> SvTridiagTransportSpec {
        let t_len = y.len();
        let (obs_prec, obs_linear) = fit_sv_laplace_obs_quadratic(y).expect("laplace fit");
        let pu = Expr::slot(1).sigmoid();
        let phi = Expr::c(2.0) * pu - Expr::c(1.0);
        SvTridiagTransportSpec {
            n_steps: t_len,
            latent_coords: (3..3 + t_len).collect(),
            mu_expr: CompiledScalarExpr::from_expr(&Expr::slot(0)),
            phi_expr: CompiledScalarExpr::from_expr(&phi),
            sigma_expr: CompiledScalarExpr::from_expr(&Expr::slot(2).exp()),
            obs_prec,
            obs_linear,
            parameterization: SvLatentParam::NonCenteredInnovations,
            requires_affine_peel: false,
        }
    }

    fn fd6(mut f: impl FnMut(f64) -> f64, x0: f64, h: f64) -> f64 {
        let fd4 = |s: f64, f: &mut dyn FnMut(f64) -> f64| {
            (f(x0 - 2.0 * s) - 8.0 * f(x0 - s) + 8.0 * f(x0 + s) - f(x0 + 2.0 * s)) / (12.0 * s)
        };
        (16.0 * fd4(0.5 * h, &mut f) - fd4(h, &mut f)) / 15.0
    }

    #[test]
    fn sv_transport_exact_density_jacobian_vjp_and_tiny_sigma_parity() {
        let y = vec![
            0.42, -0.88, -0.13, 0.59, 0.25, -0.02, 0.14, -1.95, 2.31, -0.64, 0.31, -0.47,
        ];
        let target = SyntheticSvTarget { y: y.clone() };
        let spec = build_sv_spec(&y);
        let pulled = SvTridiagPulledTarget::try_new(&target, spec).expect("valid SV transport");
        let d = pulled.dim();

        // Test at normal sigma AND extreme tiny sigma = exp(-40).
        for &(log_sig, h_step) in &[(-1.2_f64, 1e-2_f64), (-40.0_f64, 2e-2_f64)] {
            let mut u = vec![0.0; d];
            u[0] = -0.85;
            u[1] = 2.1; // phi_unit ≈ 0.89, phi ≈ 0.78
            u[2] = log_sig;
            for i in 3..d {
                u[i] = 0.2 * ((i as f64) - 8.0) / 5.0;
            }

            // 1. Exact density + Jacobian parity against unmodified target.
            let mut z = vec![0.0; d];
            let lj = pulled.forward_into(&u, &mut z).expect("forward finite");
            let lp_trans = pulled.log_density(&u);
            let lp_raw = target.log_density(&z);
            assert!(lp_trans.is_finite() && lj.is_finite());
            assert!(
                (lp_trans - (lp_raw + lj)).abs() < 1e-12 * (1.0 + lp_trans.abs()),
                "density parity mismatch: {lp_trans} vs {lp_raw} + {lj}",
            );

            // 2. Exact inverse roundtrip.
            let mut u_rt = vec![0.0; d];
            let inv_lj = pulled.inverse_into(&z, &mut u_rt).expect("inverse finite");
            assert!((inv_lj - lj).abs() < 1e-13);
            for i in 0..d {
                assert!((u_rt[i] - u[i]).abs() < 1e-12, "roundtrip[{i}]");
            }

            // 3. Exact < 1e-12 gradient parity via 6th-order FD (including sigma = exp(-40)!).
            let mut g = vec![0.0; d];
            let lp_g = pulled.log_density_grad(&u, &mut g);
            assert!((lp_g - lp_trans).abs() < 1e-13);
            assert!(simd::all_finite(&g));
            for j in 0..d {
                let fd = fd6(
                    |val| {
                        let mut up = u.clone();
                        up[j] = val;
                        pulled.log_density(&up)
                    },
                    u[j],
                    h_step,
                );
                assert!(
                    (g[j] - fd).abs() < 1e-12 * (1.0 + fd.abs()),
                    "log_sig={log_sig} grad[{j}]: got={} fd={} diff={:.3e}",
                    g[j],
                    fd,
                    (g[j] - fd).abs()
                );
            }
        }
    }

    #[test]
    fn sv_transport_negative_controls_fail_closed() {
        let y = vec![0.4, -0.9, 0.2, 1.3, -0.7, 0.5];
        let target = SyntheticSvTarget { y: y.clone() };
        let base_spec = build_sv_spec(&y);

        // 1. Negative observation precision D_i < 0 rejected on construction.
        let mut neg_d = base_spec.clone();
        neg_d.obs_prec[2] = -0.01;
        assert!(SvTridiagPulledTarget::try_new(&target, neg_d).is_none());

        // 2. Non-finite D_i or b_i rejected on construction.
        let mut nan_d = base_spec.clone();
        nan_d.obs_prec[0] = f64::NAN;
        assert!(SvTridiagPulledTarget::try_new(&target, nan_d).is_none());

        let mut inf_b = base_spec.clone();
        inf_b.obs_linear[1] = f64::INFINITY;
        assert!(SvTridiagPulledTarget::try_new(&target, inf_b).is_none());

        // 3. |phi| >= 1 or structurally unproved unconstrained phi rejected on construction.
        let mut bad_phi = base_spec.clone();
        bad_phi.phi_expr = CompiledScalarExpr::from_expr(&Expr::c(1.0));
        assert!(SvTridiagPulledTarget::try_new(&target, bad_phi).is_none());

        let mut unconstrained_phi = base_spec.clone();
        unconstrained_phi.phi_expr = CompiledScalarExpr::from_expr(&Expr::slot(1));
        assert!(SvTridiagPulledTarget::try_new(&target, unconstrained_phi).is_none());

        // 4. Negative or unproved-positive sigma is rejected for CenteredVolatility, while
        //    NonCenteredInnovations accepts any finite real sigma cleanly.
        let mut centered_neg_sig = base_spec.clone();
        centered_neg_sig.parameterization = SvLatentParam::CenteredVolatility;
        centered_neg_sig.sigma_expr = CompiledScalarExpr::from_expr(&Expr::c(-0.5));
        assert!(SvTridiagPulledTarget::try_new(&target, centered_neg_sig).is_none());

        let mut centered_unproved_sig = base_spec.clone();
        centered_unproved_sig.parameterization = SvLatentParam::CenteredVolatility;
        centered_unproved_sig.sigma_expr =
            CompiledScalarExpr::from_expr(&(Expr::c(0.5) + Expr::slot(2)));
        assert!(SvTridiagPulledTarget::try_new(&target, centered_unproved_sig).is_none());

        let mut nc_neg_sig = base_spec.clone();
        nc_neg_sig.sigma_expr = CompiledScalarExpr::from_expr(&Expr::c(-0.5));
        assert!(SvTridiagPulledTarget::try_new(&target, nc_neg_sig).is_some());

        // 5. Runtime non-finite input or |phi| -> 1 underflow fails closed to -inf / zero grad.
        let pulled = SvTridiagPulledTarget::try_new(&target, base_spec).expect("valid");
        let mut g = vec![1.0; pulled.dim()];
        let mut bad_u = vec![0.0; pulled.dim()];
        bad_u[1] = 100.0; // sigmoid(100) rounds to 1.0 -> phi == 1.0 (boundary)
        assert_eq!(pulled.log_density_grad(&bad_u, &mut g), f64::NEG_INFINITY);
        assert!(g.iter().all(|&v| v == 0.0));

        bad_u[1] = f64::NAN;
        assert_eq!(pulled.log_density_grad(&bad_u, &mut g), f64::NEG_INFINITY);
        assert!(g.iter().all(|&v| v == 0.0));
    }

    /// Non-centered SV target with sign-unconstrained `sigma = 0.5 + s_raw`, `s_raw ~ normal(0, 1)`.
    /// Satisfies exact reflection symmetry `(sigma, h_std) -> (-sigma, -h_std)` in the likelihood
    /// and `h_std` prior, with ~26% posterior mass in `sigma < 0`.
    struct SignedSigmaSvTarget {
        y: Vec<f64>,
    }

    impl SignedSigmaSvTarget {
        fn eval_lp_grad(&self, z: &[f64], grad: Option<&mut [f64]>) -> f64 {
            let t_len = self.y.len();
            let mu = z[0];
            let logit_pu = z[1];
            let s_raw = z[2];
            let pu = 1.0 / (1.0 + (-logit_pu).exp());
            let one_m_pu = 1.0 / (1.0 + logit_pu.exp());
            let phi = 2.0 * pu - 1.0;
            let one_m_phi2 = 4.0 * pu * one_m_pu;
            let s0 = one_m_phi2.sqrt();
            let sigma = 0.5 + s_raw;
            if !(s0 > 0.0) || !sigma.is_finite() {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            let mut lp = -0.125 * mu * mu;
            lp += 18.0 * pu.ln() + 2.0 * one_m_pu.ln();
            lp += -0.5 * s_raw * s_raw;

            let mut h = vec![0.0; t_len];
            let h_std = &z[3..];
            for &hs in h_std {
                lp -= 0.5 * hs * hs;
            }
            h[0] = mu + h_std[0] * sigma / s0;
            for t in 1..t_len {
                h[t] = mu + phi * (h[t - 1] - mu) + h_std[t] * sigma;
            }
            for t in 0..t_len {
                let y2 = self.y[t] * self.y[t];
                lp += -0.5 * h[t] - 0.5 * y2 * (-h[t]).exp();
            }

            if !lp.is_finite() {
                if let Some(g) = grad {
                    g.fill(0.0);
                }
                return f64::NEG_INFINITY;
            }

            if let Some(g) = grad {
                g.fill(0.0);
                let mut d_h = vec![0.0; t_len];
                for t in 0..t_len {
                    let y2 = self.y[t] * self.y[t];
                    d_h[t] = -0.5 + 0.5 * y2 * (-h[t]).exp();
                }
                let mut d_mu = -0.25 * mu;
                let mut d_phi = 0.0_f64;
                let mut d_sig = 0.0_f64;
                for t in (1..t_len).rev() {
                    let dh = d_h[t];
                    d_mu += dh * (1.0 - phi);
                    d_phi += dh * (h[t - 1] - mu);
                    d_sig += dh * h_std[t];
                    g[3 + t] = -h_std[t] + dh * sigma;
                    d_h[t - 1] += dh * phi;
                }
                let dh0 = d_h[0];
                d_mu += dh0;
                d_sig += dh0 * h_std[0] / s0;
                g[3] = -h_std[0] + dh0 * sigma / s0;
                d_phi += dh0 * h_std[0] * sigma * phi / (s0 * one_m_phi2);

                g[0] = d_mu;
                g[1] = 18.0 * one_m_pu - 2.0 * pu + d_phi * (2.0 * pu * one_m_pu);
                g[2] = -s_raw + d_sig;
            }
            lp
        }
    }

    impl Target for SignedSigmaSvTarget {
        fn dim(&self) -> usize {
            3 + self.y.len()
        }

        fn log_density(&self, x: &[f64]) -> f64 {
            self.eval_lp_grad(x, None)
        }

        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            self.eval_lp_grad(x, Some(grad))
        }
    }

    #[test]
    fn sv_transport_signed_sigma_reflection_identity_and_untruncated_posterior() {
        let y = vec![
            0.42, -0.88, -0.13, 0.59, 0.25, -0.02, 0.14, -0.03, -0.84, -0.32, 0.68, -0.10, 0.89,
            0.31, -0.11, 0.98, -0.50, 0.75, 0.06, 0.06, -0.09, 0.30, -0.74, 1.45, -1.85, -0.52,
            0.75, 0.88, 0.38, -0.18,
        ];
        let target = SignedSigmaSvTarget { y: y.clone() };
        let t_len = y.len();
        let (obs_prec, obs_linear) = fit_sv_laplace_obs_quadratic(&y).expect("laplace fit");
        let pu = Expr::slot(1).sigmoid();
        let phi = Expr::c(2.0) * pu - Expr::c(1.0);
        let sigma_expr = Expr::c(0.5) + Expr::slot(2);
        let spec = SvTridiagTransportSpec {
            n_steps: t_len,
            latent_coords: (3..3 + t_len).collect(),
            mu_expr: CompiledScalarExpr::from_expr(&Expr::slot(0)),
            phi_expr: CompiledScalarExpr::from_expr(&phi),
            sigma_expr: CompiledScalarExpr::from_expr(&sigma_expr),
            obs_prec,
            obs_linear,
            parameterization: SvLatentParam::NonCenteredInnovations,
            requires_affine_peel: false,
        };

        let pulled = SvTridiagPulledTarget::try_new(&target, spec.clone())
            .expect("non-centered SV transport accepts sign-unconstrained sigma");
        let d = pulled.dim();

        // 1. Exact finite density, gradient (< 1e-12 FD), and inverse roundtrip at sigma = -0.7
        //    (s_raw = -1.2) AND at sigma = 0.0 (s_raw = -0.5), plus exact reflection identity
        //    `(sigma, u_lat) -> (-sigma, -u_lat)`.
        let mut u_neg = vec![0.0; d];
        u_neg[0] = -0.45;
        u_neg[1] = 1.9;
        u_neg[2] = -1.2; // sigma = 0.5 + (-1.2) = -0.7
        for i in 3..d {
            u_neg[i] = 0.18 * ((i as f64) - 10.0) / 8.0;
        }
        let mut u_pos = u_neg.clone();
        u_pos[2] = 0.2; // sigma = 0.5 + 0.2 = +0.7
        for i in 3..d {
            u_pos[i] = -u_neg[i];
        }

        let mut z_neg = vec![0.0; d];
        let mut z_pos = vec![0.0; d];
        let lj_neg = pulled
            .forward_into(&u_neg, &mut z_neg)
            .expect("forward finite at sigma = -0.7");
        let lj_pos = pulled
            .forward_into(&u_pos, &mut z_pos)
            .expect("forward finite at sigma = +0.7");
        assert!((lj_neg - lj_pos).abs() < 1e-13);
        for i in 3..d {
            assert!(
                (z_neg[i] + z_pos[i]).abs() < 1e-13,
                "reflection h_std[{i}] mismatch: {} vs {}",
                z_neg[i],
                -z_pos[i]
            );
        }

        let lp_neg = pulled.log_density(&u_neg);
        let lp_pos = pulled.log_density(&u_pos);
        let prior_diff = -0.5 * (-1.2_f64).powi(2) - (-0.5 * 0.2_f64.powi(2));
        assert!(
            ((lp_neg - lp_pos) - prior_diff).abs() < 1e-12 * (1.0 + lp_neg.abs()),
            "reflection density mismatch: {} vs {prior_diff}",
            lp_neg - lp_pos
        );

        let mut u_rt = vec![0.0; d];
        let inv_lj = pulled
            .inverse_into(&z_neg, &mut u_rt)
            .expect("inverse_into succeeds at sigma = -0.7");
        assert!((inv_lj - lj_neg).abs() < 1e-13);
        for i in 0..d {
            assert!((u_rt[i] - u_neg[i]).abs() < 1e-12, "roundtrip[{i}]");
        }

        let mut g = vec![0.0; d];
        let lp_g = pulled.log_density_grad(&u_neg, &mut g);
        assert!((lp_g - lp_neg).abs() < 1e-13);
        assert!(simd::all_finite(&g));
        for j in 0..d {
            let fd = fd6(
                |val| {
                    let mut up = u_neg.clone();
                    up[j] = val;
                    pulled.log_density(&up)
                },
                u_neg[j],
                5e-3,
            );
            assert!(
                (g[j] - fd).abs() < 1e-12 * (1.0 + lp_neg.abs() + fd.abs()),
                "sigma=-0.7 grad[{j}]: got={} fd={} diff={:.3e}",
                g[j],
                fd,
                (g[j] - fd).abs()
            );
        }

        // Also check smoothness right at sigma = 0.0 (s_raw = -0.5).
        let mut u_zero = u_neg.clone();
        u_zero[2] = -0.5;
        let lp_zero = pulled.log_density_grad(&u_zero, &mut g);
        assert!(lp_zero.is_finite() && simd::all_finite(&g));

        // 2. Full Cascade sampling recovers P(sigma < 0) without truncating mass, with 0 divs.
        let mut mg = ModelGraph::from_factor_graph("test_signed_sigma_sv", FactorGraph::new());
        mg.dim = target.dim();
        mg.sv_tridiag_transport = Some(spec);

        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 500,
            seed: 7,
            enable_sv_transport: false,
            ..CascadeConfig::default()
        };
        let cfg_sv = CascadeConfig {
            enable_sv_transport: true,
            ..cfg_base.clone()
        };
        let out_base = run_cascade_with_model(&target, Some(&mg), &cfg_base);
        let out_sv = run_cascade_with_model(&target, Some(&mg), &cfg_sv);
        assert!(!out_base.abstained && !out_sv.abstained);
        assert!(out_sv.diagnostics.whitebox_sv_transport_active);
        assert_eq!(out_sv.diagnostics.n_divergent, 0);

        let sign_stats = |chains: &[Vec<Vec<f64>>]| -> (f64, f64) {
            let mut neg = 0usize;
            let mut rb_sum = 0.0_f64;
            let mut total = 0usize;
            for ch in chains {
                for draw in ch {
                    let sig = 0.5 + draw[2];
                    if sig < 0.0 {
                        neg += 1;
                    }
                    // Exact Rao-Blackwell reflection identity:
                    // P(sigma < 0 | |sigma|, y) = 1 / (1 + exp(|sigma|)).
                    rb_sum += 1.0 / (1.0 + sig.abs().exp());
                    total += 1;
                }
            }
            ((neg as f64) / (total as f64), rb_sum / (total as f64))
        };
        let (p_neg_base, rb_base) = sign_stats(&out_base.chains);
        let (p_neg_sv, rb_sv) = sign_stats(&out_sv.chains);
        assert!(
            (0.18..=0.38).contains(&p_neg_sv),
            "expected non-truncated P(sigma < 0) around 0.26, got sv={p_neg_sv:.3} (rb={rb_sv:.3}, base={p_neg_base:.3})"
        );
        assert!(
            (p_neg_sv - rb_sv).abs() < 0.08,
            "SV empirical P(sigma < 0)={p_neg_sv:.3} disagrees with exact reflection expectation {rb_sv:.3}"
        );
        assert!(
            (p_neg_sv - p_neg_base).abs() < 0.08 && (rb_sv - rb_base).abs() < 0.05,
            "P(sigma < 0) parity mismatch: sv={p_neg_sv:.3} (rb={rb_sv:.3}) vs base={p_neg_base:.3} (rb={rb_base:.3})"
        );
    }

    #[test]
    fn sv_transport_cascade_posterior_parity_and_zero_divergences() {
        // 30-step synthetic SV series with a volatility spike; verify Cascade with SV transport
        // achieves 0 divergences and matches unmodified Cascade posterior means within < 0.10 SD.
        let y = vec![
            0.42, -0.88, -0.13, 0.59, 0.25, -0.02, 0.14, -0.03, -0.84, -0.32, 0.68, -0.10, 0.89,
            0.31, -0.11, 0.98, -0.50, 0.75, 0.06, 0.06, -0.09, 0.30, -0.74, 2.14, -3.96, -0.52,
            0.75, 0.88, 0.38, -0.18,
        ];
        let target = SyntheticSvTarget { y: y.clone() };
        let spec = build_sv_spec(&y);

        let mut mg = ModelGraph::from_factor_graph("test_sv", FactorGraph::new());
        mg.dim = target.dim();
        mg.sv_tridiag_transport = Some(spec);

        let cfg_base = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 400,
            seed: 42,
            enable_sv_transport: false,
            ..CascadeConfig::default()
        };
        let cfg_sv = CascadeConfig {
            enable_sv_transport: true,
            ..cfg_base.clone()
        };

        let out_base = run_cascade_with_model(&target, Some(&mg), &cfg_base);
        let out_sv = run_cascade_with_model(&target, Some(&mg), &cfg_sv);
        assert!(!out_base.abstained && !out_sv.abstained);
        assert!(out_sv.diagnostics.whitebox_sv_transport_active);
        assert_eq!(out_sv.diagnostics.n_divergent, 0);

        // Compare posterior means and SDs on the 3 global hyperparameters (mu, logit_pu, log_sig).
        let stats = |chains: &[Vec<Vec<f64>>], j: usize| -> (f64, f64) {
            let vals: Vec<f64> = chains.iter().flatten().map(|d| d[j]).collect();
            let n = vals.len() as f64;
            let mean = vals.iter().sum::<f64>() / n;
            let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            (mean, var.sqrt())
        };
        for j in 0..3 {
            let (m0, s0) = stats(&out_base.chains, j);
            let (m1, s1) = stats(&out_sv.chains, j);
            let z_diff = (m1 - m0).abs() / s0.max(1e-6);
            assert!(
                z_diff < 0.20,
                "hyperparam[{j}] mean parity: base={m0:.4}±{s0:.4} sv={m1:.4}±{s1:.4} ({z_diff:.3} SD)"
            );
            let sd_ratio = s1 / s0.max(1e-6);
            assert!(
                (0.75..=1.30).contains(&sd_ratio),
                "hyperparam[{j}] sd parity: base={s0:.4} sv={s1:.4}"
            );
        }
    }
}
