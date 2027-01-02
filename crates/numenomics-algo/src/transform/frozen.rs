//! Frozen geometry plan composition (`T_nc o T_aff o T_qtm`) and `FlattenedEvaluator`.
//!
//! Owns [`LocalChart`], [`FrozenTransform`], [`TransformWorkspace`], and the
//! single-definition `z`-space [`FlattenedEvaluator`].

use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use serde::{Deserialize, Serialize};

use super::affine::{AffineOperator, AffineWhitening};
use super::funnel::FunnelTransform;
use super::shear::QuadraticShear;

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
