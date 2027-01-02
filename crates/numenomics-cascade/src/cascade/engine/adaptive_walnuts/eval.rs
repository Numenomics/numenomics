//! Transformed target evaluator (`CascadeTargetEval`) and conditional transport wrapper.

use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::simd;

use crate::cascade::engine::child_funnels::ChildFunnels;
use crate::cascade::engine::cond_gaussian::CondGaussianTransport;
use crate::cascade::engine::neck_pencil::NeckPencilTransport;
use crate::cascade::engine::quadratic_shear::QuadraticShearTransport;
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::cascade::plan::LocalBudgetGuard;
use crate::target::{LocalTargetEval, Target};

/// Transport that rescales Gaussian children given the coordinates that drive their precision,
/// or applies a volume-preserving strictly-lower-triangular quadratic+linear ridge shear
/// (`Numenomics/pudding#183` `ShearTransport.lean`).
#[derive(Clone, Debug)]
pub(in crate::cascade::engine) enum ConditionalTransport {
    /// One driver shared by all other coordinates.
    OneDriver(Box<CondGaussianTransport>),
    /// Many children, each with drivers of its own.
    ManyChildren(Box<ChildFunnels>),
    /// Multiple scale-coupled child groups recovered via the deep-neck generalized-eigenvalue pencil.
    NeckPencil(Box<NeckPencilTransport>),
    /// Volume-preserving (`log|det DT| == 0`) strictly lower-triangular quadratic+linear ridge shear.
    QuadraticShear(Box<QuadraticShearTransport>),
}

impl ConditionalTransport {
    pub(in crate::cascade::engine) fn forward_into(&self, u: &[f64], x: &mut [f64]) -> f64 {
        match self {
            Self::OneDriver(t) => t.forward_into(u, x),
            Self::ManyChildren(t) => t.forward_into(u, x),
            Self::NeckPencil(t) => t.forward_into(u, x),
            Self::QuadraticShear(t) => t.forward_into(u, x),
        }
    }

    pub(in crate::cascade::engine) fn inverse(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::OneDriver(t) => t.inverse(x),
            Self::ManyChildren(t) => t.inverse(x),
            Self::NeckPencil(t) => t.inverse(x),
            Self::QuadraticShear(t) => t.inverse(x),
        }
    }

    pub(in crate::cascade::engine) fn pullback_grad_into(
        &self,
        u: &[f64],
        grad_x: &[f64],
        grad_u: &mut [f64],
    ) {
        match self {
            Self::OneDriver(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::ManyChildren(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::NeckPencil(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::QuadraticShear(t) => t.pullback_grad_into(u, grad_x, grad_u),
        }
    }

    pub(super) fn n_children(&self) -> usize {
        match self {
            Self::OneDriver(_) | Self::QuadraticShear(_) => 0,
            Self::ManyChildren(t) => t.n_children(),
            Self::NeckPencil(t) => t.n_children(),
        }
    }
}

/// Zero-allocation [`GradEvaluator`] of `target` in the coordinates of the innermost of
/// `cond_gaussian` (outermost, optional) and `funnels` (`x = T_cg(T_0(T_1(...(w))))`).
///
/// Restores the direct identity SIMD fast path when `funnels.is_empty() && cond_gaussian.is_none()`,
/// acquires any per-chain [`LocalTargetEval`] once to bypass TLS/downcast indirection, and pairs
/// with [`LocalBudgetGuard`] for zero-atomic chunk-leased budget accounting.
pub(in crate::cascade::engine) struct CascadeTargetEval<'a, T: Target + ?Sized> {
    target: &'a T,
    guard: Option<&'a LocalBudgetGuard<'a, T>>,
    local_eval: Option<Box<dyn LocalTargetEval + 'a>>,
    cond_gaussian: Option<&'a ConditionalTransport>,
    funnels: &'a [SubspaceFunnel],
    /// `points[k] = T_k(points[k + 1])`, with `w` below the last one.
    points: Vec<Vec<f64>>,
    /// Forward image `x = T_cg(y)` when `cond_gaussian` is active.
    cg_point: Vec<f64>,
    grad: Vec<f64>,
}

impl<'a, T: Target + ?Sized> CascadeTargetEval<'a, T> {
    pub(in crate::cascade::engine) fn new(
        target: &'a T,
        cond_gaussian: Option<&'a ConditionalTransport>,
        funnels: &'a [SubspaceFunnel],
    ) -> Self {
        Self::build(target, None, cond_gaussian, funnels)
    }

    pub(in crate::cascade::engine) fn with_guard(
        guard: &'a LocalBudgetGuard<'a, T>,
        cond_gaussian: Option<&'a ConditionalTransport>,
        funnels: &'a [SubspaceFunnel],
    ) -> Self {
        Self::build(guard.inner(), Some(guard), cond_gaussian, funnels)
    }

    fn build(
        target: &'a T,
        guard: Option<&'a LocalBudgetGuard<'a, T>>,
        cond_gaussian: Option<&'a ConditionalTransport>,
        funnels: &'a [SubspaceFunnel],
    ) -> Self {
        let d = target.dim();
        let need_bufs = !funnels.is_empty() || cond_gaussian.is_some();
        let local_eval = target.spawn_local_eval();
        Self {
            target,
            guard,
            local_eval,
            cond_gaussian,
            funnels,
            points: vec![vec![0.0_f64; d]; funnels.len()],
            cg_point: if cond_gaussian.is_some() {
                vec![0.0_f64; d]
            } else {
                Vec::new()
            },
            grad: if need_bufs {
                vec![0.0_f64; d]
            } else {
                Vec::new()
            },
        }
    }

    #[inline]
    fn eval_inner_density(&mut self, x: &[f64]) -> f64 {
        if let Some(g) = self.guard
            && !g.take()
        {
            return f64::NEG_INFINITY;
        }
        if let Some(local) = self.local_eval.as_deref_mut() {
            local.log_density(x)
        } else {
            self.target.log_density(x)
        }
    }

    #[inline]
    fn eval_inner_grad(&mut self, x: &[f64], grad: &mut [f64]) -> f64 {
        if let Some(g) = self.guard
            && !g.take()
        {
            grad.fill(0.0);
            return f64::NEG_INFINITY;
        }
        if let Some(local) = self.local_eval.as_deref_mut() {
            local.log_density_grad(x, grad)
        } else {
            self.target.log_density_grad(x, grad)
        }
    }
}

impl<T: Target + ?Sized> CascadeTargetEval<'_, T> {
    /// Log-density at `w`, `-inf` outside the support.
    pub(super) fn log_density_or_neg_inf(&mut self, w: &[f64]) -> f64 {
        match self.log_density(w) {
            Ok(EvalOutcome::Finite(lp)) => lp,
            _ => f64::NEG_INFINITY,
        }
    }
}

/// Fill `points` as in [`CascadeTargetEval`]; returns the total `ln|det|`.
fn unflatten(funnels: &[SubspaceFunnel], w: &[f64], points: &mut [Vec<f64>]) -> f64 {
    let mut log_det = 0.0;
    for k in (0..funnels.len()).rev() {
        let (outer, inner) = points.split_at_mut(k + 1);
        let from = inner.first().map_or(w, Vec::as_slice);
        log_det += funnels[k].forward_into(from, &mut outer[k]);
    }
    log_det
}

impl<T: Target + ?Sized> DensityEvaluator for CascadeTargetEval<'_, T> {
    fn dim(&self) -> usize {
        self.target.dim()
    }

    fn log_density(&mut self, w: &[f64]) -> Result<EvalOutcome<f64>, OracleError> {
        if !simd::all_finite(w) {
            return Ok(EvalOutcome::OutsideSupport);
        }
        // Identity SIMD fast path when no black-box transform is active.
        if self.funnels.is_empty() && self.cond_gaussian.is_none() {
            let total = self.eval_inner_density(w);
            return Ok(if total.is_finite() {
                EvalOutcome::Finite(total)
            } else {
                EvalOutcome::OutsideSupport
            });
        }
        let mut log_det = unflatten(self.funnels, w, &mut self.points);
        let y_valid = log_det.is_finite()
            && self
                .points
                .first()
                .is_none_or(|p| simd::all_finite(p.as_slice()));
        if !y_valid {
            return Ok(EvalOutcome::OutsideSupport);
        }
        let total = if let Some(cg) = self.cond_gaussian {
            let y = self.points.first().map_or(w, Vec::as_slice);
            log_det += cg.forward_into(y, &mut self.cg_point);
            if !log_det.is_finite() || !simd::all_finite(&self.cg_point) {
                return Ok(EvalOutcome::OutsideSupport);
            }
            let cg_lp = if let Some(g) = self.guard
                && !g.take()
            {
                f64::NEG_INFINITY
            } else if let Some(local) = self.local_eval.as_deref_mut() {
                local.log_density(&self.cg_point)
            } else {
                self.target.log_density(&self.cg_point)
            };
            cg_lp + log_det
        } else if let Some(first) = self.points.first() {
            let lp = if let Some(g) = self.guard
                && !g.take()
            {
                f64::NEG_INFINITY
            } else if let Some(local) = self.local_eval.as_deref_mut() {
                local.log_density(first.as_slice())
            } else {
                self.target.log_density(first.as_slice())
            };
            lp + log_det
        } else {
            self.eval_inner_density(w) + log_det
        };
        Ok(if total.is_finite() {
            EvalOutcome::Finite(total)
        } else {
            EvalOutcome::OutsideSupport
        })
    }
}

impl<T: Target + ?Sized> GradEvaluator for CascadeTargetEval<'_, T> {
    fn log_density_grad(
        &mut self,
        w: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        if !simd::all_finite(w) {
            grad_out.fill(0.0);
            return Ok(EvalOutcome::OutsideSupport);
        }
        // Identity SIMD fast path when no black-box transform is active.
        if self.funnels.is_empty() && self.cond_gaussian.is_none() {
            let total = self.eval_inner_grad(w, grad_out);
            return if total.is_finite() && simd::all_finite(grad_out) {
                Ok(EvalOutcome::Finite(total))
            } else {
                grad_out.fill(0.0);
                Ok(EvalOutcome::OutsideSupport)
            };
        }
        let total = self.eval_transformed_grad(w, grad_out);
        if total.is_finite() && simd::all_finite(grad_out) {
            Ok(EvalOutcome::Finite(total))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
    }

    #[inline]
    fn log_density_grad_checked_caller(
        &mut self,
        w: &[f64],
        grad_out: &mut [f64],
    ) -> Result<EvalOutcome<f64>, OracleError> {
        // Caller (`leapfrog_step_in_place` / `omelyan_mn2_step_in_place`) already checked `w`
        // finite in `leapfrog_diag_kick_drift` / `affine_update_checked` and immediately checks
        // every element of `grad_out` in its closing kick, eliminating redundant scans.
        if self.funnels.is_empty() && self.cond_gaussian.is_none() {
            let total = self.eval_inner_grad(w, grad_out);
            return if total.is_finite() {
                Ok(EvalOutcome::Finite(total))
            } else {
                grad_out.fill(0.0);
                Ok(EvalOutcome::OutsideSupport)
            };
        }
        let total = self.eval_transformed_grad(w, grad_out);
        if total.is_finite() {
            Ok(EvalOutcome::Finite(total))
        } else {
            grad_out.fill(0.0);
            Ok(EvalOutcome::OutsideSupport)
        }
    }
}

impl<T: Target + ?Sized> CascadeTargetEval<'_, T> {
    fn eval_transformed_grad(&mut self, w: &[f64], grad_out: &mut [f64]) -> f64 {
        let mut total = f64::NAN;
        let mut log_det = unflatten(self.funnels, w, &mut self.points);
        let y_valid = log_det.is_finite()
            && self
                .points
                .first()
                .is_none_or(|p| simd::all_finite(p.as_slice()));
        if y_valid {
            if let Some(cg) = self.cond_gaussian {
                let y = self.points.first().map_or(w, Vec::as_slice);
                log_det += cg.forward_into(y, &mut self.cg_point);
                if log_det.is_finite() && simd::all_finite(&self.cg_point) {
                    let lp = if let Some(g) = self.guard
                        && !g.take()
                    {
                        self.grad.fill(0.0);
                        f64::NEG_INFINITY
                    } else if let Some(local) = self.local_eval.as_deref_mut() {
                        local.log_density_grad(&self.cg_point, &mut self.grad)
                    } else {
                        self.target.log_density_grad(&self.cg_point, &mut self.grad)
                    };
                    total = lp + log_det;
                    let y = self.points.first().map_or(w, Vec::as_slice);
                    cg.pullback_grad_into(y, &self.grad, grad_out);
                }
            } else {
                let lp = if let Some(first) = self.points.first() {
                    if let Some(g) = self.guard
                        && !g.take()
                    {
                        grad_out.fill(0.0);
                        f64::NEG_INFINITY
                    } else if let Some(local) = self.local_eval.as_deref_mut() {
                        local.log_density_grad(first.as_slice(), grad_out)
                    } else {
                        self.target.log_density_grad(first.as_slice(), grad_out)
                    }
                } else {
                    self.eval_inner_grad(w, grad_out)
                };
                total = lp + log_det;
            }
            for (k, funnel) in self.funnels.iter().enumerate() {
                self.grad.copy_from_slice(grad_out);
                let from = self.points.get(k + 1).map_or(w, Vec::as_slice);
                funnel.pullback_grad_into(from, &self.grad, grad_out);
            }
        }
        total
    }
}

/// Deterministic seed mixer matching `v05::plan`.
#[inline]
pub(in crate::cascade::engine) fn mix(seed: u64, tag: u64, lane: u64) -> u64 {
    let mut x =
        seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ lane.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
