//! Layer-1 Black-Box **Adaptive-WALNUTS** engine.
//!
//! Combines:
//! - Expanding-window synchronized multi-chain warmup governed by `cargo-anneal` verified
//!   control kernels (`v06_warmup_stage_end`, `v06_dplr_rank_budget`,
//!   `v06_effective_halving_cap`, `v06_divergences_escalate`, `v06_early_warmup_exit`,
//!   `v06_walnuts_smooth_disable`),
//! - A warmup-only tournament (`basin_explorers`) whenever the scout saw more than one basin
//!   and `d <= 80`. It weighs the basins by bridge sampling and drops one only if its share of
//!   the mass is provably negligible (`basin_evidence`, `BasinEvidence.lean`),
//! - Continuous draw+gradient Fisher geometric-mean adaptation with **zero `d > 64` diagonal cliff**:
//!   regularized dense Fisher SPD (`d <= 100` when `n >= 6 * d`), exchangeable plate-shared
//!   block metric (`I_K ⊗ B` for `d > 100` when uniform plates are supplied), and balanced
//!   high-rank Block-Diagonal + Low-Rank (`BdLr`, `max_rank = 36` or `48` for `d > 100`),
//! - Warmup-only black-box conditional-Gaussian transport ([`CondGaussianTransport`]) and
//!   subspace funnel flattening ([`SubspaceFunnel`]), strictly metered and gated on held-out draws,
//! - Optional Stage-1 white-box partial non-centering hook via `&mut T`,
//! - Strictly frozen metric, transform, step size, and bounded WALNUTS policy in production
//!   (`AdaptiveWalnutsV06.lean`) with straight-through per-chain Rayon parallelism and
//!   identity SIMD fast path when no black-box transform is active.

use core::sync::atomic::{AtomicU64, Ordering};

use numenomics_algo::nuts::{
    LowRankDiagMetric, MAX_DENSE_SPD_DIM, MetricAdaptation, NutsConfig, PooledChainState,
    PooledWarmupStats, SymplecticIntegrator, adjust_step_size_after_metric_update_until,
    apply_chain_rescue, check_omelyan_mn2_production_gate, clamp_pooled_step_sizes_after_refresh,
    fit_fisher_diagonal_from_history, healthy_geometric_mean_eps, init_pooled_chain_with_metric,
    metric_scale_ratio, pooled_fisher_diag_with_incumbent, run_pooled_production_until,
    run_pooled_warmup_window_stats_until,
};
use numenomics_core::oracle::{DensityEvaluator, EvalOutcome, GradEvaluator, OracleError};
use numenomics_core::rng::PhaseDomain;
use numenomics_core::simd;
use numenomics_kernels::child_funnels::v06_child_fit_affordable;
use numenomics_kernels::v06_schedule::{
    v06_divergences_escalate, v06_early_warmup_exit, v06_effective_halving_cap,
    v06_production_max_tree_depth, v06_walnuts_smooth_disable, v06_warmup_stage_end,
};
use numenomics_kernels::v08_envelope::v06_cond_gauss_affordable;

use crate::cascade::engine::basin_evidence::align_chains;
use crate::cascade::engine::basin_explorers::{explore_basins, rescue_plan};
use crate::cascade::engine::child_funnels::{self, ChildFunnels};
use crate::cascade::engine::cond_gaussian::CondGaussianTransport;
#[doc(hidden)]
pub use crate::cascade::engine::coordinate_symmetry::{CoordinateSymmetry, SignedPermutation};
use crate::cascade::engine::fisher_damping::{
    FisherDampingConfig, fit_whitened_fisher_damped_metric, measure_warmup_disagreement,
    warmup_disagrees,
};
use crate::cascade::engine::frozen_transport::{
    AdaptingTransport, FrozenDiffeomorphism, FrozenTransport, FrozenTransportCoords,
    unflatten_funnels,
};
use crate::cascade::engine::neck_pencil::{self, NeckPencilTransport};
use crate::cascade::engine::quadratic_shear::{
    self, MAX_QUADRATIC_SHEAR_DIM, QuadraticShearTransport,
};
use crate::cascade::engine::scout::{DiscoveredBasin, reaches_a_mode};
use crate::cascade::engine::subspace_funnel::SubspaceFunnel;
use crate::cascade::engine::trace;
use crate::cascade::engine::warmup_split::{RunLeft, WarmupWindow};
use crate::cascade::engine::{
    CascadeConfig, CascadeDiagnostics, CascadeKernel, MAX_DENSE_TRANSPORT_DIM, OutputContract,
    RefTarget,
};
use crate::cascade::plan::{BudgetedTarget, Deadline, EvalBudget, LocalBudgetGuard, Stopwatch};
use crate::par::{par_for_each_mut, par_map};
use crate::sampling::{self, StreamTag};
use crate::target::{EvalCounter, LocalTargetEval, Target};

/// Default uncapped warmup transitions per chain (fast 4-chain pooled convergence).
const UNCAPPED_WARMUP_STEPS: usize = 640;
/// Re-equilibration steps after installing a black-box funnel transform mid-warmup.
const FUNNEL_REEQUIL_STEPS: usize = 120;

/// Output of [`run_adaptive_walnuts`].
#[derive(Debug)]
pub struct AdaptiveWalnutsOutput {
    /// Draws `[C][N][D]` pushed forward into original `theta` coordinates.
    pub chains: Vec<Vec<Vec<f64>>>,
    /// Updated diagnostics.
    pub diagnostics: CascadeDiagnostics,
    /// Honest abstention reason if production failed to yield >= 2 draws/chain.
    pub abstain_reason: Option<String>,
    /// True if draws of the warmup refute the symmetry. There are no chains then.
    pub symmetry_refuted: bool,
    /// Permanently frozen warmup transport (`T_cg o T_0 o ... o T_{m-1}`), kept alive for
    /// frozen-coordinate `BridgeLogZ` (`None` when identity or on abort/abstention).
    pub frozen_transport: Option<FrozenTransport>,
    /// Production draws certified to reside in `frozen_transport`'s `z`-coordinates
    /// (populated when `frozen_transport` is `Some` and `OutputContract::IntegralEstimate` is
    /// active so `BridgeLogZ` evaluates directly in `z`-space without extra inverse work).
    pub frozen_z_chains: Option<FrozenTransportCoords>,
}

/// Optional Stage-1 white-box partial non-centering hook invoked with exclusive `&mut T`
/// at the end of Stage 1 (when no worker thread holds `&T`). Returns the coordinate indices
/// of all newly whitened children (non-empty iff `target` was reparameterized and all chains
/// were atomically remapped; untouched coordinates retain their existing parameterization).
pub(crate) type Stage1RecenterFn<T> =
    fn(&mut T, &mut [PooledChainState], &EvalBudget, u64, Option<Deadline>, bool) -> Vec<usize>;

/// Transport that rescales Gaussian children given the coordinates that drive their precision,
/// or applies a volume-preserving strictly-lower-triangular quadratic+linear ridge shear
/// (`Numenomics/pudding#183` `ShearTransport.lean`).
#[derive(Clone, Debug)]
pub(super) enum ConditionalTransport {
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
    pub(super) fn forward_into(&self, u: &[f64], x: &mut [f64]) -> f64 {
        match self {
            Self::OneDriver(t) => t.forward_into(u, x),
            Self::ManyChildren(t) => t.forward_into(u, x),
            Self::NeckPencil(t) => t.forward_into(u, x),
            Self::QuadraticShear(t) => t.forward_into(u, x),
        }
    }

    pub(super) fn inverse(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::OneDriver(t) => t.inverse(x),
            Self::ManyChildren(t) => t.inverse(x),
            Self::NeckPencil(t) => t.inverse(x),
            Self::QuadraticShear(t) => t.inverse(x),
        }
    }

    pub(super) fn pullback_grad_into(&self, u: &[f64], grad_x: &[f64], grad_u: &mut [f64]) {
        match self {
            Self::OneDriver(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::ManyChildren(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::NeckPencil(t) => t.pullback_grad_into(u, grad_x, grad_u),
            Self::QuadraticShear(t) => t.pullback_grad_into(u, grad_x, grad_u),
        }
    }

    fn n_children(&self) -> usize {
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
pub(super) struct CascadeTargetEval<'a, T: Target + ?Sized> {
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
    pub(super) fn new(
        target: &'a T,
        cond_gaussian: Option<&'a ConditionalTransport>,
        funnels: &'a [SubspaceFunnel],
    ) -> Self {
        Self::build(target, None, cond_gaussian, funnels)
    }

    pub(super) fn with_guard(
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
    fn log_density_or_neg_inf(&mut self, w: &[f64]) -> f64 {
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
pub(super) fn mix(seed: u64, tag: u64, lane: u64) -> u64 {
    let mut x =
        seed ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ lane.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Collect pooled `(positions, grads)` deterministically in `0..states.len()` order,
/// evenly striding if total history exceeds `cap`.
pub(crate) fn collect_pooled_histories(
    states: &[PooledChainState],
    cap: usize,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let total: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
    let mut pos = Vec::with_capacity(total.min(cap));
    let mut grad = Vec::with_capacity(total.min(cap));
    if total == 0 {
        return (pos, grad);
    }
    if total <= cap {
        for s in states {
            let (ph, gh) = s.adapter_histories();
            pos.extend(ph.iter().cloned());
            grad.extend(gh.iter().cloned());
        }
    } else {
        let active = states
            .iter()
            .filter(|s| !s.adapter_histories().0.is_empty())
            .count()
            .max(1);
        let per_chain = (cap / active).max(16);
        for s in states {
            let (ph, gh) = s.adapter_histories();
            if ph.is_empty() {
                continue;
            }
            if ph.len() <= per_chain {
                pos.extend(ph.iter().cloned());
                grad.extend(gh.iter().cloned());
            } else {
                for k in 0..per_chain {
                    let idx = (k * ph.len()) / per_chain;
                    pos.push(ph[idx].clone());
                    grad.push(gh[idx].clone());
                }
            }
        }
    }
    (pos, grad)
}

/// Clamp relative scout initial scales around their geometric mean so `s_j / geo_mean(s)`
/// stays inside `[1e-4, 1e4]` (strictly scale-equivariant under uniform coordinate rescaling).
#[allow(clippy::cast_precision_loss)]
pub(super) fn clamp_relative_scales(scales: &[f64]) -> Vec<f64> {
    let d = scales.len();
    if d == 0 {
        return Vec::new();
    }
    let mut log_sum = 0.0_f64;
    let mut count = 0_usize;
    for &s in scales {
        if s.is_finite() && s > 0.0 {
            log_sum += s.ln();
            count += 1;
        }
    }
    if count == 0 {
        return vec![1.0; d];
    }
    let geo_mean = (log_sum / (count as f64)).exp();
    if !geo_mean.is_finite() || geo_mean <= 0.0 {
        return vec![1.0; d];
    }
    let lo = geo_mean * 1e-4;
    let hi = geo_mean * 1e4;
    scales
        .iter()
        .map(|&s| {
            if s.is_finite() && s > 0.0 {
                s.clamp(lo, hi)
            } else {
                geo_mean
            }
        })
        .collect()
}

/// Memory-bounded pooled history cap for metric estimation (avoids `O(n * d)` RAM blowup on
/// `d > 2048` while preserving full `2048` history for `100 < d <= 512`).
#[inline]
fn cascade_hist_cap(dim: usize) -> usize {
    if dim > 100 {
        2048_usize.min((1_048_576 / dim.max(1)).max(256))
    } else {
        1024
    }
}

/// Verify that Stage-0 draws in `metric`-whitened coordinates `(u = S^{-1} x, h = S^T g)` satisfy
/// the Gaussian identity `Var(u_j) ≈ 1` and `Var(h_j) ≈ 1` individually (not merely their ratio
/// `Var(u_j) / Var(h_j)`, which can cancel on skewed or curved non-Gaussian posteriors).
/// Requires at least 64 pooled draws so short low-chain warmups never preserve a stale MAP factor.
#[allow(clippy::cast_precision_loss)]
fn whitened_stage0_matches_gaussian(u_list: &[Vec<f64>], h_list: &[Vec<f64>], d: usize) -> bool {
    let n = u_list.len().min(h_list.len());
    if n < 64 || d == 0 {
        return false;
    }
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mut abs_lu = Vec::with_capacity(d);
    let mut abs_lh = Vec::with_capacity(d);
    let mut log_det_ratio = 0.0_f64;
    for j in 0..d {
        let mut mu = 0.0_f64;
        let mut mh = 0.0_f64;
        for t in 0..n {
            mu += u_list[t][j];
            mh += h_list[t][j];
        }
        mu *= inv_n;
        mh *= inv_n;
        let mut vu = 0.0_f64;
        let mut vh = 0.0_f64;
        for t in 0..n {
            let du = u_list[t][j] - mu;
            let dh = h_list[t][j] - mh;
            vu += du * du;
            vh += dh * dh;
        }
        vu *= inv_nm1;
        vh *= inv_nm1;
        if !vu.is_finite()
            || !vh.is_finite()
            || !(0.30..=3.3).contains(&vu)
            || !(0.30..=3.3).contains(&vh)
        {
            return false;
        }
        let lu = vu.ln();
        let lh = vh.ln();
        abs_lu.push(lu.abs());
        abs_lh.push(lh.abs());
        log_det_ratio += 0.5 * (lu - lh);
    }
    let w_scale = metric_scale_ratio(0.0, log_det_ratio, d);
    if !w_scale.is_finite() || !(0.65..=1.55).contains(&w_scale) {
        return false;
    }
    abs_lu.sort_by(f64::total_cmp);
    abs_lh.sort_by(f64::total_cmp);
    let med_u = abs_lu[abs_lu.len() / 2];
    let med_h = abs_lh[abs_lh.len() / 2];
    med_u <= 0.45 && med_h <= 0.45
}

/// Build a dense Fisher [`LowRankDiagMetric`] directly from a Phase-0 Laplace inverse-Hessian
/// Cholesky factor `L` (`M^{-1} = L L^T`), clamping relative diagonal scales and validating
/// correlation conditioning (`min_diag(L_corr) >= 1e-2`), dynamic range (`max_sd / min_sd <= 100`),
/// and agreement with Phase-0 bulk ELBO scales (`diag_sd[i] / diag_scale[i] in [0.25, 4.0]`).
/// Returns `None` on invalid, ill-conditioned, or funnel-neck factors so the caller falls back
/// safely to diagonal scales.
fn metric_from_local_chol(
    local_chol: &[f64],
    diag_scale: &[f64],
    d: usize,
) -> Option<LowRankDiagMetric> {
    if !(2..=MAX_DENSE_SPD_DIM).contains(&d)
        || local_chol.len() != d * d
        || diag_scale.len() != d
        || !local_chol.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let mut diag_sd = vec![0.0_f64; d];
    for i in 0..d {
        let mut var = 0.0_f64;
        for j in 0..=i {
            let v = local_chol[i * d + j];
            var += v * v;
        }
        if !var.is_finite() || var <= 0.0 {
            return None;
        }
        let sd = var.sqrt();
        let bulk = diag_scale[i];
        if !bulk.is_finite() || bulk <= 0.0 || !(0.25..=4.0).contains(&(sd / bulk)) {
            return None;
        }
        diag_sd[i] = sd;
    }
    let clamped_sd = clamp_relative_scales(&diag_sd);
    let inv_mass_diag: Vec<f64> = clamped_sd.iter().map(|&s| s * s).collect();
    // `D^{-1/2} L` is already lower-triangular and satisfies `(D^{-1/2} L)(D^{-1/2} L)^T = C`.
    let mut l_corr = vec![0.0_f64; d * d];
    let mut min_diag = f64::INFINITY;
    for i in 0..d {
        let inv_s = diag_sd[i].recip();
        for j in 0..=i {
            let v = local_chol[i * d + j] * inv_s;
            if !v.is_finite() {
                return None;
            }
            l_corr[i * d + j] = v;
        }
        let d_ii = l_corr[i * d + i];
        if d_ii <= 0.0 {
            return None;
        }
        min_diag = min_diag.min(d_ii);
    }
    if !min_diag.is_finite() || min_diag < 1e-2 {
        return None;
    }
    let min_sd = diag_sd.iter().copied().fold(f64::INFINITY, f64::min);
    let max_sd = diag_sd.iter().copied().fold(0.0_f64, f64::max);
    if !min_sd.is_finite() || !max_sd.is_finite() || min_sd <= 0.0 || max_sd / min_sd > 100.0 {
        return None;
    }
    let m = LowRankDiagMetric::from_dense_cholesky(&inv_mass_diag, &l_corr);
    m.has_dense().then_some(m)
}

/// Fit the Fisher geometric-mean metric from pre-collected `(pos, grad)` histories:
/// - respects divergence-triggered `max_rank_override` (defers to `BdLr`) and
///   `corr_thresh_override` (requires `n >= (6 * d).max(64)` and strengthens shrinkage floor
///   `min_alpha >= 0.10` when dense Fisher damping runs under high warmup divergences),
/// - otherwise promotes via scale-equivariant Ledoit-Wolf (`τ = 1.0`) shrunk empirical Fisher
///   and generalized-eigenvalue spectral damping ([`fit_whitened_fisher_damped_metric`]) when
///   `allow_dense && fisher_damping.enabled`,
/// - falls back seamlessly to [`fit_structured_metric`] (Dense / PlateShared / BdLr).
#[allow(clippy::too_many_arguments)]
fn fit_metric_from_pooled_histories(
    pos: &[Vec<f64>],
    grad: &[Vec<f64>],
    diag: &[f64],
    allow_dense: bool,
    max_dense_dim: usize,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
    fisher_damping: &FisherDampingConfig,
) -> (LowRankDiagMetric, Option<f64>) {
    let dim = diag.len();
    let prefer_plate = allow_dense && dim > 100 && plate_blocks.is_some();
    let allow_damped_dense = allow_dense
        && !prefer_plate
        && fisher_damping.enabled
        && max_rank_override.is_none()
        && (corr_thresh_override.is_none() || pos.len() >= (6 * dim).max(64));
    if allow_damped_dense {
        let mut eff_cfg = *fisher_damping;
        if corr_thresh_override.is_some() {
            eff_cfg.min_alpha = eff_cfg.min_alpha.max(0.10);
        }
        if let Some(promoted) =
            fit_whitened_fisher_damped_metric(pos, grad, diag, &eff_cfg, max_dense_dim)
        {
            return (promoted.metric, Some(promoted.shrinkage_alpha));
        }
    }
    let base = fit_structured_metric(
        pos,
        grad,
        diag,
        allow_dense,
        max_dense_dim,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
    );
    (base, None)
}

/// Merge newly collected extra-window `(new_pos, new_grad)` into an existing pooled
/// `(pooled_pos, pooled_grad)` history up to `cap`, preserving all recent draws while
/// evenly striding older draws so sample size never shrinks across extra windows.
fn merge_pooled_histories(
    pooled_pos: &mut Vec<Vec<f64>>,
    pooled_grad: &mut Vec<Vec<f64>>,
    new_pos: Vec<Vec<f64>>,
    new_grad: Vec<Vec<f64>>,
    cap: usize,
) {
    let n_new = new_pos.len().min(new_grad.len());
    if n_new == 0 {
        return;
    }
    let total = pooled_pos.len() + n_new;
    if total <= cap {
        pooled_pos.extend(new_pos.into_iter().take(n_new));
        pooled_grad.extend(new_grad.into_iter().take(n_new));
        return;
    }
    let keep_old = cap.saturating_sub(n_new);
    if keep_old == 0 {
        *pooled_pos = new_pos.into_iter().take(cap).collect();
        *pooled_grad = new_grad.into_iter().take(cap).collect();
        return;
    }
    let old_len = pooled_pos.len();
    let mut kept_pos = Vec::with_capacity(cap);
    let mut kept_grad = Vec::with_capacity(cap);
    for k in 0..keep_old {
        let idx = (k * old_len) / keep_old;
        kept_pos.push(pooled_pos[idx].clone());
        kept_grad.push(pooled_grad[idx].clone());
    }
    kept_pos.extend(new_pos.into_iter().take(n_new));
    kept_grad.extend(new_grad.into_iter().take(n_new));
    *pooled_pos = kept_pos;
    *pooled_grad = kept_grad;
}

/// Fit the Fisher geometric-mean metric (no `d > 64` diagonal cliff!):
/// - `d <= max_dense_dim` (default `100`, capped at `MAX_DENSE_SPD_DIM`) AND `n >= (6 * d).max(64)` ->
///   regularized Dense Fisher SPD (`d / n <= 0.167` keeps off-diagonals clean and well-conditioned),
/// - `d > 100` with uniform exchangeable `plate_blocks` -> plate-shared block metric
///   `D^{1/2} (I_K ⊗ B) D^{1/2}` (accepted only if finite & SPD),
/// - otherwise -> balanced high-rank `BdLr` (`fit_block_diag_low_rank_with_budget`,
///   `max_rank = 36` for `d <= 100`, `48` for `d > 100`, 50/50 stiff/wide split),
/// - optionally promoted via certified Ledoit-Wolf (`τ = 1.0`) shrunk empirical Fisher +
///   generalized-eigenvalue spectral damping ([`fit_whitened_fisher_damped_metric`]) when
///   `allow_dense && !diag_only`.
#[allow(clippy::too_many_arguments)]
fn fit_cascade_metric_with_damping(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    allow_dense: bool,
    max_dense_dim: usize,
    diag_only: bool,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
    fisher_damping: &FisherDampingConfig,
) -> (LowRankDiagMetric, Option<f64>) {
    let dim = incumbent.dim();
    let hist_cap = cascade_hist_cap(dim);
    let (pos, grad) = collect_pooled_histories(states, hist_cap);
    let diag = if pos.len() >= 8 {
        fit_fisher_diagonal_from_history(&pos, &grad, incumbent.inv_mass_diag())
    } else {
        pooled_fisher_diag_with_incumbent(states, dim, Some(incumbent.inv_mass_diag()))
    };
    if diag_only {
        return (LowRankDiagMetric::diagonal(&diag), None);
    }
    fit_metric_from_pooled_histories(
        &pos,
        &grad,
        &diag,
        allow_dense,
        max_dense_dim,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
        fisher_damping,
    )
}

#[allow(clippy::too_many_arguments)]
fn fit_cascade_metric(
    states: &[PooledChainState],
    incumbent: &LowRankDiagMetric,
    allow_dense: bool,
    max_dense_dim: usize,
    diag_only: bool,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    fit_cascade_metric_with_damping(
        states,
        incumbent,
        allow_dense,
        max_dense_dim,
        diag_only,
        corr_thresh_override,
        max_rank_override,
        plate_blocks,
        &FisherDampingConfig::disabled(),
    )
    .0
}

/// Fit the off-diagonal structure that the number of draws supports on top of `diag`.
#[allow(clippy::too_many_arguments)]
pub(super) fn fit_structured_metric(
    pos: &[Vec<f64>],
    grad: &[Vec<f64>],
    diag: &[f64],
    allow_dense: bool,
    max_dense_dim: usize,
    corr_thresh_override: Option<f64>,
    max_rank_override: Option<usize>,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    let dim = diag.len();
    if pos.len() < 48 || dim < 2 {
        return LowRankDiagMetric::diagonal(diag);
    }
    let dense_cap = max_dense_dim.min(MAX_DENSE_SPD_DIM);
    let dense_min = (6 * dim).max(64);
    if allow_dense
        && dim > 100
        && let Some(blocks) = plate_blocks
    {
        let cand = LowRankDiagMetric::fit_plate_shared_fisher_from_history(pos, grad, diag, blocks);
        if cand.has_plate()
            && cand.log_det_inv_mass().is_finite()
            && cand
                .inv_mass_diag()
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        {
            return cand;
        }
    }
    if allow_dense && dim <= dense_cap && pos.len() >= dense_min {
        return LowRankDiagMetric::fit_dense_fisher_from_history(pos, grad, diag);
    }
    let max_rank = max_rank_override.unwrap_or(if dim > 100 { 48 } else { 36 });
    let corr_thresh = corr_thresh_override.unwrap_or(if pos.len() >= 240 { 0.25 } else { 0.32 });
    LowRankDiagMetric::fit_block_diag_low_rank_with_budget(pos, grad, diag, max_rank, corr_thresh)
}

/// Scale- & translation-invariant check that per-chain log-density histories contain no
/// extreme spikes or heavy negative tails. Requires every chain to have at least 8 finite
/// observations.
#[allow(clippy::cast_precision_loss)]
fn check_energy_tail_ok(states: &[PooledChainState], dim: usize) -> bool {
    if states.is_empty() {
        return false;
    }
    let thresh = (6.0 * (0.5 * (dim.max(1) as f64)).sqrt()).max(18.0);
    for st in states {
        let mut lps: Vec<f64> = st
            .window_lps
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if lps.len() < 8 {
            return false;
        }
        lps.sort_by(f64::total_cmp);
        let mid = lps.len() / 2;
        let med = if lps.len() % 2 == 1 {
            lps[mid]
        } else {
            0.5 * (lps[mid - 1] + lps[mid])
        };
        let min_lp = lps[0];
        let max_lp = lps[lps.len() - 1];
        if !med.is_finite()
            || !min_lp.is_finite()
            || !max_lp.is_finite()
            || (med - min_lp) > thresh
            || (max_lp - med) > thresh
        {
            return false;
        }
    }
    true
}

/// Check if the Stage-1 metric and freshly fit candidate metric agree closely in global scale,
/// structure (rank/blocks/dense/plate), per-coordinate diagonal variances, and deterministic
/// non-axis directional quadratic forms.
#[allow(clippy::cast_precision_loss)]
fn metric_is_stable(old: &LowRankDiagMetric, new: &LowRankDiagMetric) -> bool {
    let d = old.dim();
    if d == 0
        || d != new.dim()
        || old.has_dense() != new.has_dense()
        || old.has_plate() != new.has_plate()
        || old.rank() != new.rank()
        || old.num_blocks() != new.num_blocks()
    {
        return false;
    }
    let scale = metric_scale_ratio(old.log_det_inv_mass(), new.log_det_inv_mass(), d);
    if !scale.is_finite() || !(0.80..=1.25).contains(&scale) {
        return false;
    }
    for (&vo, &vn) in old.inv_mass_diag().iter().zip(new.inv_mass_diag().iter()) {
        if !vo.is_finite() || !vn.is_finite() || vo <= 0.0 || vn <= 0.0 {
            return false;
        }
        if (vn / vo).ln().abs() > 0.40 {
            return false;
        }
    }
    if d >= 2 {
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let mut v = vec![0.0_f64; d];
        let mut out_old = vec![0.0_f64; d];
        let mut out_new = vec![0.0_f64; d];
        let check_dir = |v: &[f64], out_old: &mut [f64], out_new: &mut [f64]| -> bool {
            old.apply_inv_mass(v, out_old);
            new.apply_inv_mass(v, out_new);
            let q_old: f64 = v.iter().zip(out_old.iter()).map(|(a, b)| a * b).sum();
            let q_new: f64 = v.iter().zip(out_new.iter()).map(|(a, b)| a * b).sum();
            q_old.is_finite()
                && q_new.is_finite()
                && q_old > 0.0
                && q_new > 0.0
                && (q_new / q_old).ln().abs() <= 0.40
        };
        let step = (d / 16).max(1);
        for i in (0..d - 1).step_by(step) {
            for sign in [1.0_f64, -1.0_f64] {
                v[i] = inv_sqrt2;
                v[i + 1] = sign * inv_sqrt2;
                let ok = check_dir(&v, &mut out_old, &mut out_new);
                v[i] = 0.0;
                v[i + 1] = 0.0;
                if !ok {
                    return false;
                }
            }
        }
        let inv_sqrt_d = (d as f64).sqrt().recip();
        for pat in 0..4_u64 {
            for (i, vi) in v.iter_mut().enumerate() {
                let bit = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ pat.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    >> 63;
                *vi = if bit == 0 { inv_sqrt_d } else { -inv_sqrt_d };
            }
            if !check_dir(&v, &mut out_old, &mut out_new) {
                return false;
            }
        }
    }
    true
}

/// Check whether per-chain step sizes are mutually aligned and settled relative to `final_step_size`.
fn eps_is_aligned(states: &[PooledChainState]) -> bool {
    let mut min_eps = f64::INFINITY;
    let mut max_eps = 0.0_f64;
    for st in states {
        let f_eps = st.final_step_size();
        if !f_eps.is_finite() || f_eps <= 0.0 || !st.eps.is_finite() || st.eps <= 0.0 {
            return false;
        }
        if (st.eps / f_eps).ln().abs() > 0.40 {
            return false;
        }
        min_eps = min_eps.min(f_eps);
        max_eps = max_eps.max(f_eps);
    }
    min_eps.is_finite() && min_eps > 0.0 && (max_eps / min_eps) <= 1.8
}

/// Check whether across-chain split-Rhat on the recent window log-densities is clean (`<= 1.05`).
fn window_lp_rhat_clean(states: &[PooledChainState]) -> bool {
    let n_chains = states.len();
    if n_chains < 2 {
        return false;
    }
    let min_len = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if min_len < 16 {
        return false;
    }
    let mut flat = Vec::with_capacity(n_chains * min_len);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - min_len..];
        if !simd::all_finite(tail) {
            return false;
        }
        flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, min_len);
    let rhat = ws.compute_rhat_contiguous(&flat, n_chains, min_len).value;
    rhat.is_finite() && rhat <= 1.05
}

/// Stage-2 high-D mixing summary across `window_lps` and all coordinates (or symmetry
/// invariants when `symmetry` is active).
#[derive(Clone, Copy, Debug, Default)]
struct Stage2MixingStats {
    lp_rhat: f64,
    lp_ess: f64,
    n_lp_total: usize,
    med_rhat: f64,
    med_ess: f64,
    n_draws_total: usize,
}

/// Measure Stage-2 mixing across `window_lps` and the tail 75% of Stage-2 draws, reusing one
/// [`numenomics_diag::DiagnosticWorkspace`] and contiguous draw buffer across all coordinates.
#[allow(clippy::cast_precision_loss)]
fn measure_stage2_mixing(
    states: &[PooledChainState],
    symmetry: Option<&CoordinateSymmetry>,
) -> Option<Stage2MixingStats> {
    let n_chains = states.len();
    if n_chains < 2 {
        return None;
    }
    let lp_min = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if lp_min < 32 {
        return None;
    }
    let mut lp_flat = Vec::with_capacity(n_chains * lp_min);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - lp_min..];
        if !simd::all_finite(tail) {
            return None;
        }
        lp_flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, lp_min);
    let (lp_rhat, lp_ess) = ws.compute_rhat_and_bulk_ess_contiguous(&lp_flat, n_chains, lp_min);
    let lp_rhat = lp_rhat.value;

    let min_len = states
        .iter()
        .map(|s| s.adapter_histories().0.len())
        .min()
        .unwrap_or(0);
    let tail_len = min_len.saturating_sub(min_len / 4);
    if tail_len < 32 {
        return None;
    }
    let chains: Vec<&[Vec<f64>]> = states
        .iter()
        .map(|s| {
            let h = s.adapter_histories().0;
            &h[h.len() - tail_len..]
        })
        .collect();
    let d = chains[0][0].len();
    if d == 0 {
        return None;
    }

    ws.prepare(n_chains, tail_len);
    let mut flat = Vec::with_capacity(n_chains * tail_len);
    let n_series = symmetry.map_or(d, |s| s.invariants().len());
    let mut rhats = Vec::with_capacity(n_series);
    let mut esss = Vec::with_capacity(n_series);

    if let Some(sym) = symmetry {
        let invariants = sym.invariants();
        if invariants.is_empty() {
            return None;
        }
        for inv in &invariants {
            flat.clear();
            for ch in &chains {
                for x in *ch {
                    let v = inv(x);
                    if !v.is_finite() {
                        return None;
                    }
                    flat.push(v);
                }
            }
            let (rh, es) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, tail_len);
            let rh = rh.value;
            if !rh.is_finite() || !es.is_finite() {
                return None;
            }
            rhats.push(rh);
            esss.push(es);
        }
    } else {
        for coord in 0..d {
            flat.clear();
            for ch in &chains {
                for x in *ch {
                    let v = x[coord];
                    if !v.is_finite() {
                        return None;
                    }
                    flat.push(v);
                }
            }
            let (rh, es) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, tail_len);
            let rh = rh.value;
            if !rh.is_finite() || !es.is_finite() {
                return None;
            }
            rhats.push(rh);
            esss.push(es);
        }
    }

    rhats.sort_by(f64::total_cmp);
    esss.sort_by(f64::total_cmp);
    let med_rhat = rhats[rhats.len() / 2];
    let med_ess = esss[esss.len() / 2];
    Some(Stage2MixingStats {
        lp_rhat,
        lp_ess,
        n_lp_total: lp_min * n_chains,
        med_rhat,
        med_ess,
        n_draws_total: tail_len * n_chains,
    })
}

/// Measure Stage-3 `(lp_rhat, lp_ess, n_lp_total)` across chains.
fn measure_window_lp_mixing(states: &[PooledChainState]) -> Option<(f64, f64, usize)> {
    let n_chains = states.len();
    if n_chains < 2 {
        return None;
    }
    let min_len = states.iter().map(|s| s.window_lps.len()).min().unwrap_or(0);
    if min_len < 32 {
        return None;
    }
    let mut flat = Vec::with_capacity(n_chains * min_len);
    for s in states {
        let tail = &s.window_lps[s.window_lps.len() - min_len..];
        if !simd::all_finite(tail) {
            return None;
        }
        flat.extend_from_slice(tail);
    }
    let mut ws = numenomics_diag::DiagnosticWorkspace::new(n_chains, min_len);
    let (rhat, ess) = ws.compute_rhat_and_bulk_ess_contiguous(&flat, n_chains, min_len);
    let rhat = rhat.value;
    if rhat.is_finite() && ess.is_finite() {
        Some((rhat, ess, min_len * n_chains))
    } else {
        None
    }
}

/// Symmetrize a `PlateShared` block-diagonal metric (`M^{-1} = D^{1/2} (I_K ⊗ B) D^{1/2}`)
/// in `O(K m^2 + m^3)` time with zero `d x d` dense allocation, preserving exact `G`-invariance
/// even when `d > MAX_DENSE_SPD_DIM`.
#[allow(clippy::cast_precision_loss)]
fn symmetrize_plate_metric(
    metric: &LowRankDiagMetric,
    symmetry: &CoordinateSymmetry,
    blocks: &[Vec<usize>],
) -> Option<LowRankDiagMetric> {
    let d = metric.dim();
    if !metric.has_plate() || blocks.len() < 2 {
        return None;
    }
    let m = blocks[0].len();
    if !(2..=MAX_DENSE_SPD_DIM).contains(&m) || blocks.iter().any(|b| b.len() != m) {
        return None;
    }
    let mut seen = vec![false; d];
    for blk in blocks {
        for &idx in blk {
            if idx >= d || seen[idx] {
                return None;
            }
            seen[idx] = true;
        }
    }

    // Two independent orbit probes verify cross-block orbit alignment and flag any intra-block
    // coordinate orbit collisions in O(d).
    let mut p1: Vec<f64> = (0..d)
        .map(|i| 2.0 + ((i as f64 + 1.0) * std::f64::consts::GOLDEN_RATIO).sin())
        .collect();
    let mut p2: Vec<f64> = (0..d)
        .map(|i| 2.0 + ((i as f64 + 1.0) * core::f64::consts::E).cos())
        .collect();
    symmetry.symmetrize_diag(&mut p1);
    symmetry.symmetrize_diag(&mut p2);

    let base = &blocks[0];
    for blk in blocks.iter().skip(1) {
        for r in 0..m {
            if (p1[blk[r]] - p1[base[r]]).abs() > 1e-10 || (p2[blk[r]] - p2[base[r]]).abs() > 1e-10
            {
                return None;
            }
        }
    }

    // Extract the shared `m x m` whitened block `B` directly from `metric` on `blocks[0]`.
    let scales = metric.diag_scales();
    let mut e = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    let mut b_shared = vec![0.0_f64; m * m];
    for c in 0..m {
        let idx_c = base[c];
        let sc = scales[idx_c];
        if !sc.is_finite() || sc <= 0.0 {
            return None;
        }
        e[idx_c] = 1.0;
        metric.apply_inv_mass(&e, &mut col);
        e[idx_c] = 0.0;
        for r in 0..m {
            let idx_r = base[r];
            let sr = scales[idx_r];
            if !sr.is_finite() || sr <= 0.0 {
                return None;
            }
            b_shared[r * m + c] = col[idx_r] / (sr * sc);
        }
    }

    // Exact block-averaged SPD matrix `M_bar = (1/K) sum_h M_hh`.
    let inv_k = (blocks.len() as f64).recip();
    let mut m_bar = vec![0.0_f64; m * m];
    for r in 0..m {
        for c in 0..=r {
            let mut s_prod = 0.0_f64;
            for blk in blocks {
                s_prod += scales[blk[r]] * scales[blk[c]];
            }
            let b_rc = 0.5 * (b_shared[r * m + c] + b_shared[c * m + r]);
            let val = b_rc * (s_prod * inv_k);
            m_bar[r * m + c] = val;
            m_bar[c * m + r] = val;
        }
    }

    // Zero any off-diagonal entry inside `M_bar` whose coordinates either have differing minimal
    // sign-flip supports or collide in an intra-block permutation orbit (preserving strict SPD
    // and guaranteeing exact `G`-invariance).
    let mut intra_collision = vec![false; m];
    for r in 0..m {
        for c in (r + 1)..m {
            if (p1[base[r]] - p1[base[c]]).abs() <= 1e-10
                && (p2[base[r]] - p2[base[c]]).abs() <= 1e-10
            {
                intra_collision[r] = true;
                intra_collision[c] = true;
            }
        }
    }
    // Verify uniform block sign-flip invariance in O(1) `align` calls when `base` is itself
    // the minimal-support pure sign flip of `base[0]` (no strict subset `S ⊂ base` can be a
    // pure sign flip, else `S` or `base \ S` would strictly beat minimality). Fall back to
    // per-coordinate support checks only for externally supplied `ModelGraph` plates.
    let mut base_sorted = base.clone();
    base_sorted.sort_unstable();
    let uniform_block_flip =
        crate::cascade::engine::minimal_pure_sign_flip_support(symmetry, d, base[0])
            .is_some_and(|sup| sup == base_sorted);
    let sign_supports: Option<Vec<Option<Vec<usize>>>> = if uniform_block_flip {
        None
    } else {
        Some(
            base.iter()
                .map(|&idx| {
                    crate::cascade::engine::minimal_pure_sign_flip_support(symmetry, d, idx)
                })
                .collect(),
        )
    };
    for r in 0..m {
        for c in (r + 1)..m {
            let sign_mismatch = sign_supports
                .as_ref()
                .is_some_and(|sups| sups[r].is_none() || sups[r] != sups[c]);
            if intra_collision[r] || intra_collision[c] || sign_mismatch {
                m_bar[r * m + c] = 0.0;
                m_bar[c * m + r] = 0.0;
            }
        }
    }

    let mut diag_sym = metric.inv_mass_diag().to_vec();
    symmetry.symmetrize_diag(&mut diag_sym);
    for r in 0..m {
        let d_rr = if intra_collision[r] {
            diag_sym[base[r]]
        } else {
            m_bar[r * m + r]
        };
        if !d_rr.is_finite() || d_rr <= 0.0 {
            return None;
        }
        m_bar[r * m + r] = d_rr;
        for blk in blocks {
            diag_sym[blk[r]] = d_rr;
        }
    }
    let inv_sqrt: Vec<f64> = (0..m).map(|r| m_bar[r * m + r].sqrt().recip()).collect();
    let mut corr = vec![0.0_f64; m * m];
    for r in 0..m {
        corr[r * m + r] = 1.0;
        for c in 0..r {
            let v = (m_bar[r * m + c] * inv_sqrt[r] * inv_sqrt[c]).clamp(-0.999_999, 0.999_999);
            corr[r * m + c] = v;
            corr[c * m + r] = v;
        }
    }
    numenomics_ir::linalg::cholesky_f64(&mut corr, m).ok()?;
    let out = LowRankDiagMetric::from_plate_shared_blocks(&diag_sym, blocks.to_vec(), &corr);
    out.has_plate().then_some(out)
}

/// Project a fitted [`LowRankDiagMetric`] onto the exact `G`-invariant SPD subspace via
/// Reynolds averaging ([`CoordinateSymmetry::symmetrize_spd`]), eliminating cross-copy metric
/// distortion when chains traverse connected symmetry copies.
///
/// For `PlateShared` block-diagonal metrics (including `d > MAX_DENSE_SPD_DIM`), preserves and
/// averages the shared `m x m` block in `O(K m^2 + m^3)` instead of collapsing to diagonal.
/// Otherwise respects `allow_dense` and the fitted metric structure via the Anneal-verified
/// `symmetrize_metric_use_dense` gate: only materializes a dense `d × d` Reynolds projection when
/// `allow_dense` is true and `metric.has_dense()` holds.
fn symmetrize_metric(
    metric: LowRankDiagMetric,
    symmetry: &CoordinateSymmetry,
    allow_dense: bool,
    plate_blocks: Option<&[Vec<usize>]>,
) -> LowRankDiagMetric {
    let d = metric.dim();
    if d < 2 {
        return metric;
    }
    if metric.has_plate()
        && let Some(blocks) = plate_blocks
        && let Some(sym_plate) = symmetrize_plate_metric(&metric, symmetry, blocks)
    {
        return sym_plate;
    }
    let use_dense = numenomics_kernels::coordinate_symmetry::symmetrize_metric_use_dense(
        u32::from(allow_dense),
        u32::from(metric.has_dense()),
        u32::try_from(d).unwrap_or(u32::MAX),
        u32::try_from(MAX_DENSE_SPD_DIM).unwrap_or(u32::MAX),
    ) == 1;
    if !use_dense {
        let mut diag = metric.inv_mass_diag().to_vec();
        symmetry.symmetrize_diag(&mut diag);
        return LowRankDiagMetric::diagonal(&diag);
    }
    let mut mat = vec![0.0_f64; d * d];
    let mut e = vec![0.0_f64; d];
    let mut col = vec![0.0_f64; d];
    for j in 0..d {
        e[j] = 1.0;
        metric.apply_inv_mass(&e, &mut col);
        e[j] = 0.0;
        for i in 0..d {
            mat[i * d + j] = col[i];
        }
    }
    symmetry.symmetrize_spd(&mut mat, d);

    let mut diag = vec![0.0_f64; d];
    for i in 0..d {
        let v = mat[i * d + i];
        if !v.is_finite() || v <= 0.0 {
            let mut fallback = metric.inv_mass_diag().to_vec();
            symmetry.symmetrize_diag(&mut fallback);
            return LowRankDiagMetric::diagonal(&fallback);
        }
        diag[i] = v;
    }
    let inv_sqrt: Vec<f64> = diag.iter().map(|v| v.sqrt().recip()).collect();
    let mut corr = vec![0.0_f64; d * d];
    for i in 0..d {
        corr[i * d + i] = 1.0;
        for j in 0..i {
            let v = (mat[i * d + j] * inv_sqrt[i] * inv_sqrt[j]).clamp(-0.999_999, 0.999_999);
            corr[i * d + j] = v;
            corr[j * d + i] = v;
        }
    }
    if numenomics_ir::linalg::cholesky_f64(&mut corr, d).is_ok() {
        LowRankDiagMetric::from_dense_cholesky(&diag, &corr)
    } else {
        LowRankDiagMetric::diagonal(&diag)
    }
}

/// Move chains into one copy of the posterior, so that the metric fitted to all of them fits each.
fn align_states(
    states: &mut [PooledChainState],
    symmetry: Option<&CoordinateSymmetry>,
    log_density: impl FnMut(&[f64]) -> f64,
) {
    let Some(symmetry) = symmetry else { return };
    let chains: Vec<&[Vec<f64>]> = states.iter().map(|s| s.adapter_histories().0).collect();
    if chains.iter().any(|c| c.is_empty()) {
        return;
    }
    let moves = align_chains(&chains, symmetry, log_density);
    for (state, g) in states.iter_mut().zip(moves) {
        if let Some(g) = g {
            state.map_coordinates(|x| g.apply(x));
        }
    }
}

/// Minimum local log-mass deficit (in nats, `log Z_bulk - log Z_cand >= 10.0`, i.e. `> 22,000x`
/// smaller posterior mass) required before rescuing a collapsed high-density singularity chain.
const COLLAPSED_SINGULARITY_MASS_DEFICIT_NATS: f64 = 10.0;
/// Maximum dimension for exact `O(d)` central-difference Hessian Laplace verification inside
/// [`augment_plan_with_collapsed_singularity_rescues`] (only invoked when the zero-eval pre-screen
/// flags a strict-minority candidate chain).
const COLLAPSED_LAPLACE_MAX_DIM: usize = 320;

/// Whether Phase-0 scouting certified a strictly single surviving basin with zero converged pruned
/// modes (`basins.len() == 1 && !pruned_basins.iter().any(|b| b.converged)`). Unconverged tail
/// stalls in `pruned_basins` match [`basins_to_weigh`]'s convention and do not indicate a second
/// stationary mode.
#[inline]
fn is_strictly_unimodal_scout(
    basins: &[DiscoveredBasin],
    pruned_basins: &[DiscoveredBasin],
) -> bool {
    basins.len() == 1 && !pruned_basins.iter().any(|b| b.converged)
}

/// Asymptotic digamma function `psi(x)` for `x > 0` (accurate to `< 1e-11` via recurrence shift
/// to `x >= 8` followed by the Euler-Maclaurin expansion).
fn digamma_approx(mut x: f64) -> f64 {
    let mut acc = 0.0_f64;
    while x < 8.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    acc + x.ln() - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 / 252.0))
}

/// Antithetic variational ELBO lower bound `E_q[log p_tilde(x) - log q(x)] - 2.5 * SE` under a
/// `LowRankDiagMetric` Gaussian proposal `q = N(mu, metric.inv_mass)` using `M = 16` antithetic
/// pairs (`32` evaluations).
///
/// By Jensen's inequality, `ELBO(q) <= log Z` for any target distribution (Gaussian, skewed or
/// bounded like InvGamma, Student-t, or indefinite bilinear SEM). Fails closed (`None`) if any
/// probe hits a non-finite value or if `metric.log_det_inv_mass()` is non-finite.
#[allow(clippy::cast_precision_loss)]
fn elbo_antithetic_metric(
    eval_grad: &mut dyn FnMut(&[f64], &mut [f64]) -> f64,
    exhausted: &dyn Fn() -> bool,
    mu: &[f64],
    q_metric: &LowRankDiagMetric,
    scale: f64,
    seed: u64,
    tag: u32,
) -> Option<f64> {
    const N_PAIRS: usize = 16;
    let d = mu.len();
    let ld_half = 0.5 * q_metric.log_det_inv_mass() + (d as f64) * scale.ln();
    if d == 0 || !scale.is_finite() || scale <= 0.0 || !ld_half.is_finite() || exhausted() {
        return None;
    }
    let mut rng = numenomics_core::rng::Substream::new(
        seed ^ 0x454C_424F_4D45_5452_u64,
        PhaseDomain::Pilot,
        tag,
        d as u64,
    );
    let mut z = vec![0.0_f64; d];
    let mut lz = vec![0.0_f64; d];
    let mut x_pos = vec![0.0_f64; d];
    let mut x_neg = vec![0.0_f64; d];
    let mut g_tmp = vec![0.0_f64; d];
    let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let const_term = (d as f64) * half_log_2pi + ld_half;

    let mut pair_vals = [0.0_f64; N_PAIRS];
    for pv in &mut pair_vals {
        if exhausted() {
            return None;
        }
        rng.fill_normal_f64(&mut z);
        q_metric.apply_whiten_forward(&z, &mut lz);
        let mut z_sq = 0.0_f64;
        for i in 0..d {
            z_sq += z[i] * z[i];
            let step_i = scale * lz[i];
            x_pos[i] = mu[i] + step_i;
            x_neg[i] = mu[i] - step_i;
        }
        if !x_pos.iter().all(|v| v.is_finite()) || !x_neg.iter().all(|v| v.is_finite()) {
            return None;
        }
        let lp_pos = eval_grad(&x_pos, &mut g_tmp);
        if exhausted() || !lp_pos.is_finite() {
            return None;
        }
        let lp_neg = eval_grad(&x_neg, &mut g_tmp);
        if exhausted() || !lp_neg.is_finite() {
            return None;
        }
        // `-log q(mu +/- L z) = (d/2) ln(2*pi) + 0.5 * ln det(Sigma) + 0.5 * ||z||^2`.
        *pv = 0.5 * (lp_pos + lp_neg) + const_term + 0.5 * z_sq;
    }

    let n_f = N_PAIRS as f64;
    let mean = pair_vals.iter().sum::<f64>() / n_f;
    let var = pair_vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
    let se = (var.max(0.0) / n_f).sqrt();
    let lb = mean - 2.5 * se;
    lb.is_finite().then_some(lb)
}

/// Variational ELBO lower bound `L_donor <= log Z_donor` fitted strictly to the pooled healthy
/// donor chains' settled draws: evaluates both a diagonal proposal `N(mu, diag(s^2))` (zero
/// sample-correlation overfitting in small-`n` regimes) and a Fisher-structured proposal
/// `fit_structured_metric(donor_pos, donor_grad)` (capturing block/low-rank correlations in
/// high-D hierarchical/SEM posteriors such as `D = 220`), keeping the tighter valid lower bound.
///
/// Each proposal satisfies `ELBO(q) <= log Z_donor` by Jensen's inequality (with `-2.5 * SE`
/// finite-sample margin across antithetic pairs), costs `32..96` target evaluations, and fails
/// closed (`None`) if probes are non-finite.
#[allow(clippy::cast_precision_loss)]
fn donor_elbo_lower_bound(
    eval_grad: &mut dyn FnMut(&[f64], &mut [f64]) -> f64,
    exhausted: &dyn Fn() -> bool,
    donor_tail_pos: &[Vec<f64>],
    donor_all_pos: &[Vec<f64>],
    donor_all_grad: &[Vec<f64>],
    incumbent_metric: &LowRankDiagMetric,
    seed: u64,
) -> Option<f64> {
    let n = donor_tail_pos.len();
    let d = incumbent_metric.dim();
    if n < 8
        || donor_all_pos.len() < 8
        || donor_all_grad.len() != donor_all_pos.len()
        || d == 0
        || d > COLLAPSED_LAPLACE_MAX_DIM
        || exhausted()
    {
        return None;
    }
    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let mut mu = vec![0.0_f64; d];
    for x in donor_tail_pos {
        for (m, &xj) in mu.iter_mut().zip(x) {
            *m += xj;
        }
    }
    for m in &mut mu {
        *m *= inv_n;
        if !m.is_finite() {
            return None;
        }
    }
    let mut diag_var = vec![0.0_f64; d];
    for j in 0..d {
        let var_j = donor_tail_pos
            .iter()
            .map(|x| (x[j] - mu[j]).powi(2))
            .sum::<f64>()
            * inv_nm1;
        if !var_j.is_finite() || var_j <= 1e-30 {
            return None;
        }
        diag_var[j] = var_j;
    }

    // 1. Diagonal Gaussian proposal `q_diag = N(mu, diag(var))` (no correlation overfitting).
    let diag_metric = LowRankDiagMetric::diagonal(&diag_var);
    let mut best_elbo =
        elbo_antithetic_metric(eval_grad, exhausted, &mu, &diag_metric, 1.0, seed, 1);

    // 2. Fisher-structured donor-only proposal fitted strictly from donor `(pos, grad)` draws
    //    (captures dense / block-diagonal / low-rank correlations without candidate contamination),
    //    evaluated at `scale in {1.0, 0.85}` (both valid Jensen lower bounds; `0.85` avoids tail
    //    overshoot in curved/indefinite high-D posteriors).
    let fisher_diag = fit_fisher_diagonal_from_history(
        donor_all_pos,
        donor_all_grad,
        incumbent_metric.inv_mass_diag(),
    );
    let structured_metric = fit_structured_metric(
        donor_all_pos,
        donor_all_grad,
        &fisher_diag,
        true,
        COLLAPSED_LAPLACE_MAX_DIM,
        None,
        None,
        None,
    );
    if structured_metric.has_dense()
        || structured_metric.has_plate()
        || structured_metric.rank() > 0
    {
        for (tag, scale) in [(2_u32, 1.0_f64), (3_u32, 0.85_f64)] {
            if let Some(lb) = elbo_antithetic_metric(
                eval_grad,
                exhausted,
                &mu,
                &structured_metric,
                scale,
                seed,
                tag,
            ) {
                best_elbo = Some(best_elbo.map_or(lb, |prev| prev.max(lb)));
            }
        }
    }

    best_elbo
}

/// Out-of-sample split-half unit-triangular Maximum-Entropy upper bound on `H(p_c)`.
///
/// Fits a fixed unit-determinant lower-triangular linear residual map `y_{order[r]} = x_{order[r]}
/// - b_r^T x_{S_r}` (`|S_r| <= 3`, `|corr| >= 0.35`, mild ridge damping `1e-2`) strictly on the
/// first half `fit = pos[..n/2]`, then evaluates the residual variances `Var(y_j)` strictly
/// out-of-sample on the second half `eval = pos[n/2..]`. Because `|det A| == 1` identically and
/// `A` is fixed independently of `eval`, `H(p_c) = H(A p_c) <= sum_j H_Gauss(Var_{p_c}(y_j))`
/// holds for any distribution (Gaussian, Student-t, Cauchy, rotated, or indefinite) while
/// capturing low-dimensional strong correlations such as Heywood necks `xi[i] ~ (X_i - nu)/lambda`.
#[allow(clippy::cast_precision_loss)]
fn split_half_unit_triangular_log_var_sum(
    fit: &[Vec<f64>],
    eval: &[Vec<f64>],
    d: usize,
) -> Option<f64> {
    const MAX_PARENTS_CAP: usize = 4;
    const MIN_ABS_CORR: f64 = 0.35;
    let nf = fit.len();
    let ne = eval.len();
    if nf < 8 || ne < 8 || d == 0 {
        return None;
    }
    let max_parents = (nf / 8).clamp(1, MAX_PARENTS_CAP);
    let inv_nf = 1.0 / (nf as f64);
    let inv_nfm1 = 1.0 / ((nf - 1) as f64);
    let mut mu_f = vec![0.0_f64; d];
    let mut sd_f = vec![0.0_f64; d];
    for j in 0..d {
        let m = fit.iter().map(|x| x[j]).sum::<f64>() * inv_nf;
        let v = fit.iter().map(|x| (x[j] - m).powi(2)).sum::<f64>() * inv_nfm1;
        if !m.is_finite() || !v.is_finite() || v <= 1e-30 {
            return None;
        }
        mu_f[j] = m;
        sd_f[j] = v.sqrt();
    }
    let mut z_fit = vec![0.0_f64; d * nf];
    for j in 0..d {
        let m = mu_f[j];
        let inv_s = sd_f[j].recip();
        let col = &mut z_fit[j * nf..(j + 1) * nf];
        for (t, x) in fit.iter().enumerate() {
            col[t] = (x[j] - m) * inv_s;
        }
    }
    let mut corr = vec![0.0_f64; d * d];
    let mut scores = vec![0.0_f64; d];
    for i in 0..d {
        corr[i * d + i] = 1.0;
        let ci = &z_fit[i * nf..(i + 1) * nf];
        for j in (i + 1)..d {
            let cj = &z_fit[j * nf..(j + 1) * nf];
            let r = (simd::dot(ci, cj) * inv_nfm1).clamp(-1.0, 1.0);
            corr[i * d + j] = r;
            corr[j * d + i] = r;
            let r2 = r * r;
            scores[i] += r2;
            scores[j] += r2;
        }
    }
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let inv_ne = 1.0 / (ne as f64);
    let inv_nem1 = 1.0 / ((ne - 1) as f64);
    let mut res = vec![0.0_f64; ne];
    let mut res_fit = vec![0.0_f64; nf];
    let mut sum_log_var = 0.0_f64;
    for pos_r in 0..d {
        let j = order[pos_r];
        // Orthogonal Matching Pursuit (OMP) over `order[..pos_r]` on `fit`: pick up to
        // `max_parents` non-collinear earlier coordinates (`|partial_corr| >= MIN_ABS_CORR`) so
        // multi-driver manifolds like `xi[i] = (X_i - nu_x) / lambda_x` span all active drivers
        // rather than picking redundant collinear copies of a single coordinate.
        let mut parents: Vec<usize> = Vec::with_capacity(max_parents);
        res_fit.copy_from_slice(&z_fit[j * nf..(j + 1) * nf]);
        let mut orth_basis: Vec<Vec<f64>> = Vec::with_capacity(max_parents);
        for _ in 0..max_parents {
            let res_norm_sq = simd::dot(&res_fit, &res_fit);
            if res_norm_sq <= 1e-12 {
                break;
            }
            let res_norm = res_norm_sq.sqrt();
            let mut best_p = None;
            let mut best_abs_c = MIN_ABS_CORR;
            for &p in &order[..pos_r] {
                if parents.contains(&p) {
                    continue;
                }
                let cp = &z_fit[p * nf..(p + 1) * nf];
                let c = (simd::dot(&res_fit, cp) / (res_norm * ((nf - 1) as f64).sqrt())).abs();
                if c > best_abs_c {
                    best_abs_c = c;
                    best_p = Some(p);
                }
            }
            let Some(p_sel) = best_p else {
                break;
            };
            parents.push(p_sel);
            // Gram-Schmidt orthogonalize `z_fit[p_sel]` against prior basis and project out `res_fit`.
            let mut v = z_fit[p_sel * nf..(p_sel + 1) * nf].to_vec();
            for q in &orth_basis {
                let proj = simd::dot(&v, q);
                for (vi, &qi) in v.iter_mut().zip(q) {
                    *vi -= proj * qi;
                }
            }
            let v_norm = simd::dot(&v, &v).sqrt();
            if v_norm <= 1e-10 {
                parents.pop();
                break;
            }
            for vi in &mut v {
                *vi /= v_norm;
            }
            let r_proj = simd::dot(&res_fit, &v);
            for (ri, &vi) in res_fit.iter_mut().zip(&v) {
                *ri -= r_proj * vi;
            }
            orth_basis.push(v);
        }

        let k = parents.len();
        if k == 0 {
            let m = eval.iter().map(|x| x[j]).sum::<f64>() * inv_ne;
            let v = eval.iter().map(|x| (x[j] - m).powi(2)).sum::<f64>() * inv_nem1;
            if !v.is_finite() || v <= 1e-30 {
                return None;
            }
            sum_log_var += v.ln();
            continue;
        }

        let mut a_mat = vec![0.0_f64; k * k];
        let mut rhs = vec![0.0_f64; k];
        for a in 0..k {
            let pa = parents[a];
            rhs[a] = corr[j * d + pa];
            for b in 0..k {
                let pb = parents[b];
                a_mat[a * k + b] = corr[pa * d + pb] + if a == b { 1e-6 } else { 0.0 };
            }
        }
        let mut beta_raw = [0.0_f64; MAX_PARENTS_CAP];
        if numenomics_ir::linalg::cholesky_f64(&mut a_mat, k).is_ok() {
            let beta_std = crate::linalg::chol_solve(&a_mat, k, &rhs);
            for a in 0..k {
                let br = beta_std[a] * (sd_f[j] / sd_f[parents[a]]);
                if !br.is_finite() {
                    return None;
                }
                beta_raw[a] = br;
            }
        }

        let mut m_res = 0.0_f64;
        for (t, x) in eval.iter().enumerate() {
            let mut val = x[j];
            for a in 0..k {
                val -= beta_raw[a] * x[parents[a]];
            }
            res[t] = val;
            m_res += val;
        }
        m_res *= inv_ne;
        let v_res = res.iter().map(|&v| (v - m_res).powi(2)).sum::<f64>() * inv_nem1;
        if !v_res.is_finite() || v_res <= 1e-30 {
            return None;
        }
        sum_log_var += v_res.ln();
    }
    sum_log_var.is_finite().then_some(sum_log_var)
}

/// Candidate Maximum-Entropy upper bound `U_maxent >= log Z_cand` (exact `2*pi` normalization)
/// estimated from the candidate chain's adapter history:
/// `E[log p_tilde(x)] + (d/2) ln(2*pi*e) + 0.5 * sum_j ln(var_j) + digamma_bias + 2*SE`.
///
/// Evaluates both the coordinate-wise diagonal bound (`max(var_full_j, var_tail_j)`) and the
/// out-of-sample split-half unit-triangular bound (`|det A| == 1`, capturing correlated Heywood
/// necks where `xi[i]` collapses onto `(X_i - nu)/lambda` while marginal variances stay large),
/// taking their minimum (both are valid upper bounds on `log Z_cand` under equilibrium draws).
/// Applies exact chi-squared/digamma log-variance bias correction and a `2 * sqrt(d / (2*(m-1)))`
/// upper margin. Fails closed (`None`) if `window_moves < 4` or any coordinate variance is
/// degenerate/non-finite.
#[allow(clippy::cast_precision_loss)]
fn candidate_maxent_upper_bound(
    pos: &[Vec<f64>],
    lps_tail: &[f64],
    window_moves: usize,
) -> Option<f64> {
    let n = pos.len();
    if n < 16 || window_moves < 4 {
        return None;
    }
    let d = pos[0].len();
    if d == 0 {
        return None;
    }
    let tail_start = n / 2;
    let fit_pos = &pos[..tail_start];
    let tail_pos = &pos[tail_start..];
    let m = tail_pos.len();
    if m < 8 {
        return None;
    }
    let mut finite_lps: Vec<f64> = lps_tail.iter().copied().filter(|v| v.is_finite()).collect();
    if finite_lps.len() < 4 {
        return None;
    }
    let mean_lp = finite_lps.iter().sum::<f64>() / (finite_lps.len() as f64);
    finite_lps.sort_by(f64::total_cmp);
    let mid = finite_lps.len() / 2;
    let med_lp = if finite_lps.len().is_multiple_of(2) {
        0.5 * (finite_lps[mid - 1] + finite_lps[mid])
    } else {
        finite_lps[mid]
    };
    let lp_bar = mean_lp.max(med_lp);

    let inv_n = 1.0 / (n as f64);
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    let inv_m = 1.0 / (m as f64);
    let inv_mm1 = 1.0 / ((m - 1) as f64);
    let mut sum_log_var_diag = 0.0_f64;
    for j in 0..d {
        let mean_full = pos.iter().map(|p| p[j]).sum::<f64>() * inv_n;
        let var_full = pos.iter().map(|p| (p[j] - mean_full).powi(2)).sum::<f64>() * inv_nm1;
        let mean_tail = tail_pos.iter().map(|p| p[j]).sum::<f64>() * inv_m;
        let var_tail = tail_pos
            .iter()
            .map(|p| (p[j] - mean_tail).powi(2))
            .sum::<f64>()
            * inv_mm1;
        let vj = var_full.max(var_tail);
        if !vj.is_finite() || vj <= 1e-30 {
            return None;
        }
        sum_log_var_diag += vj.ln();
    }

    let best_sum_log_var =
        if let Some(sum_tri) = split_half_unit_triangular_log_var_sum(fit_pos, tail_pos, d) {
            sum_log_var_diag.min(sum_tri)
        } else {
            sum_log_var_diag
        };

    let dof = 0.5 * ((m - 1) as f64);
    let digamma_bias = 0.5 * (d as f64) * (dof.ln() - digamma_approx(dof)).max(0.0);
    let se_margin = 2.0 * ((d as f64) / (2.0 * ((m - 1) as f64))).sqrt();
    let half_log_2pi_e = 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln();
    let u_maxent =
        lp_bar + (d as f64) * half_log_2pi_e + 0.5 * best_sum_log_var + digamma_bias + se_margin;
    u_maxent.is_finite().then_some(u_maxent)
}

/// Uncapped exact Gaussian Laplace log-mass at `x` (exact `2*pi` normalization) used solely as a
/// secondary upper guard for SPD candidates (`max(U_maxent, U_laplace_spd)`), so off-mode
/// Gaussian starts are still bounded accurately before their draws span the mode.
///
/// Strictly returns `None` when `-H(x)` is non-SPD, `d > COLLAPSED_LAPLACE_MAX_DIM`, or budget
/// is exhausted; never falls back to indefinite eigendecomposition or diagonal heuristics.
#[allow(clippy::cast_precision_loss)]
fn candidate_spd_laplace_upper_bound(
    eval_grad: &mut dyn FnMut(&[f64], &mut [f64]) -> f64,
    exhausted: &dyn Fn() -> bool,
    x: &[f64],
    scales: &[f64],
) -> Option<f64> {
    let d = x.len();
    if d == 0 || d > COLLAPSED_LAPLACE_MAX_DIM || exhausted() {
        return None;
    }
    let mut g0 = vec![0.0_f64; d];
    let lp0 = eval_grad(x, &mut g0);
    if exhausted() || !lp0.is_finite() || !g0.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut p = vec![0.0_f64; d * d];
    let mut xp = x.to_vec();
    let mut gp = vec![0.0_f64; d];
    let mut gm = vec![0.0_f64; d];
    for j in 0..d {
        let h = (1e-4 * scales[j].clamp(1e-4, 1e2)).max(1e-6);
        xp[j] = x[j] + h;
        let lpp = eval_grad(&xp, &mut gp);
        xp[j] = x[j] - h;
        let lpm = eval_grad(&xp, &mut gm);
        xp[j] = x[j];
        if exhausted()
            || !lpp.is_finite()
            || !lpm.is_finite()
            || !gp.iter().all(|v| v.is_finite())
            || !gm.iter().all(|v| v.is_finite())
        {
            return None;
        }
        let inv_2h = 0.5 / h;
        for i in 0..d {
            p[i * d + j] = (gm[i] - gp[i]) * inv_2h;
        }
    }
    for i in 0..d {
        for j in 0..i {
            let v = f64::midpoint(p[i * d + j], p[j * d + i]);
            p[i * d + j] = v;
            p[j * d + i] = v;
        }
    }
    let mut chol = p;
    if numenomics_ir::linalg::cholesky_f64(&mut chol, d).is_err() {
        return None;
    }
    let log_det_p: f64 = (0..d).map(|i| 2.0 * chol[i * d + i].ln()).sum();
    let delta = crate::linalg::chol_solve(&chol, d, &g0);
    let raw_quad = g0
        .iter()
        .zip(&delta)
        .map(|(a, b)| a * b)
        .sum::<f64>()
        .max(0.0);
    let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    let log_z = lp0 + 0.5 * raw_quad - 0.5 * log_det_p + (d as f64) * half_log_2pi;
    log_z.is_finite().then_some(log_z)
}

/// Detect and schedule warmup-only rescues for strict-minority chains trapped in a
/// vanishing-volume, high-density singularity neck (e.g., Heywood zero-variance collapse in
/// factor analysis / SEM where `sigma -> 0` drives point `log p` sharply upward while local
/// curvature blows up, step size collapses, and posterior volume vanishes).
///
/// Strictly warmup-only (before metric/step-size freeze), zero extra target evaluations unless the
/// cheap pre-screen flags a strict-minority candidate chain, and fail-closed on:
/// - non-unimodal scouts (`basins.len() != 1` or any converged pruned basin),
/// - empty/short adapter histories (e.g. Stage 3 — requires `>= 16` paired `(pos, grad)` draws),
/// - small chain counts (`C < 3`) or low dimensions (`d < 4`), and
/// - equal-mass narrow modes, heavy-tailed modes, Neal's funnel necks, or heavier narrow modes:
///   requires `L_donor - U_cand >= 10.0` nats comparing a donor Gaussian variational ELBO lower
///   bound (`donor_elbo_lower_bound`) against the candidate's Maximum-Entropy + optional SPD
///   Laplace upper bound (`max(candidate_maxent_upper_bound, candidate_spd_laplace_upper_bound)`),
///   both using exact `2*pi` normalization. Note that the MaxEnt bound relies on near-equilibrium
///   finite-sample draws with chi-squared/digamma bias and SE margins.
#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn augment_plan_with_collapsed_singularity_rescues(
    states: &[PooledChainState],
    metric: &LowRankDiagMetric,
    plan: &mut [Option<(usize, Vec<f64>)>],
    is_unimodal_scout: bool,
    seed: u64,
    barrier_idx: u64,
    eval_grad: Option<&mut dyn FnMut(&[f64], &mut [f64]) -> f64>,
    exhausted: &dyn Fn() -> bool,
) {
    let c = states.len();
    let d = metric.dim();
    if !is_unimodal_scout || c < 3 || d < 4 {
        return;
    }

    let median_val = |xs: &mut [f64]| -> Option<f64> {
        if xs.is_empty() {
            return None;
        }
        xs.sort_by(f64::total_cmp);
        let mid = xs.len() / 2;
        Some(if xs.len().is_multiple_of(2) {
            0.5 * (xs[mid - 1] + xs[mid])
        } else {
            xs[mid]
        })
    };

    let mut eps_vals = vec![f64::NAN; c];
    let mut med_lps = vec![f64::NAN; c];
    let mut log_vol_gs = vec![f64::NAN; c];
    let mut rms_wgs = vec![f64::NAN; c];
    let mut chain_means: Vec<Option<Vec<f64>>> = vec![None; c];
    let mut chain_scales: Vec<Option<Vec<f64>>> = vec![None; c];
    let mut wg_buf = vec![0.0_f64; d];

    for (i, st) in states.iter().enumerate() {
        if plan[i].is_some() {
            continue;
        }
        let eps_i = if st.eps.is_finite() && st.eps > 0.0 {
            st.final_step_size().min(st.eps)
        } else {
            st.final_step_size()
        };
        if !(eps_i.is_finite() && eps_i > 0.0) {
            continue;
        }
        // Strictly require paired `(pos, grad)` adapter histories (`n >= 16`): fail closed when
        // adapter histories are empty (e.g. Stage 3) so we NEVER rescue without volume evidence.
        let (pos, grads) = st.adapter_histories();
        if pos.len() < 16 || grads.len() != pos.len() {
            continue;
        }
        let lp_hist = st.adapter_lp_hist();
        let mut lps: Vec<f64> = if lp_hist.len() == pos.len() {
            lp_hist.iter().copied().filter(|v| v.is_finite()).collect()
        } else {
            st.window_lps
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect()
        };
        let med_lp = median_val(&mut lps)
            .or_else(|| st.lp.is_finite().then_some(st.lp))
            .unwrap_or(f64::NAN);
        if !med_lp.is_finite() {
            continue;
        }

        let n = grads.len();
        let inv_n = 1.0 / (n as f64);
        // Evaluate local Laplace at the settled second-half mean (`tail_n >= 8`) so early
        // off-mode burn-in transients do not pull the evaluation point off the local mode or
        // inflate finite-difference scales.
        let tail_start = n / 2;
        let tail_pos = &pos[tail_start..];
        let tail_grads = &grads[tail_start..];
        let tail_n = tail_grads.len();
        let inv_tail_n = 1.0 / (tail_n as f64);
        let inv_tail_nm1 = 1.0 / ((tail_n - 1) as f64);
        let mut lvg = 0.0_f64;
        let mut mean = vec![0.0_f64; d];
        let mut scales = vec![0.0_f64; d];
        for j in 0..d {
            let mean_x = tail_pos.iter().map(|p| p[j]).sum::<f64>() * inv_tail_n;
            let mean_g = tail_grads.iter().map(|g| g[j]).sum::<f64>() * inv_tail_n;
            let var_g = tail_grads
                .iter()
                .map(|g| (g[j] - mean_g).powi(2))
                .sum::<f64>()
                * inv_tail_nm1;
            let vg = var_g.max(1e-30);
            mean[j] = mean_x;
            scales[j] = vg.sqrt().recip();
            lvg -= 0.5 * vg.ln();
        }
        let mut wg_sq_sum = 0.0_f64;
        for g in grads {
            metric.apply_whiten_force(g, &mut wg_buf);
            wg_sq_sum += simd::dot(&wg_buf, &wg_buf);
        }
        let rms_wg = (wg_sq_sum * inv_n).sqrt();
        if !lvg.is_finite() || !rms_wg.is_finite() {
            continue;
        }
        eps_vals[i] = eps_i;
        med_lps[i] = med_lp;
        log_vol_gs[i] = lvg;
        rms_wgs[i] = rms_wg;
        chain_means[i] = Some(mean);
        chain_scales[i] = Some(scales);
    }

    let mut valid_eps: Vec<f64> = eps_vals.iter().copied().filter(|v| v.is_finite()).collect();
    let mut valid_lps: Vec<f64> = med_lps.iter().copied().filter(|v| v.is_finite()).collect();
    let mut valid_lvg: Vec<f64> = log_vol_gs
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let mut valid_wgs: Vec<f64> = rms_wgs.iter().copied().filter(|v| v.is_finite()).collect();
    if valid_eps.len() < 3 || valid_lps.len() < 3 || valid_lvg.len() < 3 || valid_wgs.len() < 3 {
        return;
    }
    let Some(ref_eps) = median_val(&mut valid_eps) else {
        return;
    };
    let Some(ref_lp) = median_val(&mut valid_lps) else {
        return;
    };
    let Some(ref_lvg) = median_val(&mut valid_lvg) else {
        return;
    };
    let Some(ref_wg) = median_val(&mut valid_wgs) else {
        return;
    };

    let lp_surge_thresh = 20.0_f64.max(0.25 * (d as f64));
    let mut candidates = Vec::new();
    let mut donors = Vec::new();
    for i in 0..c {
        if plan[i].is_some() || !eps_vals[i].is_finite() {
            continue;
        }
        let eps_ratio = eps_vals[i] / ref_eps.max(1e-12);
        let lp_surge = med_lps[i] - ref_lp;
        let diag_vol_drop = ref_lvg - log_vol_gs[i];
        let wg_ratio = rms_wgs[i] / ref_wg.max(1e-12);

        // Zero-eval pre-screen: collapsed step size, runaway high point log-density, substantial
        // curvature-volume collapse, and whitened gradient blow-up.
        let pre_flagged = eps_ratio <= 0.40
            && lp_surge >= lp_surge_thresh
            && diag_vol_drop >= 0.5 * lp_surge_thresh
            && wg_ratio >= 1.5;

        if pre_flagged {
            candidates.push(i);
        } else if eps_ratio >= 0.50 && states[i].window_moves >= 3 {
            donors.push(i);
        }
    }

    if candidates.is_empty() || donors.len() < 2 || candidates.len() >= donors.len() {
        return;
    }

    // Mass-deficit verification via Donor ELBO Lower Bound vs. Candidate MaxEnt (+ optional SPD
    // Laplace) Upper Bound, both in exact `2*pi`-normalized log-evidence units:
    //   `L_donor <= log Z_donor` (variational ELBO lower bound on pooled settled donor draws)
    //   `U_cand  >= log Z_cand`  (MaxEnt upper bound from candidate draws, guarded above by exact
    //                             uncapped SPD Laplace when `-H(c_mean)` is SPD).
    // Fails closed if `eval_grad` is absent, ELBO fails, or `U_maxent` fails.
    let Some(eval_fn) = eval_grad else {
        return;
    };
    let mut donor_tail_pos: Vec<Vec<f64>> = Vec::new();
    let mut donor_all_pos: Vec<Vec<f64>> = Vec::new();
    let mut donor_all_grad: Vec<Vec<f64>> = Vec::new();
    for &d_idx in &donors {
        let (pos, grads) = states[d_idx].adapter_histories();
        let tail_start = pos.len() / 2;
        for x in &pos[tail_start..] {
            donor_tail_pos.push(x.clone());
        }
        for (x, g) in pos.iter().zip(grads) {
            donor_all_pos.push(x.clone());
            donor_all_grad.push(g.clone());
        }
    }
    let Some(l_donor) = donor_elbo_lower_bound(
        eval_fn,
        exhausted,
        &donor_tail_pos,
        &donor_all_pos,
        &donor_all_grad,
        metric,
        seed ^ barrier_idx,
    ) else {
        return;
    };

    let mut flagged = Vec::new();
    for idx in candidates {
        let (pos, _) = states[idx].adapter_histories();
        let tail_start = pos.len() / 2;
        let lp_hist = states[idx].adapter_lp_hist();
        let lps_tail: &[f64] = if lp_hist.len() == pos.len() {
            &lp_hist[tail_start..]
        } else {
            &states[idx].window_lps
        };
        let Some(u_maxent) = candidate_maxent_upper_bound(pos, lps_tail, states[idx].window_moves)
        else {
            continue;
        };
        let u_laplace = if let (Some(c_mean), Some(c_scales)) =
            (chain_means[idx].as_deref(), chain_scales[idx].as_deref())
        {
            candidate_spd_laplace_upper_bound(eval_fn, exhausted, c_mean, c_scales)
        } else {
            None
        };
        let u_cand = u_laplace.map_or(u_maxent, |u_lap| u_maxent.max(u_lap));
        if (l_donor - u_cand) >= COLLAPSED_SINGULARITY_MASS_DEFICIT_NATS {
            flagged.push(idx);
        }
    }

    if flagged.is_empty() || flagged.len() >= donors.len() {
        return;
    }

    let mut z = vec![0.0_f64; d];
    let mut jitter = vec![0.0_f64; d];
    for idx in flagged {
        let donor_idx = donors[(idx + (barrier_idx as usize)) % donors.len()];
        let donor_theta = &states[donor_idx].theta;
        let mut rng = numenomics_core::rng::Substream::new(
            seed ^ 0x5349_4E47_5245_5343_u64,
            PhaseDomain::Pilot,
            states[idx].chain_id,
            barrier_idx,
        );
        rng.fill_normal_f64(&mut z);
        metric.apply_whiten_forward(&z, &mut jitter);
        let mut proposed: Vec<f64> = donor_theta
            .iter()
            .zip(&jitter)
            .map(|(t, j)| t + 0.15 * j)
            .collect();
        if !proposed.iter().all(|v| v.is_finite()) {
            proposed.clone_from(donor_theta);
        }
        plan[idx] = Some((donor_idx, proposed));
    }
}

/// Post-Stage-3 step-size safety clamp: cap excessively large outlier `final_step_size()` values
/// down to `3.0 * median_eps`, while NEVER forcing a converged Stage-3 chain's step size UP past
/// its own adapted stability limit right before production (which would otherwise cause 100%
/// immediate divergences and freeze the chain across all production draws).
///
/// Returns `(chain_idx, eps_i, median_eps)` for every chain whose converged `final_step_size()`
/// collapsed severely (`eps_i < 0.05 * median_eps` or `eps_i < 1e-4`) so the caller can run
/// targeted warmup-only re-adaptation or record an explicit diagnostic warning / abstention rather
/// than silently sending a frozen `1e-6` chain into production.
fn clamp_post_stage3_step_sizes_upper(states: &mut [PooledChainState]) -> Vec<(usize, f64, f64)> {
    let mut collapsed = Vec::new();
    if states.len() < 2 {
        return collapsed;
    }
    let mut log_eps: Vec<f64> = states
        .iter()
        .filter_map(|s| {
            let e = s.final_step_size();
            (e.is_finite() && e > 0.0).then(|| e.ln())
        })
        .collect();
    if log_eps.len() < 2 {
        return collapsed;
    }
    log_eps.sort_by(f64::total_cmp);
    let mid = log_eps.len() / 2;
    let median_eps = if log_eps.len().is_multiple_of(2) {
        (0.5 * (log_eps[mid - 1] + log_eps[mid])).exp()
    } else {
        log_eps[mid].exp()
    };
    if !median_eps.is_finite() || median_eps <= 0.0 {
        return collapsed;
    }
    let hi = (3.0 * median_eps).clamp(1e-7, 10.0);
    let collapsed_lo = (0.05 * median_eps).max(1e-4);
    for (idx, st) in states.iter_mut().enumerate() {
        let eps_i = st.final_step_size();
        if !eps_i.is_finite() || eps_i <= 0.0 {
            st.soft_recenter_step_size(median_eps.clamp(1e-7, 10.0));
        } else if eps_i > hi {
            st.soft_recenter_step_size(hi);
        } else if eps_i < collapsed_lo {
            collapsed.push((idx, eps_i, median_eps));
        }
    }
    collapsed
}

fn execute_rescue_plan<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    plan: &[Option<(usize, Vec<f64>)>],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> usize {
    if plan.iter().all(Option::is_none) {
        return 0;
    }
    let healthy_eps = healthy_geometric_mean_eps(states, plan);
    let donor_snapshots: Vec<(Vec<f64>, f64, Vec<f64>)> = states
        .iter()
        .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
        .collect();
    let rescued_count = AtomicU64::new(0);

    let run_one = |k: usize, st: &mut PooledChainState| {
        if let Some((donor_idx, proposed)) = &plan[k] {
            let (d_theta, d_lp, d_grad) = &donor_snapshots[*donor_idx];
            let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
            if apply_chain_rescue(st, d_theta, *d_lp, d_grad, proposed, healthy_eps, &mut eval)
                .is_ok()
            {
                rescued_count.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    rescued_count.load(Ordering::Relaxed) as usize
}

/// Per-chain exact warmup transition/divergence/eval accounting for one window call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WindowChainStat {
    stats: PooledWarmupStats,
    evals: u64,
}

/// Total completed warmup transitions summed across all chains in a warmup window.
fn window_completed_transitions(ws: &[WindowChainStat]) -> usize {
    ws.iter().map(|w| w.stats.completed).sum()
}

#[allow(clippy::too_many_arguments)]
fn run_window_across_chains<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &LowRankDiagMetric,
    start_step: usize,
    end_step: usize,
    slow_start: usize,
    slow_end: usize,
    early_depth_end: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    let c = states.len();
    let per_chain_stats: Vec<(AtomicU64, AtomicU64, AtomicU64, AtomicU64)> = (0..c)
        .map(|_| {
            (
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            )
        })
        .collect();

    let run_one = |k: usize, st: &mut PooledChainState| {
        let guard = LocalBudgetGuard::new(target, budget, stop, per_chain_allowance, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
        let ws = run_pooled_warmup_window_stats_until(
            st,
            &mut eval,
            metric,
            start_step,
            end_step,
            slow_start,
            slow_end,
            early_depth_end,
            seed,
            config,
            |_, _| {},
            || guard.exhausted(),
        )
        .unwrap_or_default();
        per_chain_stats[k]
            .0
            .store(ws.completed as u64, Ordering::Relaxed);
        per_chain_stats[k]
            .1
            .store(ws.eligible_transitions, Ordering::Relaxed);
        per_chain_stats[k]
            .2
            .store(ws.divergences, Ordering::Relaxed);
        per_chain_stats[k].3.store(guard.used(), Ordering::Relaxed);
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    per_chain_stats
        .into_iter()
        .map(|(s, el, dv, ev)| WindowChainStat {
            stats: PooledWarmupStats {
                completed: s.load(Ordering::Relaxed) as usize,
                eligible_transitions: el.load(Ordering::Relaxed),
                divergences: dv.load(Ordering::Relaxed),
            },
            evals: ev.load(Ordering::Relaxed),
        })
        .collect()
}

fn window_cost_pairs(ws: &[WindowChainStat]) -> Vec<(usize, u64)> {
    ws.iter().map(|w| (w.stats.completed, w.evals)).collect()
}

#[allow(clippy::too_many_arguments)]
fn refresh_steps_across_chains<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &LowRankDiagMetric,
    scale_ratio: f64,
    structure_changed: bool,
    seed: u64,
    barrier_idx: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) {
    let effective_stop = stop.min(budget.cap());
    let run_one = |_k: usize, st: &mut PooledChainState| {
        // Guard against warmup deadline / budget exhaustion before running Algorithm 4:
        // a refused evaluation returns `-inf`, which would otherwise halve `eps` 20x straight
        // down to the `1e-5` clamp floor and wipe adapted dual-averaging state
        // (`StepSizeRefreshGuard.lean`).
        if deadline.is_some_and(|dl| dl.passed()) || budget.used() >= effective_stop {
            st.shift_step_size_scale(scale_ratio);
            return;
        }
        let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian, funnels);
        let _ = adjust_step_size_after_metric_update_until(
            st,
            &mut eval,
            metric,
            scale_ratio,
            structure_changed,
            seed,
            barrier_idx,
            config,
            || guard.exhausted(),
        );
    };
    if parallel {
        par_for_each_mut(states, run_one);
    } else {
        for (k, st) in states.iter_mut().enumerate() {
            run_one(k, st);
        }
    }
    clamp_pooled_step_sizes_after_refresh(states);
}

/// Try to discover and install a black-box [`CondGaussianTransport`] using strictly metered
/// gradient probes (`80 + 6d`). On acceptance, remaps all chains all-or-nothing into `(t, z)`
/// coordinates and runs [`FUNNEL_REEQUIL_STEPS`] re-equilibration steps.
#[allow(clippy::too_many_arguments)]
fn try_install_cond_gaussian<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> Option<(Vec<WindowChainStat>, String)> {
    let d = target.dim();
    let c = states.len();
    if !uncapped && stop.saturating_sub(budget.used()) < (80 + 6 * d + c) as u64 {
        return None;
    }
    let (warmup_positions, _) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 5 {
        return None;
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let (found, cg_diag) = CondGaussianTransport::discover_and_fit(&warmup_positions, &mut |x| {
        if guard.exhausted() {
            return None;
        }
        let mut g = vec![0.0_f64; d];
        let lp = guard.log_density_grad(x, &mut g);
        if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
            Some((lp, g))
        } else {
            None
        }
    });
    let cg = ConditionalTransport::OneDriver(Box::new(found?));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        return None;
    }
    let note = format!(
        "Black-box CondGaussianTransport active: k={:.4} probes={} lines={} spread_red={:.2}x",
        cg_diag.recovered_k, cg_diag.probes_used, cg_diag.lines_accepted, cg_diag.spread_reduction
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        9,
        mix(seed, 204, 1),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    Some((ws, note))
}

/// Try to discover and install a volume-preserving black-box [`QuadraticShearTransport`]
/// (`log|det DT| == 0`, `Numenomics/pudding#183` `ShearTransport.lean`) on curved-ridge targets.
///
/// Uses a zero-eval warmup OLS pre-screen so affine-score (Gaussian) targets pay zero target
/// evaluations, then antithetic degree-3 parity separation + Hessian-normalized coefficients +
/// held-out warmup score-linearity validation (`>= 35%` drop). On acceptance, remaps all chains
/// all-or-nothing into `z = T^{-1}(x)` coordinates and re-equilibrates.
#[allow(clippy::too_many_arguments)]
fn try_install_quadratic_shear<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    round: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> (
    Option<(Vec<WindowChainStat>, String)>,
    quadratic_shear::QuadraticShearDiagnostics,
) {
    let d = target.dim();
    let c = states.len();
    let mut empty_diag = quadratic_shear::QuadraticShearDiagnostics {
        dim: d,
        ..Default::default()
    };
    if !(2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d) || cond_gaussian.is_some() || !funnels.is_empty()
    {
        empty_diag.reject_reason = Some("pre-gate skipped".to_owned());
        return (None, empty_diag);
    }
    let est_cost = quadratic_shear::estimated_probe_evals(d) + c as u64;
    if !uncapped && stop.saturating_sub(budget.used()) < est_cost.saturating_mul(2) {
        empty_diag.reject_reason = Some("insufficient warmup budget".to_owned());
        return (None, empty_diag);
    }
    let (warmup_positions, warmup_grads) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 16 {
        empty_diag.reject_reason = Some("fewer than 16 warmup draws".to_owned());
        return (None, empty_diag);
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let qs_cfg = quadratic_shear::QuadraticShearConfig {
        seed: mix(seed, 208, round),
        ..quadratic_shear::QuadraticShearConfig::default()
    };
    let (found, qs_diag) = QuadraticShearTransport::discover_and_fit_with_config(
        &warmup_positions,
        &warmup_grads,
        &qs_cfg,
        &mut |x| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            let lp = guard.log_density_grad(x, &mut g);
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        },
    );
    let Some(qs_t) = found else {
        return (None, qs_diag);
    };
    let cg = ConditionalTransport::QuadraticShear(Box::new(qs_t));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        let mut d_fail = qs_diag;
        d_fail.active = false;
        d_fail.reject_reason = Some("chain remap failed".to_owned());
        return (None, d_fail);
    }
    let note = format!(
        "Black-box QuadraticShearTransport active: preds={} children={} terms={}+{} rho={:.3}->{:.3} probes={}",
        qs_diag.n_predictors,
        qs_diag.n_curved_children,
        qs_diag.n_quad_lin_terms,
        qs_diag.n_cross_terms,
        qs_diag.rho_frob_before,
        qs_diag.rho_frob_after,
        qs_diag.probes_used,
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        35 + round,
        mix(seed, 209, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    (Some((ws, note)), qs_diag)
}

/// Try to discover and install a black-box [`NeckPencilTransport`] on high-dimensional unpeeled
/// targets (`d > 64`) where `CondGaussianTransport`, `SubspaceFunnel`, and `ChildFunnels` did not
/// activate. Uses a cheap ~32-48 gradient pre-screen to reject non-funnel targets before taking
/// any Hessians.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn try_install_neck_pencil<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    work: u64,
    seconds_per_eval: f64,
    start_step: usize,
    seed: u64,
    round: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    uncapped: bool,
) -> (
    Option<(Vec<WindowChainStat>, String)>,
    neck_pencil::NeckPencilDiagnostics,
) {
    let d = target.dim();
    let c = states.len();
    let mut empty_diag = neck_pencil::NeckPencilDiagnostics {
        dim: d,
        ..Default::default()
    };
    if d <= 64 || d > MAX_DENSE_TRANSPORT_DIM || cond_gaussian.is_some() || !funnels.is_empty() {
        empty_diag.reject_reason = Some("pre-gate skipped".to_owned());
        return (None, empty_diag);
    }
    let left = if uncapped {
        work
    } else {
        stop.saturating_sub(budget.used()).min(work)
    };
    let est_cost = neck_pencil::estimated_fit_evals(d);
    let micros = |seconds: f64| (1e6 * seconds) as u64;
    let time_left = deadline.map_or(f64::INFINITY, |dl| dl.remaining());
    if !uncapped && stop.saturating_sub(budget.used()) < neck_pencil::prescreen_evals() + c as u64 {
        empty_diag.reject_reason = Some("insufficient prescreen budget".to_owned());
        return (None, empty_diag);
    }
    if v06_child_fit_affordable(left, est_cost) == 0
        || v06_child_fit_affordable(
            micros(time_left),
            micros(est_cost as f64 * seconds_per_eval),
        ) == 0
    {
        empty_diag.reject_reason = Some("unaffordable fit cost".to_owned());
        return (None, empty_diag);
    }
    let (warmup_positions, warmup_grads) = collect_pooled_histories(states, 512);
    if warmup_positions.len() < 4 {
        empty_diag.reject_reason = Some("fewer than 4 warmup positions".to_owned());
        return (None, empty_diag);
    }
    let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
    let (found, np_diag) =
        NeckPencilTransport::discover_and_fit(&warmup_positions, &warmup_grads, &|x| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            let lp = guard.log_density_grad(x, &mut g);
            if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
                Some((lp, g))
            } else {
                None
            }
        });
    let Some(np_t) = found else {
        return (None, np_diag);
    };
    let init_diag = np_t.initial_inv_mass_diag().to_vec();
    let cg = ConditionalTransport::NeckPencil(Box::new(np_t));
    let here: Vec<Vec<f64>> = states.iter().map(|s| s.theta.clone()).collect();
    if !map_chains_into_cond_gaussian(
        target, &cg, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        let mut d_fail = np_diag;
        d_fail.active = false;
        d_fail.reject_reason = Some("chain remap failed".to_owned());
        return (None, d_fail);
    }
    let note = format!(
        "Black-box NeckPencilTransport active: drivers={} ranks={:?} comp={} shear={} probes={}",
        np_diag.n_drivers,
        np_diag.child_ranks,
        np_diag.complement_dim,
        np_diag.complement_shear_applied,
        np_diag.probes_used,
    );
    *cond_gaussian = Some(cg);
    let ws = settle_after_transform_with_diag(
        target,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        Some(&init_diag),
        start_step,
        seed,
        30 + round,
        mix(seed, 207, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    (Some((ws, note)), np_diag)
}

/// Refine the leftover complement shear and within-block orthogonal Fisher alignment of an
/// already-active [`NeckPencilTransport`] from well-mixed Stage-2 histories (zero extra target
/// evaluations beyond remapping the `c` chain tips).
///
/// Returns `(note, remapped_pos_u, remapped_grad_u)` so the caller fits the Stage-2 metric on the
/// freshly aligned histories instead of losing them when chain states are remapped.
#[allow(clippy::too_many_arguments)]
fn try_refine_neck_pencil_complement<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Option<(String, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let Some(ConditionalTransport::NeckPencil(active)) = cond_gaussian.as_ref() else {
        return None;
    };
    let d = target.dim();
    let hist_cap = cascade_hist_cap(d);
    let (pos_u, grad_u) = collect_pooled_histories(states, hist_cap);
    let (refined, remapped_pos, remapped_grad) =
        active.refine_from_transport_histories(&pos_u, &grad_u)?;
    let here: Vec<Vec<f64>> = states
        .iter()
        .map(|s| {
            let mut x = vec![0.0_f64; d];
            active.forward_into(&s.theta, &mut x);
            x
        })
        .collect();
    let next = ConditionalTransport::NeckPencil(Box::new(refined));
    if !map_chains_into_cond_gaussian(
        target, &next, &here, funnels, states, budget, stop, deadline, parallel,
    ) {
        return None;
    }
    let note = if let ConditionalTransport::NeckPencil(ref t) = next {
        let dg = t.diagnostics();
        format!(
            "Black-box NeckPencilTransport active (Stage-2 refined & aligned): drivers={} ranks={:?} comp={}",
            dg.n_drivers, dg.child_ranks, dg.complement_dim
        )
    } else {
        return None;
    };
    *cond_gaussian = Some(next);
    Some((note, remapped_pos, remapped_grad))
}

/// Look for children with a scale each around the draws of the last window and install the
/// transport that undoes them, in place of the one that is active. Remaps all chains or none.
/// Afterwards as in [`flatten_funnel`]. `round` tells repeated calls apart.
///
/// Costs four Hessians if the precisions hardly vary between draws. The whole fit has to cost at
/// most a quarter of the evaluations left, of the time left at `seconds_per_eval`, and of the
/// `work` in evaluations that a better transport could save.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_arguments)]
fn install_child_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    round: u64,
    work: u64,
    seconds_per_eval: f64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    tried_initial_fit: &mut bool,
) -> Option<(Vec<WindowChainStat>, String)> {
    let d = target.dim();
    if d > MAX_DENSE_TRANSPORT_DIM {
        return None;
    }
    let left = stop.saturating_sub(budget.used()).min(work);
    let cost = child_funnels::fit_evals(d);
    let micros = |seconds: f64| (1e6 * seconds) as u64;
    let time_left = deadline.map_or(f64::INFINITY, |dl| dl.remaining());
    if v06_child_fit_affordable(left, cost) == 0
        || v06_child_fit_affordable(micros(time_left), micros(cost as f64 * seconds_per_eval)) == 0
    {
        return None;
    }
    if cond_gaussian.is_none() {
        *tried_initial_fit = true;
    }
    let to_target = |transport: Option<&ConditionalTransport>, u: &[f64]| match transport {
        Some(t) => {
            let mut x = vec![0.0_f64; d];
            t.forward_into(u, &mut x);
            x
        }
        None => u.to_vec(),
    };
    // Draws far into the window have forgotten where their chain started.
    let points: Vec<Vec<f64>> = states
        .iter()
        .flat_map(|s| {
            let draws = s.adapter_histories().0;
            &draws[draws.len() / 3..]
        })
        .map(|u| to_target(cond_gaussian.as_ref(), u))
        .collect();
    let found = {
        let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
        let grad = |x: &[f64]| {
            if guard.exhausted() {
                return None;
            }
            let mut g = vec![0.0_f64; d];
            guard.log_density_grad(x, &mut g).is_finite().then_some(g)
        };
        match cond_gaussian {
            Some(ConditionalTransport::ManyChildren(active)) => active.refit(&points, &grad),
            _ => ChildFunnels::fit(&points, &grad),
        }?
    };
    let (before, after) = found.spread();
    let note = format!(
        "Black-box ChildFunnels active: {} children, spread of log-scales {before:.2} -> {after:.2}",
        found.n_children()
    );
    let next = ConditionalTransport::ManyChildren(Box::new(found));
    let here: Vec<Vec<f64>> = states
        .iter()
        .map(|s| to_target(cond_gaussian.as_ref(), &s.theta))
        .collect();
    if !map_chains_into_cond_gaussian(
        target,
        &next,
        &here,
        &[],
        states,
        budget,
        stop,
        deadline,
        parallel,
    ) {
        return None;
    }
    *cond_gaussian = Some(next);
    let ws = settle_after_transform(
        target,
        cond_gaussian.as_ref(),
        &[],
        states,
        metric,
        start_step,
        seed,
        20 + round,
        mix(seed, 206, round),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    );
    Some((ws, note))
}

/// Re-equilibrate chains that have just moved to new coordinates, for [`FUNNEL_REEQUIL_STEPS`]
/// transitions under a unit metric, which is the scale of those coordinates.
#[allow(clippy::too_many_arguments)]
fn settle_after_transform<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    barrier_idx: u64,
    window_seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    settle_after_transform_with_diag(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        None,
        start_step,
        seed,
        barrier_idx,
        window_seed,
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )
}

#[allow(clippy::too_many_arguments)]
fn settle_after_transform_with_diag<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    init_diag: Option<&[f64]>,
    start_step: usize,
    seed: u64,
    barrier_idx: u64,
    window_seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Vec<WindowChainStat> {
    let default_diag;
    let diag_slice = if let Some(d_in) = init_diag
        && d_in.len() == metric.dim()
        && d_in.iter().all(|v| v.is_finite() && *v > 0.0)
    {
        d_in
    } else {
        default_diag = vec![1.0; metric.dim()];
        &default_diag
    };
    *metric = LowRankDiagMetric::diagonal(diag_slice);
    for st in states.iter_mut() {
        st.clear_late_divergences();
    }
    refresh_steps_across_chains(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        1.0,
        true,
        seed,
        barrier_idx,
        config,
        budget,
        stop,
        deadline,
        parallel,
    );
    let mut config = config.clone();
    config.max_tree_depth = 7;
    let end = start_step + FUNNEL_REEQUIL_STEPS;
    run_window_across_chains(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        start_step,
        end,
        start_step + 30,
        end,
        start_step + 20,
        window_seed,
        &config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )
}

/// Move all chains, which stand at `here` in target coordinates, into those of `cg`,
/// all-or-nothing.
#[allow(clippy::too_many_arguments)]
fn map_chains_into_cond_gaussian<T: Target + Sync>(
    target: &T,
    cg: &ConditionalTransport,
    here: &[Vec<f64>],
    funnels: &[SubspaceFunnel],
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> bool {
    let eval_one = |k: usize| -> Option<(Vec<f64>, f64, Vec<f64>)> {
        let u = cg.inverse(&here[k]);
        if !u.iter().all(|v| v.is_finite()) {
            return None;
        }
        let guard = LocalBudgetGuard::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::with_guard(&guard, Some(cg), funnels);
        let mut gu = vec![0.0_f64; u.len()];
        match eval.log_density_grad(&u, &mut gu) {
            Ok(EvalOutcome::Finite(lp_u)) => Some((u, lp_u, gu)),
            _ => None,
        }
    };
    let mapped: Option<Vec<_>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };
    let Some(mapped) = mapped else { return false };
    for (st, (u, lp_u, gu)) in states.iter_mut().zip(mapped) {
        st.set_state_after_reparam(u, lp_u, gu);
    }
    true
}

/// Outcome of [`undo_funnels`].
struct FunnelsUndone {
    /// Windows after the last change of coordinates.
    windows: Vec<WindowChainStat>,
    /// Scheduled transitions per chain that the changes advanced `step_cursor` by.
    steps: usize,
    /// Actual completed warmup transitions summed across all chains and re-equilibration rounds.
    completed_chain_transitions: usize,
    note: Option<String>,
}

/// Look for funnels in the draws of the last window, in which a transition took `evals_per_step`,
/// and undo them. `None` if nothing changed.
///
/// Children that share a driver are cheapest to undo together, and finding them costs no
/// evaluations. Only if there are none, `search_children` allows to look for children with a scale
/// each. Once those are active, this refits them.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
#[allow(clippy::too_many_arguments)]
fn undo_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: &mut Option<ConditionalTransport>,
    funnels: &mut Vec<SubspaceFunnel>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    search_children: bool,
    evals_per_step: f64,
    steps_left: usize,
    start_step: usize,
    seed: u64,
    first_round: u64,
    clock: &Stopwatch,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
    tried_initial_fit: &mut bool,
) -> Option<FunnelsUndone> {
    let many =
        |t: &Option<ConditionalTransport>| matches!(t, Some(ConditionalTransport::ManyChildren(_)));
    let refit = many(cond_gaussian);
    if cond_gaussian.is_some() && !refit {
        return None;
    }
    let found = if refit {
        Vec::new()
    } else {
        let histories: Vec<_> = states
            .iter()
            .map(PooledChainState::adapter_histories)
            .collect();
        SubspaceFunnel::fit_with_deadline(&histories, deadline)
    };
    let shared = found.iter().any(|f| f.n_children() > 1);
    let mut undone: Option<FunnelsUndone> = None;
    let mut completed_chain_transitions = 0_usize;
    if refit || (search_children && funnels.is_empty() && !shared) {
        // The first fit sees only what the chains reached in the original coordinates, so it is
        // followed by another.
        let rounds = if refit { 1 } else { 2 };
        for round in 0..rounds {
            let steps = round * FUNNEL_REEQUIL_STEPS;
            let work = if many(cond_gaussian) {
                u64::MAX
            } else {
                (evals_per_step * (states.len() * steps_left) as f64) as u64
            };
            let Some((windows, note)) = install_child_funnels(
                target,
                cond_gaussian,
                states,
                metric,
                start_step + steps,
                seed,
                first_round + round as u64,
                work,
                clock.elapsed() / budget.used().max(1) as f64,
                config,
                budget,
                stop,
                per_chain_allowance,
                deadline,
                parallel,
                tried_initial_fit,
            ) else {
                break;
            };
            completed_chain_transitions += window_completed_transitions(&windows);
            undone = Some(FunnelsUndone {
                windows,
                steps: steps + FUNNEL_REEQUIL_STEPS,
                completed_chain_transitions,
                note: Some(note),
            });
        }
    }
    if undone.is_some() || many(cond_gaussian) {
        return undone;
    }
    let windows = flatten_funnel(
        target,
        found,
        cond_gaussian.as_ref(),
        funnels,
        states,
        metric,
        start_step,
        seed,
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    )?;
    let flat_completed = window_completed_transitions(&windows);
    Some(FunnelsUndone {
        windows,
        steps: FUNNEL_REEQUIL_STEPS,
        completed_chain_transitions: flat_completed,
        note: None,
    })
}

/// Evaluations per transition.
#[allow(clippy::cast_precision_loss)]
fn mean_cost(windows: &[WindowChainStat]) -> f64 {
    let steps: usize = windows.iter().map(|w| w.stats.completed).sum();
    let evals: u64 = windows.iter().map(|w| w.evals).sum();
    if steps > 0 {
        evals as f64 / steps as f64
    } else {
        0.0
    }
}

/// Stage-1 smooth probe gate: defer expensive black-box `ChildFunnels::fit` and `NeckPencil`
/// probes when Stage 1 completed transitions cleanly with zero divergences and low tree cost.
#[inline]
fn stage1_defers_heavy_funnel_probes(s1_steps: usize, s1_divs: u64, s1_mean_cost: f64) -> bool {
    s1_steps > 0 && s1_divs == 0 && s1_mean_cost <= 48.0
}

/// Stage-2 child-funnel search gate.
///
/// Mandatory guardrail: if Stage 1 deferred `ChildFunnels` because Stage 1 stayed smooth (e.g.
/// chains stayed in a wide funnel mouth), Stage 2 skips `ChildFunnels` while Stage 2 remains
/// smooth (`s2_divs_pre == 0 && s2_cost_pre <= 32.0`) and MUST retry it whenever
/// `s2_divs_pre > 0 || s2_cost_pre > 32.0`.
#[inline]
fn stage2_should_search_children(
    whitebox_funnel_edges: usize,
    stage1_child_funnels_tried: bool,
    stage1_child_funnels_deferred: bool,
    s2_divs_pre: u64,
    s2_cost_pre: f64,
) -> bool {
    whitebox_funnel_edges == 0
        && ((!stage1_child_funnels_tried && !stage1_child_funnels_deferred)
            || s2_divs_pre > 0
            || s2_cost_pre > 32.0)
}

/// Append the changes of coordinates in `found` to `funnels`, move the chains there and
/// re-equilibrate them for [`FUNNEL_REEQUIL_STEPS`] transitions under a unit metric, which is the
/// scale of the new coordinates. Returns the per-chain [`WindowChainStat`], or `None` if nothing
/// changed.
#[allow(clippy::too_many_arguments)]
fn flatten_funnel<T: Target + Sync>(
    target: &T,
    found: Vec<SubspaceFunnel>,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &mut Vec<SubspaceFunnel>,
    states: &mut [PooledChainState],
    metric: &mut LowRankDiagMetric,
    start_step: usize,
    seed: u64,
    config: &NutsConfig,
    budget: &EvalBudget,
    stop: u64,
    per_chain_allowance: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> Option<Vec<WindowChainStat>> {
    if found.is_empty() {
        return None;
    }
    let known = funnels.len();
    funnels.extend(found);
    if !map_chains_into_funnels(
        target,
        cond_gaussian,
        funnels,
        known,
        states,
        budget,
        stop,
        deadline,
        parallel,
    ) {
        funnels.truncate(known);
        return None;
    }
    Some(settle_after_transform(
        target,
        cond_gaussian,
        funnels,
        states,
        metric,
        start_step,
        seed,
        10 + funnels.len() as u64,
        mix(seed, 205, funnels.len() as u64),
        config,
        budget,
        stop,
        per_chain_allowance,
        deadline,
        parallel,
    ))
}

/// Move all chains from the coordinates of the first `known` of `funnels` to those of all of
/// them. Either every chain moves or none does (then `false`).
#[allow(clippy::too_many_arguments)]
fn map_chains_into_funnels<T: Target + Sync>(
    target: &T,
    cond_gaussian: Option<&ConditionalTransport>,
    funnels: &[SubspaceFunnel],
    known: usize,
    states: &mut [PooledChainState],
    budget: &EvalBudget,
    stop: u64,
    deadline: Option<Deadline>,
    parallel: bool,
) -> bool {
    let eval_one = |k: usize| -> Option<(Vec<f64>, f64, Vec<f64>)> {
        let w = funnels[known..]
            .iter()
            .fold(states[k].theta.clone(), |z, f| f.inverse(&z));
        let guard = BudgetedTarget::new(target, budget, stop, u64::MAX, deadline);
        let mut eval = CascadeTargetEval::new(&guard, cond_gaussian, funnels);
        let mut gw = vec![0.0_f64; w.len()];
        match eval.log_density_grad(&w, &mut gw) {
            Ok(EvalOutcome::Finite(lp_w)) => Some((w, lp_w, gw)),
            _ => None,
        }
    };
    let mapped: Option<Vec<_>> = if parallel {
        par_map(states.len(), eval_one).into_iter().collect()
    } else {
        (0..states.len()).map(eval_one).collect()
    };
    let Some(mapped) = mapped else { return false };
    for (st, (w, lp_w, gw)) in states.iter_mut().zip(mapped) {
        st.set_state_after_reparam(w, lp_w, gw);
    }
    true
}

/// Uncapped warmup transition budget per chain: allocate `768` only when basin exploration
/// left >= 2 surviving basins (or could not decide); otherwise keep `UNCAPPED_WARMUP_STEPS`
/// (`640`) so Stage 1/2/3 stay `160/240/160` even when Stage 0 is skipped after a unimodal
/// basin screen.
const fn uncapped_warmup_steps(multi_basin_warmup: bool) -> usize {
    if multi_basin_warmup {
        768
    } else {
        UNCAPPED_WARMUP_STEPS
    }
}

/// Combined divergence count gated by `v06_early_warmup_exit`: a target that diverged in
/// late Stage 1 (already settled for 80 transitions/chain) or in the Stage-2 probe window
/// is not verified smooth and must complete Stage 2 + Stage 3 rather than exiting early with
/// WALNUTS disabled.
const fn early_exit_divergence_count(stage1_late_divs: u64, stage2_probe_divs: u64) -> u32 {
    let total = stage1_late_divs.saturating_add(stage2_probe_divs);
    if total > u32::MAX as u64 {
        u32::MAX
    } else {
        total as u32
    }
}

/// Combined late-warmup divergence count gated by `v06_walnuts_smooth_disable`: 1–2 stray
/// post-midpoint Stage-2 divergences stay below `v06_divergences_escalate` (avoiding heavy
/// `delta_h = base_dh, cap = 5` escalation), but still forbid disabling the light `cap = 3`
/// WALNUTS safety net when Stage 3 happens to see zero divergences.
const fn smooth_disable_divergence_count(stage2_post_divs: u64, stage3_late_divs: u64) -> u32 {
    let total = stage2_post_divs.saturating_add(stage3_late_divs);
    if total > u32::MAX as u64 {
        u32::MAX
    } else {
        total as u32
    }
}

/// Whether exact post-midpoint divergences across `stats` are frequent enough to call the
/// target rough (`v06_divergences_escalate`). A single stray one is not.
fn divergences_escalate_exact(divergences: u64, eligible_transitions: u64) -> bool {
    let clip = |v: u64| u32::try_from(v).unwrap_or(u32::MAX);
    v06_divergences_escalate(clip(divergences), clip(eligible_transitions)) == 1
}

#[cfg(test)]
fn divergences_escalate(divergences: u64, stats: &[(usize, u64)]) -> bool {
    let transitions: u64 = stats.iter().map(|&(steps, _)| steps as u64).sum();
    divergences_escalate_exact(divergences, transitions)
}

/// Execute Layer-1 Black-Box Adaptive-WALNUTS given surviving Phase-0 basins.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_adaptive_walnuts<T: Target + Sync>(
    target: &T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    run_adaptive_walnuts_with_counter(
        target,
        cfg,
        basins,
        budget,
        None,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        diag,
    )
}

/// Execute Layer-1 Black-Box Adaptive-WALNUTS, optionally snapshotting `inner_counter`
/// directly at the warmup/sampling boundary for exact inner-eval accounting (e.g. under
/// Schur collapse).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
pub fn run_adaptive_walnuts_with_counter<T: Target + Sync>(
    target: &T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    let mut wrapped = RefTarget(target);
    run_adaptive_walnuts_mut(
        &mut wrapped,
        cfg,
        basins,
        &[],
        budget,
        inner_counter,
        clock,
        deadline,
        warm_deadline,
        warm_stop,
        None,
        None,
        None,
        diag,
    )
}

/// The scouted basins to weigh before the chains commit to any, or none if the scout showed that
/// there is only one.
///
/// Pruned ones take part if they converged. The others are stalls in the tail, which every
/// heavy-tailed target has. A start that found no mode does not show which basin it is in, so it
/// counts as one of its own when the chance of an unseen basin is bounded (`BasinReport`). If none
/// found one, that bound is one, and a single candidate is no sign of a single basin.
/// `reaches_a_mode` tells whether such a candidate only ran out of evaluations.
fn basins_to_weigh<'a>(
    kept: &'a [DiscoveredBasin],
    pruned: &'a [DiscoveredBasin],
    reaches_a_mode: impl FnOnce(&DiscoveredBasin) -> bool,
) -> Vec<&'a DiscoveredBasin> {
    let scouted: Vec<&DiscoveredBasin> = kept
        .iter()
        .chain(pruned.iter().filter(|b| b.converged))
        .collect();
    match scouted[..] {
        [only] if only.converged || reaches_a_mode(only) => Vec::new(),
        _ => scouted,
    }
}

/// Full internal entry point supporting exchangeable `plate_blocks` and an optional Stage-1
/// white-box partial non-centering hook invoked with exclusive `&mut T`.
///
/// Given a symmetry, the chains warm up in one copy of the posterior and mostly stay there: the
/// caller has to spread the draws ([`CoordinateSymmetry::spread`]).
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
pub(crate) fn run_adaptive_walnuts_mut<T: Target + Sync>(
    target: &mut T,
    cfg: &CascadeConfig,
    basins: &[DiscoveredBasin],
    pruned_basins: &[DiscoveredBasin],
    budget: &EvalBudget,
    inner_counter: Option<&EvalCounter>,
    clock: Stopwatch,
    deadline: Option<Deadline>,
    warm_deadline: Option<Deadline>,
    warm_stop: u64,
    plate_blocks: Option<&[Vec<usize>]>,
    stage1_recenter: Option<Stage1RecenterFn<T>>,
    symmetry: Option<&CoordinateSymmetry>,
    mut diag: CascadeDiagnostics,
) -> AdaptiveWalnutsOutput {
    let d = target.dim();
    let c = cfg.n_chains.max(1);
    let n = cfg.draws_per_chain.max(2);
    let uncapped = cfg.max_evals == 0;
    let parallel = cfg.parallel_chains && c > 1;
    let kernel_warm_start = clock.elapsed();
    let kernel_warm_evals_start = budget.used();

    diag.kernel = Some(CascadeKernel::AdaptiveWalnuts);

    let aborted_output = |mut d_out: CascadeDiagnostics| {
        d_out.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        d_out.sampling_evals = d_out.total_evals.saturating_sub(d_out.warmup_evals);
        d_out.total_seconds = clock.elapsed();
        d_out.sampling_seconds = (d_out.total_seconds - d_out.warmup_seconds).max(0.0);
        AdaptiveWalnutsOutput {
            chains: Vec::new(),
            diagnostics: d_out,
            abstain_reason: Some("aborted by fail-closed target guard".to_owned()),
            symmetry_refuted: false,
            frozen_transport: None,
            frozen_z_chains: None,
        }
    };
    if budget.is_aborted() {
        return aborted_output(diag);
    }

    let n_converged_unpruned = basins.iter().filter(|b| b.converged).count();
    let ln_copies = symmetry.map_or(0.0, CoordinateSymmetry::ln_order);
    let window = WarmupWindow {
        stop: warm_stop,
        deadline: warm_deadline,
    };
    let left = RunLeft {
        budget,
        clock,
        deadline,
    };
    let scouted = if uncapped
        && super::CascadeConfig::basin_exploration_eligible(d)
        && !window.over(budget)
    {
        let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
        basins_to_weigh(basins, pruned_basins, |b| reaches_a_mode(&guard, b))
    } else {
        Vec::new()
    };
    let searches = !scouted.is_empty();
    let (starts, multi_basin_warmup) = if searches {
        let (starts, report) = explore_basins(
            &*target,
            cfg.seed,
            &scouted,
            n_converged_unpruned,
            c,
            budget,
            window.for_search(left),
            parallel,
            symmetry,
        );
        trace::event(cfg.trace.as_ref(), "explorers", || {
            serde_json::json!({
                "explorers": report.n_explorers,
                "basins": report.n_basins,
                "negligible": report.n_negligible,
                "runner_up_gap": report.runner_up_gap,
                "undiscovered": report.undiscovered,
                "screened": report.screened,
                "rounds": report.rounds.iter().map(|r| serde_json::json!({
                    "explore_evals": r.explore_evals,
                    "weigh_evals": r.weigh_evals,
                    "basins": r.basins.iter().map(|(n, m)| serde_json::json!({
                        "explorers": n,
                        "log_mass": m.map(|m| [m.lower, m.value, m.upper]),
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
                "evals": budget.used().saturating_sub(kernel_warm_evals_start),
                "seconds": clock.elapsed() - kernel_warm_start,
                "decided": starts.is_some() && !report.cut_short,
                "cut_short": report.cut_short,
            })
        });
        diag.n_basin_explorers = report.n_explorers;
        diag.notes.push(report.to_string());
        let multi_basin = starts.is_none() || report.cut_short || report.n_surviving_basins() >= 2;
        (starts, multi_basin)
    } else {
        (None, false)
    };
    let WarmupWindow {
        stop: warm_stop,
        deadline: warm_deadline,
    } = window.for_kernel(left, searches);

    // Determine warmup transition budget per chain: allocate extra multimodal warmup (768) only
    // when basin exploration left >= 2 surviving basins (or could not decide). When exploration
    // confirmed a single surviving basin and supplied warm typical-set starts, fitted metric, and
    // adapted step size, skip Stage-0 burn-in and keep smooth early-warmup exit eligibility while
    // retaining full Stage 1/2/3 lengths (160/240/160) so rough/funnel targets do not under-warm.
    let explored_unimodal = starts.is_some() && !multi_basin_warmup;
    let n_warmup: usize = if let Some(req) = cfg.warmup_steps {
        let base = req.max(200);
        if uncapped {
            base
        } else {
            let warm_left = warm_stop.saturating_sub(budget.used());
            let est_per_chain = (warm_left / (c as u64 * 12)).clamp(80, base as u64);
            est_per_chain as usize
        }
    } else if uncapped {
        uncapped_warmup_steps(multi_basin_warmup)
    } else {
        let warm_left = warm_stop.saturating_sub(budget.used());
        let est_per_chain = (warm_left / (c as u64 * 12)).clamp(80, UNCAPPED_WARMUP_STEPS as u64);
        est_per_chain as usize
    };
    let s0 = v06_warmup_stage_end(n_warmup as u32, 0) as usize;
    let s1 = v06_warmup_stage_end(n_warmup as u32, 1) as usize;
    let s2 = v06_warmup_stage_end(n_warmup as u32, 2) as usize;
    let s3 = v06_warmup_stage_end(n_warmup as u32, 3) as usize;

    let (init_starts, explored_metric, explored_step_size) = match starts {
        Some(s) => (s.positions, Some(s.metric), s.step_size),
        None => (Vec::new(), None, None),
    };
    let explored = explored_metric.is_some();
    // Reuse Phase-0 `local_chol` for medium-D single-basin targets (`8 <= d <= max_dense_dim`).
    // At low dimension (`d < 8`), Stage-0/1 diagonal equilibration is negligible cost while a
    // single skewed/boundary-hugging scale parameter (e.g. `sigma > 0`) can dominate the MAP
    // Hessian relative to the bulk posterior.
    let mut metric_seeded_from_chol = false;
    let mut metric = if let Some(m) = explored_metric {
        m
    } else if let Some(b0) = basins.first() {
        if basins.len() == 1
            && cfg.allow_dense_metric
            && d >= 8
            && d <= cfg.max_dense_dim.min(MAX_DENSE_SPD_DIM)
            && let Some(ref chol) = b0.local_chol
            && let Some(m_chol) = metric_from_local_chol(chol, &b0.diag_scale, d)
        {
            metric_seeded_from_chol = true;
            m_chol
        } else {
            let clamped = clamp_relative_scales(&b0.diag_scale);
            LowRankDiagMetric::from_diag_scales(&clamped)
        }
    } else {
        LowRankDiagMetric::diagonal(&vec![1.0; d])
    };

    let init_starts: Vec<Vec<f64>> = if init_starts.len() == c {
        init_starts
    } else {
        (0..c)
            .map(|k| {
                let mut rng = sampling::stream(
                    cfg.seed,
                    PhaseDomain::Pilot,
                    k as u64,
                    StreamTag::Proposal,
                    10,
                );
                if basins.is_empty() {
                    (0..d).map(|_| 0.5 * rng.normal_f64()).collect()
                } else {
                    let b = &basins[k % basins.len()];
                    let z: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
                    if metric_seeded_from_chol
                        && let Some(ref chol) = b.local_chol
                        && chol.len() == d * d
                        && chol.iter().all(|v| v.is_finite())
                    {
                        let step = crate::linalg::mul_lower(chol, d, &z);
                        if step.iter().all(|v| v.is_finite()) {
                            (0..d).map(|j| b.mode[j] + 0.25 * step[j]).collect()
                        } else {
                            (0..d)
                                .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                                .collect()
                        }
                    } else {
                        (0..d)
                            .map(|j| b.mode[j] + 0.25 * b.diag_scale[j] * z[j])
                            .collect()
                    }
                }
            })
            .collect()
    };

    let mut base_cfg = NutsConfig {
        target_accept: 0.80,
        max_tree_depth: 10,
        adapt_mass_matrix: true,
        metric_adaptation: MetricAdaptation::BlockDiagLowRankFisher,
        enable_walnuts_microstep: false,
        walnuts_always_in_production: false,
        walnuts_randomized: true,
        walnuts_delta_h: 0.5,
        walnuts_max_halvings: 4,
        integrator: if cfg.use_omelyan_mn2 {
            SymplecticIntegrator::OmelyanMn2
        } else {
            SymplecticIntegrator::Leapfrog
        },
        ..NutsConfig::default()
    };

    let mut cond_gaussian: Option<ConditionalTransport> = None;
    let mut cg_note: Option<String> = None;
    let mut funnels: Vec<SubspaceFunnel> = Vec::new();
    let mut stage1_quadratic_shear_tried = false;

    let init_results: Vec<Result<PooledChainState, String>> = {
        let t_ref = &*target;
        let m_ref = &metric;
        let init_one = |k: usize| -> Result<PooledChainState, String> {
            let guard = LocalBudgetGuard::new(t_ref, budget, warm_stop, u64::MAX, warm_deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, None, &[]);
            let cand: &[f64] = &init_starts[k];
            let fallback_zero = vec![0.0; d];
            let cands: [&[f64]; 2] = [cand, &fallback_zero];
            let mut st = init_pooled_chain_with_metric(
                &mut eval,
                d,
                k as u32,
                mix(cfg.seed, 100, k as u64),
                &base_cfg,
                &cands,
                m_ref,
            )
            .map_err(|e| e.to_string())?;
            if guard.exhausted() {
                if deadline.is_some_and(|dl| dl.passed()) || budget.used() >= budget.cap() {
                    return Err("the budget ended before it had a step size".to_owned());
                }
                // `find_reasonable_step_size` inside `init_pooled_chain_with_metric` was aborted
                // by warmup deadline / budget exhaustion while overall run budget remains, falling
                // back to the `1e-5` floor. Replace the poisoned floor with a metric-preconditioned
                // default step size (`0.25 * d^{-1/4}`).
                let fallback_eps = (0.25 / (d.max(1) as f64).powf(0.25)).clamp(1e-4, 1.0);
                st.soft_recenter_step_size(fallback_eps);
            } else if let Some(eps) = explored_step_size {
                st.soft_recenter_step_size(eps.clamp(1e-7, 5.0));
            }
            Ok(st)
        };
        if parallel {
            par_map(c, init_one)
        } else {
            (0..c).map(init_one).collect()
        }
    };

    let mut states: Vec<PooledChainState> = Vec::with_capacity(c);
    for r in init_results {
        match r {
            Ok(st) => states.push(st),
            Err(reason) => {
                diag.warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
                diag.total_seconds = clock.elapsed();
                return AdaptiveWalnutsOutput {
                    chains: Vec::new(),
                    diagnostics: diag,
                    abstain_reason: Some(format!("Adaptive-WALNUTS chain init failed: {reason}")),
                    symmetry_refuted: false,
                    frozen_transport: None,
                    frozen_z_chains: None,
                };
            }
        }
    }

    let warm_seed = mix(cfg.seed, 200, 0);
    let mut step_cursor = 0_usize;
    let mut total_warmup_chain_transitions = 0_usize;
    let mut n_rescues = 0_usize;
    let mut symmetry_connected = false;
    let mut stage1_metric_symmetrized = false;
    let mut stage1_late_divs = 0_u64;
    let mut stage1_smooth = false;
    let mut stage1_child_funnels_tried = false;
    let mut stage1_child_funnels_deferred = false;
    let mut fisher_damping_active = false;
    let mut fisher_shrinkage_alpha = 0.0_f64;
    let mut warmup_extra_windows = 0_usize;
    let mut warmup_freeze_rhat: Option<f64> = None;
    let mut warmup_freeze_scale_ratio: Option<f64> = None;

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    // ------------------------------------------------------------------------
    // Stage 0: Fast equilibration (`0..s0`, max_tree_depth = 5) -> Diagonal Fisher metric.
    // Skipped when basin exploration already confirmed a single surviving basin and supplied
    // warm typical-set starts, fitted metric, and adapted step size.
    // ------------------------------------------------------------------------
    let mut metric_is_map_chol = metric_seeded_from_chol;
    if explored_unimodal && explored_step_size.is_some() {
        step_cursor = s0;
    } else if s0 > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) {
        let mut cfg0 = base_cfg.clone();
        cfg0.max_tree_depth = 5;
        let slow0 = (s0 / 3).min(s0);
        let allow0 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 4).max(1)
        };
        let ws0 = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            0,
            s0,
            slow0,
            s0,
            s0,
            warm_seed,
            &cfg0,
            budget,
            warm_stop,
            allow0,
            warm_deadline,
            parallel,
        );
        step_cursor = s0;
        total_warmup_chain_transitions += window_completed_transitions(&ws0);
        if budget.is_aborted() {
            return aborted_output(diag);
        }
        let cost = window_cost_pairs(&ws0);
        trace::stage(cfg.trace.as_ref(), "stage0", &states, &metric, &cost);

        let old_ld = metric.log_det_inv_mass();
        // The search has fitted a metric to more draws than this stage has. When Stage 0 was
        // seeded with Phase-0 `local_chol` (`8 <= d <= 96`) and equilibrated cleanly with zero
        // divergences and `>= 64` draws whose whitened `(u, h)` coordinates individually satisfy
        // `Var(u_j) ≈ 1` and `Var(h_j) ≈ 1`, preserve the dense correlation structure into Stage 1
        // instead of discarding it back to diagonal.
        let s0_divs: u64 = ws0.iter().map(|w| w.stats.divergences).sum();
        let keep_chol_metric = metric_seeded_from_chol && s0_divs == 0 && {
            let (s0_pos, s0_grad) = collect_pooled_histories(&states, 512);
            if s0_pos.len() >= 64 {
                let mut u_list = Vec::with_capacity(s0_pos.len());
                let mut h_list = Vec::with_capacity(s0_pos.len());
                for (x, g) in s0_pos.iter().zip(&s0_grad) {
                    let mut u = vec![0.0_f64; d];
                    let mut h = vec![0.0_f64; d];
                    metric.apply_sqrt_mass_transpose(x, &mut u);
                    metric.apply_whiten_force(g, &mut h);
                    u_list.push(u);
                    h_list.push(h);
                }
                whitened_stage0_matches_gaussian(&u_list, &h_list, d)
            } else {
                false
            }
        };
        metric_is_map_chol = !explored && keep_chol_metric;
        let new_metric = if explored || keep_chol_metric {
            metric.clone()
        } else {
            fit_cascade_metric(&states, &metric, false, 0, true, None, None, None)
        };
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
        }
        refresh_steps_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            scale,
            !(0.35..=3.0).contains(&scale),
            warm_seed,
            1,
            &base_cfg,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );
    }

    // ------------------------------------------------------------------------
    // Stage 1 (`s0..s1`, max_tree_depth = 7):
    //   - Rescue of chains that stalled or sit in a basin of negligible mass
    //   - Optional white-box partial non-centering (`alpha_c` adaptation)
    //   - Black-box CondGaussianTransport (`35 + 4d` metered probes), falling back
    //     to SubspaceFunnel when declined
    //   - First Dense / plate-shared / high-rank BdLr Fisher metric install
    // ------------------------------------------------------------------------
    if s1 > step_cursor && !warm_deadline.is_some_and(|dl| dl.passed()) && !budget.is_aborted() {
        let mut cfg1 = base_cfg.clone();
        cfg1.max_tree_depth = 7;
        let allow1 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 3).max(1)
        };
        let ws1 = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            step_cursor,
            s1,
            step_cursor,
            s1,
            step_cursor,
            warm_seed,
            &cfg1,
            budget,
            warm_stop,
            allow1,
            warm_deadline,
            parallel,
        );
        step_cursor = s1;
        total_warmup_chain_transitions += window_completed_transitions(&ws1);
        if budget.is_aborted() {
            return aborted_output(diag);
        }
        let cost = window_cost_pairs(&ws1);
        trace::stage(cfg.trace.as_ref(), "stage1", &states, &metric, &cost);

        if let Some(symmetry) = symmetry {
            let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            let draws: Vec<&Vec<f64>> = (states.iter())
                .flat_map(|s| s.adapter_histories().0)
                .collect();
            let holds = symmetry.holds_at(&draws, warm_seed, |x| guard.log_density(x));
            // Without evaluations there is no telling.
            if !holds && !guard.exhausted() {
                return AdaptiveWalnutsOutput {
                    chains: Vec::new(),
                    diagnostics: diag,
                    abstain_reason: None,
                    symmetry_refuted: true,
                    frozen_transport: None,
                    frozen_z_chains: None,
                };
            }
            if cond_gaussian.is_none() && funnels.is_empty() {
                symmetry_connected |= symmetry.has_copy_crossing(&states);
            }
        }
        if !symmetry_connected {
            let guard = BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            align_states(&mut states, symmetry, |x| guard.log_density(x));
        }

        let rplan = {
            let guard = LocalBudgetGuard::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
            let mut plan = rescue_plan(
                &states,
                &metric,
                warm_seed,
                1,
                ln_copies,
                |w| eval.log_density_or_neg_inf(w),
                || guard.exhausted(),
            );
            let mut eval_g = |w: &[f64], g: &mut [f64]| match eval.log_density_grad(w, g) {
                Ok(EvalOutcome::Finite(lp)) => lp,
                _ => f64::NEG_INFINITY,
            };
            augment_plan_with_collapsed_singularity_rescues(
                &states,
                &metric,
                &mut plan,
                is_strictly_unimodal_scout(basins, pruned_basins),
                warm_seed,
                1,
                Some(&mut eval_g),
                &|| guard.exhausted(),
            );
            plan
        };
        n_rescues += execute_rescue_plan(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &rplan,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );

        // Optional Stage-1 white-box partial non-centering (exclusive `&mut T` barrier).
        // Kept gated to `symmetry.is_none()`: on sign-flipping hierarchical BNNs, forcing
        // `center = 0` under orbit-equivariant partial centering regressed mixing and wall time
        // relative to pure NCP + PlateShared metric (`friends_digits_bnn` and
        // `friends_breast_cancer_bnn`).
        if let Some(recenter) = stage1_recenter
            && symmetry.is_none()
        {
            let whitened_coords = recenter(
                target,
                &mut states,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );
            if !whitened_coords.is_empty() {
                let rq_t0 = clock.elapsed();
                let rq_e0 = budget.used();
                // Preserve the Stage-1 diagonal Fisher scales of all untouched coordinates
                // (global parameters, hyperparameters, and non-whitened children) and reset only
                // the newly whitened child coordinates to unit scale (1.0), avoiding an
                // unpreconditioned 120-step re-equilibration window on anisotropic models.
                if budget.is_aborted() {
                    return aborted_output(diag);
                }

                let old_ld = metric.log_det_inv_mass();
                let s1_diag =
                    fit_cascade_metric(&states, &metric, false, 0, true, None, None, None);
                let mut diag_scales = s1_diag.diag_scales().to_vec();
                for &c_idx in &whitened_coords {
                    if c_idx < diag_scales.len() {
                        diag_scales[c_idx] = 1.0;
                    }
                }
                metric = LowRankDiagMetric::from_diag_scales(&diag_scales);
                let scale = metric_scale_ratio(old_ld, metric.log_det_inv_mass(), d);
                for st in &mut states {
                    st.reset_adapter_after_reparam();
                    st.clear_late_divergences();
                }
                refresh_steps_across_chains(
                    &*target,
                    cond_gaussian.as_ref(),
                    &funnels,
                    &mut states,
                    &metric,
                    scale,
                    true,
                    warm_seed,
                    2,
                    &base_cfg,
                    budget,
                    warm_stop,
                    warm_deadline,
                    parallel,
                );
                let mut cfg_rq = base_cfg.clone();
                cfg_rq.max_tree_depth = 7;
                let end = step_cursor + FUNNEL_REEQUIL_STEPS;
                let ws_rq = run_window_across_chains(
                    &*target,
                    cond_gaussian.as_ref(),
                    &funnels,
                    &mut states,
                    &metric,
                    step_cursor,
                    end,
                    step_cursor + 30,
                    end,
                    step_cursor + 20,
                    mix(warm_seed, 203, 1),
                    &cfg_rq,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                );
                step_cursor = end;
                total_warmup_chain_transitions += window_completed_transitions(&ws_rq);
                trace::event(cfg.trace.as_ref(), "stage1_recenter", || {
                    serde_json::json!({
                        "whitened": whitened_coords.len(),
                        "evals": budget.used().saturating_sub(rq_e0),
                        "seconds": clock.elapsed() - rq_t0,
                    })
                });
            }
        }

        if cfg.enable_funnel && !budget.is_aborted() {
            let s1_steps: usize = ws1.iter().map(|w| w.stats.completed).sum();
            let s1_divs_pre: u64 = ws1
                .iter()
                .map(|w| w.stats.divergences)
                .sum::<u64>()
                .max(states.iter().map(|s| s.late_warmup_divergences).sum());
            let s1_cost_pre = mean_cost(&ws1);
            stage1_smooth = stage1_defers_heavy_funnel_probes(s1_steps, s1_divs_pre, s1_cost_pre);
            let mut transform_installed = false;
            let cg_warm_left = if uncapped {
                u64::MAX
            } else {
                warm_stop.saturating_sub(budget.used())
            };
            let s1_has_funnel_signal = if stage1_smooth {
                let s1_histories: Vec<_> = states
                    .iter()
                    .map(PooledChainState::adapter_histories)
                    .collect();
                SubspaceFunnel::has_funnel_signal_histories(&s1_histories)
            } else {
                true
            };
            if diag.whitebox_funnel_edges == 0
                && s1_has_funnel_signal
                && v06_cond_gauss_affordable(d as u64, cg_warm_left) != 0
                && cond_gaussian.is_none()
                && funnels.is_empty()
            {
                let cg_t0 = clock.elapsed();
                let cg_e0 = budget.used();
                let cg_res = try_install_cond_gaussian(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    step_cursor,
                    warm_seed,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_cond_gaussian", || {
                    serde_json::json!({
                        "installed": cg_res.is_some(),
                        "evals": budget.used().saturating_sub(cg_e0),
                        "seconds": clock.elapsed() - cg_t0,
                    })
                });
                if let Some((ws_cg, note)) = cg_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_cg);
                    transform_installed = true;
                }
            }
            // On high-dimensional unpeeled rough targets (`d > 64`), run `NeckPencil` BEFORE
            // `SubspaceFunnel` so multi-driver hierarchical funnels recover all drivers jointly
            // with seed-stable Hessians instead of a partial single-driver `SubspaceFunnel`
            // blocking `NeckPencil`. Non-funnels reject in the cheap ~32-48 eval prescreen and
            // fall straight through to `undo_funnels`.
            if !transform_installed
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && diag.whitebox_schur_eliminated == 0
                && !stage1_smooth
                && !budget.is_aborted()
                && d > 64
            {
                let np_t0 = clock.elapsed();
                let np_e0 = budget.used();
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_precision_loss,
                    clippy::cast_sign_loss
                )]
                let np_work = (mean_cost(&ws1).max(16.0)
                    * (states.len() * (n + s3.saturating_sub(step_cursor))) as f64)
                    as u64;
                #[allow(clippy::cast_precision_loss)]
                let sec_per_eval = clock.elapsed() / budget.used().max(1) as f64;
                let (np_res, np_diag) = try_install_neck_pencil(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    np_work,
                    sec_per_eval,
                    step_cursor,
                    warm_seed,
                    0,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_neck_pencil", || {
                    serde_json::json!({
                        "installed": np_res.is_some(),
                        "evals": budget.used().saturating_sub(np_e0),
                        "seconds": clock.elapsed() - np_t0,
                        "n_drivers": np_diag.n_drivers,
                        "child_ranks": np_diag.child_ranks,
                        "complement_dim": np_diag.complement_dim,
                        "reject_reason": np_diag.reject_reason,
                        "min_prior_frac": np_diag.min_prior_frac_observed,
                        "max_neck_mass_rate": np_diag.max_neck_mass_rate_observed,
                        "candidate_neck_mass_rates": np_diag.candidate_neck_mass_rates,
                        "max_roundtrip_err": np_diag.max_roundtrip_err,
                        "max_vjp_err": np_diag.max_vjp_err,
                    })
                });
                if let Some((ws_np, note)) = np_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_np);
                    transform_installed = true;
                }
            }
            if !transform_installed && !budget.is_aborted() {
                if diag.whitebox_funnel_edges == 0 && stage1_smooth {
                    stage1_child_funnels_deferred = true;
                }
                let uf_t0 = clock.elapsed();
                let uf_e0 = budget.used();
                let uf_res = undo_funnels(
                    &*target,
                    &mut cond_gaussian,
                    &mut funnels,
                    &mut states,
                    &mut metric,
                    diag.whitebox_funnel_edges == 0 && !stage1_smooth,
                    s1_cost_pre,
                    n + s3.saturating_sub(step_cursor),
                    step_cursor,
                    warm_seed,
                    0,
                    &clock,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    &mut stage1_child_funnels_tried,
                );
                trace::event(cfg.trace.as_ref(), "stage1_undo_funnels", || {
                    serde_json::json!({
                        "installed": uf_res.is_some(),
                        "deferred_smooth": stage1_smooth,
                        "evals": budget.used().saturating_sub(uf_e0),
                        "seconds": clock.elapsed() - uf_t0,
                    })
                });
                if let Some(undone) = uf_res {
                    step_cursor += undone.steps;
                    total_warmup_chain_transitions += undone.completed_chain_transitions;
                    cg_note = undone.note;
                }
            }
            if cfg.enable_funnel
                && cfg.enable_quadratic_shear
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && !budget.is_aborted()
                && (2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d)
            {
                let qs_t0 = clock.elapsed();
                let qs_e0 = budget.used();
                stage1_quadratic_shear_tried = true;
                let (qs_res, qs_diag) = try_install_quadratic_shear(
                    &*target,
                    &mut cond_gaussian,
                    &funnels,
                    &mut states,
                    &mut metric,
                    step_cursor,
                    warm_seed,
                    0,
                    &base_cfg,
                    budget,
                    warm_stop,
                    allow1,
                    warm_deadline,
                    parallel,
                    uncapped,
                );
                trace::event(cfg.trace.as_ref(), "stage1_quadratic_shear", || {
                    serde_json::json!({
                        "installed": qs_res.is_some(),
                        "evals": budget.used().saturating_sub(qs_e0),
                        "seconds": clock.elapsed() - qs_t0,
                        "n_predictors": qs_diag.n_predictors,
                        "n_curved_children": qs_diag.n_curved_children,
                        "rho_frob_before": qs_diag.rho_frob_before,
                        "rho_frob_after": qs_diag.rho_frob_after,
                        "reject_reason": qs_diag.reject_reason,
                    })
                });
                if let Some((ws_qs, note)) = qs_res {
                    cg_note = Some(note);
                    step_cursor += FUNNEL_REEQUIL_STEPS;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_qs);
                }
            }
        }

        if budget.is_aborted() {
            return aborted_output(diag);
        }

        let old_ld = metric.log_det_inv_mass();
        let old_dense = metric.has_dense();
        let old_plate = metric.has_plate();
        let old_rank = metric.rank();
        let s1_divs: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
        stage1_late_divs = s1_divs;
        let (mut new_metric, s1_alpha) = fit_cascade_metric_with_damping(
            &states,
            &metric,
            cfg.allow_dense_metric,
            cfg.max_dense_dim,
            false,
            if s1_divs >= 6 { Some(0.45) } else { None },
            None,
            plate_blocks,
            &cfg.fisher_damping,
        );
        if let Some(alpha) = s1_alpha {
            fisher_damping_active = true;
            fisher_shrinkage_alpha = alpha;
        } else {
            fisher_damping_active = false;
            fisher_shrinkage_alpha = 0.0;
        }
        if symmetry_connected
            && cond_gaussian.is_none()
            && funnels.is_empty()
            && let Some(sym) = symmetry
        {
            new_metric = symmetrize_metric(new_metric, sym, cfg.allow_dense_metric, plate_blocks);
            stage1_metric_symmetrized = true;
        }
        let scale = metric_scale_ratio(old_ld, new_metric.log_det_inv_mass(), d);
        let struct_changed = old_dense != new_metric.has_dense()
            || old_plate != new_metric.has_plate()
            || (old_rank == 0) != (new_metric.rank() == 0)
            || !(0.35..=3.0).contains(&scale)
            || (metric_is_map_chol && !metric_is_stable(&metric, &new_metric));
        metric = new_metric;
        for st in &mut states {
            st.reset_adapter_after_reparam();
            st.clear_late_divergences();
        }
        refresh_steps_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &metric,
            scale,
            struct_changed,
            warm_seed,
            3,
            &base_cfg,
            budget,
            warm_stop,
            warm_deadline,
            parallel,
        );
    }

    // ------------------------------------------------------------------------
    // Stage 2 (`s1..s2`, max_tree_depth = 9 for d <= 100, 8 for d > 100 or capped):
    //   - Optional strict smooth early-warmup exit checkpoint (~step 256..272) via
    //     Anneal-verified `v06_early_warmup_exit`
    //   - Main pooled metric-estimation window under the Stage-1 metric
    //   - Second rescue
    //   - Fit & FREEZE final metric permanently!
    // ------------------------------------------------------------------------
    let stage2_len = s2.saturating_sub(s1);
    let stage2_end = step_cursor + stage2_len;
    let mut stage2_rough = false;
    let mut stage2_post_divs = 0_u64;
    let mut stage2_energy_ok = false;
    let mut early_exit_taken = false;
    let mut high_d_stiff_funnel = false;
    let mut stage2_probe_clean = false;
    let mut s2_saturated_high_d = false;
    let mut s2_mix_clean = false;
    let mut s2_mix_stats: Option<Stage2MixingStats> = None;
    if stage2_len > 0 && !warm_deadline.is_some_and(|dl| dl.passed()) && !budget.is_aborted() {
        let mut cfg2 = base_cfg.clone();
        cfg2.max_tree_depth = if uncapped && d <= 100 { 9 } else { 8 };
        let allow2 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64 * 2).max(1)
        };

        let can_check_early_exit = uncapped
            && !multi_basin_warmup
            && funnels.is_empty()
            && cond_gaussian.is_none()
            && step_cursor >= 200
            && stage2_len >= 64
            && d <= 160;

        let stage2_start = step_cursor;
        let stage2_div_start = stage2_start + (stage2_end - stage2_start) / 2;
        debug_assert_eq!(usize::midpoint(stage2_start, stage2_end), stage2_div_start);

        let mut s2_ws: Vec<WindowChainStat> = Vec::new();
        if can_check_early_exit {
            let probe_len = 256_usize
                .saturating_sub(step_cursor)
                .max(32)
                .min(stage2_len);
            let probe_end = step_cursor + probe_len;
            let ws2a = run_window_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                step_cursor,
                probe_end,
                stage2_start,
                probe_end,
                stage2_start,
                warm_seed,
                &cfg2,
                budget,
                warm_stop,
                allow2,
                warm_deadline,
                parallel,
            );
            step_cursor = probe_end;
            total_warmup_chain_transitions += window_completed_transitions(&ws2a);
            if budget.is_aborted() {
                return aborted_output(diag);
            }

            let s2a_elig: u64 = ws2a.iter().map(|w| w.stats.eligible_transitions).sum();
            let s2a_divs: u64 = ws2a.iter().map(|w| w.stats.divergences).sum();
            let early_exit_divs = early_exit_divergence_count(stage1_late_divs, s2a_divs);
            if let Some(sym) = symmetry
                && cond_gaussian.is_none()
                && funnels.is_empty()
            {
                symmetry_connected |= sym.has_copy_crossing(&states);
            }
            // On short probe windows (`probe_samples < (6 * d).max(256)`), refitting a fresh
            // Dense/BdLr metric on ~128 draws suffers sample-size rank/block mismatch against the
            // 640-draw Stage-1 metric. Test out-of-sample stability directly in `metric`-whitened
            // coordinates (`u = S^{-1} x`, `h = S^T g`), where any converged metric (Dense, Plate,
            // BdLr, or Diagonal) satisfies `Cov(u) = Cov(h) = I_d` along all coordinates, adjacent
            // pairs, and Rademacher directions with finite-sample-calibrated bounds.
            let probe_samples: usize = states.iter().map(|s| s.adapter_histories().0.len()).sum();
            let use_whitened_probe = probe_samples < (6 * d).max(256);
            let geom_stable = if use_whitened_probe {
                let (probe_pos, probe_grad) = collect_pooled_histories(&states, 1024);
                let n_p = probe_pos.len();
                if n_p < 16 {
                    false
                } else {
                    let mut u_list: Vec<Vec<f64>> = Vec::with_capacity(n_p);
                    let mut h_list: Vec<Vec<f64>> = Vec::with_capacity(n_p);
                    for (x, g) in probe_pos.iter().zip(&probe_grad) {
                        let mut u = vec![0.0_f64; d];
                        let mut h = vec![0.0_f64; d];
                        metric.apply_sqrt_mass_transpose(x, &mut u);
                        metric.apply_whiten_force(g, &mut h);
                        u_list.push(u);
                        h_list.push(h);
                    }
                    let ones = vec![1.0_f64; d];
                    let w_diag = fit_fisher_diagonal_from_history(&u_list, &h_list, &ones);
                    let log_det_w: f64 = w_diag
                        .iter()
                        .map(|&v| {
                            if v > 0.0 && v.is_finite() {
                                v.ln()
                            } else {
                                f64::NAN
                            }
                        })
                        .sum();
                    let scale = metric_scale_ratio(0.0, log_det_w, d);
                    let max_diag_tol = if d >= 16 { 0.55 } else { 0.45 };
                    let mut abs_logs: Vec<f64> = Vec::with_capacity(d);
                    let mut diag_all_finite = true;
                    for &v in &w_diag {
                        if v.is_finite() && v > 0.0 {
                            abs_logs.push(v.ln().abs());
                        } else {
                            diag_all_finite = false;
                            break;
                        }
                    }
                    let diag_ok =
                        diag_all_finite && scale.is_finite() && (0.80..=1.25).contains(&scale) && {
                            abs_logs.sort_by(f64::total_cmp);
                            let med = abs_logs[abs_logs.len() / 2];
                            let max_v = abs_logs[abs_logs.len() - 1];
                            med <= 0.22 && max_v <= max_diag_tol
                        };
                    if !diag_ok {
                        false
                    } else if d < 2 {
                        true
                    } else {
                        let n_f = n_p as f64;
                        let shrink_w = n_f / (n_f + 5.0);
                        let dir_tol = if d >= 16 { 0.50 } else { 0.42 };
                        let check_whitened_dir = |v: &[f64]| -> bool {
                            let mut sum_u = 0.0_f64;
                            let mut sum_h = 0.0_f64;
                            for (u, h) in u_list.iter().zip(&h_list) {
                                let pu: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
                                let ph: f64 = v.iter().zip(h).map(|(a, b)| a * b).sum();
                                sum_u += pu;
                                sum_h += ph;
                            }
                            let mean_u = sum_u / n_f;
                            let mean_h = sum_h / n_f;
                            let mut var_u = 0.0_f64;
                            let mut var_h = 0.0_f64;
                            for (u, h) in u_list.iter().zip(&h_list) {
                                let du = v.iter().zip(u).map(|(a, b)| a * b).sum::<f64>() - mean_u;
                                let dh = v.iter().zip(h).map(|(a, b)| a * b).sum::<f64>() - mean_h;
                                var_u += du * du;
                                var_h += dh * dh;
                            }
                            var_u /= (n_p - 1) as f64;
                            var_h /= (n_p - 1) as f64;
                            if !var_u.is_finite()
                                || !var_h.is_finite()
                                || var_u <= 1e-30
                                || var_h <= 1e-30
                            {
                                return false;
                            }
                            let log_ratio = 0.5 * (var_u.ln() - var_h.ln()) * shrink_w;
                            log_ratio.is_finite() && log_ratio.abs() <= dir_tol
                        };
                        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
                        let mut v = vec![0.0_f64; d];
                        let mut dirs_ok = true;
                        let step = (d / 16).max(1);
                        'pairs: for i in (0..d - 1).step_by(step) {
                            for sign in [1.0_f64, -1.0_f64] {
                                v[i] = inv_sqrt2;
                                v[i + 1] = sign * inv_sqrt2;
                                let ok = check_whitened_dir(&v);
                                v[i] = 0.0;
                                v[i + 1] = 0.0;
                                if !ok {
                                    dirs_ok = false;
                                    break 'pairs;
                                }
                            }
                        }
                        if dirs_ok {
                            let inv_sqrt_d = (d as f64).sqrt().recip();
                            for pat in 0..4_u64 {
                                for (i, vi) in v.iter_mut().enumerate() {
                                    let bit = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                                        ^ pat.wrapping_mul(0xBF58_476D_1CE4_E5B9))
                                        >> 63;
                                    *vi = if bit == 0 { inv_sqrt_d } else { -inv_sqrt_d };
                                }
                                if !check_whitened_dir(&v) {
                                    dirs_ok = false;
                                    break;
                                }
                            }
                        }
                        dirs_ok
                    }
                }
            } else {
                let (mut cand_metric, _) = fit_cascade_metric_with_damping(
                    &states,
                    &metric,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    false,
                    None,
                    None,
                    plate_blocks,
                    &cfg.fisher_damping,
                );
                if symmetry_connected
                    && cond_gaussian.is_none()
                    && funnels.is_empty()
                    && let Some(sym) = symmetry
                {
                    cand_metric =
                        symmetrize_metric(cand_metric, sym, cfg.allow_dense_metric, plate_blocks);
                }
                metric_is_stable(&metric, &cand_metric)
            };
            let metric_stable =
                u32::from((!symmetry_connected || stage1_metric_symmetrized) && geom_stable);
            // At a short probe checkpoint (`m = 32`), dual averaging's instantaneous `st.eps`
            // oscillates around `st.final_step_size()` (`f_eps`) even when `f_eps` has converged
            // tightly across chains. Accept when either strict `eps_is_aligned` passes or all
            // chains' `f_eps` agree (`<= 1.8x`), each chain's `st.eps` is within `e^1` of `f_eps`,
            // and the pooled geometric mean `geo(st.eps) / geo(f_eps)` shows no drift (`<= 0.35`).
            let probe_eps_ok = eps_is_aligned(&states) || {
                let mut min_f = f64::INFINITY;
                let mut max_f = 0.0_f64;
                let mut log_ratio_sum = 0.0_f64;
                let mut ok = !states.is_empty();
                for st in &states {
                    let f_eps = st.final_step_size();
                    if !f_eps.is_finite() || f_eps <= 0.0 || !st.eps.is_finite() || st.eps <= 0.0 {
                        ok = false;
                        break;
                    }
                    let lr = (st.eps / f_eps).ln();
                    if lr.abs() > 1.0 {
                        ok = false;
                        break;
                    }
                    log_ratio_sum += lr;
                    min_f = min_f.min(f_eps);
                    max_f = max_f.max(f_eps);
                }
                ok && min_f.is_finite()
                    && min_f > 0.0
                    && (max_f / min_f) <= 1.8
                    && (log_ratio_sum / (states.len() as f64)).abs() <= 0.35
            };
            let eps_aligned = u32::from(probe_eps_ok);
            let no_energy_spikes = u32::from(check_energy_tail_ok(&states, d));
            let no_funnel_accepted = u32::from(funnels.is_empty() && cond_gaussian.is_none());
            let probe_histories: Vec<_> = states
                .iter()
                .map(PooledChainState::adapter_histories)
                .collect();
            let probe_has_funnel_signal =
                SubspaceFunnel::has_funnel_signal_histories(&probe_histories);
            let rhat_clean = u32::from(window_lp_rhat_clean(&states));
            trace::event(cfg.trace.as_ref(), "stage2_probe", || {
                serde_json::json!({
                    "step_cursor": step_cursor,
                    "probe_samples": probe_samples,
                    "metric_stable": metric_stable,
                    "eps_aligned": eps_aligned,
                    "no_energy_spikes": no_energy_spikes,
                    "no_funnel_accepted": no_funnel_accepted,
                    "rhat_clean": rhat_clean,
                    "s1_divs": stage1_late_divs,
                    "s2a_divs": s2a_divs,
                    "s2a_elig": s2a_elig,
                })
            });
            if s2a_elig >= 32
                && !probe_has_funnel_signal
                && (!stage1_child_funnels_deferred || mean_cost(&ws2a) <= 32.0)
                && v06_early_warmup_exit(
                    metric_stable,
                    eps_aligned,
                    no_energy_spikes,
                    no_funnel_accepted,
                    rhat_clean,
                    early_exit_divs,
                ) == 1
            {
                early_exit_taken = true;
                stage2_probe_clean = true;
                stage2_energy_ok = true;
                let cost = window_cost_pairs(&ws2a);
                trace::stage(
                    cfg.trace.as_ref(),
                    "stage2_early_exit",
                    &states,
                    &metric,
                    &cost,
                );
                diag.notes.push(format!(
                    "Smooth early-warmup exit at step {step_cursor} (all 5 strict gates passed)"
                ));
            }
            s2_ws = ws2a;
        }

        if !early_exit_taken && stage2_end > step_cursor {
            let ws2b = run_window_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                step_cursor,
                stage2_end,
                stage2_start,
                stage2_end,
                stage2_start,
                warm_seed,
                &cfg2,
                budget,
                warm_stop,
                allow2,
                warm_deadline,
                parallel,
            );
            step_cursor = stage2_end;
            total_warmup_chain_transitions += window_completed_transitions(&ws2b);
            if budget.is_aborted() {
                return aborted_output(diag);
            }
            if s2_ws.is_empty() {
                s2_ws = ws2b;
            } else {
                for (a, b) in s2_ws.iter_mut().zip(ws2b.iter()) {
                    a.stats.completed += b.stats.completed;
                    a.stats.eligible_transitions += b.stats.eligible_transitions;
                    a.stats.divergences += b.stats.divergences;
                    a.evals += b.evals;
                }
            }
        }

        if !early_exit_taken {
            let cost = window_cost_pairs(&s2_ws);
            trace::stage(cfg.trace.as_ref(), "stage2", &states, &metric, &cost);

            // The transforms have coordinates of their own, in which the symmetry is another map.
            if cond_gaussian.is_none() && funnels.is_empty() {
                if let Some(sym) = symmetry {
                    symmetry_connected |= sym.has_copy_crossing(&states);
                }
                if !symmetry_connected {
                    let guard =
                        BudgetedTarget::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
                    align_states(&mut states, symmetry, |x| guard.log_density(x));
                }
            }

            let rplan2 = {
                let guard =
                    LocalBudgetGuard::new(&*target, budget, warm_stop, u64::MAX, warm_deadline);
                let mut eval =
                    CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
                let mut plan = rescue_plan(
                    &states,
                    &metric,
                    warm_seed,
                    2,
                    ln_copies,
                    |w| eval.log_density_or_neg_inf(w),
                    || guard.exhausted(),
                );
                let mut eval_g = |w: &[f64], g: &mut [f64]| match eval.log_density_grad(w, g) {
                    Ok(EvalOutcome::Finite(lp)) => lp,
                    _ => f64::NEG_INFINITY,
                };
                augment_plan_with_collapsed_singularity_rescues(
                    &states,
                    &metric,
                    &mut plan,
                    is_strictly_unimodal_scout(basins, pruned_basins),
                    warm_seed,
                    2,
                    Some(&mut eval_g),
                    &|| guard.exhausted(),
                );
                plan
            };
            n_rescues += execute_rescue_plan(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &rplan2,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );

            // Stage 1 can be too short to resolve a funnel that Stage 2 shows. If so, what matters
            // is how rough the target still is in the new coordinates. Skip a redundant second
            // from-scratch ChildFunnels search when Stage 1 already searched (or deferred because
            // Stage 1 was smooth) and Stage 2 remains smooth and cheap; otherwise retry BOTH
            // `undo_funnels` and `try_install_neck_pencil` whenever
            // `s2_divs_pre > 0 || s2_cost_pre > 32.0`.
            let undone = if cfg.enable_funnel && !budget.is_aborted() {
                let uf2_t0 = clock.elapsed();
                let uf2_e0 = budget.used();
                let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                let s2_cost_pre = mean_cost(&s2_ws);
                let search_children_s2 = stage2_should_search_children(
                    diag.whitebox_funnel_edges,
                    stage1_child_funnels_tried,
                    stage1_child_funnels_deferred,
                    s2_divs_pre,
                    s2_cost_pre,
                );
                let skip_stage2_subspace_probe = stage1_smooth
                    && cond_gaussian.is_none()
                    && funnels.is_empty()
                    && !search_children_s2
                    && s2_divs_pre == 0
                    && s2_cost_pre <= 32.0;
                let mut stage2_tried = false;
                let res = if skip_stage2_subspace_probe {
                    None
                } else {
                    undo_funnels(
                        &*target,
                        &mut cond_gaussian,
                        &mut funnels,
                        &mut states,
                        &mut metric,
                        search_children_s2,
                        s2_cost_pre,
                        n + s3.saturating_sub(s2),
                        step_cursor,
                        warm_seed,
                        2,
                        &clock,
                        &base_cfg,
                        budget,
                        warm_stop,
                        allow2,
                        warm_deadline,
                        parallel,
                        &mut stage2_tried,
                    )
                };
                trace::event(cfg.trace.as_ref(), "stage2_undo_funnels", || {
                    serde_json::json!({
                        "installed": res.is_some(),
                        "evals": budget.used().saturating_sub(uf2_e0),
                        "seconds": clock.elapsed() - uf2_t0,
                    })
                });
                res
            } else {
                None
            };
            if let Some(undone) = &undone {
                step_cursor += undone.steps;
                total_warmup_chain_transitions += undone.completed_chain_transitions;
                cg_note = undone.note.clone().or(cg_note);
            }
            if budget.is_aborted() {
                return aborted_output(diag);
            }
            let mut np_s2_ws: Option<Vec<WindowChainStat>> = None;
            let mut np_refined_histories: Option<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = None;
            let mut np_pre_refine_mix: Option<Stage2MixingStats> = None;
            if cfg.enable_funnel {
                if matches!(cond_gaussian, Some(ConditionalTransport::NeckPencil(_))) {
                    let pre_mix = if d > 200 {
                        measure_stage2_mixing(&states, None)
                    } else {
                        None
                    };
                    if let Some((note, r_pos, r_grad)) = try_refine_neck_pencil_complement(
                        &*target,
                        &mut cond_gaussian,
                        &funnels,
                        &mut states,
                        budget,
                        warm_stop,
                        warm_deadline,
                        parallel,
                    ) {
                        cg_note = Some(note);
                        np_refined_histories = Some((r_pos, r_grad));
                        np_pre_refine_mix = pre_mix;
                    }
                } else if cond_gaussian.is_none()
                    && funnels.is_empty()
                    && diag.whitebox_funnel_edges == 0
                    && diag.whitebox_schur_eliminated == 0
                    && d > 64
                {
                    let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                    let s2_cost_pre = mean_cost(&s2_ws);
                    if s2_divs_pre > 0 || s2_cost_pre > 32.0 {
                        let np2_t0 = clock.elapsed();
                        let np2_e0 = budget.used();
                        #[allow(
                            clippy::cast_possible_truncation,
                            clippy::cast_precision_loss,
                            clippy::cast_sign_loss
                        )]
                        let np_work = (s2_cost_pre.max(16.0)
                            * (states.len() * (n + s3.saturating_sub(s2))) as f64)
                            as u64;
                        #[allow(clippy::cast_precision_loss)]
                        let sec_per_eval = clock.elapsed() / budget.used().max(1) as f64;
                        let (np_res, np_diag) = try_install_neck_pencil(
                            &*target,
                            &mut cond_gaussian,
                            &funnels,
                            &mut states,
                            &mut metric,
                            np_work,
                            sec_per_eval,
                            step_cursor,
                            warm_seed,
                            1,
                            &base_cfg,
                            budget,
                            warm_stop,
                            allow2,
                            warm_deadline,
                            parallel,
                            uncapped,
                        );
                        trace::event(cfg.trace.as_ref(), "stage2_neck_pencil", || {
                            serde_json::json!({
                                "installed": np_res.is_some(),
                                "evals": budget.used().saturating_sub(np2_e0),
                                "seconds": clock.elapsed() - np2_t0,
                                "n_drivers": np_diag.n_drivers,
                                "child_ranks": np_diag.child_ranks,
                                "complement_dim": np_diag.complement_dim,
                                "reject_reason": np_diag.reject_reason,
                                "min_prior_frac": np_diag.min_prior_frac_observed,
                                "max_neck_mass_rate": np_diag.max_neck_mass_rate_observed,
                                "candidate_neck_mass_rates": np_diag.candidate_neck_mass_rates,
                                "max_roundtrip_err": np_diag.max_roundtrip_err,
                                "max_vjp_err": np_diag.max_vjp_err,
                            })
                        });
                        if let Some((ws_np, note)) = np_res {
                            cg_note = Some(note);
                            step_cursor += FUNNEL_REEQUIL_STEPS;
                            total_warmup_chain_transitions += window_completed_transitions(&ws_np);
                            np_s2_ws = Some(ws_np);
                        }
                    }
                }
            }
            if cfg.enable_funnel
                && cfg.enable_quadratic_shear
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && diag.whitebox_funnel_edges == 0
                && !budget.is_aborted()
                && (2..=MAX_QUADRATIC_SHEAR_DIM).contains(&d)
            {
                let s2_divs_pre: u64 = s2_ws.iter().map(|w| w.stats.divergences).sum();
                let s2_cost_pre = mean_cost(&s2_ws);
                if !stage1_quadratic_shear_tried || s2_divs_pre > 0 || s2_cost_pre > 32.0 {
                    let qs2_t0 = clock.elapsed();
                    let qs2_e0 = budget.used();
                    let (qs_res, qs_diag) = try_install_quadratic_shear(
                        &*target,
                        &mut cond_gaussian,
                        &funnels,
                        &mut states,
                        &mut metric,
                        step_cursor,
                        warm_seed,
                        1,
                        &base_cfg,
                        budget,
                        warm_stop,
                        allow2,
                        warm_deadline,
                        parallel,
                        uncapped,
                    );
                    trace::event(cfg.trace.as_ref(), "stage2_quadratic_shear", || {
                        serde_json::json!({
                            "installed": qs_res.is_some(),
                            "evals": budget.used().saturating_sub(qs2_e0),
                            "seconds": clock.elapsed() - qs2_t0,
                            "n_predictors": qs_diag.n_predictors,
                            "n_curved_children": qs_diag.n_curved_children,
                            "rho_frob_before": qs_diag.rho_frob_before,
                            "rho_frob_after": qs_diag.rho_frob_after,
                            "reject_reason": qs_diag.reject_reason,
                        })
                    });
                    if let Some((ws_qs, note)) = qs_res {
                        cg_note = Some(note);
                        step_cursor += FUNNEL_REEQUIL_STEPS;
                        total_warmup_chain_transitions += window_completed_transitions(&ws_qs);
                        np_s2_ws = Some(ws_qs);
                    }
                }
            }
            let eff_s2 = np_s2_ws
                .as_ref()
                .or_else(|| undone.as_ref().map(|u| &u.windows))
                .unwrap_or(&s2_ws);
            // Children on their own scales are cheap in the new coordinates, whatever they were.
            let many = matches!(
                cond_gaussian,
                Some(ConditionalTransport::ManyChildren(_) | ConditionalTransport::NeckPencil(_))
            );
            let avg_s2_cost = mean_cost(if many { eff_s2 } else { &s2_ws });
            // Normalize tree cost by gradient evals per macro-step (`2.0` for `OmelyanMn2`, `1.0`
            // for `Leapfrog`) so 2-stage symplectic integration never falsely trips
            // `high_d_stiff_funnel` or `s2_saturated_high_d` on smooth `d > 100` targets.
            let evals_per_macro = match base_cfg.integrator {
                SymplecticIntegrator::Leapfrog => 1.0,
                SymplecticIntegrator::OmelyanMn2 => 2.0,
            };
            let avg_s2_macro_cost = avg_s2_cost / evals_per_macro;
            let s2_divs_exact: u64 = eff_s2.iter().map(|w| w.stats.divergences).sum();
            let s2_elig_exact: u64 = eff_s2.iter().map(|w| w.stats.eligible_transitions).sum();
            let stage2_divs_total: u64 = states.iter().map(|s| s.late_warmup_divergences).sum();
            stage2_post_divs = s2_divs_exact;
            stage2_rough = divergences_escalate_exact(s2_divs_exact, s2_elig_exact);
            high_d_stiff_funnel = d > 100 && (avg_s2_macro_cost > 120.0 || stage2_divs_total >= 6);
            s2_saturated_high_d = d > 200 && avg_s2_macro_cost > 120.0;
            if s2_saturated_high_d {
                let s2_sym = if cond_gaussian.is_none() && funnels.is_empty() {
                    symmetry
                } else {
                    None
                };
                s2_mix_stats = np_pre_refine_mix.or_else(|| measure_stage2_mixing(&states, s2_sym));
                // Require Stage 2 to have zero post-midpoint roughness, tight log-density R-hat
                // (`<= 1.025`), genuine log-density bulk ESS surplus (`>= 20%` of Stage-2 draws),
                // and well-mixed median coordinate/invariant statistics (`med_rhat <= 1.02`,
                // `med_ess >= 25%` of Stage-2 tail draws) before testing depth-7 Stage 3 and
                // production. Struggling/borderline seeds or slow high-D targets stay at depth 10.
                s2_mix_clean = !stage2_rough
                    && s2_mix_stats.is_some_and(|m| {
                        let n_lp = m.n_lp_total as f64;
                        let n_tail = m.n_draws_total as f64;
                        m.lp_rhat <= 1.025
                            && m.lp_ess >= 0.20 * n_lp
                            && m.med_rhat <= 1.02
                            && m.med_ess >= 0.25 * n_tail
                    });
            }
            if d <= 64 && stage2_rough {
                base_cfg.target_accept = 0.88;
            } else if d <= 100 && stage2_rough {
                base_cfg.target_accept = if stage2_divs_total >= 8 { 0.88 } else { 0.85 };
            } else if stage2_rough && !high_d_stiff_funnel {
                base_cfg.target_accept = 0.85;
            }

            if budget.is_aborted() {
                return aborted_output(diag);
            }

            let old_ld = metric.log_det_inv_mass();
            let old_dense = metric.has_dense();
            let old_plate = metric.has_plate();
            let old_rank = metric.rank();
            let corr_override = if high_d_stiff_funnel || stage2_divs_total >= 6 {
                Some(0.45)
            } else {
                None
            };
            let max_rank_override = high_d_stiff_funnel.then_some(36);
            let hist_cap = cascade_hist_cap(d);
            let (mut final_metric, s2_alpha) = if let Some((ref r_pos, ref r_grad)) =
                np_refined_histories
                && r_pos.len() >= 8
            {
                let neutral = vec![1.0_f64; d];
                let diag_new = fit_fisher_diagonal_from_history(r_pos, r_grad, &neutral);
                fit_metric_from_pooled_histories(
                    r_pos,
                    r_grad,
                    &diag_new,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    corr_override,
                    max_rank_override,
                    plate_blocks,
                    &cfg.fisher_damping,
                )
            } else {
                fit_cascade_metric_with_damping(
                    &states,
                    &metric,
                    cfg.allow_dense_metric,
                    cfg.max_dense_dim,
                    false,
                    corr_override,
                    max_rank_override,
                    plate_blocks,
                    &cfg.fisher_damping,
                )
            };
            if let Some(alpha) = s2_alpha {
                fisher_damping_active = true;
                fisher_shrinkage_alpha = alpha;
            } else {
                fisher_damping_active = false;
                fisher_shrinkage_alpha = 0.0;
            }
            if symmetry_connected
                && cond_gaussian.is_none()
                && funnels.is_empty()
                && let Some(sym) = symmetry
            {
                final_metric =
                    symmetrize_metric(final_metric, sym, cfg.allow_dense_metric, plate_blocks);
            }
            let scale = metric_scale_ratio(old_ld, final_metric.log_det_inv_mass(), d);
            let s2_dis_sym = if cond_gaussian.is_none() && funnels.is_empty() {
                symmetry
            } else {
                None
            };
            let mut dis_metrics =
                measure_warmup_disagreement(&states, s2_dis_sym, scale.max(scale.recip()));
            let guard_cfg = &cfg.warmup_disagreement_guard;
            // Snapshot Stage-2 histories ONLY when the opt-in disagreement guard is enabled,
            // so extra windows pool Stage-2 + extra draws rather than discarding Stage-2 data.
            let (mut guard_pooled_pos, mut guard_pooled_grad) =
                if guard_cfg.enabled && guard_cfg.max_extra_windows > 0 && c >= 2 {
                    if let Some((ref r_pos, ref r_grad)) = np_refined_histories
                        && r_pos.len() >= 8
                    {
                        (r_pos.clone(), r_grad.clone())
                    } else {
                        collect_pooled_histories(&states, hist_cap)
                    }
                } else {
                    (Vec::new(), Vec::new())
                };
            let mut best_metric_samples = guard_pooled_pos.len();
            let struct_changed = np_refined_histories.is_some()
                || old_dense != final_metric.has_dense()
                || old_plate != final_metric.has_plate()
                || (old_rank == 0) != (final_metric.rank() == 0)
                || !(0.35..=3.0).contains(&scale);
            // Capture Stage-2 energy tail health BEFORE `reset_adapter_after_reparam()` clears
            // `window_lps` and adapter histories.
            stage2_energy_ok = check_energy_tail_ok(&states, d);
            metric = final_metric;
            for st in &mut states {
                st.reset_adapter_after_reparam();
                st.clear_late_divergences();
            }
            let has_collapsed_step = |sts: &[PooledChainState]| -> bool {
                let mut es: Vec<f64> = sts
                    .iter()
                    .filter_map(|s| {
                        let e = if s.eps.is_finite() && s.eps > 0.0 {
                            s.final_step_size().min(s.eps)
                        } else {
                            s.final_step_size()
                        };
                        (e.is_finite() && e > 0.0).then_some(e)
                    })
                    .collect();
                if es.len() < 2 {
                    return false;
                }
                es.sort_by(f64::total_cmp);
                let med = es[es.len() / 2];
                es[0] < 0.25 * med
            };
            let mut stage2_collapsed_step = has_collapsed_step(&states);
            refresh_steps_across_chains(
                &*target,
                cond_gaussian.as_ref(),
                &funnels,
                &mut states,
                &metric,
                scale,
                struct_changed,
                warm_seed,
                4,
                &base_cfg,
                budget,
                warm_stop,
                warm_deadline,
                parallel,
            );
            if high_d_stiff_funnel {
                base_cfg.target_accept = 0.80;
                base_cfg.enable_walnuts_microstep = true;
                base_cfg.walnuts_always_in_production = true;
                base_cfg.walnuts_randomized = true;
                base_cfg.walnuts_max_halvings = if d > 200 { 2 } else { 3 };
                base_cfg.walnuts_delta_h = if d > 200 { 1.60 } else { 1.25 };
                if base_cfg.integrator == SymplecticIntegrator::OmelyanMn2 {
                    base_cfg.integrator = SymplecticIntegrator::Leapfrog;
                    for st in &mut states {
                        if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                            st.shift_step_size_scale(0.5);
                            st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                        }
                    }
                }
                for st in &mut states {
                    st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
                }
            } else if stage2_rough {
                for st in &mut states {
                    st.reset_dual_averaging_for_target_accept(st.eps, base_cfg.target_accept);
                }
            }

            // Capped opt-in warmup disagreement guard (`Cascade.Metrics.FisherDamping.runWarmup`):
            // when `rhat > rhat_max || scale_ratio > scale_ratio_max`, run at most
            // `max_extra_windows` bounded adaptation windows, pooling Stage 2 + extra draws
            // and never downgrading an incumbent dense/plate metric before permanent freeze.
            if guard_cfg.enabled && guard_cfg.max_extra_windows > 0 && c >= 2 {
                let extra_steps = guard_cfg.extra_window_steps.max(32);
                let min_extra_evals = (c as u64) * 32;
                while warmup_extra_windows < guard_cfg.max_extra_windows
                    && !warm_deadline.is_some_and(|dl| dl.passed())
                    && !budget.is_aborted()
                    && (uncapped || warm_stop.saturating_sub(budget.used()) >= min_extra_evals)
                {
                    let Some(dm) = dis_metrics else { break };
                    if !warmup_disagrees(
                        dm.max_rhat,
                        guard_cfg.rhat_max,
                        dm.scale_ratio,
                        guard_cfg.scale_ratio_max,
                    ) {
                        break;
                    }
                    let extra_start = step_cursor;
                    let extra_end = extra_start + extra_steps;
                    let allow_extra = if uncapped {
                        u64::MAX
                    } else {
                        warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
                    };
                    let extra_seed = mix(warm_seed, 240, warmup_extra_windows as u64);
                    let ws_extra = run_window_across_chains(
                        &*target,
                        cond_gaussian.as_ref(),
                        &funnels,
                        &mut states,
                        &metric,
                        extra_start,
                        extra_end,
                        extra_start,
                        extra_end,
                        extra_start,
                        extra_seed,
                        &cfg2,
                        budget,
                        warm_stop,
                        allow_extra,
                        warm_deadline,
                        parallel,
                    );
                    step_cursor = extra_end;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_extra);
                    warmup_extra_windows += 1;
                    if budget.is_aborted() {
                        return aborted_output(diag);
                    }
                    let extra_divs: u64 = ws_extra.iter().map(|w| w.stats.divergences).sum();
                    let extra_elig: u64 =
                        ws_extra.iter().map(|w| w.stats.eligible_transitions).sum();
                    stage2_post_divs = stage2_post_divs.saturating_add(extra_divs);
                    if divergences_escalate_exact(extra_divs, extra_elig) {
                        stage2_rough = true;
                    }
                    trace::event(cfg.trace.as_ref(), "stage2_extra", || {
                        serde_json::json!({
                            "extra_window": warmup_extra_windows,
                            "prev_rhat": dm.max_rhat,
                            "prev_scale_ratio": dm.scale_ratio,
                            "transitions": ws_extra.iter().map(|w| w.stats.completed).collect::<Vec<_>>(),
                            "divergences": extra_divs,
                            "evals": ws_extra.iter().map(|w| w.evals).sum::<u64>(),
                        })
                    });

                    // Pool Stage-2 and extra-window draws so refitting never loses sample count.
                    let (ex_pos, ex_grad) = collect_pooled_histories(&states, hist_cap);
                    merge_pooled_histories(
                        &mut guard_pooled_pos,
                        &mut guard_pooled_grad,
                        ex_pos,
                        ex_grad,
                        hist_cap,
                    );

                    let ex_old_ld = metric.log_det_inv_mass();
                    let ex_old_dense = metric.has_dense();
                    let ex_old_plate = metric.has_plate();
                    let ex_old_rank = metric.rank();
                    let pooled_diag = if guard_pooled_pos.len() >= 8 {
                        fit_fisher_diagonal_from_history(
                            &guard_pooled_pos,
                            &guard_pooled_grad,
                            metric.inv_mass_diag(),
                        )
                    } else {
                        pooled_fisher_diag_with_incumbent(&states, d, Some(metric.inv_mass_diag()))
                    };
                    let (mut next_metric, next_alpha) = fit_metric_from_pooled_histories(
                        &guard_pooled_pos,
                        &guard_pooled_grad,
                        &pooled_diag,
                        cfg.allow_dense_metric,
                        cfg.max_dense_dim,
                        corr_override,
                        max_rank_override,
                        plate_blocks,
                        &cfg.fisher_damping,
                    );
                    if symmetry_connected
                        && cond_gaussian.is_none()
                        && funnels.is_empty()
                        && let Some(sym) = symmetry
                    {
                        next_metric = symmetrize_metric(
                            next_metric,
                            sym,
                            cfg.allow_dense_metric,
                            plate_blocks,
                        );
                    }

                    // Never downgrade an incumbent dense/plate metric or replace a metric
                    // fitted on strictly more draws (e.g. under a short capped extra window).
                    let would_downgrade = (ex_old_dense && !next_metric.has_dense())
                        || (ex_old_plate && !next_metric.has_plate() && !next_metric.has_dense())
                        || guard_pooled_pos.len() < best_metric_samples;
                    if would_downgrade {
                        dis_metrics = measure_warmup_disagreement(&states, s2_dis_sym, 1.0);
                        for st in &mut states {
                            st.reset_adapter_after_reparam();
                            st.clear_late_divergences();
                        }
                    } else {
                        let ex_scale =
                            metric_scale_ratio(ex_old_ld, next_metric.log_det_inv_mass(), d);
                        let ex_shift = ex_scale.max(ex_scale.recip());
                        dis_metrics = measure_warmup_disagreement(&states, s2_dis_sym, ex_shift);
                        let ex_struct_changed = ex_old_dense != next_metric.has_dense()
                            || ex_old_plate != next_metric.has_plate()
                            || (ex_old_rank == 0) != (next_metric.rank() == 0)
                            || !(0.35..=3.0).contains(&ex_scale);
                        metric = next_metric;
                        best_metric_samples = guard_pooled_pos.len();
                        if let Some(alpha) = next_alpha {
                            fisher_damping_active = true;
                            fisher_shrinkage_alpha = alpha;
                        } else {
                            fisher_damping_active = false;
                            fisher_shrinkage_alpha = 0.0;
                        }
                        for st in &mut states {
                            st.reset_adapter_after_reparam();
                            st.clear_late_divergences();
                        }
                        refresh_steps_across_chains(
                            &*target,
                            cond_gaussian.as_ref(),
                            &funnels,
                            &mut states,
                            &metric,
                            ex_scale,
                            ex_struct_changed,
                            warm_seed,
                            40 + warmup_extra_windows as u64,
                            &base_cfg,
                            budget,
                            warm_stop,
                            warm_deadline,
                            parallel,
                        );
                    }
                }
            }
            // Pure-MCMC collapsed-neck warmup continuation (zero teleports, strictly warmup-only
            // before metric freeze): when a strictly unimodal scout has both strong chain
            // disagreement (`rhat > 1.20`) AND a collapsed-step chain (`min_eps < 0.25 * med_eps`),
            // run up to 3 bounded WALNUTS adaptation windows (128 steps each) so a chain slowly
            // climbing out of a high-curvature neck (e.g. Heywood `sigma -> 0` in hierarchical
            // SEM) can escape naturally while dual averaging grows its step size, then refit the
            // metric cleanly before permanent freeze. Never teleports chains or alters genuine modes.
            if is_strictly_unimodal_scout(basins, pruned_basins)
                && c >= 2
                && !warm_deadline.is_some_and(|dl| dl.passed())
                && !budget.is_aborted()
            {
                const MAX_NECK_WINDOWS: usize = 3;
                const NECK_WINDOW_STEPS: usize = 128;
                let mut neck_wins = 0_usize;
                let mut cfg_neck = cfg2.clone();
                cfg_neck.enable_walnuts_microstep = true;
                cfg_neck.walnuts_always_in_production = true;
                cfg_neck.walnuts_max_halvings = if d > 200 { 2 } else { 3 };
                cfg_neck.walnuts_delta_h = if d > 200 { 1.60 } else { 1.25 };
                while neck_wins < MAX_NECK_WINDOWS
                    && !warm_deadline.is_some_and(|dl| dl.passed())
                    && !budget.is_aborted()
                    && (uncapped || warm_stop.saturating_sub(budget.used()) >= (c as u64) * 64)
                    && dis_metrics.is_some_and(|dm| dm.max_rhat > 1.20)
                    && stage2_collapsed_step
                {
                    let n_start = step_cursor;
                    let n_end = n_start + NECK_WINDOW_STEPS;
                    let allow_neck = if uncapped {
                        u64::MAX
                    } else {
                        warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
                    };
                    let neck_seed = mix(warm_seed, 250, neck_wins as u64);
                    let ws_neck = run_window_across_chains(
                        &*target,
                        cond_gaussian.as_ref(),
                        &funnels,
                        &mut states,
                        &metric,
                        n_start,
                        n_end,
                        n_start,
                        n_end,
                        n_start,
                        neck_seed,
                        &cfg_neck,
                        budget,
                        warm_stop,
                        allow_neck,
                        warm_deadline,
                        parallel,
                    );
                    step_cursor = n_end;
                    total_warmup_chain_transitions += window_completed_transitions(&ws_neck);
                    neck_wins += 1;
                    warmup_extra_windows += 1;
                    if budget.is_aborted() {
                        return aborted_output(diag);
                    }
                    stage2_collapsed_step = has_collapsed_step(&states);
                    let neck_old_ld = metric.log_det_inv_mass();
                    let neck_old_dense = metric.has_dense();
                    let neck_old_plate = metric.has_plate();
                    let neck_old_rank = metric.rank();
                    let (mut next_metric, next_alpha) = fit_cascade_metric_with_damping(
                        &states,
                        &metric,
                        cfg.allow_dense_metric,
                        cfg.max_dense_dim,
                        false,
                        corr_override,
                        max_rank_override,
                        plate_blocks,
                        &cfg.fisher_damping,
                    );
                    if symmetry_connected
                        && cond_gaussian.is_none()
                        && funnels.is_empty()
                        && let Some(sym) = symmetry
                    {
                        next_metric = symmetrize_metric(
                            next_metric,
                            sym,
                            cfg.allow_dense_metric,
                            plate_blocks,
                        );
                    }
                    let neck_scale =
                        metric_scale_ratio(neck_old_ld, next_metric.log_det_inv_mass(), d);
                    let neck_shift = neck_scale.max(neck_scale.recip());
                    dis_metrics = measure_warmup_disagreement(&states, s2_dis_sym, neck_shift);
                    let neck_struct_changed = neck_old_dense != next_metric.has_dense()
                        || neck_old_plate != next_metric.has_plate()
                        || (neck_old_rank == 0) != (next_metric.rank() == 0)
                        || !(0.35..=3.0).contains(&neck_scale);
                    metric = next_metric;
                    if let Some(alpha) = next_alpha {
                        fisher_damping_active = true;
                        fisher_shrinkage_alpha = alpha;
                    } else {
                        fisher_damping_active = false;
                        fisher_shrinkage_alpha = 0.0;
                    }
                    for st in &mut states {
                        st.reset_adapter_after_reparam();
                        st.clear_late_divergences();
                    }
                    refresh_steps_across_chains(
                        &*target,
                        cond_gaussian.as_ref(),
                        &funnels,
                        &mut states,
                        &metric,
                        neck_scale,
                        neck_struct_changed,
                        warm_seed,
                        60 + neck_wins as u64,
                        &base_cfg,
                        budget,
                        warm_stop,
                        warm_deadline,
                        parallel,
                    );
                }
            }
            if let Some(dm) = dis_metrics {
                warmup_freeze_rhat = Some(dm.max_rhat);
                warmup_freeze_scale_ratio = Some(dm.scale_ratio);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Metric Freeze Point (compile-time immutable binding: `frozen_metric` MUST
    // NEVER mutate during Stage 3 step-size tuning or Production sampling, matching
    // `Cascade.Metrics.FisherDamping.frozen_metric_sampling_invariant`).
    // ------------------------------------------------------------------------
    let frozen_metric = metric;
    trace::event(cfg.trace.as_ref(), "warmup_disagreement_guard", || {
        let fdiag = frozen_metric.inv_mass_diag();
        serde_json::json!({
            "enabled": cfg.warmup_disagreement_guard.enabled,
            "extra_windows": warmup_extra_windows,
            "max_extra_windows": cfg.warmup_disagreement_guard.max_extra_windows,
            "freeze_rhat": warmup_freeze_rhat,
            "freeze_rhat_finite": warmup_freeze_rhat.map(f64::is_finite),
            "freeze_scale_ratio": warmup_freeze_scale_ratio,
            "freeze_scale_ratio_finite": warmup_freeze_scale_ratio.map(f64::is_finite),
            "fisher_damping_active": fisher_damping_active,
            "fisher_shrinkage_alpha": fisher_shrinkage_alpha,
            "frozen_metric_log_det": frozen_metric.log_det_inv_mass(),
            "frozen_metric_diag_min": fdiag.iter().copied().fold(f64::INFINITY, f64::min),
            "frozen_metric_diag_max": fdiag.iter().copied().fold(0.0, f64::max),
        })
    });

    // ------------------------------------------------------------------------
    // Stage 3 (`s2..s3`, metric 100% FROZEN, max_tree_depth = 10):
    //   - Skipped when `v06_early_warmup_exit` triggered cleanly at checkpoint.
    //   - Pure step-size dual-averaging convergence under the frozen metric.
    //   - Runs WALNUTS micro-stepping matching the production decision (`stage2_rough`
    //     or `high_d_stiff_funnel`), so `eps` tunes to the actual production kernel.
    //   - Measures per-chain cost, exact post-midpoint divergences, and energy tail
    //     to freeze the bounded WALNUTS policy or disable it via `v06_walnuts_smooth_disable`.
    // ------------------------------------------------------------------------
    let base_dh: f64 = if d <= 64 {
        0.35
    } else if d <= 200 {
        0.35 + 0.90 * ((d - 64) as f64 / 136.0)
    } else {
        1.60
    };
    let mut stage3_rough = false;
    let mut uneven_depth = false;
    let mut late_divs = 0_u64;
    let mut max_energy_tail_ok = u32::from(stage2_probe_clean);
    let mut s3_rhat_clean = stage2_probe_clean;
    let mut s3_ess_ok = stage2_probe_clean;
    let mut s3_lp_stats: Option<(f64, f64, usize)> = None;
    let mut auto_mn2_tried = false;
    let single_origin_basin = basins.len() == 1
        && basins[0].converged
        && crate::cascade::engine::mode_fixed_at_origin(&basins[0]);
    let multi_copy_symmetry_connected = symmetry_connected && !single_origin_basin;

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    if !early_exit_taken {
        let stage3_len = s3.saturating_sub(s2).max(20);
        let stage3_end = step_cursor + stage3_len;
        let mut cfg3 = base_cfg.clone();
        cfg3.max_tree_depth = if s2_saturated_high_d && s2_mix_clean {
            7
        } else {
            10
        };
        let stage3_use_walnuts = base_cfg.enable_walnuts_microstep || stage2_rough;
        cfg3.enable_walnuts_microstep = stage3_use_walnuts;
        cfg3.walnuts_always_in_production = stage3_use_walnuts;
        if stage3_use_walnuts && !high_d_stiff_funnel {
            cfg3.walnuts_delta_h = base_dh;
            cfg3.walnuts_max_halvings = if d <= 100 {
                5
            } else if d <= 200 {
                3
            } else {
                2
            };
        }
        // WALNUTS micro-stepping runs 1-stage Leapfrog steps; if caller requested `use_omelyan_mn2`
        // and Stage 3 activates WALNUTS, revert cleanly to Leapfrog with a 0.5x step-size rescale.
        if cfg3.enable_walnuts_microstep
            && cfg3.walnuts_max_halvings > 0
            && cfg3.integrator == SymplecticIntegrator::OmelyanMn2
        {
            cfg3.integrator = SymplecticIntegrator::Leapfrog;
            base_cfg.integrator = SymplecticIntegrator::Leapfrog;
            for st in &mut states {
                if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                    st.shift_step_size_scale(0.5);
                    st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                }
            }
        }
        // Warmup-only kernel selection (`pudding@8c71b251` `V010OmelyanSymplectic`):
        // on verified-smooth, dense-whitened `d >= 64` targets with zero Stage-1/2 roughness or
        // divergences, promote Stage 3 to 2-stage `OmelyanMn2` (`lambda_c = 0.1931833275037836`)
        // and rescale each chain's step size by `1.25x` via `shift_step_size_scale(1.25)` while
        // preserving dual-averaging momentum so Stage 3 adapts smoothly to `OmelyanMn2`'s larger
        // stability step without overshooting (reverting via `shift_step_size_scale(0.5)` to
        // `Leapfrog` + WALNUTS if Stage 3 fails the production gate).
        if d >= 64
            && frozen_metric.has_dense()
            && !cfg.use_omelyan_mn2
            && !stage3_use_walnuts
            && !high_d_stiff_funnel
            && !stage2_rough
            && stage1_late_divs == 0
            && stage2_post_divs == 0
            && funnels.is_empty()
            && cond_gaussian.is_none()
            && !multi_copy_symmetry_connected
            && stage2_energy_ok
        {
            cfg3.integrator = SymplecticIntegrator::OmelyanMn2;
            for st in &mut states {
                st.shift_step_size_scale(1.25);
                st.set_effective_integrator(SymplecticIntegrator::OmelyanMn2);
            }
            auto_mn2_tried = true;
        }
        let allow3 = if uncapped {
            u64::MAX
        } else {
            warm_stop.saturating_sub(budget.used()) / (c as u64).max(1)
        };
        let s3_ws = run_window_across_chains(
            &*target,
            cond_gaussian.as_ref(),
            &funnels,
            &mut states,
            &frozen_metric,
            step_cursor,
            stage3_end,
            step_cursor,
            step_cursor,
            step_cursor,
            warm_seed,
            &cfg3,
            budget,
            warm_stop,
            allow3,
            warm_deadline,
            parallel,
        );
        step_cursor = stage3_end;

        if budget.is_aborted() {
            return aborted_output(diag);
        }

        let cost3 = window_cost_pairs(&s3_ws);
        trace::stage(
            cfg.trace.as_ref(),
            "stage3",
            &states,
            &frozen_metric,
            &cost3,
        );

        let mut fastest_cost = f64::INFINITY;
        let mut slowest_cost = 0.0_f64;
        for w in &s3_ws {
            if w.stats.completed > 0 {
                let cost = w.evals as f64 / w.stats.completed as f64;
                fastest_cost = fastest_cost.min(cost);
                slowest_cost = slowest_cost.max(cost);
            }
        }
        let full_tree = ((1_usize << cfg3.max_tree_depth) - 1) as f64;
        uneven_depth = slowest_cost > 0.35 * full_tree && fastest_cost < 0.5 * slowest_cost;
        let s3_divs_exact: u64 = s3_ws.iter().map(|w| w.stats.divergences).sum();
        let s3_elig_exact: u64 = s3_ws.iter().map(|w| w.stats.eligible_transitions).sum();
        late_divs = states.iter().map(|s| s.late_warmup_divergences).sum();
        stage3_rough = divergences_escalate_exact(s3_divs_exact, s3_elig_exact);
        max_energy_tail_ok = u32::from(check_energy_tail_ok(&states, d));
        total_warmup_chain_transitions += window_completed_transitions(&s3_ws);
        if s2_saturated_high_d {
            s3_lp_stats = measure_window_lp_mixing(&states);
            if s2_mix_clean && let Some((rh, ess, n_lp)) = s3_lp_stats {
                s3_rhat_clean = rh <= 1.05;
                s3_ess_ok = rh <= 1.03 && ess >= 0.12 * (n_lp as f64);
            }
        }
    }

    let collapsed_s3 = clamp_post_stage3_step_sizes_upper(&mut states);
    if !collapsed_s3.is_empty() {
        for &(idx, eps_i, med_eps) in &collapsed_s3 {
            diag.notes.push(format!(
                "post-Stage-3 collapsed step size on chain {idx}: eps={eps_i:.3e} vs median={med_eps:.3e}"
            ));
        }
        // If any chain collapsed below `1e-4` in Stage 3 without triggering Barrier 1/2 rescue,
        // run a short warmup-only re-adaptation on just those collapsed chain(s) under
        // `frozen_metric` (at their own current positions, never forcing eps up to `0.35 * median`),
        // and explicitly warn/abstain if a chain still remains numerically frozen (`eps < 1e-6`).
        let tiny_indices: Vec<usize> = collapsed_s3
            .iter()
            .filter_map(|&(idx, eps_i, _)| (eps_i < 1e-4).then_some(idx))
            .collect();
        if !tiny_indices.is_empty()
            && !budget.is_aborted()
            && !warm_deadline.is_some_and(|dl| dl.passed())
        {
            let re_start = step_cursor;
            let re_end = re_start + 40;
            let re_cfg = base_cfg.clone();
            let allow_re = if uncapped {
                u64::MAX
            } else {
                warm_stop.saturating_sub(budget.used()) / (tiny_indices.len() as u64).max(1)
            };
            for &idx in &tiny_indices {
                let guard =
                    LocalBudgetGuard::new(&*target, budget, warm_stop, allow_re, warm_deadline);
                let mut eval =
                    CascadeTargetEval::with_guard(&guard, cond_gaussian.as_ref(), &funnels);
                let _ = adjust_step_size_after_metric_update_until(
                    &mut states[idx],
                    &mut eval,
                    &frozen_metric,
                    1.0,
                    true,
                    warm_seed,
                    31,
                    &re_cfg,
                    || guard.exhausted(),
                );
                if let Ok(stats) = run_pooled_warmup_window_stats_until(
                    &mut states[idx],
                    &mut eval,
                    &frozen_metric,
                    re_start,
                    re_end,
                    re_start,
                    re_start,
                    re_start,
                    warm_seed,
                    &re_cfg,
                    |_, _| {},
                    || guard.exhausted(),
                ) {
                    total_warmup_chain_transitions += stats.completed;
                }
            }
            let _ = clamp_post_stage3_step_sizes_upper(&mut states);
            for &idx in &tiny_indices {
                let post_eps = states[idx].final_step_size();
                if !post_eps.is_finite() || post_eps < 1e-6 {
                    diag.notes.push(format!(
                        "chain {idx} remained numerically frozen after Stage-3 step-size re-adaptation (eps={post_eps:.3e})"
                    ));
                }
            }
        }
    }

    // Bounded WALNUTS production policy (formally verified caps via `v06_effective_halving_cap`
    // and smooth disable via `v06_walnuts_smooth_disable`!).
    // - Verified smooth (`stage2_rough == 0`, `stage3_rough == 0`, `late_divs == 0`,
    //   `uneven_depth == 0`, `max_energy_tail_ok == 1`, and `!high_d_stiff_funnel`):
    //   disable WALNUTS micro-stepping completely (`cap = 0`) for zero-overhead NUTS!
    // - `d <= 64`: tight `delta_h = 0.35` + `cap = 5` on rough/funnel targets -> 0 divergences;
    //   `delta_h = 0.90` + `cap = 3` light safety net when `stage2_rough` only or tail check failed.
    // - `64 < d <= 100`: `delta_h = 0.65` + `cap = 5` when rough, `1.20` + `cap = 3` otherwise.
    // - `100 < d <= 200`: `delta_h = 1.25` when rough, `1.75` otherwise (`cap = 3`).
    // - `d > 200`: `delta_h = 1.60` + `cap = 2` so full `max_tree_depth = 10` trajectories stay
    //   fast while suppressing funnel divergences by 20x-50x.
    let smooth_disable = !high_d_stiff_funnel
        && !multi_copy_symmetry_connected
        && funnels.is_empty()
        && cond_gaussian.is_none()
        && v06_walnuts_smooth_disable(
            u32::from(stage2_rough),
            u32::from(stage3_rough),
            smooth_disable_divergence_count(stage2_post_divs, late_divs),
            u32::from(uneven_depth),
            max_energy_tail_ok,
        ) == 1;
    let production_rough = stage3_rough || uneven_depth || base_cfg.enable_walnuts_microstep;
    let need_strong_walnuts = production_rough || stage2_rough;
    let requested_cap: u32 = if smooth_disable {
        0
    } else if !need_strong_walnuts {
        3
    } else if d <= 100 {
        5
    } else if d <= 200 {
        3
    } else {
        2
    };
    let effective_divs = if need_strong_walnuts && !smooth_disable {
        late_divs.max(1)
    } else {
        late_divs
    };
    let halving_cap = if smooth_disable {
        0
    } else {
        v06_effective_halving_cap(
            requested_cap,
            effective_divs.min(u32::MAX as u64) as u32,
            u32::from(uneven_depth),
        ) as usize
    };
    let prod_max_tree_depth = v06_production_max_tree_depth(
        u32::try_from(d).unwrap_or(u32::MAX),
        u32::from(s2_saturated_high_d),
        u32::from(s2_mix_clean),
        u32::from(s3_rhat_clean),
        u32::from(s3_ess_ok),
        u32::from(stage3_rough),
        u32::from(uneven_depth),
    ) as usize;
    let mut prod_cfg = base_cfg.clone();
    prod_cfg.max_tree_depth = prod_max_tree_depth;
    prod_cfg.enable_walnuts_microstep = halving_cap > 0;
    prod_cfg.walnuts_always_in_production = halving_cap > 0;
    prod_cfg.walnuts_randomized = true;
    prod_cfg.walnuts_max_halvings = halving_cap as u8;
    prod_cfg.walnuts_delta_h = if !production_rough {
        (base_dh + 0.55).min(1.75)
    } else {
        base_dh
    };
    if auto_mn2_tried {
        // Wire the shared Lean<->Rust production gate (`check_omelyan_mn2_production_gate`,
        // `V010OmelyanSymplectic.lean`): `validate_nuts_config` checks config-level invariants,
        // while here `adaptive_walnuts` supplies the empirical warmup-only `smooth_disable`
        // verdict so any Stage-3 roughness/divergence reverts cleanly to `Leapfrog` + WALNUTS.
        let mn2_production_admitted = check_omelyan_mn2_production_gate(
            true,
            true,
            prod_cfg.max_delta_h.is_finite() && prod_cfg.max_delta_h > 0.0,
            prod_max_tree_depth,
            true,
            smooth_disable && halving_cap == 0,
        );
        prod_cfg.integrator = if mn2_production_admitted {
            SymplecticIntegrator::OmelyanMn2
        } else {
            SymplecticIntegrator::Leapfrog
        };
    } else if prod_cfg.enable_walnuts_microstep && prod_cfg.walnuts_max_halvings > 0 {
        // Explicit `cfg.use_omelyan_mn2 = true` / `NUMENOMICS_CASCADE_FLAG_MN2`: WALNUTS
        // micro-stepping runs 1-stage Leapfrog, so revert `prod_cfg.integrator` cleanly to
        // `Leapfrog` so both production stepping and `mn2` telemetry stay accurate.
        prod_cfg.integrator = SymplecticIntegrator::Leapfrog;
    }
    if prod_cfg.integrator == SymplecticIntegrator::Leapfrog {
        let mut any_rescaled = false;
        for st in &mut states {
            if st.effective_integrator() == SymplecticIntegrator::OmelyanMn2 {
                st.shift_step_size_scale(0.5);
                st.set_effective_integrator(SymplecticIntegrator::Leapfrog);
                any_rescaled = true;
            }
        }
        if any_rescaled {
            let _ = clamp_post_stage3_step_sizes_upper(&mut states);
        }
    }

    let warmup_end = clock.elapsed();
    let warmup_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    let warmup_core_evals = budget.used();
    diag.warmup_evals = warmup_evals;
    diag.warmup_draws_per_chain = total_warmup_chain_transitions.checked_div(c).unwrap_or(0);
    diag.warmup_seconds = warmup_end;
    diag.kernel_warmup_evals = warmup_core_evals.saturating_sub(kernel_warm_evals_start);
    diag.kernel_warmup_seconds = (warmup_end - kernel_warm_start).max(0.0);
    diag.metric_dense = frozen_metric.has_dense();
    diag.metric_rank = frozen_metric.rank();
    diag.metric_num_blocks = frozen_metric.num_blocks();
    diag.fisher_damping_active = fisher_damping_active;
    diag.fisher_shrinkage_alpha = fisher_shrinkage_alpha;
    diag.warmup_extra_windows = warmup_extra_windows;
    diag.warmup_freeze_rhat = warmup_freeze_rhat;
    diag.warmup_freeze_scale_ratio = warmup_freeze_scale_ratio;
    diag.walnuts_active = prod_cfg.enable_walnuts_microstep;
    diag.walnuts_max_halvings = usize::from(prod_cfg.walnuts_max_halvings);
    diag.n_warmup_rescues = n_rescues;
    diag.step_size = states
        .iter()
        .map(PooledChainState::final_step_size)
        .sum::<f64>()
        / (c as f64);

    diag.child_funnels = cond_gaussian
        .as_ref()
        .map_or(0, ConditionalTransport::n_children);
    diag.cond_gaussian_active = matches!(cond_gaussian, Some(ConditionalTransport::OneDriver(_)));
    diag.quadratic_shear_active =
        matches!(cond_gaussian, Some(ConditionalTransport::QuadraticShear(_)));
    diag.subspace_funnel_active = !funnels.is_empty();
    if let Some(note) = cg_note {
        diag.notes.push(note);
    }
    if !funnels.is_empty() {
        let ranks: Vec<usize> = funnels.iter().map(SubspaceFunnel::n_children).collect();
        diag.funnel_children = ranks.iter().sum();
        diag.notes.push(format!(
            "Black-box SubspaceFunnel active: child ranks {ranks:?}"
        ));
    }

    if budget.is_aborted() {
        return aborted_output(diag);
    }

    // ------------------------------------------------------------------------
    // Freeze Warmup Transport (`Adapting -> Frozen`) Before Production Sampling
    // ------------------------------------------------------------------------
    // Consumes `cond_gaussian` and `funnels` into a permanently immutable `FrozenTransport`,
    // making any post-warmup mutation impossible at compile time and keeping the transport
    // alive for frozen-coordinate `BridgeLogZ` estimation.
    let frozen_transport = AdaptingTransport::from_parts(d, cond_gaussian, funnels).freeze();

    // ------------------------------------------------------------------------
    // Frozen Production Sampling (strictly pi-invariant, zero adaptation!)
    // ------------------------------------------------------------------------
    trace::event(cfg.trace.as_ref(), "production_frozen_metric", || {
        let fdiag = frozen_metric.inv_mass_diag();
        serde_json::json!({
            "dense": frozen_metric.has_dense(),
            "rank": frozen_metric.rank(),
            "blocks": frozen_metric.num_blocks(),
            "log_det": frozen_metric.log_det_inv_mass(),
            "diag_min": fdiag.iter().copied().fold(f64::INFINITY, f64::min),
            "diag_max": fdiag.iter().copied().fold(0.0, f64::max),
        })
    });
    let thin = 1_usize;
    diag.thin = thin;

    let per_chain_prod_allowance = if uncapped {
        u64::MAX
    } else {
        (budget.remaining() / (c as u64)).max(1)
    };
    let prod_seed = mix(cfg.seed, 300, 0);

    let prod_outputs: Vec<Result<numenomics_algo::nuts::NutsChainOutput, String>> = {
        let t_ref = &*target;
        let cg_ref = frozen_transport.cond_gaussian();
        let funnels_ref = frozen_transport.funnels();
        let mut results: Vec<Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>> =
            (0..c).map(|_| None).collect();
        let mut items: Vec<(
            &mut PooledChainState,
            &mut Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>,
        )> = states.iter_mut().zip(results.iter_mut()).collect();

        let run_chain = |_k: usize,
                         pair: &mut (
            &mut PooledChainState,
            &mut Option<Result<numenomics_algo::nuts::NutsChainOutput, String>>,
        )| {
            let guard =
                LocalBudgetGuard::new(t_ref, budget, u64::MAX, per_chain_prod_allowance, deadline);
            let mut eval = CascadeTargetEval::with_guard(&guard, cg_ref, funnels_ref);
            let res = run_pooled_production_until(
                pair.0,
                &mut eval,
                &frozen_metric,
                n,
                thin,
                prod_seed,
                &prod_cfg,
                |_, _, _, _, _, _| Ok(()),
                |_, _| {},
                || guard.exhausted(),
            )
            .map_err(|e| e.to_string());
            *pair.1 = Some(res);
        };

        if parallel {
            par_for_each_mut(&mut items, run_chain);
        } else {
            for (k, pair) in items.iter_mut().enumerate() {
                run_chain(k, pair);
            }
        }
        results
            .into_iter()
            .map(|opt| opt.unwrap_or_else(|| Err("missing chain output".to_owned())))
            .collect()
    };

    let capture_z_chains =
        !frozen_transport.is_identity() && cfg.output_contract == OutputContract::IntegralEstimate;
    let mut chains: Vec<Vec<Vec<f64>>> = Vec::with_capacity(c);
    let mut z_chains: Vec<Vec<Vec<f64>>> = if capture_z_chains {
        Vec::with_capacity(c)
    } else {
        Vec::new()
    };
    let mut min_len = usize::MAX;
    let mut total_divs = 0_u64;
    let mut total_max_treedepth = 0_u64;
    let mut total_rev_rejects = 0_u64;

    for res in prod_outputs {
        let Ok(ch) = res else {
            diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
            diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
            diag.total_seconds = clock.elapsed();
            diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
            return AdaptiveWalnutsOutput {
                chains: Vec::new(),
                diagnostics: diag,
                abstain_reason: Some("Adaptive-WALNUTS production chain error".to_owned()),
                symmetry_refuted: false,
                frozen_transport: None,
                frozen_z_chains: None,
            };
        };
        total_divs += ch.n_divergent;
        total_max_treedepth = total_max_treedepth.saturating_add(ch.n_max_treedepth);
        total_rev_rejects += ch.n_walnuts_reversibility_rejects;
        let got = ch.draws.len() / d;
        min_len = min_len.min(got);
        let mut chain_draws = Vec::with_capacity(got);
        let mut chain_z_draws = if capture_z_chains {
            Vec::with_capacity(got)
        } else {
            Vec::new()
        };
        let funnels_ref = frozen_transport.funnels();
        let mut points = vec![vec![0.0_f64; d]; funnels_ref.len()];
        let mut cg_out = vec![0.0_f64; d];
        for w in ch.draws.chunks_exact(d) {
            if capture_z_chains {
                chain_z_draws.push(w.to_vec());
            }
            let y = if funnels_ref.is_empty() {
                w
            } else {
                let _ = unflatten_funnels(funnels_ref, w, &mut points);
                points[0].as_slice()
            };
            if let Some(cg) = frozen_transport.cond_gaussian() {
                let _ = cg.forward_into(y, &mut cg_out);
                chain_draws.push(cg_out.clone());
            } else {
                chain_draws.push(y.to_vec());
            }
        }
        chains.push(chain_draws);
        if capture_z_chains {
            z_chains.push(chain_z_draws);
        }
    }

    if min_len < 2 || min_len == usize::MAX {
        diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
        diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
        diag.total_seconds = clock.elapsed();
        diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
        return AdaptiveWalnutsOutput {
            chains: Vec::new(),
            diagnostics: diag,
            abstain_reason: Some("fewer than 2 completed draws per chain".to_owned()),
            symmetry_refuted: false,
            frozen_transport: None,
            frozen_z_chains: None,
        };
    }
    for ch in &mut chains {
        ch.truncate(min_len);
    }
    for ch in &mut z_chains {
        ch.truncate(min_len);
    }

    diag.n_chains = c;
    diag.draws_per_chain = min_len;
    diag.requested_draws_per_chain = n;
    diag.n_divergent = total_divs;
    diag.n_max_treedepth = total_max_treedepth;
    diag.n_walnuts_reversibility_rejects = total_rev_rejects;
    diag.total_evals = inner_counter.map_or_else(|| budget.used(), EvalCounter::total);
    diag.sampling_evals = diag.total_evals.saturating_sub(diag.warmup_evals);
    diag.total_seconds = clock.elapsed();
    diag.sampling_seconds = (diag.total_seconds - diag.warmup_seconds).max(0.0);
    if let Some(m) = s2_mix_stats {
        let (s3_rh, s3_es, _) = s3_lp_stats.unwrap_or((f64::NAN, f64::NAN, 0));
        diag.notes.push(format!(
            "High-D depth={}: s2(lp={:.3}/{:.0},med={:.3}/{:.0}) s3(lp={:.3}/{:.0})",
            prod_cfg.max_tree_depth, m.lp_rhat, m.lp_ess, m.med_rhat, m.med_ess, s3_rh, s3_es
        ));
    }
    diag.notes.push(format!(
        "Adaptive-WALNUTS: dense={} plate={} blocks={} rank={} funnel={} sub={} cg={} qshear={} exp={} halvings={} max_depth={} rescues={} early_exit={} smooth_disable={} mn2={} sym_connected={} fisher_damping={} extra_win={}",
        diag.metric_dense,
        frozen_metric.has_plate(),
        diag.metric_num_blocks,
        diag.metric_rank,
        diag.funnel_children,
        diag.subspace_funnel_active,
        diag.cond_gaussian_active,
        diag.quadratic_shear_active,
        diag.n_basin_explorers,
        diag.walnuts_max_halvings,
        prod_cfg.max_tree_depth,
        diag.n_warmup_rescues,
        early_exit_taken,
        smooth_disable,
        matches!(prod_cfg.integrator, SymplecticIntegrator::OmelyanMn2),
        symmetry_connected,
        diag.fisher_damping_active,
        diag.warmup_extra_windows,
    ));

    let (frozen_transport_out, frozen_z_chains_out) = if frozen_transport.is_identity() {
        (None, None)
    } else {
        let tagged = if capture_z_chains {
            frozen_transport.tag_z_chains(z_chains)
        } else {
            None
        };
        (Some(frozen_transport), tagged)
    };

    AdaptiveWalnutsOutput {
        chains,
        diagnostics: diag,
        abstain_reason: None,
        symmetry_refuted: false,
        frozen_transport: frozen_transport_out,
        frozen_z_chains: frozen_z_chains_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::engine::subspace_funnel::FunnelBlock;

    #[test]
    fn one_scouted_basin_is_trusted_only_if_it_has_a_mode() {
        let basin = |converged| DiscoveredBasin {
            mode: vec![0.0],
            diag_scale: vec![1.0],
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 1,
            converged,
            local_chol: None,
        };
        let n = |kept: &[bool], pruned: &[bool], reaches: bool| {
            let make = |flags: &[bool]| flags.iter().map(|c| basin(*c)).collect::<Vec<_>>();
            basins_to_weigh(&make(kept), &make(pruned), |_| reaches).len()
        };
        assert_eq!(n(&[true], &[], false), 0);
        assert_eq!(n(&[true], &[false, false], false), 0, "stalls in the tail");
        assert_eq!(n(&[false], &[false, false], false), 1, "no mode in reach");
        assert_eq!(
            n(&[false], &[false, false], true),
            0,
            "ran out of evaluations"
        );
        assert_eq!(n(&[true], &[true], true), 2);
        assert_eq!(n(&[true, false], &[false], true), 2);
        assert_eq!(n(&[], &[], true), 0);
    }

    #[test]
    fn a_stalled_ascent_reaches_a_mode_but_a_funnel_has_none() {
        let at = |mode: Vec<f64>, diag_scale: Vec<f64>| DiscoveredBasin {
            mode,
            diag_scale,
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 1,
            converged: false,
            local_chol: None,
        };
        let steep = crate::target::FnTarget::new(
            2,
            |x: &[f64]| -0.5 * ((x[0] / 1e-3).powi(2) + x[1].powi(2)),
            |x: &[f64], g: &mut [f64]| {
                g[0] = -x[0] / 1e-6;
                g[1] = -x[1];
                -0.5 * ((x[0] / 1e-3).powi(2) + x[1].powi(2))
            },
        );
        assert!(reaches_a_mode(
            &steep,
            &at(vec![2e-3, 1.5], vec![1e-3, 1.0])
        ));

        // `v ~ N(0, 3^2)`, `x_i ~ N(0, e^v)`, whose density has no bound in many dimensions.
        let funnel = |x: &[f64], g: &mut [f64]| {
            let (v, xs) = (x[0], &x[1..]);
            let ss: f64 = xs.iter().map(|x| x * x).sum();
            let (p, n) = ((-v).exp(), xs.len() as f64);
            g[0] = -v / 9.0 - 0.5 * n + 0.5 * p * ss;
            for (g, x) in g[1..].iter_mut().zip(xs) {
                *g = -p * x;
            }
            -v * v / 18.0 - 0.5 * n * v - 0.5 * p * ss
        };
        let funnel =
            crate::target::FnTarget::new(10, move |x: &[f64]| funnel(x, &mut [0.0; 10]), funnel);
        let mut mode = vec![0.5; 10];
        mode[0] = 0.0;
        assert!(!reaches_a_mode(&funnel, &at(mode, vec![1.0; 10])));
    }

    struct IsoGauss2;
    impl Target for IsoGauss2 {
        fn dim(&self) -> usize {
            2
        }
        fn log_density(&self, x: &[f64]) -> f64 {
            -0.5 * (x[0] * x[0] + x[1] * x[1])
        }
        fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
            grad[0] = -x[0];
            grad[1] = -x[1];
            self.log_density(x)
        }
    }

    #[test]
    fn mapping_chains_into_a_funnel_is_all_or_nothing() {
        let target = IsoGauss2;
        let orig_thetas = [vec![1.0, -2.0], vec![-0.5, 3.0], vec![2.5, 0.25]];
        let cfg = NutsConfig::default();
        let init_budget = EvalBudget::new(u64::MAX);
        let mut states: Vec<PooledChainState> = orig_thetas
            .iter()
            .enumerate()
            .map(|(k, q)| {
                let guard = BudgetedTarget::new(&target, &init_budget, u64::MAX, u64::MAX, None);
                let mut eval = CascadeTargetEval::new(&guard, None, &[]);
                numenomics_algo::nuts::init_pooled_chain(
                    &mut eval,
                    2,
                    k as u32,
                    42 + k as u64,
                    &cfg,
                    &[q.as_slice()],
                )
                .expect("init ok")
            })
            .collect();
        let before: Vec<(Vec<f64>, f64, Vec<f64>)> = states
            .iter()
            .map(|s| (s.theta.clone(), s.lp, s.grad.clone()))
            .collect();

        // Budget allows only 1 of 3 chains to remap; transaction MUST roll back completely.
        let budget = EvalBudget::new(1);
        let ok = map_chains_into_funnels(
            &target,
            None,
            &two_funnels(),
            0,
            &mut states,
            &budget,
            1,
            None,
            false,
        );
        assert!(!ok);
        for (st, (orig_t, orig_lp, orig_g)) in states.iter().zip(before.iter()) {
            assert_eq!(&st.theta, orig_t);
            assert_eq!(st.lp, *orig_lp);
            assert_eq!(&st.grad, orig_g);
        }
    }

    /// Refused evaluations look like divergences, but say nothing about the step size.
    #[test]
    fn a_refresh_without_evaluations_keeps_the_step_size() {
        let target = IsoGauss2;
        let cfg = NutsConfig::default();
        let mut eval = CascadeTargetEval::new(&target, None, &[]);
        let state =
            numenomics_algo::nuts::init_pooled_chain(&mut eval, 2, 0, 42, &cfg, &[&[0.5, -0.5]])
                .expect("init ok");
        let before = state.eps;
        let mut states = [state];
        for left in 0..2 {
            refresh_steps_across_chains(
                &target,
                None,
                &[],
                &mut states,
                &LowRankDiagMetric::diagonal(&[1.0, 1.0]),
                1.0,
                true,
                7,
                1,
                &cfg,
                &EvalBudget::new(left),
                left,
                None,
                false,
            );
            assert!((states[0].eps / before - 1.0).abs() < 1e-12);
        }
    }

    fn two_funnels() -> [SubspaceFunnel; 2] {
        let block = FunnelBlock {
            driver: vec![0.6, 0.8],
            slope: 0.7,
            intercept: 0.2,
            children: vec![vec![-0.8, 0.6]],
        };
        [
            SubspaceFunnel::new(vec![0.5, -1.0], vec![2.0, 0.0, 0.3, 0.7], block.clone()),
            SubspaceFunnel::new(vec![-0.2, 0.1], vec![0.4, 0.0, -0.6, 1.5], block),
        ]
        .map(|f| f.expect("orthonormal"))
    }

    #[test]
    fn composed_funnels_give_the_density_and_gradient_of_the_composition() {
        let target = IsoGauss2;
        let funnels = two_funnels();
        let w = [0.3, -0.9];
        let (mut mid, mut z) = (vec![0.0; 2], vec![0.0; 2]);
        let log_det = funnels[1].forward_into(&w, &mut mid) + funnels[0].forward_into(&mid, &mut z);

        let mut eval = CascadeTargetEval::new(&target, None, &funnels);
        let mut grad = [0.0; 2];
        let value = |out| match out {
            Ok(EvalOutcome::Finite(v)) => v,
            other => panic!("{other:?}"),
        };
        let lp = value(eval.log_density_grad(&w, &mut grad));
        assert!((lp - (target.log_density(&z) + log_det)).abs() < 1e-12);
        for j in 0..2 {
            let h = 1e-6;
            let mut at = |sign: f64| {
                let mut w = w;
                w[j] += sign * h;
                value(eval.log_density(&w))
            };
            let numeric = (at(1.0) - at(-1.0)) / (2.0 * h);
            assert!((grad[j] - numeric).abs() < 1e-7, "{} vs {numeric}", grad[j]);
        }
    }

    #[test]
    fn one_stray_divergence_does_not_call_for_the_rough_policy() {
        let stats = [(60, 900); 4];
        assert!(!divergences_escalate(0, &stats));
        assert!(!divergences_escalate(1, &stats));
        assert!(!divergences_escalate(2, &stats));
        assert!(divergences_escalate(3, &stats));
        assert!(divergences_escalate(1, &[(25, 300); 4]));
        assert!(divergences_escalate(u64::MAX, &stats));
    }

    #[test]
    fn stage1_or_stage2_divergences_guard_early_exit_and_smooth_disable() {
        // A late Stage-1 divergence must block smooth early-warmup exit even if the short
        // Stage-2 probe window happens to see zero divergences.
        assert_eq!(
            v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(0, 0)),
            1
        );
        assert_eq!(
            v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(1, 0)),
            0
        );
        assert_eq!(
            v06_early_warmup_exit(1, 1, 1, 1, 1, early_exit_divergence_count(0, 1)),
            0
        );
        assert_eq!(early_exit_divergence_count(u64::MAX, 5), u32::MAX);

        // 1-2 post-midpoint Stage-2 divergences stay below the heavy escalation threshold (`3`),
        // yet must still prevent `smooth_disable` so the light `cap = 3` WALNUTS safety net stays
        // active even if Stage 3 happens to see zero divergences.
        assert_eq!(
            v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(0, 0), 0, 1),
            1
        );
        assert_eq!(
            v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(2, 0), 0, 1),
            0
        );
        assert_eq!(
            v06_walnuts_smooth_disable(0, 0, smooth_disable_divergence_count(0, 1), 0, 1),
            0
        );
        assert_eq!(smooth_disable_divergence_count(u64::MAX, 3), u32::MAX);

        // Unimodal basin-screened runs retain full 640-step Stage 1/2/3 lengths (160/240/160).
        let n_uni = uncapped_warmup_steps(false) as u32;
        assert_eq!(n_uni, 640);
        assert_eq!(v06_warmup_stage_end(n_uni, 0), 80);
        assert_eq!(
            v06_warmup_stage_end(n_uni, 1) - v06_warmup_stage_end(n_uni, 0),
            160
        );
        assert_eq!(
            v06_warmup_stage_end(n_uni, 2) - v06_warmup_stage_end(n_uni, 1),
            240
        );
        assert_eq!(
            v06_warmup_stage_end(n_uni, 3) - v06_warmup_stage_end(n_uni, 2),
            160
        );
        assert_eq!(uncapped_warmup_steps(true), 768);
    }

    #[test]
    fn metric_is_stable_detects_off_diagonal_sign_flip() {
        let pos = LowRankDiagMetric::from_dense_cholesky(
            &[1.0, 1.0],
            &[1.0, 0.0, 0.99, (1.0_f64 - 0.99 * 0.99).sqrt()],
        );
        let neg = LowRankDiagMetric::from_dense_cholesky(
            &[1.0, 1.0],
            &[1.0, 0.0, -0.99, (1.0_f64 - 0.99 * 0.99).sqrt()],
        );
        assert!(metric_is_stable(&pos, &pos));
        assert!(!metric_is_stable(&pos, &neg));
    }

    #[test]
    fn symmetrize_metric_preserves_plate_shared_gt_200d_and_exact_g_invariance() {
        // 1-hidden-layer tanh BNN: H = 8, d_in = 26 => m = 28, d = 8 * 28 + 1 = 225 > 200.
        let h = 8_usize;
        let d_in = 26_usize;
        let n_w1 = h * d_in;
        let d = n_w1 + 2 * h + 1;
        let mut rng = sampling::stream(77, PhaseDomain::Pilot, 0, StreamTag::Fit, 1);
        let data: Vec<(Vec<f64>, f64)> = (0..12)
            .map(|_| {
                let x: Vec<f64> = (0..d_in).map(|_| rng.normal_f64()).collect();
                (x, rng.normal_f64())
            })
            .collect();
        let eval_bnn = |u: &[f64], g: &mut [f64], break_unit0: bool| -> f64 {
            let mut lp = -0.5 * u.iter().map(|v| v * v).sum::<f64>();
            for (gi, &ui) in g.iter_mut().zip(u) {
                *gi = -ui;
            }
            if break_unit0 {
                // Asymmetric bias shift on unit 0 only.
                lp += 0.9 * u[n_w1];
                g[n_w1] += 0.9;
            }
            for (x, y) in &data {
                let mut pred = u[n_w1 + 2 * h];
                let mut acts = [0.0_f64; 8];
                for k in 0..h {
                    let mut pre = u[n_w1 + k];
                    let base = k * d_in;
                    for j in 0..d_in {
                        pre += x[j] * u[base + j];
                    }
                    let a = pre.tanh();
                    acts[k] = a;
                    pred += a * u[n_w1 + h + k];
                }
                let r = y - pred;
                lp -= 0.5 * r * r;
                g[n_w1 + 2 * h] += r;
                for k in 0..h {
                    let a = acts[k];
                    g[n_w1 + h + k] += r * a;
                    let back = r * u[n_w1 + h + k] * (1.0 - a * a);
                    g[n_w1 + k] += back;
                    let base = k * d_in;
                    for j in 0..d_in {
                        g[base + j] += back * x[j];
                    }
                }
            }
            lp
        };

        let sym = CoordinateSymmetry::find(d, &[], |u, g| eval_bnn(u, g, false), &mut rng)
            .expect("S_8 ⋉ (Z/2)^8 symmetry");
        let blocks = crate::cascade::engine::select_symmetry_plate_blocks(&sym, d)
            .expect("plate blocks from S_8 ⋉ (Z/2)^8");
        assert_eq!(blocks.len(), h);
        assert!(blocks.iter().all(|b| b.len() == d_in + 2));

        // Build a non-invariant PlateShared metric (different diagonal scales across units
        // plus strong off-diagonal correlation inside the shared block).
        let m = d_in + 2;
        let mut corr = vec![0.0_f64; m * m];
        for i in 0..m {
            for j in 0..m {
                corr[i * m + j] = 0.7_f64.powi((i as i32 - j as i32).abs());
            }
        }
        numenomics_ir::linalg::cholesky_f64(&mut corr, m).expect("spd corr");
        let diag: Vec<f64> = (0..d).map(|i| 0.5 + 0.1 * ((i % 13) as f64)).collect();
        let plate_metric =
            LowRankDiagMetric::from_plate_shared_blocks(&diag, blocks.clone(), &corr);
        assert!(plate_metric.has_plate());

        // `symmetrize_metric` MUST preserve `PlateShared` even though `d = 225 > MAX_DENSE_SPD_DIM`.
        let sym_metric = symmetrize_metric(plate_metric, &sym, true, Some(&blocks));
        assert!(
            sym_metric.has_plate(),
            "symmetrize_metric must preserve PlateShared for d={d} > MAX_DENSE_SPD_DIM"
        );
        assert!(!sym_metric.is_diagonal());

        // Verify exact G-invariance: for every symmetry move `g` found by aligning random points,
        // `g (M (g^{-1} v)) == M v` (equivalently `P M P^T == M`).
        let mut v: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
        let mut mv = vec![0.0_f64; d];
        sym_metric.apply_inv_mass(&v, &mut mv);
        let mut tmp = vec![0.0_f64; d];
        for trial in 0..8 {
            let mut x = vec![0.0_f64; d];
            for (k, val) in x.iter_mut().enumerate() {
                *val = ((k + 1 + trial * 7) as f64).sin();
            }
            let target_ref: Vec<f64> = x.iter().rev().copied().collect();
            if let Some(g) = sym.align(&x, &target_ref) {
                let g_inv = g.inverse();
                let v_rot = g_inv.apply(&v);
                sym_metric.apply_inv_mass(&v_rot, &mut tmp);
                let conj_mv = g.apply(&tmp);
                let max_err = conj_mv
                    .iter()
                    .zip(&mv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_err < 1e-11,
                    "PlateShared metric violates exact G-invariance: max_err={max_err:.3e}"
                );
            }
            v[trial % d] += 0.3;
            sym_metric.apply_inv_mass(&v, &mut mv);
        }

        // Broken symmetry on unit 0: unit 0 must NOT be included in the symmetric plate blocks.
        let broken_sym = CoordinateSymmetry::find(d, &[], |u, g| eval_bnn(u, g, true), &mut rng);
        if let Some(bsym) = broken_sym
            && let Some(bblocks) = crate::cascade::engine::select_symmetry_plate_blocks(&bsym, d)
        {
            assert!(
                bblocks.len() < h,
                "broken unit 0 must not be grouped with symmetric units"
            );
            assert!(
                bblocks.iter().all(|blk| !blk.contains(&n_w1)),
                "asymmetric unit 0 bias index {n_w1} must not appear in plate blocks"
            );
        }
    }

    #[test]
    fn high_d_production_depth_gate_preserves_low_d_and_protects_poor_mixing() {
        // Low/medium-D targets (d <= 200) ALWAYS retain full max_tree_depth = 10.
        for d in [1_u32, 10, 100, 188, 200] {
            assert_eq!(v06_production_max_tree_depth(d, 1, 1, 1, 1, 0, 0), 10);
        }
        // Unsaturated high-D targets (e.g. horseshoe_sparse d=244, g/draw ~ 20) stay at 10.
        assert_eq!(v06_production_max_tree_depth(244, 0, 1, 1, 1, 0, 0), 10);
        // Clean, saturated high-D targets (e.g. digits_bnn d=612 WB) cap at 7 when Stage 3
        // mixing is tight and balanced, or 8 when Stage-3 ESS/balance is borderline.
        assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 0, 0), 7);
        assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 0, 0, 0), 8);
        assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 0, 1), 8);
        // Hard/slow-mixing or rough high-D targets (e.g. poorly-mixed seeds or BB) keep 10.
        assert_eq!(v06_production_max_tree_depth(259, 1, 0, 1, 1, 0, 0), 10);
        assert_eq!(v06_production_max_tree_depth(612, 1, 1, 0, 1, 0, 0), 10);
        assert_eq!(v06_production_max_tree_depth(612, 1, 1, 1, 1, 1, 0), 10);

        // Verify `measure_stage2_mixing` and `measure_window_lp_mixing` distinguish clean
        // mixing from stuck chains directly via real warmup transitions.
        struct ShiftedIsoGauss2 {
            shift: f64,
        }
        impl Target for ShiftedIsoGauss2 {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let dx0 = x[0] - self.shift;
                self.shift - 0.5 * (dx0 * dx0 + x[1] * x[1])
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let dx0 = x[0] - self.shift;
                grad[0] = -dx0;
                grad[1] = -x[1];
                self.shift - 0.5 * (dx0 * dx0 + x[1] * x[1])
            }
        }

        let make_state = |chain_id: u32, shift: f64| -> PooledChainState {
            let target = ShiftedIsoGauss2 { shift };
            let cfg = NutsConfig::default();
            let metric = LowRankDiagMetric::diagonal(&[1.0, 1.0]);
            let mut eval = CascadeTargetEval::new(&target, None, &[]);
            let mut st = numenomics_algo::nuts::init_pooled_chain(
                &mut eval,
                2,
                chain_id,
                100 + u64::from(chain_id),
                &cfg,
                &[&[shift + 0.1, -0.1]],
            )
            .expect("init");
            numenomics_algo::nuts::run_pooled_warmup_window(
                &mut st,
                &mut eval,
                &metric,
                0,
                160,
                0,
                160,
                0,
                777 + u64::from(chain_id),
                &cfg,
                |_, _| {},
            )
            .expect("warmup window");
            st
        };

        let clean_states: Vec<PooledChainState> = (0..4).map(|k| make_state(k, 0.0)).collect();
        let m_clean = measure_stage2_mixing(&clean_states, None).expect("clean stats");
        assert!(m_clean.lp_rhat <= 1.05, "clean lp_rhat={}", m_clean.lp_rhat);
        assert!(
            m_clean.lp_ess >= 0.20 * (m_clean.n_lp_total as f64),
            "clean lp_ess={}",
            m_clean.lp_ess
        );
        assert!(
            m_clean.med_rhat <= 1.05,
            "clean med_rhat={}",
            m_clean.med_rhat
        );
        let (s3_rh, s3_ess, n_lp) =
            measure_window_lp_mixing(&clean_states).expect("clean s3 lp stats");
        assert!(s3_rh <= 1.05 && s3_ess >= 0.12 * (n_lp as f64));

        // Disjoint/stuck chains (shifted by 0, 5, 10, 15) must be flagged unclean.
        let stuck_states: Vec<PooledChainState> =
            (0..4).map(|k| make_state(k, 5.0 * (k as f64))).collect();
        let m_stuck = measure_stage2_mixing(&stuck_states, None).expect("stuck stats");
        assert!(
            m_stuck.lp_rhat > 1.2 || m_stuck.med_rhat > 1.2,
            "stuck chains must fail mixing check: {m_stuck:?}"
        );
    }

    #[test]
    fn dim_above_dense_transport_cap_skips_all_three_transports_with_zero_evals() {
        // D = 513 (> MAX_DENSE_TRANSPORT_DIM = 512) funnel target: all three O(D^3) dense
        // transports (`NeckPencil`, `ChildFunnels`, `SubspaceFunnel`) must skip immediately
        // with zero Hessian / target evaluations.
        const D: usize = MAX_DENSE_TRANSPORT_DIM + 1;

        struct Funnel513 {
            evals: AtomicU64,
        }
        impl Target for Funnel513 {
            fn dim(&self) -> usize {
                D
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                self.evals.fetch_add(1, Ordering::Relaxed);
                let v = x[0];
                let inv_var = (-v).exp();
                let mut lp = -0.5 * v * v / 9.0 - 0.5 * ((D - 1) as f64) * v;
                for &xi in &x[1..] {
                    lp -= 0.5 * xi * xi * inv_var;
                }
                lp
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                self.evals.fetch_add(1, Ordering::Relaxed);
                let v = x[0];
                let inv_var = (-v).exp();
                let mut sum_sq = 0.0;
                for i in 1..D {
                    let xi = x[i];
                    sum_sq += xi * xi;
                    grad[i] = -xi * inv_var;
                }
                grad[0] = -v / 9.0 - 0.5 * ((D - 1) as f64) + 0.5 * sum_sq * inv_var;
                -0.5 * v * v / 9.0 - 0.5 * ((D - 1) as f64) * v - 0.5 * sum_sq * inv_var
            }
        }

        let target = Funnel513 {
            evals: AtomicU64::new(0),
        };
        let cfg = NutsConfig {
            max_tree_depth: 3,
            ..NutsConfig::default()
        };
        let mut metric = LowRankDiagMetric::diagonal(&vec![1.0; D]);
        let mut states: Vec<PooledChainState> = (0..2)
            .map(|k| {
                let mut eval = CascadeTargetEval::new(&target, None, &[]);
                let init = vec![0.2 * (k as f64); D];
                let mut st = numenomics_algo::nuts::init_pooled_chain(
                    &mut eval,
                    D,
                    k,
                    100 + u64::from(k),
                    &cfg,
                    &[init.as_slice()],
                )
                .expect("init 513D chain");
                numenomics_algo::nuts::run_pooled_warmup_window(
                    &mut st,
                    &mut eval,
                    &metric,
                    0,
                    8,
                    0,
                    8,
                    0,
                    200 + u64::from(k),
                    &cfg,
                    |_, _| {},
                )
                .expect("warmup 513D chain");
                st
            })
            .collect();

        // 1. `SubspaceFunnel::fit_with_deadline` skips immediately with empty output.
        let histories: Vec<_> = states
            .iter()
            .map(PooledChainState::adapter_histories)
            .collect();
        assert_eq!(SubspaceFunnel::fit_with_deadline(&histories, None).len(), 0);

        // Reset counter and budget so any dense-transport probe shows up immediately.
        target.evals.store(0, Ordering::Relaxed);
        let budget = EvalBudget::new(u64::MAX);
        let mut cond_gaussian: Option<ConditionalTransport> = None;

        // 2. `try_install_neck_pencil` skips with 0 evals even with uncapped budget.
        let (np_res, np_diag) = try_install_neck_pencil(
            &target,
            &mut cond_gaussian,
            &[],
            &mut states,
            &mut metric,
            u64::MAX,
            1e-6,
            8,
            42,
            0,
            &cfg,
            &budget,
            u64::MAX,
            u64::MAX,
            None,
            false,
            true,
        );
        assert!(np_res.is_none());
        assert_eq!(np_diag.probes_used, 0);
        assert_eq!(np_diag.reject_reason.as_deref(), Some("pre-gate skipped"));
        assert_eq!(budget.used(), 0);
        assert_eq!(target.evals.load(Ordering::Relaxed), 0);

        // 3. `install_child_funnels` skips before `fit_evals` and `tried_initial_fit`, 0 evals.
        let mut tried_initial_fit = false;
        let cf_res = install_child_funnels(
            &target,
            &mut cond_gaussian,
            &mut states,
            &mut metric,
            8,
            42,
            0,
            u64::MAX,
            1e-6,
            &cfg,
            &budget,
            u64::MAX,
            u64::MAX,
            None,
            false,
            &mut tried_initial_fit,
        );
        assert!(cf_res.is_none());
        assert!(!tried_initial_fit);
        assert_eq!(budget.used(), 0);
        assert_eq!(target.evals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn stage1_smooth_defer_and_stage2_fallback_guardrail_unit_and_end_to_end() {
        // 1. Pure unit checks of the Stage-1 smooth defer gate and Stage-2 mandatory guardrail.
        assert!(stage1_defers_heavy_funnel_probes(160, 0, 12.0));
        assert!(stage1_defers_heavy_funnel_probes(160, 0, 48.0));
        assert!(!stage1_defers_heavy_funnel_probes(160, 0, 48.01));
        assert!(!stage1_defers_heavy_funnel_probes(160, 1, 10.0));
        assert!(!stage1_defers_heavy_funnel_probes(0, 0, 0.0));

        // When Stage 1 deferred `ChildFunnels` (`deferred = true, tried = false`):
        // - Smooth Stage 2 (`s2_divs == 0 && s2_cost <= 32.0`) skips `ChildFunnels`.
        assert!(!stage2_should_search_children(0, false, true, 0, 16.0));
        assert!(!stage2_should_search_children(0, false, true, 0, 32.0));
        // - Rough OR high-cost Stage 2 MUST retry `ChildFunnels`!
        assert!(stage2_should_search_children(0, false, true, 1, 12.0));
        assert!(stage2_should_search_children(0, false, true, 0, 32.01));
        // - White-box funnel edges suppress black-box search unconditionally.
        assert!(!stage2_should_search_children(4, false, true, 5, 100.0));

        // 2. End-to-end trace verification on a 70D smooth Gaussian: Stage 1 defers heavy probes
        // (`deferred_smooth == true`, `evals == 0`) and neither `stage1_neck_pencil` nor
        // `stage2_neck_pencil` fires.
        use crate::cascade::engine::trace::{Trace, TraceSink};
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct VecTraceSink(Arc<Mutex<Vec<(String, serde_json::Value)>>>);
        impl TraceSink for VecTraceSink {
            fn event(&self, name: &str, data: serde_json::Value) {
                self.0.lock().unwrap().push((name.to_owned(), data));
            }
            fn history(&self, _stage: &str, _chain: usize, _p: &[Vec<f64>], _g: &[Vec<f64>]) {}
        }
        impl VecTraceSink {
            fn snapshot(&self) -> Vec<(String, serde_json::Value)> {
                self.0.lock().unwrap().clone()
            }
        }

        struct IsoGauss(usize);
        impl Target for IsoGauss {
            fn dim(&self) -> usize {
                self.0
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let mut lp = 0.0;
                for (xi, gi) in x.iter().zip(grad.iter_mut()) {
                    lp -= 0.5 * xi * xi;
                    *gi = -xi;
                }
                lp
            }
        }

        let sink_smooth = VecTraceSink::default();
        let cfg_smooth = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 40,
            seed: 77,
            parallel_chains: false,
            enable_symmetry: false,
            trace: Some(Trace::new(sink_smooth.clone())),
            ..CascadeConfig::default()
        };
        let budget_smooth = EvalBudget::new(u64::MAX);
        let clock_smooth = Stopwatch::start();
        let diag_smooth = CascadeDiagnostics {
            dim: 70,
            ..CascadeDiagnostics::default()
        };
        let out_smooth = run_adaptive_walnuts(
            &IsoGauss(70),
            &cfg_smooth,
            &[],
            &budget_smooth,
            clock_smooth,
            None,
            None,
            u64::MAX,
            diag_smooth,
        );
        assert!(out_smooth.abstain_reason.is_none());
        let events_smooth = sink_smooth.snapshot();
        let (_, s1_uf_data) = events_smooth
            .iter()
            .find(|(k, _)| k == "stage1_undo_funnels")
            .expect("stage1_undo_funnels trace event expected");
        assert_eq!(
            s1_uf_data
                .get("deferred_smooth")
                .and_then(serde_json::Value::as_bool),
            Some(true),
            "smooth 70D target must defer Stage-1 heavy funnel probes: {s1_uf_data:?}"
        );
        assert_eq!(
            s1_uf_data.get("evals").and_then(serde_json::Value::as_u64),
            Some(0),
            "deferred Stage-1 undo_funnels must spend 0 evals: {s1_uf_data:?}"
        );
        assert!(
            !events_smooth.iter().any(|(k, _)| k == "stage1_neck_pencil"),
            "smooth Stage 1 must defer stage1_neck_pencil"
        );
        assert!(
            !events_smooth.iter().any(|(k, _)| k == "stage2_neck_pencil"),
            "smooth Stage 2 must not run stage2_neck_pencil"
        );

        // 3. End-to-end Stage-1 smooth -> Stage-2 rough funnel guardrail test (d = 70):
        // A 70D target that behaves smoothly in the wide mouth (Stage 1) and turns stiff with
        // divergences / elevated tree cost in Stage 2 (triggered once total evals pass Stage 1
        // so Stage 1 stays smooth with 0 divs and low cost while Stage 2 trips `s2_divs_pre > 0 ||
        // s2_cost_pre > 32.0`). Both `stage2_undo_funnels` AND `stage2_neck_pencil` MUST fire!
        struct DelayedRoughTarget {
            d: usize,
            evals: AtomicU64,
            trigger_after: u64,
        }
        impl Target for DelayedRoughTarget {
            fn dim(&self) -> usize {
                self.d
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = vec![0.0; self.d];
                self.log_density_grad(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let n = self.evals.fetch_add(1, Ordering::Relaxed);
                let mut lp = 0.0;
                // Smooth isotropic Gaussian while `n < trigger_after`, then strongly anisotropic
                // (50x scale contraction on coord 0) so Stage 2 experiences divergences / high cost.
                for (i, (&xi, gi)) in x.iter().zip(grad.iter_mut()).enumerate() {
                    let prec = if n >= self.trigger_after && i == 0 {
                        2500.0
                    } else {
                        1.0
                    };
                    lp -= 0.5 * prec * xi * xi;
                    *gi = -prec * xi;
                }
                lp
            }
        }

        // Compute exact cumulative evals up to end of Stage 1 on the smooth run so
        // `trigger_after` flips strictly inside Stage 2 (after Stage 1 stays smooth).
        let s1_eval_cutoff: u64 = events_smooth
            .iter()
            .filter(|(k, _)| k == "stage0" || k == "stage1")
            .filter_map(|(_, d)| d.get("chains").and_then(|c| c.as_array()))
            .flatten()
            .filter_map(|c| c.get("evals").and_then(serde_json::Value::as_u64))
            .sum::<u64>()
            + 600;
        let delayed = DelayedRoughTarget {
            d: 70,
            evals: AtomicU64::new(0),
            trigger_after: s1_eval_cutoff,
        };
        let sink_delayed = VecTraceSink::default();
        let cfg_delayed = CascadeConfig {
            n_chains: 4,
            draws_per_chain: 600,
            seed: 77,
            parallel_chains: false,
            enable_symmetry: false,
            trace: Some(Trace::new(sink_delayed.clone())),
            ..CascadeConfig::default()
        };
        let budget_delayed = EvalBudget::new(u64::MAX);
        let clock_delayed = Stopwatch::start();
        let diag_delayed = CascadeDiagnostics {
            dim: 70,
            ..CascadeDiagnostics::default()
        };
        let _ = run_adaptive_walnuts(
            &delayed,
            &cfg_delayed,
            &[],
            &budget_delayed,
            clock_delayed,
            None,
            None,
            u64::MAX,
            diag_delayed,
        );
        let events_delayed = sink_delayed.snapshot();
        let (_, s1_uf_d) = events_delayed
            .iter()
            .find(|(k, _)| k == "stage1_undo_funnels")
            .expect("stage1_undo_funnels event expected");
        assert_eq!(
            s1_uf_d
                .get("deferred_smooth")
                .and_then(serde_json::Value::as_bool),
            Some(true),
            "Stage 1 must defer while smooth: {s1_uf_d:?}"
        );
        let (_, s2_uf_d) = events_delayed
            .iter()
            .find(|(k, _)| k == "stage2_undo_funnels")
            .expect("Stage 2 must retry undo_funnels when Stage 2 turns rough");
        assert!(
            s2_uf_d
                .get("evals")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0)
                > 0,
            "Stage 2 undo_funnels must actively run ChildFunnels search on rough Stage 2: {s2_uf_d:?}"
        );
        assert!(
            events_delayed
                .iter()
                .any(|(k, _)| k == "stage2_neck_pencil"),
            "Stage 2 must ALSO retry try_install_neck_pencil when Stage 1 deferred and Stage 2 turns rough"
        );

        // 4. Collapsed target (`whitebox_schur_eliminated > 0`) must NEVER fire NeckPencil probes
        // even when Stage 2 turns rough (soundness guard 3b).
        let delayed_collapsed = DelayedRoughTarget {
            d: 70,
            evals: AtomicU64::new(0),
            trigger_after: s1_eval_cutoff.max(1500),
        };
        let sink_col = VecTraceSink::default();
        let cfg_col = CascadeConfig {
            trace: Some(Trace::new(sink_col.clone())),
            ..cfg_delayed
        };
        let budget_col = EvalBudget::new(u64::MAX);
        let diag_col = CascadeDiagnostics {
            dim: 70,
            whitebox_schur_eliminated: 40,
            ..CascadeDiagnostics::default()
        };
        let _ = run_adaptive_walnuts(
            &delayed_collapsed,
            &cfg_col,
            &[],
            &budget_col,
            Stopwatch::start(),
            None,
            None,
            u64::MAX,
            diag_col,
        );
        let events_col = sink_col.snapshot();
        assert!(
            !events_col
                .iter()
                .any(|(k, _)| k == "stage1_neck_pencil" || k == "stage2_neck_pencil"),
            "already-collapsed targets must never run speculative NeckPencil probes"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn warmup_draws_per_chain_counts_only_executed_transitions_not_skipped_stage0_or_incomplete_windows()
     {
        use crate::cascade::engine::trace::{Trace, TraceSink};
        use std::sync::{Arc, Mutex};

        #[derive(Clone, Default)]
        struct VecTraceSink(Arc<Mutex<Vec<(String, serde_json::Value)>>>);
        impl TraceSink for VecTraceSink {
            fn event(&self, name: &str, data: serde_json::Value) {
                self.0.lock().unwrap().push((name.to_owned(), data));
            }
            fn history(&self, _stage: &str, _chain: usize, _p: &[Vec<f64>], _g: &[Vec<f64>]) {}
        }
        impl VecTraceSink {
            fn snapshot(&self) -> Vec<(String, serde_json::Value)> {
                self.0.lock().unwrap().clone()
            }
        }

        struct StdNormal2D;
        impl Target for StdNormal2D {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = -x[1];
                self.log_density(x)
            }
        }

        // 1. Trigger unimodal basin exploration (`explored_unimodal && explored_step_size.is_some()`),
        //    which skips Stage 0's `s0 = 25` steps out of `warmup_steps = 200`.
        //    `warmup_draws_per_chain` must count only the executed transitions (`<= 175`, strictly `< 200`),
        //    never the skipped Stage 0 cursor jump.
        let eye2 = vec![1.0, 0.0, 0.0, 1.0];
        let basins = vec![
            DiscoveredBasin {
                mode: vec![0.0, 0.0],
                diag_scale: vec![1.0, 1.0],
                mode_lp: 0.0,
                elbo: 0.0,
                weight: 0.8,
                hit_count: 6,
                converged: true,
                local_chol: Some(eye2.clone()),
            },
            DiscoveredBasin {
                mode: vec![2.5, 0.0],
                diag_scale: vec![1.0, 1.0],
                mode_lp: -3.125,
                elbo: -3.125,
                weight: 0.2,
                hit_count: 2,
                converged: true,
                local_chol: Some(eye2),
            },
        ];
        let sink = VecTraceSink::default();
        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 20,
            warmup_steps: Some(200),
            seed: 123,
            parallel_chains: false,
            enable_funnel: false,
            enable_quadratic_shear: false,
            trace: Some(Trace::new(sink.clone())),
            ..CascadeConfig::default()
        };
        let mut target = StdNormal2D;
        let budget = EvalBudget::new(u64::MAX);
        let diag = CascadeDiagnostics {
            dim: 2,
            ..CascadeDiagnostics::default()
        };
        let out = run_adaptive_walnuts_mut(
            &mut target,
            &cfg,
            &basins,
            &[],
            &budget,
            None,
            Stopwatch::start(),
            None,
            None,
            u64::MAX,
            None,
            None,
            None,
            diag,
        );
        let events = sink.snapshot();
        assert!(
            !events.iter().any(|(k, _)| k == "stage0"),
            "Stage 0 must be skipped after unimodal basin exploration: {events:?}"
        );
        assert!(
            events.iter().any(|(k, _)| k == "stage1"),
            "Stage 1 must execute"
        );
        let s0 = v06_warmup_stage_end(200, 0) as usize;
        assert_eq!(s0, 25);
        assert!(
            out.diagnostics.warmup_draws_per_chain > 0
                && out.diagnostics.warmup_draws_per_chain <= 200 - s0,
            "skipped Stage 0 ({s0} steps) must not be counted in warmup_draws_per_chain (got {})",
            out.diagnostics.warmup_draws_per_chain
        );

        // 2. Tight evaluation budget that stops warmup windows early (capped schedule is 80
        //    steps) must report positive completion strictly below the 80-step capped schedule.
        let cfg_capped = CascadeConfig {
            max_evals: 450,
            n_chains: 2,
            draws_per_chain: 10,
            warmup_steps: Some(200),
            seed: 124,
            parallel_chains: false,
            enable_funnel: false,
            enable_quadratic_shear: false,
            ..CascadeConfig::default()
        };
        let budget_capped = EvalBudget::new(450);
        let diag_capped = CascadeDiagnostics {
            dim: 2,
            ..CascadeDiagnostics::default()
        };
        let out_capped = run_adaptive_walnuts_mut(
            &mut target,
            &cfg_capped,
            &[],
            &[],
            &budget_capped,
            None,
            Stopwatch::start(),
            None,
            None,
            200,
            None,
            None,
            None,
            diag_capped,
        );
        assert!(
            out_capped.diagnostics.warmup_draws_per_chain > 0
                && out_capped.diagnostics.warmup_draws_per_chain < 80,
            "budget-truncated warmup must report executed transitions in (0, 80) (got {})",
            out_capped.diagnostics.warmup_draws_per_chain
        );
    }

    #[test]
    fn adaptive_walnuts_propagates_real_max_treedepth_hits_and_zero_on_clean_gaussian() {
        struct StdNormal2D;
        impl Target for StdNormal2D {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * (x[0] * x[0] + x[1] * x[1])
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                grad[0] = -x[0];
                grad[1] = -x[1];
                self.log_density(x)
            }
        }

        // Monotone narrow cubic valley: cannot be globally whitened by affine or quadratic-shear
        // transport, and its tiny perpendicular width relative to its arc length forces
        // Adaptive-WALNUTS production transitions to hit `max_tree_depth`.
        struct TightCubic2D;
        impl Target for TightCubic2D {
            fn dim(&self) -> usize {
                2
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let s0 = 50.0;
                let s1 = 0.001;
                let diff = x[1] - 0.01 * x[0] * x[0] * x[0];
                -0.5 * (x[0] / s0).powi(2) - 0.5 * (diff / s1).powi(2)
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let s0 = 50.0;
                let s1 = 0.001;
                let diff = x[1] - 0.01 * x[0] * x[0] * x[0];
                let inv_s1_sq = 1.0 / (s1 * s1);
                grad[0] = -x[0] / (s0 * s0) + diff * inv_s1_sq * (0.03 * x[0] * x[0]);
                grad[1] = -diff * inv_s1_sq;
                self.log_density(x)
            }
        }

        let clean_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 7,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let clean_out = crate::run_cascade(&StdNormal2D, &clean_cfg);
        assert!(!clean_out.abstained);
        assert_eq!(
            clean_out.diagnostics.n_max_treedepth, 0,
            "clean 2D standard normal should have 0 treedepth hits"
        );

        let cubic_cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 15,
            seed: 19,
            parallel_chains: false,
            ..CascadeConfig::default()
        };
        let cubic_out = crate::run_cascade(&TightCubic2D, &cubic_cfg);
        assert!(
            !cubic_out.abstained,
            "tight cubic abstained: {:?}",
            cubic_out.abstain_reason
        );
        assert!(
            cubic_out.diagnostics.n_max_treedepth > 0,
            "expected Adaptive-WALNUTS on tight cubic valley to propagate real n_max_treedepth > 0, got 0 (diag={:?})",
            cubic_out.diagnostics
        );
    }

    #[test]
    fn metric_from_local_chol_reuses_valid_cholesky_and_rejects_degenerate() {
        // Correlated 2D lower Cholesky L with cov = L L^T = [[4.0, 1.2], [1.2, 1.0]].
        let l = vec![2.0, 0.0, 0.6, 0.8];
        let bulk = vec![2.0, 1.0];
        let m = metric_from_local_chol(&l, &bulk, 2)
            .expect("valid 2D local_chol must build dense metric");
        assert!(m.has_dense());
        let mut out = [0.0; 2];
        m.apply_inv_mass(&[1.0, 0.0], &mut out);
        assert!((out[0] - 4.0).abs() < 1e-10, "M_00={}", out[0]);
        assert!((out[1] - 1.2).abs() < 1e-10, "M_10={}", out[1]);
        m.apply_inv_mass(&[0.0, 1.0], &mut out);
        assert!((out[0] - 1.2).abs() < 1e-10, "M_01={}", out[0]);
        assert!((out[1] - 1.0).abs() < 1e-10, "M_11={}", out[1]);

        // Degenerate / ill-conditioned / funnel-mismatched / NaN factors must fail closed to None.
        assert!(metric_from_local_chol(&[1.0, 0.0, 1.0, 1e-7], &[1.0, 1.0], 2).is_none());
        assert!(metric_from_local_chol(&l, &[20.0, 1.0], 2).is_none());
        assert!(metric_from_local_chol(&[1.0, 0.0, f64::NAN, 1.0], &[1.0, 1.0], 2).is_none());
        assert!(metric_from_local_chol(&[1.0], &[1.0], 1).is_none());
    }

    #[test]
    fn whitened_stage0_matches_gaussian_rejects_cancelled_non_gaussian_variances() {
        let d = 8_usize;
        let n = 80_usize;
        let mut rng = sampling::stream(0x57A6_E001, PhaseDomain::Pilot, 0, StreamTag::Proposal, 0);
        // Unit-variance Gaussian `(u, h)`: Var(u_j) ≈ 1, Var(h_j) ≈ 1 -> accepted.
        let mut u_ok = Vec::with_capacity(n);
        let mut h_ok = Vec::with_capacity(n);
        for _ in 0..n {
            let u: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let h: Vec<f64> = u.iter().map(|&v| -v).collect();
            u_ok.push(u);
            h_ok.push(h);
        }
        assert!(whitened_stage0_matches_gaussian(&u_ok, &h_ok, d));

        // Too few draws (< 64) must fail closed.
        assert!(!whitened_stage0_matches_gaussian(
            &u_ok[..32],
            &h_ok[..32],
            d
        ));

        // Curved/non-Gaussian scaling where BOTH Var(u) ≈ 4 and Var(h) ≈ 4: their ratio
        // Var(u)/Var(h) == 1 cancels out in Fisher diagonal, so individual checks must reject it.
        let u_bad: Vec<Vec<f64>> = u_ok
            .iter()
            .map(|r| r.iter().map(|&v| 2.0 * v).collect())
            .collect();
        let h_bad: Vec<Vec<f64>> = h_ok
            .iter()
            .map(|r| r.iter().map(|&v| 2.0 * v).collect())
            .collect();
        assert!(!whitened_stage0_matches_gaussian(&u_bad, &h_bad, d));
    }

    #[test]
    fn cascade_use_omelyan_mn2_on_funnel_reverts_to_leapfrog_with_accurate_telemetry() {
        struct NealFunnel6D;
        impl Target for NealFunnel6D {
            fn dim(&self) -> usize {
                6
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let v = x[0].clamp(-30.0, 30.0);
                let inv_var = (-v).exp();
                let mut lp = -0.5 * (v / 3.0).powi(2);
                for &xi in &x[1..] {
                    lp += -0.5 * v - 0.5 * xi * xi * inv_var;
                }
                lp
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                let v = x[0].clamp(-30.0, 30.0);
                let inv_var = (-v).exp();
                let mut sum_sq = 0.0;
                for i in 1..x.len() {
                    sum_sq += x[i] * x[i];
                    grad[i] = -x[i] * inv_var;
                }
                grad[0] = -v / 9.0 - 0.5 * ((x.len() - 1) as f64) + 0.5 * sum_sq * inv_var;
                self.log_density(x)
            }
        }

        let cfg = CascadeConfig {
            n_chains: 2,
            draws_per_chain: 40,
            seed: 42,
            parallel_chains: false,
            use_omelyan_mn2: true,
            ..CascadeConfig::default()
        };
        let out = crate::run_cascade(&NealFunnel6D, &cfg);
        assert!(
            !out.abstained,
            "funnel with use_omelyan_mn2 abstained: {:?}",
            out.abstain_reason
        );
        let note = out
            .diagnostics
            .notes
            .iter()
            .find(|n| n.starts_with("Adaptive-WALNUTS:"))
            .expect("expected Adaptive-WALNUTS telemetry note");
        assert!(
            out.diagnostics.walnuts_active,
            "expected WALNUTS active on funnel, got note={note}"
        );
        assert!(
            note.contains("mn2=false"),
            "WALNUTS production must revert OmelyanMn2 -> Leapfrog and report mn2=false, got: {note}"
        );
        assert!(
            out.diagnostics.step_size.is_finite() && out.diagnostics.step_size > 0.0,
            "expected finite positive rescaled step_size, got {}",
            out.diagnostics.step_size
        );
    }

    #[test]
    fn collapsed_singularity_rescue_catches_heywood_neck_and_guards_multimodal_and_dominant_modes()
    {
        // Synthetic `d = 24` Heywood/zero-variance singularity & multimodal/dominant-mode suite:
        // Exact analytical Gaussian mass is:
        //   `log Z = offset_lp + 0.5 * d * ln(2*pi) - 0.5 * d * ln(prec)`
        // So relative to a unit-scale bulk (`prec = 1`, `offset_lp = 0`), a narrow mode with
        // precision `prec = sigma^{-2}` and peak offset `offset_lp` has exact log-mass ratio:
        //   `log(M_narrow / M_bulk) = offset_lp - 0.5 * d * ln(prec)`.
        struct ShiftedIsoTarget {
            dim: usize,
            prec: f64,
            offset_lp: f64,
            center_shift: f64,
        }
        impl Target for ShiftedIsoTarget {
            fn dim(&self) -> usize {
                self.dim
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let sq: f64 = x
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        let d = if j == 0 { v - self.center_shift } else { v };
                        d * d
                    })
                    .sum();
                self.offset_lp - 0.5 * self.prec * sq
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                for (j, (g, &v)) in grad.iter_mut().zip(x).enumerate() {
                    let d = if j == 0 { v - self.center_shift } else { v };
                    *g = -self.prec * d;
                }
                self.log_density(x)
            }
        }

        // Two-well analytical oracle: `x[0] < 50` evaluates bulk (`prec=1`, `offset_lp=0`, center 0),
        // `x[0] >= 50` evaluates narrow mode (`prec=narrow_prec`, `offset_lp=narrow_offset`, center 100).
        let make_two_well_eval = |narrow_prec: f64, narrow_offset: f64| {
            move |x: &[f64], grad: &mut [f64]| -> f64 {
                let (prec, offset, shift) = if x[0] >= 50.0 {
                    (narrow_prec, narrow_offset, 100.0)
                } else {
                    (1.0, 0.0, 0.0)
                };
                let mut sq = 0.0_f64;
                for (j, (g, &v)) in grad.iter_mut().zip(x).enumerate() {
                    let diff = if j == 0 { v - shift } else { v };
                    sq += diff * diff;
                    *g = -prec * diff;
                }
                offset - 0.5 * prec * sq
            }
        };

        let cfg = NutsConfig::default();

        let make_chain = |d: usize,
                          chain_id: u32,
                          prec: f64,
                          offset_lp: f64,
                          center_shift: f64,
                          init_scale_k: f64,
                          clear_adapter: bool| {
            let target = ShiftedIsoTarget {
                dim: d,
                prec,
                offset_lp,
                center_shift,
            };
            let metric = LowRankDiagMetric::diagonal(&vec![1.0; d]);
            let mut eval = CascadeTargetEval::new(&target, None, &[]);
            let mut init = vec![init_scale_k / prec.sqrt(); d];
            init[0] += center_shift;
            let starts: [&[f64]; 1] = [&init];
            let mut st =
                init_pooled_chain_with_metric(&mut eval, d, chain_id, 777, &cfg, &starts, &metric)
                    .expect("init chain");
            let _ = run_pooled_warmup_window_stats_until(
                &mut st,
                &mut eval,
                &metric,
                0,
                32,
                0,
                32,
                0,
                777,
                &cfg,
                |_, _| {},
                || false,
            )
            .expect("warmup window");
            if clear_adapter {
                st.reset_adapter_after_reparam();
            }
            st
        };

        // 0. Scout unimodality helper (`is_strictly_unimodal_scout`):
        let mk_basin = |converged: bool| DiscoveredBasin {
            mode: vec![0.0; 4],
            diag_scale: vec![1.0; 4],
            mode_lp: 0.0,
            elbo: 0.0,
            weight: 1.0,
            hit_count: 1,
            converged,
            local_chol: None,
        };
        assert!(
            !is_strictly_unimodal_scout(&[], &[]),
            "empty surviving basins must fail closed"
        );
        assert!(
            !is_strictly_unimodal_scout(&[mk_basin(true), mk_basin(true)], &[]),
            "multiple surviving basins must fail closed"
        );
        assert!(
            !is_strictly_unimodal_scout(&[mk_basin(true)], &[mk_basin(true)]),
            "converged pruned basin must fail closed"
        );
        assert!(
            is_strictly_unimodal_scout(&[mk_basin(true)], &[]),
            "strictly single basin with no pruned basins passes"
        );
        assert!(
            is_strictly_unimodal_scout(&[mk_basin(false)], &[mk_basin(false), mk_basin(false)]),
            "single surviving basin with only unconverged tail stalls passes"
        );

        // 1. Genuine Heywood singularity neck (`d = 24`, `prec = 1600`, `vol_drop = 88.53` nats,
        //    `lp_surge = +68.53` nats -> exact mass deficit `log Z_bulk - log Z_neck = +20.0` nats
        //    `>= 10.0`): MUST be rescued with exact Laplace `eval_grad`, and MUST fail closed when
        //    exact Laplace is unavailable (`eval_grad = None`).
        let d24 = 24_usize;
        let metric24 = LowRankDiagMetric::diagonal(&vec![1.0; d24]);
        let prec_neck = 1600.0_f64;
        let vol_drop_24 = 0.5 * (d24 as f64) * prec_neck.ln(); // 88.53 nats
        let offset_deficit = vol_drop_24 - 20.0; // log(M_narrow/M_bulk) = -20.0 nats
        let states_heywood = vec![
            make_chain(d24, 0, 1.0, 0.0, 0.0, 0.1, false),
            make_chain(d24, 1, 1.0, 0.0, 0.0, 0.1, false),
            make_chain(d24, 2, prec_neck, offset_deficit, 100.0, 0.1, false),
            make_chain(d24, 3, 1.0, 0.0, 0.0, 0.1, false),
        ];
        let mut plan_laplace: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
        let mut eval_heywood = make_two_well_eval(prec_neck, offset_deficit);
        augment_plan_with_collapsed_singularity_rescues(
            &states_heywood,
            &metric24,
            &mut plan_laplace,
            true,
            123,
            1,
            Some(&mut eval_heywood),
            &|| false,
        );
        assert!(
            plan_laplace[2].is_some(),
            "collapsed Heywood neck chain 2 (20-nat mass deficit) must be rescued"
        );
        assert!(
            plan_laplace[0].is_none() && plan_laplace[1].is_none() && plan_laplace[3].is_none(),
            "healthy bulk chains must never be rescued"
        );
        let (donor, _) = plan_laplace[2].as_ref().unwrap();
        assert_ne!(*donor, 2, "donor must be a healthy bulk chain");

        // Fallback path (`eval_grad = None`) MUST fail closed (never rely on transient diagonal var_g).
        let mut plan_no_eval: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
        augment_plan_with_collapsed_singularity_rescues(
            &states_heywood,
            &metric24,
            &mut plan_no_eval,
            true,
            123,
            1,
            None,
            &|| false,
        );
        assert!(
            plan_no_eval.iter().all(Option::is_none),
            "missing exact Laplace evaluator must fail closed (0 rescues)"
        );

        // 2. Multimodal scout guard (`is_unimodal_scout == false`): must fail closed (0 rescues).
        let mut multi_plan: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
        augment_plan_with_collapsed_singularity_rescues(
            &states_heywood,
            &metric24,
            &mut multi_plan,
            false,
            123,
            1,
            Some(&mut eval_heywood),
            &|| false,
        );
        assert!(
            multi_plan.iter().all(Option::is_none),
            "multimodal scout targets must never trigger collapsed-singularity rescue"
        );

        // 3. Opus R1/R2 adversarial suite: equal-mass narrow mode (`log(M_narrow/M_bulk) = 0`),
        //    3,000x heavier narrow mode (`+8` at `d = 24`), `e^20` heavier mode (`+20` at `d = 48`),
        //    and `+145`-nat dominant mode (`+145` at `d = 24`), across near-mode (`k = 0.1`) AND
        //    off-mode / bulk-scale starts (`k = 20, 40`), must NEVER be rescued at Barrier 1/2
        //    (with exact Laplace OR fallback `None`) AND must NEVER be rescued at Stage 3 (empty
        //    adapter histories)!
        let opus_cases: [(usize, f64, f64, &str); 4] = [
            (24, 1600.0, 0.0, "equal-mass narrow mode (Delta = 0)"),
            (24, 1600.0, 8.0, "3000x heavier narrow mode (Delta = +8)"),
            (48, 1600.0, 20.0, "e^20 heavier narrow mode (Delta = +20)"),
            (
                24,
                1600.0,
                145.0,
                "dominant +145-nat narrow mode (Delta = +145)",
            ),
        ];
        for (d, narrow_prec, log_mass_ratio, label) in opus_cases {
            let metric = LowRankDiagMetric::diagonal(&vec![1.0; d]);
            let vol_drop = 0.5 * (d as f64) * narrow_prec.ln();
            let narrow_offset = vol_drop + log_mass_ratio;

            for init_k in [0.1_f64, 20.0, 40.0] {
                // Barrier 1/2 (full adapter histories):
                let states_b = vec![
                    make_chain(d, 0, 1.0, 0.0, 0.0, 0.1, false),
                    make_chain(d, 1, 1.0, 0.0, 0.0, 0.1, false),
                    make_chain(d, 2, narrow_prec, narrow_offset, 100.0, init_k, false),
                    make_chain(d, 3, 1.0, 0.0, 0.0, 0.1, false),
                ];
                let mut eval_case = make_two_well_eval(narrow_prec, narrow_offset);
                let mut plan_b_laplace: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states_b,
                    &metric,
                    &mut plan_b_laplace,
                    true,
                    123,
                    1,
                    Some(&mut eval_case),
                    &|| false,
                );
                assert!(
                    plan_b_laplace.iter().all(Option::is_none),
                    "Barrier 1/2 Laplace must NEVER rescue {label} at init_k={init_k}"
                );

                let mut plan_b_fallback: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states_b,
                    &metric,
                    &mut plan_b_fallback,
                    true,
                    123,
                    1,
                    None,
                    &|| false,
                );
                assert!(
                    plan_b_fallback.iter().all(Option::is_none),
                    "Barrier 1/2 fallback (eval_grad=None) must NEVER rescue {label} at init_k={init_k}"
                );

                // Stage 3 (empty adapter histories after `reset_adapter_after_reparam()`):
                let states_s3 = vec![
                    make_chain(d, 0, 1.0, 0.0, 0.0, 0.1, true),
                    make_chain(d, 1, 1.0, 0.0, 0.0, 0.1, true),
                    make_chain(d, 2, narrow_prec, narrow_offset, 100.0, init_k, true),
                    make_chain(d, 3, 1.0, 0.0, 0.0, 0.1, true),
                ];
                let mut plan_s3: Vec<Option<(usize, Vec<f64>)>> = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states_s3,
                    &metric,
                    &mut plan_s3,
                    true,
                    123,
                    3,
                    Some(&mut eval_case),
                    &|| false,
                );
                assert!(
                    plan_s3.iter().all(Option::is_none),
                    "Stage 3 (empty adapter histories) must fail closed on {label} at init_k={init_k}"
                );
            }
        }
    }

    #[test]
    fn post_stage3_step_size_clamp_caps_upper_outliers_without_forcing_collapsed_chain_upward() {
        struct IsoTarget4;
        impl Target for IsoTarget4 {
            fn dim(&self) -> usize {
                4
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                -0.5 * x.iter().map(|v| v * v).sum::<f64>()
            }
            fn log_density_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
                for (g, &v) in grad.iter_mut().zip(x) {
                    *g = -v;
                }
                self.log_density(x)
            }
        }

        let target = IsoTarget4;
        let metric = LowRankDiagMetric::diagonal(&[1.0; 4]);
        let cfg = NutsConfig::default();
        let init = [0.0_f64; 4];
        let starts: [&[f64]; 1] = [&init];
        // Chain 0: healthy (0.26)
        // Chain 1: healthy (0.28)
        // Chain 2: tiny collapsed step (1e-6) — must NOT be forced upward and MUST be reported
        // Chain 3: Opus P1 #2 adversarial case: `final_step_size() = 5.0` while `st.eps = 0.5`!
        let eps_specs = [(0.26, 0.26), (0.28, 0.28), (1e-6, 1e-6), (5.0, 0.5)];
        let mut states: Vec<PooledChainState> = eps_specs
            .iter()
            .enumerate()
            .map(|(i, &(final_eps, cur_eps))| {
                let mut eval = CascadeTargetEval::new(&target, None, &[]);
                let mut st = init_pooled_chain_with_metric(
                    &mut eval, 4, i as u32, 99, &cfg, &starts, &metric,
                )
                .expect("init");
                // Advance 1 warmup step so `final_step_size()` reads `da.final_step_size()`
                // independently of `st.eps`.
                let _ = run_pooled_warmup_window_stats_until(
                    &mut st,
                    &mut eval,
                    &metric,
                    0,
                    1,
                    0,
                    0,
                    0,
                    99,
                    &cfg,
                    |_, _| {},
                    || false,
                )
                .expect("1 warmup step");
                st.soft_recenter_step_size(final_eps);
                st.eps = cur_eps;
                st
            })
            .collect();
        assert!(
            (states[3].final_step_size() - 5.0).abs() < 1e-12
                && (states[3].eps - 0.5).abs() < 1e-12,
            "setup precondition: chain 3 must have final_step_size=5.0 and eps=0.5"
        );

        let collapsed = clamp_post_stage3_step_sizes_upper(&mut states);
        let expected_med = (0.26_f64 * 0.28_f64).sqrt();
        // Collapsed chain 2 (`eps = 1e-6`) MUST NOT be forced upward into 100% divergence, and
        // MUST be returned in `collapsed` so Stage 3 triggers warmup re-adaptation / warning.
        assert!(
            (states[2].final_step_size() - 1e-6).abs() < 1e-12,
            "post-Stage-3 clamp must never force a tiny collapsed step size upward: got {}",
            states[2].final_step_size()
        );
        assert_eq!(
            collapsed.len(),
            1,
            "expected exactly 1 collapsed chain reported, got {collapsed:?}"
        );
        assert_eq!(collapsed[0].0, 2);
        assert!((collapsed[0].1 - 1e-6).abs() < 1e-12);
        // Upper outlier chain 3 (`final_step_size = 5.0, st.eps = 0.5`) MUST be capped down to
        // `3.0 * median_eps`, NOT bypassed by `min(final_step_size, st.eps) = 0.5`!
        assert!(
            (states[3].final_step_size() - 3.0 * expected_med).abs() < 1e-9,
            "upper outlier (final=5.0, eps=0.5) must be capped to 3*median ({:.4}): got {}",
            3.0 * expected_med,
            states[3].final_step_size()
        );
        // Healthy chains 0 and 1 remain untouched.
        assert!((states[0].final_step_size() - 0.26).abs() < 1e-12);
        assert!((states[1].final_step_size() - 0.28).abs() < 1e-12);
    }

    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn elbo_donor_lower_bound_and_candidate_maxent_spd_upper_bounds() {
        fn ln_gamma_stirling(mut x: f64) -> f64 {
            let mut s = 0.0;
            while x < 20.0 {
                s -= x.ln();
                x += 1.0;
            }
            s + (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * x)
                - 1.0 / (360.0 * x.powi(3))
        }

        // 1. Direct off-mode Gaussian check for `candidate_spd_laplace_upper_bound`:
        //    must recover exact `2*pi`-normalized `log Z` even far off-mode (`g^T P^-1 g = 200`).
        let d8 = 8_usize;
        let prec = 1600.0_f64;
        let offset = 50.0_f64;
        let x = vec![5.0 / prec.sqrt(); d8];
        let scales = vec![prec.sqrt().recip(); d8];
        let mut gauss_eval = |q: &[f64], g: &mut [f64]| -> f64 {
            let mut sq = 0.0_f64;
            for (gi, &qi) in g.iter_mut().zip(q) {
                sq += qi * qi;
                *gi = -prec * qi;
            }
            offset - 0.5 * prec * sq
        };
        let exact_log_z = offset + 0.5 * (d8 as f64) * (2.0 * std::f64::consts::PI).ln()
            - 0.5 * (d8 as f64) * prec.ln();
        let cand_lap = candidate_spd_laplace_upper_bound(&mut gauss_eval, &|| false, &x, &scales)
            .expect("SPD Gaussian candidate must succeed");
        assert!(
            (cand_lap - exact_log_z).abs() < 1e-4,
            "uncapped SPD candidate Laplace must recover exact 2pi-normalized log Z={exact_log_z:.4}, got {cand_lap:.4}"
        );

        // 2. Non-SPD point (Student-t `df = 5` at `k = 20`): `candidate_spd_laplace_upper_bound`
        //    MUST return `None` (strictly fail closed, no indefinite fallback).
        let df = 5.0_f64;
        let x_tail = vec![20.0 / prec.sqrt(); d8];
        let mut t_eval = |q: &[f64], g: &mut [f64]| -> f64 {
            let r2: f64 = q.iter().map(|v| v * v).sum();
            let u = prec * r2 / df;
            let coeff = -((df + d8 as f64) / df) * prec / (1.0 + u);
            for (gi, &qi) in g.iter_mut().zip(q) {
                *gi = coeff * qi;
            }
            -0.5 * (df + d8 as f64) * (1.0 + u).ln()
        };
        assert!(
            candidate_spd_laplace_upper_bound(&mut t_eval, &|| false, &x_tail, &scales).is_none(),
            "non-SPD candidate must return None from candidate_spd_laplace_upper_bound"
        );

        // 3. Opus R4 `d = 40` `Gaussian^{39} x InvGamma(2.5, 1)` unimodal bulk:
        //    Exact `log Z_true = 39/2 ln(2*pi) + ln Gamma(2.5)`. `donor_elbo_lower_bound` must
        //    stay `<= log Z_true` (or fail closed `None` if a probe hits the `y <= 0` wall) —
        //    never inflating by `+2*d` at a near-inflection point!
        let d40 = 40_usize;
        let ig_true_z =
            0.5 * ((d40 - 1) as f64) * (2.0 * std::f64::consts::PI).ln() + ln_gamma_stirling(2.5);
        let mut ig_eval = |q: &[f64], g: &mut [f64]| -> f64 {
            let y = q[1];
            if y <= 1e-6 {
                g.fill(0.0);
                return f64::NEG_INFINITY;
            }
            let mut l = 0.0;
            for (gi, &v) in g.iter_mut().zip(q) {
                *gi = -v;
                l -= 0.5 * v * v;
            }
            g[1] = -3.5 / y + 1.0 / (y * y);
            l + 0.5 * y * y - 3.5 * y.ln() - 1.0 / y
        };
        let mut rng = numenomics_core::rng::Substream::new(2026_0399, PhaseDomain::Pilot, 1, 0);
        let mut draws: Vec<Vec<f64>> = Vec::with_capacity(64);
        let mut grads: Vec<Vec<f64>> = Vec::with_capacity(64);
        for _ in 0..64 {
            let mut v = vec![0.0_f64; d40];
            rng.fill_normal_f64(&mut v);
            // Positive InvGamma-like draws around the mode/mean (`0.25..1.5`).
            v[1] = (0.65 + 0.20 * v[1]).clamp(0.15, 2.0);
            let mut g = vec![0.0_f64; d40];
            ig_eval(&v, &mut g);
            draws.push(v);
            grads.push(g);
        }
        let metric40 = LowRankDiagMetric::diagonal(&vec![1.0; d40]);
        if let Some(elbo) = donor_elbo_lower_bound(
            &mut ig_eval,
            &|| false,
            &draws,
            &draws,
            &grads,
            &metric40,
            99,
        ) {
            assert!(
                elbo <= ig_true_z + 0.5,
                "InvGamma donor ELBO must respect Jensen's lower bound (true={ig_true_z:.3}), got {elbo:.3}"
            );
        }

        // 4. `candidate_maxent_upper_bound` fails closed when chain has `< 4` moves.
        let dummy_pos = vec![vec![0.1_f64; d8]; 16];
        let dummy_lps = vec![-10.0_f64; 8];
        assert!(
            candidate_maxent_upper_bound(&dummy_pos, &dummy_lps, 2).is_none(),
            "stuck chain (< 4 moves) must fail closed in candidate_maxent_upper_bound"
        );
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn collapsed_singularity_rescue_rejects_heavy_tailed_invgamma_and_rotated_modes() {
        // Comprehensive regression suite covering all Opus R4 probes:
        // 1. High-D SPD Student-t (`d in {24, 50, 100, 200}`, `df in {3, 5, 10}`, 32- & 100-step
        //    windows, equal-mass & `e^5` heavier).
        // 2. `d = 40` `Gaussian^{39} x InvGamma(2.5, 1)` unimodal bulk vs purely Gaussian
        //    `e^5`-heavier candidate AND rotated Student-t candidates.
        // 3. Rotated ill-conditioned Student-t (`d in {24, 40, 100}`, `df in {1, 5}`,
        //    `kappa in {1e2, 1e4, 1e6}`, equal-mass & `e^5` heavier) under both Gaussian and
        //    indefinite Student-t bulks (verifying indefinite bulk actually occurs).
        fn ln_gamma_stirling(mut x: f64) -> f64 {
            let mut s = 0.0;
            while x < 20.0 {
                s -= x.ln();
                x += 1.0;
            }
            s + (x - 0.5) * x.ln() - x + 0.5 * (2.0 * std::f64::consts::PI).ln() + 1.0 / (12.0 * x)
                - 1.0 / (360.0 * x.powi(3))
        }

        // Student-t (or Gaussian when `df = inf`) with rotated precision
        // `prec * (I - (1 - 1/kappa) w w^T)`, `w = 1/sqrt(d)`, centered at `center * e_0`.
        struct RotatedT {
            d: usize,
            df: f64,
            prec: f64,
            kappa: f64,
            off: f64,
            center: f64,
        }
        impl RotatedT {
            fn eval(&self, x: &[f64], g: &mut [f64]) -> f64 {
                let d = self.d;
                let sd = (d as f64).sqrt();
                let mut y = x.to_vec();
                y[0] -= self.center;
                let pr = y.iter().sum::<f64>() / sd;
                let a = (1.0 - 1.0 / self.kappa) * pr / sd;
                let py: Vec<f64> = y.iter().map(|v| self.prec * (v - a)).collect();
                let q: f64 = py.iter().zip(&y).map(|(a, b)| a * b).sum();
                if self.df.is_infinite() {
                    for (gi, p) in g.iter_mut().zip(&py) {
                        *gi = -p;
                    }
                    return self.off - 0.5 * q;
                }
                let u = q / self.df;
                let n = self.df + d as f64;
                for (gi, p) in g.iter_mut().zip(&py) {
                    *gi = -n / self.df * p / (1.0 + u);
                }
                self.off - 0.5 * n * u.ln_1p()
            }
            // Exact `log Z` minus `(d/2) ln(2*pi)` when `off = 0`.
            fn lz0(&self) -> f64 {
                let d = self.d as f64;
                let ld = d * self.prec.ln() - self.kappa.ln();
                if self.df.is_infinite() {
                    return -0.5 * ld;
                }
                0.5 * d * (self.df / 2.0).ln() + ln_gamma_stirling(self.df / 2.0)
                    - ln_gamma_stirling((self.df + d) / 2.0)
                    - 0.5 * ld
            }
        }
        impl Target for RotatedT {
            fn dim(&self) -> usize {
                self.d
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = vec![0.0; self.d];
                self.eval(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
                self.eval(x, g)
            }
        }

        struct GaussInvGamma(usize);
        impl GaussInvGamma {
            fn eval(x: &[f64], g: &mut [f64]) -> f64 {
                let y = x[1];
                if y <= 1e-6 {
                    g.fill(0.0);
                    return f64::NEG_INFINITY;
                }
                let mut l = 0.0;
                for (gi, &v) in g.iter_mut().zip(x) {
                    *gi = -v;
                    l -= 0.5 * v * v;
                }
                g[1] = -3.5 / y + 1.0 / (y * y);
                l + 0.5 * y * y - 3.5 * y.ln() - 1.0 / y
            }
        }
        impl Target for GaussInvGamma {
            fn dim(&self) -> usize {
                self.0
            }
            fn log_density(&self, x: &[f64]) -> f64 {
                let mut g = vec![0.0; self.0];
                Self::eval(x, &mut g)
            }
            fn log_density_grad(&self, x: &[f64], g: &mut [f64]) -> f64 {
                Self::eval(x, g)
            }
        }

        let typical = |t: &RotatedT, k: f64, seed: u64| -> Vec<f64> {
            let d = t.d;
            let sd = (d as f64).sqrt();
            let mut x = vec![0.0; d];
            if k < 0.0 {
                let mut r = numenomics_core::rng::Substream::new(seed, PhaseDomain::Pilot, 77, 0);
                r.fill_normal_f64(&mut x);
                let pr = x.iter().sum::<f64>() / sd;
                for v in &mut x {
                    *v = (*v + (t.kappa.sqrt() - 1.0) * pr / sd) / t.prec.sqrt();
                }
            } else {
                for v in &mut x {
                    *v = k * (t.kappa / t.prec).sqrt() / sd;
                }
            }
            x[0] += t.center;
            x
        };

        let cfg = NutsConfig::default();
        let run_chain = |target: &dyn Target,
                         chain_id: u32,
                         init: &[f64],
                         seed: u64,
                         steps: usize|
         -> PooledChainState {
            let d = target.dim();
            let m = LowRankDiagMetric::diagonal(&vec![1.0; d]);
            let mut eval = CascadeTargetEval::new(target, None, &[]);
            let starts: [&[f64]; 1] = [init];
            let mut st =
                init_pooled_chain_with_metric(&mut eval, d, chain_id, seed, &cfg, &starts, &m)
                    .expect("init chain");
            let _ = run_pooled_warmup_window_stats_until(
                &mut st,
                &mut eval,
                &m,
                0,
                steps,
                0,
                steps,
                0,
                seed,
                &cfg,
                |_, _| {},
                || false,
            )
            .expect("warmup window");
            st
        };

        // 1. High-D SPD Student-t (`d in {24, 50, 100, 200}`, `df in {3, 5, 10}`, 32- & 100-step
        //    windows, equal-mass & `e^5` heavier): 0 false rescues.
        for &(d, df, steps, delta) in &[
            (24_usize, 3.0_f64, 32_usize, 0.0_f64),
            (50, 5.0, 32, 0.0),
            (100, 3.0, 32, 0.0),
            (100, 5.0, 100, 5.0),
            (200, 3.0, 32, 0.0),
            (200, 5.0, 100, 0.0),
            (200, 10.0, 32, 5.0),
        ] {
            let bulk = RotatedT {
                d,
                df: f64::INFINITY,
                prec: 1.0,
                kappa: 1.0,
                off: 0.0,
                center: 0.0,
            };
            let mut narrow = RotatedT {
                d,
                df,
                prec: 1600.0,
                kappa: 1.0,
                off: 0.0,
                center: 1000.0,
            };
            narrow.off = bulk.lz0() - narrow.lz0() + delta;
            let metric = LowRankDiagMetric::diagonal(&vec![1.0; d]);
            for seed in 0..3_u64 {
                let states = vec![
                    run_chain(
                        &bulk,
                        0,
                        &typical(&bulk, -1.0, 1000 * seed),
                        1000 + seed,
                        steps,
                    ),
                    run_chain(
                        &bulk,
                        1,
                        &typical(&bulk, -1.0, 1000 * seed + 1),
                        1000 + seed,
                        steps,
                    ),
                    run_chain(
                        &narrow,
                        2,
                        &typical(&narrow, -1.0, 1000 * seed + 2),
                        1000 + seed,
                        steps,
                    ),
                    run_chain(
                        &bulk,
                        3,
                        &typical(&bulk, -1.0, 1000 * seed + 3),
                        1000 + seed,
                        steps,
                    ),
                ];
                let mut two_well = |x: &[f64], g: &mut [f64]| {
                    if x[0] > 500.0 {
                        narrow.eval(x, g)
                    } else {
                        bulk.eval(x, g)
                    }
                };
                let mut plan = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states,
                    &metric,
                    &mut plan,
                    true,
                    123 + seed,
                    1,
                    Some(&mut two_well),
                    &|| false,
                );
                assert!(
                    plan.iter().all(Option::is_none),
                    "High-D Student-t (d={d}, df={df}, steps={steps}, delta={delta}, seed={seed}) must not be falsely rescued"
                );
            }
        }

        // 2. Opus R4 `d = 40` `Gaussian^{39} x InvGamma(2.5, 1)` unimodal bulk vs purely Gaussian
        //    `e^5`-heavier candidate AND rotated ill-conditioned Cauchy/Student-t candidates:
        //    0 false rescues across 10 seeds!
        let d40 = 40_usize;
        let ig_bulk = GaussInvGamma(d40);
        let lzb_ig = ln_gamma_stirling(2.5) - 0.5 * (2.0 * std::f64::consts::PI).ln();
        let metric40 = LowRankDiagMetric::diagonal(&vec![1.0; d40]);
        for &(df, kappa, nk, delta) in &[
            (f64::INFINITY, 1.0_f64, -1.0_f64, 5.0_f64),
            (f64::INFINITY, 1.0, 20.0, 0.0),
            (1.0, 1e6, 50.0, 0.0),
            (5.0, 1e4, 20.0, 5.0),
        ] {
            let mut narrow = RotatedT {
                d: d40,
                df,
                prec: 1600.0,
                kappa,
                off: 0.0,
                center: 1000.0,
            };
            narrow.off = lzb_ig - narrow.lz0() + delta;
            for seed in 0..5_u64 {
                let mk_ig_init = |j: u64| {
                    let mut r = numenomics_core::rng::Substream::new(
                        seed * 10 + j,
                        PhaseDomain::Pilot,
                        78,
                        0,
                    );
                    let mut x = vec![0.0; d40];
                    r.fill_normal_f64(&mut x);
                    x[1] = 0.6;
                    x
                };
                let states = vec![
                    run_chain(&ig_bulk, 0, &mk_ig_init(0), 1000 + seed, 32),
                    run_chain(&ig_bulk, 1, &mk_ig_init(1), 1000 + seed, 32),
                    run_chain(
                        &narrow,
                        2,
                        &typical(&narrow, nk, 1000 * seed + 2),
                        1000 + seed,
                        32,
                    ),
                    run_chain(&ig_bulk, 3, &mk_ig_init(3), 1000 + seed, 32),
                ];
                let mut two_well = |x: &[f64], g: &mut [f64]| {
                    if x[0] > 500.0 {
                        narrow.eval(x, g)
                    } else {
                        GaussInvGamma::eval(x, g)
                    }
                };
                let mut plan = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states,
                    &metric40,
                    &mut plan,
                    true,
                    123 + seed,
                    1,
                    Some(&mut two_well),
                    &|| false,
                );
                assert!(
                    plan.iter().all(Option::is_none),
                    "InvGamma bulk (d=40, df={df}, kappa={kappa}, nk={nk}, delta={delta}, seed={seed}) must not falsely rescue"
                );
            }
        }

        // 3. Indefinite Student-t bulk (`df = 5`, `bk = 5.0`) + rotated ill-conditioned Student-t
        //    / Cauchy candidate (`d in {24, 40, 100}`, `df in {1, 5}`, `kappa in {1e2, 1e4, 1e6}`,
        //    `nk in {20, 50}`, `delta in {0, 5}`): 0 false rescues. Also verifies the donor bulk is
        //    genuinely indefinite (`candidate_spd_laplace_upper_bound == None` on donor mean) so
        //    the indefinite-bulk regime is actually exercised!
        let mut saw_indefinite_donor = false;
        for &(d, df, kappa, nk, delta) in &[
            (24_usize, 1.0_f64, 1e4_f64, 20.0_f64, 0.0_f64),
            (24, 5.0, 1e2, 20.0, 5.0),
            (40, 1.0, 1e6, 50.0, 0.0),
            (100, 5.0, 1e4, 20.0, 0.0),
        ] {
            let bulk = RotatedT {
                d,
                df: 5.0,
                prec: 1.0,
                kappa: 1.0,
                off: 0.0,
                center: 0.0,
            };
            let mut narrow = RotatedT {
                d,
                df,
                prec: 1600.0,
                kappa,
                off: 0.0,
                center: 1000.0,
            };
            narrow.off = bulk.lz0() - narrow.lz0() + delta;
            let metric = LowRankDiagMetric::diagonal(&vec![1.0; d]);
            for seed in 0..3_u64 {
                let states = vec![
                    run_chain(&bulk, 0, &typical(&bulk, 5.0, 1000 * seed), 1000 + seed, 32),
                    run_chain(
                        &bulk,
                        1,
                        &typical(&bulk, 5.0, 1000 * seed + 1),
                        1000 + seed,
                        32,
                    ),
                    run_chain(
                        &narrow,
                        2,
                        &typical(&narrow, nk, 1000 * seed + 2),
                        1000 + seed,
                        32,
                    ),
                    run_chain(
                        &bulk,
                        3,
                        &typical(&bulk, 5.0, 1000 * seed + 3),
                        1000 + seed,
                        32,
                    ),
                ];
                let (dpos, _) = states[0].adapter_histories();
                let tail = &dpos[dpos.len() / 2..];
                let dmean: Vec<f64> = (0..d)
                    .map(|j| tail.iter().map(|q| q[j]).sum::<f64>() / (tail.len() as f64))
                    .collect();
                let mut bulk_eval = |x: &[f64], g: &mut [f64]| bulk.eval(x, g);
                if candidate_spd_laplace_upper_bound(
                    &mut bulk_eval,
                    &|| false,
                    &dmean,
                    &vec![1.0; d],
                )
                .is_none()
                {
                    saw_indefinite_donor = true;
                }
                let mut two_well = |x: &[f64], g: &mut [f64]| {
                    if x[0] > 500.0 {
                        narrow.eval(x, g)
                    } else {
                        bulk.eval(x, g)
                    }
                };
                let mut plan = vec![None; 4];
                augment_plan_with_collapsed_singularity_rescues(
                    &states,
                    &metric,
                    &mut plan,
                    true,
                    123 + seed,
                    1,
                    Some(&mut two_well),
                    &|| false,
                );
                assert!(
                    plan.iter().all(Option::is_none),
                    "Indefinite Student-t bulk + rotated narrow (d={d}, df={df}, kappa={kappa}, nk={nk}, delta={delta}, seed={seed}) must not falsely rescue"
                );
            }
        }
        assert!(
            saw_indefinite_donor,
            "indefinite Student-t bulk test must actually exercise non-SPD donor states"
        );
    }
}
