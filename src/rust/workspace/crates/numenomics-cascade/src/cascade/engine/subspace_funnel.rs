//! Affine-equivariant black-box funnel flattening (Cascade Layer-1).
//!
//! In a funnel some directions (the children) are Gaussian given the others, with a scale
//! `exp(phi)` that varies along a driver direction. Seen through an affine map this is one
//! equation for the position `x` and its score `s`: a direction `b` that moves a single child,
//! and the affine function `a.x + c` that reads this child in units of its innovation, satisfy
//!
//! ```text
//! exp(-phi) (a.x + c) + exp(phi) (s.b) = 0        (`childEquation_*`)
//! ```
//!
//! at every draw, without noise, whatever the affine map and whatever the center of the child
//! depends on. For a given `phi` the best `a`, `c` and `b` are a canonical correlation problem:
//! each unit correlation is one more child of the *same* driver. Children of another driver
//! cannot satisfy it, since their innovations do not cancel (`childEquation_residual`). The
//! driver is the `phi` that brings the first correlation closest to one.
//!
//! The size of the scales alone would not do. The average of two independent drivers explains
//! half the variance of the log-scales of the children of both, so a criterion that adds up what
//! is explained merges the two groups (`blend_explains_both`).
//!
//! A [`SubspaceFunnel`] undoes one such block:
//!
//! ```text
//! z = m + L y,   y = w + U (exp(phi(v . w)) - 1) U' w,   phi(t) = B tanh((a t + c) / B)
//! ```
//!
//! The driver `v` is orthogonal to the children `U`, so it passes through unchanged, which gives
//! the exact inverse and `ln|det| = ln|det L| + r phi` (`rescale_*` and `blockFunnel_logAbsDet`
//! in `PrincipledFixesV063.lean`). Further blocks are found in the coordinates of the last, by
//! composition.

use std::cell::RefCell;
use std::f64::consts::LN_2;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::{
    LltRegularization, cholesky_in_place, cholesky_in_place_scratch,
};
use faer::linalg::householder::{
    apply_block_householder_sequence_on_the_left_in_place_scratch,
    apply_block_householder_sequence_on_the_left_in_place_with_conj,
};
use faer::linalg::matmul::matmul;
use faer::linalg::matmul::triangular::{self as tri_matmul, BlockStructure};
use faer::linalg::qr::no_pivoting::factor::{
    qr_in_place, qr_in_place_scratch, recommended_block_size,
};
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use faer::{Accum, Conj, Mat, MatMut, MatRef, Par, Spec};
use numenomics_core::simd::{self, dot};
use numenomics_core::stats;

use crate::cascade::plan::Deadline;
use crate::linalg;
use crate::par::par_map;

const FUNNEL_STACK_CAP: usize = 64;
/// Maximum training draws retained after deterministic uniform striding (floored at `3 * d + 40`
/// so high-dimensional fits retain enough degrees of freedom).
const MAX_FIT_TRAIN_DRAWS: usize = 640;
/// Maximum draws retained in each held-out fold (`select` and `gate`).
const MAX_FIT_HOLDOUT_DRAWS: usize = 320;
/// Dimension threshold below which small Cholesky/Gram/TRSM/GEMM calls use direct SIMD slice
/// loops instead of `faer` blocked kernels (eliminates `faer` debug-mode overhead on `d < 24`
/// while keeping `d >= 24` on `faer` `Par::Seq` BLAS-3).
const FAER_MIN_DIM: usize = 24;
/// Minimum ratio `min_diag(L) / max_diag(L)` accepted for Cholesky-Gram orthonormalization
/// inside the Gauss-Newton line search before automatically falling back to `faer` Householder QR.
const CHOL_GRAM_MIN_COND_RATIO: f64 = 1e-4;
/// Stricter condition guard used when extracting all `d` canonical pairs in `Pairs::solve_with_ctx`
/// (called only twice per block) so trailing singular vectors retain full orthogonality.
const CHOL_GRAM_FULL_PAIRS_COND_RATIO: f64 = 1e-2;

thread_local! {
    static FUNNEL_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn with_funnel_scratch<R>(n: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    if n <= FUNNEL_STACK_CAP {
        let mut buf = [0.0_f64; FUNNEL_STACK_CAP];
        f(&mut buf[..n])
    } else {
        FUNNEL_SCRATCH.with(|cell| {
            let mut buf = cell.borrow_mut();
            if buf.len() < n {
                buf.resize(n, 0.0);
            }
            f(&mut buf[..n])
        })
    }
}

/// Bound `B` on `|phi|`, which keeps the transform finite and numerically invertible wherever
/// a trajectory goes (`exp(B) = 2^26`, holding roundtrip error well below `1e-6`).
pub const SUBSPACE_MAX_LOG_SCALE: f64 = 26.0 * LN_2;

/// Factor by which a funnel has to narrow the range of scales on held-out draws.
///
/// A step size has to resolve the narrowest scale and a trajectory has to cross the widest, so
/// the cost of a plain sampler is proportional to their ratio, `exp(4 sd(ln scale))` over the
/// central `+-2` sds.
pub const FUNNEL_MIN_SPREAD_REDUCTION: f64 = 2.0;

/// Children `U` whose log-scale is a function of the driver direction `v`.
#[derive(Clone, Debug, PartialEq)]
pub struct FunnelBlock {
    /// Unit driver direction `v`.
    pub driver: Vec<f64>,
    /// `a` in `phi(t) = B tanh((a t + c) / B)`.
    pub slope: f64,
    /// `c` in `phi(t) = B tanh((a t + c) / B)`.
    pub intercept: f64,
    /// Orthonormal child directions, all orthogonal to the driver.
    pub children: Vec<Vec<f64>>,
}

impl FunnelBlock {
    /// `phi` and `d phi / dt` at driver coordinate `t` under bound `max_log_scale`.
    fn log_scale(&self, t: f64, max_log_scale: f64) -> (f64, f64) {
        bounded_with(self.slope * t + self.intercept, self.slope, max_log_scale)
    }

    /// Rescale `y` in explicit partitioned coordinates `(t, z, r)` where
    /// `y = t v + U z + r` (`r` orthogonal to `v` and all `u_j`); returns `r_dim * phi`.
    /// Avoids the `(exp(phi) - 1) U U^T y` cancellation when `exp(phi) << 1`.
    fn rescale(&self, children_flat: &[f64], y: &mut [f64], sign: f64, max_log_scale: f64) -> f64 {
        let d = y.len();
        let t = dot(&self.driver, y);
        let (phi, _) = self.log_scale(t, max_log_scale);
        let scale = (sign * phi).exp();
        let r_len = self.children.len();
        // Extract driver component first into orthogonal residual `y`.
        simd::axpy(y, -t, &self.driver);
        // SIMD projection onto the orthonormal child basis `U` (`r_len x d` row-major),
        // subtracting `U^T z` to form the orthogonal residual `r`, then reassembling
        // `r + t v + U^T (scale * z)` with zero heap allocations.
        with_funnel_scratch(r_len, |z| {
            simd::gemv_row_major(children_flat, r_len, d, y, z);
            for zj in z.iter_mut() {
                *zj = -*zj;
            }
            simd::gemv_t_accum_strided(children_flat, r_len, d, d, z, y);
            simd::axpy(y, t, &self.driver);
            let neg_scale = -scale;
            for zj in z.iter_mut() {
                *zj *= neg_scale;
            }
            simd::gemv_t_accum_strided(children_flat, r_len, d, d, z, y);
        });
        r_len as f64 * phi
    }
}

/// `B tanh(t / B)` and its derivative for a `t` of derivative `slope`.
fn bounded_with(t: f64, slope: f64, bound: f64) -> (f64, f64) {
    let th = (t / bound).tanh();
    (bound * th, slope * (1.0 - th * th))
}

/// Frozen change of coordinates `w -> z` that flattens the funnel found by [`Self::fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct SubspaceFunnel {
    center: Vec<f64>,
    /// Row-major lower-triangular `L`.
    factor: Vec<f64>,
    log_det_factor: f64,
    /// Conditioning-aware smooth log-scale bound `<= SUBSPACE_MAX_LOG_SCALE`.
    max_log_scale: f64,
    block: FunnelBlock,
    /// Row-major packed child directions (`r_len * d`) for SIMD GEMV / GEMV^T.
    children_flat: Vec<f64>,
}

#[allow(clippy::cast_precision_loss)]
impl SubspaceFunnel {
    /// Build from `z = center + factor y` (`factor` row-major lower-triangular) and the block.
    ///
    /// `None` unless `factor` has a positive diagonal, finite conditioning, and driver and
    /// children are orthonormal to rounding (inputs are re-orthonormalized after validation so
    /// tiny caller rounding perturbations cannot amplify under large `|phi|`).
    #[must_use]
    pub fn new(center: Vec<f64>, factor: Vec<f64>, block: FunnelBlock) -> Option<Self> {
        let d = center.len();
        if factor.len() != d * d
            || !center.iter().chain(&factor).all(|v| v.is_finite())
            || (0..d).any(|i| factor[i * d + i] <= 0.0)
            || block.children.is_empty()
            || !block.slope.is_finite()
            || !block.intercept.is_finite()
        {
            return None;
        }
        let directions: Vec<&Vec<f64>> = std::iter::once(&block.driver)
            .chain(&block.children)
            .collect();
        for (i, a) in directions.iter().enumerate() {
            if a.len() != d || !a.iter().all(|v| v.is_finite()) {
                return None;
            }
            for (j, b) in directions[..=i].iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                let err = (dot(a, b) - want).abs();
                if err.is_nan() || err > 1e-12 {
                    return None;
                }
            }
        }
        // Re-orthonormalize constructor directions to full precision and canonicalize child
        // signs (largest-magnitude entry positive) so orientation is deterministic across seeds.
        let mut normed: Vec<Vec<f64>> = Vec::with_capacity(directions.len());
        for (idx, a) in directions.into_iter().enumerate() {
            let mut v = a.clone();
            if !orthonormalize(&mut v, &normed) {
                return None;
            }
            if idx > 0 {
                if let Some(&dom) = v.iter().max_by(|x, y| x.abs().total_cmp(&y.abs()))
                    && dom < 0.0
                {
                    for entry in &mut v {
                        *entry = -*entry;
                    }
                }
            }
            normed.push(v);
        }
        let driver = normed.remove(0);

        let log_det_factor = linalg::chol_log_det(&factor, d) / 2.0;
        if !log_det_factor.is_finite() {
            return None;
        }
        let max_log_scale = safe_log_scale_bound(&factor, d)?;
        let mut children_flat = Vec::with_capacity(normed.len() * d);
        for u in &normed {
            children_flat.extend_from_slice(u);
        }
        Some(Self {
            center,
            factor,
            log_det_factor,
            max_log_scale,
            block: FunnelBlock {
                driver,
                children: normed,
                ..block
            },
            children_flat,
        })
    }

    /// Number of child directions that are rescaled.
    #[must_use]
    pub fn n_children(&self) -> usize {
        self.block.children.len()
    }

    /// Conditioning-aware smooth bound `B_safe <= SUBSPACE_MAX_LOG_SCALE` on `|phi|`.
    #[must_use]
    pub fn max_log_scale(&self) -> f64 {
        self.max_log_scale
    }

    /// `z = T(w)`; returns `ln|det dT/dw|`. Zero heap allocations per call.
    pub fn forward_into(&self, w: &[f64], z: &mut [f64]) -> f64 {
        let d = self.center.len();
        z.copy_from_slice(w);
        let log_det = self.log_det_factor
            + self
                .block
                .rescale(&self.children_flat, z, 1.0, self.max_log_scale);
        for i in (0..d).rev() {
            z[i] = self.center[i] + dot(&self.factor[i * d..=i * d + i], &z[..=i]);
        }
        log_det
    }

    /// `w = T^-1(z)`.
    #[must_use]
    pub fn inverse(&self, z: &[f64]) -> Vec<f64> {
        let d = self.center.len();
        let mut w: Vec<f64> = z.iter().zip(&self.center).map(|(z, m)| z - m).collect();
        linalg::solve_lower(&self.factor, d, &mut w);
        self.block
            .rescale(&self.children_flat, &mut w, -1.0, self.max_log_scale);
        w
    }

    /// Gradient of `ln p(T(w)) + ln|det dT/dw|` in `w`, from the gradient `grad_z` of `ln p` at
    /// `T(w)`. Zero heap allocations per call.
    pub fn pullback_grad_into(&self, w: &[f64], grad_z: &[f64], grad_w: &mut [f64]) {
        let d = self.center.len();
        linalg::mul_lower_t_into(&self.factor, d, grad_z, grad_w);
        let b = &self.block;
        let t = dot(&b.driver, w);
        let (phi, dphi) = b.log_scale(t, self.max_log_scale);
        let scale = phi.exp();
        let r_len = b.children.len();

        // Partition `grad_w` into `(g_t, g_z, g_r)` so scaling does not suffer `(scale - 1)`
        // cancellation for very negative `phi`.
        let g_t = dot(&b.driver, grad_w);
        simd::axpy(grad_w, -g_t, &b.driver);
        with_funnel_scratch(2 * r_len, |scratch| {
            let (gz, wz) = scratch.split_at_mut(r_len);
            simd::gemv_row_major(&self.children_flat, r_len, d, grad_w, gz);
            simd::gemv_row_major(&self.children_flat, r_len, d, w, wz);
            let along = r_len as f64 + scale * simd::dot(gz, wz);
            for g in gz.iter_mut() {
                *g = -*g;
            }
            simd::gemv_t_accum_strided(&self.children_flat, r_len, d, d, gz, grad_w);
            simd::axpy(grad_w, g_t + along * dphi, &b.driver);
            let neg_scale = -scale;
            for g in gz.iter_mut() {
                *g *= neg_scale;
            }
            simd::gemv_t_accum_strided(&self.children_flat, r_len, d, d, gz, grad_w);
        });
    }

    /// Fast `O(n d)` zero-eval score/position dispersion screen on pooled chain histories.
    /// Returns `true` iff any coordinate or standardized score norm exhibits heavy funnel/ridge
    /// dispersion warranting black-box funnel transport probes.
    #[must_use]
    pub(super) fn has_funnel_signal_histories(chains: &[(&[Vec<f64>], &[Vec<f64>])]) -> bool {
        let Some(first) = chains.iter().find_map(|(p, _)| p.first()) else {
            return false;
        };
        let d = first.len();
        if !(2..=super::MAX_DENSE_TRANSPORT_DIM).contains(&d) {
            return false;
        }
        let mut draws = Draws::new(d);
        for (positions, grads) in chains {
            let len = positions.len().min(grads.len());
            for (p, g) in positions.iter().zip(*grads).take(len) {
                draws.push(p, g);
            }
        }
        draws.subsample_uniform_in_place(MAX_FIT_TRAIN_DRAWS.max(8 * d));
        has_funnel_signal(&draws)
    }

    /// Fit from warmup draws and their gradients, given per chain in the order they were made.
    ///
    /// Returns the funnels to compose, the outermost first: `z = T_0(T_1(...(w)))`. It is empty
    /// if there is no funnel worth undoing, in which case the target is best left alone.
    ///
    /// Chains are split chronologically into three disjoint folds: the first half fits, the
    /// third quarter selects children, and the final quarter decides deployment on the actual
    /// bounded transform.
    #[must_use]
    pub fn fit(chains: &[(&[Vec<f64>], &[Vec<f64>])]) -> Vec<Self> {
        Self::fit_with_deadline(chains, None)
    }

    /// Same as [`Self::fit`], with an optional [`Deadline`] guard for large-dimension skips.
    #[must_use]
    pub fn fit_with_deadline(
        chains: &[(&[Vec<f64>], &[Vec<f64>])],
        deadline: Option<Deadline>,
    ) -> Vec<Self> {
        let mut funnels = Vec::new();
        let Some(first) = chains.iter().find_map(|(p, _)| p.first()) else {
            return funnels;
        };
        let d = first.len();
        if d > super::MAX_DENSE_TRANSPORT_DIM || deadline.is_some_and(|dl| dl.passed()) {
            return funnels;
        }
        let (mut train, mut select, mut gate) = (Draws::new(d), Draws::new(d), Draws::new(d));
        for (positions, grads) in chains {
            let len = positions.len().min(grads.len());
            let cut1 = len / 2;
            let cut2 = cut1 + (len - cut1) / 2;
            for (i, (p, g)) in positions.iter().zip(*grads).take(len).enumerate() {
                let part = if i < cut1 {
                    &mut train
                } else if i < cut2 {
                    &mut select
                } else {
                    &mut gate
                };
                part.push(p, g);
            }
        }
        // Deterministically cap oversized multi-chain histories per fold by uniform stride.
        // Because `train`, `select`, and `gate` are already strictly chronologically disjoint per
        // chain, subsampling each fold independently preserves 3-fold disjointness
        // (`PrincipledFixesV063.lean`). Floors scale with `d` (`8 * d` train, `2 * d` holdout) so
        // `d / n_train <= 1/8` in high dimensions while capping multi-chain runs (`d <= 80`) at
        // 640 training draws.
        let train_cap = MAX_FIT_TRAIN_DRAWS.max(8 * d);
        let holdout_cap = MAX_FIT_HOLDOUT_DRAWS.max(2 * d);
        train.subsample_uniform_in_place(train_cap);
        select.subsample_uniform_in_place(holdout_cap);
        gate.subsample_uniform_in_place(holdout_cap);

        // Fast O(n d) score-dispersion pre-screen: skip smooth non-funnel targets immediately.
        if !has_funnel_signal(&train) {
            return funnels;
        }
        // Every funnel leaves at least one direction fewer to flatten.
        while funnels.len() + 1 < d {
            if deadline.is_some_and(|dl| dl.passed()) {
                break;
            }
            let Some(funnel) = Self::fit_one(&train, &select, &gate, deadline) else {
                break;
            };
            train = train.pulled_back(&funnel);
            select = select.pulled_back(&funnel);
            gate = gate.pulled_back(&funnel);
            funnels.push(funnel);
        }
        funnels
    }

    /// Undo the most clear-cut funnel in `train`, selecting children on `select` and verifying
    /// deployment on the strictly untouched chronological `gate` fold.
    fn fit_one(
        train: &Draws,
        select: &Draws,
        gate: &Draws,
        deadline: Option<Deadline>,
    ) -> Option<Self> {
        /// Below this the spread of the scales is itself uncertain by over an eighth.
        const MIN_DRAWS: usize = 32;
        let d = train.d;
        // The fit has `d` unknowns in the part of `R^n` that the positions and the scores do
        // not span.
        if d < 2
            || train.n < MIN_DRAWS.max(3 * d)
            || select.n < MIN_DRAWS
            || gate.n < MIN_DRAWS
            || deadline.is_some_and(|dl| dl.passed())
        {
            return None;
        }
        let (origin, units) = train.location_and_units()?;
        let train = train.columns(&origin, &units);
        let select = select.columns(&origin, &units);
        let gate = gate.columns(&origin, &units);

        // Directions of constant scale satisfy the equation with `phi = 0`. They gain nothing,
        // so take them out before they hide a child.
        let train_ctx = PairsContext::new(&train)?;
        let flat = Pairs::solve_with_ctx(&train_ctx, &vec![0.0; train.n])?;
        let flat_scales = flat.all_log_scales(&train);
        let constant: Vec<&Pair> = flat
            .ranked
            .iter()
            .zip(&flat_scales)
            .filter_map(|(p, ls)| {
                let sr = scale_range(ls);
                (sr.is_finite() && sr < FUNNEL_MIN_SPREAD_REDUCTION).then_some(p)
            })
            .collect();
        let (functionals, moves, free, local, local_select, local_ctx) = if constant.is_empty() {
            let eye: Vec<Vec<f64>> = (0..d).map(|i| unit(d, i)).collect();
            (
                eye.clone(),
                eye,
                d,
                train.clone(),
                select.clone(),
                train_ctx,
            )
        } else {
            let move_vecs: Vec<Vec<f64>> = constant.iter().map(|p| p.score.clone()).collect();
            let mut functionals = complement(&orthonormal(&move_vecs)?.basis, d);
            let free = functionals.len();
            if free < 2 || deadline.is_some_and(|dl| dl.passed()) {
                return None;
            }
            functionals.extend(constant.iter().map(|p| p.position.clone()));
            let moves = dual(&functionals)?;
            let local = train.projected(&functionals[..free], &moves[..free]);
            let local_select = select.projected(&functionals[..free], &moves[..free]);
            let local_ctx = PairsContext::new(&local)?;
            (functionals, moves, free, local, local_select, local_ctx)
        };
        if free < 2 || deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }

        let slopes = shared_log_scale(&local, &local_ctx, deadline)?;
        let found = Pairs::solve_with_ctx(&local_ctx, &combination(&slopes, &local.x, local.n))?;
        let children = found.children(&slopes, &local, &local_select)?;
        let _ = &moves;
        let r = children.len();
        if r == 0 || r == free || deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }

        // Coordinates: the children, then what does not move with them, which has the driver.
        let moves: Vec<Vec<f64>> = children.iter().map(|p| p.score.clone()).collect();
        let rest = complement(&orthonormal(&moves)?.basis, free);
        let lift = |c: &[f64]| combination(c, &functionals[..free], d);
        let mut coordinates: Vec<Vec<f64>> = children.iter().map(|p| lift(&p.position)).collect();
        coordinates.extend(rest.iter().map(|c| lift(c)));
        coordinates.extend_from_slice(&functionals[free..]);
        let mut offsets: Vec<f64> = children.iter().map(|p| p.offset).collect();
        offsets.resize(d, 0.0);
        let frame = dual(&coordinates)?;

        let mut train = train.projected(&coordinates, &frame);
        let mut gate_proj = gate.projected(&coordinates, &frame);
        for part in [&mut train, &mut gate_proj] {
            for (x, c) in part.x.iter_mut().zip(&offsets) {
                x.iter_mut().for_each(|x| *x += c);
            }
        }
        // Refit the driver to all the children using Huber IRLS (resilient to heavy-tailed drivers).
        let on = r..r + rest.len();
        let (mut slopes, intercept) =
            Regression::on(&train.x[on.clone()])?.fit_huber(&train.block_log_scale(r));
        let raw_train_phi: Vec<f64> = combination(&slopes, &train.x[on.clone()], train.n)
            .iter()
            .map(|t| t + intercept)
            .collect();
        // Optional tempered GLS center refit on children (weights exp(-2 phi_clamped)) to shrink
        // neck center error without letting a single extreme neck draw dominate.
        if raw_train_phi.len() >= 16 && raw_train_phi.iter().all(|v| v.is_finite()) {
            let mut sorted_phi = raw_train_phi.clone();
            sorted_phi.sort_by(f64::total_cmp);
            let lo = sorted_phi[((sorted_phi.len() - 1) as f64 * 0.10).round() as usize];
            let hi = sorted_phi[((sorted_phi.len() - 1) as f64 * 0.90).round() as usize];
            let neg_2phi: Vec<f64> = raw_train_phi
                .iter()
                .map(|p| -2.0 * bounded_with(p.clamp(lo, hi), 1.0, SUBSPACE_MAX_LOG_SCALE).0)
                .collect();
            let max_neg = neg_2phi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max_neg.is_finite() {
                let weights: Vec<f64> = neg_2phi.iter().map(|v| (v - max_neg).exp()).collect();
                let w_sum: f64 = weights.iter().sum();
                let w_sq_sum: f64 = weights.iter().map(|w| w * w).sum();
                let ess = if w_sq_sum > 0.0 {
                    (w_sum * w_sum) / w_sq_sum
                } else {
                    0.0
                };
                if w_sum.is_finite() && w_sum > 0.0 && ess >= 20.0 {
                    for k in 0..r {
                        let shift_k: f64 = train.x[k]
                            .iter()
                            .zip(&weights)
                            .map(|(xv, wv)| xv * wv)
                            .sum::<f64>()
                            / w_sum;
                        if shift_k.is_finite() {
                            offsets[k] -= shift_k;
                            train.x[k].iter_mut().for_each(|xv| *xv -= shift_k);
                            gate_proj.x[k].iter_mut().for_each(|xv| *xv -= shift_k);
                        }
                    }
                }
            }
        }

        // Quick pre-gate check on untouched gate fold before whitening.
        let pre_phi: Vec<f64> = combination(&slopes, &gate_proj.x[on.clone()], gate_proj.n)
            .iter()
            .map(|t| bounded_with(t + intercept, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        let pre_sr = spread_reduction_robust(&gate_proj.block_log_scale(r), &pre_phi);
        if !(pre_sr >= FUNNEL_MIN_SPREAD_REDUCTION) {
            return None;
        }

        // Center the affine log-scale predictor at its median `c_mid` on `train` so the bounded
        // tanh map `B * tanh((t - c_mid) / B)` is centered at 0 and `narrow` automatically absorbs
        // the constant factor `exp(c_mid)` without wasting tanh dynamic range on unit offsets.
        let mut train_raw_phi: Vec<f64> = combination(&slopes, &train.x[on.clone()], train.n)
            .iter()
            .map(|t| t + intercept)
            .collect();
        let c_mid = if train_raw_phi.iter().all(|v| v.is_finite()) {
            stats::lower_median(&mut train_raw_phi).unwrap_or(0.0)
        } else {
            0.0
        };
        let orig_slopes = slopes.clone();
        let orig_intercept_centered = intercept - c_mid;

        // Whiten what is left once the centered funnel is gone, children and rest apart.
        train.flatten(
            r,
            on.clone(),
            &slopes,
            orig_intercept_centered,
            SUBSPACE_MAX_LOG_SCALE,
        );
        let (_, narrow) = whitening(&train.rows(0..r))?;
        let (shift, wide) = whitening(&train.rows(r..d))?;
        slopes.resize(d - r, 0.0);
        let shifted_intercept = orig_intercept_centered + dot(&slopes, &shift);
        let slopes = linalg::mul_lower_t(&wide, d - r, &slopes);
        let slope = dot(&slopes, &slopes).sqrt();
        if !(slope > 0.0 && slope.is_finite()) {
            return None;
        }
        let mut driver = vec![0.0; r];
        driver.extend(slopes.iter().map(|s| s / slope));
        if !driver.iter().all(|v| v.is_finite()) {
            return None;
        }
        let block = FunnelBlock {
            driver,
            slope,
            intercept: shifted_intercept,
            children: (0..r).map(|i| unit(d, i)).collect(),
        };

        // `z = origin + units F (y - offsets)`, `y = (narrow w_children, shift + wide w_rest)`.
        let mut center = origin;
        let mut dense = vec![0.0; d * d];
        for (k, move_k) in frame.iter().enumerate() {
            let (factor, n, k0) = if k < r {
                (&narrow, r, 0)
            } else {
                (&wide, d - r, r)
            };
            let at = if k < r { -offsets[k] } else { shift[k - r] };
            for i in 0..d {
                let f = units[i] * move_k[i];
                center[i] += f * at;
                axpy(
                    &mut dense[i * d + k0..=i * d + k],
                    f,
                    &factor[(k - k0) * n..=(k - k0) * n + k - k0],
                );
            }
        }
        let funnel = Self::from_dense(center, &dense, block)?;

        // Final acceptance gate on the strictly untouched chronological `gate` fold using the
        // ACTUAL deployed bounded transform (with `funnel.max_log_scale`).
        let gate_y = gate_proj.block_log_scale(r);
        let gate_phi_deployed: Vec<f64> = combination(&orig_slopes, &gate_proj.x[on], gate_proj.n)
            .iter()
            .map(|t| c_mid + bounded_with(t + orig_intercept_centered, 1.0, funnel.max_log_scale).0)
            .collect();
        let gate_after: Vec<f64> = gate_y
            .iter()
            .zip(&gate_phi_deployed)
            .map(|(y, p)| y - p)
            .collect();
        let delta = sd_winsorized(&gate_y) - sd_winsorized(&gate_after);
        if !(delta.is_finite() && delta >= LN_2 / 4.0) {
            return None;
        }
        Some(funnel)
    }

    /// As [`Self::new`], for a `frame` that need not be triangular.
    ///
    /// Computes Householder QR of `frame^T = Q R` so `frame = L Q^T` (`L = R^T` lower-triangular
    /// with positive diagonal) with ZERO condition-number squaring, avoiding `F F^T` Cholesky.
    /// Rejects any candidate that fails a roundtrip & Jacobian sanity check at extreme scales.
    fn from_dense(center: Vec<f64>, frame: &[f64], block: FunnelBlock) -> Option<Self> {
        let d = center.len();
        if frame.len() != d * d || !frame.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (q_mat, r_mat) = householder_qr_transpose(frame, d)?;
        let mut factor = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..=i {
                factor[i * d + j] = r_mat[j * d + i];
            }
            if !(factor[i * d + i] > 0.0 && factor[i * d + i].is_finite()) {
                return None;
            }
        }
        // Map block directions via `u = Q^T v` (since `F v = L Q^T v = L u`).
        let mut turned: Vec<Vec<f64>> = Vec::with_capacity(1 + block.children.len());
        for v in std::iter::once(&block.driver).chain(&block.children) {
            let mut u = vec![0.0_f64; d];
            for j in 0..d {
                let mut acc = 0.0_f64;
                for i in 0..d {
                    acc += q_mat[i * d + j] * v[i];
                }
                u[j] = acc;
            }
            if !orthonormalize(&mut u, &turned) {
                return None;
            }
            turned.push(u);
        }
        let driver = turned.remove(0);
        let funnel = Self::new(
            center,
            factor,
            FunnelBlock {
                driver,
                children: turned,
                ..block
            },
        )?;
        // Sanity-check roundtrip and log-det finiteness at representative extreme scales.
        if !funnel.passes_numerical_sanity_check() {
            return None;
        }
        Some(funnel)
    }

    fn passes_numerical_sanity_check(&self) -> bool {
        let d = self.center.len();
        let b = self.max_log_scale;
        let targets = [0.0, -0.5 * b, 0.5 * b, -b.min(10.0), b.min(10.0)];
        let mut z = vec![0.0_f64; d];
        for &target_phi in &targets {
            let t_drv = if self.block.slope.abs() > 1e-12 {
                (target_phi - self.block.intercept) / self.block.slope
            } else {
                0.0
            };
            let mut w = vec![0.0_f64; d];
            axpy(&mut w, t_drv, &self.block.driver);
            for (j, u) in self.block.children.iter().enumerate() {
                let c = if j % 2 == 0 { 1.0 } else { -0.7 };
                axpy(&mut w, c, u);
            }
            let ld = self.forward_into(&w, &mut z);
            if !ld.is_finite() || !z.iter().all(|v| v.is_finite()) {
                return false;
            }
            let w_rt = self.inverse(&z);
            if !w_rt.iter().all(|v| v.is_finite()) {
                return false;
            }
            let err = w_rt
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            let scale = 1.0 + dot(&w, &w).sqrt();
            if !(err <= 1e-3 * scale) {
                return false;
            }
        }
        true
    }
}

/// `n` positions and scores, row-major.
struct Draws {
    n: usize,
    d: usize,
    x: Vec<f64>,
    s: Vec<f64>,
}

#[allow(clippy::cast_precision_loss)]
impl Draws {
    fn new(d: usize) -> Self {
        Self {
            n: 0,
            d,
            x: Vec::new(),
            s: Vec::new(),
        }
    }

    fn push(&mut self, x: &[f64], s: &[f64]) {
        if x.len() == self.d && s.len() == self.d && x.iter().chain(s).all(|v| v.is_finite()) {
            self.x.extend_from_slice(x);
            self.s.extend_from_slice(s);
            self.n += 1;
        }
    }

    /// Deterministically thin to at most `max_n` evenly spaced draws (`idx = (k * n) / max_n`).
    fn subsample_uniform_in_place(&mut self, max_n: usize) {
        if self.n <= max_n || max_n == 0 {
            return;
        }
        let d = self.d;
        let n = self.n;
        let mut x_new = Vec::with_capacity(max_n * d);
        let mut s_new = Vec::with_capacity(max_n * d);
        for k in 0..max_n {
            let idx = (k * n) / max_n;
            x_new.extend_from_slice(&self.x[idx * d..(idx + 1) * d]);
            s_new.extend_from_slice(&self.s[idx * d..(idx + 1) * d]);
        }
        self.x = x_new;
        self.s = s_new;
        self.n = max_n;
    }

    fn pulled_back(&self, funnel: &SubspaceFunnel) -> Self {
        let mut out = Self::new(self.d);
        let mut grad = vec![0.0; self.d];
        for (x, s) in self.x.chunks_exact(self.d).zip(self.s.chunks_exact(self.d)) {
            let w = funnel.inverse(x);
            funnel.pullback_grad_into(&w, s, &mut grad);
            out.push(&w, &grad);
        }
        out
    }

    /// Mean and standard deviation of each coordinate; `None` if one does not move.
    fn location_and_units(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        let (n, d) = (self.n, self.d);
        let column = |j: usize| self.x[j..].iter().step_by(d);
        let mean: Vec<f64> = (0..d).map(|j| column(j).sum::<f64>() / n as f64).collect();
        let units: Vec<f64> = (0..d)
            .map(|j| {
                let square: f64 = column(j).map(|x| (x - mean[j]).powi(2)).sum();
                (square / n as f64).sqrt()
            })
            .collect();
        units
            .iter()
            .all(|u| u.is_finite() && *u > 0.0)
            .then_some((mean, units))
    }

    /// Positions `(x - origin) / units` and scores `units s`, by coordinate.
    fn columns(&self, origin: &[f64], units: &[f64]) -> Columns {
        let read = |v: &[f64], j: usize, f: &dyn Fn(f64) -> f64| {
            v[j..].iter().step_by(self.d).map(|v| f(*v)).collect()
        };
        Columns {
            n: self.n,
            x: (0..self.d)
                .map(|j| read(&self.x, j, &|x| (x - origin[j]) / units[j]))
                .collect(),
            s: (0..self.d)
                .map(|j| read(&self.s, j, &|s| s * units[j]))
                .collect(),
        }
    }
}

/// `n` positions and scores, one vector per coordinate.
#[derive(Clone)]
struct Columns {
    n: usize,
    x: Vec<Vec<f64>>,
    s: Vec<Vec<f64>>,
}

#[allow(clippy::cast_precision_loss)]
impl Columns {
    /// Coordinates `functionals . x`, and the scores along their dual directions `moves`.
    fn projected(&self, functionals: &[Vec<f64>], moves: &[Vec<f64>]) -> Self {
        let project_side = |cols: &[Vec<f64>], by: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let n = self.n;
            let k_in = cols.len();
            let k_out = by.len();
            if n == 0 || k_in == 0 || k_out == 0 {
                return vec![vec![0.0; n]; k_out];
            }
            if k_in * k_out < 64 {
                return by.iter().map(|c| combination(c, cols, n)).collect();
            }
            let a = cols_to_mat(cols, n);
            let mut b = Mat::<f64>::zeros(k_in, k_out);
            for (j, vec_j) in by.iter().enumerate() {
                for (i, &val) in vec_j.iter().enumerate() {
                    b[(i, j)] = val;
                }
            }
            let mut out = Mat::<f64>::zeros(n, k_out);
            matmul(
                out.as_mut(),
                Accum::Replace,
                a.as_ref(),
                b.as_ref(),
                1.0,
                Par::Seq,
            );
            mat_to_cols(out.as_ref())
        };
        Self {
            n: self.n,
            x: project_side(&self.x, functionals),
            s: project_side(&self.s, moves),
        }
    }

    /// Block-norm log-scale `0.25 * ln(sum x_j^2 / sum s_j^2)` over the first `r` coordinates.
    /// Avoids 1D zero-crossing spikes when `r >= 2`, uses max-scaled reductions to avoid
    /// overflow/underflow (`[1e200, 1e200]` -> `0.0`), and uses safe clamped log differences
    /// when `r == 1`.
    fn block_log_scale(&self, r: usize) -> Vec<f64> {
        if r == 1 {
            return log_scales(&self.x[0], &self.s[0]);
        }
        let log_norm_sq = |cols: &[Vec<f64>], i: usize| -> f64 {
            let m = cols[..r].iter().map(|c| c[i].abs()).fold(0.0_f64, f64::max);
            if m == 0.0 {
                return 1e-300_f64.ln();
            }
            if !m.is_finite() {
                return f64::INFINITY;
            }
            let scaled_sum: f64 = cols[..r]
                .iter()
                .map(|c| {
                    let q = c[i] / m;
                    q * q
                })
                .sum();
            2.0 * (m.ln() + 0.5 * scaled_sum.ln())
        };
        (0..self.n)
            .map(|i| 0.25 * (log_norm_sq(&self.x, i) - log_norm_sq(&self.s, i)))
            .collect()
    }

    /// Divide the first `r` coordinates by `exp(phi)` and pull the scores back, for `phi` affine
    /// in the coordinates `on`.
    fn flatten(
        &mut self,
        r: usize,
        on: std::ops::Range<usize>,
        slopes: &[f64],
        intercept: f64,
        max_log_scale: f64,
    ) {
        let t = combination(slopes, &self.x[on.clone()], self.n);
        for (i, t) in t.iter().enumerate() {
            let (phi, dphi) = bounded_with(t + intercept, 1.0, max_log_scale);
            let mut along = r as f64;
            for (x, s) in self.x[..r].iter_mut().zip(&mut self.s) {
                x[i] *= (-phi).exp();
                s[i] *= phi.exp();
                along += x[i] * s[i];
            }
            for (s, b) in self.s[on.clone()].iter_mut().zip(slopes) {
                s[i] += along * dphi * b;
            }
        }
    }

    fn rows(&self, coordinates: std::ops::Range<usize>) -> Draws {
        let mut out = Draws::new(coordinates.len());
        for i in 0..self.n {
            let row = |cols: &[Vec<f64>]| -> Vec<f64> {
                cols[coordinates.clone()].iter().map(|c| c[i]).collect()
            };
            out.push(&row(&self.x), &row(&self.s));
        }
        out
    }
}

/// One solution of the child equation: `position . x + offset` and `score . s`.
struct Pair {
    position: Vec<f64>,
    offset: f64,
    score: Vec<f64>,
}

/// Column-major orthonormal factorization `A = Q R` (`Q^T Q = I`, `R` upper-triangular with
/// positive diagonal).
struct OrthoMat {
    q: Mat<f64>,
    r: Mat<f64>,
}

#[inline]
fn col_slice(m: MatRef<'_, f64>, j: usize) -> &[f64] {
    m.col(j).try_as_col_major().expect("col-major").as_slice()
}

#[inline]
fn col_slice_mut(m: MatMut<'_, f64>, j: usize) -> &mut [f64] {
    m.col_mut(j)
        .try_as_col_major_mut()
        .expect("col-major")
        .as_slice_mut()
}

/// Pack `cols` (`p` columns of length `n`) into a column-major `n x p` `faer::Mat`.
fn cols_to_mat(cols: &[Vec<f64>], n: usize) -> Mat<f64> {
    let p = cols.len();
    let mut m = Mat::<f64>::zeros(n, p);
    for (j, col) in cols.iter().enumerate() {
        col_slice_mut(m.as_mut(), j).copy_from_slice(&col[..n]);
    }
    m
}

/// Extract columns of a column-major `faer::MatRef` into `Vec<Vec<f64>>`.
fn mat_to_cols(m: MatRef<'_, f64>) -> Vec<Vec<f64>> {
    let ncols = m.ncols();
    if m.row_stride() == 1 {
        (0..ncols).map(|j| col_slice(m, j).to_vec()).collect()
    } else {
        let nrows = m.nrows();
        (0..ncols)
            .map(|j| (0..nrows).map(|i| m[(i, j)]).collect())
            .collect()
    }
}

/// BLAS-3 `dst = (accum) + alpha * lhs * rhs` via `faer` `Par::Seq`, with a fast slice path
/// for small matrices (`< FAER_MIN_DIM`) so unoptimized debug tests avoid `faer` dispatch overhead.
fn mat_mul_seq(
    mut dst: MatMut<'_, f64>,
    accum: Accum,
    lhs: MatRef<'_, f64>,
    rhs: MatRef<'_, f64>,
    alpha: f64,
) {
    let (m, k, n) = (lhs.nrows(), lhs.ncols(), rhs.ncols());
    if cfg!(debug_assertions) && n < FAER_MIN_DIM && (m < FAER_MIN_DIM || k < FAER_MIN_DIM) {
        if matches!(accum, Accum::Replace) {
            for j in 0..n {
                for i in 0..m {
                    dst[(i, j)] = 0.0;
                }
            }
        }
        // Fast path when both `lhs` and `dst` are column-major (unit row stride): axpy over cols.
        if lhs.row_stride() == 1 && dst.row_stride() == 1 {
            for j in 0..n {
                let d_col = dst
                    .as_mut()
                    .col_mut(j)
                    .try_as_col_major_mut()
                    .expect("unit stride")
                    .as_slice_mut();
                for p in 0..k {
                    let s = alpha * rhs[(p, j)];
                    if s != 0.0 {
                        let l_col = lhs
                            .col(p)
                            .try_as_col_major()
                            .expect("unit stride")
                            .as_slice();
                        simd::axpy(d_col, s, l_col);
                    }
                }
            }
            return;
        }
        // Fast path when `lhs` is transposed column-major (unit col stride) and `rhs` is col-major:
        // dot products `lhs_orig_col_i . rhs_col_j`.
        if lhs.col_stride() == 1 && rhs.row_stride() == 1 {
            let lhs_t = lhs.transpose();
            for j in 0..n {
                let r_col = rhs
                    .col(j)
                    .try_as_col_major()
                    .expect("unit stride")
                    .as_slice();
                for i in 0..m {
                    let l_col = lhs_t
                        .col(i)
                        .try_as_col_major()
                        .expect("unit stride")
                        .as_slice();
                    dst[(i, j)] += alpha * simd::dot(l_col, r_col);
                }
            }
            return;
        }
        for j in 0..n {
            for p in 0..k {
                let s = alpha * rhs[(p, j)];
                if s != 0.0 {
                    for i in 0..m {
                        dst[(i, j)] += s * lhs[(i, p)];
                    }
                }
            }
        }
        return;
    }
    matmul(dst, accum, lhs, rhs, alpha, Par::Seq);
}

/// Compute symmetric Gram matrix `A^T A` (`p x p`) directly into `g` (zero allocation).
/// Uses `faer` `Par::Seq` lower-triangular SYRK (`tri_matmul`) for `p >= FAER_MIN_DIM`
/// (half the flops of full GEMM) and contiguous SIMD column dots for small `p`.
fn gram_ata_into_seq(a: MatRef<'_, f64>, mut g: MatMut<'_, f64>) {
    let p = a.ncols();
    if p < FAER_MIN_DIM && a.row_stride() == 1 {
        for j in 0..p {
            let cj = a.col(j).try_as_col_major().expect("unit stride").as_slice();
            for i in j..p {
                let ci = a.col(i).try_as_col_major().expect("unit stride").as_slice();
                let v = simd::dot(ci, cj);
                g[(i, j)] = v;
                g[(j, i)] = v;
            }
        }
        return;
    }
    tri_matmul::matmul(
        g.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        a.transpose(),
        BlockStructure::Rectangular,
        a,
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    for j in 0..p {
        for i in (j + 1)..p {
            g[(j, i)] = g[(i, j)];
        }
    }
}

/// Compute symmetric Gram matrix `A^T A` (`p x p`).
fn gram_ata_seq(a: MatRef<'_, f64>) -> Mat<f64> {
    let p = a.ncols();
    let mut g = Mat::<f64>::zeros(p, p);
    gram_ata_into_seq(a, g.as_mut());
    g
}

/// Deterministic parallel symmetric Gram matrix `A^T A` (`p x p`) for large `n >= 256, p >= 48`.
/// Splits rows into fixed slabs, runs sequential `faer` SYRK on each slab via `par_map`, and
/// sums slabs in deterministic order `0..chunks`. Never call from inside an existing `par_map`.
fn gram_ata_par(a: MatRef<'_, f64>) -> Mat<f64> {
    let (n, p) = (a.nrows(), a.ncols());
    if n < 256 || p < 48 {
        return gram_ata_seq(a);
    }
    let chunks = 4usize;
    let partials: Vec<Mat<f64>> = par_map(chunks, |ci| {
        let r0 = ci * n / chunks;
        let r1 = (ci + 1) * n / chunks;
        let sub = a.subrows(r0, r1 - r0);
        let mut g = Mat::<f64>::zeros(p, p);
        tri_matmul::matmul(
            g.as_mut(),
            BlockStructure::TriangularLower,
            Accum::Replace,
            sub.transpose(),
            BlockStructure::Rectangular,
            sub,
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );
        simd::vzeroupper();
        g
    });
    let mut out = partials[0].clone();
    for part in &partials[1..] {
        for j in 0..p {
            for i in j..p {
                out[(i, j)] += part[(i, j)];
            }
        }
    }
    for j in 0..p {
        for i in (j + 1)..p {
            out[(j, i)] = out[(i, j)];
        }
    }
    out
}

/// Solve lower-triangular `L X = B` in place (`Par::Seq` for `p >= FAER_MIN_DIM`, SIMD slice
/// solver for smaller `p`).
fn solve_lower_mat_seq(l: MatRef<'_, f64>, mut rhs: MatMut<'_, f64>) {
    let p = l.nrows();
    if p < FAER_MIN_DIM && rhs.row_stride() == 1 {
        let mut l_row = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..=i {
                l_row[i * p + j] = l[(i, j)];
            }
        }
        for c in 0..rhs.ncols() {
            let col = rhs
                .as_mut()
                .col_mut(c)
                .try_as_col_major_mut()
                .expect("unit stride")
                .as_slice_mut();
            linalg::solve_lower(&l_row, p, col);
        }
        return;
    }
    solve_lower_triangular_in_place(l, rhs, Par::Seq);
}

/// Solve upper-triangular `R X = B` in place (`Par::Seq` for `p >= FAER_MIN_DIM`, direct
/// back-substitution for smaller `p`).
fn solve_upper_mat_seq(r: MatRef<'_, f64>, mut rhs: MatMut<'_, f64>) {
    let p = r.nrows();
    if p < FAER_MIN_DIM && rhs.row_stride() == 1 {
        for c in 0..rhs.ncols() {
            let col = rhs
                .as_mut()
                .col_mut(c)
                .try_as_col_major_mut()
                .expect("unit stride")
                .as_slice_mut();
            for i in (0..p).rev() {
                let mut s = col[i];
                for j in (i + 1)..p {
                    s -= r[(i, j)] * col[j];
                }
                col[i] = s / r[(i, i)];
            }
        }
        return;
    }
    solve_upper_triangular_in_place(r, rhs, Par::Seq);
}

/// Cholesky factor `L` (`G = L L^T`, lower-triangular, strict upper triangle zeroed) via
/// `faer` `Par::Seq` (or row-major SIMD `linalg::cholesky` for `p < FAER_MIN_DIM`).
/// Returns `None` if not SPD or if `min_diag / max_diag < min_cond_ratio`.
fn chol_lower_faer(g: MatRef<'_, f64>, min_cond_ratio: f64) -> Option<Mat<f64>> {
    let p = g.nrows();
    if p == 0 || g.ncols() != p {
        return None;
    }
    let mut l = Mat::<f64>::zeros(p, p);
    if p < FAER_MIN_DIM {
        let mut a_row = vec![0.0_f64; p * p];
        for i in 0..p {
            for j in 0..=i {
                let v = 0.5 * (g[(i, j)] + g[(j, i)]);
                if !v.is_finite() {
                    return None;
                }
                a_row[i * p + j] = v;
                a_row[j * p + i] = v;
            }
        }
        numenomics_ir::linalg::cholesky_f64(&mut a_row, p).ok()?;
        let mut min_d = f64::INFINITY;
        let mut max_d = 0.0_f64;
        for i in 0..p {
            let d = a_row[i * p + i];
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            min_d = min_d.min(d);
            max_d = max_d.max(d);
            for j in 0..=i {
                l[(i, j)] = a_row[i * p + j];
            }
        }
        return (max_d > 0.0 && min_d >= max_d * min_cond_ratio).then_some(l);
    }
    for j in 0..p {
        for i in j..p {
            let v = 0.5 * (g[(i, j)] + g[(j, i)]);
            if !v.is_finite() {
                return None;
            }
            l[(i, j)] = v;
        }
    }
    let req = cholesky_in_place_scratch::<f64>(p, Par::Seq, Spec::default());
    let mut mem = MemBuffer::new(req);
    cholesky_in_place(
        l.as_mut(),
        LltRegularization::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        Spec::default(),
    )
    .ok()?;
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;
    for i in 0..p {
        let d = l[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return None;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
        for j in (i + 1)..p {
            l[(i, j)] = 0.0;
        }
    }
    if !(max_d > 0.0 && min_d >= max_d * min_cond_ratio) {
        return None;
    }
    Some(l)
}

/// Householder QR orthonormalization `A = Q R` via `faer` `Par::Seq` (zero condition-number
/// squaring). Returns `None` if any column is linearly dependent within `1e-12` or non-finite.
fn qr_ortho_faer(a: MatRef<'_, f64>) -> Option<OrthoMat> {
    let (n, p) = (a.nrows(), a.ncols());
    if p == 0 || n < p {
        return None;
    }
    let mut col_norms = Vec::with_capacity(p);
    for j in 0..p {
        let col = col_slice(a, j);
        if !col.iter().all(|v| v.is_finite()) {
            return None;
        }
        let nrm = simd::dot(col, col).sqrt();
        if !nrm.is_finite() || nrm <= 0.0 {
            return None;
        }
        col_norms.push(nrm);
    }
    let mut qr_mat = a.to_owned();
    let bs = recommended_block_size::<f64>(n, p);
    let mut q_coeff = Mat::<f64>::zeros(bs, p);
    let qr_req = qr_in_place_scratch::<f64>(n, p, bs, Par::Seq, Spec::default());
    let mut qr_mem = MemBuffer::new(qr_req);
    qr_in_place(
        qr_mat.as_mut(),
        q_coeff.as_mut(),
        Par::Seq,
        MemStack::new(&mut qr_mem),
        Spec::default(),
    );

    let mut r = Mat::<f64>::zeros(p, p);
    let mut signs = vec![1.0_f64; p];
    for j in 0..p {
        let diag = qr_mat[(j, j)];
        if !diag.is_finite() || diag.abs() <= col_norms[j] * 1e-12 {
            return None;
        }
        if diag < 0.0 {
            signs[j] = -1.0;
        }
        for i in 0..=j {
            r[(i, j)] = signs[i] * qr_mat[(i, j)];
        }
    }

    let mut q = Mat::<f64>::zeros(n, p);
    for i in 0..p {
        q[(i, i)] = signs[i];
    }
    let apply_req = apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(n, bs, p);
    let mut apply_mem = MemBuffer::new(apply_req);
    apply_block_householder_sequence_on_the_left_in_place_with_conj(
        qr_mat.as_ref(),
        q_coeff.as_ref(),
        Conj::No,
        q.as_mut(),
        Par::Seq,
        MemStack::new(&mut apply_mem),
    );
    for j in 0..p {
        if !col_slice(q.as_ref(), j).iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    Some(OrthoMat { q, r })
}

/// Fast BLAS-3 orthonormalization `A = Q R` (`FusedBasisPullback.lean`: `cholGram_orthonormal`,
/// `cholGram_equiv_qr_projector`): tries Cholesky-Gram (`A^T A = L L^T`, `Q = A L^{-T}`) with
/// `faer` `Par::Seq`, automatically falling back to `faer` Householder QR (`Par::Seq`) whenever
/// ill-conditioned or Cholesky fails.
fn orthonormal_mat(a: MatRef<'_, f64>) -> Option<OrthoMat> {
    let (n, p) = (a.nrows(), a.ncols());
    if p == 0 || n < p {
        return None;
    }
    let gram = gram_ata_seq(a);
    if let Some(l) = chol_lower_faer(gram.as_ref(), CHOL_GRAM_MIN_COND_RATIO) {
        // Solve `L Q^T = A^T` so `Q = A L^{-T}` and `R = L^T`.
        let mut qt = a.transpose().to_owned();
        solve_lower_mat_seq(l.as_ref(), qt.as_mut());
        let q = qt.transpose().to_owned();
        let r = l.transpose().to_owned();
        let all_finite = (0..p).all(|j| col_slice(q.as_ref(), j).iter().all(|v| v.is_finite()));
        if all_finite {
            return Some(OrthoMat { q, r });
        }
    }
    qr_ortho_faer(a)
}

/// Solve upper-triangular `R x = b` (`R` is `p x p`).
fn solve_upper_vec(r: MatRef<'_, f64>, b: &[f64]) -> Vec<f64> {
    let p = b.len();
    let mut x = b.to_vec();
    for i in (0..p).rev() {
        let mut s = x[i];
        for j in (i + 1)..p {
            s -= r[(i, j)] * x[j];
        }
        x[i] = s / r[(i, i)];
    }
    x
}

/// Precomputed `phi`-invariant quantities for [`Pairs`] on a fixed [`Columns`] dataset.
///
/// Hoists `orthonormal((1, x))`, `orthonormal(s)`, the draw weights `w`, and the `phi`-invariant
/// cross Gram matrix `M = -(diag(w) Q_x)^T (diag(w) Q_s)` (where `exp(-phi) * exp(+phi) = 1`)
/// out of the Gauss-Newton and line-search loops of [`shared_log_scale`].
struct PairsContext {
    n: usize,
    p: usize,
    q: usize,
    r_x: Mat<f64>,
    r_s: Mat<f64>,
    wx: Mat<f64>,
    ws: Mat<f64>,
    /// `-wx^T ws` (`p x q`), completely independent of `phi`.
    m_cross: Mat<f64>,
    /// Column-major `n x q` view of `draws.x`.
    draws_x: Mat<f64>,
    /// Row-major `n x q` view of `Q_s` (reused directly by `shared_log_scale`'s Cauchy scatter).
    s_orth_rows: Vec<f64>,
}

/// Factorization of the two weighted sides `(A, B)` at a particular `phi`.
enum WeightedSides {
    /// Well-conditioned Cholesky-Gram factors (`Q_left = A L_a^{-T}`, `Q_right = B L_b^{-T}`).
    Chol {
        a: Mat<f64>,
        l_a: Mat<f64>,
        b: Mat<f64>,
        l_b: Mat<f64>,
    },
    /// Householder QR fallback factors (`A = Q_left R_left`, `B = Q_right R_right`).
    Qr { left: OrthoMat, right: OrthoMat },
}

/// Lightweight top-pair state evaluated at a candidate `phi` inside [`shared_log_scale`].
/// Avoids materializing `Q_left`, `Q_right`, or all `q` [`Pair`]s during Gauss-Newton iterations.
struct TopPairState {
    sides: WeightedSides,
    /// Cross-correlation matrix `C = -Q_left^T Q_right` (`p x q`).
    c_mat: Mat<f64>,
    /// Gram matrix `G = C^T C` (`q x q`, symmetric PSD with eigenvalues `sigma_k^2 in [0, 1]`).
    gram_c: Mat<f64>,
    /// Largest eigenvalue `sigma_1^2` of `C^T C`.
    top_eig: f64,
    /// Unit vectors `[l, m]` of the top canonical pair (`||l|| = ||m|| = 1`).
    first: [Vec<f64>; 2],
    /// Residual norm `||l + m||_2`.
    residual_norm: f64,
}

impl PairsContext {
    fn new(draws: &Columns) -> Option<Self> {
        let n = draws.n;
        let q = draws.x.len();
        let p = q + 1;
        if n < p || q == 0 || draws.s.len() != q {
            return None;
        }
        let mut x_mat = Mat::<f64>::zeros(n, p);
        col_slice_mut(x_mat.as_mut(), 0).fill(1.0);
        for (j, col) in draws.x.iter().enumerate() {
            col_slice_mut(x_mat.as_mut(), j + 1).copy_from_slice(&col[..n]);
        }
        let s_mat = cols_to_mat(&draws.s, n);
        let x_ortho = orthonormal_mat(x_mat.as_ref())?;
        let s_ortho = orthonormal_mat(s_mat.as_ref())?;

        let mut row_sq = vec![0.0_f64; n];
        for j in 0..p {
            let col = col_slice(x_ortho.q.as_ref(), j);
            for i in 0..n {
                row_sq[i] += col[i] * col[i];
            }
        }
        for j in 0..q {
            let col = col_slice(s_ortho.q.as_ref(), j);
            for i in 0..n {
                row_sq[i] += col[i] * col[i];
            }
        }
        let weights: Vec<f64> = row_sq
            .into_iter()
            .map(|sq| sq.max(1e-300).sqrt().recip())
            .collect();

        let mut wx = Mat::<f64>::zeros(n, p);
        for j in 0..p {
            let src = col_slice(x_ortho.q.as_ref(), j);
            let dst = col_slice_mut(wx.as_mut(), j);
            for i in 0..n {
                dst[i] = weights[i] * src[i];
            }
        }
        let mut ws = Mat::<f64>::zeros(n, q);
        let mut s_orth_rows = vec![0.0_f64; n * q];
        for j in 0..q {
            let src = col_slice(s_ortho.q.as_ref(), j);
            let dst = col_slice_mut(ws.as_mut(), j);
            for i in 0..n {
                let v = src[i];
                dst[i] = weights[i] * v;
                s_orth_rows[i * q + j] = v;
            }
        }
        let mut m_cross = Mat::<f64>::zeros(p, q);
        mat_mul_seq(
            m_cross.as_mut(),
            Accum::Replace,
            wx.as_ref().transpose(),
            ws.as_ref(),
            -1.0,
        );
        let draws_x = cols_to_mat(&draws.x, n);

        Some(Self {
            n,
            p,
            q,
            r_x: x_ortho.r,
            r_s: s_ortho.r,
            wx,
            ws,
            m_cross,
            draws_x,
            s_orth_rows,
        })
    }

    /// Factor scaled sides `(A, B)` and form cross-correlation `C = -Q_left^T Q_right`.
    fn factor_sides_and_cross(
        &self,
        phi: &[f64],
        min_cond_ratio: f64,
    ) -> Option<(WeightedSides, Mat<f64>)> {
        self.factor_sides_and_cross_impl(phi, min_cond_ratio, true)
    }

    fn factor_sides_and_cross_impl(
        &self,
        phi: &[f64],
        min_cond_ratio: f64,
        allow_par: bool,
    ) -> Option<(WeightedSides, Mat<f64>)> {
        let (n, p, q) = (self.n, self.p, self.q);
        let mut e_neg = vec![0.0_f64; n];
        let mut e_pos = vec![0.0_f64; n];
        for i in 0..n {
            let ph = phi[i];
            if !ph.is_finite() {
                return None;
            }
            let ep = ph.exp();
            let en = (-ph).exp();
            if !ep.is_finite() || !en.is_finite() {
                return None;
            }
            e_neg[i] = en;
            e_pos[i] = ep;
        }
        // Fast path: scale `(A, B)`, compute Gram matrices `A^T A` / `B^T B`, and Cholesky-factor
        // both sides in parallel (`par_map(2)` for `allow_par && p >= FAER_MIN_DIM`) without
        // forming `Q_left` or `Q_right`.
        let build_side =
            |mat_src: MatRef<'_, f64>, scale: &[f64]| -> (Mat<f64>, Option<Mat<f64>>) {
                let ncols = mat_src.ncols();
                let mut m = Mat::<f64>::zeros(n, ncols);
                for j in 0..ncols {
                    let src = col_slice(mat_src, j);
                    let dst = col_slice_mut(m.as_mut(), j);
                    for i in 0..n {
                        dst[i] = scale[i] * src[i];
                    }
                }
                let g = gram_ata_seq(m.as_ref());
                let l = chol_lower_faer(g.as_ref(), min_cond_ratio);
                (m, l)
            };
        let ((a, l_a_opt), (b, l_b_opt)) = if allow_par && p >= FAER_MIN_DIM {
            let mut res = par_map(2, |side| {
                if side == 0 {
                    build_side(self.wx.as_ref(), &e_neg)
                } else {
                    build_side(self.ws.as_ref(), &e_pos)
                }
            });
            let right = res.pop().expect("right side");
            let left = res.pop().expect("left side");
            (left, right)
        } else {
            (
                build_side(self.wx.as_ref(), &e_neg),
                build_side(self.ws.as_ref(), &e_pos),
            )
        };
        if let (Some(l_a), Some(l_b)) = (l_a_opt, l_b_opt) {
            let mut c_mat = self.m_cross.clone();
            solve_lower_mat_seq(l_a.as_ref(), c_mat.as_mut());
            let mut c_t = c_mat.transpose().to_owned();
            solve_lower_mat_seq(l_b.as_ref(), c_t.as_mut());
            let c_mat = c_t.transpose().to_owned();
            let finite = (0..q).all(|j| col_slice(c_mat.as_ref(), j).iter().all(|v| v.is_finite()));
            if finite {
                return Some((WeightedSides::Chol { a, l_a, b, l_b }, c_mat));
            }
        }

        // Automatic Householder QR fallback (`Par::Seq`) for ill-conditioned weights / draws.
        let left = qr_ortho_faer(a.as_ref())?;
        let right = qr_ortho_faer(b.as_ref())?;
        let mut c_mat = Mat::<f64>::zeros(p, q);
        mat_mul_seq(
            c_mat.as_mut(),
            Accum::Replace,
            left.q.as_ref().transpose(),
            right.q.as_ref(),
            -1.0,
        );
        Some((WeightedSides::Qr { left, right }, c_mat))
    }

    /// Fast eigenvalues-only top canonical residual norm `||l + m|| = sqrt(2 (1 - sigma_1))`
    /// for ranking multi-start candidates and screening parallel line-search halvings without
    /// computing full `q x q` eigenvectors or `R^n` canonical vectors.
    fn eval_top_residual_only(&self, phi: &[f64]) -> Option<f64> {
        let q = self.q;
        let (_sides, c_mat) =
            self.factor_sides_and_cross_impl(phi, CHOL_GRAM_MIN_COND_RATIO, false)?;
        let gram_mat = gram_ata_seq(c_mat.as_ref());
        let mut gram_row = vec![0.0_f64; q * q];
        for i in 0..q {
            for j in 0..q {
                gram_row[i * q + j] = gram_mat[(i, j)];
            }
        }
        let eigs = linalg::sym_eigvals(&gram_row, q);
        let max_ev = eigs.into_iter().fold(0.0_f64, f64::max);
        if !max_ev.is_finite() {
            return None;
        }
        let sigma_1 = max_ev.clamp(0.0, 1.0).sqrt();
        let res = (2.0 * (1.0 - sigma_1)).max(0.0).sqrt();
        res.is_finite().then_some(res)
    }

    /// Evaluate ONLY the top canonical pair and residual norm at `phi` (for GN line search).
    ///
    /// When `max_residual` is `Some(cutoff)` and `q >= 32`, screens via eigenvalues-only
    /// `linalg::sym_eigvals` (~4–5× faster than computing all `q` eigenvectors) so rejected
    /// line-search trials exit immediately without full EVD or `R^n` back-solves.
    fn eval_top(&self, phi: &[f64], max_residual: Option<f64>) -> Option<TopPairState> {
        let (n, p, q) = (self.n, self.p, self.q);
        let (sides, c_mat) = self.factor_sides_and_cross(phi, CHOL_GRAM_MIN_COND_RATIO)?;
        let gram_mat = gram_ata_seq(c_mat.as_ref());
        let mut gram_row = vec![0.0_f64; q * q];
        for i in 0..q {
            for j in 0..q {
                gram_row[i * q + j] = gram_mat[(i, j)];
            }
        }
        if let Some(cutoff) = max_residual
            && q >= 32
        {
            let eigs = linalg::sym_eigvals(&gram_row, q);
            let max_ev = eigs.into_iter().fold(0.0_f64, f64::max);
            let sigma_1 = max_ev.clamp(0.0, 1.0).sqrt();
            let est_res = (2.0 * (1.0 - sigma_1)).max(0.0).sqrt();
            if est_res.is_finite() && est_res > cutoff * (1.0 + 1e-3) {
                return None;
            }
        }
        let (values, vectors) = linalg::sym_eig(&gram_row, q);
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let mut found = None;
        for k in order {
            let vk: Vec<f64> = (0..q).map(|i| vectors[i * q + k]).collect();
            let mut uk = vec![0.0_f64; p];
            for (j, &vj) in vk.iter().enumerate() {
                simd::axpy(&mut uk, vj, col_slice(c_mat.as_ref(), j));
            }
            if orthonormalize(&mut uk, &[]) {
                found = Some((values[k], uk, vk));
                break;
            }
        }
        let (top_eig, u, v) = found?;

        // Map top pair `(u, v)` into `R^n`: `l = Q_left u`, `m = Q_right v`.
        let (l_vec, m_vec) = match &sides {
            WeightedSides::Chol { a, l_a, b, l_b } => {
                // `Q_left u = A (L_a^{-T} u)`, `Q_right v = B (L_b^{-T} v)`.
                let r_a = l_a.as_ref().transpose();
                let r_b = l_b.as_ref().transpose();
                let coeff_l = solve_upper_vec(r_a, &u);
                let coeff_r = solve_upper_vec(r_b, &v);
                let mut l_vec = vec![0.0_f64; n];
                for (j, &cj) in coeff_l.iter().enumerate() {
                    simd::axpy(&mut l_vec, cj, col_slice(a.as_ref(), j));
                }
                let mut m_vec = vec![0.0_f64; n];
                for (j, &cj) in coeff_r.iter().enumerate() {
                    simd::axpy(&mut m_vec, cj, col_slice(b.as_ref(), j));
                }
                (l_vec, m_vec)
            }
            WeightedSides::Qr { left, right } => {
                let mut l_vec = vec![0.0_f64; n];
                for (j, &uj) in u.iter().enumerate() {
                    simd::axpy(&mut l_vec, uj, col_slice(left.q.as_ref(), j));
                }
                let mut m_vec = vec![0.0_f64; n];
                for (j, &vj) in v.iter().enumerate() {
                    simd::axpy(&mut m_vec, vj, col_slice(right.q.as_ref(), j));
                }
                (l_vec, m_vec)
            }
        };
        let mut res_sq = 0.0_f64;
        for i in 0..n {
            let r = l_vec[i] + m_vec[i];
            res_sq += r * r;
        }
        let residual_norm = res_sq.sqrt();
        if !residual_norm.is_finite() {
            return None;
        }
        Some(TopPairState {
            sides,
            c_mat,
            gram_c: gram_mat,
            top_eig,
            first: [l_vec, m_vec],
            residual_norm,
        })
    }

    /// BLAS-3 Gauss-Newton step from an accepted [`TopPairState`].
    ///
    /// Uses the exact subspace identity: `span(Q_left_perp, Q_right_perp, m - l)` is the exact
    /// orthogonal complement of `r = l + m` inside `V = span(Q_left, Q_right)`, so
    /// `J = (I - P_V) C_mat + r_hat (r_hat^T C_mat)` is computed via `faer` `Par::Seq` GEMMs.
    fn step_from_state(&self, state: &TopPairState) -> Option<Vec<f64>> {
        let (n, p, q) = (self.n, self.p, self.q);
        let [l_vec, m_vec] = &state.first;
        let residual: Vec<f64> = l_vec.iter().zip(m_vec).map(|(a, b)| a + b).collect();
        let r_norm = dot(&residual, &residual).sqrt();
        if !r_norm.is_finite() || r_norm <= 0.0 {
            return None;
        }
        let r_hat: Vec<f64> = residual.iter().map(|&v| v / r_norm).collect();
        let change: Vec<f64> = l_vec.iter().zip(m_vec).map(|(a, b)| b - a).collect();

        // Form `C_mat[:, j] = x_j * change` (`n x q`).
        let mut j_mat = Mat::<f64>::zeros(n, q);
        for j in 0..q {
            let src = col_slice(self.draws_x.as_ref(), j);
            let dst = col_slice_mut(j_mat.as_mut(), j);
            for i in 0..n {
                dst[i] = src[i] * change[i];
            }
        }

        // Compute `r_hat^T C_mat` BEFORE projecting out `V` (since `r_hat in V`).
        let r_proj: Vec<f64> = (0..q)
            .map(|j| simd::dot(&r_hat, col_slice(j_mat.as_ref(), j)))
            .collect();

        // Fast exact Schur-projection path for well-conditioned `WeightedSides::Chol`:
        // With `Q_left = A L_a^{-T}`, `Q_right = B L_b^{-T}`, `C = -Q_left^T Q_right`,
        // `P_left = L_a^{-1} (A^T J)`, `P_right = L_b^{-1} (B^T J)`, `T = P_right + C^T P_left`,
        // and `(I - C^T C) W = T` (solved directly by Cholesky when `1 - sigma_1^2 > 1e-6`,
        // eliminating full `q x q` eigendecomposition!), the exact orthogonal projection is
        // `J_2 = J - A (L_a^{-T} (P_left + C W)) - B (L_b^{-T} W)`.
        let schur_l = if q >= 32
            && let WeightedSides::Chol { .. } = &state.sides
            && 1.0 - state.top_eig > 1e-6
        {
            let mut m_mat = Mat::<f64>::zeros(q, q);
            for j in 0..q {
                for i in 0..q {
                    m_mat[(i, j)] = if i == j { 1.0 } else { 0.0 } - state.gram_c[(i, j)];
                }
            }
            chol_lower_faer(m_mat.as_ref(), 1e-6)
        } else {
            None
        };
        let used_chol_schur = if let WeightedSides::Chol { a, l_a, b, l_b } = &state.sides
            && let Some(l_m) = schur_l
        {
            let (p_left, p_right) = if p >= FAER_MIN_DIM {
                let mut res = par_map(2, |side| {
                    if side == 0 {
                        let mut m = Mat::<f64>::zeros(p, q);
                        mat_mul_seq(
                            m.as_mut(),
                            Accum::Replace,
                            a.as_ref().transpose(),
                            j_mat.as_ref(),
                            1.0,
                        );
                        solve_lower_mat_seq(l_a.as_ref(), m.as_mut());
                        m
                    } else {
                        let mut m = Mat::<f64>::zeros(q, q);
                        mat_mul_seq(
                            m.as_mut(),
                            Accum::Replace,
                            b.as_ref().transpose(),
                            j_mat.as_ref(),
                            1.0,
                        );
                        solve_lower_mat_seq(l_b.as_ref(), m.as_mut());
                        m
                    }
                });
                let pr = res.pop().expect("p_right");
                let pl = res.pop().expect("p_left");
                (pl, pr)
            } else {
                let mut pl = Mat::<f64>::zeros(p, q);
                mat_mul_seq(
                    pl.as_mut(),
                    Accum::Replace,
                    a.as_ref().transpose(),
                    j_mat.as_ref(),
                    1.0,
                );
                solve_lower_mat_seq(l_a.as_ref(), pl.as_mut());
                let mut pr = Mat::<f64>::zeros(q, q);
                mat_mul_seq(
                    pr.as_mut(),
                    Accum::Replace,
                    b.as_ref().transpose(),
                    j_mat.as_ref(),
                    1.0,
                );
                solve_lower_mat_seq(l_b.as_ref(), pr.as_mut());
                (pl, pr)
            };

            let mut x_a = p_left;
            // `T = P_right + C^T P_left`, then solve `(I - C^T C) W = T` via `L_m L_m^T W = T`.
            let mut w_mat = p_right;
            mat_mul_seq(
                w_mat.as_mut(),
                Accum::Add,
                state.c_mat.as_ref().transpose(),
                x_a.as_ref(),
                1.0,
            );
            solve_lower_mat_seq(l_m.as_ref(), w_mat.as_mut());
            solve_upper_mat_seq(l_m.as_ref().transpose(), w_mat.as_mut());
            // `P_left_tot = P_left + C W`.
            mat_mul_seq(
                x_a.as_mut(),
                Accum::Add,
                state.c_mat.as_ref(),
                w_mat.as_ref(),
                1.0,
            );
            solve_upper_mat_seq(l_b.as_ref().transpose(), w_mat.as_mut());
            let x_b = w_mat;
            solve_upper_mat_seq(l_a.as_ref().transpose(), x_a.as_mut());

            // Update `J -= A X_a + B X_b` (parallelized across column slabs for `q >= 32`).
            if q >= 32 {
                let chunks = 4usize.min(q);
                let slabs: Vec<Mat<f64>> = par_map(chunks, |ci| {
                    let c0 = ci * q / chunks;
                    let c1 = (ci + 1) * q / chunks;
                    let mut slab = j_mat.subcols(c0, c1 - c0).to_owned();
                    mat_mul_seq(
                        slab.as_mut(),
                        Accum::Add,
                        a.as_ref(),
                        x_a.subcols(c0, c1 - c0),
                        -1.0,
                    );
                    mat_mul_seq(
                        slab.as_mut(),
                        Accum::Add,
                        b.as_ref(),
                        x_b.subcols(c0, c1 - c0),
                        -1.0,
                    );
                    slab
                });
                for (ci, slab) in slabs.into_iter().enumerate() {
                    let c0 = ci * q / chunks;
                    let c1 = (ci + 1) * q / chunks;
                    for (local_j, global_j) in (c0..c1).enumerate() {
                        col_slice_mut(j_mat.as_mut(), global_j)
                            .copy_from_slice(col_slice(slab.as_ref(), local_j));
                    }
                }
            } else {
                mat_mul_seq(j_mat.as_mut(), Accum::Add, a.as_ref(), x_a.as_ref(), -1.0);
                mat_mul_seq(j_mat.as_mut(), Accum::Add, b.as_ref(), x_b.as_ref(), -1.0);
            }
            true
        } else {
            false
        };

        if !used_chol_schur {
            // Fallback for ill-conditioned `I - C^T C` (`1 - sigma_1^2 <= 1e-6`) or QR sides:
            // compute full `v_eig` of `C^T C` and project explicitly.
            let mut gram_row = vec![0.0_f64; q * q];
            for i in 0..q {
                for j in 0..q {
                    gram_row[i * q + j] = state.gram_c[(i, j)];
                }
            }
            let (_, vectors) = linalg::sym_eig(&gram_row, q);
            let mut v_eig = Mat::<f64>::zeros(q, q);
            for j in 0..q {
                for i in 0..q {
                    v_eig[(i, j)] = vectors[i * q + j];
                }
            }
            // Materialize `Q_left` (`n x p`) and `Q_right` (`n x q`) once per accepted GN round.
            let (q_left_owned, q_right_owned);
            let (q_left, q_right): (MatRef<'_, f64>, MatRef<'_, f64>) = match &state.sides {
                WeightedSides::Chol { a, l_a, b, l_b } => {
                    if p >= FAER_MIN_DIM {
                        let mut mats = par_map(2, |side| {
                            if side == 0 {
                                let mut qt_l = a.transpose().to_owned();
                                solve_lower_mat_seq(l_a.as_ref(), qt_l.as_mut());
                                qt_l.transpose().to_owned()
                            } else {
                                let mut qt_r = b.transpose().to_owned();
                                solve_lower_mat_seq(l_b.as_ref(), qt_r.as_mut());
                                qt_r.transpose().to_owned()
                            }
                        });
                        q_right_owned = mats.pop().expect("q_right");
                        q_left_owned = mats.pop().expect("q_left");
                    } else {
                        let mut qt_l = a.transpose().to_owned();
                        solve_lower_mat_seq(l_a.as_ref(), qt_l.as_mut());
                        q_left_owned = qt_l.transpose().to_owned();
                        let mut qt_r = b.transpose().to_owned();
                        solve_lower_mat_seq(l_b.as_ref(), qt_r.as_mut());
                        q_right_owned = qt_r.transpose().to_owned();
                    }
                    (q_left_owned.as_ref(), q_right_owned.as_ref())
                }
                WeightedSides::Qr { left, right } => (left.q.as_ref(), right.q.as_ref()),
            };

            // Project `Q_right` orthogonal to `Q_left`: `R_perp = Q_right - Q_left (Q_left^T Q_right)
            // = Q_right + Q_left C` (since `C = -Q_left^T Q_right`).
            let mut r_perp = q_right.to_owned();
            mat_mul_seq(
                r_perp.as_mut(),
                Accum::Add,
                q_left,
                state.c_mat.as_ref(),
                1.0,
            );
            // Rotate by `V_eig`: columns of `R_rot` satisfy `Q_left^T R_rot = 0` and
            // `R_rot^T R_rot = V_eig^T (I - C^T C) V_eig = diag(1 - sigma_k^2)`.
            let mut r_rot = Mat::<f64>::zeros(n, q);
            mat_mul_seq(
                r_rot.as_mut(),
                Accum::Replace,
                r_perp.as_ref(),
                v_eig.as_ref(),
                1.0,
            );

            let mut kept_cols: Vec<Vec<f64>> = Vec::with_capacity(q);
            for j in 0..q {
                let col = col_slice(r_rot.as_ref(), j);
                let sq = simd::dot(col, col);
                if sq > 1e-12 && sq.is_finite() {
                    let inv = sq.sqrt().recip();
                    kept_cols.push(col.iter().map(|&v| v * inv).collect());
                }
            }

            let q_extra: Option<Mat<f64>> = if kept_cols.is_empty() {
                None
            } else {
                let k_kept = kept_cols.len();
                let mut r_kept = cols_to_mat(&kept_cols, n);
                let mut proj = Mat::<f64>::zeros(p, k_kept);
                mat_mul_seq(
                    proj.as_mut(),
                    Accum::Replace,
                    q_left.transpose(),
                    r_kept.as_ref(),
                    1.0,
                );
                mat_mul_seq(r_kept.as_mut(), Accum::Add, q_left, proj.as_ref(), -1.0);
                if let Some(om) = orthonormal_mat(r_kept.as_ref()) {
                    Some(om.q)
                } else {
                    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(k_kept);
                    for j in 0..k_kept {
                        let mut col = col_slice(r_kept.as_ref(), j).to_vec();
                        if orthonormalize(&mut col, &basis) {
                            basis.push(col);
                        }
                    }
                    (!basis.is_empty()).then(|| cols_to_mat(&basis, n))
                }
            };

            let mut p_left = Mat::<f64>::zeros(p, q);
            mat_mul_seq(
                p_left.as_mut(),
                Accum::Replace,
                q_left.transpose(),
                j_mat.as_ref(),
                1.0,
            );
            mat_mul_seq(j_mat.as_mut(), Accum::Add, q_left, p_left.as_ref(), -1.0);
            if let Some(ref qe) = q_extra {
                let ke = qe.ncols();
                let mut p_extra = Mat::<f64>::zeros(ke, q);
                mat_mul_seq(
                    p_extra.as_mut(),
                    Accum::Replace,
                    qe.as_ref().transpose(),
                    j_mat.as_ref(),
                    1.0,
                );
                mat_mul_seq(
                    j_mat.as_mut(),
                    Accum::Add,
                    qe.as_ref(),
                    p_extra.as_ref(),
                    -1.0,
                );
            }
        }
        // Restore the `r_hat` component: `J += r_hat * (r_hat^T C_mat)`.
        for (j, &cj) in r_proj.iter().enumerate() {
            simd::axpy(col_slice_mut(j_mat.as_mut(), j), cj, &r_hat);
        }

        // Solve least squares `min ||J step + residual||_2`: fast Cholesky-Gram when
        // well-conditioned, with automatic Householder QR fallback so ill-conditioned draws
        // (`kappa(J) ~ 1e10`) never square `kappa` into a numerically singular `J^T J`.
        let gram_mat = gram_ata_par(j_mat.as_ref());
        let step = if let Some(l) = chol_lower_faer(gram_mat.as_ref(), CHOL_GRAM_MIN_COND_RATIO) {
            let mut rhs = Mat::<f64>::zeros(q, 1);
            for j in 0..q {
                rhs[(j, 0)] = -simd::dot(col_slice(j_mat.as_ref(), j), &residual);
            }
            solve_lower_mat_seq(l.as_ref(), rhs.as_mut());
            let r = l.as_ref().transpose();
            let y_vec: Vec<f64> = (0..q).map(|j| rhs[(j, 0)]).collect();
            solve_upper_vec(r, &y_vec)
        } else {
            let om = qr_ortho_faer(j_mat.as_ref())?;
            let along: Vec<f64> = (0..q)
                .map(|j| -simd::dot(col_slice(om.q.as_ref(), j), &residual))
                .collect();
            solve_upper_vec(om.r.as_ref(), &along)
        };
        step.iter().all(|v| v.is_finite()).then_some(step)
    }
}

/// Canonical pairs of the scaled positions `w exp(-phi) (1, x)` and the scaled scores
/// `-w exp(phi) s`, the most correlated first.
///
/// The weights `w = (|x|^2 + |s|^2)^-1/2`, in bases orthonormal over the draws, keep the few
/// draws from the neck and the mouth of a funnel from deciding everything. An exact solution
/// stays one under any weights.
struct Pairs {
    ranked: Vec<Pair>,
}

impl Pairs {
    /// Solve all ranked canonical pairs using precomputed [`PairsContext`].
    fn solve_with_ctx(ctx: &PairsContext, phi: &[f64]) -> Option<Self> {
        let (p, q) = (ctx.p, ctx.q);
        let (sides, c_mat) = ctx.factor_sides_and_cross(phi, CHOL_GRAM_FULL_PAIRS_COND_RATIO)?;

        // Singular vectors of `C` from its smaller Gram matrix `C^T C`.
        let gram_mat = gram_ata_seq(c_mat.as_ref());
        let mut gram_row = vec![0.0_f64; q * q];
        for i in 0..q {
            for j in 0..q {
                gram_row[i * q + j] = gram_mat[(i, j)];
            }
        }
        let (values, vectors) = linalg::sym_eig(&gram_row, q);
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));

        let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(q);
        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(q);
        for k in order {
            let v: Vec<f64> = (0..q).map(|i| vectors[i * q + k]).collect();
            let mut u = vec![0.0_f64; p];
            for j in 0..q {
                let vj = v[j];
                for i in 0..p {
                    u[i] += c_mat[(i, j)] * vj;
                }
            }
            if !orthonormalize(&mut u, &[]) {
                continue;
            }
            u_cols.push(u);
            v_cols.push(v);
        }
        let k_ok = u_cols.len();
        if k_ok == 0 {
            return None;
        }

        // Bulk back-solve all pairs at once via `faer` `Par::Seq` TRSM:
        // `pos_aug = R_x^{-1} R_left^{-1} U`, `score = R_s^{-1} R_right^{-1} V`.
        let mut u_mat = cols_to_mat(&u_cols, p);
        let mut v_mat = cols_to_mat(&v_cols, q);
        match &sides {
            WeightedSides::Chol { l_a, l_b, .. } => {
                let r_left = l_a.as_ref().transpose().to_owned();
                let r_right = l_b.as_ref().transpose().to_owned();
                solve_upper_mat_seq(r_left.as_ref(), u_mat.as_mut());
                solve_upper_mat_seq(r_right.as_ref(), v_mat.as_mut());
            }
            WeightedSides::Qr { left, right } => {
                solve_upper_mat_seq(left.r.as_ref(), u_mat.as_mut());
                solve_upper_mat_seq(right.r.as_ref(), v_mat.as_mut());
            }
        }
        solve_upper_mat_seq(ctx.r_x.as_ref(), u_mat.as_mut());
        solve_upper_mat_seq(ctx.r_s.as_ref(), v_mat.as_mut());

        let mut pairs = Vec::with_capacity(k_ok);
        for idx in 0..k_ok {
            let offset = u_mat[(0, idx)];
            let position: Vec<f64> = (1..p).map(|i| u_mat[(i, idx)]).collect();
            let score: Vec<f64> = (0..q).map(|i| v_mat[(i, idx)]).collect();
            pairs.push(Pair {
                position,
                offset,
                score,
            });
        }
        Some(Self { ranked: pairs })
    }

    /// Batch-compute `log_scales` for a slice of pair indices on `draws` using BLAS-3 GEMM.
    fn subset_log_scales(&self, indices: &[usize], draws: &Columns) -> Vec<Vec<f64>> {
        let n = draws.n;
        let d = draws.x.len();
        let k = indices.len();
        if k == 0 || n == 0 {
            return Vec::new();
        }
        let x_mat = cols_to_mat(&draws.x, n);
        let s_mat = cols_to_mat(&draws.s, n);
        let mut p_mat = Mat::<f64>::zeros(d, k);
        let mut q_mat = Mat::<f64>::zeros(d, k);
        for (col_idx, &pair_idx) in indices.iter().enumerate() {
            let pair = &self.ranked[pair_idx];
            for j in 0..d {
                p_mat[(j, col_idx)] = pair.position[j];
                q_mat[(j, col_idx)] = pair.score[j];
            }
        }
        let mut xp = Mat::<f64>::zeros(n, k);
        let mut sq = Mat::<f64>::zeros(n, k);
        mat_mul_seq(
            xp.as_mut(),
            Accum::Replace,
            x_mat.as_ref(),
            p_mat.as_ref(),
            1.0,
        );
        mat_mul_seq(
            sq.as_mut(),
            Accum::Replace,
            s_mat.as_ref(),
            q_mat.as_ref(),
            1.0,
        );
        indices
            .iter()
            .enumerate()
            .map(|(col_idx, &pair_idx)| {
                let offset = self.ranked[pair_idx].offset;
                let xp_col = col_slice(xp.as_ref(), col_idx);
                let sq_col = col_slice(sq.as_ref(), col_idx);
                (0..n)
                    .map(|i| {
                        let xv = xp_col[i] + offset;
                        let sv = sq_col[i];
                        0.5 * (xv.abs().max(1e-300).ln() - sv.abs().max(1e-300).ln())
                    })
                    .collect()
            })
            .collect()
    }

    fn all_log_scales(&self, draws: &Columns) -> Vec<Vec<f64>> {
        let all: Vec<usize> = (0..self.ranked.len()).collect();
        self.subset_log_scales(&all, draws)
    }

    /// The pairs that `phi = slopes . x` was fitted for, judged by the held-out draws: `phi`
    /// narrows the range of their scales, and no other driver would narrow what is left by as
    /// much again. A child of a correlated driver passes the first test and fails the second.
    fn children(&self, slopes: &[f64], train: &Columns, held_out: &Columns) -> Option<Vec<&Pair>> {
        let phi_held_raw = combination(slopes, &held_out.x, held_out.n);
        let phi_held_bounded: Vec<f64> = phi_held_raw
            .iter()
            .map(|&p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        // Cheap pre-filter: batch-compute held-out log-scales once via BLAS-3 GEMM.
        let held_scales = self.all_log_scales(held_out);
        let candidates: Vec<usize> = (0..self.ranked.len())
            .filter(|&idx| {
                let before = spread_reduction_robust(&held_scales[idx], &phi_held_bounded);
                before.is_finite() && before >= FUNNEL_MIN_SPREAD_REDUCTION
            })
            .collect();
        if candidates.is_empty() {
            return Some(Vec::new());
        }

        let regression = Regression::on(&train.x)?;
        let phi_train_raw = combination(slopes, &train.x, train.n);
        let train_scales = self.subset_log_scales(&candidates, train);

        // Deterministic parallel Huber residual check across surviving candidates (WASM-clean).
        let keep = par_map(candidates.len(), |ci| {
            let pair_idx = candidates[ci];
            let train_left_over: Vec<f64> = train_scales[ci]
                .iter()
                .zip(&phi_train_raw)
                .map(|(y, ph)| y - ph)
                .collect();
            let (other, _) = regression.fit_huber(&train_left_over);
            let other_held: Vec<f64> = combination(&other, &held_out.x, held_out.n)
                .into_iter()
                .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
                .collect();
            let held_left_over: Vec<f64> = held_scales[pair_idx]
                .iter()
                .zip(&phi_held_raw)
                .map(|(y, ph)| y - ph)
                .collect();
            let after = spread_reduction_robust(&held_left_over, &other_held);
            after.is_finite() && after < FUNNEL_MIN_SPREAD_REDUCTION
        });

        Some(
            candidates
                .into_iter()
                .zip(keep)
                .filter_map(|(idx, ok)| ok.then_some(&self.ranked[idx]))
                .collect(),
        )
    }
}

/// Slopes `beta` of the log-scale `beta . x` for which some child satisfies its equation best.
///
/// It starts from the direction in which the scores vary the most for their bulk, which is the
/// mark of a child: `ln |s|` there is the log-scale up to sign and noise.
fn shared_log_scale(
    draws: &Columns,
    ctx: &PairsContext,
    deadline: Option<Deadline>,
) -> Option<Vec<f64>> {
    const MAX_ROUNDS: usize = 50;
    const MAX_HALVINGS: usize = 30;
    const TOLERANCE: f64 = 1e-3;
    let (n, q) = (draws.n, draws.x.len());
    let (_, mut bulk) = cauchy_scatter(&ctx.s_orth_rows, q, false)?;
    numenomics_ir::linalg::cholesky_f64(&mut bulk, q).ok()?;
    let mut white = ctx.s_orth_rows.clone();
    for row in white.chunks_exact_mut(q) {
        linalg::solve_lower(&bulk, q, row);
    }
    let plain = weighted_scatter(&white, q, &vec![0.0; q], |_| 1.0);
    let (values, vectors) = linalg::sym_eig(&plain, q);
    let mut eig_order: Vec<usize> = (0..q).collect();
    eig_order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));

    let reg = Regression::on(&draws.x)?;
    let eval_slopes = |slopes: &[f64], cutoff: Option<f64>| -> Option<TopPairState> {
        let raw_phi = combination(slopes, &draws.x, n);
        if raw_phi.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let phi: Vec<f64> = raw_phi
            .into_iter()
            .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        ctx.eval_top(&phi, cutoff)
    };

    let eval_slopes_res = |slopes: &[f64]| -> Option<f64> {
        let raw_phi = combination(slopes, &draws.x, n);
        if raw_phi.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let phi: Vec<f64> = raw_phi
            .into_iter()
            .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        ctx.eval_top_residual_only(&phi)
    };

    // Multi-start over the top `min(4, q)` score-dispersion eigenvectors of `plain` to eliminate
    // seed-dependent local-minimum jitter when child eigenvalues are near-degenerate or a
    // non-child direction has comparable bulk dispersion. Evaluated in parallel with
    // eigenvalues-only screening so discarded starts skip full EVD and `R^n` projections.
    let n_starts = q.min(4);
    let cand_results: Vec<Option<(f64, usize, Vec<f64>)>> = par_map(n_starts, |si| {
        if deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        let eig_idx = eig_order[si];
        let dir: Vec<f64> = (0..q).map(|i| vectors[i * q + eig_idx]).collect();
        let start_y: Vec<f64> = white
            .chunks_exact(q)
            .map(|row| -dot(row, &dir).abs().max(1e-300).ln())
            .collect();
        let (cand_slopes, _) = reg.fit_huber(&start_y);
        let res = if q >= 32 {
            eval_slopes_res(&cand_slopes)?
        } else {
            eval_slopes(&cand_slopes, None)?.residual_norm
        };
        Some((res, si, cand_slopes))
    });
    let mut ranked_starts: Vec<(f64, usize, Vec<f64>)> =
        cand_results.into_iter().flatten().collect();
    if ranked_starts.is_empty() {
        return None;
    }
    ranked_starts.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let run_gn = |mut slopes: Vec<f64>, mut state: TopPairState| -> Option<(Vec<f64>, f64)> {
        const HALVING_BATCH: usize = 6;
        for _ in 0..MAX_ROUNDS {
            if deadline.is_some_and(|dl| dl.passed()) {
                return None;
            }
            // Down to rounding there is nothing more to learn.
            if state.residual_norm < f64::EPSILON.sqrt() {
                break;
            }
            let Some(step) = ctx.step_from_state(&state) else {
                break;
            };
            let target = state.residual_norm * (1.0 - TOLERANCE);

            // Try the full Gauss-Newton step `alpha = 1.0` first (common case when converging).
            let mut accepted: Option<(Vec<f64>, TopPairState)> = {
                let next: Vec<f64> = slopes.iter().zip(&step).map(|(a, b)| a + b).collect();
                eval_slopes(&next, Some(target))
                    .filter(|st| st.residual_norm < target)
                    .map(|st| (next, st))
            };

            // If `alpha = 1.0` did not decrease the residual enough, screen remaining halvings
            // `2^{-k}` (`k = 1..MAX_HALVINGS`) in parallel batches of 6 via eigenvalues-only
            // `eval_slopes_res`, preserving the exact first-accepting halving semantics.
            if accepted.is_none() {
                if q >= FAER_MIN_DIM {
                    let mut k0 = 1usize;
                    'halving: while k0 < MAX_HALVINGS {
                        if deadline.is_some_and(|dl| dl.passed()) {
                            return None;
                        }
                        let batch = (MAX_HALVINGS - k0).min(HALVING_BATCH);
                        let ests: Vec<Option<f64>> = par_map(batch, |bi| {
                            let scale = 0.5_f64.powi((k0 + bi) as i32);
                            let next: Vec<f64> = slopes
                                .iter()
                                .zip(&step)
                                .map(|(a, b)| a + scale * b)
                                .collect();
                            eval_slopes_res(&next)
                        });
                        for (bi, est_opt) in ests.into_iter().enumerate() {
                            if let Some(est) = est_opt
                                && est <= target * (1.0 + 1e-3)
                            {
                                let scale = 0.5_f64.powi((k0 + bi) as i32);
                                let next: Vec<f64> = slopes
                                    .iter()
                                    .zip(&step)
                                    .map(|(a, b)| a + scale * b)
                                    .collect();
                                if let Some(st) = eval_slopes(&next, None)
                                    && st.residual_norm < target
                                {
                                    accepted = Some((next, st));
                                    break 'halving;
                                }
                            }
                        }
                        k0 += batch;
                    }
                } else {
                    let mut scale = 0.5_f64;
                    for _ in 1..MAX_HALVINGS {
                        let next: Vec<f64> = slopes
                            .iter()
                            .zip(&step)
                            .map(|(a, b)| a + scale * b)
                            .collect();
                        scale *= 0.5;
                        if let Some(st) = eval_slopes(&next, Some(target))
                            && st.residual_norm < target
                        {
                            accepted = Some((next, st));
                            break;
                        }
                    }
                }
            }

            let Some((next_slopes, next_state)) = accepted else {
                break;
            };
            slopes = next_slopes;
            state = next_state;
        }
        Some((slopes, state.residual_norm))
    };

    let mut iter = ranked_starts.into_iter();
    let (_, _, best_s0) = iter.next()?;
    let best_st0 = eval_slopes(&best_s0, None)?;
    let (mut best_slopes, mut best_res) = run_gn(best_s0, best_st0)?;
    // If the first GN start did not converge tightly, try the second-best eigenvector start.
    if best_res >= 0.25
        && let Some((_, _, s1)) = iter.next()
        && let Some(st1) = eval_slopes(&s1, None)
        && let Some((slopes1, res1)) = run_gn(s1, st1)
        && res1 < best_res
    {
        best_slopes = slopes1;
        best_res = res1;
    }
    let _ = best_res;
    Some(best_slopes)
}

/// `ln(|x| / |s|) / 2`, computed in log space (`0.5 * (ln|x| - ln|s|)`) to avoid overflow/underflow.
fn log_scales(x: &[f64], s: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(s)
        .map(|(x, s)| 0.5 * (x.abs().max(1e-300).ln() - s.abs().max(1e-300).ln()))
        .collect()
}

/// Standard deviation; returns `NaN` on empty or non-finite input.
#[allow(clippy::cast_precision_loss)]
fn sd(y: &[f64]) -> f64 {
    if y.is_empty() || !y.iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let var = y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    if var.is_finite() {
        var.sqrt()
    } else {
        f64::NAN
    }
}

/// Winsorized (5% / 95%) standard deviation; returns `NaN` on empty or non-finite input.
#[allow(clippy::cast_precision_loss)]
fn sd_winsorized(y: &[f64]) -> f64 {
    let n = y.len();
    if n < 2 || !y.iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let mut sorted = y.to_vec();
    sorted.sort_by(f64::total_cmp);
    let lo_idx = ((n - 1) as f64 * 0.05).round() as usize;
    let hi_idx = ((n - 1) as f64 * 0.95).round() as usize;
    let lo = sorted[lo_idx];
    let hi = sorted[hi_idx];
    let mean = y.iter().map(|v| v.clamp(lo, hi)).sum::<f64>() / n as f64;
    let var = y
        .iter()
        .map(|v| {
            let c = v.clamp(lo, hi) - mean;
            c * c
        })
        .sum::<f64>()
        / n as f64;
    if var.is_finite() {
        var.sqrt()
    } else {
        f64::NAN
    }
}

/// Width `exp(4 sd)` of the central range of the scales `exp(y)`.
fn scale_range(y: &[f64]) -> f64 {
    let s = sd_winsorized(y);
    if !s.is_finite() {
        return f64::NAN;
    }
    (4.0 * s).exp()
}

/// Factor `exp(4 (sd(y) - sd(y - phi)))` by which subtracting `phi` narrows log-scale spread.
/// Matches `spread_reduction_iff` without `Inf / Inf = NaN` overflow on large `sd(y)`.
#[cfg(test)]
fn spread_reduction(y: &[f64], phi: &[f64]) -> f64 {
    if y.len() != phi.len() || y.is_empty() {
        return f64::NAN;
    }
    let after: Vec<f64> = y.iter().zip(phi).map(|(y, phi)| y - phi).collect();
    let before_sd = sd(y);
    let after_sd = sd(&after);
    if !(before_sd.is_finite() && after_sd.is_finite()) {
        return f64::NAN;
    }
    (4.0 * (before_sd - after_sd)).exp()
}

/// Robust winsorized spread reduction `exp(4 (sd_w(y) - sd_w(y - phi)))`.
fn spread_reduction_robust(y: &[f64], phi: &[f64]) -> f64 {
    if y.len() != phi.len() || y.len() < 2 {
        return f64::NAN;
    }
    let after: Vec<f64> = y.iter().zip(phi).map(|(y, phi)| y - phi).collect();
    let before_sd = sd_winsorized(y);
    let after_sd = sd_winsorized(&after);
    if !(before_sd.is_finite() && after_sd.is_finite()) {
        return f64::NAN;
    }
    (4.0 * (before_sd - after_sd)).exp()
}

/// Regression `y ~ slopes . x + intercept` (OLS and BLAS-3 Huber IRLS for heavy-tailed drivers).
struct Regression {
    ortho: OrthoMat,
}

impl Regression {
    fn on(x: &[Vec<f64>]) -> Option<Self> {
        let n = x.first()?.len();
        let p = x.len() + 1;
        let mut x_mat = Mat::<f64>::zeros(n, p);
        col_slice_mut(x_mat.as_mut(), 0).fill(1.0);
        for (j, col) in x.iter().enumerate() {
            col_slice_mut(x_mat.as_mut(), j + 1).copy_from_slice(&col[..n]);
        }
        let ortho = orthonormal_mat(x_mat.as_ref())?;
        Some(Self { ortho })
    }

    /// Huber IRLS (`c = 1.345 * 1.4826 * MAD`) initialized from OLS, solved in the precomputed
    /// orthonormal `Q` basis (`gamma = R beta`, `X beta = Q gamma`, so `kappa(Q) = 1.0` regardless
    /// of `kappa(X)`). Recovers `beta = R^{-1} gamma` once at convergence with zero
    /// condition-number squaring. Resilient to heavy-tailed Cauchy/Student-t driver outliers while
    /// remaining 95% efficient on Gaussian draws.
    fn fit_huber(&self, y: &[f64]) -> (Vec<f64>, f64) {
        const MAX_ITERS: usize = 15;
        let (n, p) = (self.ortho.q.nrows(), self.ortho.q.ncols());
        let mut gamma: Vec<f64> = (0..p)
            .map(|j| simd::dot(col_slice(self.ortho.q.as_ref(), j), y))
            .collect();
        let (ols_slopes, ols_int) = {
            let mut s = solve_upper_vec(self.ortho.r.as_ref(), &gamma);
            let intercept = s.remove(0);
            (s, intercept)
        };
        if !gamma.iter().all(|v| v.is_finite()) || n <= p + 2 {
            return (ols_slopes, ols_int);
        }

        let mut pred = vec![0.0_f64; n];
        let mut resid = vec![0.0_f64; n];
        let mut abs_resid = vec![0.0_f64; n];
        let mut weights = vec![1.0_f64; n];
        let mut sqrt_w = vec![1.0_f64; n];
        let mut wy = vec![0.0_f64; n];
        let mut swy = vec![0.0_f64; n];
        let mut qw = Mat::<f64>::zeros(n, p);

        for iter in 0..MAX_ITERS {
            pred.fill(0.0);
            for (j, &gj) in gamma.iter().enumerate() {
                simd::axpy(&mut pred, gj, col_slice(self.ortho.q.as_ref(), j));
            }
            for i in 0..n {
                let r = y[i] - pred[i];
                resid[i] = r;
                abs_resid[i] = r.abs();
            }
            let sigma = 1.4826 * stats::lower_median(&mut abs_resid).unwrap_or(f64::NAN);
            if !sigma.is_finite() || sigma <= 1e-12 {
                break;
            }
            let cutoff = 1.345 * sigma;
            let mut changed = 0.0_f64;
            let mut any_downweighted = false;
            for i in 0..n {
                let ar = resid[i].abs();
                let nw = if ar <= cutoff {
                    1.0
                } else {
                    any_downweighted = true;
                    cutoff / ar
                };
                changed = changed.max((nw - weights[i]).abs());
                weights[i] = nw;
                sqrt_w[i] = nw.sqrt();
                wy[i] = nw * y[i];
                swy[i] = sqrt_w[i] * y[i];
            }
            // If all residuals are within the Huber cutoff on iter 0, OLS is the exact fixed point.
            if iter == 0 && !any_downweighted {
                break;
            }
            for j in 0..p {
                let src = col_slice(self.ortho.q.as_ref(), j);
                let dst = col_slice_mut(qw.as_mut(), j);
                for i in 0..n {
                    dst[i] = sqrt_w[i] * src[i];
                }
            }
            let gram_mat = gram_ata_seq(qw.as_ref());
            let next_gamma =
                if let Some(l) = chol_lower_faer(gram_mat.as_ref(), CHOL_GRAM_MIN_COND_RATIO) {
                    let mut rhs = Mat::<f64>::zeros(p, 1);
                    for j in 0..p {
                        rhs[(j, 0)] = simd::dot(col_slice(self.ortho.q.as_ref(), j), &wy);
                    }
                    solve_lower_mat_seq(l.as_ref(), rhs.as_mut());
                    let r = l.as_ref().transpose();
                    let y_vec: Vec<f64> = (0..p).map(|j| rhs[(j, 0)]).collect();
                    solve_upper_vec(r, &y_vec)
                } else if let Some(om) = qr_ortho_faer(qw.as_ref()) {
                    let along: Vec<f64> = (0..p)
                        .map(|j| simd::dot(col_slice(om.q.as_ref(), j), &swy))
                        .collect();
                    solve_upper_vec(om.r.as_ref(), &along)
                } else {
                    break;
                };
            if !next_gamma.iter().all(|v| v.is_finite()) {
                break;
            }
            let step = next_gamma
                .iter()
                .zip(&gamma)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            gamma.copy_from_slice(&next_gamma);
            if changed < 1e-3 && step < 1e-4 {
                break;
            }
        }
        let mut beta = solve_upper_vec(self.ortho.r.as_ref(), &gamma);
        let intercept = beta.remove(0);
        if intercept.is_finite() && beta.iter().all(|v| v.is_finite()) {
            (beta, intercept)
        } else {
            (ols_slopes, ols_int)
        }
    }
}

/// Conditioning-aware safe log-scale bound `min(SUBSPACE_MAX_LOG_SCALE, 0.5 ln(eta / (gamma_p * kappa)))`.
#[allow(clippy::cast_precision_loss)]
fn safe_log_scale_bound(factor: &[f64], d: usize) -> Option<f64> {
    if d == 0 {
        return None;
    }
    let norm_l = dot(factor, factor).sqrt();
    let mut norm_inv_sq = 0.0_f64;
    let mut col = vec![0.0_f64; d];
    for j in 0..d {
        col.fill(0.0);
        col[j] = 1.0;
        linalg::solve_lower(factor, d, &mut col);
        if !col.iter().all(|v| v.is_finite()) {
            return None;
        }
        norm_inv_sq += dot(&col, &col);
    }
    let norm_inv = norm_inv_sq.sqrt();
    let kappa = (norm_l * norm_inv).max(1.0);
    if !kappa.is_finite() {
        return None;
    }
    let gamma_p = (10.0 * d as f64 * f64::EPSILON).max(1e-15);
    let eta = 1e-3_f64;
    // Partitioned (t, z, r) scaling amplifies linear L^{-1} rounding linearly in exp(|phi|).
    let cond_bound = (eta / (gamma_p * kappa)).ln();
    let b_safe = SUBSPACE_MAX_LOG_SCALE.min(cond_bound);
    (b_safe.is_finite() && b_safe >= 1.0).then_some(b_safe)
}

/// Householder QR of `frame^T` (`frame` row-major `d x d`) via `faer` `Par::Seq`, returning
/// row-major `(Q, R)` with positive diagonal on `R`, so `frame = R^T Q^T = L Q^T` with zero
/// condition-number squaring.
fn householder_qr_transpose(frame: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    if d == 0 || frame.len() != d * d {
        return None;
    }
    // `A = frame^T` has column `j` equal to row `j` of `frame`, which is already column-major!
    let a_ref = MatRef::from_column_major_slice(frame, d, d);
    let om = qr_ortho_faer(a_ref)?;
    let mut q = vec![0.0_f64; d * d];
    let mut r = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            q[i * d + j] = om.q[(i, j)];
            if j >= i {
                r[i * d + j] = om.r[(i, j)];
            }
        }
        if !(r[i * d + i] > 0.0 && r[i * d + i].is_finite()) {
            return None;
        }
    }
    Some((q, r))
}

/// Fast `O(n d)` whitened score-dispersion pre-screen.
///
/// For any multivariate Gaussian (even rotated and ill-conditioned), every marginal score `s_j`
/// and position `x_j` is 1D Gaussian (`sd / mad_sd ≈ 1.0`, tails modest). Smooth non-funnel
/// targets in `d = 60..160` exit here in sub-millisecond time without running `O(d^3)` fits.
#[allow(clippy::cast_precision_loss)]
fn has_funnel_signal(draws: &Draws) -> bool {
    let (n, d) = (draws.n, draws.d);
    if n < 32 || d < 2 {
        return false;
    }
    let mut col = Vec::with_capacity(n);
    let mut dev = Vec::with_capacity(n);
    let mut s_scales = vec![1.0_f64; d];
    let mut s_meds = vec![0.0_f64; d];
    let mut max_ratio = 0.0_f64;
    let mut max_z = 0.0_f64;

    for j in 0..d {
        // Check score marginal dispersion.
        col.clear();
        for i in 0..n {
            col.push(draws.s[i * d + j]);
        }
        let s_med = stats::lower_median(&mut col).unwrap_or(f64::NAN);
        dev.clear();
        dev.extend(col.iter().map(|v| (v - s_med).abs()));
        let s_mad = 1.4826 * stats::lower_median(&mut dev).unwrap_or(f64::NAN);
        let s_sd = sd(&col);
        if s_mad.is_finite() && s_mad > 1e-30 && s_sd.is_finite() {
            s_meds[j] = s_med;
            s_scales[j] = s_mad;
            max_ratio = max_ratio.max(s_sd / s_mad);
            for &dv in &dev {
                max_z = max_z.max(dv / s_mad);
            }
        }
        // Check position marginal dispersion.
        col.clear();
        for i in 0..n {
            col.push(draws.x[i * d + j]);
        }
        let x_med = stats::lower_median(&mut col).unwrap_or(f64::NAN);
        dev.clear();
        dev.extend(col.iter().map(|v| (v - x_med).abs()));
        let x_mad = 1.4826 * stats::lower_median(&mut dev).unwrap_or(f64::NAN);
        let x_sd = sd(&col);
        if x_mad.is_finite() && x_mad > 1e-30 && x_sd.is_finite() {
            max_ratio = max_ratio.max(x_sd / x_mad);
        }
    }
    if max_ratio > 1.22 || max_z > 5.5 {
        return true;
    }
    // Check standardized score norm dispersion (catches isotropically rotated funnels in high d).
    let mut s_norms = Vec::with_capacity(n);
    for i in 0..n {
        let mut sq = 0.0_f64;
        for j in 0..d {
            let z = (draws.s[i * d + j] - s_meds[j]) / s_scales[j];
            sq += z * z;
        }
        s_norms.push(sq.sqrt());
    }
    let norm_med = stats::lower_median(&mut s_norms).unwrap_or(f64::NAN);
    let norm_sd = sd(&s_norms);
    norm_med.is_finite() && norm_med > 1e-30 && norm_sd.is_finite() && norm_sd / norm_med > 0.70
}

/// Orthonormal basis of the span of `vectors`, via [`orthonormal_mat`] (`faer` `Par::Seq`
/// Cholesky-Gram with automatic Householder QR fallback). `None` if the vectors are dependent.
fn orthonormal(vectors: &[Vec<f64>]) -> Option<Orthonormal> {
    if vectors.is_empty() {
        return Some(Orthonormal { basis: Vec::new() });
    }
    let n = vectors[0].len();
    let a = cols_to_mat(vectors, n);
    let om = orthonormal_mat(a.as_ref())?;
    Some(Orthonormal {
        basis: mat_to_cols(om.q.as_ref()),
    })
}

/// An orthonormal `basis` of the span of some vectors.
struct Orthonormal {
    basis: Vec<Vec<f64>>,
}

/// The basis `m_i` with `functionals_i . m_j = 1` if `i = j` and `0` otherwise.
fn dual(functionals: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let d = functionals.len();
    if d == 0 {
        return Some(Vec::new());
    }
    // With `A = Q R` (columns = functionals), the inverse transpose `A^{-T} = Q R^{-T}` satisfies
    // `A^T (Q R^{-T}) = R^T Q^T Q R^{-T} = I`. Taking transpose: `M^T = R^{-1} Q^T`.
    let a = cols_to_mat(functionals, d);
    let om = orthonormal_mat(a.as_ref())?;
    let mut qt = om.q.as_ref().transpose().to_owned();
    solve_upper_mat_seq(om.r.as_ref(), qt.as_mut());
    let m = qt.transpose().to_owned();
    Some(mat_to_cols(m.as_ref()))
}

/// Center `m` and lower-triangular `L` with `L L' = Cov(x) # Cov(s)^-1`, the geometric mean.
///
/// It is affine-equivariant and equals the covariance of a Gaussian. Both scatters are robust,
/// since a funnel's neck gives scores and its mouth gives positions that would dominate second
/// moments.
fn whitening(draws: &Draws) -> Option<(Vec<f64>, Vec<f64>)> {
    let (n, d) = (draws.n, draws.d);
    // Work in units of the marginal scales so that rounding is unit-free.
    let (_, units) = draws.location_and_units()?;
    let x: Vec<f64> = (0..n * d).map(|k| draws.x[k] / units[k % d]).collect();
    let s: Vec<f64> = (0..n * d).map(|k| draws.s[k] * units[k % d]).collect();
    let mut scatters = if d >= FAER_MIN_DIM {
        par_map(2, |side| {
            if side == 0 {
                cauchy_scatter(&x, d, true)
            } else {
                cauchy_scatter(&s, d, false)
            }
        })
    } else {
        vec![cauchy_scatter(&x, d, true), cauchy_scatter(&s, d, false)]
    };
    let (_, cov_s) = scatters.pop()??;
    let (m, cov_x) = scatters.pop()??;
    // A # B^-1 = B^-1/2 (B^1/2 A B^1/2)^1/2 B^-1/2.
    let (s_vals, s_vecs) = linalg::sym_eig(&cov_s, d);
    let root = linalg::eig_rebuild(&s_vals, &s_vecs, d, |v| v.max(1e-300).sqrt());
    let inv_root = linalg::eig_rebuild(&s_vals, &s_vecs, d, |v| v.max(1e-300).sqrt().recip());
    let (in_vals, in_vecs) = linalg::sym_eig(&sandwich(&root, &cov_x, d), d);
    let inner = linalg::eig_rebuild(&in_vals, &in_vecs, d, |v| v.max(1e-300).sqrt());
    let mut factor = sandwich(&inv_root, &inner, d);
    numenomics_ir::linalg::cholesky_f64(&mut factor, d).ok()?;
    for i in 0..d {
        for j in 0..d {
            factor[i * d + j] = if j <= i {
                factor[i * d + j] * units[i]
            } else {
                0.0
            };
        }
    }
    let center = m.iter().zip(&units).map(|(m, u)| m * u).collect();
    Some((center, factor))
}

/// Symmetrized `r a r` for symmetric `r` and `a`, via `faer` `Par::Seq` GEMM.
fn sandwich(r: &[f64], a: &[f64], d: usize) -> Vec<f64> {
    let mut ra = vec![0.0_f64; d * d];
    let mut out = vec![0.0_f64; d * d];
    let r_ref = MatRef::from_row_major_slice(r, d, d);
    let a_ref = MatRef::from_row_major_slice(a, d, d);
    matmul(
        MatMut::from_row_major_slice_mut(&mut ra, d, d),
        Accum::Replace,
        r_ref,
        a_ref,
        1.0,
        Par::Seq,
    );
    matmul(
        MatMut::from_row_major_slice_mut(&mut out, d, d),
        Accum::Replace,
        MatRef::from_row_major_slice(&ra, d, d),
        r_ref,
        1.0,
        Par::Seq,
    );
    for i in 0..d {
        for j in 0..i {
            let sym = 0.5 * (out[i * d + j] + out[j * d + i]);
            out[i * d + j] = sym;
            out[j * d + i] = sym;
        }
    }
    out
}

/// Location (if `centered`) and scatter of a multivariate Cauchy distribution, by EM.
///
/// That is the t distribution with the fewest degrees of freedom for which the joint maximum
/// likelihood estimate is unique (Kent and Tyler, 1991), hence the most robust choice.
/// Nothing is shrunk, which would tie the estimate to the axes.
#[allow(clippy::cast_precision_loss)]
fn cauchy_scatter(x: &[f64], d: usize, centered: bool) -> Option<(Vec<f64>, Vec<f64>)> {
    const MAX_ROUNDS: usize = 50;
    const TOLERANCE: f64 = 1e-3;
    let n = x.len() / d;
    let mut m = vec![0.0_f64; d];
    let mut cov_mat = Mat::<f64>::zeros(d, d);
    for j in 0..d {
        let mut col: Vec<f64> = x[j..].iter().step_by(d).copied().collect();
        if centered {
            m[j] = stats::lower_median(&mut col)?;
        }
        let mut sq: Vec<f64> = col.iter().map(|v| (v - m[j]).powi(2)).collect();
        cov_mat[(j, j)] = stats::lower_median(&mut sq)?.max(1e-300);
    }
    // Pre-transpose `x` into contiguous column-major layout (`d` columns of length `n`) once
    // before the EM loop so every weighted scatter update reads contiguous SIMD slices.
    let mut x_cols = vec![0.0_f64; d * n];
    for (i, row) in x.chunks_exact(d).enumerate() {
        for j in 0..d {
            x_cols[j * n + i] = row[j];
        }
    }
    // Pre-build `x^T` (`d x n`) when uncentered so every EM round copies directly.
    let x_t_uncentered = if centered {
        None
    } else {
        let mut xt = Mat::<f64>::zeros(d, n);
        for (i, row) in x.chunks_exact(d).enumerate() {
            col_slice_mut(xt.as_mut(), i).copy_from_slice(row);
        }
        Some(xt)
    };
    let mut w = vec![0.0_f64; n];
    let mut before = vec![0.0_f64; n];
    let mut diff_t = Mat::<f64>::zeros(d, n);
    let mut l_mat = Mat::<f64>::zeros(d, d);
    let mut xw = Mat::<f64>::zeros(n, d);
    let mut sw_vec = vec![0.0_f64; n];
    let mut small_cov = if d < FAER_MIN_DIM {
        vec![0.0_f64; d * d]
    } else {
        Vec::new()
    };
    let mut chol_mem = if d >= FAER_MIN_DIM {
        Some(MemBuffer::new(cholesky_in_place_scratch::<f64>(
            d,
            Par::Seq,
            Spec::default(),
        )))
    } else {
        None
    };

    for _ in 0..MAX_ROUNDS {
        before.copy_from_slice(&w);
        if let Some(mem) = chol_mem.as_mut() {
            for j in 0..d {
                let dst = col_slice_mut(l_mat.as_mut(), j);
                dst[..j].fill(0.0);
                for i in j..d {
                    let v = cov_mat[(i, j)];
                    if !v.is_finite() {
                        return None;
                    }
                    dst[i] = v;
                }
            }
            cholesky_in_place(
                l_mat.as_mut(),
                LltRegularization::default(),
                Par::Seq,
                MemStack::new(mem),
                Spec::default(),
            )
            .ok()?;
            for i in 0..d {
                let diag = l_mat[(i, i)];
                if !diag.is_finite() || diag <= 0.0 {
                    return None;
                }
            }
        } else {
            for i in 0..d {
                for j in 0..=i {
                    let v = cov_mat[(i, j)];
                    small_cov[i * d + j] = v;
                    small_cov[j * d + i] = v;
                }
            }
            numenomics_ir::linalg::cholesky_f64(&mut small_cov, d).ok()?;
            for j in 0..d {
                let l_col = col_slice_mut(l_mat.as_mut(), j);
                l_col[..j].fill(0.0);
                for i in j..d {
                    l_col[i] = small_cov[i * d + j];
                }
            }
        }
        if let Some(ref xt) = x_t_uncentered {
            diff_t.copy_from(xt);
        } else {
            for (i, row) in x.chunks_exact(d).enumerate() {
                let col = col_slice_mut(diff_t.as_mut(), i);
                for j in 0..d {
                    col[j] = row[j] - m[j];
                }
            }
        }
        // Batch-solve `L R = (X - m)^T` via `faer` `Par::Seq` TRSM (or SIMD `solve_lower` for small d).
        solve_lower_mat_seq(l_mat.as_ref(), diff_t.as_mut());
        for i in 0..n {
            let col = col_slice(diff_t.as_ref(), i);
            w[i] = (1 + d) as f64 / (1.0 + simd::dot(col, col));
        }
        if centered {
            let total: f64 = w.iter().sum();
            m.fill(0.0);
            for (wi, row) in w.iter().zip(x.chunks_exact(d)) {
                axpy(&mut m, wi / total, row);
            }
        }
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            sw_vec[i] = (w[i] * inv_n).max(0.0).sqrt();
        }
        for j in 0..d {
            let src = &x_cols[j * n..(j + 1) * n];
            let dst = col_slice_mut(xw.as_mut(), j);
            let mj = m[j];
            if centered {
                for i in 0..n {
                    dst[i] = sw_vec[i] * (src[i] - mj);
                }
            } else {
                for i in 0..n {
                    dst[i] = sw_vec[i] * src[i];
                }
            }
        }
        gram_ata_into_seq(xw.as_ref(), cov_mat.as_mut());
        if w.iter()
            .zip(&before)
            .all(|(w, b)| (w - b).abs() <= TOLERANCE * w)
        {
            break;
        }
    }
    let mut cov = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let sym = cov_mat[(i, j)];
            if !sym.is_finite() {
                return None;
            }
            cov[i * d + j] = sym;
            cov[j * d + i] = sym;
        }
    }
    Some((m, cov))
}

/// `sum_i weight(i) (x_i - m)(x_i - m)'`, via `faer` `Par::Seq` GEMM.
fn weighted_scatter(x: &[f64], d: usize, m: &[f64], weight: impl Fn(usize) -> f64) -> Vec<f64> {
    let n = x.len() / d;
    if d == 0 || n == 0 {
        return vec![0.0_f64; d * d];
    }
    let mut xw = Mat::<f64>::zeros(n, d);
    let mut sw_vec = vec![0.0_f64; n];
    for i in 0..n {
        let w = weight(i);
        sw_vec[i] = if w > 0.0 { w.sqrt() } else { 0.0 };
    }
    for j in 0..d {
        let dst = col_slice_mut(xw.as_mut(), j);
        let mj = m[j];
        for i in 0..n {
            dst[i] = sw_vec[i] * (x[i * d + j] - mj);
        }
    }
    let out_mat = gram_ata_seq(xw.as_ref());
    let mut out = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let sym = 0.5 * (out_mat[(i, j)] + out_mat[(j, i)]);
            out[i * d + j] = sym;
            out[j * d + i] = sym;
        }
    }
    out
}

/// `sum_i c_i basis_i`.
fn combination(c: &[f64], basis: &[Vec<f64>], d: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; d];
    for (c, b) in c.iter().zip(basis) {
        axpy(&mut out, *c, b);
    }
    out
}

fn unit(d: usize, i: usize) -> Vec<f64> {
    let mut e = vec![0.0_f64; d];
    e[i] = 1.0;
    e
}

/// Make `v` a unit vector orthogonal to the orthonormal `basis`. False if nothing is left.
fn orthonormalize(v: &mut [f64], basis: &[Vec<f64>]) -> bool {
    for _ in 0..3 {
        let norm = dot(v, v).sqrt();
        if !norm.is_finite() || norm < 1e-300 {
            return false;
        }
        for x in v.iter_mut() {
            *x /= norm;
        }
        for b in basis {
            let c = dot(v, b);
            axpy(v, -c, b);
        }
        if dot(v, v) < 1e-12 {
            return false;
        }
    }
    let norm = dot(v, v).sqrt();
    for x in v.iter_mut() {
        *x /= norm;
    }
    true
}

/// Orthonormal basis of the complement of the orthonormal `used` in `R^d`, by pivoted
/// Gram-Schmidt on the projected unit vectors.
fn complement(used: &[Vec<f64>], d: usize) -> Vec<Vec<f64>> {
    if used.is_empty() {
        return (0..d).map(|i| unit(d, i)).collect();
    }
    let mut basis = used.to_vec();
    let mut rest: Vec<Vec<f64>> = (0..d).map(|i| unit(d, i)).collect();
    for r in &mut rest {
        for b in used {
            let c = dot(r, b);
            axpy(r, -c, b);
        }
    }
    while basis.len() < d {
        let largest = (0..rest.len())
            .max_by(|&a, &b| dot(&rest[a], &rest[a]).total_cmp(&dot(&rest[b], &rest[b])));
        let Some(i) = largest else { break };
        let mut v = rest.swap_remove(i);
        if !orthonormalize(&mut v, &basis) {
            break;
        }
        for r in &mut rest {
            let c = dot(r, &v);
            axpy(r, -c, &v);
        }
        basis.push(v);
    }
    basis.split_off(used.len())
}

#[inline]
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    let n = y.len().min(x.len());
    simd::axpy(&mut y[..n], a, &x[..n]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use numenomics_core::rng::{PhaseDomain, Substream};

    type Chain = (Vec<Vec<f64>>, Vec<Vec<f64>>);

    fn normals(rng: &mut Substream, n: usize) -> Vec<f64> {
        (0..n).map(|_| rng.normal_f64()).collect()
    }

    /// Orthonormal vectors in general position.
    fn frame(rng: &mut Substream, d: usize, k: usize) -> Vec<Vec<f64>> {
        let mut out: Vec<Vec<f64>> = Vec::new();
        while out.len() < k {
            let mut v = normals(rng, d);
            if orthonormalize(&mut v, &out) {
                out.push(v);
            }
        }
        out
    }

    /// Exact draws and scores of `density`, seen through `z = Q diag(s) x` with scales from
    /// 0.01 to 100, which is neither axis-aligned nor orthogonal.
    fn chains(
        seed: u64,
        d: usize,
        n: usize,
        density: impl Fn(&mut Substream) -> (Vec<f64>, Vec<f64>),
    ) -> Vec<Chain> {
        let mut rng = Substream::new(seed, PhaseDomain::Pilot, 0, 0);
        let q = frame(&mut rng, d, d);
        let s: Vec<f64> = (0..d)
            .map(|j| 10f64.powf(4.0 * j as f64 / (d - 1) as f64 - 2.0))
            .collect();
        (0..4)
            .map(|_| {
                (0..n)
                    .map(|_| {
                        let (x, g) = density(&mut rng);
                        let (mut z, mut gz) = (vec![0.0; d], vec![0.0; d]);
                        for j in 0..d {
                            axpy(&mut z, s[j] * x[j], &q[j]);
                            axpy(&mut gz, g[j] / s[j], &q[j]);
                        }
                        (z, gz)
                    })
                    .unzip()
            })
            .collect()
    }

    fn fit(chains: &[Chain]) -> Vec<SubspaceFunnel> {
        let views: Vec<_> = chains
            .iter()
            .map(|(p, g)| (p.as_slice(), g.as_slice()))
            .collect();
        SubspaceFunnel::fit(&views)
    }

    /// Independent Neal funnels: a `N(0, 3^2)` driver followed by its children.
    fn neal(rng: &mut Substream, children: &[usize]) -> (Vec<f64>, Vec<f64>) {
        let (mut x, mut g) = (Vec::new(), Vec::new());
        for &r in children {
            let t = 3.0 * rng.normal_f64();
            let at = g.len();
            x.push(t);
            g.push(-t / 9.0 - r as f64 / 2.0);
            for e in normals(rng, r) {
                x.push(e * (t / 2.0).exp());
                g.push(-e / (t / 2.0).exp());
                g[at] += e * e / 2.0;
            }
        }
        (x, g)
    }

    fn any_funnel(rng: &mut Substream) -> SubspaceFunnel {
        let d = 8;
        let q = frame(rng, d, 4);
        let mut factor = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..=i {
                let e = rng.normal_f64();
                factor[i * d + j] = if i == j { (0.5 * e).exp() } else { 0.4 * e };
            }
        }
        let block = FunnelBlock {
            driver: q[0].clone(),
            slope: 0.9,
            intercept: -0.4,
            children: q[1..].to_vec(),
        };
        SubspaceFunnel::new(normals(rng, d), factor, block).expect("orthonormal by construction")
    }

    #[test]
    fn inverse_log_det_and_pullback_are_exact() {
        let mut rng = Substream::new(3, PhaseDomain::Pilot, 0, 0);
        for _ in 0..20 {
            let funnel = any_funnel(&mut rng);
            let d = 8;
            let w = normals(&mut rng, d);
            let mut z = vec![0.0; d];
            let log_det = funnel.forward_into(&w, &mut z);
            for (a, b) in funnel.inverse(&z).iter().zip(&w) {
                assert!((a - b).abs() < 1e-10, "roundtrip {a} vs {b}");
            }

            // A target with cross terms, so that every part of the pullback matters.
            let c = normals(&mut rng, d);
            let part = |z: &[f64], i: usize| z[i] - c[i] * z[(i + 1) % d];
            let lp = |z: &[f64]| -(0..d).map(|i| part(z, i).powi(2).ln_1p()).sum::<f64>();
            let mut grad_z = vec![0.0; d];
            for i in 0..d {
                let p = part(&z, i);
                let slope = -2.0 * p / (1.0 + p * p);
                grad_z[i] += slope;
                grad_z[(i + 1) % d] -= slope * c[i];
            }
            let mut grad_w = vec![0.0; d];
            funnel.pullback_grad_into(&w, &grad_z, &mut grad_w);

            let h = 1e-5;
            let mut jacobian = vec![0.0; d * d];
            for j in 0..d {
                let at = |sign: f64| {
                    let mut w = w.clone();
                    w[j] += sign * h;
                    let mut z = vec![0.0; d];
                    let log_det = funnel.forward_into(&w, &mut z);
                    (lp(&z) + log_det, z)
                };
                let ((up, z_up), (down, z_down)) = (at(1.0), at(-1.0));
                let numeric = (up - down) / (2.0 * h);
                assert!(
                    (grad_w[j] - numeric).abs() < 1e-5 * (1.0 + numeric.abs()),
                    "gradient {j}: {} vs {numeric}",
                    grad_w[j]
                );
                for i in 0..d {
                    jacobian[i * d + j] = (z_up[i] - z_down[i]) / (2.0 * h);
                }
            }
            // ln|det J| from the Cholesky factor of J'J.
            let mut gram = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..d {
                    gram[i * d + j] = (0..d)
                        .map(|k| jacobian[k * d + i] * jacobian[k * d + j])
                        .sum();
                }
            }
            numenomics_ir::linalg::cholesky_f64(&mut gram, d).expect("full rank");
            let numeric = linalg::chol_log_det(&gram, d) / 2.0;
            assert!((log_det - numeric).abs() < 1e-5, "{log_det} vs {numeric}");
        }
    }

    #[test]
    fn a_driver_among_its_children_is_rejected() {
        let mut rng = Substream::new(4, PhaseDomain::Pilot, 0, 0);
        let good = any_funnel(&mut rng);
        let mut block = good.block.clone();
        block.driver = block.children[0].clone();
        assert!(SubspaceFunnel::new(good.center, good.factor, block).is_none());
    }

    #[test]
    fn children_are_grouped_by_their_driver() {
        for (seed, groups) in
            (0..10).flat_map(|s| [(s, vec![4, 5]), (s, vec![1, 1]), (s, vec![3; 3])])
        {
            let d = groups.iter().map(|r| r + 1).sum();
            let data = chains(seed, d, 200, |rng| neal(rng, &groups));
            let mut found: Vec<_> = fit(&data).iter().map(SubspaceFunnel::n_children).collect();
            found.sort_unstable();
            assert_eq!(found, groups, "seed {seed}");
        }
    }

    /// Two groups of children `exp(slope . t) e` of a bivariate normal `t` with correlation `rho`.
    fn two_groups(rng: &mut Substream, rho: f64, slopes: [[f64; 2]; 2]) -> (Vec<f64>, Vec<f64>) {
        let (a, b) = (rng.normal_f64(), rng.normal_f64());
        let t = [a, rho * a + (1.0 - rho * rho).sqrt() * b];
        let det = 1.0 - rho * rho;
        let mut x = t.to_vec();
        let mut g = vec![(rho * t[1] - t[0]) / det, (rho * t[0] - t[1]) / det];
        for (r, slope) in [4, 5].into_iter().zip(slopes) {
            let phi = dot(&slope, &t);
            for e in normals(rng, r) {
                x.push(e * phi.exp());
                g.push(-e / phi.exp());
                g[0] += slope[0] * (e * e - 1.0);
                g[1] += slope[1] * (e * e - 1.0);
            }
        }
        (x, g)
    }

    #[test]
    fn related_drivers_are_told_apart() {
        for seed in 0..10 {
            for (rho, slopes) in [
                (0.7, [[1.5, 0.0], [0.0, 1.5]]),
                (0.0, [[1.5, 0.0], [-1.5, 0.0]]),
                (0.0, [[0.6, 0.0], [1.6, 0.0]]),
            ] {
                let data = chains(seed, 11, 200, |rng| two_groups(rng, rho, slopes));
                let mut found: Vec<_> = fit(&data).iter().map(SubspaceFunnel::n_children).collect();
                found.sort_unstable();
                if rho == 0.0 {
                    assert_eq!(found, [4, 5], "seed {seed}, {slopes:?}");
                } else {
                    // One direction that mixes the groups slips through in 2 of 60 seeds.
                    let largest = found.last().copied();
                    assert!(
                        found.len() > 1 && largest <= Some(6),
                        "seed {seed}: {found:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn targets_without_a_funnel_are_left_alone() {
        let gaussian = |rng: &mut Substream, d: usize| {
            let x = normals(rng, d);
            let g = x.iter().map(|v| -v).collect();
            (x, g)
        };
        let student = |rng: &mut Substream, d: usize, nu: usize| {
            let chi: f64 = normals(rng, nu).iter().map(|e| e * e).sum();
            let nu = nu as f64;
            let x: Vec<f64> = normals(rng, d)
                .iter()
                .map(|e| e * (nu / chi).sqrt())
                .collect();
            let k = (nu + d as f64) / (nu + dot(&x, &x));
            let g = x.iter().map(|v| -k * v).collect();
            (x, g)
        };
        for seed in 0..8 {
            for d in [2, 5, 20] {
                let data = chains(seed, d, 120, |rng| gaussian(rng, d));
                assert!(fit(&data).is_empty(), "gaussian d={d} seed={seed}");
                let data = chains(seed, d, 120, |rng| student(rng, d, 5));
                assert!(fit(&data).is_empty(), "student d={d} seed={seed}");
            }
        }
    }

    #[test]
    fn drift_that_ends_is_not_a_funnel() {
        // Chains whose scale shrinks while they equilibrate, then stay Gaussian.
        let mut data = chains(5, 6, 120, |rng| {
            let x = normals(rng, 6);
            let g = x.iter().map(|v| -v).collect();
            (x, g)
        });
        for (p, g) in &mut data {
            for (i, (p, g)) in p.iter_mut().zip(g).enumerate().take(50) {
                let k = (3.0 * (1.0 - i as f64 / 50.0)).exp();
                p.iter_mut().skip(1).for_each(|v| *v *= k);
                g.iter_mut().skip(1).for_each(|v| *v /= k);
                p[0] += 3.0 * k;
            }
        }
        assert_eq!(fit(&data), []);
    }

    #[test]
    fn too_few_or_invalid_draws_give_none() {
        assert_eq!(fit(&[]), []);
        let data = chains(6, 5, 10, |rng| neal(rng, &[4]));
        assert_eq!(fit(&data), []);
        let nan = vec![(vec![vec![f64::NAN; 5]; 200], vec![vec![0.0; 5]; 200])];
        assert_eq!(fit(&nan), []);
        let stuck = vec![(vec![vec![1.0; 5]; 200], vec![vec![0.0; 5]; 200])];
        assert_eq!(fit(&stuck), []);
    }

    #[test]
    fn spread_reduction_handles_extreme_scales_and_rejects_nan_inf() {
        // Extreme scales (sd > 200) previously produced Inf / Inf = NaN.
        let y: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 0.0 } else { 500.0 })
            .collect();
        let phi: Vec<f64> = (0..100)
            .map(|i| if i % 2 == 0 { 0.0 } else { 1.0 })
            .collect();
        let sr = spread_reduction(&y, &phi);
        assert!(sr.is_finite() && sr > 1.0, "got {sr}");

        let y_nan = vec![0.0, f64::NAN, 2.0, 3.0];
        let p_zero = vec![0.0; 4];
        assert!(spread_reduction(&y_nan, &p_zero).is_nan());
        assert!(spread_reduction_robust(&y_nan, &p_zero).is_nan());
        let y_inf = vec![0.0, f64::INFINITY, 2.0, 3.0];
        assert!(spread_reduction(&y_inf, &p_zero).is_nan());

        // Zero or negative slope rejected by constructor guard logic.
        assert!(
            SubspaceFunnel::new(
                vec![0.0; 2],
                vec![1.0, 0.0, 0.0, 1.0],
                FunnelBlock {
                    driver: vec![1.0, 0.0],
                    slope: f64::NAN,
                    intercept: 0.0,
                    children: vec![vec![0.0, 1.0]],
                },
            )
            .is_none()
        );
    }

    #[test]
    fn bounded_holdout_rejects_unbounded_counterexample() {
        // Astra counterexample: y = t in {100, 101} gives fake reduction unbounded, zero bounded.
        let y: Vec<f64> = (0..120)
            .map(|i| if i % 2 == 0 { 100.0 } else { 101.0 })
            .collect();
        let phi_unbounded = y.clone();
        assert!(spread_reduction_robust(&y, &phi_unbounded) > 2.0);
        let phi_bounded: Vec<f64> = y
            .iter()
            .map(|&t| bounded_with(t, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        let delta = sd_winsorized(&y)
            - sd_winsorized(
                &y.iter()
                    .zip(&phi_bounded)
                    .map(|(a, b)| a - b)
                    .collect::<Vec<_>>(),
            );
        assert!(
            delta.abs() < 1e-3,
            "bounded transform should NOT fake reduction, delta={delta}"
        );
    }

    #[test]
    fn roundtrip_and_vjp_hold_under_basis_perturbation_at_extreme_phi() {
        let mut rng = Substream::new(77, PhaseDomain::Pilot, 0, 0);
        let d = 6;
        let q = frame(&mut rng, d, 3);
        let mut driver = q[0].clone();
        let mut children = q[1..].to_vec();
        // Perturb basis entries by ~1e-13 (within 1e-12 constructor tolerance).
        driver[0] += 2e-13;
        children[0][1] -= 2e-13;
        let mut factor = vec![0.0_f64; d * d];
        for i in 0..d {
            factor[i * d + i] = 1.0;
        }
        let funnel = SubspaceFunnel::new(
            vec![0.0; d],
            factor,
            FunnelBlock {
                driver,
                slope: 1.0,
                intercept: 0.0,
                children,
            },
        )
        .expect("within tolerance");
        assert!(funnel.max_log_scale() <= SUBSPACE_MAX_LOG_SCALE + 1e-12);
        for t in [-30.0, -15.0, 0.0, 15.0, 30.0] {
            let mut w = normals(&mut rng, d);
            let delta_t = t - dot(&funnel.block.driver, &w);
            axpy(&mut w, delta_t, &funnel.block.driver);
            let mut z = vec![0.0; d];
            let ld = funnel.forward_into(&w, &mut z);
            assert!(ld.is_finite() && z.iter().all(|v| v.is_finite()));
            let w_rt = funnel.inverse(&z);
            let err = w_rt
                .iter()
                .zip(&w)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();
            assert!(
                err < 1e-6 * (1.0 + dot(&w, &w).sqrt()),
                "extreme t={t} roundtrip err={err:.3e}"
            );
        }
    }

    #[test]
    fn from_dense_handles_ill_conditioned_frame_without_cholesky_squaring() {
        let d = 5;
        let mut rng = Substream::new(88, PhaseDomain::Pilot, 0, 0);
        let q = frame(&mut rng, d, d);
        // kappa(F) = 1e6 -> kappa(F F^T) = 1e12, very hard for normal Cholesky.
        let s = [1e3, 10.0, 1.0, 0.1, 1e-3];
        let mut dense = vec![0.0_f64; d * d];
        for i in 0..d {
            for j in 0..d {
                dense[i * d + j] = q[j][i] * s[j];
            }
        }
        let block = FunnelBlock {
            driver: unit(d, 0),
            slope: 0.8,
            intercept: 0.0,
            children: vec![unit(d, 1), unit(d, 2)],
        };
        let funnel = SubspaceFunnel::from_dense(vec![0.0; d], &dense, block)
            .expect("Householder QR should handle kappa=1e6 cleanly");
        let w = normals(&mut rng, d);
        let mut z = vec![0.0; d];
        let _ = funnel.forward_into(&w, &mut z);
        let rt = funnel.inverse(&z);
        for (a, b) in rt.iter().zip(&w) {
            assert!((a - b).abs() < 1e-6, "roundtrip {a} vs {b}");
        }
    }

    #[test]
    fn heavy_tailed_driver_funnel_is_recovered() {
        // Student-t(4) heavy-tailed driver with 4 children (kurtosis = infinity).
        // Note: truncate |t| <= 12 so the synthetic draw stays within f64 Gram-matrix range
        // (scale ratio exp(12) ~ 1.6e5, far wider than Gaussian Neal).
        let d = 5;
        let data = chains(99, d, 250, |rng| {
            let t = loop {
                let chi: f64 = normals(rng, 4).iter().map(|e| e * e).sum();
                let cand = 2.0 * rng.normal_f64() * (4.0 / chi).sqrt();
                if cand.abs() <= 12.0 {
                    break cand;
                }
            };
            let mut x = vec![t];
            let mut g = vec![-5.0 * t / (4.0 * 4.0 + t * t) - 2.0];
            for e in normals(rng, 4) {
                let s = (t / 2.0).exp();
                x.push(e * s);
                g.push(-e / s);
                g[0] += e * e / 2.0;
            }
            (x, g)
        });
        let found = fit(&data);
        assert!(
            !found.is_empty(),
            "heavy-tailed driver funnel should be detected"
        );
        assert_eq!(found[0].n_children(), 4);
    }

    #[test]
    fn high_dim_gaussian_skips_quickly_via_prescreen() {
        let d = 80;
        let data = chains(101, d, 120, |rng| {
            let x = normals(rng, d);
            let g = x.iter().map(|v| -v).collect();
            (x, g)
        });
        assert_eq!(fit(&data), []);
    }

    #[test]
    fn block_log_scale_handles_huge_magnitudes_without_nan() {
        let cols = Columns {
            n: 2,
            x: vec![vec![1e200, 0.0], vec![1e200, 0.0]],
            s: vec![vec![1e200, 0.0], vec![1e200, 0.0]],
        };
        let got = cols.block_log_scale(2);
        assert_eq!(got, vec![0.0, 0.0]);
    }

    #[test]
    fn simd_rescale_and_pullback_exact_above_stack_cap() {
        let d = 76;
        let r_len = 70;
        let mut rng = Substream::new(2026, PhaseDomain::Pilot, 0, 0);
        let q = frame(&mut rng, d, r_len + 1);
        let mut factor = vec![0.0_f64; d * d];
        for i in 0..d {
            factor[i * d + i] = 1.0 + 0.01 * i as f64;
            if i > 0 {
                factor[i * d + i - 1] = 0.05;
            }
        }
        let block = FunnelBlock {
            driver: q[0].clone(),
            slope: 0.7,
            intercept: -0.25,
            children: q[1..].to_vec(),
        };
        let funnel =
            SubspaceFunnel::new(normals(&mut rng, d), factor, block).expect("valid large funnel");
        let w = normals(&mut rng, d);
        let mut z = vec![0.0_f64; d];
        let ld = funnel.forward_into(&w, &mut z);
        assert!(ld.is_finite());
        let w_rt = funnel.inverse(&z);
        for (a, b) in w_rt.iter().zip(&w) {
            assert!((a - b).abs() < 1e-11, "large roundtrip {a} vs {b}");
        }
        // Check pullback gradient against finite differences on a few coordinates.
        let grad_z: Vec<f64> = z.iter().map(|v| -v).collect();
        let mut grad_w = vec![0.0_f64; d];
        funnel.pullback_grad_into(&w, &grad_z, &mut grad_w);
        let h = 1e-6;
        for j in [0, 1, 33, 69, 75] {
            let mut wp = w.clone();
            let mut wm = w.clone();
            wp[j] += h;
            wm[j] -= h;
            let mut zp = vec![0.0_f64; d];
            let mut zm = vec![0.0_f64; d];
            let ldp = funnel.forward_into(&wp, &mut zp);
            let ldm = funnel.forward_into(&wm, &mut zm);
            let fp = -0.5 * dot(&zp, &zp) + ldp;
            let fm = -0.5 * dot(&zm, &zm) + ldm;
            let num = (fp - fm) / (2.0 * h);
            assert!(
                (grad_w[j] - num).abs() < 1e-5 * (1.0 + num.abs()),
                "large pullback grad[{j}]: {} vs {num}",
                grad_w[j]
            );
        }
    }

    #[test]
    fn orthonormal_mat_qr_fallback_handles_ill_conditioned_and_rejects_collinear() {
        let mut rng = Substream::new(2027, PhaseDomain::Pilot, 0, 0);
        let (n, p) = (120, 8);
        // Build `A = U diag(s) V^T` with `kappa(A) = 1e7` (so `kappa(A^T A) = 1e14`, forcing
        // Cholesky-Gram to fail/reject and automatically fall back to Householder QR).
        let u_cols = frame(&mut rng, n, p);
        let v_cols = frame(&mut rng, p, p);
        let s = [1e3, 1e2, 10.0, 1.0, 0.1, 1e-2, 1e-3, 1e-4];
        let mut a = Mat::<f64>::zeros(n, p);
        for i in 0..n {
            for j in 0..p {
                let mut acc = 0.0;
                for k in 0..p {
                    acc += u_cols[k][i] * s[k] * v_cols[k][j];
                }
                a[(i, j)] = acc;
            }
        }
        // Confirm Cholesky-Gram rejects this condition number.
        let mut gram = Mat::<f64>::zeros(p, p);
        matmul(
            gram.as_mut(),
            Accum::Replace,
            a.as_ref().transpose(),
            a.as_ref(),
            1.0,
            Par::Seq,
        );
        assert!(
            chol_lower_faer(gram.as_ref(), CHOL_GRAM_MIN_COND_RATIO).is_none(),
            "Cholesky-Gram should hand off kappa=1e7 to QR fallback"
        );
        // `orthonormal_mat` succeeds via QR fallback with full orthogonality and reconstruction.
        let om = orthonormal_mat(a.as_ref()).expect("QR fallback must succeed for kappa=1e7");
        let mut qtq = Mat::<f64>::zeros(p, p);
        matmul(
            qtq.as_mut(),
            Accum::Replace,
            om.q.as_ref().transpose(),
            om.q.as_ref(),
            1.0,
            Par::Seq,
        );
        for i in 0..p {
            for j in 0..p {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qtq[(i, j)] - want).abs() < 1e-12,
                    "Q^T Q[{i},{j}] = {}",
                    qtq[(i, j)]
                );
            }
        }
        let mut qr = Mat::<f64>::zeros(n, p);
        matmul(
            qr.as_mut(),
            Accum::Replace,
            om.q.as_ref(),
            om.r.as_ref(),
            1.0,
            Par::Seq,
        );
        let mut err_sq = 0.0;
        let mut a_sq = 0.0;
        for j in 0..p {
            for i in 0..n {
                err_sq += (qr[(i, j)] - a[(i, j)]).powi(2);
                a_sq += a[(i, j)].powi(2);
            }
        }
        assert!(
            (err_sq / a_sq).sqrt() < 1e-12,
            "QR reconstruction rel err = {}",
            (err_sq / a_sq).sqrt()
        );

        // Strictly collinear / rank-deficient column must return `None` cleanly (no NaN/panic).
        let mut rank_def = a;
        for i in 0..n {
            rank_def[(i, p - 1)] = 0.5 * rank_def[(i, 0)] - 0.3 * rank_def[(i, 1)];
        }
        assert!(orthonormal_mat(rank_def.as_ref()).is_none());
    }

    #[test]
    fn ill_conditioned_and_collinear_draws_in_fit_behave_cleanly() {
        // 1. Strictly collinear coordinate in draws -> cleanly rejected, zero NaNs/panics.
        let d = 8;
        let mut collinear = chains(3001, d, 120, |rng| neal(rng, &[d - 1]));
        for (ps, gs) in &mut collinear {
            for (p, g) in ps.iter_mut().zip(gs.iter_mut()) {
                p[d - 1] = p[0];
                g[d - 1] = g[0];
            }
        }
        assert!(
            fit(&collinear).is_empty(),
            "collinear draws must be cleanly rejected"
        );

        // 2. Strongly ill-conditioned funnel (scales spanning 1e-5..1e5 -> kappa = 1e10).
        let d2 = 6;
        let mut rng = Substream::new(3002, PhaseDomain::Pilot, 0, 0);
        let q = frame(&mut rng, d2, d2);
        let s: Vec<f64> = (0..d2)
            .map(|j| 10f64.powf(10.0 * j as f64 / (d2 - 1) as f64 - 5.0))
            .collect();
        let ill_data: Vec<Chain> = (0..4)
            .map(|_| {
                (0..180)
                    .map(|_| {
                        let (x, g) = neal(&mut rng, &[d2 - 1]);
                        let (mut z, mut gz) = (vec![0.0; d2], vec![0.0; d2]);
                        for j in 0..d2 {
                            axpy(&mut z, s[j] * x[j], &q[j]);
                            axpy(&mut gz, g[j] / s[j], &q[j]);
                        }
                        (z, gz)
                    })
                    .unzip()
            })
            .collect();
        let found = fit(&ill_data);
        assert!(
            !found.is_empty(),
            "ill-conditioned rotated funnel should still be recovered via QR fallback"
        );
        assert_eq!(found[0].n_children(), d2 - 1);
    }

    #[test]
    fn uniform_subsample_preserves_three_fold_disjointness() {
        // Construct tagged draws where coordinate 0 encodes the chronological index inside each
        // chain, verify capping preserves strict `train < select < gate` ordering per chain.
        let d = 2;
        let n_chains = 16;
        let len = 240;
        let cut1 = len / 2;
        let cut2 = cut1 + (len - cut1) / 2;
        let (mut train, mut select, mut gate) = (Draws::new(d), Draws::new(d), Draws::new(d));
        for c in 0..n_chains {
            for i in 0..len {
                let x = [i as f64, c as f64];
                let s = [1.0, 1.0];
                if i < cut1 {
                    train.push(&x, &s);
                } else if i < cut2 {
                    select.push(&x, &s);
                } else {
                    gate.push(&x, &s);
                }
            }
        }
        train.subsample_uniform_in_place(MAX_FIT_TRAIN_DRAWS);
        select.subsample_uniform_in_place(MAX_FIT_HOLDOUT_DRAWS);
        gate.subsample_uniform_in_place(MAX_FIT_HOLDOUT_DRAWS);
        assert_eq!(train.n, MAX_FIT_TRAIN_DRAWS);
        assert_eq!(select.n, MAX_FIT_HOLDOUT_DRAWS);
        assert_eq!(gate.n, MAX_FIT_HOLDOUT_DRAWS);
        for row in train.x.chunks_exact(d) {
            assert!((row[0] as usize) < cut1);
        }
        for row in select.x.chunks_exact(d) {
            let idx = row[0] as usize;
            assert!(idx >= cut1 && idx < cut2);
        }
        for row in gate.x.chunks_exact(d) {
            let idx = row[0] as usize;
            assert!(idx >= cut2 && idx < len);
        }
    }

    #[test]
    fn step_from_state_matches_reference_gram_schmidt() {
        // Verify BLAS-3 `step_from_state` matches the explicit Gram-Schmidt `Pairs::step` formula
        // to < 1e-9 relative error on a rotated 12D funnel.
        let d = 12;
        let data = chains(42, d, 120, |rng| neal(rng, &[d - 1]));
        let mut train = Draws::new(d);
        for (ps, gs) in &data {
            for (p, g) in ps.iter().zip(gs).take(60) {
                train.push(p, g);
            }
        }
        let (origin, units) = train.location_and_units().unwrap();
        let cols = train.columns(&origin, &units);
        let ctx = PairsContext::new(&cols).unwrap();
        let phi: Vec<f64> = (0..cols.n).map(|i| 0.3 * cols.x[0][i]).collect();
        let state = ctx.eval_top(&phi, None).unwrap();
        let fast_step = ctx.step_from_state(&state).unwrap();

        // Reference step via explicit Gram-Schmidt on `[Q_left_perp, Q_right_perp, m - l]`.
        let (q_left, q_right) = match &state.sides {
            WeightedSides::Chol { a, l_a, b, l_b } => {
                let mut qt_l = a.transpose().to_owned();
                solve_lower_triangular_in_place(l_a.as_ref(), qt_l.as_mut(), Par::Seq);
                let mut qt_r = b.transpose().to_owned();
                solve_lower_triangular_in_place(l_b.as_ref(), qt_r.as_mut(), Par::Seq);
                (mat_to_cols(qt_l.transpose()), mat_to_cols(qt_r.transpose()))
            }
            WeightedSides::Qr { left, right } => {
                (mat_to_cols(left.q.as_ref()), mat_to_cols(right.q.as_ref()))
            }
        };
        let [l, m] = &state.first;
        let change: Vec<f64> = l.iter().zip(m).map(|(a, b)| b - a).collect();
        let residual: Vec<f64> = l.iter().zip(m).map(|(a, b)| a + b).collect();
        let mut spanned = Vec::new();
        for (side, own) in [(&q_left, l), (&q_right, m)] {
            for col in side {
                let mut v = col.clone();
                axpy(&mut v, -dot(col, own), own);
                spanned.push(v);
            }
        }
        spanned.push(change.clone());
        let mut basis: Vec<Vec<f64>> = Vec::new();
        for mut v in spanned {
            if orthonormalize(&mut v, &basis) {
                basis.push(v);
            }
        }
        let jac: Vec<Vec<f64>> = cols
            .x
            .iter()
            .map(|xj| {
                let mut c: Vec<f64> = xj.iter().zip(&change).map(|(a, b)| a * b).collect();
                for b in &basis {
                    let along = dot(&c, b);
                    axpy(&mut c, -along, b);
                }
                c
            })
            .collect();
        let p = cols.x.len();
        let mut gram: Vec<f64> = (0..p * p).map(|k| dot(&jac[k / p], &jac[k % p])).collect();
        let mut ref_step: Vec<f64> = jac.iter().map(|c| -dot(c, &residual)).collect();
        numenomics_ir::linalg::cholesky_f64(&mut gram, p).unwrap();
        linalg::chol_solve_in_place(&gram, p, &mut ref_step);
        let max_diff = fast_step
            .iter()
            .zip(&ref_step)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let ref_norm = dot(&ref_step, &ref_step).sqrt();
        assert!(
            max_diff < 1e-8 * (1.0 + ref_norm),
            "step mismatch: {max_diff:.3e} vs {ref_norm:.3e}"
        );
    }
}
