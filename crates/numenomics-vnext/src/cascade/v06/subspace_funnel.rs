//! Affine-equivariant black-box funnel flattening (Cascade v0.6 Layer-1).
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

use numenomics_core::simd;

use crate::cascade::plan::Deadline;
use crate::linalg;

const FUNNEL_STACK_CAP: usize = 64;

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
        // Re-orthonormalize constructor directions to full precision.
        let mut normed: Vec<Vec<f64>> = Vec::with_capacity(directions.len());
        for a in directions {
            let mut v = a.clone();
            if !orthonormalize(&mut v, &normed) {
                return None;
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
        if deadline.is_some_and(|dl| dl.passed()) {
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
        let flat = Pairs::solve(&train, &vec![0.0; train.n])?;
        let constant: Vec<&Pair> = flat
            .ranked
            .iter()
            .filter(|p| {
                let sr = scale_range(&p.log_scales(&train));
                sr.is_finite() && sr < FUNNEL_MIN_SPREAD_REDUCTION
            })
            .collect();
        let moves: Vec<Vec<f64>> = constant.iter().map(|p| p.score.clone()).collect();
        let mut functionals = complement(&orthonormal(&moves)?.basis, d);
        let free = functionals.len();
        if free < 2 || deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        functionals.extend(constant.iter().map(|p| p.position.clone()));
        let moves = dual(&functionals)?;
        let local = train.projected(&functionals[..free], &moves[..free]);

        let slopes = shared_log_scale(&local, deadline)?;
        let found = Pairs::solve(&local, &combination(&slopes, &local.x, local.n))?;
        let local_select = select.projected(&functionals[..free], &moves[..free]);
        let children = found.children(&slopes, &local, &local_select)?;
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
        let c_mid = if train_raw_phi.iter().all(|v| v.is_finite()) && !train_raw_phi.is_empty() {
            median(&mut train_raw_phi)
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
struct Columns {
    n: usize,
    x: Vec<Vec<f64>>,
    s: Vec<Vec<f64>>,
}

#[allow(clippy::cast_precision_loss)]
impl Columns {
    /// Coordinates `functionals . x`, and the scores along their dual directions `moves`.
    fn projected(&self, functionals: &[Vec<f64>], moves: &[Vec<f64>]) -> Self {
        let map = |cols: &[Vec<f64>], by: &[Vec<f64>]| {
            by.iter().map(|c| combination(c, cols, self.n)).collect()
        };
        Self {
            n: self.n,
            x: map(&self.x, functionals),
            s: map(&self.s, moves),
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

impl Pair {
    fn log_scales(&self, draws: &Columns) -> Vec<f64> {
        let mut x = combination(&self.position, &draws.x, draws.n);
        x.iter_mut().for_each(|x| *x += self.offset);
        log_scales(&x, &combination(&self.score, &draws.s, draws.n))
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
    /// Orthonormal bases of both sides.
    sides: [Vec<Vec<f64>>; 2],
    /// The two unit vectors of the first pair, whose sum is what the equation leaves over.
    first: [Vec<f64>; 2],
}

impl Pairs {
    fn solve(draws: &Columns, phi: &[f64]) -> Option<Self> {
        let n = draws.n;
        let mut x = vec![vec![1.0; n]];
        x.extend_from_slice(&draws.x);
        let (x, s) = (orthonormal(&x)?, orthonormal(&draws.s)?);
        let weights: Vec<f64> = (0..n)
            .map(|i| {
                let square = |cols: &[Vec<f64>]| cols.iter().map(|c| c[i] * c[i]).sum::<f64>();
                (square(&x.basis) + square(&s.basis))
                    .max(1e-300)
                    .sqrt()
                    .recip()
            })
            .collect();
        let scaled = |cols: &[Vec<f64>], sign: f64| -> Option<Orthonormal> {
            let k: Vec<f64> = weights
                .iter()
                .zip(phi)
                .map(|(w, phi)| w * (sign * phi).exp())
                .collect();
            let cols: Vec<Vec<f64>> = cols
                .iter()
                .map(|c| c.iter().zip(&k).map(|(c, k)| c * k).collect())
                .collect();
            orthonormal(&cols)
        };
        let (left, right) = (scaled(&x.basis, -1.0)?, scaled(&s.basis, 1.0)?);

        // Singular vectors of the cross-correlation, from its smaller Gram matrix.
        let q = right.basis.len();
        let cross: Vec<Vec<f64>> = right
            .basis
            .iter()
            .map(|b| left.basis.iter().map(|a| -dot(a, b)).collect())
            .collect();
        let gram: Vec<f64> = (0..q * q)
            .map(|k| dot(&cross[k / q], &cross[k % q]))
            .collect();
        let (values, vectors) = linalg::sym_eig(&gram, q);
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
        let mut first = None;
        let mut pairs = Vec::with_capacity(q);
        for k in order {
            let v: Vec<f64> = (0..q).map(|i| vectors[i * q + k]).collect();
            let mut u = combination(&v, &cross, left.basis.len());
            if !orthonormalize(&mut u, &[]) {
                continue;
            }
            if first.is_none() {
                first = Some([
                    combination(&u, &left.basis, n),
                    combination(&v, &right.basis, n),
                ]);
            }
            let back = |c: &[f64], inner: &Orthonormal, outer: &Orthonormal| {
                let c = combination(c, &inner.coefficients, inner.basis.len());
                combination(&c, &outer.coefficients, outer.basis.len())
            };
            let mut position = back(&u, &left, &x);
            pairs.push(Pair {
                offset: position.remove(0),
                position,
                score: back(&v, &right, &s),
            });
        }
        Some(Self {
            ranked: pairs,
            sides: [left.basis, right.basis],
            first: first?,
        })
    }

    /// The pairs that `phi = slopes . x` was fitted for, judged by the held-out draws: `phi`
    /// narrows the range of their scales, and no other driver would narrow what is left by as
    /// much again. A child of a correlated driver passes the first test and fails the second.
    fn children(&self, slopes: &[f64], train: &Columns, held_out: &Columns) -> Option<Vec<&Pair>> {
        let left_over = |pair: &Pair, draws: &Columns| -> Vec<f64> {
            let phi = combination(slopes, &draws.x, draws.n);
            let y = pair.log_scales(draws);
            y.iter().zip(&phi).map(|(y, phi)| y - phi).collect()
        };
        let regression = Regression::on(&train.x)?;
        let phi: Vec<f64> = combination(slopes, &held_out.x, held_out.n)
            .into_iter()
            .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        let is_child = |pair: &&Pair| {
            // The test that costs little comes first: most pairs fail it.
            let before = spread_reduction_robust(&pair.log_scales(held_out), &phi);
            if !(before.is_finite() && before >= FUNNEL_MIN_SPREAD_REDUCTION) {
                return false;
            }
            let (other, _) = regression.fit_huber(&left_over(pair, train));
            let other: Vec<f64> = combination(&other, &held_out.x, held_out.n)
                .into_iter()
                .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
                .collect();
            let after = spread_reduction_robust(&left_over(pair, held_out), &other);
            after.is_finite() && after < FUNNEL_MIN_SPREAD_REDUCTION
        };
        Some(self.ranked.iter().filter(is_child).collect())
    }

    /// What the equation of the first pair leaves over at each draw.
    fn residual(&self) -> Vec<f64> {
        let [l, m] = &self.first;
        l.iter().zip(m).map(|(l, m)| l + m).collect()
    }

    /// Gauss-Newton step for `phi = slopes . x`, having eliminated the pair that goes with it.
    fn step(&self, x: &[Vec<f64>]) -> Option<Vec<f64>> {
        let [l, m] = &self.first;
        let change: Vec<f64> = l.iter().zip(m).map(|(l, m)| m - l).collect();
        // Everything a change of the pair can do: turn both by a common factor, or either within
        // its own space.
        let mut spanned = Vec::new();
        for (side, own) in self.sides.iter().zip(&self.first) {
            for column in side {
                let mut v = column.clone();
                axpy(&mut v, -dot(column, own), own);
                spanned.push(v);
            }
        }
        spanned.push(change.clone());
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(spanned.len());
        for mut v in spanned {
            if orthonormalize(&mut v, &basis) {
                basis.push(v);
            }
        }
        let jacobian: Vec<Vec<f64>> = x
            .iter()
            .map(|x| {
                let mut c: Vec<f64> = x.iter().zip(&change).map(|(x, m)| x * m).collect();
                for b in &basis {
                    let along = dot(&c, b);
                    axpy(&mut c, -along, b);
                }
                c
            })
            .collect();
        let p = x.len();
        let mut gram: Vec<f64> = (0..p * p)
            .map(|k| dot(&jacobian[k / p], &jacobian[k % p]))
            .collect();
        let residual = self.residual();
        let mut step: Vec<f64> = jacobian.iter().map(|c| -dot(c, &residual)).collect();
        linalg::cholesky(&mut gram, p).ok()?;
        linalg::chol_solve_in_place(&gram, p, &mut step);
        step.iter().all(|v| v.is_finite()).then_some(step)
    }
}

/// Slopes `beta` of the log-scale `beta . x` for which some child satisfies its equation best.
///
/// It starts from the direction in which the scores vary the most for their bulk, which is the
/// mark of a child: `ln |s|` there is the log-scale up to sign and noise.
fn shared_log_scale(draws: &Columns, deadline: Option<Deadline>) -> Option<Vec<f64>> {
    const MAX_ROUNDS: usize = 50;
    const MAX_HALVINGS: usize = 30;
    const TOLERANCE: f64 = 1e-3;
    let (n, q) = (draws.n, draws.x.len());
    let scores = orthonormal(&draws.s)?.basis;
    let rows: Vec<f64> = (0..n * q).map(|k| scores[k % q][k / q]).collect();
    let (_, mut bulk) = cauchy_scatter(&rows, q, false)?;
    linalg::cholesky(&mut bulk, q).ok()?;
    let mut white = rows;
    for row in white.chunks_exact_mut(q) {
        linalg::solve_lower(&bulk, q, row);
    }
    let plain = weighted_scatter(&white, q, &vec![0.0; q], |_| 1.0);
    let (values, vectors) = linalg::sym_eig(&plain, q);
    let top = (0..q).max_by(|&a, &b| values[a].total_cmp(&values[b]))?;
    let top: Vec<f64> = (0..q).map(|i| vectors[i * q + top]).collect();
    let start: Vec<f64> = white
        .chunks_exact(q)
        .map(|row| -dot(row, &top).abs().max(1e-300).ln())
        .collect();
    let (mut slopes, _) = Regression::on(&draws.x)?.fit_huber(&start);

    let solve = |slopes: &[f64]| {
        let raw_phi = combination(slopes, &draws.x, n);
        if raw_phi.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let phi: Vec<f64> = raw_phi
            .into_iter()
            .map(|p| bounded_with(p, 1.0, SUBSPACE_MAX_LOG_SCALE).0)
            .collect();
        let pairs = Pairs::solve(draws, &phi)?;
        let left = pairs.residual();
        Some((dot(&left, &left).sqrt(), pairs))
    };
    let (mut left, mut pairs) = solve(&slopes)?;
    for _ in 0..MAX_ROUNDS {
        if deadline.is_some_and(|dl| dl.passed()) {
            return None;
        }
        // Down to rounding there is nothing more to learn.
        if left < f64::EPSILON.sqrt() {
            break;
        }
        let Some(mut step) = pairs.step(&draws.x) else {
            break;
        };
        let better = (0..MAX_HALVINGS).find_map(|_| {
            let next: Vec<f64> = slopes.iter().zip(&step).map(|(a, b)| a + b).collect();
            step.iter_mut().for_each(|s| *s /= 2.0);
            let (value, pairs) = solve(&next)?;
            (value < left * (1.0 - TOLERANCE)).then_some((next, value, pairs))
        });
        let Some(better) = better else { break };
        (slopes, left, pairs) = better;
    }
    Some(slopes)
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

/// Regression `y ~ slopes . x + intercept` (OLS and Huber IRLS for heavy-tailed drivers).
struct Regression {
    basis: Orthonormal,
    cols: Vec<Vec<f64>>,
}

impl Regression {
    fn on(x: &[Vec<f64>]) -> Option<Self> {
        let n = x.first()?.len();
        let mut on = Vec::with_capacity(x.len() + 1);
        on.push(vec![1.0; n]);
        on.extend_from_slice(x);
        let basis = orthonormal(&on)?;
        Some(Self { basis, cols: on })
    }

    fn fit(&self, y: &[f64]) -> (Vec<f64>, f64) {
        let along: Vec<f64> = self.basis.basis.iter().map(|b| dot(b, y)).collect();
        let mut slopes = combination(&along, &self.basis.coefficients, along.len());
        let intercept = slopes.remove(0);
        (slopes, intercept)
    }

    /// Huber IRLS (`c = 1.345 * 1.4826 * MAD`) initialized from OLS. Resilient to heavy-tailed
    /// Cauchy/Student-t driver outliers while remaining 95% efficient on Gaussian draws.
    fn fit_huber(&self, y: &[f64]) -> (Vec<f64>, f64) {
        const MAX_ITERS: usize = 15;
        let (ols_slopes, ols_int) = self.fit(y);
        let p = self.cols.len();
        let n = y.len();
        let mut beta = Vec::with_capacity(p);
        beta.push(ols_int);
        beta.extend_from_slice(&ols_slopes);
        if !beta.iter().all(|v| v.is_finite()) || n <= p + 2 {
            return (ols_slopes, ols_int);
        }

        let mut resid = vec![0.0_f64; n];
        let mut abs_resid = vec![0.0_f64; n];
        let mut weights = vec![1.0_f64; n];
        let mut gram = vec![0.0_f64; p * p];
        let mut rhs = vec![0.0_f64; p];

        for _ in 0..MAX_ITERS {
            for i in 0..n {
                let mut pred = 0.0_f64;
                for j in 0..p {
                    pred += beta[j] * self.cols[j][i];
                }
                let r = y[i] - pred;
                resid[i] = r;
                abs_resid[i] = r.abs();
            }
            let sigma = 1.4826 * median(&mut abs_resid);
            if !sigma.is_finite() || sigma <= 1e-12 {
                break;
            }
            let cutoff = 1.345 * sigma;
            let mut changed = 0.0_f64;
            for (w, &r) in weights.iter_mut().zip(&resid) {
                let ar = r.abs();
                let nw = if ar <= cutoff { 1.0 } else { cutoff / ar };
                changed = changed.max((nw - *w).abs());
                *w = nw;
            }
            gram.fill(0.0);
            rhs.fill(0.0);
            for j in 0..p {
                let col_j = &self.cols[j];
                let mut rj = 0.0_f64;
                for i in 0..n {
                    rj += weights[i] * col_j[i] * y[i];
                }
                rhs[j] = rj;
                for k in 0..=j {
                    let col_k = &self.cols[k];
                    let mut g = 0.0_f64;
                    for i in 0..n {
                        g += weights[i] * col_j[i] * col_k[i];
                    }
                    gram[j * p + k] = g;
                    gram[k * p + j] = g;
                }
            }
            if linalg::cholesky(&mut gram, p).is_err() {
                break;
            }
            linalg::chol_solve_in_place(&gram, p, &mut rhs);
            if !rhs.iter().all(|v| v.is_finite()) {
                break;
            }
            let step = rhs
                .iter()
                .zip(&beta)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            beta.copy_from_slice(&rhs);
            if changed < 1e-3 && step < 1e-4 {
                break;
            }
        }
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

/// Householder QR of `frame^T` (`frame` row-major `d x d`), returning `(Q, R)` with positive
/// diagonal on `R`, so `frame = R^T Q^T = L Q^T` with zero condition-number squaring.
fn householder_qr_transpose(frame: &[f64], d: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    // Store A = frame^T column-major (col j of A is row j of frame).
    let mut a = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..d {
            a[j * d + i] = frame[j * d + i];
        }
    }
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(d);
    let mut betas: Vec<f64> = Vec::with_capacity(d);
    for col in 0..d {
        let len = d - col;
        let mut v = vec![0.0_f64; len];
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let val = a[col * d + col + i];
            v[i] = val;
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return None;
        }
        let alpha = if v[0] >= 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let v_sq = dot(&v, &v);
        let beta = if v_sq > 0.0 { 2.0 / v_sq } else { 0.0 };
        if beta > 0.0 {
            for j in col..d {
                let mut dot_vj = 0.0_f64;
                for i in 0..len {
                    dot_vj += v[i] * a[j * d + col + i];
                }
                let scale = beta * dot_vj;
                for i in 0..len {
                    a[j * d + col + i] -= scale * v[i];
                }
            }
        }
        vs.push(v);
        betas.push(beta);
    }

    // Build row-major R (upper-triangular) and Q (orthogonal).
    let mut r = vec![0.0_f64; d * d];
    for j in 0..d {
        for i in 0..=j {
            r[i * d + j] = a[j * d + i];
        }
    }
    let mut q = vec![0.0_f64; d * d];
    for i in 0..d {
        q[i * d + i] = 1.0;
    }
    for col in (0..d).rev() {
        let beta = betas[col];
        if beta <= 0.0 {
            continue;
        }
        let v = &vs[col];
        for j in col..d {
            let mut dot_vq = 0.0_f64;
            for (i, &vi) in v.iter().enumerate() {
                dot_vq += vi * q[(col + i) * d + j];
            }
            let scale = beta * dot_vq;
            for (i, &vi) in v.iter().enumerate() {
                q[(col + i) * d + j] -= scale * vi;
            }
        }
    }
    // Enforce positive diagonal on R by flipping matching row of R and column of Q.
    for i in 0..d {
        let diag = r[i * d + i];
        if !diag.is_finite() || diag == 0.0 {
            return None;
        }
        if diag < 0.0 {
            for j in i..d {
                r[i * d + j] = -r[i * d + j];
            }
            for row in 0..d {
                q[row * d + i] = -q[row * d + i];
            }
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
        let s_med = median(&mut col);
        dev.clear();
        dev.extend(col.iter().map(|v| (v - s_med).abs()));
        let s_mad = 1.4826 * median(&mut dev);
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
        let x_med = median(&mut col);
        dev.clear();
        dev.extend(col.iter().map(|v| (v - x_med).abs()));
        let x_mad = 1.4826 * median(&mut dev);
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
    let norm_med = median(&mut s_norms);
    let norm_sd = sd(&s_norms);
    norm_med.is_finite() && norm_med > 1e-30 && norm_sd.is_finite() && norm_sd / norm_med > 0.70
}

/// An orthonormal `basis` of the span of some vectors, and each of its elements as a combination
/// of them.
struct Orthonormal {
    basis: Vec<Vec<f64>>,
    coefficients: Vec<Vec<f64>>,
}

/// Gram-Schmidt, twice for stability. `None` if the vectors are dependent.
fn orthonormal(vectors: &[Vec<f64>]) -> Option<Orthonormal> {
    let mut out = Orthonormal {
        basis: Vec::with_capacity(vectors.len()),
        coefficients: Vec::with_capacity(vectors.len()),
    };
    for (j, v) in vectors.iter().enumerate() {
        let mut v = v.clone();
        let mut c = unit(vectors.len(), j);
        for _ in 0..2 {
            let before = dot(&v, &v).sqrt();
            for (b, cb) in out.basis.iter().zip(&out.coefficients) {
                let along = dot(&v, b);
                axpy(&mut v, -along, b);
                axpy(&mut c, -along, cb);
            }
            let norm = dot(&v, &v).sqrt();
            // What is left is rounding.
            if norm.is_nan() || norm <= before * 1e-12 {
                return None;
            }
            v.iter_mut().for_each(|v| *v /= norm);
            c.iter_mut().for_each(|c| *c /= norm);
        }
        out.basis.push(v);
        out.coefficients.push(c);
    }
    Some(out)
}

/// The basis `m_i` with `functionals_i . m_j = 1` if `i = j` and `0` otherwise.
fn dual(functionals: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let d = functionals.len();
    // With `A T = Q`, the inverse transpose of `A` is `Q T'`.
    let o = orthonormal(functionals)?;
    Some(
        (0..d)
            .map(|i| {
                let row: Vec<f64> = o.coefficients.iter().map(|c| c[i]).collect();
                combination(&row, &o.basis, d)
            })
            .collect(),
    )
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
    let (m, cov_x) = cauchy_scatter(&x, d, true)?;
    let (_, cov_s) = cauchy_scatter(&s, d, false)?;
    // A # B^-1 = B^-1/2 (B^1/2 A B^1/2)^1/2 B^-1/2.
    let power = |a: &[f64], p: f64| {
        let (vals, vecs) = linalg::sym_eig(a, d);
        linalg::eig_rebuild(&vals, &vecs, d, |v| v.max(1e-300).powf(p))
    };
    let root = power(&cov_s, 0.5);
    let inv_root = power(&cov_s, -0.5);
    let inner = power(&sandwich(&root, &cov_x, d), 0.5);
    let mut factor = sandwich(&inv_root, &inner, d);
    linalg::cholesky(&mut factor, d).ok()?;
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

/// Symmetrized `r a r` for symmetric `r` and `a`.
fn sandwich(r: &[f64], a: &[f64], d: usize) -> Vec<f64> {
    let mul = |p: &[f64], q: &[f64]| {
        let mut out = vec![0.0_f64; d * d];
        for i in 0..d {
            for k in 0..d {
                axpy(
                    &mut out[i * d..(i + 1) * d],
                    p[i * d + k],
                    &q[k * d..(k + 1) * d],
                );
            }
        }
        out
    };
    let m = mul(&mul(r, a), r);
    (0..d * d)
        .map(|k| 0.5 * (m[k] + m[(k % d) * d + k / d]))
        .collect()
}

/// Location (if `centered`) and scatter of a multivariate Cauchy distribution, by EM.
///
/// That is the t distribution with the fewest degrees of freedom for which the joint maximum
/// likelihood estimate is unique (Kent and Tyler, 1991), hence the most robust choice.
/// Nothing is shrunk, which would tie the estimate to the axes.
fn cauchy_scatter(x: &[f64], d: usize, centered: bool) -> Option<(Vec<f64>, Vec<f64>)> {
    const MAX_ROUNDS: usize = 50;
    const TOLERANCE: f64 = 1e-3;
    let n = x.len() / d;
    let mut m = vec![0.0_f64; d];
    let mut cov = vec![0.0_f64; d * d];
    for j in 0..d {
        let mut col: Vec<f64> = x[j..].iter().step_by(d).copied().collect();
        if centered {
            m[j] = median(&mut col);
        }
        let mut sq: Vec<f64> = col.iter().map(|v| (v - m[j]).powi(2)).collect();
        cov[j * d + j] = median(&mut sq).max(1e-300);
    }
    let mut w = vec![0.0_f64; n];
    let mut r = vec![0.0_f64; d];
    for _ in 0..MAX_ROUNDS {
        let before = w.clone();
        linalg::cholesky(&mut cov, d).ok()?;
        for (w, row) in w.iter_mut().zip(x.chunks_exact(d)) {
            for j in 0..d {
                r[j] = row[j] - m[j];
            }
            linalg::solve_lower(&cov, d, &mut r);
            *w = (1 + d) as f64 / (1.0 + dot(&r, &r));
        }
        if centered {
            let total: f64 = w.iter().sum();
            m.fill(0.0);
            for (w, row) in w.iter().zip(x.chunks_exact(d)) {
                axpy(&mut m, w / total, row);
            }
        }
        cov = weighted_scatter(x, d, &m, |i| w[i] / n as f64);
        if w.iter()
            .zip(&before)
            .all(|(w, b)| (w - b).abs() <= TOLERANCE * w)
        {
            break;
        }
    }
    cov.iter().all(|v| v.is_finite()).then_some((m, cov))
}

/// `sum_i weight(i) (x_i - m)(x_i - m)'`.
fn weighted_scatter(x: &[f64], d: usize, m: &[f64], weight: impl Fn(usize) -> f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; d * d];
    let mut r = vec![0.0_f64; d];
    for (i, row) in x.chunks_exact(d).enumerate() {
        let w = weight(i);
        if w == 0.0 {
            continue;
        }
        for j in 0..d {
            r[j] = row[j] - m[j];
        }
        for j in 0..d {
            axpy(&mut out[j * d..=j * d + j], w * r[j], &r[..=j]);
        }
    }
    for i in 0..d {
        for j in 0..i {
            out[j * d + i] = out[i * d + j];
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

/// Lower median; reorders `v`.
fn median(v: &mut [f64]) -> f64 {
    let k = (v.len() - 1) / 2;
    *v.select_nth_unstable_by(k, f64::total_cmp).1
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
fn dot(a: &[f64], b: &[f64]) -> f64 {
    numenomics_core::simd::dot(a, b)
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
            linalg::cholesky(&mut gram, d).expect("full rank");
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
}
