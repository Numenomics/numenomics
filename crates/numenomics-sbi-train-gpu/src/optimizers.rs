//! Standalone GPU optimizer building blocks and parameter-group routing helpers aligned with
//! `prism_optimizer_training_spec.md` (v4):
//!
//! 1. **Parameter-group routing (`ParamGroupKind`, [`routed_muon_update`], [`routed_batched_muon_update`]):**
//!    - `Matrix2dHidden`: dense unmasked 2D interior linear/attention weight matrices (e.g.
//!      `CouplingFlow`, `Jet-ViT`, `SetTransformer`) eligible for orthogonalized matrix updates
//!      (`Muon` / Polar Express Newton–Schulz with `0.2 * sqrt(max(m, n))` RMS scaling).
//!    - `ScalarOrHead`: 1D biases, norms, `AdaLN-Zero` gates, `Conv1D`, RQS spline output heads,
//!      GMM/Student-$t$ base heads, and triangularly masked MADE (`MaskedLinear`) weights (where
//!      matrix powers bleed updates across structural zeros), which must stay on scalar `AdamW`/`C-AdamW`.
//!    - Note: [`classify_param_group`] is a naming heuristic for diagnostics; callers integrating
//!      matrix updates into a training loop should bind explicit parameter identities via
//!      [`ParamGroupKind`] and [`routed_muon_update`] / [`routed_batched_muon_update`].
//! 2. **`f32` Polar Express / cubic Newton–Schulz orthogonalization:**
//!    Single-matrix ([`polar_express_muon_update`]) and shape-grouped batched `bmm`
//!    ([`batched_polar_express_muon_update`]) variants using pure `f32` matrix multiplications.
//! 3. **Kronecker-factored Lie-group whitening (`PSGD-Kron`, [`PsgdKronPreconditioner`]):**
//!    Inverse-free `f32` `kron_whiten` updates (`update_freq = 5` default) over dense unmasked
//!    `Matrix2dHidden` tensors, with scale balancing and finiteness/magnitude reset guards.
//! 4. **Cautious update masking ([`cautious_update_mask`]), `SODA` anchor interpolation
//!    ([`soda_anchor_step`]), and guarded `Val_inner` L-BFGS polish ([`guarded_val_inner_lbfgs_polish`]).**

use burn::prelude::*;

/// Explicit parameter-group routing tag preventing matrix orthogonalizers from corrupting
/// 1D biases, norms, RQS spline output heads, GMM/Student-$t$ base heads, or masked MADE weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamGroupKind {
    /// Dense unmasked 2D interior hidden matrix eligible for `Muon` / `C-AdamW`.
    Matrix2dHidden,
    /// Scalar, bias, norm, `AdaLN-Zero` gate, `Conv1D`, `MaskedLinear` (MADE), RQS spline head,
    /// or GMM/Student-$t$ head (routed strictly to scalar `AdamW` / `C-AdamW`, never orthogonalized).
    ScalarOrHead,
}

/// Minimum Frobenius norm required before Polar Express Newton–Schulz normalization runs.
/// Matrices (or individual batched slices) with `||G||_F <= MUON_MIN_FROB_NORM` emit an exact
/// zero update so dead, masked, or FP32-denormal gradient matrices can never be amplified into
/// unit singular values.
pub const MUON_MIN_FROB_NORM: f32 = 1e-9;

/// Classify a named parameter tensor into its optimizer group.
#[must_use]
pub fn classify_param_group(name: &str, rank: usize) -> ParamGroupKind {
    if rank != 2 {
        return ParamGroupKind::ScalarOrHead;
    }
    let low = name.to_ascii_lowercase();
    if low.contains("bias")
        || low.contains("norm")
        || low.contains("rqs")
        || low.contains("base")
        || low.contains("gmm")
        || low.contains("conv")
        || low.contains("gate")
        || low.contains("sink")
        || low.contains("made")
        || low.contains("masked")
        || low.contains("head")
        || low.contains("cond_mod")
        || low.contains("act_")
        || low.contains("pos_emb")
        || low.ends_with(".w3")
        || low.ends_with("l2.weight")
    {
        ParamGroupKind::ScalarOrHead
    } else {
        ParamGroupKind::Matrix2dHidden
    }
}

/// Checked entry point applying [`polar_express_muon_update`] only to explicit
/// [`ParamGroupKind::Matrix2dHidden`] tensors; returns `None` for [`ParamGroupKind::ScalarOrHead`]
/// so callers route protected heads/norms/biases/MADE masks to a scalar optimizer.
#[must_use]
pub fn routed_muon_update(
    group: ParamGroupKind,
    g: Tensor<2>,
    n_steps: usize,
) -> Option<Tensor<2>> {
    match group {
        ParamGroupKind::Matrix2dHidden => Some(polar_express_muon_update(g, n_steps)),
        ParamGroupKind::ScalarOrHead => None,
    }
}

/// Checked batched entry point applying [`batched_polar_express_muon_update`] to a stack of
/// identically shaped `[G, M, N]` matrices only when explicitly tagged [`ParamGroupKind::Matrix2dHidden`].
#[must_use]
pub fn routed_batched_muon_update(
    group: ParamGroupKind,
    g: Tensor<3>,
    n_steps: usize,
) -> Option<Tensor<3>> {
    match group {
        ParamGroupKind::Matrix2dHidden => Some(batched_polar_express_muon_update(g, n_steps)),
        ParamGroupKind::ScalarOrHead => None,
    }
}

/// 5-step `1.01`-safe Polar Express / Newton–Schulz orthogonalization of a 2D `f32` update matrix
/// `G: [M, N]` using pure GEMMs (`X_{k+1} = a X_k + (b A + c A^2) X_k`, `A = X_k X_k^T`), scaled
/// by exact Muon target RMS `0.2 * sqrt(max(M, N))`.
///
/// Strictly executes in `f32` (never `bf16`) and handles both tall (`M > N`) and wide (`M <= N`)
/// matrices by transposing internally so the Gram matrix is always `min(M, N) x min(M, N)`.
pub fn polar_express_muon_update(g: Tensor<2>, n_steps: usize) -> Tensor<2> {
    let [m, n] = g.dims();
    let transpose = m > n;
    let mut x = if transpose { g.transpose() } else { g };
    let [rows, cols] = x.dims();

    // Branchless non-finite (NaN / ±Inf / overflow) + zero/tiny-norm guard (zero host syncs)
    let nonfinite = x.clone().is_nan().bool_or(x.clone().is_inf());
    let has_nonfinite = nonfinite.clone().float().sum().greater_elem(0.0); // [1]
    let x_clean = x.mask_fill(nonfinite, 0.0);
    let frob_raw = (x_clean.clone() * x_clean.clone()).sum().sqrt(); // [1]
    let frob_finite = frob_raw
        .clone()
        .is_nan()
        .bool_or(frob_raw.clone().is_inf())
        .bool_not();
    let is_active = frob_raw
        .clone()
        .greater_elem(MUON_MIN_FROB_NORM)
        .bool_and(frob_finite)
        .bool_and(has_nonfinite.bool_not());
    let active_mask = is_active
        .clone()
        .float()
        .unsqueeze_dim::<2>(0)
        .expand([rows, cols]);
    let frob = frob_raw
        .mask_fill(is_active.bool_not(), 1.0)
        .clamp_min(MUON_MIN_FROB_NORM);
    let scale_f = frob
        .mul_scalar(1.01)
        .unsqueeze_dim::<2>(0)
        .expand([rows, cols]);
    x = (x_clean / scale_f) * active_mask;

    // Fast initial lift (Keller Jordan quintic) followed by exact cubic-convergent quintic
    // Newton–Schulz `(1.875, -1.25, 0.375)` polishing singular values tightly onto `1.0`
    // (avoiding the `[0.70, 1.25]` limit-cycle oscillation of unpolished Muon coefficients).
    let steps = n_steps.clamp(1, 7);
    let lift_steps = steps.saturating_sub(2);
    for step in 0..steps {
        let (a, b, c) = if step < lift_steps {
            (3.4445_f32, -4.7750_f32, 2.0315_f32)
        } else {
            (1.875_f32, -1.25_f32, 0.375_f32)
        };
        let gram = x.clone().matmul(x.clone().transpose()); // [rows, rows]
        let gram2 = gram.clone().matmul(gram.clone());
        let poly = gram.mul_scalar(b) + gram2.mul_scalar(c);
        x = x.clone().mul_scalar(a) + poly.matmul(x);
    }

    if transpose {
        x = x.transpose();
    }
    // Exact target RMS `0.2`: `0.2 * sqrt(max(M, N)) * P`
    let rms_scale = 0.2 * (m.max(n) as f32).sqrt();
    x.mul_scalar(rms_scale)
}

/// Shape-grouped batched `bmm` Polar Express / Newton–Schulz orthogonalization over `G`
/// identically shaped `f32` hidden matrices `g: [G, M, N]`.
///
/// Grouping same-shape `Matrix2dHidden` tensors into a single `[G, M, N]` batched matrix
/// multiplication avoids per-layer kernel launch overhead on GPU while matching
/// [`polar_express_muon_update`] slice-for-slice.
pub fn batched_polar_express_muon_update(g: Tensor<3>, n_steps: usize) -> Tensor<3> {
    let [groups, m, n] = g.dims();
    let transpose = m > n;
    let mut x = if transpose { g.swap_dims(1, 2) } else { g };
    let [_, rows, cols] = x.dims();

    // Per-slice branchless non-finite (NaN / ±Inf / overflow) + tiny-norm guard (`[G, 1, 1]`)
    let nonfinite = x.clone().is_nan().bool_or(x.clone().is_inf());
    let has_nonfinite = nonfinite
        .clone()
        .float()
        .sum_dim(2)
        .sum_dim(1)
        .greater_elem(0.0); // [G, 1, 1]
    let x_clean = x.mask_fill(nonfinite, 0.0);
    let sq = x_clean.clone() * x_clean.clone();
    let frob_raw = sq.sum_dim(2).sum_dim(1).sqrt(); // [G, 1, 1]
    let frob_finite = frob_raw
        .clone()
        .is_nan()
        .bool_or(frob_raw.clone().is_inf())
        .bool_not();
    let is_active = frob_raw
        .clone()
        .greater_elem(MUON_MIN_FROB_NORM)
        .bool_and(frob_finite)
        .bool_and(has_nonfinite.bool_not());
    let active_mask = is_active.clone().float().expand([groups, rows, cols]);
    let frob = frob_raw
        .mask_fill(is_active.bool_not(), 1.0)
        .clamp_min(MUON_MIN_FROB_NORM);
    let scale_f = frob.mul_scalar(1.01).expand([groups, rows, cols]);
    x = (x_clean / scale_f) * active_mask;

    let steps = n_steps.clamp(1, 7);
    let lift_steps = steps.saturating_sub(2);
    for step in 0..steps {
        let (a, b, c) = if step < lift_steps {
            (3.4445_f32, -4.7750_f32, 2.0315_f32)
        } else {
            (1.875_f32, -1.25_f32, 0.375_f32)
        };
        let gram = x.clone().matmul(x.clone().swap_dims(1, 2)); // [G, rows, rows]
        let gram2 = gram.clone().matmul(gram.clone());
        let poly = gram.mul_scalar(b) + gram2.mul_scalar(c);
        x = x.clone().mul_scalar(a) + poly.matmul(x);
    }

    if transpose {
        x = x.swap_dims(1, 2);
    }
    let rms_scale = 0.2 * (m.max(n) as f32).sqrt();
    x.mul_scalar(rms_scale)
}

/// Configuration for [`PsgdKronPreconditioner`] (`PSGD-Kron` Lie-group whitening, `kron_whiten`).
#[derive(Clone, Copy, Debug)]
pub struct PsgdKronConfig {
    /// Preconditioner Lie-group learning rate in `(0, 0.25]` (`0.05` default).
    pub precond_lr: f32,
    /// Preconditioner update cadence in optimizer steps (`5` default, amortizing `Q_L`/`Q_R` GEMMs).
    pub update_freq: usize,
    /// Optional additive Gaussian damping scale for whitening updates (`1e-4` default).
    pub damping: f32,
    /// Initial diagonal scale `c_0` for `Q_L = c_0 I_M`, `Q_R = c_0 I_N` (`1.0` default).
    pub init_scale: f32,
    /// Reset guard ceiling on `max(|Q_L|, |Q_R|)` (`1e4` default); resets factors to `init_scale * I`
    /// if exceeded or if any factor entry becomes non-finite.
    pub max_factor_abs: f32,
}

impl Default for PsgdKronConfig {
    fn default() -> Self {
        Self {
            precond_lr: 0.05,
            update_freq: 5,
            damping: 1e-4,
            init_scale: 1.0,
            max_factor_abs: 1e4,
        }
    }
}

/// Inverse-free `f32` Kronecker-factored Lie-group whitening preconditioner (`PSGD-Kron` /
/// `kron_whiten`) applying the strictly positive-definite operator
/// `P(G) = Q_L^T (Q_L G Q_R^T) Q_R` to dense unmasked [`ParamGroupKind::Matrix2dHidden`] tensors.
///
/// Uses exact Lie-algebra whitening gradients `E_L = A A^T - N I_M` and `E_R = A^T A - M I_N`
/// (`A = Q_L G_damped Q_R^T`), overflow-safe Frobenius normalization, factor-scale balancing,
/// and a finiteness/magnitude reset guard.
#[derive(Clone, Debug)]
pub struct PsgdKronPreconditioner {
    q_l: Tensor<2>,
    q_r: Tensor<2>,
    m: usize,
    n: usize,
    step_count: usize,
    cfg: PsgdKronConfig,
    reset_count: usize,
}

fn identity_scaled(dim: usize, scale: f32, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0_f32; dim * dim];
    for i in 0..dim {
        data[i * dim + i] = scale;
    }
    Tensor::<1>::from_floats(data.as_slice(), device).reshape([dim, dim])
}

/// Overflow-safe normalized direction `E / (||E||_F + 1e-6)` avoiding `E^2` overflow on large entries.
fn safe_frob_normalize_2d(e: Tensor<2>) -> Tensor<2> {
    let [r, c] = e.dims();
    let dev = e.device();
    let max_abs_val = e
        .clone()
        .abs()
        .max()
        .into_data()
        .try_to_vec::<f32>()
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(0.0);
    if !max_abs_val.is_finite() || max_abs_val <= 0.0 {
        return Tensor::<2>::zeros([r, c], &dev);
    }
    let e_scaled = e.div_scalar(max_abs_val);
    let scaled_frob = (e_scaled.clone() * e_scaled.clone())
        .sum()
        .sqrt()
        .into_data()
        .try_to_vec::<f32>()
        .ok()
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);
    let denom = scaled_frob + (1e-6_f32 / max_abs_val);
    if !denom.is_finite() || denom <= 0.0 {
        return Tensor::<2>::zeros([r, c], &dev);
    }
    e_scaled.div_scalar(denom)
}

fn tensor_max_abs_checked(t: &Tensor<2>) -> Option<f32> {
    let vals: Vec<f32> = t.clone().into_data().try_to_vec().ok()?;
    let mut max_a = 0.0_f32;
    for v in vals {
        if !v.is_finite() {
            return None;
        }
        let a = v.abs();
        if a > max_a {
            max_a = a;
        }
    }
    Some(max_a)
}

/// Minimum allowed `init_scale` so `init_scale^4` remains safely above `f32` subnormal underflow.
const PSGD_MIN_INIT_SCALE: f32 = 1e-3;
/// Maximum allowed `init_scale` so `init_scale^4` remains safely below `f32` overflow.
const PSGD_MAX_INIT_SCALE: f32 = 1e3;
/// Maximum allowed `max_factor_abs` ceiling so `Q_L^T (Q_L G Q_R^T) Q_R` has safe `f32` headroom.
const PSGD_MAX_FACTOR_ABS_CEILING: f32 = 1e4;
/// Minimum allowed factor magnitude before the reset guard restores `init_scale * I`.
const PSGD_MIN_FACTOR_ABS_FLOOR: f32 = 1e-4;

impl PsgdKronPreconditioner {
    /// Construct a new Kronecker whitening preconditioner for `[m, n]` matrices on `device`.
    ///
    /// # Panics
    /// Panics if `m == 0`, `n == 0`, or any `cfg` field violates its valid domain
    /// (`init_scale` in `[1e-3, 1e3]`, `max_factor_abs` in `[init_scale, 1e4]`).
    #[must_use]
    pub fn new(m: usize, n: usize, cfg: PsgdKronConfig, device: &Device) -> Self {
        assert!(
            m > 0 && n > 0,
            "PsgdKronPreconditioner requires m > 0 and n > 0"
        );
        assert!(cfg.update_freq >= 1, "update_freq must be >= 1");
        assert!(
            cfg.precond_lr.is_finite() && cfg.precond_lr > 0.0 && cfg.precond_lr <= 0.25,
            "precond_lr must lie in (0, 0.25]"
        );
        assert!(
            cfg.damping.is_finite() && cfg.damping >= 0.0,
            "damping must be finite >= 0"
        );
        assert!(
            cfg.init_scale.is_finite()
                && (PSGD_MIN_INIT_SCALE..=PSGD_MAX_INIT_SCALE).contains(&cfg.init_scale),
            "init_scale must be finite and lie in [{PSGD_MIN_INIT_SCALE}, {PSGD_MAX_INIT_SCALE}]"
        );
        assert!(
            cfg.max_factor_abs.is_finite()
                && cfg.max_factor_abs >= cfg.init_scale
                && cfg.max_factor_abs <= PSGD_MAX_FACTOR_ABS_CEILING,
            "max_factor_abs must be finite and lie in [init_scale, {PSGD_MAX_FACTOR_ABS_CEILING}]"
        );
        Self {
            q_l: identity_scaled(m, cfg.init_scale, device),
            q_r: identity_scaled(n, cfg.init_scale, device),
            m,
            n,
            step_count: 0,
            cfg,
            reset_count: 0,
        }
    }

    /// Number of preconditioner steps executed so far.
    #[must_use]
    pub const fn step_count(&self) -> usize {
        self.step_count
    }

    /// Number of times the finiteness/magnitude reset guard reset `(Q_L, Q_R)`.
    #[must_use]
    pub const fn reset_count(&self) -> usize {
        self.reset_count
    }

    /// Current left factor `Q_L: [M, M]`.
    #[must_use]
    pub fn q_left(&self) -> &Tensor<2> {
        &self.q_l
    }

    /// Current right factor `Q_R: [N, N]`.
    #[must_use]
    pub fn q_right(&self) -> &Tensor<2> {
        &self.q_r
    }

    /// Reset both factors cleanly to `init_scale * I`.
    pub fn reset(&mut self) {
        let dev = self.q_l.device();
        self.q_l = identity_scaled(self.m, self.cfg.init_scale, &dev);
        self.q_r = identity_scaled(self.n, self.cfg.init_scale, &dev);
        self.reset_count += 1;
    }

    /// Checked step: updates `(Q_L, Q_R)` when `step_count % update_freq == 0` and returns the
    /// SPD-preconditioned gradient `Q_L^T (Q_L G Q_R^T) Q_R` strictly for
    /// [`ParamGroupKind::Matrix2dHidden`].
    ///
    /// Returns `None` (without advancing `step_count`) for [`ParamGroupKind::ScalarOrHead`],
    /// for non-finite `grad` / active `noise`, or if the preconditioned output overflows to
    /// non-finite values on either an update or off-cadence step.
    #[must_use]
    pub fn step_and_precondition(
        &mut self,
        group: ParamGroupKind,
        grad: Tensor<2>,
        noise: Option<Tensor<2>>,
    ) -> Option<Tensor<2>> {
        if group != ParamGroupKind::Matrix2dHidden {
            return None;
        }
        assert_eq!(
            grad.dims(),
            [self.m, self.n],
            "gradient shape mismatch for PsgdKronPreconditioner"
        );
        tensor_max_abs_checked(&grad)?;
        if self.step_count.is_multiple_of(self.cfg.update_freq) {
            let g_damped = match noise {
                Some(z) if self.cfg.damping > 0.0 => {
                    assert_eq!(z.dims(), [self.m, self.n], "noise shape mismatch");
                    tensor_max_abs_checked(&z)?;
                    grad.clone() + z.mul_scalar(self.cfg.damping)
                }
                _ => grad.clone(),
            };
            self.update_factors(&g_damped);
        }
        let a = self
            .q_l
            .clone()
            .matmul(grad)
            .matmul(self.q_r.clone().transpose());
        let precond = self
            .q_l
            .clone()
            .transpose()
            .matmul(a)
            .matmul(self.q_r.clone());
        tensor_max_abs_checked(&precond)?;
        self.step_count += 1;
        Some(precond)
    }

    fn update_factors(&mut self, g_damped: &Tensor<2>) {
        let dev = self.q_l.device();
        let a = self
            .q_l
            .clone()
            .matmul(g_damped.clone())
            .matmul(self.q_r.clone().transpose()); // [M, N]

        let id_m = identity_scaled(self.m, self.n as f32, &dev);
        let id_n = identity_scaled(self.n, self.m as f32, &dev);
        let e_l = a.clone().matmul(a.clone().transpose()) - id_m;
        let e_r = a.clone().transpose().matmul(a) - id_n;
        if tensor_max_abs_checked(&e_l).is_none() || tensor_max_abs_checked(&e_r).is_none() {
            self.reset();
            return;
        }

        let step_l = safe_frob_normalize_2d(e_l).mul_scalar(self.cfg.precond_lr);
        let step_r = safe_frob_normalize_2d(e_r).mul_scalar(self.cfg.precond_lr);

        let mut next_l = self.q_l.clone() - step_l.matmul(self.q_l.clone());
        let mut next_r = self.q_r.clone() - step_r.matmul(self.q_r.clone());

        let (Some(ml), Some(mr)) = (
            tensor_max_abs_checked(&next_l),
            tensor_max_abs_checked(&next_r),
        ) else {
            self.reset();
            return;
        };
        if ml > self.cfg.max_factor_abs
            || mr > self.cfg.max_factor_abs
            || ml < PSGD_MIN_FACTOR_ABS_FLOOR
            || mr < PSGD_MIN_FACTOR_ABS_FLOOR
        {
            self.reset();
            return;
        }
        // Balance scalar freedom `(c Q_L, c^{-1} Q_R)` preserving exact `Q_L ⊗ Q_R`
        let ratio = (mr / ml).sqrt();
        if ratio.is_finite() && ratio > 0.0 {
            next_l = next_l.mul_scalar(ratio);
            next_r = next_r.div_scalar(ratio);
        }
        if tensor_max_abs_checked(&next_l).is_none() || tensor_max_abs_checked(&next_r).is_none() {
            self.reset();
            return;
        }
        self.q_l = next_l;
        self.q_r = next_r;
    }
}

/// Cautious update mask (`u * g > 0`) with rescale clamped strictly to `<= 2.5` (preventing
/// tiny-overlap spikes when few coordinates align), matching `prism_optimizer_training_spec.md` (v4).
pub fn cautious_update_mask(update: Tensor<2>, grad: Tensor<2>) -> Tensor<2> {
    let [r, c] = update.dims();
    let aligned = (update.clone() * grad).greater_scalar(0.0).float();
    let frac = aligned.clone().mean().clamp_min(0.4); // 1 / 0.4 == 2.5 max rescale clamp
    let inv_frac = frac.recip().unsqueeze_dim::<2>(0).expand([r, c]);
    update * aligned * inv_frac
}

/// `SODA` anchor interpolation step (`theta_{k+1} = (1 - a_k) theta_k + a_k theta_0 - lr * u_k`,
/// `a_k = 1 / (step + 2)`).
pub fn soda_anchor_step(
    theta: Tensor<2>,
    theta0: Tensor<2>,
    update: Tensor<2>,
    lr: f32,
    step: usize,
) -> Tensor<2> {
    let a_k = 1.0_f32 / ((step + 2) as f32);
    theta.mul_scalar(1.0 - a_k) + theta0.mul_scalar(a_k) - update.mul_scalar(lr)
}

/// Configuration for guarded `Val_inner` two-loop L-BFGS post-polish on a frozen training batch.
#[derive(Clone, Debug)]
pub struct GuardedLbfgsConfig {
    /// Maximum number of L-BFGS iterations (`>= 1`).
    pub max_iters: usize,
    /// Two-loop curvature history depth (`m = 10` default).
    pub history_size: usize,
    /// Maximum consecutive `Val_inner` non-improvements before early stop and rollback.
    pub patience: usize,
    /// Armijo sufficient-decrease slope parameter `c1` (`1e-4` default).
    pub armijo_c1: f64,
    /// Maximum backtracking halvings per iteration (`12` default).
    pub max_line_search: usize,
    /// Minimum relative improvement on `Val_inner` required to reset patience.
    pub min_val_improve: f64,
}

impl Default for GuardedLbfgsConfig {
    fn default() -> Self {
        Self {
            max_iters: 25,
            history_size: 10,
            patience: 2,
            armijo_c1: 1e-4,
            max_line_search: 12,
            min_val_improve: 1e-6,
        }
    }
}

/// Result of [`guarded_val_inner_lbfgs_polish`], always returning the best `Val_inner`-validated
/// parameter vector (never worse than the initial iterate when initial `Val_inner` is finite).
#[derive(Clone, Debug)]
pub struct GuardedLbfgsOutcome {
    /// Best validated parameter vector according to `Val_inner` score (higher is better, e.g. `log q`).
    pub best_params: Vec<f64>,
    /// Initial `Val_inner` score before polish.
    pub initial_val_score: f64,
    /// Best achieved `Val_inner` score (always `>= initial_val_score` when finite).
    pub best_val_score: f64,
    /// Number of accepted L-BFGS steps executed.
    pub steps_taken: usize,
    /// True if polish rolled back to an earlier iterate after `Val_inner` degradation.
    pub rolled_back: bool,
}

/// Guarded two-loop L-BFGS polish (`m = cfg.history_size`, Armijo backtracking on frozen train
/// objective `train_loss_and_grad`, strict `Val_inner` maximization via `val_inner_score` with
/// `cfg.patience` non-improvements and guaranteed rollback to the best validated iterate).
#[must_use]
pub fn guarded_val_inner_lbfgs_polish<FLoss, FVal>(
    initial_params: &[f64],
    cfg: &GuardedLbfgsConfig,
    mut train_loss_and_grad: FLoss,
    mut val_inner_score: FVal,
) -> GuardedLbfgsOutcome
where
    FLoss: FnMut(&[f64]) -> (f64, Vec<f64>),
    FVal: FnMut(&[f64]) -> f64,
{
    let n = initial_params.len();
    let init_val = val_inner_score(initial_params);
    let mut best_params = initial_params.to_vec();
    let mut best_val = init_val;
    if n == 0
        || cfg.max_iters == 0
        || !init_val.is_finite()
        || !(cfg.armijo_c1.is_finite() && cfg.armijo_c1 > 0.0 && cfg.armijo_c1 < 1.0)
        || !(cfg.min_val_improve.is_finite() && cfg.min_val_improve >= 0.0)
    {
        return GuardedLbfgsOutcome {
            best_params,
            initial_val_score: init_val,
            best_val_score: best_val,
            steps_taken: 0,
            rolled_back: false,
        };
    }

    let mut x = initial_params.to_vec();
    let (mut f_cur, mut g_cur) = train_loss_and_grad(&x);
    if !f_cur.is_finite() || g_cur.len() != n || !g_cur.iter().all(|v| v.is_finite()) {
        return GuardedLbfgsOutcome {
            best_params,
            initial_val_score: init_val,
            best_val_score: best_val,
            steps_taken: 0,
            rolled_back: false,
        };
    }

    let m_cap = cfg.history_size.max(1);
    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_cap);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_cap);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_cap);

    let mut steps_taken = 0_usize;
    let mut best_step = 0_usize;
    let mut patience_ref = init_val;
    let mut no_improve = 0_usize;

    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b.iter()).map(|(u, v)| u * v).sum() };

    for _ in 0..cfg.max_iters {
        let g_norm = dot(&g_cur, &g_cur).sqrt();
        if !g_norm.is_finite() || g_norm < 1e-9 {
            break;
        }

        // Standard Nocedal & Wright two-loop L-BFGS recursion
        let mut q = g_cur.clone();
        let h_len = s_hist.len();
        let mut alpha = vec![0.0_f64; h_len];
        for i in (0..h_len).rev() {
            alpha[i] = rho_hist[i] * dot(&s_hist[i], &q);
            for j in 0..n {
                q[j] -= alpha[i] * y_hist[i][j];
            }
        }
        let gamma = if let (Some(sl), Some(yl)) = (s_hist.last(), y_hist.last()) {
            let yy = dot(yl, yl);
            let sy = dot(sl, yl);
            if yy > 1e-24 && sy > 0.0 {
                (sy / yy).clamp(1e-6, 1e6)
            } else {
                1.0
            }
        } else {
            (1.0 / g_norm).min(1.0)
        };
        let mut r: Vec<f64> = q.iter().map(|&v| gamma * v).collect();
        for i in 0..h_len {
            let beta = rho_hist[i] * dot(&y_hist[i], &r);
            let diff = alpha[i] - beta;
            for j in 0..n {
                r[j] += s_hist[i][j] * diff;
            }
        }
        let mut dir: Vec<f64> = r.into_iter().map(|v| -v).collect();
        let mut dir_deriv = dot(&g_cur, &dir);
        if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
            // Reset to steepest descent on non-descent curvature direction
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let scale = (1.0 / g_norm).min(1.0);
            for j in 0..n {
                dir[j] = -scale * g_cur[j];
            }
            dir_deriv = dot(&g_cur, &dir);
            if !dir_deriv.is_finite() || dir_deriv >= 0.0 {
                break;
            }
        }

        // Armijo backtracking line search on frozen training batch
        let mut step_size = 1.0_f64;
        let mut accepted = None;
        let mut x_cand = vec![0.0_f64; n];
        for _ in 0..cfg.max_line_search.max(1) {
            for j in 0..n {
                x_cand[j] = x[j] + step_size * dir[j];
            }
            let (f_next, g_next) = train_loss_and_grad(&x_cand);
            if f_next.is_finite()
                && g_next.len() == n
                && g_next.iter().all(|v| v.is_finite())
                && f_next <= f_cur + cfg.armijo_c1 * step_size * dir_deriv
            {
                accepted = Some((x_cand.clone(), f_next, g_next));
                break;
            }
            step_size *= 0.5;
        }
        let Some((x_next, f_next, g_next)) = accepted else {
            break;
        };

        let s_vec: Vec<f64> = x_next.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let y_vec: Vec<f64> = g_next
            .iter()
            .zip(g_cur.iter())
            .map(|(a, b)| a - b)
            .collect();
        let sy = dot(&s_vec, &y_vec);
        let sn = dot(&s_vec, &s_vec).sqrt();
        let yn = dot(&y_vec, &y_vec).sqrt();
        if sy.is_finite() && sy > 1e-10 * sn * yn {
            if s_hist.len() == m_cap {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / sy);
        }

        x = x_next;
        f_cur = f_next;
        g_cur = g_next;
        steps_taken += 1;

        let val_score = val_inner_score(&x);
        // Track the strict best finite iterate independently of patience thresholding so
        // every genuine improvement is retained and a worse score can never replace the incumbent.
        if val_score.is_finite() && val_score > best_val {
            best_val = val_score;
            best_params.clone_from(&x);
            best_step = steps_taken;
        }
        let rel_thresh = cfg.min_val_improve * (1.0 + patience_ref.abs());
        if val_score.is_finite() && val_score > patience_ref + rel_thresh {
            patience_ref = val_score;
            no_improve = 0;
        } else {
            no_improve += 1;
            if no_improve >= cfg.patience.max(1) {
                break;
            }
        }
    }

    GuardedLbfgsOutcome {
        best_params,
        initial_val_score: init_val,
        best_val_score: best_val,
        steps_taken,
        rolled_back: best_step < steps_taken,
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn param_group_router_protects_rqs_gmm_norms_biases_and_made_masks() {
        assert_eq!(
            classify_param_group("blocks.0.l0.weight", 2),
            ParamGroupKind::Matrix2dHidden
        );
        assert_eq!(
            classify_param_group("blocks.0.l0.bias", 1),
            ParamGroupKind::ScalarOrHead
        );
        assert_eq!(
            classify_param_group("blocks.0.rqs_head.weight", 2),
            ParamGroupKind::ScalarOrHead
        );
        assert_eq!(
            classify_param_group("base.l1.weight", 2),
            ParamGroupKind::ScalarOrHead
        );
        assert_eq!(
            classify_param_group("blocks.0.l2.weight", 2),
            ParamGroupKind::ScalarOrHead
        );
        assert_eq!(
            classify_param_group("made.layer0.weight", 2),
            ParamGroupKind::ScalarOrHead
        );
        assert_eq!(
            classify_param_group("blocks.1.masked_linear.weight", 2),
            ParamGroupKind::ScalarOrHead
        );

        let dev = Device::default();
        let g = Tensor::<2>::ones([4, 4], &dev);
        assert!(routed_muon_update(ParamGroupKind::ScalarOrHead, g.clone(), 5).is_none());
        assert!(routed_muon_update(ParamGroupKind::Matrix2dHidden, g, 5).is_some());

        let gb = Tensor::<3>::ones([3, 4, 4], &dev);
        assert!(routed_batched_muon_update(ParamGroupKind::ScalarOrHead, gb.clone(), 5).is_none());
        assert!(routed_batched_muon_update(ParamGroupKind::Matrix2dHidden, gb, 5).is_some());
    }

    #[test]
    fn polar_express_muon_produces_semi_orthogonal_scaled_update_and_cautious_clamps() {
        let dev = Device::default();
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4D55_4F4E, 0);
        let m = 8_usize;
        let n = 4_usize;
        let g_v: Vec<f32> = (0..m * n).map(|_| rng.normal_f64() as f32).collect();
        let g = Tensor::<1>::from_floats(g_v.as_slice(), &dev).reshape([m, n]);

        let upd = polar_express_muon_update(g.clone(), 5);
        // Remove exact `0.2 * sqrt(max(m, n))` scale and verify `P^T P ≈ I_4`
        let scale = 0.2 * (m.max(n) as f32).sqrt();
        let p = upd.clone().div_scalar(scale);
        let ptp: Vec<f32> = p
            .clone()
            .transpose()
            .matmul(p)
            .into_data()
            .try_to_vec()
            .unwrap();
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (ptp[i * n + j] - target).abs() < 0.25,
                    "P^T P[{i},{j}]={} far from {target}",
                    ptp[i * n + j]
                );
            }
        }

        // Cautious mask zeros anti-aligned entries and keeps outputs finite
        let masked: Vec<f32> = cautious_update_mask(upd, g)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(masked.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn batched_polar_express_muon_matches_single_slice_for_tall_and_wide() {
        let dev = Device::default();
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x424D_4D31, 0);
        for (groups, m, n) in [(4_usize, 8_usize, 4_usize), (3_usize, 4_usize, 8_usize)] {
            let g_v: Vec<f32> = (0..groups * m * n)
                .map(|_| rng.normal_f64() as f32)
                .collect();
            let g_batch = Tensor::<1>::from_floats(g_v.as_slice(), &dev).reshape([groups, m, n]);
            let batched_out: Vec<f32> = batched_polar_express_muon_update(g_batch, 5)
                .into_data()
                .try_to_vec()
                .unwrap();

            for idx in 0..groups {
                let slice = &g_v[idx * m * n..(idx + 1) * m * n];
                let single_t = Tensor::<1>::from_floats(slice, &dev).reshape([m, n]);
                let single_out: Vec<f32> = polar_express_muon_update(single_t, 5)
                    .into_data()
                    .try_to_vec()
                    .unwrap();
                for k in 0..(m * n) {
                    let b_val = batched_out[idx * m * n + k];
                    let s_val = single_out[k];
                    assert!(
                        (b_val - s_val).abs() < 2e-4,
                        "batched Muon mismatch ({groups}x{m}x{n}) slice={idx} elem={k}: batched={b_val} single={s_val}"
                    );
                }
            }
        }
    }

    #[test]
    fn guarded_lbfgs_converges_on_ill_conditioned_quadratic_and_rolls_back_on_overfit() {
        // 1. Converges rapidly on an ill-conditioned quadratic when train and val align.
        let weights = [1.0_f64, 25.0, 100.0, 0.25];
        let target = [1.5_f64, -2.0, 0.5, 3.0];
        let x0 = [0.0_f64; 4];
        let out = guarded_val_inner_lbfgs_polish(
            &x0,
            &GuardedLbfgsConfig::default(),
            |x| {
                let mut f = 0.0;
                let mut g = vec![0.0; 4];
                for i in 0..4 {
                    let d = x[i] - target[i];
                    f += 0.5 * weights[i] * d * d;
                    g[i] = weights[i] * d;
                }
                (f, g)
            },
            |x| {
                let mut f = 0.0;
                for i in 0..4 {
                    let d = x[i] - target[i];
                    f += 0.5 * weights[i] * d * d;
                }
                -f
            },
        );
        assert!(
            out.best_val_score > -1e-6,
            "L-BFGS did not converge: {out:?}"
        );
        for i in 0..4 {
            assert!((out.best_params[i] - target[i]).abs() < 1e-3);
        }

        // 2. Rolls back strictly to initial iterate when train descent degrades Val_inner.
        let out_rb = guarded_val_inner_lbfgs_polish(
            &[0.0_f64, 0.0],
            &GuardedLbfgsConfig {
                patience: 2,
                ..GuardedLbfgsConfig::default()
            },
            |x| {
                // Train objective pulls toward [10.0, 10.0]
                let d0 = x[0] - 10.0;
                let d1 = x[1] - 10.0;
                (0.5 * (d0 * d0 + d1 * d1), vec![d0, d1])
            },
            |x| {
                // Val_inner peaks strictly at [0.0, 0.0]
                -(x[0] * x[0] + x[1] * x[1])
            },
        );
        assert!(out_rb.rolled_back);
        assert!(out_rb.steps_taken <= 2);
        assert!((out_rb.best_val_score - out_rb.initial_val_score).abs() < 1e-12);
        assert_eq!(out_rb.best_params, vec![0.0, 0.0]);

        // 3. Invalid config (non-finite / out-of-range armijo_c1 or negative min_val_improve) fails closed.
        for bad_cfg in [
            GuardedLbfgsConfig {
                armijo_c1: f64::NEG_INFINITY,
                ..GuardedLbfgsConfig::default()
            },
            GuardedLbfgsConfig {
                armijo_c1: 0.0,
                ..GuardedLbfgsConfig::default()
            },
            GuardedLbfgsConfig {
                armijo_c1: 1.0,
                ..GuardedLbfgsConfig::default()
            },
            GuardedLbfgsConfig {
                min_val_improve: -1.0,
                ..GuardedLbfgsConfig::default()
            },
            GuardedLbfgsConfig {
                min_val_improve: f64::NAN,
                ..GuardedLbfgsConfig::default()
            },
        ] {
            let res = guarded_val_inner_lbfgs_polish(
                &[1.0_f64],
                &bad_cfg,
                |x| (0.5 * x[0] * x[0], vec![x[0]]),
                |x| -x[0] * x[0],
            );
            assert_eq!(res.steps_taken, 0);
            assert_eq!(res.best_params, vec![1.0]);
        }

        // 4. Genuine small improvement (< 1e-6) is still retained as best_params.
        let out_small = guarded_val_inner_lbfgs_polish(
            &[1e-4_f64],
            &GuardedLbfgsConfig::default(),
            |x| (0.5 * x[0] * x[0], vec![x[0]]),
            |x| -x[0] * x[0],
        );
        assert!(out_small.best_val_score > out_small.initial_val_score);
        assert!(out_small.best_params[0].abs() < 1e-4);
    }

    #[test]
    fn psgd_kron_whitens_anisotropic_gradients_enforces_routing_and_resets_on_nan() {
        let dev = Device::default();
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5053_4744, 0);
        let m = 4_usize;
        let n = 3_usize;
        let cfg = PsgdKronConfig {
            precond_lr: 0.15,
            update_freq: 5,
            damping: 1e-4,
            init_scale: 1.0,
            max_factor_abs: 1e3,
        };
        let mut pre = PsgdKronPreconditioner::new(m, n, cfg, &dev);

        // Protected ScalarOrHead must be rejected cleanly
        let ones = Tensor::<2>::ones([m, n], &dev);
        assert!(
            pre.step_and_precondition(ParamGroupKind::ScalarOrHead, ones, None)
                .is_none()
        );
        assert_eq!(pre.step_count(), 0);

        // Anisotropic Kronecker covariance: row scales [10, 1, 0.2, 0.1], col scales [5, 1, 0.2]
        let row_s = [10.0_f64, 1.0, 0.2, 0.1];
        let col_s = [5.0_f64, 1.0, 0.2];
        let mut prev_ql: Vec<f32> = Vec::new();
        for step in 0..45_usize {
            let mut g_v = Vec::with_capacity(m * n);
            let mut z_v = Vec::with_capacity(m * n);
            for &rs in &row_s {
                for &cs in &col_s {
                    g_v.push((rs * cs * rng.normal_f64()) as f32);
                    z_v.push(rng.normal_f64() as f32);
                }
            }
            let g = Tensor::<1>::from_floats(g_v.as_slice(), &dev).reshape([m, n]);
            let z = Tensor::<1>::from_floats(z_v.as_slice(), &dev).reshape([m, n]);
            let pg = pre
                .step_and_precondition(ParamGroupKind::Matrix2dHidden, g.clone(), Some(z))
                .expect("Matrix2dHidden must succeed");

            // Strict SPD descent check: `<G, P(G)> >= 0` on every single step
            let inner: f32 = (g * pg).sum().into_data().try_to_vec::<f32>().unwrap()[0];
            assert!(
                inner.is_finite() && inner >= 0.0,
                "PSGD-Kron violated SPD descent at step {step}: inner={inner}"
            );

            // Verify update_freq = 5 cadence: Q_L stays unchanged on steps 1..4 mod 5
            let cur_ql: Vec<f32> = pre.q_left().clone().into_data().try_to_vec().unwrap();
            if step % 5 != 0 {
                assert_eq!(cur_ql, prev_ql, "Q_L updated off-cadence at step {step}");
            }
            prev_ql = cur_ql;
        }

        // After whitening, high-variance row 0 must receive strictly smaller Q_L weight than row 3
        let ql_vals: Vec<f32> = pre.q_left().clone().into_data().try_to_vec().unwrap();
        let norm_row0 = (0..m).map(|c| ql_vals[c] * ql_vals[c]).sum::<f32>().sqrt();
        let norm_row3 = (0..m)
            .map(|c| ql_vals[3 * m + c] * ql_vals[3 * m + c])
            .sum::<f32>()
            .sqrt();
        assert!(
            norm_row0 < norm_row3,
            "PSGD-Kron did not attenuate high-variance row 0 relative to row 3: {norm_row0} vs {norm_row3}"
        );

        // 1. On-cadence (step_count = 45, 45 % 5 == 0): NaN gradient is rejected cleanly (returns None)
        let mut bad_g = vec![0.0_f32; m * n];
        bad_g[0] = f32::NAN;
        let bad_t = Tensor::<1>::from_floats(bad_g.as_slice(), &dev).reshape([m, n]);
        assert_eq!(pre.step_count() % 5, 0);
        assert!(
            pre.step_and_precondition(ParamGroupKind::Matrix2dHidden, bad_t.clone(), None)
                .is_none(),
            "on-cadence NaN gradient must be rejected"
        );
        assert_eq!(pre.step_count(), 45);

        // 2. Finite overflow gradient on an update step triggers factor reset cleanly
        let huge_g = Tensor::<2>::ones([m, n], &dev).mul_scalar(1e25_f32);
        let res_huge = pre.step_and_precondition(ParamGroupKind::Matrix2dHidden, huge_g, None);
        assert!(pre.reset_count() >= 1);
        let out_huge: Vec<f32> = res_huge
            .expect("finite 1e25 gradient after reset to I remains finite")
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(out_huge.iter().all(|v| v.is_finite()));
        assert_eq!(pre.step_count(), 46); // now off-cadence (46 % 5 == 1)

        // 3. Off-cadence (46 % 5 != 0): NaN gradient is also rejected cleanly (never returns Some(NaN))
        assert_ne!(pre.step_count() % 5, 0);
        assert!(
            pre.step_and_precondition(ParamGroupKind::Matrix2dHidden, bad_t, None)
                .is_none(),
            "off-cadence NaN gradient must be rejected"
        );
        assert_eq!(pre.step_count(), 46);

        // 4. Final output overflow guard rejects preconditioned overflow on both cadences
        let mut pre_hi = PsgdKronPreconditioner::new(
            2,
            2,
            PsgdKronConfig {
                init_scale: 10.0,
                update_freq: 3,
                ..PsgdKronConfig::default()
            },
            &dev,
        );
        let ovf_g = Tensor::<2>::ones([2, 2], &dev).mul_scalar(1e36_f32);
        // On-cadence (step 0): 10^4 * 1e36 overflows f32 -> rejected
        assert!(
            pre_hi
                .step_and_precondition(ParamGroupKind::Matrix2dHidden, ovf_g.clone(), None)
                .is_none(),
            "on-cadence output overflow must be rejected"
        );
        // Advance one healthy step to move off-cadence (step 1)
        let ok_g = Tensor::<2>::ones([2, 2], &dev);
        assert!(
            pre_hi
                .step_and_precondition(ParamGroupKind::Matrix2dHidden, ok_g, None)
                .is_some()
        );
        assert_eq!(pre_hi.step_count(), 1);
        assert!(
            pre_hi
                .step_and_precondition(ParamGroupKind::Matrix2dHidden, ovf_g, None)
                .is_none(),
            "off-cadence output overflow must be rejected"
        );

        let ql_after: Vec<f32> = pre.q_left().clone().into_data().try_to_vec().unwrap();
        assert!(ql_after.iter().all(|v| v.is_finite()));
    }

    #[test]
    #[should_panic(expected = "init_scale must be finite")]
    fn psgd_kron_rejects_underflowing_init_scale() {
        let dev = Device::default();
        let _ = PsgdKronPreconditioner::new(
            2,
            2,
            PsgdKronConfig {
                init_scale: 1e-15,
                ..PsgdKronConfig::default()
            },
            &dev,
        );
    }

    #[test]
    #[should_panic(expected = "init_scale must be finite")]
    fn psgd_kron_rejects_overflowing_init_scale() {
        let dev = Device::default();
        let _ = PsgdKronPreconditioner::new(
            2,
            2,
            PsgdKronConfig {
                init_scale: 1e10,
                max_factor_abs: 1e10,
                ..PsgdKronConfig::default()
            },
            &dev,
        );
    }

    #[test]
    #[should_panic(expected = "max_factor_abs must be finite")]
    fn psgd_kron_rejects_excessive_max_factor_abs() {
        let dev = Device::default();
        let _ = PsgdKronPreconditioner::new(
            2,
            2,
            PsgdKronConfig {
                init_scale: 1.0,
                max_factor_abs: 1e10,
                ..PsgdKronConfig::default()
            },
            &dev,
        );
    }

    #[test]
    fn polar_express_muon_guards_zero_tiny_noise_and_preserves_dead_rows() {
        let dev = Device::default();

        // 1) Zero-init output heads, AdaLN-Zero cond_mod, ActNorm, and pos_emb stay ScalarOrHead
        for protected in [
            "tarflow.b0.head.weight",
            "tarflow.b0.l0.cond_mod.weight",
            "dual.net1.w3",
            "acts.0.act_log_scale",
            "tarflow.b0.pos_emb",
        ] {
            assert_eq!(
                classify_param_group(protected, 2),
                ParamGroupKind::ScalarOrHead,
                "{protected} must route to ScalarOrHead"
            );
        }

        // 2) Exact zero matrix emits exact zero update (no NaN / Inf)
        let z = Tensor::<2>::zeros([8, 12], &dev);
        let uz: Vec<f32> = polar_express_muon_update(z, 5)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(uz.iter().all(|&v| v == 0.0));

        // 3) Tiny FP32 dust matrix (||G||_F = 1e-10 <= MUON_MIN_FROB_NORM) emits exact zero (no unit-SV blowup!)
        let dust_vals: Vec<f32> = (0..96).map(|i| ((i as f32) - 48.0) * 1e-12_f32).collect();
        let dust = Tensor::<1>::from_floats(dust_vals.as_slice(), &dev).reshape([8, 12]);
        let ud: Vec<f32> = polar_express_muon_update(dust.clone(), 5)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            ud.iter().all(|&v| v == 0.0),
            "tiny-norm dust gradient must emit exact 0.0, got max={}",
            ud.iter().map(|v| v.abs()).fold(0.0_f32, f32::max)
        );

        // 4) Batched [2, 8, 12]: slice 0 active rank-1 with dead rows 4..8, slice 1 tiny dust
        let mut active_vals = vec![0.0_f32; 8 * 12];
        for r in 0..4 {
            for c in 0..12 {
                active_vals[r * 12 + c] = ((r + 1) as f32) * (((c as f32) - 5.5) * 0.2);
            }
        }
        let mut stack_vals = active_vals;
        stack_vals.extend_from_slice(&dust_vals);
        let batched = Tensor::<1>::from_floats(stack_vals.as_slice(), &dev).reshape([2, 8, 12]);
        let ub: Vec<f32> = batched_polar_express_muon_update(batched, 5)
            .into_data()
            .try_to_vec()
            .unwrap();
        // Slice 0 active rows nonzero, dead rows 4..8 exact zero (< 1e-7)
        let active_max = ub[..4 * 12].iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        let dead_max = ub[4 * 12..8 * 12]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        assert!(active_max > 0.1, "active rank-1 rows must remain nonzero");
        assert!(
            dead_max < 1e-7,
            "dead rows in rank-1 matrix must remain zero, got {dead_max:.3e}"
        );
        // Slice 1 (tiny dust) stays exact zero independently of slice 0!
        assert!(
            ub[8 * 12..].iter().all(|&v| v == 0.0),
            "tiny-dust batched slice must stay exact 0.0"
        );

        // 5) Non-finite (NaN / Inf) inputs emit exact finite zero without leaking NaN
        let bad_nan = Tensor::<1>::from_floats(
            [
                1.0_f32,
                f32::NAN,
                0.5,
                -0.2,
                0.3,
                0.1,
                -0.4,
                0.2,
                0.0,
                0.1,
                0.2,
                0.3,
            ]
            .as_slice(),
            &dev,
        )
        .reshape([3, 4]);
        let upd_nan: Vec<f32> = polar_express_muon_update(bad_nan, 5)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            upd_nan.iter().all(|&v| v == 0.0),
            "NaN matrix must emit exact 0.0: {upd_nan:?}"
        );
        let bad_inf = Tensor::<1>::from_floats(
            [
                f32::INFINITY,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            ]
            .as_slice(),
            &dev,
        )
        .reshape([4, 3]); // Also exercises tall-matrix transpose path
        let upd_inf: Vec<f32> = polar_express_muon_update(bad_inf, 5)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(
            upd_inf.iter().all(|&v| v == 0.0),
            "Inf matrix must emit exact 0.0: {upd_inf:?}"
        );
    }
}
