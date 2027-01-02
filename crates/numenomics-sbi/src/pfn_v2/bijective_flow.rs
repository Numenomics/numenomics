//! H3+H7 Bounded-Tail Bijective Conditional Flow + Split-Conformal Calibration (`pfn_kernels::conformal_rank`) + `FrozenPfnV2`.

use super::linalg::{
    LayerNormWeights, LinearWeights, Result, invalid, orthogonalize_square_preserving_sign, probit,
    quantile_sorted, silu, softplus, solve_lower_vec,
};
use super::measure_op::HeavyTailMeasureOpEncoder;
use super::mesa_newton::ScoreNewtonMesaFiber;
use super::{PosteriorCapability, PosteriorEstimateV2, VisiblePosteriorContext};
use crate::{SbiError, pfn_kernels};
use numenomics_core::rng::Substream;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const FROZEN_SCHEMA_V2: &str = "numenomics.frozen_pfn.v2";

/// Single coupling layer in `BoundedTailBijectiveFlow`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CouplingLayer {
    /// Binary mask of length `theta_dim` (`1.0` = identity pass-through, `0.0` = transformed).
    pub mask: Vec<f64>,
    /// Fixed row-major orthogonal matrix `Q` of shape `(theta_dim, theta_dim)`.
    pub q_orth: Vec<f64>,
    pub fc0: LinearWeights,
    pub fc1: LinearWeights,
    pub fc2: LinearWeights,
}

impl CouplingLayer {
    pub fn validate(&self, theta_dim: usize, d_ctx: usize) -> Result<()> {
        let q_len = theta_dim
            .checked_mul(theta_dim)
            .ok_or_else(|| invalid("coupling layer theta_dim^2 overflow"))?;
        if self.mask.len() != theta_dim || self.q_orth.len() != q_len {
            return Err(invalid(
                "coupling layer mask or orthogonal matrix shape mismatch",
            ));
        }
        for &m in &self.mask {
            let bits = m.to_bits();
            if bits != 0.0_f64.to_bits()
                && bits != (-0.0_f64).to_bits()
                && bits != 1.0_f64.to_bits()
            {
                return Err(invalid(
                    "coupling layer mask must be strictly binary {0.0, 1.0}",
                ));
            }
        }
        // Enforce machine-tight Frobenius & trace orthogonality ||Q^T Q - I||_F <= 1e-12 and
        // |tr(Q^T Q) - d| <= 1e-12 so Q^-1 == Q^T and |log|det Q|| <= 5e-13 at any dimension d!
        let mut frob_sq = 0.0;
        let mut trace_err = 0.0;
        for i in 0..theta_dim {
            for j in 0..=i {
                let mut dot_ij = 0.0;
                for k in 0..theta_dim {
                    dot_ij += self.q_orth[k * theta_dim + i] * self.q_orth[k * theta_dim + j];
                }
                if !dot_ij.is_finite() {
                    return Err(invalid("non-finite entry in coupling layer Q"));
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = dot_ij - expected;
                if i == j {
                    trace_err += diff;
                    frob_sq += diff * diff;
                } else {
                    frob_sq += 2.0 * diff * diff;
                }
            }
        }
        if frob_sq.sqrt() > 1e-12 || trace_err.abs() > 1e-12 {
            return Err(invalid(
                "coupling layer orthogonal matrix failed strict 1e-12 ||Q^T Q - I||_F / trace check",
            ));
        }
        self.fc0.validate()?;
        self.fc1.validate()?;
        self.fc2.validate()?;
        let fc0_in = theta_dim
            .checked_add(d_ctx)
            .ok_or_else(|| invalid("coupling layer theta_dim + d_ctx overflow"))?;
        let fc2_out = theta_dim
            .checked_mul(2)
            .ok_or_else(|| invalid("coupling layer 2 * theta_dim overflow"))?;
        if self.fc0.in_dim != fc0_in
            || self.fc0.out_dim != self.fc1.in_dim
            || self.fc1.out_dim != self.fc2.in_dim
            || self.fc2.out_dim != fc2_out
        {
            return Err(invalid(
                "coupling layer MLP dimensions do not form a valid chain",
            ));
        }
        Ok(())
    }
}

/// Exact globally bijective coupling + fixed-orthogonal conditional flow with bounded tail extrapolation.
///
/// Matches Python `BoundedTailBijectiveFlow`:
/// - Conditioner input: `[asinh(x * mask), c]`
/// - Scale: `s = 1.2 * tanh(s / 1.2) * (1 - mask)`
/// - Shift: `t = 6.0 * tanh(t / 6.0) * (1 - mask)`
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoundedTailBijectiveFlow {
    pub theta_dim: usize,
    pub d_ctx: usize,
    pub layers: Vec<CouplingLayer>,
}

impl BoundedTailBijectiveFlow {
    pub fn validate(&self) -> Result<()> {
        if self.theta_dim == 0 || self.layers.is_empty() {
            return Err(invalid(
                "bijective flow requires theta_dim >= 1 and >= 1 layer",
            ));
        }
        for l in &self.layers {
            l.validate(self.theta_dim, self.d_ctx)?;
        }
        Ok(())
    }

    /// Exact bijective forward pass: whitened `z` -> base `u`, plus exact `log|det du/dz|`.
    pub fn forward_to_base(&self, z_in: &[f64], c: &[f64]) -> Result<(Vec<f64>, f64)> {
        let d = self.theta_dim;
        if z_in.len() != d || c.len() != self.d_ctx {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: z_in.len(),
            });
        }
        let mut x = z_in.to_vec();
        if !x.iter().all(|v| v.is_finite()) {
            return Ok((vec![f64::INFINITY; d], 0.0));
        }
        let mut x_rot = vec![0.0; d];
        let mut inp = vec![0.0; d + self.d_ctx];
        let mut log_det = 0.0_f64;

        for layer in &self.layers {
            // x_rot = x @ Q (row vector times Q)
            for col in 0..d {
                let mut sum = 0.0;
                for row in 0..d {
                    sum += x[row] * layer.q_orth[row * d + col];
                }
                x_rot[col] = sum;
            }
            if !x_rot.iter().all(|v| v.is_finite()) {
                return Ok((vec![f64::INFINITY; d], 0.0));
            }
            for j in 0..d {
                inp[j] = (x_rot[j] * layer.mask[j]).asinh();
            }
            inp[d..].copy_from_slice(c);

            let mut h0 = layer.fc0.forward_vec(&inp);
            for v in &mut h0 {
                *v = silu(*v);
            }
            let mut h1 = layer.fc1.forward_vec(&h0);
            for v in &mut h1 {
                *v = silu(*v);
            }
            let st = layer.fc2.forward_vec(&h1);

            for j in 0..d {
                let m = layer.mask[j];
                let inv_m = 1.0 - m;
                let s = 1.2 * (st[j] / 1.2).tanh() * inv_m;
                let t = 6.0 * (st[d + j] / 6.0).tanh() * inv_m;
                x[j] = x_rot[j] * m + inv_m * (x_rot[j] * s.exp() + t);
                log_det += s;
            }
            if !x.iter().all(|v| v.is_finite()) {
                return Ok((vec![f64::INFINITY; d], 0.0));
            }
        }
        Ok((x, log_det))
    }

    /// Exact bijective inverse pass: base `u` -> whitened `z`.
    pub fn inverse_from_base(&self, u_in: &[f64], c: &[f64]) -> Result<Vec<f64>> {
        let d = self.theta_dim;
        if u_in.len() != d || c.len() != self.d_ctx {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: u_in.len(),
            });
        }
        let mut x = u_in.to_vec();
        let mut x_prev = vec![0.0; d];
        let mut inp = vec![0.0; d + self.d_ctx];

        for layer in self.layers.iter().rev() {
            for j in 0..d {
                inp[j] = (x[j] * layer.mask[j]).asinh();
            }
            inp[d..].copy_from_slice(c);

            let mut h0 = layer.fc0.forward_vec(&inp);
            for v in &mut h0 {
                *v = silu(*v);
            }
            let mut h1 = layer.fc1.forward_vec(&h0);
            for v in &mut h1 {
                *v = silu(*v);
            }
            let st = layer.fc2.forward_vec(&h1);

            for j in 0..d {
                let m = layer.mask[j];
                let inv_m = 1.0 - m;
                let s = 1.2 * (st[j] / 1.2).tanh() * inv_m;
                let t = 6.0 * (st[d + j] / 6.0).tanh() * inv_m;
                x_prev[j] = x[j] * m + inv_m * ((x[j] - t) * (-s).exp());
            }
            // x = x_prev @ Q^T
            for row in 0..d {
                let mut sum = 0.0;
                for col in 0..d {
                    sum += x_prev[col] * layer.q_orth[row * d + col];
                }
                x[row] = sum;
            }
        }
        Ok(x)
    }
}

/// Exact exchangeable finite-sample split-conformal radius quantile for an exact dyadic
/// miscoverage level `alpha = a_dyadic / 2^24` (`0 < a_dyadic < 2^24`), wired directly to
/// Lean/Anneal-verified [`pfn_kernels::conformal_rank`].
///
/// Returns [`SbiError::InsufficientData`] when `conformal_rank(M, a_dyadic) > M`.
pub fn exact_conformal_radius_dyadic(abs_u: &[f64], a_dyadic: u64) -> Result<f64> {
    const DYADIC_M: u64 = 1 << 24;
    if abs_u.is_empty() {
        return Err(SbiError::InsufficientData {
            detail: "empty calibration set for conformal quantile".into(),
        });
    }
    if a_dyadic == 0 || a_dyadic >= DYADIC_M {
        return Err(invalid("dyadic alpha numerator must lie in 1..2^24"));
    }
    let mut sorted: Vec<f64> = abs_u.iter().copied().map(f64::abs).collect();
    if !sorted.iter().all(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite calibration coordinates".into(),
        });
    }
    sorted.sort_by(f64::total_cmp);

    let m = sorted.len();
    let rank_1idx = pfn_kernels::conformal_rank(m as u64, a_dyadic);
    if rank_1idx == 0 {
        return Err(invalid("conformal_rank returned sentinel 0"));
    }
    let rank = rank_1idx as usize;
    if rank > m {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "dyadic conformal level {a_dyadic}/2^24 requires rank {rank} > {m} calibration samples"
            ),
        });
    }
    Ok(sorted[rank - 1])
}

/// Exact exchangeable finite-sample split-conformal radius quantile `s_{(ceil((M+1)(1-alpha)))}`
/// for arbitrary floating-point `alpha in (0, 1)` without 24-bit dyadic rounding distortion.
///
/// Returns [`SbiError::InsufficientData`] when `ceil((M + 1) * (1 - alpha)) > M` (including
/// ultra-small `alpha`, which is never silently clamped upward). For exact dyadic `a / 2^24`
/// wired to Lean-verified [`pfn_kernels::conformal_rank`], see [`exact_conformal_radius_dyadic`].
pub fn exact_conformal_radius(abs_u: &[f64], alpha: f64) -> Result<f64> {
    if abs_u.is_empty() {
        return Err(SbiError::InsufficientData {
            detail: "empty calibration set for conformal quantile".into(),
        });
    }
    if !(0.0 < alpha && alpha < 1.0 && alpha.is_finite()) {
        return Err(invalid("conformal alpha must lie strictly in (0, 1)"));
    }
    let mut sorted: Vec<f64> = abs_u.iter().copied().map(f64::abs).collect();
    if !sorted.iter().all(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite calibration coordinates".into(),
        });
    }
    sorted.sort_by(f64::total_cmp);

    let m = sorted.len();
    // Exact 128-bit integer evaluation of ceil((m + 1) * (1 - alpha)) = (m + 1) - floor((m + 1) * alpha)
    // directly from the exact IEEE-754 significand/exponent of `alpha` (zero double-rounding on
    // boundaries such as M=99, alpha=0.44 -> exact rank 56, never 57!).
    let bits = alpha.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (sig, shift): (u64, i32) = if raw_exp == 0 {
        (frac, 1074)
    } else {
        ((1u64 << 52) | frac, 1075 - raw_exp)
    };
    let floor_part = if shift >= 128 {
        0usize
    } else if shift <= 0 {
        m + 1
    } else {
        ((((m + 1) as u128) * u128::from(sig)) >> (shift as u32)) as usize
    };
    let rank = (m + 1).saturating_sub(floor_part);
    if rank == 0 || rank > m {
        return Err(SbiError::InsufficientData {
            detail: format!(
                "conformal coverage 1 - {alpha} requires rank {rank} > {m} calibration samples"
            ),
        });
    }
    Ok(sorted[rank - 1])
}

/// Regularized H7 Gaussian base temperature estimator anchored to [`exact_conformal_radius`].
///
/// Uses exact `probit(1 - alpha / 2)` for arbitrary `alpha in (0, 1)` and blends with the
/// 95%-winsorized RMS, clipped to `[0.85, 1.45]`. For unclipped finite-sample distribution-free
/// coverage guarantees, call [`exact_conformal_radius`] directly.
pub fn calibrate_split_conformal_tau(abs_u: &[f64], alpha: f64) -> Result<f64> {
    if abs_u.is_empty() {
        return Ok(1.0);
    }
    let q_conf = exact_conformal_radius(abs_u, alpha)?;
    let mut sorted: Vec<f64> = abs_u.iter().copied().map(f64::abs).collect();
    sorted.sort_by(f64::total_cmp);
    let m = sorted.len();
    let z_crit = probit(1.0 - 0.5 * alpha).max(1e-6);
    let tau_q = q_conf / z_crit;

    let q95 = quantile_sorted(&sorted, 0.95);
    let rms_sq: f64 = sorted
        .iter()
        .map(|&v| {
            let vc = v.min(q95);
            vc * vc
        })
        .sum::<f64>()
        / (m as f64);
    let tau_rms = rms_sq.sqrt();
    Ok((0.65 * tau_q + 0.35 * tau_rms).clamp(0.85, 1.45))
}

/// Optional direct-mesa fiber head (used when `y_dim == 1 && x_dim == theta_dim`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirectMesaHead {
    pub fuse_0: LinearWeights,
    pub fuse_1: LinearWeights,
    pub fuse_ln: LayerNormWeights,
    pub res_mu_0: LinearWeights,
    pub res_mu_1: LinearWeights,
}

/// Optional fallback preconditioner head (used when `x_dim != theta_dim`, e.g., Lotka-Volterra / Funnel).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FallbackPrecondHead {
    pub fuse_0: LinearWeights,
    pub fuse_1: LinearWeights,
    pub fuse_ln: LayerNormWeights,
    pub precond_0: LinearWeights,
    pub precond_1: LinearWeights,
}

/// Complete frozen Track A (`PFN-Param`) v2 model artifact (`numenomics.frozen_pfn.v2`).
///
/// Trains in `PyTorch` on GPU (VMBus-safe CUDA Graphs) and deploys zero-dependency pure Rust!
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FrozenPfnV2 {
    pub schema: String,
    pub family_id: String,
    pub x_dim: usize,
    pub y_dim: usize,
    pub theta_dim: usize,
    pub has_mask: bool,
    pub has_group: bool,
    pub default_loops: usize,
    pub mesa: Option<ScoreNewtonMesaFiber>,
    pub encoder: HeavyTailMeasureOpEncoder,
    pub direct_head: Option<DirectMesaHead>,
    pub fallback_head: Option<FallbackPrecondHead>,
    pub flow: BoundedTailBijectiveFlow,
    pub theta_mean: Vec<f64>,
    pub theta_std: Vec<f64>,
    pub base_tau: f64,
    pub ood_mu: Vec<f64>,
    pub ood_sd: Vec<f64>,
    #[serde(default)]
    pub weight_checksum: String,
}

/// Precomputed conditioned fiber state `(mu_fiber, chol_fiber, ctx_vec)` for fast repeated `sample`/`log_prob`.
#[derive(Clone, Debug)]
pub struct ConditionedPfnV2<'a> {
    model: &'a FrozenPfnV2,
    pub mu_fiber: Vec<f64>,
    pub chol_fiber: Vec<f64>,
    pub log_det_l: f64,
    pub ctx_vec: Vec<f64>,
    pub loop_residuals: Vec<f64>,
    pub ood_score: f64,
}

impl FrozenPfnV2 {
    /// Verify that deserialized coupling rotations are within `f32` export tolerance
    /// (`||Q^T Q - I||_F <= 1e-4`), re-orthogonalize them to `< 1e-14` via sign-preserving
    /// Householder QR, and validate the complete model graph (`1e-12` strict orthogonality).
    pub fn canonicalize_and_validate(&mut self) -> Result<()> {
        let d = self.theta_dim;
        if d == 0 || self.x_dim == 0 || self.y_dim == 0 || self.flow.layers.is_empty() {
            return Err(invalid(
                "FrozenPfnV2 requires positive dimensions and >= 1 flow layer",
            ));
        }
        let d_sq = d
            .checked_mul(d)
            .ok_or_else(|| invalid("FrozenPfnV2 theta_dim^2 overflow"))?;
        for layer in &mut self.flow.layers {
            if layer.q_orth.len() != d_sq || !layer.q_orth.iter().all(|v| v.is_finite()) {
                return Err(invalid("coupling layer Q shape or finiteness mismatch"));
            }
            let mut frob_sq = 0.0_f64;
            for i in 0..d {
                for j in 0..=i {
                    let mut dot_ij = 0.0_f64;
                    for k in 0..d {
                        dot_ij += layer.q_orth[k * d + i] * layer.q_orth[k * d + j];
                    }
                    if !dot_ij.is_finite() {
                        return Err(invalid("non-finite inner product in coupling layer Q"));
                    }
                    let diff = dot_ij - if i == j { 1.0 } else { 0.0 };
                    frob_sq += if i == j {
                        diff * diff
                    } else {
                        2.0 * diff * diff
                    };
                }
            }
            if !frob_sq.is_finite() || frob_sq.sqrt() > 1e-4 {
                return Err(invalid(
                    "exported coupling Q exceeds 1e-4 Frobenius orthogonality tolerance",
                ));
            }
            orthogonalize_square_preserving_sign(&mut layer.q_orth, d)?;
        }
        self.validate()
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema != FROZEN_SCHEMA_V2 {
            return Err(invalid(format!(
                "unsupported FrozenPfnV2 schema '{}', expected '{FROZEN_SCHEMA_V2}'",
                self.schema
            )));
        }
        if self.theta_dim == 0 || self.x_dim == 0 || self.y_dim == 0 {
            return Err(invalid("FrozenPfnV2 dimensions must be positive"));
        }
        if !(self.base_tau > 0.0 && self.base_tau.is_finite()) {
            return Err(invalid("base_tau must be positive and finite"));
        }
        if let Some(m) = &self.mesa {
            if self.y_dim != 1 {
                return Err(invalid("mesa fiber requires scalar response y_dim == 1"));
            }
            m.validate()?;
            if m.p_dim != self.x_dim {
                return Err(invalid("mesa.p_dim must match FrozenPfnV2.x_dim"));
            }
        }
        self.encoder.validate()?;
        self.flow.validate()?;
        let expected_obs = self
            .x_dim
            .checked_add(self.y_dim)
            .and_then(|v| v.checked_add(usize::from(self.mesa.is_some())))
            .and_then(|v| v.checked_add(if self.has_mask { self.x_dim } else { 0 }))
            .and_then(|v| v.checked_add(usize::from(self.has_group)))
            .ok_or_else(|| invalid("FrozenPfnV2 expected_obs overflow"))?;
        if self.encoder.obs_dim != expected_obs {
            return Err(invalid(
                "encoder.obs_dim does not match context feature layout",
            ));
        }
        if self.encoder.d_ctx != self.flow.d_ctx || self.flow.theta_dim != self.theta_dim {
            return Err(invalid("encoder/flow dimension mismatch in FrozenPfnV2"));
        }
        if self.direct_head.is_none() && self.fallback_head.is_none() {
            return Err(invalid(
                "FrozenPfnV2 requires either direct_head or fallback_head",
            ));
        }
        if let Some(dh) = &self.direct_head {
            if self.mesa.is_none() || self.x_dim != self.theta_dim {
                return Err(invalid(
                    "direct_head requires mesa fiber with x_dim == theta_dim",
                ));
            }
            dh.fuse_0.validate()?;
            dh.fuse_1.validate()?;
            dh.fuse_ln.validate()?;
            dh.res_mu_0.validate()?;
            dh.res_mu_1.validate()?;
            let dh_in = self
                .encoder
                .d_ctx
                .checked_add(self.theta_dim)
                .ok_or_else(|| invalid("direct_head fuse_0 input dim overflow"))?;
            if dh.fuse_0.in_dim != dh_in
                || dh.fuse_0.out_dim != dh.fuse_1.in_dim
                || dh.fuse_1.out_dim != self.flow.d_ctx
                || dh.fuse_ln.weight.len() != self.flow.d_ctx
                || dh.res_mu_0.in_dim != self.flow.d_ctx
                || dh.res_mu_0.out_dim != dh.res_mu_1.in_dim
                || dh.res_mu_1.out_dim != self.theta_dim
            {
                return Err(invalid("direct_head layer dimensions mismatch"));
            }
        }
        if let Some(fh) = &self.fallback_head {
            fh.fuse_0.validate()?;
            fh.fuse_1.validate()?;
            fh.fuse_ln.validate()?;
            fh.precond_0.validate()?;
            fh.precond_1.validate()?;
            let mesa_stats = if self.mesa.is_some() {
                self.x_dim
                    .checked_mul(2)
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| invalid("fallback_head mesa_stats overflow"))?
            } else {
                0
            };
            let n_tril = self
                .theta_dim
                .checked_add(1)
                .and_then(|v| self.theta_dim.checked_mul(v))
                .map(|v| v / 2)
                .ok_or_else(|| invalid("fallback_head n_tril overflow"))?;
            let fh_in = self
                .encoder
                .d_ctx
                .checked_add(mesa_stats)
                .ok_or_else(|| invalid("fallback_head fuse_0 input dim overflow"))?;
            let precond_out = self
                .theta_dim
                .checked_add(n_tril)
                .ok_or_else(|| invalid("fallback_head precond_1 output dim overflow"))?;
            if fh.fuse_0.in_dim != fh_in
                || fh.fuse_0.out_dim != fh.fuse_1.in_dim
                || fh.fuse_1.out_dim != self.flow.d_ctx
                || fh.fuse_ln.weight.len() != self.flow.d_ctx
                || fh.precond_0.in_dim != self.flow.d_ctx
                || fh.precond_0.out_dim != fh.precond_1.in_dim
                || fh.precond_1.out_dim != precond_out
            {
                return Err(invalid("fallback_head layer dimensions mismatch"));
            }
        }
        if self.theta_mean.len() != self.theta_dim
            || self.theta_std.len() != self.theta_dim
            || !self.theta_mean.iter().all(|v| v.is_finite())
            || !self.theta_std.iter().all(|&v| v > 0.0 && v.is_finite())
        {
            return Err(invalid(
                "theta_mean/theta_std must be finite with positive scales",
            ));
        }
        if self.ood_mu.len() != 5
            || self.ood_sd.len() != 5
            || !self.ood_mu.iter().all(|v| v.is_finite())
            || !self.ood_sd.iter().all(|&v| v > 0.0 && v.is_finite())
        {
            return Err(invalid(
                "ood_mu/ood_sd must have length 5 with finite positive scales",
            ));
        }
        Ok(())
    }

    /// Condition on visible context (zero oracle leakage) with configurable test-time loop budget `K`.
    pub fn condition<'a>(
        &'a self,
        ctx: &VisiblePosteriorContext<'_>,
        loop_budget: Option<usize>,
    ) -> Result<ConditionedPfnV2<'a>> {
        if ctx.x_dim != self.x_dim || ctx.y_dim != self.y_dim || ctx.theta_dim != self.theta_dim {
            return Err(invalid("context dimensions do not match FrozenPfnV2"));
        }
        let n = ctx.n_context;
        if n == 0 {
            return Err(invalid("empty context for FrozenPfnV2::condition"));
        }
        let expected_x = n
            .checked_mul(self.x_dim)
            .ok_or_else(|| invalid("context_x length overflow"))?;
        let expected_y = n
            .checked_mul(self.y_dim)
            .ok_or_else(|| invalid("context_y length overflow"))?;
        if ctx.context_x.len() != expected_x || ctx.context_y.len() != expected_y {
            return Err(invalid("context_x or context_y slice length mismatch"));
        }
        if let Some(cm) = ctx.context_mask
            && cm.len() != expected_x
        {
            return Err(invalid("context_mask slice length mismatch"));
        }
        if let Some(gs) = ctx.group_ids
            && gs.len() != n
        {
            return Err(invalid("group_ids slice length mismatch"));
        }
        let loops = loop_budget.unwrap_or(self.default_loops).max(1);

        let mesa_state = if let Some(mesa) = &self.mesa {
            let obs_frac = ctx.context_mask.map(|cm| {
                (0..n)
                    .map(|i| {
                        cm[i * self.x_dim..(i + 1) * self.x_dim].iter().sum::<f64>()
                            / (self.x_dim as f64)
                    })
                    .collect::<Vec<f64>>()
            });
            Some(mesa.solve(
                ctx.context_x,
                ctx.context_y,
                None,
                obs_frac.as_deref(),
                loops,
            )?)
        } else {
            None
        };

        let group_norm: Option<Vec<f64>> = if self.has_group {
            ctx.group_ids.map(|gs| {
                let nf = n.max(1) as f64;
                let mean = gs.iter().map(|&v| v as f64).sum::<f64>() / nf;
                let sd = (gs
                    .iter()
                    .map(|&v| {
                        let d = (v as f64) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / nf)
                    .sqrt()
                    .max(1.0);
                gs.iter().map(|&v| ((v as f64) - mean) / sd).collect()
            })
        } else {
            None
        };

        // Assemble encoder rows: [X, y, resid?, mask?, group?]
        let row_dim = self.encoder.obs_dim;
        let mut rows = Vec::with_capacity(n * row_dim);
        for i in 0..n {
            rows.extend_from_slice(&ctx.context_x[i * self.x_dim..(i + 1) * self.x_dim]);
            rows.extend_from_slice(&ctx.context_y[i * self.y_dim..(i + 1) * self.y_dim]);
            if let Some(ms) = &mesa_state {
                rows.push(ms.resid[i]);
            }
            if self.has_mask {
                if let Some(cm) = ctx.context_mask {
                    rows.extend_from_slice(&cm[i * self.x_dim..(i + 1) * self.x_dim]);
                } else {
                    rows.extend(std::iter::repeat_n(1.0, self.x_dim));
                }
            }
            if self.has_group {
                let g = group_norm.as_ref().map_or(0.0, |gn| gn[i]);
                rows.push(g);
            }
        }
        let c_enc = self.encoder.encode(&rows, n, None)?;

        let (mu_fiber, mut chol_fiber, ctx_vec) =
            if let (Some(dh), Some(ms)) = (&self.direct_head, &mesa_state) {
                let mut fuse_in = Vec::with_capacity(c_enc.len() + self.theta_dim);
                fuse_in.extend_from_slice(&c_enc);
                fuse_in.extend_from_slice(&ms.w);
                let mut f0 = dh.fuse_0.forward_vec(&fuse_in);
                for v in &mut f0 {
                    *v = silu(*v);
                }
                let mut c = dh.fuse_1.forward_vec(&f0);
                dh.fuse_ln.forward_in_place(&mut c);

                let mut r0 = dh.res_mu_0.forward_vec(&c);
                for v in &mut r0 {
                    *v = silu(*v);
                }
                let r1 = dh.res_mu_1.forward_vec(&r0);
                let d_mu: Vec<f64> = r1.iter().map(|&v| 2.0 * (v / 2.0).tanh()).collect();
                let d = self.theta_dim;
                let mut mu = ms.w.clone();
                for i in 0..d {
                    let mut shift = 0.0;
                    for j in 0..=i {
                        shift += ms.chol_cov[i * d + j] * d_mu[j];
                    }
                    mu[i] += shift;
                }
                (mu, ms.chol_cov.clone(), c)
            } else if let Some(fh) = &self.fallback_head {
                let mut fuse_in = c_enc;
                if let Some(ms) = &mesa_state {
                    let p = self.x_dim;
                    let mut log_diag = Vec::with_capacity(p);
                    let mut log_det = 0.0;
                    for i in 0..p {
                        let ld = ms.chol_cov[i * p + i].max(1e-6).ln();
                        log_diag.push(ld);
                        log_det += ld;
                    }
                    fuse_in.extend_from_slice(&ms.w);
                    fuse_in.extend_from_slice(&log_diag);
                    fuse_in.push(log_det);
                }
                let mut f0 = fh.fuse_0.forward_vec(&fuse_in);
                for v in &mut f0 {
                    *v = silu(*v);
                }
                let mut c = fh.fuse_1.forward_vec(&f0);
                fh.fuse_ln.forward_in_place(&mut c);

                let mut p0 = fh.precond_0.forward_vec(&c);
                for v in &mut p0 {
                    *v = silu(*v);
                }
                let raw = fh.precond_1.forward_vec(&p0);
                let d = self.theta_dim;
                let mut mu = vec![0.0; d];
                for i in 0..d {
                    mu[i] = raw[i] * self.theta_std[i] + self.theta_mean[i];
                }
                // Match PyTorch `torch.tril_indices(d, d)` row-major ordering: i=0..d, j=0..=i
                let mut l_fib = vec![0.0; d * d];
                let mut idx = d;
                for i in 0..d {
                    for j in 0..=i {
                        let v = raw[idx];
                        idx += 1;
                        let val = if i == j {
                            softplus(v + 0.5413) + 1e-3
                        } else {
                            v * 0.25
                        };
                        l_fib[i * d + j] = val * self.theta_std[i];
                    }
                }
                (mu, l_fib, c)
            } else {
                return Err(invalid("inconsistent FrozenPfnV2 head configuration"));
            };

        // Enforce ONE consistent positive diagonal floor across chol_fiber (used identically by sampling, solve, and log_det)
        let d = self.theta_dim;
        let mut log_det_l = 0.0;
        for i in 0..d {
            let diag_clamped = chol_fiber[i * d + i].max(1e-7);
            chol_fiber[i * d + i] = diag_clamped;
            log_det_l += diag_clamped.ln();
        }

        // Zero-oracle OOD feature vector matching Python `_ood_feature_vec`
        let loop_residuals = mesa_state
            .as_ref()
            .map_or_else(Vec::new, |ms| ms.loop_deltas.clone());
        let ood_vec = Self::ood_feature_vec(
            ctx.context_y,
            mesa_state.as_ref().map(|ms| ms.resid.as_slice()),
            mesa_state.as_ref().map(|ms| ms.w.as_slice()),
            &loop_residuals,
        );
        let mut ood_sq = 0.0;
        for k in 0..5 {
            let z = (ood_vec[k] - self.ood_mu[k]) / self.ood_sd[k].max(1e-2);
            ood_sq += z * z;
        }
        let ood_score = ood_sq / 5.0;

        Ok(ConditionedPfnV2 {
            model: self,
            mu_fiber,
            chol_fiber,
            log_det_l,
            ctx_vec,
            loop_residuals,
            ood_score,
        })
    }

    fn ood_feature_vec(
        y: &[f64],
        resid: Option<&[f64]>,
        w_mesa: Option<&[f64]>,
        loop_deltas: &[f64],
    ) -> [f64; 5] {
        let arr = resid.unwrap_or(y);
        let n = arr.len().max(1) as f64;
        let mean = arr.iter().sum::<f64>() / n;
        let sd = (arr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt();
        let mut abs_s: Vec<f64> = arr.iter().map(|v| v.abs()).collect();
        abs_s.sort_by(f64::total_cmp);
        let med = quantile_sorted(&abs_s, 0.50).max(1e-4);
        let q95 = quantile_sorted(&abs_s, 0.95);
        let rmax = abs_s.last().copied().unwrap_or(0.0);
        let w_norm = w_mesa.map_or_else(
            || {
                let ny = y.len().max(1) as f64;
                let my = y.iter().sum::<f64>() / ny;
                (y.iter().map(|&v| (v - my) * (v - my)).sum::<f64>() / ny).sqrt()
            },
            |w| w.iter().map(|&v| v * v).sum::<f64>().sqrt(),
        );
        let ld_last = loop_deltas.last().copied().unwrap_or(0.0);
        [sd, q95 / med, rmax / med, w_norm, ld_last]
    }
    /// Evaluate exact log-density from detached conditioned state (convenient for owned LRU session caches).
    pub fn log_prob_detached(
        &self,
        theta: &[f64],
        mu_fiber: &[f64],
        chol_fiber: &[f64],
        log_det_l: f64,
        ctx_vec: &[f64],
    ) -> Result<f64> {
        let d = self.theta_dim;
        if theta.len() != d {
            return Err(SbiError::DimensionMismatch {
                expected: d,
                actual: theta.len(),
            });
        }
        if !theta.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite query point theta"));
        }
        let diff: Vec<f64> = (0..d).map(|i| theta[i] - mu_fiber[i]).collect();
        if !diff.iter().all(|v| v.is_finite()) {
            return Ok(f64::NEG_INFINITY);
        }
        let z = solve_lower_vec(chol_fiber, d, &diff);
        if !z.iter().all(|v| v.is_finite()) {
            return Ok(f64::NEG_INFINITY);
        }
        let (u, log_det_flow) = self.flow.forward_to_base(&z, ctx_vec)?;
        if !u.iter().all(|v| v.is_finite()) || !log_det_flow.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        let tau = self.base_tau;
        let z2: f64 = u
            .iter()
            .map(|&v| {
                let z_i = v / tau;
                z_i * z_i
            })
            .sum();
        if !z2.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        let log_base = -0.5 * ((d as f64) * (2.0 * PI).ln() + z2) - (d as f64) * tau.ln();
        Ok(log_base + log_det_flow - log_det_l)
    }
}

impl ConditionedPfnV2<'_> {
    /// Exact normalized posterior log-density `log q(theta | D)` (`integral == 1.000`).
    pub fn log_prob(&self, theta: &[f64]) -> Result<f64> {
        self.model.log_prob_detached(
            theta,
            &self.mu_fiber,
            &self.chol_fiber,
            self.log_det_l,
            &self.ctx_vec,
        )
    }

    /// Draw `n_draws` independent posterior samples using deterministic `Substream`.
    pub fn sample(&self, n_draws: usize, rng: &mut Substream) -> Result<PosteriorEstimateV2> {
        let d = self.model.theta_dim;
        let tau = self.model.base_tau;
        let mut draws = Vec::with_capacity(n_draws * d);
        let mut u = vec![0.0; d];
        for _ in 0..n_draws {
            for uj in &mut u {
                *uj = rng.normal_f64() * tau;
            }
            let z = self.model.flow.inverse_from_base(&u, &self.ctx_vec)?;
            for i in 0..d {
                let mut val = self.mu_fiber[i];
                for j in 0..=i {
                    val += self.chol_fiber[i * d + j] * z[j];
                }
                draws.push(val);
            }
        }
        Ok(PosteriorEstimateV2 {
            draws,
            n_draws,
            theta_dim: d,
            capability: PosteriorCapability::NormalizedPosterior,
            ood_score: Some(self.ood_score),
            loop_residuals: self.loop_residuals.clone(),
        })
    }
}

#[cfg(test)]
mod hardening_tests {
    use super::*;
    use crate::pfn_v2::VisiblePredictiveRequest;
    use crate::pfn_v2::born_ftt::detect_bimodal_regime_ftt;
    use crate::pfn_v2::linalg::{LayerNormWeights, LinearWeights};
    use crate::pfn_v2::lofi_schur::{RawPfnConfig, RawPredictivePfn};

    #[test]
    fn pfn_v2_hardening_rejects_nan_overflow_and_invalid_layouts() {
        // 1) RawPredictivePfn::fit_law handles NaN in x_ctx without crashing detect_bimodal_regime_ftt
        let n = 32_usize;
        let p = 2_usize;
        let m = 4_usize;
        let mut x_ctx = vec![0.0_f64; n * p];
        let mut y_ctx = vec![0.0_f64; n];
        for i in 0..n {
            x_ctx[i * p] = (i as f64) * 0.1 - 1.5;
            x_ctx[i * p + 1] = ((i as f64) * 0.3).sin();
            y_ctx[i] = 1.2 * x_ctx[i * p] - 0.4 * x_ctx[i * p + 1];
        }
        x_ctx[3] = f64::NAN;
        let x_query = vec![0.2, -0.1, 0.5, 0.3, -0.4, 0.2, 0.1, 0.0];
        let pfn = RawPredictivePfn::new(RawPfnConfig::default());
        let req = VisiblePredictiveRequest {
            x_ctx: &x_ctx,
            y_ctx: &y_ctx,
            x_query: &x_query,
            x_ctx_mask: None,
            x_query_mask: None,
            n_context: n,
            m_queries: m,
            p_dim: p,
            binary: false,
        };
        let law = pfn
            .fit_law(&req, 42)
            .expect("NaN x_ctx must fall through bimodal FTT cleanly");
        assert!(!matches!(
            law,
            crate::pfn_v2::PredictiveLawV2::BornRuleFtt { .. }
        ));

        // 2) detect_bimodal_regime_ftt handles 1e200 inputs without (1e200)^2 -> +inf overflow
        let huge_x: Vec<f64> = (0..(n * p))
            .map(|i| (((i as f64) * 0.17).sin() + 1.5) * 1.0e200)
            .collect();
        let huge_y: Vec<f64> = (0..n)
            .map(|i| (((i as f64) * 0.23).cos() - 0.5) * 1.0e200)
            .collect();
        let huge_q: Vec<f64> = (0..(m * p)).map(|i| (i as f64 + 1.0) * 1.0e200).collect();
        let ftt_res = detect_bimodal_regime_ftt(&huge_x, &huge_y, &huge_q, n, p, m, 2)
            .expect("1e200 inputs must not overflow or error in detect_bimodal_regime_ftt");
        if let Some((ftt, sep)) = ftt_res {
            assert!(sep.is_finite());
            let _ = ftt;
        }

        // 3) LayerNormWeights rejects NaN/Inf weights and bias
        let bad_ln = LayerNormWeights {
            weight: vec![1.0, f64::NAN],
            bias: vec![0.0, 0.0],
            eps: 1e-5,
        };
        assert!(bad_ln.validate().is_err());
        let bad_ln_b = LayerNormWeights {
            weight: vec![1.0, 1.0],
            bias: vec![0.0, f64::INFINITY],
            eps: 1e-5,
        };
        assert!(bad_ln_b.validate().is_err());

        // 4) LinearWeights and CouplingLayer fail closed on usize multiplication overflow
        let overflow_lin = LinearWeights {
            in_dim: usize::MAX,
            out_dim: 2,
            weight: vec![0.0],
            bias: vec![0.0, 0.0],
        };
        assert!(overflow_lin.validate().is_err());

        let overflow_layer = CouplingLayer {
            mask: Vec::new(),
            q_orth: Vec::new(),
            fc0: overflow_lin.clone(),
            fc1: overflow_lin.clone(),
            fc2: overflow_lin,
        };
        assert!(overflow_layer.validate(usize::MAX, 2).is_err());

        // 5) BornRuleFtt::from_mixture_components handles opposite-sign extreme means cleanly
        let ext_res = crate::pfn_v2::BornRuleFtt::from_mixture_components(
            &[0.5, 0.5],
            &[-1.0e200, 1.0e200],
            &[1.0e199, 1.0e199],
            1,
            2,
            1e-4,
        );
        assert!(
            ext_res.is_ok(),
            "opposite-sign 1e200 means must not overflow: {ext_res:?}"
        );

        // 6) detect_bimodal_regime_ftt rejects mismatched slice lengths without OOB panic
        assert!(detect_bimodal_regime_ftt(&[0.0; 10], &[0.0; 32], &[0.0; 4], 32, 2, 2, 2).is_err());
    }
}
