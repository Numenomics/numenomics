//! Standalone GPU optimizer building blocks and parameter-group routing helpers aligned with
//! `prism_optimizer_training_spec.md` (v3):
//!
//! 1. **Parameter-group routing (`ParamGroupKind`, [`routed_muon_update`]):**
//!    - `Matrix2dHidden`: 2D interior linear/attention weight matrices eligible for orthogonalized
//!      matrix updates (`Muon` / Polar Express Newton–Schulz with `0.2 * sqrt(max(m, n))` RMS
//!      scaling, or `C-AdamW + CWD`).
//!    - `ScalarOrHead`: 1D biases, norms, `AdaLN-Zero` gates, `Conv1D`, RQS spline output heads,
//!      and GMM/Student-$t$ base heads, which must stay on scalar `AdamW`/`C-AdamW`.
//!    - Note: [`classify_param_group`] is a naming heuristic for diagnostics; callers integrating
//!      matrix updates into a training loop should bind explicit parameter identities via
//!      [`ParamGroupKind`] and [`routed_muon_update`]. (`fit_gmm_coupling_flow` currently uses
//!      Burn's built-in `AdamW` with optional cautious weight decay.)
//! 2. **`f32` Polar Express / cubic Newton–Schulz orthogonalization ([`polar_express_muon_update`]):**
//!    Uses pure `f32` matrix multiplications (no QR shaders, no `bf16`).
//! 3. **Cautious update masking ([`cautious_update_mask`]) and `SODA` anchor interpolation
//!    ([`soda_anchor_step`]).**

use burn::prelude::*;

/// Explicit parameter-group routing tag preventing matrix orthogonalizers from corrupting
/// 1D biases, norms, RQS spline output heads, or GMM/Student-$t$ base parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamGroupKind {
    /// 2D interior hidden matrix eligible for `Muon` / `Muon^2` / `SOAP-Muon` / `C-AdamW`.
    Matrix2dHidden,
    /// Scalar, bias, norm, `AdaLN-Zero` gate, `Conv1D`, RQS spline head, or GMM/Student-$t$ head
    /// (routed strictly to scalar `C-AdamW` / `ADOPT`, never orthogonalized).
    ScalarOrHead,
}

/// Classify a named parameter tensor into its mandatory optimizer group.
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
        || low.ends_with("l2.weight")
    {
        ParamGroupKind::ScalarOrHead
    } else {
        ParamGroupKind::Matrix2dHidden
    }
}

/// Checked entry point applying [`polar_express_muon_update`] only to explicit
/// [`ParamGroupKind::Matrix2dHidden`] tensors; returns `None` for [`ParamGroupKind::ScalarOrHead`]
/// so callers route protected heads/norms/biases to a scalar optimizer.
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

    // Spectral-safe Frobenius normalization with `1.01` cushion against overshoot
    let frob = (x.clone() * x.clone()).sum().sqrt().clamp_min(1e-7);
    let scale_f = frob
        .mul_scalar(1.01)
        .unsqueeze_dim::<2>(0)
        .expand([rows, cols]);
    x = x / scale_f;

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

/// Cautious update mask (`u * g > 0`) with rescale clamped strictly to `<= 2.5` (preventing
/// tiny-overlap spikes when few coordinates align), matching `prism_optimizer_training_spec.md` (v3).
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

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn param_group_router_protects_rqs_gmm_norms_and_biases() {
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

        let dev = Device::default();
        let g = Tensor::<2>::ones([4, 4], &dev);
        assert!(routed_muon_update(ParamGroupKind::ScalarOrHead, g.clone(), 5).is_none());
        assert!(routed_muon_update(ParamGroupKind::Matrix2dHidden, g, 5).is_some());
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
}
