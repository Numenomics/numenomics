//! Exact $O(D)$ cancellation-free `Spin+(D, 1)` Conformal Möbius Bijection Layer
//! (`ArtifactCapability::NormalizedPosterior`).
//!
//! Lifts $u \in \mathbb{R}^D$ onto the Poincaré unit ball $\mathbb{B}^D$ via the radial
//! diffeomorphism $x = u / \sqrt{1 + \|u\|^2}$, applies the conditioned Poincaré-ball
//! Möbius translation $y = a(c) \oplus x$ with $\|a(c)\| < r_{\max} < 1$, and maps back
//! to $\mathbb{R}^D$ via $v = y / \sqrt{1 - \|y\|^2}$.
//!
//! Using the exact identity $1 - \|y\|^2 = (1 - \|a\|^2)(1 - \|x\|^2) / \Delta$ where
//! $\Delta = 1 + 2\langle a, x \rangle + \|a\|^2 \|x\|^2$, both the forward map and its
//! exact log-Jacobian determinant simplify into a **cancellation-free** $O(D)$ formula:
//!
//! ```text
//! v = (sqrt(1 + ||u||^2) / sqrt((1 - ||a||^2) * Delta)) * ((1 + 2<a,x> + ||x||^2) a + (1 - ||a||^2) x)
//! log|det dv/du| = 0.5 * (D - 2) * (log(1 - ||a||^2) - log(Delta))
//! ```
//!
//! Properties:
//! - Strictly $C^\infty$ diffeomorphism on all of $\mathbb{R}^D$ (zero poles, zero
//!   `1 - ||y||^2` catastrophic cancellation even at large $\|u\|$).
//! - Exact inverse obtained simply by negating $a \mapsto -a$.
//! - Exact volume preservation ($\log|\det J| = 0$) in $D = 2$.
//! - Couples all $D$ coordinates globally in $O(D)$ time using pure elementwise dot products
//!   (avoiding `burn#6140` TF32 `matmul` precision drift on `sm_120`).

use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// HardSiLU activation (`x * clamp((x + 3) / 6, 0, 1)`), portable across all Burn backends.
#[inline]
pub(crate) fn hard_silu<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let gate = ((x.clone() + 3.0) / 6.0).clamp(0.0, 1.0);
    x * gate
}

/// Configuration for [`ConformalMobiusLayer`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConformalMobiusConfig {
    /// Target parameter dimension `d_theta >= 2`.
    pub dim: usize,
    /// Conditioning vector dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Hidden width of the two-layer conditioning MLP predicting `a(ctx)`.
    pub hidden_dim: usize,
    /// Strict open-ball radius cap `0 < max_ball_norm < 1` (default `0.85`).
    pub max_ball_norm: f32,
}

impl Default for ConformalMobiusConfig {
    fn default() -> Self {
        Self {
            dim: 32,
            cond_dim: 64,
            hidden_dim: 96,
            max_ball_norm: 0.85,
        }
    }
}

/// Exact cancellation-free `f64` reference implementation of the `Spin+(D, 1)` conformal
/// Möbius bijection (`a` must satisfy `||a|| < 1`).
pub fn conformal_mobius_forward_f64(u: &[f64], a: &[f64]) -> (Vec<f64>, f64) {
    assert_eq!(u.len(), a.len(), "u and a dimensions must match");
    assert!(
        u.iter().all(|v| v.is_finite()),
        "input u must contain only finite values"
    );
    assert!(
        a.iter().all(|v| v.is_finite()),
        "Mobius parameter a must contain only finite values"
    );
    let d = u.len();
    let r2: f64 = u.iter().map(|v| v * v).sum();
    let s = (1.0 + r2).sqrt();
    let inv_s = 1.0 / s;
    let x2 = r2 / (1.0 + r2);
    let a2: f64 = a.iter().map(|v| v * v).sum();
    assert!(a2 < 1.0, "Mobius parameter ||a||^2 must be strictly < 1");
    let ax: f64 = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (ui * inv_s) * ai)
        .sum();
    let denom = (1.0 + 2.0 * ax + a2 * x2).max(1e-15);
    let one_m_a2 = (1.0 - a2).max(1e-15);
    let c_a = 1.0 + 2.0 * ax + x2;
    let scale = s / (one_m_a2 * denom).sqrt();
    let v: Vec<f64> = u
        .iter()
        .zip(a.iter())
        .map(|(ui, ai)| (c_a * ai + one_m_a2 * (ui * inv_s)) * scale)
        .collect();
    let log_det = 0.5 * (d as f64 - 2.0) * (one_m_a2.ln() - denom.ln());
    (v, log_det)
}

/// Exact inverse of [`conformal_mobius_forward_f64`] (`a -> -a`).
pub fn conformal_mobius_inverse_f64(v: &[f64], a: &[f64]) -> (Vec<f64>, f64) {
    let neg_a: Vec<f64> = a.iter().map(|ai| -ai).collect();
    conformal_mobius_forward_f64(v, &neg_a)
}

/// CPU `f32` reference of [`conformal_mobius_forward_burn`] for `SbiGpuArtifactRef.lean`
/// CPU-`f32` vs Burn-`f32` parity probing.
#[must_use]
pub fn conformal_mobius_forward_f32(u: &[f32], a: &[f32]) -> (Vec<f32>, f32) {
    assert_eq!(u.len(), a.len(), "u and a dimensions must match");
    let d = u.len();
    let r2: f32 = u.iter().map(|&v| v * v).sum();
    let one_p_r2 = r2 + 1.0_f32;
    let s = one_p_r2.sqrt();
    let x: Vec<f32> = u.iter().map(|&ui| ui / s).collect();
    let x2 = r2 / one_p_r2;

    let a2: f32 = a.iter().map(|&ai| ai * ai).sum();
    let ax: f32 = a.iter().zip(x.iter()).map(|(&ai, &xi)| ai * xi).sum();
    let denom = (2.0_f32 * ax + 1.0_f32 + a2 * x2).max(1e-6_f32);
    let one_m_a2 = (1.0_f32 - a2).max(1e-6_f32);

    let c_a = 2.0_f32 * ax + 1.0_f32 + x2;
    let scale = s / (one_m_a2 * denom).sqrt();
    let v: Vec<f32> = a
        .iter()
        .zip(x.iter())
        .map(|(&ai, &xi)| (c_a * ai + one_m_a2 * xi) * scale)
        .collect();
    let ld = 0.5_f32 * (d as f32 - 2.0_f32) * (one_m_a2.ln() - denom.ln());
    (v, ld)
}

/// Batched cancellation-free `Spin+(D, 1)` Conformal Möbius bijection on Burn `[B, D]` tensors.
///
/// Uses elementwise sum-of-products `(a * x).sum_dim(1)` rather than `matmul` to preserve full
/// IEEE `f32` accuracy under CUDA `cubek-matmul` TF32 promotion (`burn#6140`).
pub fn conformal_mobius_forward_burn(u: Tensor<2>, a: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    assert_eq!(u.dims(), a.dims(), "u and a tensor shapes must match");
    let [batch, dim] = u.dims();
    let r2 = (u.clone() * u.clone()).sum_dim(1); // [B, 1]
    let one_p_r2 = r2.clone() + 1.0;
    let s = one_p_r2.clone().sqrt();
    let x = u / s.clone().expand([batch, dim]);
    let x2 = r2 / one_p_r2; // [B, 1]

    let a2 = (a.clone() * a.clone()).sum_dim(1); // [B, 1]
    let ax = (a.clone() * x.clone()).sum_dim(1); // [B, 1]
    let denom = (ax.clone() * 2.0 + 1.0 + a2.clone() * x2.clone()).clamp_min(1e-6);
    let one_m_a2 = (a2.neg() + 1.0).clamp_min(1e-6);

    let c_a = (ax * 2.0 + 1.0 + x2).expand([batch, dim]);
    let num = c_a * a + one_m_a2.clone().expand([batch, dim]) * x;
    let inv_sqrt = (one_m_a2.clone() * denom.clone()).sqrt().recip();
    let scale = (s * inv_sqrt).expand([batch, dim]);
    let v = num * scale;

    let factor = 0.5_f32 * (dim as f32 - 2.0);
    let ld = ((one_m_a2.log() - denom.log()) * factor).reshape([batch]);
    (v, ld)
}

/// Conditioned `Spin+(D, 1)` Conformal Möbius layer predicting `a(ctx) in B^D(max_ball_norm)`.
///
/// The output projection is zero-initialized so the layer begins at the exact identity map
/// (`a(ctx) = 0`, `v = u`, `log|det| = 0`).
#[derive(Module, Debug)]
pub struct ConformalMobiusLayer {
    fc1: Linear,
    fc2: Linear,
    out: Linear,
    dim: usize,
    max_ball_norm: f32,
}

impl ConformalMobiusLayer {
    /// Construct a new zero-initialized [`ConformalMobiusLayer`].
    pub fn new(cfg: &ConformalMobiusConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 2, "ConformalMobiusLayer requires dim >= 2");
        assert!(
            cfg.cond_dim >= 1,
            "ConformalMobiusLayer requires cond_dim >= 1"
        );
        assert!(
            cfg.max_ball_norm > 0.0 && cfg.max_ball_norm < 0.99,
            "max_ball_norm must be in (0, 0.99)"
        );
        let fc1 = LinearConfig::new(cfg.cond_dim, cfg.hidden_dim).init(device);
        let fc2 = LinearConfig::new(cfg.hidden_dim, cfg.hidden_dim).init(device);
        let out = LinearConfig::new(cfg.hidden_dim, cfg.dim)
            .with_initializer(Initializer::Zeros)
            .init(device);
        Self {
            fc1,
            fc2,
            out,
            dim: cfg.dim,
            max_ball_norm: cfg.max_ball_norm,
        }
    }

    /// Strict artifact capability (`NormalizedPosterior`).
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Predict the Poincaré-ball parameter `a(ctx)` strictly satisfying `||a|| < max_ball_norm`.
    pub fn ball_vector(&self, ctx: Tensor<2>) -> Tensor<2> {
        let [batch, _] = ctx.dims();
        let h = hard_silu(self.fc1.forward(ctx));
        let h = hard_silu(self.fc2.forward(h));
        let raw = self.out.forward(h);
        let n2 = (raw.clone() * raw.clone()).sum_dim(1);
        let inv_scale = (n2 + 1.0).sqrt().recip() * self.max_ball_norm;
        raw * inv_scale.expand([batch, self.dim])
    }

    /// Forward bijection `u -> (v, log|det dv/du|)`.
    pub fn forward(&self, u: Tensor<2>, ctx: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let a = self.ball_vector(ctx);
        conformal_mobius_forward_burn(u, a)
    }

    /// Exact analytical inverse `v -> (u, log|det du/dv|)`.
    pub fn inverse(&self, v: Tensor<2>, ctx: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let a = self.ball_vector(ctx);
        conformal_mobius_forward_burn(v, a.neg())
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};

    use super::*;

    fn dense_log_abs_det_f64(mut mat: Vec<Vec<f64>>) -> f64 {
        let n = mat.len();
        let mut log_abs = 0.0_f64;
        for col in 0..n {
            let mut piv = col;
            let mut best = mat[col][col].abs();
            for (r, row) in mat.iter().enumerate().skip(col + 1) {
                if row[col].abs() > best {
                    best = row[col].abs();
                    piv = r;
                }
            }
            assert!(best > 1e-14, "singular Jacobian in test");
            if piv != col {
                mat.swap(col, piv);
            }
            let diag = mat[col][col];
            log_abs += diag.abs().ln();
            for r in (col + 1)..n {
                let factor = mat[r][col] / diag;
                for c in col..n {
                    mat[r][c] -= factor * mat[col][c];
                }
            }
        }
        log_abs
    }

    #[test]
    fn conformal_mobius_f64_matches_dense_fd_jacobian_and_inverts_exactly() {
        for dim in [2usize, 4, 10, 32] {
            let u: Vec<f64> = (0..dim)
                .map(|i| ((i as f64 + 1.0) * 0.73).sin() * 2.5)
                .collect();
            let raw_a: Vec<f64> = (0..dim).map(|i| ((i as f64 + 2.0) * 1.17).cos()).collect();
            let norm_a: f64 = raw_a.iter().map(|v| v * v).sum::<f64>().sqrt();
            let a: Vec<f64> = raw_a.iter().map(|v| v / norm_a * 0.72).collect();

            let (v, ld) = conformal_mobius_forward_f64(&u, &a);
            let (u_rec, ld_inv) = conformal_mobius_inverse_f64(&v, &a);
            let max_inv_err = u
                .iter()
                .zip(u_rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_inv_err < 1e-12, "dim={dim} inv_err={max_inv_err}");
            assert!(
                (ld + ld_inv).abs() < 1e-12,
                "dim={dim} ld_sum={}",
                ld + ld_inv
            );
            if dim == 2 {
                assert!(
                    ld.abs() < 1e-15,
                    "D=2 conformal map must be volume-preserving"
                );
            }

            let eps = 1e-6_f64;
            let mut jac = vec![vec![0.0_f64; dim]; dim];
            for j in 0..dim {
                let mut up = u.clone();
                let mut um = u.clone();
                up[j] += eps;
                um[j] -= eps;
                let (vp, _) = conformal_mobius_forward_f64(&up, &a);
                let (vm, _) = conformal_mobius_forward_f64(&um, &a);
                for i in 0..dim {
                    jac[i][j] = (vp[i] - vm[i]) / (2.0 * eps);
                }
            }
            let ld_fd = dense_log_abs_det_f64(jac);
            assert!(
                (ld - ld_fd).abs() < 1e-6,
                "dim={dim} ld={ld} vs fd={ld_fd} diff={}",
                (ld - ld_fd).abs()
            );
        }
    }

    #[test]
    fn conformal_mobius_burn_roundtrip_f64_parity_and_autodiff() {
        assert_eq!(
            ConformalMobiusLayer::capability(),
            ArtifactCapability::NormalizedPosterior
        );
        let dev = Device::default().autodiff();
        let batch = 4usize;
        let dim = 16usize;

        let u_vec: Vec<f32> = (0..(batch * dim))
            .map(|i| ((i as f32 + 1.0) * 0.41).sin() * 3.0)
            .collect();
        let mut a_vec = vec![0.0_f32; batch * dim];
        for b in 0..batch {
            let mut n2 = 0.0_f32;
            for d in 0..dim {
                let val = (((b * dim + d) as f32) * 0.67).cos();
                a_vec[b * dim + d] = val;
                n2 += val * val;
            }
            let scale = 0.70 / n2.sqrt();
            for d in 0..dim {
                a_vec[b * dim + d] *= scale;
            }
        }

        let u_t = Tensor::<1>::from_floats(u_vec.as_slice(), &dev).reshape([batch, dim]);
        let a_t = Tensor::<1>::from_floats(a_vec.as_slice(), &dev).reshape([batch, dim]);
        let (v_t, ld_t) = conformal_mobius_forward_burn(u_t.clone(), a_t.clone());
        let (u_rec_t, ld_inv_t) = conformal_mobius_forward_burn(v_t.clone(), a_t.neg());

        let v_vals: Vec<f32> = v_t.into_data().try_to_vec().unwrap();
        let ld_vals: Vec<f32> = ld_t.into_data().try_to_vec().unwrap();
        let u_rec_vals: Vec<f32> = u_rec_t.into_data().try_to_vec().unwrap();
        let ld_inv_vals: Vec<f32> = ld_inv_t.into_data().try_to_vec().unwrap();

        for b in 0..batch {
            let u64: Vec<f64> = u_vec[b * dim..(b + 1) * dim]
                .iter()
                .map(|&x| x as f64)
                .collect();
            let a64: Vec<f64> = a_vec[b * dim..(b + 1) * dim]
                .iter()
                .map(|&x| x as f64)
                .collect();
            let (v64, ld64) = conformal_mobius_forward_f64(&u64, &a64);
            for d in 0..dim {
                assert!((v_vals[b * dim + d] as f64 - v64[d]).abs() < 1e-4);
                assert!((u_rec_vals[b * dim + d] - u_vec[b * dim + d]).abs() < 1e-4);
            }
            assert!((ld_vals[b] as f64 - ld64).abs() < 1e-4);
            assert!((ld_vals[b] + ld_inv_vals[b]).abs() < 1e-4);
        }

        // Zero-init identity check + autodiff training step
        let cfg = ConformalMobiusConfig {
            dim,
            cond_dim: 8,
            hidden_dim: 32,
            max_ball_norm: 0.85,
        };
        let mut layer = ConformalMobiusLayer::new(&cfg, &dev);
        let mut optim = AdamWConfig::new().init();
        let ctx_ad = Tensor::<2>::ones([batch, 8], &dev);
        let (v_ad, ld_ad) = layer.forward(u_t.clone(), ctx_ad.clone());
        let diff: f32 = (v_ad.clone() - u_t.clone())
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(
            diff < 1e-5,
            "zero-init layer must be exact identity, diff={diff}"
        );
        let loss = (v_ad.clone() * v_ad).mean() - ld_ad.mean();
        let grads = GradientsParams::from_grads(loss.backward(), &layer);
        layer = optim.step(1e-3, layer, grads);
        let (v_after, ld_after) = layer.forward(u_t.clone(), ctx_ad.clone());
        let (u_after, ld_after_inv) = layer.inverse(v_after, ctx_ad);
        let roundtrip: f32 = (u_after - u_t)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        let ld_err: f32 = (ld_after + ld_after_inv)
            .abs()
            .max()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap()[0];
        assert!(roundtrip < 1e-4 && ld_err < 1e-4);
    }
}
