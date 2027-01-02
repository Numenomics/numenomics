//! **Bounded-Cancellation $O(D)$ Conformal Möbius Bijection (`Spin+(D, 1)`)**
//! (`ConformalMobiusLayer`, `ConformalMobiusFlow`).
//!
//! Aligned 1-for-1 with `NumenomicsPlan.SbiConformalMobiusRef` (`Numenomics/pudding#214`):
//! - Composes hyperboloid radial projection `phi(u) = u / sqrt(1 + ||u||^2)` onto the open unit
//!   Poincaré ball `B^D`, left Möbius boost `y = a (+) x` (`||a|| < r_max < 1`), and inverse
//!   projection `v = phi^{-1}(y) = y / sqrt(1 - ||y||^2)` without ever subtracting `1 - ||y||^2`,
//!   bounding cancellation to `O(eps / (1 - r_max)^2)` across practical radii (`||u|| <= 1e18` in `f32`):
//!   using the exact Poincaré-ball norm identity
//!   `1 - ||y||^2 = (1 - ||a||^2) / ((1 + ||u||^2) * D(a, x))`,
//!   yielding
//!   `v = ((s + ||u||^2 / s + 2(a·u)) * a + (1 - ||a||^2) * u) / sqrt((1 - ||a||^2) * D(a, x))`,
//!   where `s = sqrt(1 + ||u||^2)` and `D(a, x) = 1 + 2(a·x) + ||a||^2 ||x||^2 > (1 - ||a||)^2`.
//! - Exact $O(D)$ inverse is `f_a^{-1}(v) = f_{-a}(v)` (negate `a`, zero iterations).
//! - Exact $O(D)$ log-Jacobian determinant (radial factors cancel identically):
//!   `log |det J_{f_a}(u)| = ((D - 2) / 2) * (log(1 - ||a||^2) - log D(a, x))`,
//!   which is identically `0` in `D = 2` (`conformal_mobius_2d_volume_preserving`).
//! - Strictly `ArtifactCapability::NormalizedPosterior`, 100% Burn-portable across `ndarray`,
//!   `wgpu`, and `cuda`. Note: for maximum expressivity, interleave [`ConformalMobiusLayer`] with
//!   orthogonal/affine coupling blocks (consecutive boosts sharing identical `cond` compose to a
//!   single boost + rotation in `Spin+(D, 1)`).

use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_sbi::SbiError;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// Exact `f64` cancellation-free $O(D)$ conformal Möbius forward map `u -> (v, log_det)`.
///
/// Requires `u.len() == a.len() >= 1`, finite inputs, and strict open-ball boost `||a||^2 < 1`.
///
/// # Errors
/// Returns [`SbiError`] on dimension mismatch, non-finite inputs, or `||a||^2 >= 1`.
pub fn conformal_mobius_forward_f64(u: &[f64], a: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
    let d = u.len();
    if d == 0 {
        return Err(SbiError::InvalidConfig {
            detail: "conformal_mobius_forward_f64 requires dim >= 1".to_owned(),
        });
    }
    if a.len() != d {
        return Err(SbiError::DimensionMismatch {
            expected: d,
            actual: a.len(),
        });
    }
    if !u.iter().all(|v| v.is_finite()) || !a.iter().all(|v| v.is_finite()) {
        return Err(SbiError::NumericalFailure {
            detail: "non-finite input in conformal_mobius_forward_f64".to_owned(),
        });
    }

    let a_sq: f64 = a.iter().map(|&v| v * v).sum();
    if !a_sq.is_finite() || a_sq >= 1.0 {
        return Err(SbiError::InvalidConfig {
            detail: format!("conformal Möbius boost must satisfy ||a||^2 < 1, got {a_sq}"),
        });
    }
    let one_minus_a_sq = 1.0 - a_sq;
    let u_sq: f64 = u.iter().map(|&v| v * v).sum();
    let s = (1.0 + u_sq).sqrt();
    let a_dot_u: f64 = a.iter().zip(u.iter()).map(|(&ai, &ui)| ai * ui).sum();
    let a_dot_x = a_dot_u / s;
    let x_sq = u_sq / (1.0 + u_sq);
    let d_val = 1.0 + 2.0 * a_dot_x + a_sq * x_sq;
    if !d_val.is_finite() || d_val <= 0.0 {
        return Err(SbiError::NumericalFailure {
            detail: format!("non-positive conformal Möbius denominator: {d_val}"),
        });
    }

    let coeff_a = s + u_sq / s + 2.0 * a_dot_u;
    let inv_denom = 1.0 / (one_minus_a_sq * d_val).sqrt();
    let mut v = Vec::with_capacity(d);
    for i in 0..d {
        let vi = (coeff_a * a[i] + one_minus_a_sq * u[i]) * inv_denom;
        if !vi.is_finite() {
            return Err(SbiError::NumericalFailure {
                detail: "non-finite output in conformal_mobius_forward_f64".to_owned(),
            });
        }
        v.push(vi);
    }
    let log_det = 0.5 * ((d as f64) - 2.0) * (one_minus_a_sq.ln() - d_val.ln());
    Ok((v, log_det))
}

/// Exact $O(D)$ inverse of [`conformal_mobius_forward_f64`]: `f_a^{-1}(v) = f_{-a}(v)`.
///
/// # Errors
/// Returns [`SbiError`] on dimension mismatch, non-finite inputs, or `||a||^2 >= 1`.
pub fn conformal_mobius_inverse_f64(v: &[f64], a: &[f64]) -> Result<(Vec<f64>, f64), SbiError> {
    let neg_a: Vec<f64> = a.iter().map(|&ai| -ai).collect();
    conformal_mobius_forward_f64(v, &neg_a)
}

/// Smooth open-ball projection `a = a_raw * (r_max * tanh(r) / r)` with `r = sqrt(||a_raw||^2 + eps)`
/// so `a(0) = 0`, `da/da_raw(0) = r_max * I_D`, and strictly `||a|| < r_max < 1`.
fn project_open_ball(a_raw: Tensor<2>, r_max: f32) -> Tensor<2> {
    let norm_sq = (a_raw.clone() * a_raw.clone()).sum_dim(1); // [B, 1]
    let r = (norm_sq + 1.0e-12_f32).sqrt();
    let scale = (r.clone().tanh() / r) * r_max;
    a_raw * scale
}

/// Burn tensor cancellation-free $O(D)$ conformal Möbius map `(u: [B, D], a: [B, D]) -> (v, log_det)`.
fn conformal_mobius_burn(u: Tensor<2>, a: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
    let [_, d] = u.dims();
    let u_sq = (u.clone() * u.clone()).sum_dim(1); // [B, 1]
    let one_plus_u_sq = u_sq.clone() + 1.0_f32;
    let s = one_plus_u_sq.clone().sqrt();
    let a_sq = (a.clone() * a.clone()).sum_dim(1); // [B, 1]
    let one_minus_a_sq = (a_sq.clone().neg() + 1.0_f32).clamp_min(1.0e-6_f32);
    let a_dot_u = (a.clone() * u.clone()).sum_dim(1); // [B, 1]
    let a_dot_x = a_dot_u.clone() / s.clone();
    let x_sq = u_sq.clone() / one_plus_u_sq;
    let d_val = (a_dot_x * 2.0_f32 + a_sq * x_sq + 1.0_f32).clamp_min(1.0e-6_f32);

    let coeff_a = s.clone() + u_sq / s + a_dot_u * 2.0_f32;
    let num_v = a * coeff_a + u * one_minus_a_sq.clone();
    let denom_v = (one_minus_a_sq.clone() * d_val.clone()).sqrt();
    let v = num_v / denom_v;

    let half_d_minus_2 = 0.5_f32 * ((d as f32) - 2.0_f32);
    let log_det = (one_minus_a_sq.log() - d_val.log()).squeeze_dim::<1>(1) * half_d_minus_2;
    (v, log_det)
}

/// Configuration for [`ConformalMobiusFlow`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformalMobiusConfig {
    /// Target dimension `D >= 1`.
    pub dim: usize,
    /// Conditioning context dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Hidden width of the boost conditioner MLP.
    pub hidden_dim: usize,
    /// Number of stacked conditional Möbius boost layers (`>= 1`).
    pub num_layers: usize,
    /// Maximum open-ball boost radius `r_max in (0, 0.99)` (default `0.92`).
    pub max_radius: f32,
}

impl Default for ConformalMobiusConfig {
    fn default() -> Self {
        Self {
            dim: 32,
            cond_dim: 32,
            hidden_dim: 128,
            num_layers: 2,
            max_radius: 0.92,
        }
    }
}

/// Single conditional `Spin+(D, 1)` conformal Möbius boost layer with zero-initialized identity head.
///
/// The output linear projection is named `boost_gate` so [`crate::optimizers::classify_param_group`]
/// routes its weights strictly to `ParamGroupKind::ScalarOrHead` (never `Matrix2dHidden` / Muon),
/// preserving the smooth zero-initialized identity start.
#[derive(Module, Debug)]
pub struct ConformalMobiusLayer {
    fc1: Linear,
    boost_gate: Linear,
    dim: usize,
    max_radius: f32,
}

impl ConformalMobiusLayer {
    /// Construct a new identity-initialized [`ConformalMobiusLayer`].
    ///
    /// # Panics
    /// Panics if `dim == 0`, `cond_dim == 0`, or `max_radius` is not in `(0.0, 0.99)`.
    #[must_use]
    pub fn new(
        dim: usize,
        cond_dim: usize,
        hidden_dim: usize,
        max_radius: f32,
        device: &Device,
    ) -> Self {
        assert!(
            dim >= 1 && cond_dim >= 1 && hidden_dim >= 1,
            "ConformalMobiusLayer requires dim, cond_dim, hidden_dim >= 1"
        );
        assert!(
            max_radius.is_finite() && max_radius > 0.0 && max_radius < 0.99,
            "ConformalMobiusLayer max_radius must be in (0, 0.99), got {max_radius}"
        );
        let fc1 = LinearConfig::new(cond_dim, hidden_dim).init(device);
        let boost_gate = LinearConfig::new(hidden_dim, dim)
            .with_initializer(Initializer::Zeros)
            .init(device);
        Self {
            fc1,
            boost_gate,
            dim,
            max_radius,
        }
    }

    /// Predict the open-ball boost vector `a(cond)` (`||a|| < max_radius < 1`).
    #[must_use]
    pub fn predict_boost(&self, cond: Tensor<2>) -> Tensor<2> {
        let h = silu(self.fc1.forward(cond));
        let a_raw = self.boost_gate.forward(h);
        project_open_ball(a_raw, self.max_radius)
    }

    /// Forward mapping `u -> (v, log|det J|)`.
    #[must_use]
    pub fn forward(&self, u: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        assert_eq!(u.dims()[1], self.dim, "ConformalMobiusLayer dim mismatch");
        let a = self.predict_boost(cond);
        conformal_mobius_burn(u, a)
    }

    /// Exact $O(D)$ inverse mapping `v -> (u, -log|det J|)`.
    #[must_use]
    pub fn inverse(&self, v: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        assert_eq!(v.dims()[1], self.dim, "ConformalMobiusLayer dim mismatch");
        let neg_a = self.predict_boost(cond).neg();
        conformal_mobius_burn(v, neg_a)
    }
}

/// Stack of conditional [`ConformalMobiusLayer`] bijections (`ArtifactCapability::NormalizedPosterior`).
#[derive(Module, Debug)]
pub struct ConformalMobiusFlow {
    layers: Vec<ConformalMobiusLayer>,
    dim: usize,
}

impl ConformalMobiusFlow {
    /// Construct a new [`ConformalMobiusFlow`].
    ///
    /// # Panics
    /// Panics if `cfg.num_layers == 0` or layer dimensions/radius are invalid.
    #[must_use]
    pub fn new(cfg: &ConformalMobiusConfig, device: &Device) -> Self {
        assert!(
            cfg.num_layers >= 1,
            "ConformalMobiusFlow requires num_layers >= 1"
        );
        let layers = (0..cfg.num_layers)
            .map(|_| {
                ConformalMobiusLayer::new(
                    cfg.dim,
                    cfg.cond_dim,
                    cfg.hidden_dim,
                    cfg.max_radius,
                    device,
                )
            })
            .collect();
        Self {
            layers,
            dim: cfg.dim,
        }
    }

    /// Declared capability (`NormalizedPosterior`).
    #[must_use]
    pub const fn capability(&self) -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Forward mapping `u -> (z, total_log_det)`.
    #[must_use]
    pub fn forward(&self, u: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, d] = u.dims();
        assert_eq!(d, self.dim, "ConformalMobiusFlow dim mismatch");
        let mut h = u;
        let mut total_ld = Tensor::<1>::zeros([batch], &h.device());
        for layer in &self.layers {
            let (next, ld) = layer.forward(h, cond.clone());
            h = next;
            total_ld = total_ld + ld;
        }
        (h, total_ld)
    }

    /// Exact inverse mapping `z -> (u, -total_log_det)`.
    #[must_use]
    pub fn inverse(&self, z: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, d] = z.dims();
        assert_eq!(d, self.dim, "ConformalMobiusFlow dim mismatch");
        let mut h = z;
        let mut total_ld = Tensor::<1>::zeros([batch], &h.device());
        for layer in self.layers.iter().rev() {
            let (next, ld) = layer.inverse(h, cond.clone());
            h = next;
            total_ld = total_ld + ld;
        }
        (h, total_ld)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compute `ln |det J|` of a dense `d x d` matrix via Gaussian elimination with partial pivoting
    /// (test-only helper for finite-difference Jacobian verification).
    fn dense_log_abs_det(mut mat: Vec<f64>, d: usize) -> f64 {
        let mut log_det = 0.0_f64;
        for col in 0..d {
            let mut pivot_row = col;
            let mut max_abs = mat[col * d + col].abs();
            for row in (col + 1)..d {
                let v = mat[row * d + col].abs();
                if v > max_abs {
                    max_abs = v;
                    pivot_row = row;
                }
            }
            assert!(max_abs > 1e-14, "singular FD Jacobian");
            if pivot_row != col {
                for k in col..d {
                    mat.swap(col * d + k, pivot_row * d + k);
                }
            }
            let piv = mat[col * d + col];
            log_det += piv.abs().ln();
            for row in (col + 1)..d {
                let factor = mat[row * d + col] / piv;
                for k in (col + 1)..d {
                    mat[row * d + k] -= factor * mat[col * d + k];
                }
            }
        }
        log_det
    }

    #[test]
    fn conformal_mobius_f64_matches_dense_fd_jacobian_and_inverts_at_extreme_radii() {
        // 1. D = 2 exact volume preservation (log_det == 0.0 identically)
        let u2 = [1.3, -2.1];
        let a2 = [0.45, -0.55];
        let (v2, ld2) = conformal_mobius_forward_f64(&u2, &a2).unwrap();
        assert!(
            ld2.abs() < 1e-14,
            "D=2 must be volume-preserving, got {ld2}"
        );
        let (u2_rec, ld2_inv) = conformal_mobius_inverse_f64(&v2, &a2).unwrap();
        assert!((ld2 + ld2_inv).abs() < 1e-14);
        for (x, y) in u2.iter().zip(u2_rec.iter()) {
            assert!((x - y).abs() < 1e-12);
        }

        // 2. D = 3 and D = 5 match full dense central-FD Jacobian determinant to < 1e-8
        for (u, a) in [
            (vec![0.7, -1.2, 0.4], vec![0.35, -0.25, 0.40]),
            (
                vec![0.5, -0.9, 1.4, -0.3, 0.8],
                vec![0.25, -0.30, 0.15, 0.20, -0.35],
            ),
        ] {
            let d = u.len();
            let (v, ld_analytic) = conformal_mobius_forward_f64(&u, &a).unwrap();
            let (u_rec, ld_inv) = conformal_mobius_inverse_f64(&v, &a).unwrap();
            assert!((ld_analytic + ld_inv).abs() < 1e-12);
            for (x, y) in u.iter().zip(u_rec.iter()) {
                assert!((x - y).abs() < 1e-12);
            }
            let h = 1e-6;
            let mut jac = vec![0.0_f64; d * d];
            for j in 0..d {
                let mut up = u.clone();
                let mut um = u.clone();
                up[j] += h;
                um[j] -= h;
                let (vp, _) = conformal_mobius_forward_f64(&up, &a).unwrap();
                let (vm, _) = conformal_mobius_forward_f64(&um, &a).unwrap();
                for i in 0..d {
                    jac[i * d + j] = (vp[i] - vm[i]) / (2.0 * h);
                }
            }
            let ld_fd = dense_log_abs_det(jac, d);
            assert!(
                (ld_analytic - ld_fd).abs() < 1e-8,
                "D={d} log_det mismatch: analytic={ld_analytic} vs fd={ld_fd}"
            );
        }

        // 3. Cancellation-free extreme radius ||u|| ~ 1e4 round-trip & open-ball boundary rejection
        let u_big = [8000.0, -6000.0, 3000.0, -2000.0];
        let a_big = [-0.6, 0.4, -0.3, 0.2];
        let (v_big, ld_big) = conformal_mobius_forward_f64(&u_big, &a_big).unwrap();
        let (u_big_rec, ld_big_inv) = conformal_mobius_inverse_f64(&v_big, &a_big).unwrap();
        assert!((ld_big + ld_big_inv).abs() < 1e-10);
        for (x, y) in u_big.iter().zip(u_big_rec.iter()) {
            assert!(
                (x - y).abs() / x.abs() < 1e-10,
                "extreme radius round-trip error: {x} vs {y}"
            );
        }
        assert!(conformal_mobius_forward_f64(&[1.0, 2.0], &[0.8, 0.6]).is_err());
    }

    #[test]
    fn conformal_mobius_burn_matches_f64_and_has_finite_autodiff_gradients() {
        let dev = Device::default().autodiff();
        let u_raw = [0.5_f32, -0.9, 1.4, -0.3, 0.8];
        let a_raw = [0.25_f32, -0.30, 0.15, 0.20, -0.35];
        let u_t = Tensor::<1>::from_floats(u_raw.as_slice(), &dev)
            .reshape([1, 5])
            .require_grad();
        let a_t = Tensor::<1>::from_floats(a_raw.as_slice(), &dev)
            .reshape([1, 5])
            .require_grad();

        let (v_t, ld_t) = conformal_mobius_burn(u_t.clone(), a_t.clone());
        let (u_rec_t, ld_inv_t) = conformal_mobius_burn(v_t.clone(), a_t.clone().neg());

        let v_burn: Vec<f32> = v_t.clone().into_data().try_to_vec().unwrap();
        let ld_burn: Vec<f32> = ld_t.clone().into_data().try_to_vec().unwrap();
        let u_rec: Vec<f32> = u_rec_t.into_data().try_to_vec().unwrap();
        let ld_inv: Vec<f32> = ld_inv_t.into_data().try_to_vec().unwrap();

        let u64: Vec<f64> = u_raw.iter().map(|&x| f64::from(x)).collect();
        let a64: Vec<f64> = a_raw.iter().map(|&x| f64::from(x)).collect();
        let (v_ref, ld_ref) = conformal_mobius_forward_f64(&u64, &a64).unwrap();
        for (vb, vr) in v_burn.iter().zip(v_ref.iter()) {
            assert!((f64::from(*vb) - vr).abs() < 1e-4);
        }
        assert!((f64::from(ld_burn[0]) - ld_ref).abs() < 1e-4);
        assert!((ld_burn[0] + ld_inv[0]).abs() < 1e-4);
        for (x, y) in u_raw.iter().zip(u_rec.iter()) {
            assert!((x - y).abs() < 1e-4);
        }

        // Autodiff backward through v and log_det must be finite
        let loss = v_t.sum() - ld_t.sum();
        let grads = loss.backward();
        let gu: Vec<f32> = u_t.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
        let ga: Vec<f32> = a_t.grad(&grads).unwrap().into_data().try_to_vec().unwrap();
        assert!(gu.iter().all(|g| g.is_finite()));
        assert!(ga.iter().all(|g| g.is_finite()));

        // Identity init of ConformalMobiusFlow
        let dev_plain = Device::default();
        let flow = ConformalMobiusFlow::new(
            &ConformalMobiusConfig {
                dim: 6,
                cond_dim: 4,
                hidden_dim: 16,
                num_layers: 2,
                max_radius: 0.92,
            },
            &dev_plain,
        );
        assert_eq!(flow.capability(), ArtifactCapability::NormalizedPosterior);
        let x0 =
            Tensor::<1>::from_floats([0.3_f32, -0.4, 0.5, -0.6, 0.7, -0.8].as_slice(), &dev_plain)
                .reshape([1, 6]);
        let c0 = Tensor::<1>::from_floats([0.1_f32, 0.2, -0.3, 0.4].as_slice(), &dev_plain)
            .reshape([1, 4]);
        let (z0, ld0) = flow.forward(x0.clone(), c0);
        let z0_v: Vec<f32> = z0.into_data().try_to_vec().unwrap();
        let ld0_v: Vec<f32> = ld0.into_data().try_to_vec().unwrap();
        assert!(ld0_v[0].abs() < 1e-6);
        for (a, b) in [0.3_f32, -0.4, 0.5, -0.6, 0.7, -0.8]
            .iter()
            .zip(z0_v.iter())
        {
            assert!((a - b).abs() < 1e-5);
        }

        // Verify optimizer routing protects boost_gate strictly as ScalarOrHead (never Muon)
        assert_eq!(
            crate::optimizers::classify_param_group("layers.0.boost_gate.weight", 2),
            crate::optimizers::ParamGroupKind::ScalarOrHead
        );

        // Burn f32 antiparallel stress test at max_radius = 0.92 and ||u|| = 1e3
        let u_anti = Tensor::<1>::from_floats([1_000.0_f32, 0.0, 0.0, 0.0].as_slice(), &dev_plain)
            .reshape([1, 4]);
        let a_anti = Tensor::<1>::from_floats([-0.92_f32, 0.0, 0.0, 0.0].as_slice(), &dev_plain)
            .reshape([1, 4]);
        let (v_anti, ld_anti) = conformal_mobius_burn(u_anti.clone(), a_anti.clone());
        let (u_anti_rec, ld_anti_inv) = conformal_mobius_burn(v_anti, a_anti.neg());
        let rec_a: Vec<f32> = u_anti_rec.into_data().try_to_vec().unwrap();
        let ld_a: Vec<f32> = ld_anti.into_data().try_to_vec().unwrap();
        let ldi_a: Vec<f32> = ld_anti_inv.into_data().try_to_vec().unwrap();
        assert!(rec_a.iter().all(|v| v.is_finite()));
        assert!((rec_a[0] - 1_000.0).abs() / 1_000.0 < 1e-3, "got {}", rec_a[0]);
        assert!((ld_a[0] + ldi_a[0]).abs() < 1e-3);
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn conformal_mobius_flow_runs_on_wgpu() {
        let dev = Device::default();
        let flow = ConformalMobiusFlow::new(
            &ConformalMobiusConfig {
                dim: 8,
                cond_dim: 4,
                hidden_dim: 16,
                num_layers: 2,
                max_radius: 0.92,
            },
            &dev,
        );
        let u = Tensor::<2>::ones([4, 8], &dev);
        let c = Tensor::<2>::ones([4, 4], &dev);
        let (z, ld) = flow.forward(u.clone(), c.clone());
        let (u_rec, ld_inv) = flow.inverse(z, c);
        let rec_v: Vec<f32> = u_rec.into_data().try_to_vec().unwrap();
        let ld_v: Vec<f32> = ld.into_data().try_to_vec().unwrap();
        let ldi_v: Vec<f32> = ld_inv.into_data().try_to_vec().unwrap();
        assert!(rec_v.iter().all(|v| (*v - 1.0).abs() < 1e-4));
        assert!(
            ld_v.iter()
                .zip(ldi_v.iter())
                .all(|(a, b)| (a + b).abs() < 1e-4)
        );
    }
}
