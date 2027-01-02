//! Fixed real orthonormal DCT-II / IDCT-II orthogonal basis (`OrthonormalDctBasis`) for high-D
//! smooth field / PDE inverse SBI tasks (e.g. 32D Darcy flow, 64D ill-posed inverse).
//!
//! Strictly operates in unconstrained parameter space `w = B^{-1}(theta)`:
//! - Forward scoring: `theta -> w = B^{-1}(theta) -> v = Q w` (retaining `log|det J_{B^{-1}}|`,
//!   with exact `log|det Q| = 0`).
//! - Inverse sampling: `z -> v -> w = Q^T v -> theta = B(w)`.
//!
//! Never apply `Q` directly to bounded or half-bounded `theta`.

use std::f64::consts::PI;

use burn::prelude::*;
use numenomics_sbi::prism::support::ParamSupport;

/// Fixed real orthonormal Type-II Discrete Cosine Transform basis `Q in O(d)`.
///
/// Entries are defined in exact `f64` as:
/// `Q[k, n] = c_k * cos(pi / d * (n + 0.5) * k)`, with `c_0 = sqrt(1 / d)` and
/// `c_k = sqrt(2 / d)` for `k >= 1`.
///
/// Satisfies `Q^T Q = Q Q^T = I_d`, `Q^{-1} = Q^T`, and `log |det Q| = 0` identically.
#[derive(Clone, Debug)]
pub struct OrthonormalDctBasis {
    dim: usize,
    /// Row-major `[dim, dim]` exact `f64` matrix `Q` for CPU inference export.
    q_f64: Vec<f64>,
    /// Row-major `[dim, dim]` `f32` matrix `Q` for GPU Burn tensor execution.
    q_f32: Vec<f32>,
}

impl OrthonormalDctBasis {
    /// Construct an orthonormal DCT-II basis for unconstrained dimension `dim >= 1`.
    ///
    /// # Panics
    /// Panics if `dim == 0`.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0, "OrthonormalDctBasis requires dim >= 1");
        let mut q_f64 = vec![0.0_f64; dim * dim];
        let mut q_f32 = vec![0.0_f32; dim * dim];
        let d_f = dim as f64;
        let c0 = (1.0 / d_f).sqrt();
        let ck = (2.0 / d_f).sqrt();
        for k in 0..dim {
            let scale = if k == 0 { c0 } else { ck };
            for n in 0..dim {
                let val = scale * ((PI / d_f) * (n as f64 + 0.5) * (k as f64)).cos();
                q_f64[k * dim + n] = val;
                q_f32[k * dim + n] = val as f32;
            }
        }
        Self { dim, q_f64, q_f32 }
    }

    /// Basis dimension `d`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Exact log absolute determinant Jacobian (`0.0` identically since `Q in O(d)`).
    #[must_use]
    pub const fn log_abs_det_jacobian(&self) -> f64 {
        0.0
    }

    /// Row-major `[d, d]` exact `f64` orthogonal matrix `Q`.
    #[must_use]
    pub fn matrix_f64(&self) -> &[f64] {
        &self.q_f64
    }

    /// Apply forward orthogonal map `v = Q w` in exact `f64` on unconstrained `w` (`len == d`).
    ///
    /// # Panics
    /// Panics if `w.len() != self.dim()`.
    #[must_use]
    pub fn forward_unconstrained_f64(&self, w: &[f64]) -> Vec<f64> {
        assert_eq!(w.len(), self.dim, "input length mismatch");
        let mut v = vec![0.0_f64; self.dim];
        for (k, out_k) in v.iter_mut().enumerate() {
            let row = &self.q_f64[k * self.dim..(k + 1) * self.dim];
            let mut acc = 0.0_f64;
            for (q_kn, &w_n) in row.iter().zip(w.iter()) {
                acc += q_kn * w_n;
            }
            *out_k = acc;
        }
        v
    }

    /// Apply inverse orthogonal map `w = Q^T v` in exact `f64` on rotated `v` (`len == d`).
    ///
    /// # Panics
    /// Panics if `v.len() != self.dim()`.
    #[must_use]
    pub fn inverse_unconstrained_f64(&self, v: &[f64]) -> Vec<f64> {
        assert_eq!(v.len(), self.dim, "input length mismatch");
        let mut w = vec![0.0_f64; self.dim];
        for (k, &v_k) in v.iter().enumerate() {
            let row = &self.q_f64[k * self.dim..(k + 1) * self.dim];
            for (out_n, &q_kn) in w.iter_mut().zip(row.iter()) {
                *out_n += q_kn * v_k;
            }
        }
        w
    }

    /// Materialize `Q` as a `[d, d]` Burn tensor on `device`.
    #[must_use]
    pub fn q_tensor(&self, device: &Device) -> Tensor<2> {
        Tensor::<1>::from_floats(self.q_f32.as_slice(), device).reshape([self.dim, self.dim])
    }

    /// Batched Burn forward map `V = W Q^T` (`[B, d] -> [B, d]`) with `log|det Q| = 0`.
    #[must_use]
    pub fn forward_burn(&self, w: Tensor<2>) -> Tensor<2> {
        assert_eq!(w.dims()[1], self.dim, "Burn tensor width mismatch");
        let q = self.q_tensor(&w.device());
        w.matmul(q.transpose())
    }

    /// Batched Burn inverse map `W = V Q` (`[B, d] -> [B, d]`) with `log|det Q^T| = 0`.
    #[must_use]
    pub fn inverse_burn(&self, v: Tensor<2>) -> Tensor<2> {
        assert_eq!(v.dims()[1], self.dim, "Burn tensor width mismatch");
        let q = self.q_tensor(&v.device());
        v.matmul(q)
    }

    /// Exact forward scoring map enforcing strict unconstrained ordering:
    /// `theta -> w = B^{-1}(theta) -> v = Q w`, returning `(v, log |det J_{B^{-1}}(theta)|)`
    /// (since `log |det Q| = 0` identically).
    ///
    /// Fails closed on dimension mismatch, invalid support specification, non-finite inputs, or
    /// any out-of-support / saturated coordinate.
    ///
    /// # Errors
    /// Returns a diagnostic message if validation fails or any coordinate saturates.
    pub fn theta_to_basis_f64(
        &self,
        theta: &[f64],
        supports: &[ParamSupport],
    ) -> Result<(Vec<f64>, f64), String> {
        if theta.len() != self.dim || supports.len() != self.dim {
            return Err(format!(
                "dimension mismatch: basis={}, theta={}, supports={}",
                self.dim,
                theta.len(),
                supports.len()
            ));
        }
        let mut w = Vec::with_capacity(self.dim);
        let mut log_det_b_inv = 0.0_f64;
        for (j, (&th, sup)) in theta.iter().zip(supports.iter()).enumerate() {
            sup.validate()
                .map_err(|e| format!("invalid support at dim {j}: {e}"))?;
            let (wj, ldj, sat) = sup.theta_to_w_checked(th);
            if sat || !wj.is_finite() || !ldj.is_finite() {
                return Err(format!(
                    "coordinate {j} out of support or saturated during B^-1(theta)"
                ));
            }
            w.push(wj);
            log_det_b_inv += ldj;
        }
        let v = self.forward_unconstrained_f64(&w);
        if !log_det_b_inv.is_finite() || !v.iter().all(|x| x.is_finite()) {
            return Err("non-finite result in OrthonormalDctBasis::theta_to_basis_f64".to_string());
        }
        Ok((v, log_det_b_inv))
    }

    /// Exact inverse sampling map enforcing strict unconstrained ordering:
    /// `v -> w = Q^T v -> theta = B(w)`, returning `(theta, log |det J_B(w)|)`
    /// (since `log |det Q^T| = 0` identically).
    ///
    /// Fails closed on dimension mismatch, invalid support specification, non-finite inputs, or
    /// any boundary-saturated coordinate.
    ///
    /// # Errors
    /// Returns a diagnostic message if validation fails or any coordinate saturates.
    pub fn basis_to_theta_f64(
        &self,
        v: &[f64],
        supports: &[ParamSupport],
    ) -> Result<(Vec<f64>, f64), String> {
        if v.len() != self.dim || supports.len() != self.dim {
            return Err(format!(
                "dimension mismatch: basis={}, v={}, supports={}",
                self.dim,
                v.len(),
                supports.len()
            ));
        }
        if !v.iter().all(|x| x.is_finite()) {
            return Err("non-finite basis vector in basis_to_theta_f64".to_string());
        }
        let w = self.inverse_unconstrained_f64(v);
        if !w.iter().all(|x| x.is_finite()) {
            return Err("non-finite unconstrained vector after Q^T v".to_string());
        }
        let mut theta = Vec::with_capacity(self.dim);
        let mut log_det_b = 0.0_f64;
        for (j, (&wj, sup)) in w.iter().zip(supports.iter()).enumerate() {
            sup.validate()
                .map_err(|e| format!("invalid support at dim {j}: {e}"))?;
            let (th, ldj, sat) = sup.w_to_theta_checked(wj);
            if sat || !th.is_finite() || !ldj.is_finite() {
                return Err(format!(
                    "coordinate {j} saturated or rounded onto support boundary during B(w)"
                ));
            }
            theta.push(th);
            log_det_b += ldj;
        }
        if !log_det_b.is_finite() {
            return Err("non-finite log-Jacobian in basis_to_theta_f64".to_string());
        }
        Ok((theta, log_det_b))
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn dct_ii_basis_is_orthonormal_in_f64_and_f32_across_frontier_dims() {
        let dev = Device::default();
        for d in [1_usize, 4, 16, 32, 64] {
            let basis = OrthonormalDctBasis::new(d);
            assert_eq!(basis.log_abs_det_jacobian(), 0.0);

            // Exact f64 orthogonality: ||Q^T Q - I||_F < 1e-12
            let q = basis.matrix_f64();
            let mut frob2_64 = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    let mut dot = 0.0_f64;
                    for k in 0..d {
                        dot += q[k * d + i] * q[k * d + j];
                    }
                    let target = if i == j { 1.0 } else { 0.0 };
                    let diff = dot - target;
                    frob2_64 += diff * diff;
                }
            }
            assert!(
                frob2_64.sqrt() < 1e-12,
                "DCT-II f64 orthogonality err too large for d={d}: {}",
                frob2_64.sqrt()
            );

            // Burn GPU/NdArray f32 orthogonality & roundtrip
            let qt = basis.q_tensor(&dev);
            let qtq: Vec<f32> = qt
                .clone()
                .transpose()
                .matmul(qt)
                .into_data()
                .try_to_vec()
                .unwrap();
            let mut frob2_32 = 0.0_f64;
            for i in 0..d {
                for j in 0..d {
                    let target = if i == j { 1.0_f64 } else { 0.0_f64 };
                    let diff = f64::from(qtq[i * d + j]) - target;
                    frob2_32 += diff * diff;
                }
            }
            // `burn#6140`: `cubek-matmul` promotes `f32 -> tf32` on `sm_120` CUDA (~1e-3 Fro err);
            // exact `f64` CPU export orthogonality above is strictly `< 1e-12`.
            let f32_tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
            assert!(
                frob2_32.sqrt() < f32_tol,
                "DCT-II f32 orthogonality err too large for d={d}: {}",
                frob2_32.sqrt()
            );
        }
    }

    #[test]
    fn dct_ii_roundtrip_matches_f64_and_burn_batched_tensor() {
        let dev = Device::default();
        let d = 32_usize;
        let batch = 8_usize;
        let basis = OrthonormalDctBasis::new(d);
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4443_5432, 0);

        let mut w_flat = Vec::with_capacity(batch * d);
        for _ in 0..batch {
            let w: Vec<f64> = (0..d).map(|_| rng.normal_f64()).collect();
            let v = basis.forward_unconstrained_f64(&w);
            let w_rt = basis.inverse_unconstrained_f64(&v);
            for (a, b) in w.iter().zip(w_rt.iter()) {
                assert!((a - b).abs() < 1e-12, "f64 roundtrip mismatch: {a} vs {b}");
            }
            w_flat.extend(w.into_iter().map(|x| x as f32));
        }

        let w_t = Tensor::<1>::from_floats(w_flat.as_slice(), &dev).reshape([batch, d]);
        let v_t = basis.forward_burn(w_t.clone());
        let rt_t = basis.inverse_burn(v_t);
        let rt_v: Vec<f32> = rt_t.into_data().try_to_vec().unwrap();
        let max_err = w_flat
            .iter()
            .zip(rt_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let rt_tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
        assert!(max_err < rt_tol, "Burn DCT roundtrip max_err={max_err}");
    }

    #[test]
    fn dct_ii_enforces_strict_unconstrained_support_ordering_and_fails_closed() {
        let basis = OrthonormalDctBasis::new(4);
        let supports = [
            ParamSupport::Bounded { lo: -1.0, hi: 2.0 },
            ParamSupport::LowerBounded { lo: 0.0 },
            ParamSupport::UpperBounded { hi: 5.0 },
            ParamSupport::Unbounded,
        ];
        let theta = [0.25_f64, 1.75, 3.2, -2.5];
        let (v, ld_fwd) = basis
            .theta_to_basis_f64(&theta, &supports)
            .expect("strictly interior theta must succeed");
        let (theta_rec, ld_inv) = basis
            .basis_to_theta_f64(&v, &supports)
            .expect("inverse from interior basis point must succeed");
        for (a, b) in theta.iter().zip(theta_rec.iter()) {
            assert!(
                (a - b).abs() < 1e-12,
                "theta roundtrip mismatch: {a} vs {b}"
            );
        }
        assert!(
            (ld_fwd + ld_inv).abs() < 1e-11,
            "forward + inverse log-Jacobian must cancel (log|det Q|=0): fwd={ld_fwd}, inv={ld_inv}"
        );

        // Out-of-support theta (boundary/outside) and non-finite/saturating basis points fail closed
        assert!(
            basis
                .theta_to_basis_f64(&[-1.0, 1.0, 3.0, 0.0], &supports)
                .is_err()
        );
        assert!(
            basis
                .theta_to_basis_f64(&[0.25, -0.1, 3.0, 0.0], &supports)
                .is_err()
        );
        assert!(
            basis
                .basis_to_theta_f64(&[f64::NAN, 0.0, 0.0, 0.0], &supports)
                .is_err()
        );
        assert!(
            basis
                .basis_to_theta_f64(&[1e4, 0.0, 0.0, 0.0], &supports)
                .is_err()
        );
    }
}
