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
}
