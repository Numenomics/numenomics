//! Train-only Ridge-Cholesky Stage-0 Transport `T_0` and Schur-Complement Arbitrary-Mask
//! Transport `T_0(u_C)` (`ArtifactCapability::NormalizedPosterior`).
//!
//! Pure-Rust CPU `f64` definitions live in [`numenomics_sbi::prism::graph_ir_dense`] and are
//! re-exported here alongside Burn `f32` tensor helpers ([`SchurConditionalBurnExt`]).

use burn::prelude::*;
pub use numenomics_sbi::prism::graph_ir_dense::{
    SchurConditionalTransform, Stage0RidgeTransport, Stage0SchurTransport, Stage0TransportConfig,
};
pub use numenomics_sbi::prism::graph_ir_structured::Stage0MarginalTransport;

/// Burn `f32` tensor helper extension for [`SchurConditionalTransform`].
pub trait SchurConditionalBurnExt {
    /// Batched Burn `f32` unwhitening `Z_T = mean + Eps @ L^T` (`[B, D] -> [B, D]`).
    fn unwhiten_burn(&self, eps: Tensor<2>) -> Tensor<2>;
}

impl SchurConditionalBurnExt for SchurConditionalTransform {
    fn unwhiten_burn(&self, eps: Tensor<2>) -> Tensor<2> {
        let [batch, d] = eps.dims();
        assert_eq!(d, self.target_dim, "SchurConditionalTransform dim mismatch");
        let dev = eps.device();
        let l_f32: Vec<f32> = self.chol_lower.iter().map(|&v| v as f32).collect();
        let mu_f32: Vec<f32> = self.mean.iter().map(|&v| v as f32).collect();
        let l_mat = Tensor::<1>::from_floats(l_f32.as_slice(), &dev).reshape([d, d]);
        let mu = Tensor::<1>::from_floats(mu_f32.as_slice(), &dev)
            .unsqueeze_dim::<2>(0)
            .expand([batch, d]);
        eps.matmul(l_mat.transpose()) + mu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage0_schur_transport_exact_roundtrip_and_missing_corruption_invariance() {
        // Generate correlated 6D joint samples (3 theta + 3 obs)
        let n = 400;
        let d = 6;
        let mut z = Vec::with_capacity(n * d);
        for i in 0..n {
            let t = ((i as f64) / (n as f64) - 0.5) * 3.0;
            let s = ((i * 7 % 97) as f64 / 97.0 - 0.5) * 2.0;
            let r = ((i * 13 % 89) as f64 / 89.0 - 0.5) * 2.0;
            let th0 = t;
            let th1 = 0.6 * t + 0.5 * s;
            let th2 = -0.3 * s + 0.7 * r;
            let y0 = th0 + 0.2 * r;
            let y1 = th1 - 0.2 * t + 0.15 * s;
            let y2 = th2 + 0.25 * (i % 5) as f64 - 0.5;
            z.extend_from_slice(&[th0, th1, th2, y0, y1, y2]);
        }
        let tr =
            Stage0SchurTransport::fit_train_joint(&z, n, d, 3, &Stage0TransportConfig::default())
                .unwrap();

        // Arbitrary mask: observe [1, 3, 5], target [0, 2, 4]
        let clean_obs = [0.1, 0.4, -0.2, 0.5, 0.3, -0.1];
        let corrupt_obs = [f64::NAN, 0.4, f64::INFINITY, 0.5, -1e30, -0.1];
        let c1 = tr
            .condition_on_mask(&clean_obs, &[1, 3, 5], &[0, 2, 4])
            .unwrap();
        let c2 = tr
            .condition_on_mask(&corrupt_obs, &[1, 3, 5], &[0, 2, 4])
            .unwrap();
        // Exact bit-identical invariance under arbitrary NaN/Inf/extreme corruption of unobserved coords
        assert_eq!(c1.mean, c2.mean);
        assert_eq!(c1.chol_lower, c2.chol_lower);
        assert_eq!(c1.log_det_whiten, c2.log_det_whiten);

        // Exact round-trip and Jacobian cancellation
        let query = [0.25, -0.4, 0.15];
        let (eps, ld_fwd) = c1.whiten_f64(&query).unwrap();
        let (rec, ld_inv) = c1.unwhiten_f64(&eps).unwrap();
        assert!((ld_fwd + ld_inv).abs() < 1e-12);
        for (a, b) in query.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
        assert!(c1.log_density_f64(&query).unwrap().is_finite());

        // Overlapping / non-finite observed coordinates fail closed
        assert!(tr.condition_on_mask(&clean_obs, &[1, 3], &[3, 4]).is_err());
        assert!(
            tr.condition_on_mask(&corrupt_obs, &[0, 3], &[2, 4])
                .is_err()
        );

        // Burn tensor unwhitening parity with CPU f64
        let dev = Device::default();
        let eps_f32: Vec<f32> = eps.iter().map(|&v| v as f32).collect();
        let eps_t = Tensor::<1>::from_floats(eps_f32.as_slice(), &dev).reshape([1, 3]);
        let rec_t = c1.unwhiten_burn(eps_t);
        let rec_burn: Vec<f32> = rec_t.into_data().try_to_vec().unwrap();
        for (a, b) in rec.iter().zip(rec_burn.iter()) {
            assert!((*a as f32 - *b).abs() < 1e-4);
        }

        // Boolean mask wrapper parity with explicit index lists
        let c_bool = tr
            .condition_on_bool_mask(&corrupt_obs, &[false, true, false, true, false, true])
            .unwrap();
        assert_eq!(c1.mean, c_bool.mean);
        assert_eq!(c1.chol_lower, c_bool.chol_lower);

        // Scale-relative ridge & pivot floor work cleanly on tiny-scale data (std ~ 1e-4, var ~ 1e-8)
        let z_tiny: Vec<f64> = z.iter().map(|&v| v * 1e-4).collect();
        let tr_tiny = Stage0SchurTransport::fit_train_joint(
            &z_tiny,
            n,
            d,
            3,
            &Stage0TransportConfig::default(),
        )
        .unwrap();
        let c_tiny = tr_tiny
            .condition_on_bool_mask(
                &[f64::NAN, 0.4e-4, f64::INFINITY, 0.5e-4, -1e30, -0.1e-4],
                &[false, true, false, true, false, true],
            )
            .unwrap();
        // Relative scaling: tiny conditional Cholesky diagonal should be ~1e-4 * original
        for (a, b) in c1.chol_lower.iter().zip(c_tiny.chol_lower.iter()) {
            assert!(
                (a * 1e-4 - b).abs() < 1e-10,
                "scale-relative ridge mismatch: {} vs {}",
                a * 1e-4,
                b
            );
        }
    }

    #[test]
    fn stage0_ridge_loo_gcv_recovers_linear_signal_shrinks_nonlinear_and_inverts_exactly() {
        use numenomics_core::rng::{PhaseDomain, Substream};

        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x5249_4447, 0);
        let n = 400;
        let d_u = 4;
        let d_x = 6;

        // 1) Strongly linear inverse problem: u = A x + tiny noise
        let mut u_lin = Vec::with_capacity(n);
        let mut x_lin = Vec::with_capacity(n);
        for _ in 0..n {
            let x: Vec<f64> = (0..d_x).map(|_| rng.normal_f64()).collect();
            let u = vec![
                1.2 * x[0] - 0.5 * x[1] + 0.1 * rng.normal_f64(),
                -0.8 * x[2] + 0.4 * x[3] + 0.1 * rng.normal_f64(),
                0.7 * x[4] + 0.3 * x[0] + 0.1 * rng.normal_f64(),
                -0.6 * x[5] + 0.5 * x[1] + 0.1 * rng.normal_f64(),
            ];
            u_lin.push(u);
            x_lin.push(x);
        }
        let t0_lin = Stage0RidgeTransport::fit_train_only(&u_lin, &x_lin, 1e-4).unwrap();
        assert!(
            t0_lin.selected_ridge.is_some(),
            "LOO-GCV should select nonzero ridge weights on linear signal"
        );
        // Residual std should be ~0.1 (dramatically shrunk from marginal std ~1.3)
        for i in 0..d_u {
            assert!(
                t0_lin.chol_lower[i * d_u + i] < 0.25,
                "residual scale should shrink on linear task: {}",
                t0_lin.chol_lower[i * d_u + i]
            );
        }
        let (z, ld_f) = t0_lin.whiten_f64(&u_lin[0], &x_lin[0]).unwrap();
        let (u_rec, ld_i) = t0_lin.unwhiten_f64(&z, &x_lin[0]).unwrap();
        assert!((ld_f + ld_i).abs() < 1e-12);
        for (a, b) in u_lin[0].iter().zip(u_rec.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // 2) Purely nonlinear symmetric XOR-like task (zero linear correlation): W should shrink ~0
        let mut u_xor = Vec::with_capacity(n);
        let mut x_xor = Vec::with_capacity(n);
        for _ in 0..n {
            let x: Vec<f64> = (0..d_x).map(|_| rng.normal_f64()).collect();
            let u = vec![
                x[0] * x[1] + 0.2 * rng.normal_f64(),
                x[2] * x[3] + 0.2 * rng.normal_f64(),
                x[4] * x[5] + 0.2 * rng.normal_f64(),
                x[0] * x[5] + 0.2 * rng.normal_f64(),
            ];
            u_xor.push(u);
            x_xor.push(x);
        }
        let t0_xor = Stage0RidgeTransport::fit_train_only(&u_xor, &x_xor, 1e-4).unwrap();
        let max_w = t0_xor
            .weight
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_w < 0.15,
            "LOO-GCV should shrink W toward 0 on purely nonlinear XOR signal, max_w={max_w}"
        );
    }

    #[test]
    fn stage0_marginal_transport_exact_roundtrip_jacobian_and_zero_variance() {
        use numenomics_core::rng::{PhaseDomain, Substream};
        let mut rng = Substream::new(2027_0102, PhaseDomain::Pilot, 0x4D41_5247, 0);
        let d = 3;
        let n = 300;
        let mut rows = Vec::with_capacity(n);
        for _ in 0..n {
            let a = rng.normal_f64() * 2.0 + 1.5;
            let b = 0.7 * a + rng.normal_f64() * 0.4 - 0.5;
            let c = 3.25; // constant zero-variance coordinate
            rows.push(vec![a, b, c]);
        }
        let tr = Stage0MarginalTransport::fit_train_only(&rows, 1e-4).unwrap();
        tr.validate(d).unwrap();

        let q = [1.8, 0.2, 3.25];
        let (z, ld_fwd) = tr.whiten_f64(&q).unwrap();
        let (u_rec, ld_inv) = tr.unwhiten_f64(&z).unwrap();
        assert!((ld_fwd + ld_inv).abs() < 1e-12);
        for (a, b) in q.iter().zip(u_rec.iter()) {
            assert!((a - b).abs() < 1e-11);
        }
        // Numerical finite-difference Jacobian determinant check against ld_fwd
        let eps = 1e-6_f64;
        let mut j_mat = vec![0.0_f64; d * d];
        for col in 0..d {
            let mut qp = q;
            let mut qm = q;
            qp[col] += eps;
            qm[col] -= eps;
            let (zp, _) = tr.whiten_f64(&qp).unwrap();
            let (zm, _) = tr.whiten_f64(&qm).unwrap();
            for row in 0..d {
                j_mat[row * d + col] = (zp[row] - zm[row]) / (2.0 * eps);
            }
        }
        let det3 = j_mat[0] * (j_mat[4] * j_mat[8] - j_mat[5] * j_mat[7])
            - j_mat[1] * (j_mat[3] * j_mat[8] - j_mat[5] * j_mat[6])
            + j_mat[2] * (j_mat[3] * j_mat[7] - j_mat[4] * j_mat[6]);
        assert!(
            (det3.abs().ln() - ld_fwd).abs() < 1e-7,
            "FD log|det J| ({}) != analytic ({ld_fwd})",
            det3.abs().ln()
        );

        // Fail-closed validation checks
        assert!(tr.validate(d + 1).is_err());
        let mut bad = tr.clone();
        bad.chol_lower[0] = 0.0;
        assert!(bad.validate(d).is_err());
        assert!(tr.whiten_f64(&[f64::NAN, 0.0, 0.0]).is_err());
    }
}
