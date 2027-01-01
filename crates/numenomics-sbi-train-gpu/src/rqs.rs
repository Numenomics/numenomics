//! Batched 1D Rational-Quadratic Spline (RQS) transforms in Burn 0.22 (`Autodiff`-compatible
//! across `NdArray`, `Wgpu`/Vulkan/Metal, and `Cuda`) plus a native `#[cube(launch)]` fused
//! forward kernel (`cubecl`).
//!
//! Mathematical parameterization matches `numenomics_sbi::rqs_ref::{rqs_forward_1d, rqs_inverse_1d}`:
//! - `raw`: `[B, D, 3 * K - 1]` containing `K` unnormalized widths, `K` unnormalized heights, and
//!   `K - 1` unconstrained interior knot derivatives.
//! - Linear identity tails (`y = x`, `log |dy/dx| = 0`) outside `(-bound, bound)`.

use burn::prelude::*;
use burn::tensor::activation::{sigmoid, softmax, softplus};

/// Minimum normalized spline bin width matching `numenomics-sbi`.
pub const RQS_MIN_BIN_WIDTH: f32 = 1e-3;
/// Minimum normalized spline bin height matching `numenomics-sbi`.
pub const RQS_MIN_BIN_HEIGHT: f32 = 1e-3;
/// Minimum positive knot derivative matching `numenomics-sbi`.
pub const RQS_MIN_DERIVATIVE: f32 = 1e-3;

/// Number of unconstrained raw parameters per transformed coordinate (`3 * n_bins - 1`).
#[must_use]
pub const fn rqs_params_per_dim(n_bins: usize) -> usize {
    3 * n_bins - 1
}

/// Softplus offset `ln(exp(1 - min_deriv) - 1)` so zero raw derivatives yield unit slope `1.0`.
#[inline]
#[must_use]
pub fn rqs_sp_offset() -> f32 {
    ((1.0_f64 - f64::from(RQS_MIN_DERIVATIVE)).exp() - 1.0_f64).ln() as f32
}

struct UnpackedRqs {
    widths: Tensor<3>,  // [B, D, K]
    heights: Tensor<3>, // [B, D, K]
    x_left: Tensor<3>,  // [B, D, K]
    x_right: Tensor<3>, // [B, D, K]
    y_left: Tensor<3>,  // [B, D, K]
    y_right: Tensor<3>, // [B, D, K]
    d_left: Tensor<3>,  // [B, D, K]
    d_right: Tensor<3>, // [B, D, K]
}

fn unpack_knots_burn(raw: Tensor<3>, n_bins: usize, bound: f32) -> UnpackedRqs {
    let [batch, dim, p] = raw.dims();
    debug_assert_eq!(p, rqs_params_per_dim(n_bins));
    let device = raw.device();

    let raw_w = raw.clone().slice([0..batch, 0..dim, 0..n_bins]);
    let raw_h = raw.clone().slice([0..batch, 0..dim, n_bins..(2 * n_bins)]);
    let raw_d = raw.slice([0..batch, 0..dim, (2 * n_bins)..(3 * n_bins - 1)]);

    let w_avail = 2.0 * bound - (n_bins as f32) * RQS_MIN_BIN_WIDTH;
    let h_avail = 2.0 * bound - (n_bins as f32) * RQS_MIN_BIN_HEIGHT;

    let widths = softmax(raw_w, 2).mul_scalar(w_avail).add_scalar(RQS_MIN_BIN_WIDTH);
    let heights = softmax(raw_h, 2).mul_scalar(h_avail).add_scalar(RQS_MIN_BIN_HEIGHT);

    let mut tri_right = vec![0.0_f32; n_bins * n_bins];
    let mut tri_left = vec![0.0_f32; n_bins * n_bins];
    for r in 0..n_bins {
        for c in 0..n_bins {
            if c <= r {
                tri_right[c * n_bins + r] = 1.0;
            }
            if c < r {
                tri_left[c * n_bins + r] = 1.0;
            }
        }
    }
    let m_right =
        Tensor::<1>::from_floats(tri_right.as_slice(), &device).reshape([1, n_bins, n_bins]);
    let m_left =
        Tensor::<1>::from_floats(tri_left.as_slice(), &device).reshape([1, n_bins, n_bins]);

    let x_left = widths.clone().matmul(m_left.clone()).sub_scalar(bound);
    let x_right = widths.clone().matmul(m_right.clone()).sub_scalar(bound);
    let y_left = heights.clone().matmul(m_left).sub_scalar(bound);
    let y_right = heights.clone().matmul(m_right).sub_scalar(bound);

    let sp_off = rqs_sp_offset();
    let interior_d = softplus(raw_d.add_scalar(sp_off), 1.0).add_scalar(RQS_MIN_DERIVATIVE);
    let ones = Tensor::<3>::ones([batch, dim, 1], &device);
    let derivs = Tensor::cat(vec![ones.clone(), interior_d, ones], 2);
    let d_left = derivs.clone().slice([0..batch, 0..dim, 0..n_bins]);
    let d_right = derivs.slice([0..batch, 0..dim, 1..(n_bins + 1)]);

    UnpackedRqs {
        widths,
        heights,
        x_left,
        x_right,
        y_left,
        y_right,
        d_left,
        d_right,
    }
}

fn bin_indicator_mask(
    val: Tensor<2>,
    left: Tensor<3>,
    right: Tensor<3>,
    n_bins: usize,
) -> Tensor<3> {
    let [batch, dim] = val.dims();
    let val3 = val.unsqueeze_dim::<3>(2).expand([batch, dim, n_bins]);
    let ge_left = val3.clone().greater_equal(left);
    let lt_right = val3.lower(right);
    let mask = ge_left.bool_and(lt_right).float();
    let hit_sum = mask.clone().sum_dim(2);
    let missed = hit_sum.lower_scalar(0.5);
    let mut last_hot = vec![0.0_f32; n_bins];
    last_hot[n_bins - 1] = 1.0;
    let last_t = Tensor::<1>::from_floats(last_hot.as_slice(), &mask.device())
        .reshape([1, 1, n_bins])
        .expand([batch, dim, n_bins]);
    let missed_3 = missed.expand([batch, dim, n_bins]).float();
    mask + missed_3 * last_t
}

/// Batched differentiable 1D RQS forward transform `x -> (y, log |dy/dx|)`.
pub fn rqs_forward_burn(
    x: Tensor<2>,
    raw: Tensor<3>,
    n_bins: usize,
    bound: f32,
) -> (Tensor<2>, Tensor<2>) {
    let [batch, dim] = x.dims();
    let kn = unpack_knots_burn(raw, n_bins, bound);
    let inside = x
        .clone()
        .greater_equal_scalar(-bound)
        .bool_and(x.clone().lower_scalar(bound));
    let x_safe = x.clone().clamp(-bound + 1e-6, bound - 1e-6);

    let bin_mask = bin_indicator_mask(x_safe.clone(), kn.x_left.clone(), kn.x_right, n_bins);
    let w = (kn.widths * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let h = (kn.heights * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let x0 = (kn.x_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let y0 = (kn.y_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let d0 = (kn.d_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let d1 = (kn.d_right * bin_mask).sum_dim(2).squeeze_dim::<2>(2);

    let s = h.clone() / w.clone();
    let xi = ((x_safe - x0) / w).clamp(0.0, 1.0);
    let eta = xi.clone().neg().add_scalar(1.0);
    let xi_om = xi.clone() * eta.clone();

    let num = s.clone() * xi.clone() * xi.clone() + d0.clone() * xi_om.clone();
    let den = s.clone() + (d1.clone() + d0.clone() - s.clone().mul_scalar(2.0)) * xi_om.clone();
    let y_in = y0 + h * (num / den.clone());

    let deriv_num = d1 * xi.clone() * xi + s.clone().mul_scalar(2.0) * xi_om + d0 * eta.clone() * eta;
    let log_det_in = s.log().mul_scalar(2.0) + deriv_num.log() - den.log().mul_scalar(2.0);

    let zeros = Tensor::<2>::zeros([batch, dim], &x.device());
    let y = y_in.mask_where(inside.clone().bool_not(), x);
    let log_det = log_det_in.mask_where(inside.bool_not(), zeros);
    (y, log_det)
}

/// Batched exact analytical 1D RQS inverse transform `y -> (x, log |dx/dy|)`.
pub fn rqs_inverse_burn(
    y: Tensor<2>,
    raw: Tensor<3>,
    n_bins: usize,
    bound: f32,
) -> (Tensor<2>, Tensor<2>) {
    let [batch, dim] = y.dims();
    let kn = unpack_knots_burn(raw, n_bins, bound);
    let inside = y
        .clone()
        .greater_equal_scalar(-bound)
        .bool_and(y.clone().lower_scalar(bound));
    let y_safe = y.clone().clamp(-bound + 1e-6, bound - 1e-6);

    let bin_mask = bin_indicator_mask(y_safe.clone(), kn.y_left.clone(), kn.y_right, n_bins);
    let w = (kn.widths * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let h = (kn.heights * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let x0 = (kn.x_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let y0 = (kn.y_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let d0 = (kn.d_left * bin_mask.clone()).sum_dim(2).squeeze_dim::<2>(2);
    let d1 = (kn.d_right * bin_mask).sum_dim(2).squeeze_dim::<2>(2);

    let s = h.clone() / w.clone();
    let dy_u = ((y_safe - y0) / h).clamp(0.0, 1.0);
    let one_m_y = dy_u.clone().neg().add_scalar(1.0);

    let diff = one_m_y.clone() * d0.clone() - dy_u.clone() * d1.clone();
    let a = diff.clone().neg() + (one_m_y - dy_u.clone()) * s.clone();
    let b = diff + dy_u.clone().mul_scalar(2.0) * s.clone();
    let c = (dy_u * s.clone()).neg();

    let scale = a
        .clone()
        .abs()
        .max_pair(b.clone().abs())
        .max_pair(c.clone().abs())
        .clamp_min(1e-12);
    let a_s = a / scale.clone();
    let b_s = b / scale.clone();
    let c_s = c / scale;
    let disc = (b_s.clone() * b_s.clone() - a_s.clone() * c_s.clone().mul_scalar(4.0))
        .clamp_min(0.0)
        .sqrt();

    let xi_pos = (c_s.mul_scalar(-2.0)) / (b_s.clone() + disc.clone()).clamp_min(1e-12);
    let a_safe = a_s.clone().mask_where(
        a_s.clone().abs().lower_scalar(1e-12),
        Tensor::<2>::ones([batch, dim], &y.device()),
    );
    let xi_neg = (disc - b_s.clone()) / a_safe.mul_scalar(2.0);
    let xi = xi_pos.mask_where(b_s.lower_scalar(0.0), xi_neg).clamp(0.0, 1.0);

    let x_in = x0 + w * xi.clone();
    let eta = xi.clone().neg().add_scalar(1.0);
    let xi_om = xi.clone() * eta.clone();
    let den = s.clone() + (d1.clone() + d0.clone() - s.clone().mul_scalar(2.0)) * xi_om.clone();
    let deriv_num = d1 * xi.clone() * xi + s.clone().mul_scalar(2.0) * xi_om + d0 * eta.clone() * eta;
    let log_det_inv_in =
        (s.log().mul_scalar(2.0) + deriv_num.log() - den.log().mul_scalar(2.0)).neg();

    let zeros = Tensor::<2>::zeros([batch, dim], &y.device());
    let x = x_in.mask_where(inside.clone().bool_not(), y);
    let log_det_inv = log_det_inv_in.mask_where(inside.bool_not(), zeros);
    (x, log_det_inv)
}

/// Helper matching `numenomics-sbi`'s `sigmoid`.
#[inline]
#[must_use]
pub fn burn_sigmoid_scalar(x: Tensor<1>) -> Tensor<1> {
    sigmoid(x)
}

/// Native `#[cube(launch)]` fused 1D RQS forward kernel targeting Vulkan SPIR-V / Metal MSL / CUDA PTX.
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub mod cube_kernel {
    use cubecl::prelude::*;

    /// Fused 1D RQS forward launch kernel: reads `x[i]` and `raw[i * (3*K - 1) ..]`, writes
    /// `out_y[i]` and `out_ld[i]` in a single GPU pass with zero intermediate VRAM allocations.
    #[allow(clippy::manual_clamp)]
    #[cube(launch)]
    pub fn rqs_forward_1d_cube(
        x_in: &[f32],
        raw_in: &[f32],
        out_y: &mut [f32],
        out_ld: &mut [f32],
        #[comptime] n_bins: usize,
        bound: f32,
        sp_off: f32,
    ) {
        let idx = ABSOLUTE_POS;
        if idx >= x_in.len() {
            terminate!();
        }
        let x = x_in[idx];
        if x < -bound || x >= bound {
            out_y[idx] = x;
            out_ld[idx] = 0.0;
            terminate!();
        }

        let stride = 3usize * n_bins - 1usize;
        let base = idx * stride;
        let min_w = 1e-3_f32;
        let min_h = 1e-3_f32;
        let min_d = 1e-3_f32;

        let mut max_w = raw_in[base];
        let mut max_h = raw_in[base + n_bins];
        for i in 1..n_bins {
            let rw = raw_in[base + i];
            let rh = raw_in[base + n_bins + i];
            if rw > max_w {
                max_w = rw;
            }
            if rh > max_h {
                max_h = rh;
            }
        }
        let mut sum_w = 0.0_f32.runtime();
        let mut sum_h = 0.0_f32.runtime();
        for i in 0..n_bins {
            sum_w += f32::exp(raw_in[base + i] - max_w);
            sum_h += f32::exp(raw_in[base + n_bins + i] - max_h);
        }

        let w_avail = 2.0 * bound - f32::cast_from(n_bins as u32) * min_w;
        let h_avail = 2.0 * bound - f32::cast_from(n_bins as u32) * min_h;

        let mut x_acc = -bound;
        let mut y_acc = -bound;
        let mut sel_k = (n_bins - 1usize).runtime();
        let mut sel_x0 = -bound;
        let mut sel_y0 = -bound;
        let mut sel_w = min_w.runtime();
        let mut sel_h = min_h.runtime();
        let mut found = 0u32.runtime();

        for i in 0..n_bins {
            let wi = min_w + w_avail * (f32::exp(raw_in[base + i] - max_w) / sum_w);
            let hi = min_h + h_avail * (f32::exp(raw_in[base + n_bins + i] - max_h) / sum_h);
            let x_next = x_acc + wi;
            if found == 0u32 && (x < x_next || i == n_bins - 1usize) {
                sel_k = i;
                sel_x0 = x_acc;
                sel_y0 = y_acc;
                sel_w = wi;
                sel_h = hi;
                found = 1u32;
            }
            x_acc = x_next;
            y_acc += hi;
        }

        let mut d0 = 1.0_f32.runtime();
        if sel_k > 0usize {
            let arg0 = raw_in[base + 2usize * n_bins + sel_k - 1usize] + sp_off;
            d0 = min_d + f32::ln(1.0 + f32::exp(arg0));
        }
        let mut d1 = 1.0_f32.runtime();
        if sel_k + 1usize < n_bins {
            let arg1 = raw_in[base + 2usize * n_bins + sel_k] + sp_off;
            d1 = min_d + f32::ln(1.0 + f32::exp(arg1));
        }

        let s = sel_h / sel_w;
        let mut xi = (x - sel_x0) / sel_w;
        if xi < 0.0 {
            xi = 0.0;
        }
        if xi > 1.0 {
            xi = 1.0;
        }
        let eta = 1.0 - xi;
        let xi_om = xi * eta;

        let num = s * xi * xi + d0 * xi_om;
        let den = s + (d1 + d0 - 2.0 * s) * xi_om;
        let y = sel_y0 + sel_h * (num / den);
        let deriv_num = d1 * xi * xi + 2.0 * s * xi_om + d0 * eta * eta;
        let ld = 2.0 * f32::ln(s) + f32::ln(deriv_num) - 2.0 * f32::ln(den);

        out_y[idx] = y;
        out_ld[idx] = ld;
    }
}

#[cfg(test)]
mod tests {
    use numenomics_core::rng::{PhaseDomain, Substream};
    use numenomics_sbi::rqs_ref::{rqs_backward_1d, rqs_forward_1d, rqs_inverse_1d};

    use super::*;

    #[test]
    fn burn_rqs_forward_inverse_and_autodiff_vjp_match_cpu_f64_reference() {
        let batch = 8_usize;
        let dim = 3_usize;
        let n_bins = 8_usize;
        let bound = 5.0_f32;
        let p = rqs_params_per_dim(n_bins);

        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5251_5301, 0);
        let mut x_host = Vec::with_capacity(batch * dim);
        let mut raw_host = Vec::with_capacity(batch * dim * p);
        for i in 0..(batch * dim) {
            let xv = if i == 0 {
                -6.5
            } else if i == 1 {
                6.2
            } else {
                (2.2 * rng.normal_f64()).clamp(-4.8, 4.8)
            };
            x_host.push(xv as f32);
            for _ in 0..p {
                raw_host.push((0.45 * rng.normal_f64()) as f32);
            }
        }

        let device = Device::default().autodiff();
        let x_t = Tensor::<1>::from_floats(x_host.as_slice(), &device)
            .reshape([batch, dim])
            .require_grad();
        let raw_t = Tensor::<1>::from_floats(raw_host.as_slice(), &device)
            .reshape([batch, dim, p])
            .require_grad();

        let (y_t, ld_t) = rqs_forward_burn(x_t.clone(), raw_t.clone(), n_bins, bound);
        let (x_rt, ld_inv_t) = rqs_inverse_burn(y_t.clone(), raw_t.clone(), n_bins, bound);

        let loss = (y_t.clone().mul_scalar(0.7) - ld_t.clone().mul_scalar(1.3)).sum();
        let grads = loss.backward();
        let gx: Vec<f32> = x_t
            .grad(&grads)
            .expect("x grad")
            .into_data()
            .try_to_vec()
            .unwrap();
        let graw: Vec<f32> = raw_t
            .grad(&grads)
            .expect("raw grad")
            .into_data()
            .try_to_vec()
            .unwrap();

        let y_vec: Vec<f32> = y_t.into_data().try_to_vec().unwrap();
        let ld_vec: Vec<f32> = ld_t.into_data().try_to_vec().unwrap();
        let xrt_vec: Vec<f32> = x_rt.into_data().try_to_vec().unwrap();
        let ld_inv_vec: Vec<f32> = ld_inv_t.into_data().try_to_vec().unwrap();

        for idx in 0..(batch * dim) {
            let raw64: Vec<f64> = raw_host[idx * p..(idx + 1) * p]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let (y_ref, ld_ref) =
                rqs_forward_1d(f64::from(x_host[idx]), &raw64, n_bins, f64::from(bound));
            let (x_inv_ref, ld_inv_ref) = rqs_inverse_1d(y_ref, &raw64, n_bins, f64::from(bound));

            assert!(
                (f64::from(y_vec[idx]) - y_ref).abs() < 2e-4,
                "y[{idx}] mismatch: burn={} ref={y_ref}",
                y_vec[idx]
            );
            assert!(
                (f64::from(ld_vec[idx]) - ld_ref).abs() < 3e-4,
                "ld[{idx}] mismatch: burn={} ref={ld_ref}",
                ld_vec[idx]
            );
            assert!(
                (f64::from(xrt_vec[idx]) - x_inv_ref).abs() < 5e-4,
                "roundtrip x[{idx}] mismatch: burn={} ref={x_inv_ref}",
                xrt_vec[idx]
            );
            assert!(
                (f64::from(ld_inv_vec[idx]) - ld_inv_ref).abs() < 5e-4,
                "ld_inv[{idx}] mismatch: burn={} ref={ld_inv_ref}",
                ld_inv_vec[idx]
            );

            let mut graw_ref = vec![0.0_f64; p];
            let gx_ref = rqs_backward_1d(
                f64::from(x_host[idx]),
                &raw64,
                n_bins,
                f64::from(bound),
                0.7,
                -1.3,
                &mut graw_ref,
            );
            assert!(
                (f64::from(gx[idx]) - gx_ref).abs() < 2e-3,
                "gx[{idx}] mismatch: burn={} ref={gx_ref}",
                gx[idx]
            );
            for k in 0..p {
                let b_g = f64::from(graw[idx * p + k]);
                let r_g = graw_ref[k];
                let tol = 3e-3 * (1.0 + r_g.abs());
                assert!(
                    (b_g - r_g).abs() < tol,
                    "graw[{idx},{k}] mismatch: burn={b_g} ref={r_g}"
                );
            }
        }
    }

    #[cfg(any(feature = "wgpu", feature = "cuda"))]
    fn assert_cube_rqs_forward_matches_cpu_f64(device: cubecl::Device, label: &str) {
        use cubecl::prelude::*;

        let n_elems = 32_usize;
        let n_bins = 8_usize;
        let bound = 5.0_f32;
        let p = rqs_params_per_dim(n_bins);

        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4355_4245, 0);
        let mut x_host = Vec::with_capacity(n_elems);
        let mut raw_host = Vec::with_capacity(n_elems * p);
        for i in 0..n_elems {
            let xv = if i == 0 {
                -6.2
            } else if i == 1 {
                5.9
            } else {
                (2.1 * rng.normal_f64()).clamp(-4.7, 4.7)
            };
            x_host.push(xv as f32);
            for _ in 0..p {
                raw_host.push((0.45 * rng.normal_f64()) as f32);
            }
        }

        let client = device.client();
        let x_handle = client.create_from_slice(f32::as_bytes(&x_host));
        let raw_handle = client.create_from_slice(f32::as_bytes(&raw_host));
        let y_handle = client.empty(n_elems * core::mem::size_of::<f32>());
        let ld_handle = client.empty(n_elems * core::mem::size_of::<f32>());

        cube_kernel::rqs_forward_1d_cube::launch(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(n_elems as u32),
            unsafe { BufferArg::from_raw_parts(x_handle, n_elems) },
            unsafe { BufferArg::from_raw_parts(raw_handle, n_elems * p) },
            unsafe { BufferArg::from_raw_parts(y_handle.clone(), n_elems) },
            unsafe { BufferArg::from_raw_parts(ld_handle.clone(), n_elems) },
            n_bins,
            bound,
            rqs_sp_offset(),
        );

        let y_bytes = client.read_one_unchecked(y_handle);
        let ld_bytes = client.read_one_unchecked(ld_handle);
        let y_gpu = f32::from_bytes(&y_bytes);
        let ld_gpu = f32::from_bytes(&ld_bytes);

        for i in 0..n_elems {
            let raw64: Vec<f64> = raw_host[i * p..(i + 1) * p]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let (y_ref, ld_ref) =
                rqs_forward_1d(f64::from(x_host[i]), &raw64, n_bins, f64::from(bound));
            assert!(
                (f64::from(y_gpu[i]) - y_ref).abs() < 2e-4,
                "{label} #[cube] y[{i}] mismatch: gpu={} ref={y_ref}",
                y_gpu[i]
            );
            assert!(
                (f64::from(ld_gpu[i]) - ld_ref).abs() < 3e-4,
                "{label} #[cube] ld[{i}] mismatch: gpu={} ref={ld_ref}",
                ld_gpu[i]
            );
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn cube_rqs_forward_matches_cpu_f64_on_wgpu_vulkan() {
        let device = cubecl::Device::wgpu(Default::default()).expect("wgpu device unavailable");
        assert_cube_rqs_forward_matches_cpu_f64(device, "wgpu");
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cube_rqs_forward_matches_cpu_f64_on_cuda() {
        let device = cubecl::Device::cuda(0).expect("CUDA device 0 unavailable");
        assert_cube_rqs_forward_matches_cpu_f64(device, "cuda");
    }
}
