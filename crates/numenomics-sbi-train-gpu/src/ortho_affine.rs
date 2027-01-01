//! High-dimensional Orthogonal-Mixed Affine Coupling Flow (`OrthoAffineFlow`, strictly
//! `ArtifactCapability::NormalizedPosterior`).
//!
//! Designed for 10D–64D frontier posteriors (e.g. `frontier_damped_spectral_24d`,
//! `frontier_porous_darcy_32d`, `frontier_ill_posed_inverse_64d`, `bernoulli_glm_raw`) where
//! high-D unregularized GMM heads and heavy-tailed Student-$t$ bases overfit or incur a linear-in-D
//! tail penalty. Pairs:
//! 1. Learnable per-layer [`ActNorm1d`] with exact log-det Jacobian,
//! 2. Exact invertible orthogonal mixing via Householder reflections (`Q^T Q = I`, `log|det Q| = 0`),
//! 3. Smooth bounded Affine Coupling (`s = 2.5 * tanh(s_raw / 2.5)`) with zero-initialized output
//!    heads for exact identity initialization, and
//! 4. Standard Normal `N(0, I_d)` base distribution (zero base-head overfitting).

use std::f32::consts::PI;

use burn::module::Param;
use burn::nn::{Initializer, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// Configuration for [`OrthoAffineFlow`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OrthoAffineConfig {
    /// Target parameter dimension `d_theta >= 2`.
    pub dim: usize,
    /// Conditioning vector dimension `d_ctx >= 1`.
    pub cond_dim: usize,
    /// Hidden width of each coupling MLP.
    pub hidden_dim: usize,
    /// Number of ActNorm + Householder + AffineCoupling layers (`>= 2`).
    pub num_layers: usize,
    /// Number of learnable Householder reflections per mixing block (`>= 1`, default `2`).
    pub num_householder: usize,
}

impl Default for OrthoAffineConfig {
    fn default() -> Self {
        Self {
            dim: 16,
            cond_dim: 32,
            hidden_dim: 128,
            num_layers: 6,
            num_householder: 2,
        }
    }
}

/// Per-dimension learnable affine normalization with bounded log-scale `[-3, 3]`.
#[derive(Module, Debug)]
struct ActNorm1d {
    shift: Param<Tensor<1>>,
    log_scale: Param<Tensor<1>>,
}

impl ActNorm1d {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            shift: Param::from_tensor(Tensor::<1>::zeros([dim], device)),
            log_scale: Param::from_tensor(Tensor::<1>::zeros([dim], device)),
        }
    }

    fn forward(&self, x: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = x.dims();
        let ls = self.log_scale.val().clamp(-3.0, 3.0);
        let shift = self.shift.val().unsqueeze_dim::<2>(0).expand([batch, dim]);
        let scale = ls.clone().exp().unsqueeze_dim::<2>(0).expand([batch, dim]);
        let y = (x + shift) * scale;
        let ld = ls.sum().expand([batch]);
        (y, ld)
    }

    fn inverse(&self, y: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, dim] = y.dims();
        let ls = self.log_scale.val().clamp(-3.0, 3.0);
        let shift = self.shift.val().unsqueeze_dim::<2>(0).expand([batch, dim]);
        let inv_scale = ls
            .clone()
            .neg()
            .exp()
            .unsqueeze_dim::<2>(0)
            .expand([batch, dim]);
        let x = y * inv_scale - shift;
        let ld = ls.neg().sum().expand([batch]);
        (x, ld)
    }
}

/// Product of learnable Householder reflections `H(v) = I - 2 v v^T / (||v||^2 + eps)`.
///
/// Exact orthogonal transform (`H(v)^T H(v) = I`, `H(v)^{-1} = H(v)`, `log |det H(v)| = 0`).
#[derive(Module, Debug)]
struct HouseholderMix {
    /// Stacked reflection vectors `[num_householder, dim]`.
    vectors: Param<Tensor<2>>,
    num_householder: usize,
    dim: usize,
}

impl HouseholderMix {
    fn new(dim: usize, num_householder: usize, layer_idx: usize, device: &Device) -> Self {
        let k = num_householder.max(1);
        // Deterministic, well-conditioned non-zero initial directions
        let mut init = vec![0.0_f32; k * dim];
        for r in 0..k {
            for j in 0..dim {
                let angle = ((layer_idx * 31 + r * 17 + j * 7 + 1) as f32) * 0.37;
                init[r * dim + j] = angle.sin() * 0.5 + 0.1 * ((r + j + 1) as f32).cos();
            }
        }
        let t = Tensor::<1>::from_floats(init.as_slice(), device).reshape([k, dim]);
        Self {
            vectors: Param::from_tensor(t),
            num_householder: k,
            dim,
        }
    }

    fn apply_one(x: Tensor<2>, v: Tensor<2>) -> Tensor<2> {
        // x: [B, D], v: [1, D]
        // Exact involution with `log|det| == 0` everywhere:
        // - If `||v||^2 >= 1e-8`: exact reflection `I - 2 v v^T / ||v||^2` (`det = -1`).
        // - If `||v||^2 < 1e-8` (degenerate/zero): exact identity fallback `I` (`det = +1`).
        let [batch, dim] = x.dims();
        let norm2 = (v.clone() * v.clone()).sum();
        let active = norm2.clone().greater_equal_scalar(1e-8).float();
        let safe_norm2 = norm2.clamp_min(1e-8);
        // Use elementwise sum-of-products instead of `matmul` so Blackwell `sm_120` CUDA avoids
        // `burn#6140` TF32 truncation and preserves IEEE f32 involution accuracy (~1e-7).
        let v_exp = v.expand([batch, dim]);
        let proj = (x.clone() * v_exp.clone()).sum_dim(1); // [B, 1]
        let scale = active.div(safe_norm2).mul_scalar(2.0).unsqueeze_dim::<2>(0); // [1, 1]
        let coeff = proj * scale.expand([batch, 1]); // [B, 1]
        let delta = coeff.expand([batch, dim]) * v_exp;
        x - delta
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let vs = self.vectors.val();
        let mut y = x;
        for r in 0..self.num_householder {
            let v = vs.clone().slice([r..r + 1, 0..self.dim]);
            y = Self::apply_one(y, v);
        }
        y
    }

    fn inverse(&self, y: Tensor<2>) -> Tensor<2> {
        let vs = self.vectors.val();
        let mut x = y;
        for r in (0..self.num_householder).rev() {
            let v = vs.clone().slice([r..r + 1, 0..self.dim]);
            x = Self::apply_one(x, v);
        }
        x
    }
}

/// Smooth soft-clamped Affine Coupling layer with zero-initialized output head.
#[derive(Module, Debug)]
struct AffineCouplingLayer {
    l0: Linear,
    l1: Linear,
    rqs_head: Linear,
    dim: usize,
    d1: usize,
    d2: usize,
    swap: bool,
}

impl AffineCouplingLayer {
    fn new(dim: usize, cond_dim: usize, hidden: usize, swap: bool, device: &Device) -> Self {
        let d1 = dim / 2;
        let d2 = dim - d1;
        let in_d = (if swap { d2 } else { d1 }) + cond_dim;
        let out_d = if swap { d1 } else { d2 };
        Self {
            l0: LinearConfig::new(in_d, hidden).init(device),
            l1: LinearConfig::new(hidden, hidden).init(device),
            // Named `rqs_head` so `classify_param_group` routes it strictly to `ScalarOrHead`
            rqs_head: LinearConfig::new(hidden, 2 * out_d)
                .with_initializer(Initializer::Zeros)
                .init(device),
            dim,
            d1,
            d2,
            swap,
        }
    }

    fn params(&self, x_a: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
        let out_d = if self.swap { self.d1 } else { self.d2 };
        let inp = Tensor::cat(vec![x_a, cond], 1);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let raw = self.rqs_head.forward(h1);
        let [batch, _] = raw.dims();
        let t = raw.clone().slice([0..batch, 0..out_d]);
        let s_raw = raw.slice([0..batch, out_d..2 * out_d]);
        // Smooth bounded log-scale in (-2.5, 2.5)
        let s = s_raw.div_scalar(2.5).tanh().mul_scalar(2.5);
        (t, s)
    }

    fn forward(&self, x: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = x.dims();
        let x1 = x.clone().slice([0..batch, 0..self.d1]);
        let x2 = x.slice([0..batch, self.d1..self.dim]);
        if !self.swap {
            let (t, s) = self.params(x1.clone(), cond);
            let y2 = x2 * s.clone().exp() + t;
            let ld = s.sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![x1, y2], 1), ld)
        } else {
            let (t, s) = self.params(x2.clone(), cond);
            let y1 = x1 * s.clone().exp() + t;
            let ld = s.sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![y1, x2], 1), ld)
        }
    }

    fn inverse(&self, y: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = y.dims();
        let y1 = y.clone().slice([0..batch, 0..self.d1]);
        let y2 = y.slice([0..batch, self.d1..self.dim]);
        if !self.swap {
            let (t, s) = self.params(y1.clone(), cond);
            let x2 = (y2 - t) * s.clone().neg().exp();
            let ld = s.neg().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![y1, x2], 1), ld)
        } else {
            let (t, s) = self.params(y2.clone(), cond);
            let x1 = (y1 - t) * s.clone().neg().exp();
            let ld = s.neg().sum_dim(1).squeeze_dim::<1>(1);
            (Tensor::cat(vec![x1, y2], 1), ld)
        }
    }
}

/// High-D Orthogonal-Mixed Affine Coupling Flow (`NormalizedPosterior`).
#[derive(Module, Debug)]
pub struct OrthoAffineFlow {
    acts: Vec<ActNorm1d>,
    mixes: Vec<HouseholderMix>,
    couplings: Vec<AffineCouplingLayer>,
    dim: usize,
}

impl OrthoAffineFlow {
    /// Statistical capability: exact normalized log-density (`NormalizedPosterior`).
    #[must_use]
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::NormalizedPosterior
    }

    /// Initialize [`OrthoAffineFlow`] on `device`.
    ///
    /// # Panics
    /// Panics if `cfg.dim < 2`, `cfg.cond_dim == 0`, `cfg.hidden_dim == 0`, or `cfg.num_layers == 0`.
    pub fn new(cfg: &OrthoAffineConfig, device: &Device) -> Self {
        assert!(cfg.dim >= 2, "OrthoAffineFlow requires dim >= 2");
        assert!(cfg.cond_dim > 0, "OrthoAffineFlow requires cond_dim >= 1");
        assert!(
            cfg.hidden_dim > 0,
            "OrthoAffineFlow requires hidden_dim >= 1"
        );
        assert!(
            cfg.num_layers > 0,
            "OrthoAffineFlow requires num_layers >= 1"
        );
        let mut acts = Vec::with_capacity(cfg.num_layers);
        let mut mixes = Vec::with_capacity(cfg.num_layers);
        let mut couplings = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            acts.push(ActNorm1d::new(cfg.dim, device));
            mixes.push(HouseholderMix::new(cfg.dim, cfg.num_householder, i, device));
            couplings.push(AffineCouplingLayer::new(
                cfg.dim,
                cfg.cond_dim,
                cfg.hidden_dim,
                i % 2 == 1,
                device,
            ));
        }
        Self {
            acts,
            mixes,
            couplings,
            dim: cfg.dim,
        }
    }

    /// Forward bijection `u -> (z, log |det dz/du|)`.
    pub fn forward(&self, u: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = u.dims();
        let dev = u.device();
        let mut z = u;
        let mut ld_tot = Tensor::<1>::zeros([batch], &dev);
        for ((act, mix), cpl) in self
            .acts
            .iter()
            .zip(self.mixes.iter())
            .zip(self.couplings.iter())
        {
            let (z1, ld1) = act.forward(z);
            let z2 = mix.forward(z1); // exact orthogonal: log|det| == 0
            let (z3, ld3) = cpl.forward(z2, cond.clone());
            z = z3;
            ld_tot = ld_tot + ld1 + ld3;
        }
        (z, ld_tot)
    }

    /// Inverse bijection `z -> (u, log |det du/dz|)`.
    pub fn inverse(&self, z: Tensor<2>, cond: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let [batch, _] = z.dims();
        let dev = z.device();
        let mut u = z;
        let mut ld_tot = Tensor::<1>::zeros([batch], &dev);
        for ((act, mix), cpl) in self
            .acts
            .iter()
            .zip(self.mixes.iter())
            .zip(self.couplings.iter())
            .rev()
        {
            let (u1, ld1) = cpl.inverse(u, cond.clone());
            let u2 = mix.inverse(u1); // exact orthogonal: log|det| == 0
            let (u3, ld3) = act.inverse(u2);
            u = u3;
            ld_tot = ld_tot + ld1 + ld3;
        }
        (u, ld_tot)
    }

    /// Exact conditional log-density `log q(u | cond)` under Standard Normal `N(0, I_d)` base.
    pub fn log_prob(&self, u: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        let (z, ld) = self.forward(u, cond);
        let log_2pi = (2.0 * PI).ln();
        let quad = (z.clone() * z).sum_dim(1).squeeze_dim::<1>(1);
        let log_base = (quad + (self.dim as f32) * log_2pi).mul_scalar(-0.5);
        log_base + ld
    }

    /// Exact NLL training loss `-mean(log q(u | cond))`.
    pub fn nll_loss(&self, u: Tensor<2>, cond: Tensor<2>) -> Tensor<1> {
        self.log_prob(u, cond).mean().neg()
    }

    /// Transform standard normal base draws `z0 ~ N(0, I_d)` into posterior draws `u`.
    pub fn sample(&self, z0: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        self.inverse(z0, cond).0
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn ortho_affine_flow_inverts_matches_fd_logdet_and_trains() {
        assert_eq!(
            OrthoAffineFlow::capability(),
            ArtifactCapability::NormalizedPosterior
        );
        let cfg = OrthoAffineConfig {
            dim: 6,
            cond_dim: 4,
            hidden_dim: 32,
            num_layers: 4,
            num_householder: 2,
        };
        let dev = Device::default().autodiff();
        let mut model = OrthoAffineFlow::new(&cfg, &dev);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-3)
            .with_cautious_weight_decay(true)
            .init();

        let batch = 32_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x4F52_5448, 0);
        let c_v: Vec<f32> = (0..batch * cfg.cond_dim)
            .map(|_| rng.normal_f64() as f32)
            .collect();
        let mut u_v = Vec::with_capacity(batch * cfg.dim);
        for b in 0..batch {
            for j in 0..cfg.dim {
                let c_ref = c_v[b * cfg.cond_dim + (j % cfg.cond_dim)];
                u_v.push(0.6 * c_ref + 0.35 * (rng.normal_f64() as f32));
            }
        }
        let u = Tensor::<1>::from_floats(u_v.as_slice(), &dev).reshape([batch, cfg.dim]);
        let c = Tensor::<1>::from_floats(c_v.as_slice(), &dev).reshape([batch, cfg.cond_dim]);

        let mut init_nll = 0.0_f32;
        let mut final_nll = 0.0_f32;
        for step in 0..30 {
            let loss = model.nll_loss(u.clone(), c.clone());
            let lv = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];
            if step == 0 {
                init_nll = lv;
            }
            final_nll = lv;
            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(4e-3, model, grads);
        }
        assert!(
            final_nll < init_nll - 0.3,
            "OrthoAffineFlow NLL did not improve: {init_nll} -> {final_nll}"
        );

        // Exact forward <-> inverse roundtrip & log-det cancellation after training
        let (z, ld_fwd) = model.forward(u.clone(), c.clone());
        let (u_rt, ld_inv) = model.inverse(z, c.clone());
        let u_rt_v: Vec<f32> = u_rt.into_data().try_to_vec().unwrap();
        let max_rt = u_v
            .iter()
            .zip(u_rt_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        // `burn#6140` promotes `f32 -> tf32` inside `cubek-matmul` on Blackwell `sm_120` CUDA
        // (~1e-3 matmul rounding); CPU/wgpu IEEE `f32` stays < 1e-4.
        let rt_tol = if cfg!(feature = "cuda") { 5e-3 } else { 1e-4 };
        assert!(max_rt < rt_tol, "roundtrip error too high: {max_rt}");

        let ld_sum: Vec<f32> = (ld_fwd + ld_inv).into_data().try_to_vec().unwrap();
        for &v in &ld_sum {
            assert!(v.abs() < rt_tol, "log-det sum mismatch: {v}");
        }

        // Verify analytical log-det against central finite-difference Jacobian on sample 0
        let u0 = &u_v[0..cfg.dim];
        let c0 = Tensor::<1>::from_floats(&c_v[0..cfg.cond_dim], &dev).reshape([1, cfg.cond_dim]);
        let u0_t = Tensor::<1>::from_floats(u0, &dev).reshape([1, cfg.dim]);
        let (_, ld0_t) = model.forward(u0_t, c0.clone());
        let analytic_ld = f64::from(ld0_t.into_data().try_to_vec::<f32>().unwrap()[0]);

        // Under `burn#6140` TF32 matmul rounding (~1e-3) on CUDA, `eps = 1e-3` suffers 500x
        // finite-difference cancellation; use `eps = 1e-2` on CUDA and strict `1e-3` on IEEE f32.
        let eps = if cfg!(feature = "cuda") {
            1e-2_f32
        } else {
            1e-3_f32
        };
        let mut jac = vec![vec![0.0_f64; cfg.dim]; cfg.dim];
        for col in 0..cfg.dim {
            let mut up = u0.to_vec();
            let mut um = u0.to_vec();
            up[col] += eps;
            um[col] -= eps;
            let zp: Vec<f32> = model
                .forward(
                    Tensor::<1>::from_floats(up.as_slice(), &dev).reshape([1, cfg.dim]),
                    c0.clone(),
                )
                .0
                .into_data()
                .try_to_vec()
                .unwrap();
            let zm: Vec<f32> = model
                .forward(
                    Tensor::<1>::from_floats(um.as_slice(), &dev).reshape([1, cfg.dim]),
                    c0.clone(),
                )
                .0
                .into_data()
                .try_to_vec()
                .unwrap();
            for row in 0..cfg.dim {
                jac[row][col] = f64::from(zp[row] - zm[row]) / (2.0 * f64::from(eps));
            }
        }
        // Gaussian elimination with partial pivoting for log|det J|
        let mut a = jac;
        let mut log_abs_det_fd = 0.0_f64;
        for k in 0..cfg.dim {
            let mut piv = k;
            let mut max_v = a[k][k].abs();
            for (r, row) in a.iter().enumerate().take(cfg.dim).skip(k + 1) {
                if row[k].abs() > max_v {
                    max_v = row[k].abs();
                    piv = r;
                }
            }
            a.swap(k, piv);
            log_abs_det_fd += a[k][k].abs().ln();
            let diag = a[k][k];
            for r in (k + 1)..cfg.dim {
                let factor = a[r][k] / diag;
                for c_idx in (k + 1)..cfg.dim {
                    a[r][c_idx] -= factor * a[k][c_idx];
                }
            }
        }
        let fd_tol = if cfg!(feature = "cuda") { 5e-2 } else { 1e-2 };
        assert!(
            (analytic_ld - log_abs_det_fd).abs() < fd_tol,
            "FD log|det J| mismatch: analytic={analytic_ld}, fd={log_abs_det_fd}"
        );
    }

    #[test]
    fn householder_mix_falls_back_to_exact_identity_on_zero_and_near_zero_vectors() {
        let dev = Device::default();
        let dim = 4_usize;
        let x_v = [1.25_f32, -0.75, 2.5, -1.5];
        let x = Tensor::<1>::from_floats(x_v.as_slice(), &dev).reshape([1, dim]);

        // 1. Exact zero vector (||v||^2 == 0) -> exact identity
        let v_zero = Tensor::<2>::zeros([1, dim], &dev);
        let y_zero: Vec<f32> = HouseholderMix::apply_one(x.clone(), v_zero)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_eq!(y_zero, x_v);

        // 2. Near-zero vector (||v||^2 == 5e-9, previously singular under naive clamp) -> exact identity
        let near_val = (5e-9_f32 / (dim as f32)).sqrt();
        let v_near = Tensor::<2>::full([1, dim], near_val, &dev);
        let y_near: Vec<f32> = HouseholderMix::apply_one(x.clone(), v_near.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in y_near.iter().zip(x_v.iter()) {
            assert!((a - b).abs() < 1e-7, "near-zero fallback drift: {a} vs {b}");
        }
        // Double application is exact involution on non-degenerate vectors too
        let v_ok =
            Tensor::<1>::from_floats([1e-3_f32, -2e-3, 1.5e-3, 0.5e-3], &dev).reshape([1, dim]);
        let y_ok = HouseholderMix::apply_one(x.clone(), v_ok.clone());
        let x_rt: Vec<f32> = HouseholderMix::apply_one(y_ok.clone(), v_ok)
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in x_rt.iter().zip(x_v.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "Householder involution error: {a} vs {b}"
            );
        }
        // Norm preservation ||H(v) x||^2 == ||x||^2
        let norm_x: f32 = x_v.iter().map(|v| v * v).sum();
        let y_ok_v: Vec<f32> = y_ok.into_data().try_to_vec().unwrap();
        let norm_y: f32 = y_ok_v.iter().map(|v| v * v).sum();
        assert!(
            (norm_x - norm_y).abs() < 1e-4,
            "Householder norm drift: {norm_x} vs {norm_y}"
        );
    }
}
