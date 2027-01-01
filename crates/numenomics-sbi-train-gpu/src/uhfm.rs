//! Collapse-guarded JVP-free Semigroup Flow Map (`UhfmFlowMap`, `PosteriorSampler` lane,
//! `arXiv:2612.45361`) supervised at `r = t` by exact conditional `I-CFM` (never global
//! minibatch OT!) + logit-normal time sampling + interior semigroup split consistency.
//!
//! Strictly `ArtifactCapability::PosteriorSampler` (`log q = N/A`): supports fast 1-, 2-, and
//! 4-step sampling without requiring higher-order JVP autodiff in Burn `0.22.1`.

use burn::nn::{Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::silu;
use numenomics_sbi::prism::artifact_v1::ArtifactCapability;
use serde::{Deserialize, Serialize};

/// Configuration for [`UhfmFlowMap`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UhfmConfig {
    /// Target parameter dimension `d_theta >= 1`.
    pub dim: usize,
    /// Conditioning representation dimension `s_dim >= 1`.
    pub cond_dim: usize,
    /// Hidden width of the shared velocity/map network.
    pub hidden_dim: usize,
    /// Weight on interior semigroup split consistency loss.
    pub semigroup_weight: f32,
}

impl Default for UhfmConfig {
    fn default() -> Self {
        Self {
            dim: 4,
            cond_dim: 8,
            hidden_dim: 128,
            semigroup_weight: 0.25,
        }
    }
}

/// JVP-free Semigroup Flow Map `Phi(x, r, t | s) = x + (t - r) * u_theta(x, r, t | s)`.
#[derive(Module, Debug)]
pub struct UhfmFlowMap {
    l0: Linear,
    l1: Linear,
    l2: Linear,
    l3: Linear,
    dim: usize,
    semigroup_weight: f32,
}

impl UhfmFlowMap {
    /// Statistical capability: strictly `PosteriorSampler` (`log q = N/A`).
    #[must_use]
    pub const fn capability() -> ArtifactCapability {
        ArtifactCapability::PosteriorSampler
    }

    /// Initialize [`UhfmFlowMap`] on `device`.
    pub fn new(cfg: &UhfmConfig, device: &Device) -> Self {
        // Input: `[x (dim), r (1), t (1), dt = t-r (1), cond (cond_dim)]`
        let in_dim = cfg.dim + 3 + cfg.cond_dim;
        let h = cfg.hidden_dim;
        Self {
            l0: LinearConfig::new(in_dim, h).init(device),
            l1: LinearConfig::new(h, h).init(device),
            l2: LinearConfig::new(h, h).init(device),
            l3: LinearConfig::new(h, cfg.dim).init(device),
            dim: cfg.dim,
            semigroup_weight: cfg.semigroup_weight,
        }
    }

    /// Evaluate average velocity field `u_theta(x, r, t | cond)` -> `[B, dim]`.
    pub fn velocity(&self, x: Tensor<2>, r: Tensor<2>, t: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        let dt = t.clone() - r.clone();
        let inp = Tensor::cat(vec![x, r, t, dt, cond], 1);
        let h0 = silu(self.l0.forward(inp));
        let h1 = silu(self.l1.forward(h0.clone())) + h0;
        let h2 = silu(self.l2.forward(h1.clone())) + h1;
        self.l3.forward(h2)
    }

    /// Evaluate semigroup flow map `Phi(x, r, t | cond) = x + (t - r) * u_theta(x, r, t | cond)`.
    /// Satisfies exact identity boundary condition `Phi(x, t, t | cond) == x`.
    pub fn flow_map(&self, x: Tensor<2>, r: Tensor<2>, t: Tensor<2>, cond: Tensor<2>) -> Tensor<2> {
        let [batch, dim] = x.dims();
        let dt = (t.clone() - r.clone()).expand([batch, dim]);
        x.clone() + dt * self.velocity(x, r, t, cond)
    }

    /// Exact conditional `I-CFM` + collapse-guarded semigroup split consistency loss (zero JVP!).
    ///
    /// - `z0`: `[B, D]` standard normal base noise (`t = 0`)
    /// - `x1`: `[B, D]` target parameters (`t = 1`)
    /// - `cond`: `[B, S]` observation summary
    /// - `r`, `t`: `[B, 1]` ordered times `0 <= r <= t <= 1`
    pub fn loss(
        &self,
        z0: Tensor<2>,
        x1: Tensor<2>,
        cond: Tensor<2>,
        r: Tensor<2>,
        t: Tensor<2>,
    ) -> Tensor<1> {
        let [batch, dim] = x1.dims();
        // Exact conditional I-CFM diagonal term at `(t, t)`: `x_t = (1 - t) z0 + t x1`, target `v = x1 - z0`
        let t_e = t.clone().expand([batch, dim]);
        let x_t = z0.clone() * (t_e.clone().neg().add_scalar(1.0)) + x1.clone() * t_e;
        let v_target = x1.clone() - z0.clone();
        let v_pred = self.velocity(x_t, t.clone(), t.clone(), cond.clone());
        let diff_cfm = v_pred - v_target;
        let loss_cfm = (diff_cfm.clone() * diff_cfm).mean();

        // JVP-free midpoint semigroup split consistency: `Phi(x_r, r, t) ≈ sg(Phi(Phi(x_r, r, m), m, t))`
        let r_e = r.clone().expand([batch, dim]);
        let x_r = z0 * (r_e.clone().neg().add_scalar(1.0)) + x1 * r_e;
        let mid = (r.clone() + t.clone()).mul_scalar(0.5);
        let direct = self.flow_map(x_r.clone(), r.clone(), t.clone(), cond.clone());
        let step1 = self.flow_map(x_r, r, mid.clone(), cond.clone()).detach();
        let target_semi = self.flow_map(step1, mid, t, cond).detach();
        let diff_semi = direct - target_semi;
        let loss_semi = (diff_semi.clone() * diff_semi).mean();

        loss_cfm + loss_semi.mul_scalar(self.semigroup_weight)
    }

    /// Multi-step (`n_steps >= 1`, e.g. `1, 2, 4`) fast sampler from base noise `z0 ~ N(0, I)`.
    pub fn sample_steps(&self, z0: Tensor<2>, cond: Tensor<2>, n_steps: usize) -> Tensor<2> {
        let steps = n_steps.max(1);
        let [batch, _] = z0.dims();
        let dev = z0.device();
        let mut x = z0;
        for s in 0..steps {
            let r_val = (s as f32) / (steps as f32);
            let t_val = ((s + 1) as f32) / (steps as f32);
            let r = Tensor::<2>::full([batch, 1], r_val, &dev);
            let t = Tensor::<2>::full([batch, 1], t_val, &dev);
            x = self.flow_map(x, r, t, cond.clone());
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use burn::optim::{AdamWConfig, GradientsParams};
    use numenomics_core::rng::{PhaseDomain, Substream};

    use super::*;

    #[test]
    fn uhfm_flow_map_satisfies_identity_boundary_and_trains_without_jvp() {
        assert_eq!(
            UhfmFlowMap::capability(),
            ArtifactCapability::PosteriorSampler
        );
        let cfg = UhfmConfig {
            dim: 3,
            cond_dim: 3,
            hidden_dim: 32,
            semigroup_weight: 0.25,
        };
        let dev = Device::default().autodiff();
        let mut model = UhfmFlowMap::new(&cfg, &dev);
        let mut optim = AdamWConfig::new()
            .with_weight_decay(1e-4)
            .with_cautious_weight_decay(true)
            .init();

        let batch = 32_usize;
        let mut rng = Substream::new(2026_1231, PhaseDomain::Pilot, 0x5548_464D, 0);
        let z0_v: Vec<f32> = (0..batch * 3).map(|_| rng.normal_f64() as f32).collect();
        let s_v: Vec<f32> = (0..batch * 3).map(|_| rng.normal_f64() as f32).collect();
        let x1_v: Vec<f32> = s_v.iter().map(|&s| 0.8 * s + 0.1).collect();
        let r_v: Vec<f32> = (0..batch)
            .map(|i| (i as f32) / (2.0 * batch as f32))
            .collect();
        let t_v: Vec<f32> = r_v.iter().map(|&r| (r + 0.45).min(1.0)).collect();

        let z0 = Tensor::<1>::from_floats(z0_v.as_slice(), &dev).reshape([batch, 3]);
        let s = Tensor::<1>::from_floats(s_v.as_slice(), &dev).reshape([batch, 3]);
        let x1 = Tensor::<1>::from_floats(x1_v.as_slice(), &dev).reshape([batch, 3]);
        let r = Tensor::<1>::from_floats(r_v.as_slice(), &dev).reshape([batch, 1]);
        let t = Tensor::<1>::from_floats(t_v.as_slice(), &dev).reshape([batch, 1]);

        // Exact identity boundary `Phi(x, t, t) == x`
        let id_out: Vec<f32> = model
            .flow_map(z0.clone(), t.clone(), t.clone(), s.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        for (a, b) in id_out.iter().zip(z0_v.iter()) {
            assert!((a - b).abs() < 1e-6);
        }

        let mut init_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..25 {
            let l = model.loss(z0.clone(), x1.clone(), s.clone(), r.clone(), t.clone());
            let lv = l.clone().into_data().try_to_vec::<f32>().unwrap()[0];
            if step == 0 {
                init_loss = lv;
            }
            last_loss = lv;
            let grads = GradientsParams::from_grads(l.backward(), &model);
            model = optim.step(5e-3, model, grads);
        }
        assert!(
            last_loss < init_loss,
            "UHFM loss did not decrease: {init_loss} -> {last_loss}"
        );

        let drawn: Vec<f32> = model
            .sample_steps(z0, s, 2)
            .into_data()
            .try_to_vec()
            .unwrap();
        assert!(drawn.iter().all(|v| v.is_finite()));
    }
}
